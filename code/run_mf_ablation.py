"""
5G-A 双频法向 E-Notch 天线（Design B，7 维几何参数）四组递进受控消融与多保真度功率反射谱代理闭环优化主脚本：
1. Stage 0：共享 41 组 LF (MUR) 初始全波样本库（1 组经验初值 + 40 组 LHS，彻底消除随机种子偏差）
2. Method 1 (对照组 A)：常规无代理直接 PSO（8 粒子 × 5 代 = 40 次 LF 全波仿真）
3. Method 2 (对照组 B)：单保真标量代理 Scalar-GPR-SA-PSO（41 共享初始 + 12 轮 × 2 批量 LCB = 65 次 LF）
4. Method 3 (对照组 C)：单保真功率反射谱代理 PS-GPR-SA-PSO（41 共享初始 + 12 轮 × 2 批量 LCB = 65 次 LF）
5. Method 4 (本文提出)：嵌套式两保真度 Co-Kriging 代理 MF-PS-GPR-SA-PSO
   （严格以 Method 3 的 65 组 LF 样本库为基座，零额外 LF 开销，仅追加 4 个初始锚点 + 4 轮 × 2 收缩信赖域 = 12 次高保真 PML_8 校准）
6. 严格评测与公平终验：
   - 5 折交叉验证（对比 Scalar-GPR、复数 [Re,Im]、对数 dB、功率反射谱 PS-GPR 及双通道融合基模型）
   - 12 点高保真 PML_8 留一交叉验证（LOOCV，量化 MF-PS-GPR Co-Kriging + 频率空间映射对高保真响应的误差削减）
   - 将四组算法冠军统一交由同一 PML_8 高保真求解器公平对比并保存完整数据
"""
import os
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from config import (
    DATA_DIR, VAR_NAMES, BOUNDS_LOW, BOUNDS_HIGH, INITIAL_DESIGN,
    F_EVAL_GHZ, repair_design, compute_cost_from_s11_vec,
)
from openems_driver import simulate_antenna
from surrogate_models import norm_u, ScalarGPR, PowerSpectrumGPR, MultiFidelitySpectrumGPR

os.makedirs(DATA_DIR, exist_ok=True)
F_SUB_IDX = np.arange(0, len(F_EVAL_GHZ), 2)   # 步进 20 MHz, 共 176 频点
F_SUB_GHZ = F_EVAL_GHZ[F_SUB_IDX]


def _eval_worker(args):
    x, run_name, fidelity, n_threads = args
    return simulate_antenna(x, run_name=run_name, fidelity=fidelity, num_threads=n_threads, cleanup=True)


def eval_batch(xs, prefix, fidelity="lf", max_workers=4, threads_per_worker=6):
    tasks = [(x, f"{prefix}_{i}", fidelity, threads_per_worker) for i, x in enumerate(xs)]
    if len(tasks) == 1 or max_workers == 1:
        return [_eval_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
        return list(ex.map(_eval_worker, tasks))


def pso_minimize_lcb(model, U_existing, kappa=0.0, d_min=0.025, n_particles=56, n_iters=65, seed=0, tr_center=None, tr_radius=None):
    """在代理模型上调用 PSO 最小化下置信界采集函数 α_LCB(u) = μ_J(u) - κ·σ_J(u)（可选收缩信赖域）。"""
    rng = np.random.default_rng(seed)
    dim = len(BOUNDS_LOW)
    if tr_center is not None and tr_radius is not None:
        lo_u = np.clip(tr_center - tr_radius, 0.0, 1.0)
        hi_u = np.clip(tr_center + tr_radius, 0.0, 1.0)
        pos = lo_u + rng.random((n_particles, dim)) * (hi_u - lo_u)
        pos[0] = np.clip(tr_center + rng.normal(0, 0.025, dim), lo_u, hi_u)
    else:
        lo_u = np.zeros(dim)
        hi_u = np.ones(dim)
        pos = rng.random((n_particles, dim))
        n_seed = min(n_particles // 3, len(U_existing))
        if n_seed > 0:
            idx_pick = rng.choice(len(U_existing), size=n_seed, replace=False)
            pos[:n_seed] = np.clip(U_existing[idx_pick] + rng.normal(0, 0.12, (n_seed, dim)), 0.0, 1.0)
    vel = rng.uniform(-0.15, 0.15, (n_particles, dim)) * (hi_u - lo_u)

    def eval_acq(U_cand):
        U_clip = np.clip(U_cand, lo_u, hi_u)
        X_phys = np.array([repair_design(BOUNDS_LOW + u * (BOUNDS_HIGH - BOUNDS_LOW)) for u in U_clip])
        U_feas = norm_u(X_phys)
        mu, sd = model.predict_cost(U_feas)
        acq = mu - kappa * sd
        if len(U_existing) > 0 and d_min > 0:
            dists = np.min(np.linalg.norm(U_feas[:, None, :] - U_existing[None, :, :], axis=2), axis=1)
            acq = np.where(dists < d_min, acq + 25.0 * (d_min - dists) / d_min, acq)
        return acq, mu, sd, X_phys, U_feas

    acq, _, _, _, U_feas = eval_acq(pos)
    pos = U_feas
    pbest_pos = pos.copy()
    pbest_val = acq.copy()
    g_idx = int(np.argmin(pbest_val))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_val = float(pbest_val[g_idx])

    for it in range(n_iters):
        w = 0.72 - 0.32 * (it / max(n_iters - 1, 1))
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        vel = w * vel + 1.5 * r1 * (pbest_pos - pos) + 1.5 * r2 * (gbest_pos - pos)
        vel = np.clip(vel, -0.25 * (hi_u - lo_u), 0.25 * (hi_u - lo_u))
        pos = np.clip(pos + vel, lo_u, hi_u)
        acq, _, _, _, U_feas = eval_acq(pos)
        pos = U_feas
        imp = acq < pbest_val
        pbest_pos[imp] = pos[imp]
        pbest_val[imp] = acq[imp]
        gi = int(np.argmin(pbest_val))
        if pbest_val[gi] < gbest_val:
            gbest_val = float(pbest_val[gi])
            gbest_pos = pbest_pos[gi].copy()

    x_best = repair_design(BOUNDS_LOW + gbest_pos * (BOUNDS_HIGH - BOUNDS_LOW))
    u_best = norm_u(x_best)[None, :]
    mu_b, sd_b = model.predict_cost(u_best)
    return x_best, float(mu_b[0]), float(sd_b[0])


def run_direct_pso_baseline(x_init_res, n_particles=8, n_gens=5, seed=101):
    """Method 1：常规无代理直接 PSO（8 粒子 × 5 代 = 40 次真实 LF 全波 FDTD）。"""
    print("\n=== [Ablation 1/4] Direct Standard PSO Baseline (8x5 = 40 LF evals) ===", flush=True)
    rng = np.random.default_rng(seed)
    dim = len(BOUNDS_LOW)
    pos = rng.random((n_particles, dim))
    pos[0] = norm_u(INITIAL_DESIGN)
    vel = rng.uniform(-0.18, 0.18, (n_particles, dim))

    all_costs = []
    best_x = np.array(x_init_res["x"], dtype=float)
    best_cost = float(x_init_res["cost"])
    pbest_pos = np.zeros_like(pos)
    pbest_val = np.full(n_particles, np.inf)

    for g in range(n_gens):
        xs = [repair_design(BOUNDS_LOW + u * (BOUNDS_HIGH - BOUNDS_LOW)) for u in pos]
        pos = norm_u(np.array(xs))
        results = eval_batch(xs, f"dpso_g{g}", fidelity="lf", max_workers=4, threads_per_worker=6)
        vals = np.array([r["cost"] for r in results], dtype=float)
        all_costs.extend(vals.tolist())
        for i in range(n_particles):
            if vals[i] < pbest_val[i]:
                pbest_val[i] = vals[i]
                pbest_pos[i] = pos[i].copy()
            if vals[i] < best_cost:
                best_cost = float(vals[i])
                best_x = np.array(results[i]["x"], dtype=float)
        gbest_pos = pbest_pos[int(np.argmin(pbest_val))].copy()
        print(f"  Direct-PSO Gen {g+1}/{n_gens}: gen_best={vals.min():.2f} | global_best={best_cost:.2f}", flush=True)
        w = 0.72 - 0.30 * (g / max(n_gens - 1, 1))
        vel = w * vel + 1.5 * rng.random((n_particles, dim)) * (pbest_pos - pos) + 1.5 * rng.random((n_particles, dim)) * (gbest_pos - pos)
        vel = np.clip(vel, -0.25, 0.25)
        pos = np.clip(pos + vel, 0.0, 1.0)

    return {"costs": all_costs, "best_cost": best_cost, "best_x": best_x.tolist()}


def _pack_lf_row(eval_id, phase, r, pred_mu=None, pred_sd=None):
    return {
        "eval_id": eval_id, "phase": phase, "fidelity": "lf",
        **{n: float(v) for n, v in zip(VAR_NAMES, r["x"])},
        "cost": float(r["cost"]), "f1_res": float(r["f1_res"]), "s11_b1_c": float(r["s11_b1_c"]),
        "s11_b1_max": float(r["s11_b1_max"]), "bw1_mhz": float(r["bw1_ghz"] * 1000),
        "f2_res": float(r["f2_res"]), "s11_b2_c": float(r["s11_b2_c"]),
        "s11_b2_max": float(r["s11_b2_max"]), "bw2_mhz": float(r["bw2_ghz"] * 1000),
        "ex_bs_3p5_db": float(r["broadside_metrics"].get("ex_bs_3p5_db", np.nan)),
        "ex_bs_4p9_db": float(r["broadside_metrics"].get("ex_bs_4p9_db", np.nan)),
        "elapsed_s": float(r["elapsed_s"]), "n_cells": int(r["n_cells"]),
        "pred_mu": None if pred_mu is None else float(pred_mu),
        "pred_sd": None if pred_sd is None else float(pred_sd),
    }


def _pack_hf_row(hf_id, at_lf, stage, r):
    return {
        "hf_id": hf_id, "at_lf_eval": at_lf, "stage": stage,
        **{n: float(v) for n, v in zip(VAR_NAMES, r["x"])},
        "cost": float(r["cost"]), "f1_res": float(r["f1_res"]), "s11_b1_c": float(r["s11_b1_c"]),
        "s11_b1_max": float(r["s11_b1_max"]), "bw1_mhz": float(r["bw1_ghz"] * 1000),
        "f2_res": float(r["f2_res"]), "s11_b2_c": float(r["s11_b2_c"]),
        "s11_b2_max": float(r["s11_b2_max"]), "bw2_mhz": float(r["bw2_ghz"] * 1000),
        "ex_bs_3p5_db": float(r["broadside_metrics"].get("ex_bs_3p5_db", np.nan)),
        "ex_bs_4p9_db": float(r["broadside_metrics"].get("ex_bs_4p9_db", np.nan)),
        "elapsed_s": float(r["elapsed_s"]), "n_cells": int(r["n_cells"]),
    }


def run_single_fidelity_sapso(init_records, mode="scalar", n_rounds=12, seed_base=200):
    """Method 2 (Scalar-GPR) / Method 3 (PS-GPR)：共享 41 初始 LHS + 12 轮 × 2 批量 LCB 闭环加点。"""
    tag = "Scalar-GPR-SA-PSO" if mode == "scalar" else "PS-GPR-SA-PSO"
    print(f"\n=== [Ablation] {tag} (41 shared LHS + {n_rounds}x2 LCB = {41+2*n_rounds} LF evals) ===", flush=True)
    X_list = [np.array(r["x"], dtype=float) for r in init_records]
    y_list = [float(r["cost"]) for r in init_records]
    S_list = [np.asarray(r["s11_complex"], dtype=complex)[F_SUB_IDX] for r in init_records]
    rows = [_pack_lf_row(i + 1, "initial" if i == 0 else "lhs", r) for i, r in enumerate(init_records)]

    for rd in range(n_rounds):
        U = norm_u(np.array(X_list))
        if mode == "scalar":
            model = ScalarGPR(n_restarts=3, random_state=seed_base + rd).fit(U, np.array(y_list))
        else:
            model = PowerSpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=seed_base + rd).fit(U, np.array(S_list))

        kappa_exp = 1.50 - 1.35 * (rd / max(n_rounds - 1, 1))
        x1, m1, s1 = pso_minimize_lcb(model, U, kappa=0.0, d_min=0.022, seed=seed_base + 10 * rd + 1)
        U_aug = np.vstack([U, norm_u(x1)[None, :]])
        x2, m2, s2 = pso_minimize_lcb(model, U_aug, kappa=kappa_exp, d_min=0.032, seed=seed_base + 10 * rd + 2)

        res_pair = eval_batch([x1, x2], f"{mode}_r{rd}", fidelity="lf", max_workers=2, threads_per_worker=10)
        for r, pm, ps in zip(res_pair, [m1, m2], [s1, s2]):
            X_list.append(np.array(r["x"], dtype=float))
            y_list.append(float(r["cost"]))
            S_list.append(np.asarray(r["s11_complex"], dtype=complex)[F_SUB_IDX])
            rows.append(_pack_lf_row(len(y_list), f"{mode}_infill", r, pm, ps))
        print(
            f"  [{tag}] Round {rd+1:02d}/{n_rounds}: evals={len(y_list)} | "
            f"c1={res_pair[0]['cost']:.2f} (pred {m1:.2f}±{s1:.2f}), "
            f"c2={res_pair[1]['cost']:.2f} (pred {m2:.2f}±{s2:.2f}) | best={min(y_list):.2f}",
            flush=True,
        )

    best_i = int(np.argmin(y_list))
    return {
        "X": np.array(X_list), "y": np.array(y_list), "S_sub": np.array(S_list),
        "rows": rows, "best_idx": best_i + 1,
        "best_cost": float(y_list[best_i]), "best_x": X_list[best_i].tolist(),
    }


def select_hf_anchors(X_lf, y_lf, n_top=3, n_spread=1):
    U = norm_u(X_lf)
    order = np.argsort(y_lf)
    chosen = []
    for idx in order:
        if len(chosen) == 0 or np.min(np.linalg.norm(U[idx] - U[chosen], axis=1)) > 0.10:
            chosen.append(int(idx))
        if len(chosen) >= n_top:
            break
    while len(chosen) < n_top + n_spread:
        dists = np.min(np.linalg.norm(U[:, None, :] - U[chosen][None, :, :], axis=2), axis=1)
        dists[chosen] = -1.0
        chosen.append(int(np.argmax(dists)))
    return chosen


def run_nested_mf_cokriging(cs_res, seed_base=700):
    """Method 4：嵌套式两保真度功率反射谱 Co-Kriging 精修（复用 65 LF + 12 HF PML_8）。"""
    print("\n=== [Proposed 4/4] Nested Multi-Fidelity MF-PS-GPR Co-Kriging (65 LF + 12 HF PML_8) ===", flush=True)
    X_lf, y_lf, S_lf = cs_res["X"], cs_res["y"], cs_res["S_sub"]
    U_lf = norm_u(X_lf)

    anchor_ids = select_hf_anchors(X_lf, y_lf, n_top=3, n_spread=1)
    print(f"  Running 4 initial HF (PML_8) Co-Kriging anchors at LF indices {[i+1 for i in anchor_ids]}...", flush=True)
    hf_init = eval_batch([X_lf[i] for i in anchor_ids], "mf_hf_init", fidelity="mf", max_workers=2, threads_per_worker=10)
    X_hf = [np.array(r["x"], dtype=float) for r in hf_init]
    y_hf = [float(r["cost"]) for r in hf_init]
    S_hf = [np.asarray(r["s11_complex"], dtype=complex)[F_SUB_IDX] for r in hf_init]
    hf_rows = []
    for k_i, (aid, r) in enumerate(zip(anchor_ids, hf_init)):
        hf_rows.append(_pack_hf_row(k_i + 1, 65, "anchor", r))
        print(
            f"    HF Anchor {k_i+1}/4 (LF#{aid+1}): LF={y_lf[aid]:6.2f} -> HF_PML8={r['cost']:6.2f} | "
            f"B1={r['s11_b1_c']:6.2f}dB(BW={r['bw1_ghz']*1000:3.0f}), B2={r['s11_b2_c']:6.2f}dB(BW={r['bw2_ghz']*1000:3.0f})",
            flush=True,
        )

    # 预先拟合低保真双通道基模型（Stage 4 仅在线更新 HF AR1 Co-Kriging 偏差层）
    mf_model = MultiFidelitySpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=seed_base)
    mf_model.lf_model.fit(U_lf, S_lf)
    mf_model.lf_scalar.fit(U_lf, y_lf)
    mf_model.k = mf_model.lf_model.k

    tr_radii = [0.10, 0.075, 0.050, 0.030]
    kappas   = [0.80, 0.55,  0.30,  0.10]

    for rd in range(4):
        U_hf = norm_u(np.array(X_hf))
        y_hf_arr = np.array(y_hf)
        j_lf_h, _ = mf_model._predict_lf_base(U_hf)
        A = np.column_stack([j_lf_h, np.ones(len(j_lf_h))])
        coef, _, _, _ = np.linalg.lstsq(A, y_hf_arr, rcond=None)
        mf_model.rho_j = float(np.clip(coef[0], 0.85, 1.15))
        mf_model.bias_j = float(np.clip(coef[1], -8.0, 8.0))
        res_j = y_hf_arr - (mf_model.rho_j * j_lf_h + mf_model.bias_j)
        kern_d = (
            ConstantKernel(4.0, (1e-3, 120.0))
            * Matern(length_scale=0.18, length_scale_bounds=(0.03, 5.0), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 4.0))
        )
        mf_model.delta_j_gp = GaussianProcessRegressor(
            kernel=kern_d, n_restarts_optimizer=4, normalize_y=False, random_state=seed_base + 100 + rd
        ).fit(U_hf, res_j)

        u_best = U_hf[int(np.argmin(y_hf_arr))]
        rad = tr_radii[rd]
        x1, m1, s1 = pso_minimize_lcb(
            mf_model, U_hf, kappa=0.0, d_min=0.008, seed=seed_base + 10 * rd + 1,
            tr_center=u_best, tr_radius=rad,
        )
        U_aug = np.vstack([U_hf, norm_u(x1)[None, :]])
        x2, m2, s2 = pso_minimize_lcb(
            mf_model, U_aug, kappa=kappas[rd], d_min=0.014, seed=seed_base + 10 * rd + 2,
            tr_center=u_best, tr_radius=min(0.18, rad * 1.35),
        )
        res_pair = eval_batch([x1, x2], f"mf_hf_r{rd}", fidelity="mf", max_workers=2, threads_per_worker=10)
        for r, pm, ps in zip(res_pair, [m1, m2], [s1, s2]):
            X_hf.append(np.array(r["x"], dtype=float))
            y_hf.append(float(r["cost"]))
            S_hf.append(np.asarray(r["s11_complex"], dtype=complex)[F_SUB_IDX])
            hf_rows.append(_pack_hf_row(len(y_hf), 65 + len(y_hf) - 4, f"cokrig_r{rd+1}", r))
            print(
                f"    [MF Co-Kriging Rd {rd+1}/4] HF#{len(y_hf):2d}: true_HF={r['cost']:6.2f} (pred {pm:6.2f}±{ps:.2f}) | "
                f"B1={r['s11_b1_c']:6.2f}dB(max {r['s11_b1_max']:5.2f}, BW={r['bw1_ghz']*1000:3.0f}) | "
                f"B2={r['s11_b2_c']:6.2f}dB(max {r['s11_b2_max']:5.2f}, BW={r['bw2_ghz']*1000:3.0f}) | best_HF={min(y_hf):6.2f}",
                flush=True,
            )

    best_i = int(np.argmin(y_hf))
    return {
        "X_hf": np.array(X_hf), "y_hf": np.array(y_hf), "S_hf": np.array(S_hf),
        "hf_rows": hf_rows, "cs_champ_hf": hf_init[0],
        "best_hf_idx": best_i + 1, "best_hf_cost": float(y_hf[best_i]),
        "best_hf_x": X_hf[best_i].tolist(), "best_hf_row": hf_rows[best_i],
    }


def evaluate_surrogate_benchmarks(X_lf, y_lf, S_lf, X_hf, y_hf, S_hf):
    """严格 5 折交叉验证（含 5 种代理表征对比）+ 12 点高保真 PML_8 LOOCV。"""
    print("\n=== Running 5-Fold CV (5 Representations) & 12-Point HF LOOCV ===", flush=True)
    U_lf, U_hf = norm_u(X_lf), norm_u(X_hf)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    pred_sc, std_sc = np.zeros_like(y_lf), np.zeros_like(y_lf)
    pred_ps, std_ps = np.zeros_like(y_lf), np.zeros_like(y_lf)
    pred_hyb = np.zeros_like(y_lf)
    pred_ps_sdb = np.zeros((len(y_lf), len(F_SUB_GHZ)))
    std_ps_sdb = np.zeros((len(y_lf), len(F_SUB_GHZ)))
    true_sdb = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))

    for fold, (tr, te) in enumerate(kf.split(U_lf)):
        sg = ScalarGPR(n_restarts=3, random_state=42 + fold).fit(U_lf[tr], y_lf[tr])
        pred_sc[te], std_sc[te] = sg.predict_cost(U_lf[te])
        pg = PowerSpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=42 + fold).fit(U_lf[tr], S_lf[tr])
        pred_ps[te], std_ps[te] = pg.predict_cost(U_lf[te])
        _, sdb_mu, sdb_sd, _ = pg.predict_spectrum(U_lf[te])
        pred_ps_sdb[te], std_ps_sdb[te] = sdb_mu, sdb_sd
        pred_hyb[te] = 0.5 * (pred_sc[te] + pred_ps[te])

    def _cv_rep(Y_feat, back_fn, n_m=12):
        pj = np.zeros_like(y_lf); rng_a = np.random.default_rng(77)
        for fold, (tr, te) in enumerate(kf.split(U_lf)):
            mu_a = Y_feat[tr].mean(axis=0); Yc_a = Y_feat[tr] - mu_a
            _, _, Vt_a = np.linalg.svd(Yc_a, full_matrices=False); ka = min(n_m, Vt_a.shape[0]); Vka = Vt_a[:ka]
            Ztr = Yc_a @ Vka.T; Zmu = np.zeros((len(te), ka)); Zsd = np.zeros((len(te), ka))
            for jj in range(ka):
                kr = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(U_lf.shape[1])*0.6, (0.08, 10.0), nu=2.5) + WhiteKernel(1e-4, (1e-6, 0.2))
                g = GaussianProcessRegressor(kernel=kr, n_restarts_optimizer=1, normalize_y=True, random_state=42+jj).fit(U_lf[tr], Ztr[:, jj])
                Zmu[:, jj], Zsd[:, jj] = g.predict(U_lf[te], return_std=True)
            Ys = (Zmu[None, :, :] + rng_a.standard_normal((24, 1, ka)) * Zsd[None, :, :]) @ Vka + mu_a
            sdbs = back_fn(Ys); Ma, Na, Nfa = sdbs.shape
            pj[te] = compute_cost_from_s11_vec(F_SUB_GHZ, sdbs.reshape(Ma*Na, Nfa)).reshape(Ma, Na).mean(axis=0)
        return {"r2": float(r2_score(y_lf, pj)), "rmse": float(np.sqrt(mean_squared_error(y_lf, pj)))}

    cv_ri = _cv_rep(np.hstack([np.real(S_lf), np.imag(S_lf)]), lambda Y: 20*np.log10(np.clip(np.abs(Y[..., :len(F_SUB_GHZ)] + 1j*Y[..., len(F_SUB_GHZ):]), 1e-4, 0.999999)), 14)
    cv_db = _cv_rep(true_sdb, lambda Y: np.clip(Y, -45.0, -0.01), 12)

    # 12 点 HF LOOCV
    true_hf_sdb = 20.0 * np.log10(np.clip(np.abs(S_hf), 1e-4, 0.999999))
    base_mf = MultiFidelitySpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=42)
    base_mf.lf_model.fit(U_lf, S_lf)
    base_mf.lf_scalar.fit(U_lf, y_lf)
    base_mf.k = base_mf.lf_model.k
    lf_only_hf_j, _ = base_mf._predict_lf_base(U_hf)
    R_lf_h, lf_only_hf_sdb, _, _ = base_mf.lf_model.predict_spectrum(U_hf)

    mf_hf_j = np.zeros(len(y_hf))
    mf_hf_sdb = np.zeros_like(true_hf_sdb)
    for i in range(len(y_hf)):
        m = np.ones(len(y_hf), dtype=bool); m[i] = False
        A = np.column_stack([lf_only_hf_j[m], np.ones(np.sum(m))])
        c, _, _, _ = np.linalg.lstsq(A, y_hf[m], rcond=None)
        rho_i, b_i = float(np.clip(c[0], 0.85, 1.15)), float(np.clip(c[1], -8.0, 8.0))
        res_i = y_hf[m] - (rho_i * lf_only_hf_j[m] + b_i)
        kd = ConstantKernel(4.0, (1e-3, 120.0)) * Matern(0.18, (0.03, 5.0), nu=2.5) + WhiteKernel(0.05, (1e-4, 4.0))
        gd = GaussianProcessRegressor(kernel=kd, n_restarts_optimizer=3, normalize_y=False, random_state=42+i).fit(U_hf[m], res_i)
        mf_hf_j[i] = rho_i * lf_only_hf_j[i] + b_i + gd.predict(U_hf[i:i+1])[0]

        R_hf_m = np.abs(S_hf[m]) ** 2
        best_df, best_e = 0.0, 1e18
        for df in np.linspace(-0.08, 0.08, 33):
            R_sh = np.array([np.interp(F_SUB_GHZ - df, F_SUB_GHZ, row) for row in R_lf_h[m]])
            e = float(np.mean((R_hf_m - R_sh) ** 2))
            if e < best_e: best_e, best_df = e, float(df)
        R_sh_m = np.array([np.interp(F_SUB_GHZ - best_df, F_SUB_GHZ, row) for row in R_lf_h[m]])
        sb = 0.5 * np.mean(R_hf_m - R_sh_m, axis=0)
        Ri = np.clip(np.interp(F_SUB_GHZ - best_df, F_SUB_GHZ, R_lf_h[i]) + sb, 1e-4, 0.999999)
        mf_hf_sdb[i] = 10.0 * np.log10(Ri)

    # 全样本 MF-PS-GPR 汇总 ARD 与全局频移
    mf_final = MultiFidelitySpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=42).fit(U_lf, S_lf, U_hf, S_hf, y_lf=y_lf, y_hf=y_hf)
    ard_pct, ard_ls = mf_final.get_ard_weights()

    cv_scalar = {"r2": float(r2_score(y_lf, pred_sc)), "rmse": float(np.sqrt(mean_squared_error(y_lf, pred_sc))), "mae": float(mean_absolute_error(y_lf, pred_sc)), "y_true": y_lf.tolist(), "y_pred": pred_sc.tolist(), "y_std": std_sc.tolist()}
    cv_cs_j = {"r2": float(r2_score(y_lf, pred_ps)), "rmse": float(np.sqrt(mean_squared_error(y_lf, pred_ps))), "mae": float(mean_absolute_error(y_lf, pred_ps)), "y_true": y_lf.tolist(), "y_pred": pred_ps.tolist(), "y_std": std_ps.tolist()}
    cv_hyb = {"r2": float(r2_score(y_lf, pred_hyb)), "rmse": float(np.sqrt(mean_squared_error(y_lf, pred_hyb))), "mae": float(mean_absolute_error(y_lf, pred_hyb)), "y_true": y_lf.tolist(), "y_pred": pred_hyb.tolist()}
    cv_cs_spec = {"r2_db": float(r2_score(true_sdb.ravel(), pred_ps_sdb.ravel())), "rmse_db": float(np.sqrt(mean_squared_error(true_sdb.ravel(), pred_ps_sdb.ravel()))), "mae_db": float(mean_absolute_error(true_sdb.ravel(), pred_ps_sdb.ravel()))}
    hf_loocv = {
        "lf_only_cost_r2": float(r2_score(y_hf, lf_only_hf_j)), "lf_only_cost_rmse": float(np.sqrt(mean_squared_error(y_hf, lf_only_hf_j))),
        "lf_only_spec_rmse_db": float(np.sqrt(mean_squared_error(true_hf_sdb.ravel(), lf_only_hf_sdb.ravel()))),
        "mf_cokriging_cost_r2": float(r2_score(y_hf, mf_hf_j)), "mf_cokriging_cost_rmse": float(np.sqrt(mean_squared_error(y_hf, mf_hf_j))),
        "mf_cokriging_spec_rmse_db": float(np.sqrt(mean_squared_error(true_hf_sdb.ravel(), mf_hf_sdb.ravel()))),
        "df_shift_mhz": float(mf_final.df_shift_ghz * 1000.0), "rho_j": float(mf_final.rho_j), "bias_j": float(mf_final.bias_j),
        "y_hf_true": y_hf.tolist(), "y_hf_lf_pred": lf_only_hf_j.tolist(), "y_hf_mf_pred": mf_hf_j.tolist(),
        "rep_ablation_complex_ri": cv_ri, "rep_ablation_log_db": cv_db,
    }

    print(f"  [5-Fold CV Cost]  Scalar: R2={cv_scalar['r2']:.4f}(RMSE={cv_scalar['rmse']:.2f}) | PS-GPR: R2={cv_cs_j['r2']:.4f}(RMSE={cv_cs_j['rmse']:.2f}) | Hybrid: R2={cv_hyb['r2']:.4f}(RMSE={cv_hyb['rmse']:.2f})", flush=True)
    print(f"  [Rep Ablation CV] Complex[Re,Im]: R2={cv_ri['r2']:.4f} | Log-dB: R2={cv_db['r2']:.4f} | Power-Spec: R2={cv_cs_j['r2']:.4f}", flush=True)
    print(f"  [5-Fold CV Spec]  PS-GPR Broadband S11(f): R2={cv_cs_spec['r2_db']:.4f}, RMSE={cv_cs_spec['rmse_db']:.2f} dB (PCA var={mf_final.lf_model.explained_var_ratio*100:.2f}%)", flush=True)
    print(f"  [12-Pt HF LOOCV]  LF-only: R2={hf_loocv['lf_only_cost_r2']:.4f}, RMSE={hf_loocv['lf_only_cost_rmse']:.2f} ({hf_loocv['lf_only_spec_rmse_db']:.2f} dB) -> MF Co-Kriging: R2={hf_loocv['mf_cokriging_cost_r2']:.4f}, RMSE={hf_loocv['mf_cokriging_cost_rmse']:.2f} ({hf_loocv['mf_cokriging_spec_rmse_db']:.2f} dB)", flush=True)

    return (
        cv_scalar, cv_cs_j, cv_hyb, cv_cs_spec, hf_loocv,
        {n: float(v) for n, v in zip(VAR_NAMES, ard_pct)},
        {n: float(v) for n, v in zip(VAR_NAMES, ard_ls)},
        float(mf_final.lf_model.explained_var_ratio),
        pred_ps_sdb, std_ps_sdb,
    )


def main():
    t_start = time.perf_counter()
    print("=== Stage 0: Shared 41-Point LF Initial Database (Smooth Yee-Aligned Engine) ===", flush=True)
    sampler = qmc.LatinHypercube(d=len(BOUNDS_LOW), seed=2026)
    U_lhs = sampler.random(n=40)
    X_init_all = [repair_design(INITIAL_DESIGN)] + [
        repair_design(BOUNDS_LOW + u * (BOUNDS_HIGH - BOUNDS_LOW)) for u in U_lhs
    ]
    init_records = eval_batch(X_init_all, "shared_init", fidelity="lf", max_workers=4, threads_per_worker=6)
    init_costs = [r["cost"] for r in init_records]
    print(f"  Initial design cost={init_costs[0]:.2f} | Best of 41 LHS={min(init_costs):.2f} (eval #{int(np.argmin(init_costs))+1})", flush=True)

    # 1. Method 1: Direct PSO (40 LF)
    dpso_res = run_direct_pso_baseline(init_records[0], n_particles=8, n_gens=5, seed=101)
    # 2. Method 2: Scalar-GPR-SA-PSO (65 LF)
    scalar_res = run_single_fidelity_sapso(init_records, mode="scalar", n_rounds=12, seed_base=200)
    # 3. Method 3: PS-GPR-SA-PSO (65 LF)
    cs_res = run_single_fidelity_sapso(init_records, mode="cs", n_rounds=12, seed_base=300)
    # 4. Method 4: Nested MF-PS-GPR-SA-PSO (65 LF + 12 HF PML_8)
    mf_res = run_nested_mf_cokriging(cs_res, seed_base=700)

    # 5. 补测前两组冠军的高保真 PML_8 公平终验（第 3 组冠军已在 HF Anchor #1 评估）
    print("\n=== Fair High-Fidelity (PML_8) Evaluation of All 4 Ablation Champions ===", flush=True)
    champ_hf = eval_batch([np.array(dpso_res["best_x"]), np.array(scalar_res["best_x"])], "ablation_champ_hf", fidelity="mf", max_workers=2, threads_per_worker=10)

    def _pack_champ(lf_cost, x_vec, hf_rec):
        if "broadside_metrics" in hf_rec:
            return {
                "lf_best_cost": float(lf_cost), "hf_pml8_cost": float(hf_rec["cost"]), "x": list(map(float, x_vec)),
                "s11_b1_c_hf": float(hf_rec["s11_b1_c"]), "s11_b1_max_hf": float(hf_rec["s11_b1_max"]),
                "s11_b2_c_hf": float(hf_rec["s11_b2_c"]), "s11_b2_max_hf": float(hf_rec["s11_b2_max"]),
                "bw1_hf_mhz": float(hf_rec["bw1_ghz"] * 1000), "bw2_hf_mhz": float(hf_rec["bw2_ghz"] * 1000),
                "ex_bs_3p5_db_hf": float(hf_rec["broadside_metrics"].get("ex_bs_3p5_db", np.nan)),
                "ex_bs_4p9_db_hf": float(hf_rec["broadside_metrics"].get("ex_bs_4p9_db", np.nan)),
            }
        return {
            "lf_best_cost": float(lf_cost), "hf_pml8_cost": float(hf_rec["cost"]), "x": list(map(float, x_vec)),
            "s11_b1_c_hf": float(hf_rec["s11_b1_c"]), "s11_b1_max_hf": float(hf_rec["s11_b1_max"]),
            "s11_b2_c_hf": float(hf_rec["s11_b2_c"]), "s11_b2_max_hf": float(hf_rec["s11_b2_max"]),
            "bw1_hf_mhz": float(hf_rec["bw1_mhz"]), "bw2_hf_mhz": float(hf_rec["bw2_mhz"]),
            "ex_bs_3p5_db_hf": float(hf_rec["ex_bs_3p5_db"]), "ex_bs_4p9_db_hf": float(hf_rec["ex_bs_4p9_db"]),
        }

    ablation_champs = {
        "direct_pso": _pack_champ(dpso_res["best_cost"], dpso_res["best_x"], champ_hf[0]),
        "scalar_gpr_sapso": _pack_champ(scalar_res["best_cost"], scalar_res["best_x"], champ_hf[1]),
        "cs_gpr_sapso": _pack_champ(cs_res["best_cost"], cs_res["best_x"], mf_res["cs_champ_hf"]),
        "mf_cs_gpr_sapso": _pack_champ(cs_res["best_cost"], mf_res["best_hf_x"], mf_res["best_hf_row"]),
    }
    for k, v in ablation_champs.items():
        print(
            f"  Champion [{k:18s}]: LF={v['lf_best_cost']:6.2f} -> HF_PML8={v['hf_pml8_cost']:6.2f} | "
            f"B1={v['s11_b1_c_hf']:6.2f}dB(BW={v['bw1_hf_mhz']:3.0f}) | B2={v['s11_b2_c_hf']:6.2f}dB(BW={v['bw2_hf_mhz']:3.0f})",
            flush=True,
        )

    # 6. 代理交叉验证与 LOOCV
    cv_scalar, cv_cs_j, cv_hyb, cv_cs_spec, hf_loocv, ard_pct, ard_ls, pca_var, pred_ps_sdb, std_ps_sdb = evaluate_surrogate_benchmarks(
        cs_res["X"], cs_res["y"], cs_res["S_sub"], mf_res["X_hf"], mf_res["y_hf"], mf_res["S_hf"]
    )
    total_wall = time.perf_counter() - t_start

    # 保存全部结构化数据
    pd.DataFrame(cs_res["rows"]).to_csv(os.path.join(DATA_DIR, "design_b_mf_dataset.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(mf_res["hf_rows"]).to_csv(os.path.join(DATA_DIR, "design_b_hf_dataset.csv"), index=False, encoding="utf-8-sig")
    np.savez(
        os.path.join(DATA_DIR, "ablation_all_results.npz"),
        freq_sub_ghz=F_SUB_GHZ,
        X_lf=cs_res["X"], y_lf=cs_res["y"], S_lf_re=np.real(cs_res["S_sub"]), S_lf_im=np.imag(cs_res["S_sub"]),
        X_hf=mf_res["X_hf"], y_hf=mf_res["y_hf"], S_hf_re=np.real(mf_res["S_hf"]), S_hf_im=np.imag(mf_res["S_hf"]),
        mf_hf_at_lf_eval=np.array([r["at_lf_eval"] for r in mf_res["hf_rows"]], dtype=int),
        pred_cs_cv_sdb=pred_ps_sdb, std_cs_cv_sdb=std_ps_sdb,
        dpso_costs=np.array(dpso_res["costs"]),
        scalar_costs=scalar_res["y"],
        cs_costs=cs_res["y"],
        mf_lf_costs=cs_res["y"],
        mf_hf_costs=mf_res["y_hf"],
    )

    cands = [(k, float(v["hf_pml8_cost"]), np.array(v["x"], dtype=float)) for k, v in ablation_champs.items()]
    cands.sort(key=lambda t: t[1])
    w_name, w_cost, w_x = cands[0]

    summary_v5 = {
        "total_wall_time_s": float(total_wall), "n_dim": 7, "var_names": VAR_NAMES,
        "n_shared_lhs": 41, "n_dpso_evals": len(dpso_res["costs"]),
        "n_scalar_lf_evals": len(scalar_res["y"]), "n_cs_lf_evals": len(cs_res["y"]),
        "n_mf_lf_evals": len(cs_res["y"]), "n_mf_hf_evals": len(mf_res["y_hf"]),
        "initial_design_lf": cs_res["rows"][0],
        "best_lhs_lf_cost": float(min(init_costs)),
        "ablation_champions": ablation_champs,
        "overall_design_b_winner": w_name,
        "overall_design_b_hf_cost": float(w_cost),
        "design_b_opt_x": {n: float(v) for n, v in zip(VAR_NAMES, w_x)},
        "cv_scalar_5fold": cv_scalar,
        "cv_cs_cost_5fold": cv_cs_j,
        "cv_hybrid_5fold": cv_hyb,
        "cv_cs_spectrum_5fold": cv_cs_spec,
        "pca_explained_var": pca_var,
        "hf_loocv_cokriging": hf_loocv,
        "ard_sensitivity_pct": ard_pct,
        "ard_length_scales": ard_ls,
    }
    with open(os.path.join(DATA_DIR, "ablation_summary_v5.json"), "w", encoding="utf-8") as f:
        json.dump(summary_v5, f, ensure_ascii=False, indent=2)

    print(f"\n=== ALL 4 SMOOTH YEE-ALIGNED ABLATIONS COMPLETE in {total_wall/60.0:.1f} min! Winner: {w_name} (HF PML_8={w_cost:.2f}) ===", flush=True)
    print("Design B Optimal Dimensions (mm):", {k: round(v, 3) for k, v in summary_v5["design_b_opt_x"].items()}, flush=True)


if __name__ == "__main__":
    main()
