"""
V7 频偏鲁棒精网格多保真闭环综合与全量物理审计脚本 (MF-PS-GPR-R):
彻底解决 V6 审稿指出的“中保真过拟合 / 多保真负收益悖论”及全部数据/物理缺失项：
1. 离线 6 种表征统一纯匹配 J_S 5 折 CV（新增线性幅值 |Gamma(f)|，全部统一 12 模态 / 32 MC / 相同核预算）
2. 补齐同预算 65 LF 直接 PSO 基线（与 Scalar-GPR、PS-GPR 严格同为 65 LF，消除 40 LF 预算不等问题）
3. 阶段 III 升格至 Fine PML_8 (~28.4万单元, EndCriteria=5e-5) + 频偏鲁棒极小极大目标 J_rob：
   J_rob(x) = 0.50 * J_nom(x) + 0.50 * max(J(s(f + 20MHz)), J(s(f - 30MHz)))
   - 依托 PS-GPR 完整宽带频谱预测，零额外 LF 仿真即可直接构建针对 J_rob 的冻结双通道 LF 基模型
   - 在完全相同的 65 LF + 4 共享 Fine PML_8 锚点 + 同一收缩信赖域 +8 次 Fine PML_8 预算下，公平对比：
     (a) TR-Random (信赖域随机局部搜索)
     (b) MF-ConstBias (常数偏置多保真)
     (c) MF-AR1-GP (本文频偏鲁棒 AR1 残差 GP 多保真，产出新版 Design B)
   - 同步计算全部 12 个 Fine 点的完整 LOOCV 及严格无未来泄漏的 8 点在线顺序前向误差
4. 独立盲测：将全部 6 组冻结冠军统一提交未参与搜索的 49.7 万超精 PML_8 (patch_res=1.05mm, sub_cells=5, 5e-5)
   按统一标准名义目标 J 与双频实测带宽公平终验
5. 新 Design B 统一单源权威表征（彻底消除表 2/表 3 数值差异）：
   - 单次 Fine PML_8 (enable_nf2ff=True, enable_current_dump=True) 输出 S11/Zin/VSWR + 2° 细密 2D/3D NF2FF +
     Ludwig-3 交叉极化 + 原始未裁剪辐射/总效率 + 表面电流
   - 完整 4 档固定 PML_8 纯网格加密序列（21.5万 / 28.4万 / 34.8万 / 49.7万）
   - Design A 4.90 GHz 表面电流对照 + Design B 去回缩 (Ln=0) 独立变量机理对照
"""
import os
import sys
import json
import time
import shutil
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    DATA_DIR, SIM_WORK_ROOT, VAR_NAMES, BOUNDS_LOW, BOUNDS_HIGH,
    INITIAL_DESIGN, F_EVAL_GHZ, BAND1_CENTER, BAND2_CENTER, FEED_R,
    repair_design, compute_cost_from_s11_vec, compute_objective,
)
from openems_driver import simulate_antenna, run_nf2ff
from surrogate_models import norm_u, ScalarGPR, PowerSpectrumGPR
from run_mf_ablation import eval_batch, select_hf_anchors, pso_minimize_lcb
from run_rigorous_supplements import run_controlled_mesh_sim
from postprocess_and_verify import extract_surface_current_h5, calc_hpbw_deg, write_matlab_reference_script

F_SUB_IDX = np.arange(0, len(F_EVAL_GHZ), 2)
F_SUB_GHZ = F_EVAL_GHZ[F_SUB_IDX]


def compute_robust_cost_from_s11_vec(freq_ghz: np.ndarray, s11_db_batch: np.ndarray,
                                     df_up_ghz: float = 0.030, df_dn_ghz: float = 0.020) -> np.ndarray:
    """
    频偏鲁棒极小极大复合目标 J_rob：
      J_rob = 0.50 * J_nom + 0.50 * max(J_shift_up(+30 MHz), J_shift_dn(-20 MHz))
    其中 s_up(f) = s(f - df_up) 模拟网格加密或工艺偏低介电引发的谐振上漂 (+30 MHz)，
    s_dn(f) = s(f + df_dn) 模拟介质偏厚/介电偏高引发的谐振下漂 (-20 MHz)。
    """
    s_arr = np.atleast_2d(np.asarray(s11_db_batch, dtype=float))
    f = np.asarray(freq_ghz, dtype=float)
    j0 = compute_cost_from_s11_vec(f, s_arr)

    # 向量化线性插值频移（统一处理 10 MHz 或 20 MHz 频点网格）
    def _shift_batch(shift_ghz):
        f_q = np.clip(f - shift_ghz, f[0], f[-1])
        idx_hi = np.searchsorted(f, f_q, side="right")
        idx_hi = np.clip(idx_hi, 1, len(f) - 1)
        idx_lo = idx_hi - 1
        w = (f_q - f[idx_lo]) / np.maximum(f[idx_hi] - f[idx_lo], 1e-12)
        return (1.0 - w)[None, :] * s_arr[:, idx_lo] + w[None, :] * s_arr[:, idx_hi]

    j_up = compute_cost_from_s11_vec(f, _shift_batch(+df_up_ghz))
    j_dn = compute_cost_from_s11_vec(f, _shift_batch(-df_dn_ghz))
    return 0.50 * j0 + 0.50 * np.maximum(j_up, j_dn)


class RobustDualChannelLFBase:
    """复用已有 65 组 LF 频谱，零额外全波仿真即可构建面向频偏鲁棒目标 J_rob 的双通道低保真基代理。"""

    def __init__(self, lf_ps: PowerSpectrumGPR, lf_sc_rob: ScalarGPR):
        self.lf_ps = lf_ps
        self.lf_sc_rob = lf_sc_rob

    def predict_cost(self, U: np.ndarray):
        _, _, _, s_db_samps = self.lf_ps.predict_spectrum(U)
        M, N, Nf = s_db_samps.shape
        j_samps = compute_robust_cost_from_s11_vec(
            self.lf_ps.freq_sub_ghz, s_db_samps.reshape(M * N, Nf)
        ).reshape(M, N)
        j_ps, sd_ps = np.mean(j_samps, axis=0), np.std(j_samps, axis=0)
        j_sc, sd_sc = self.lf_sc_rob.predict_cost(U)
        # 保守方差融合：考虑同源训练集正相关性 (相关系数近似 0.5 -> 0.5*sqrt(sd_ps^2 + sd_sc^2 + sd_ps*sd_sc))
        sd_hyb = 0.5 * np.sqrt(sd_ps ** 2 + sd_sc ** 2 + sd_ps * sd_sc)
        return 0.5 * (j_ps + j_sc), sd_hyb


class RobustAR1MultiFidelity:
    """面向 J_rob 的标量级自回归均值校正与残差高斯过程 (AR1 Co-Kriging)。"""

    def __init__(self, lf_base: RobustDualChannelLFBase, seed=700):
        self.lf_base = lf_base
        self.seed = seed
        self.rho_j = 1.0
        self.bias_j = 0.0
        self.delta_gp = None

    def fit(self, U_hf: np.ndarray, y_hf_rob: np.ndarray, rd=0):
        j_lf, _ = self.lf_base.predict_cost(U_hf)
        A = np.column_stack([j_lf, np.ones(len(j_lf))])
        coef, _, _, _ = np.linalg.lstsq(A, y_hf_rob, rcond=None)
        self.rho_j = float(np.clip(coef[0], 0.85, 1.15))
        self.bias_j = float(np.clip(coef[1], -8.0, 8.0))
        res = y_hf_rob - (self.rho_j * j_lf + self.bias_j)
        kern = (
            ConstantKernel(4.0, (1e-3, 120.0))
            * Matern(length_scale=0.18, length_scale_bounds=(0.03, 5.0), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 4.0))
        )
        self.delta_gp = GaussianProcessRegressor(
            kernel=kern, n_restarts_optimizer=4, normalize_y=False, random_state=self.seed + 100 + rd
        ).fit(U_hf, res)
        return self

    def predict_cost(self, U: np.ndarray):
        j_lf, sd_lf = self.lf_base.predict_cost(U)
        d_mu, d_sd = self.delta_gp.predict(U, return_std=True)
        return self.rho_j * j_lf + self.bias_j + d_mu, np.sqrt((self.rho_j * sd_lf) ** 2 + d_sd ** 2)


class RobustConstBiasMultiFidelity:
    """同预算对照模型：同一冻结 LF 基代理 + 仅常数偏置平移。"""

    def __init__(self, lf_base: RobustDualChannelLFBase):
        self.lf_base = lf_base
        self.bias = 0.0

    def fit(self, U_hf: np.ndarray, y_hf_rob: np.ndarray):
        j_lf, _ = self.lf_base.predict_cost(U_hf)
        self.bias = float(np.mean(y_hf_rob - j_lf))
        return self

    def predict_cost(self, U: np.ndarray):
        j_lf, sd_lf = self.lf_base.predict_cost(U)
        return j_lf + self.bias, sd_lf


def run_6rep_unified_js_cv(ab_npz):
    """Block 1: 6 种代理表征（含新增线性幅值 |Gamma(f)|）严格同口径 J_S 5 折 CV。"""
    print("\n================ [V7-BLOCK 1] 6-Representation Unified J_S 5-Fold CV (incl. |Gamma|) ================", flush=True)
    X_lf = ab_npz["X_lf"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    U_lf = norm_u(X_lf)
    true_sdb = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    y_js = compute_cost_from_s11_vec(F_SUB_GHZ, true_sdb)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    n = len(y_js)
    preds = {k: np.zeros(n) for k in ["log_db", "complex_ri", "linear_mag", "power_spec", "scalar", "hybrid"]}

    def _fit_pca_gp_fold(U_tr, U_te, Y_tr, back_fn, seed=42):
        mu = Y_tr.mean(axis=0)
        Yc = Y_tr - mu
        _, _, Vt = np.linalg.svd(Yc, full_matrices=False)
        k = min(12, Vt.shape[0], len(U_tr) - 2)
        Vk = Vt[:k]
        Ztr = Yc @ Vk.T
        Zmu = np.zeros((len(U_te), k))
        Zsd = np.zeros((len(U_te), k))
        for j in range(k):
            kern = (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(np.ones(U_tr.shape[1]) * 0.65, (0.08, 10.0), nu=2.5)
                + WhiteKernel(1e-4, (1e-6, 0.15))
            )
            gp = GaussianProcessRegressor(
                kernel=kern, n_restarts_optimizer=2 if j < 6 else 1, normalize_y=True, random_state=seed + j
            ).fit(U_tr, Ztr[:, j])
            Zmu[:, j], Zsd[:, j] = gp.predict(U_te, return_std=True)
        rng = np.random.default_rng(seed + 999)
        eps = rng.standard_normal((32, 1, k))
        Ys = (Zmu[None, :, :] + eps * Zsd[None, :, :]) @ Vk + mu
        sdbs = back_fn(Ys)
        M, N, Nf = sdbs.shape
        return compute_cost_from_s11_vec(F_SUB_GHZ, sdbs.reshape(M * N, Nf)).reshape(M, N).mean(axis=0)

    Y_db = np.clip(true_sdb, -45.0, -0.01)
    Y_ri = np.hstack([np.real(S_lf), np.imag(S_lf)])
    Y_mag = np.clip(np.abs(S_lf), 1e-4, 0.999999)
    Y_pw = np.clip(np.abs(S_lf) ** 2, 1e-5, 0.999999)

    for fold, (tr, te) in enumerate(kf.split(U_lf)):
        sg = ScalarGPR(n_restarts=3, random_state=42 + fold).fit(U_lf[tr], y_js[tr])
        preds["scalar"][te], _ = sg.predict_cost(U_lf[te])
        preds["log_db"][te] = _fit_pca_gp_fold(U_lf[tr], U_lf[te], Y_db[tr], lambda Y: np.clip(Y, -45.0, -0.01), 42 + fold)
        preds["complex_ri"][te] = _fit_pca_gp_fold(
            U_lf[tr], U_lf[te], Y_ri[tr],
            lambda Y: 20.0 * np.log10(np.clip(np.abs(Y[..., :len(F_SUB_GHZ)] + 1j * Y[..., len(F_SUB_GHZ):]), 1e-4, 0.999999)),
            42 + fold,
        )
        preds["linear_mag"][te] = _fit_pca_gp_fold(
            U_lf[tr], U_lf[te], Y_mag[tr],
            lambda Y: 20.0 * np.log10(np.clip(Y, 1e-4, 0.999999)),
            42 + fold,
        )
        preds["power_spec"][te] = _fit_pca_gp_fold(
            U_lf[tr], U_lf[te], Y_pw[tr],
            lambda Y: 10.0 * np.log10(np.clip(Y, 1e-4, 0.999999)),
            42 + fold,
        )
        preds["hybrid"][te] = 0.5 * (preds["scalar"][te] + preds["power_spec"][te])

    out = {}
    for k, p in preds.items():
        out[k] = {
            "r2": float(r2_score(y_js, p)),
            "rmse": float(np.sqrt(mean_squared_error(y_js, p))),
            "mae_all": float(mean_absolute_error(y_js, p)),
            "mae_init41": float(mean_absolute_error(y_js[:41], p[:41])),
            "mae_infill24": float(mean_absolute_error(y_js[41:], p[41:])),
            "spearman_all": float(spearmanr(y_js, p).statistic),
        }
        print(
            f"  [6-Rep J_S CV] {k:11s}: R2={out[k]['r2']:.4f} | RMSE={out[k]['rmse']:.3f} | "
            f"MAE={out[k]['mae_all']:.3f} (infill24={out[k]['mae_infill24']:.3f}) | Spearman={out[k]['spearman_all']:.4f}",
            flush=True,
        )
    return out


def run_direct_pso_65lf(seed=101):
    """Block 2: 同预算 65 LF 直接 PSO（1 经验初值 + 8 粒子 × 8 代 = 65 LF，与代理组预算严格相等）。"""
    print("\n================ [V7-BLOCK 2] Same-Budget Direct PSO (65 LF = 1 init + 8x8) ================", flush=True)
    rng = np.random.default_rng(seed)
    dim = len(BOUNDS_LOW)
    r0 = simulate_antenna(INITIAL_DESIGN, run_name="v7_dpso_init", fidelity="lf", num_threads=12, cleanup=True)
    best_x = np.array(r0["x"], dtype=float)
    best_cost = float(r0["cost"])
    all_costs = [best_cost]

    n_particles, n_gens = 8, 8
    pos = rng.random((n_particles, dim))
    pos[0] = norm_u(INITIAL_DESIGN)
    vel = rng.uniform(-0.18, 0.18, (n_particles, dim))
    pbest_pos = pos.copy()
    pbest_val = np.full(n_particles, np.inf)

    for g in range(n_gens):
        xs = [repair_design(BOUNDS_LOW + u * (BOUNDS_HIGH - BOUNDS_LOW)) for u in pos]
        pos = norm_u(np.array(xs))
        results = eval_batch(xs, f"v7_dpso65_g{g}", fidelity="lf", max_workers=4, threads_per_worker=6)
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
        print(f"  [Direct PSO 65LF] Gen {g+1}/{n_gens} (evals={len(all_costs)}): gen_best={vals.min():.2f} | best={best_cost:.2f}", flush=True)
        w = 0.72 - 0.30 * (g / max(n_gens - 1, 1))
        vel = w * vel + 1.5 * rng.random((n_particles, dim)) * (pbest_pos - pos) + 1.5 * rng.random((n_particles, dim)) * (gbest_pos - pos)
        vel = np.clip(vel, -0.25, 0.25)
        pos = np.clip(pos + vel, 0.0, 1.0)

    return {"costs": all_costs, "best_lf_cost": best_cost, "best_x": best_x.tolist()}


def _eval_fine_pair(xs, prefix):
    """2 路并行执行 Fine PML_8 (fidelity='hf', ~284k cells, 5e-5)。"""
    def _one(idx_x):
        i, xv = idx_x
        r = simulate_antenna(xv, run_name=f"{prefix}_{i}", fidelity="hf", num_threads=10, cleanup=True)
        r["j_rob"] = float(compute_robust_cost_from_s11_vec(r["freq_ghz"], r["s11_db"])[0]) + float(r["bs_penalty"])
        return r
    with ThreadPoolExecutor(max_workers=2) as ex:
        return list(ex.map(_one, enumerate(xs)))


def _pack_fine_record(fid, stage, r):
    m1 = (r["freq_ghz"] >= 3.20) & (r["freq_ghz"] <= 3.80)
    m2 = (r["freq_ghz"] >= 4.60) & (r["freq_ghz"] <= 5.30)
    return {
        "hf_id": fid, "stage": stage, "x": [float(v) for v in r["x"]],
        "n_cells": int(r["n_cells"]), "elapsed_s": float(r["elapsed_s"]),
        "j_nom": float(r["cost"]), "j_s11": float(r["cost_s11_only"]),
        "j_rob": float(r["j_rob"]), "bs_penalty": float(r["bs_penalty"]),
        "f1_dip_ghz": float(r["freq_ghz"][m1][int(np.argmin(r["s11_db"][m1]))]),
        "f2_dip_ghz": float(r["freq_ghz"][m2][int(np.argmin(r["s11_db"][m2]))]),
        "s11_b1_c": float(r["s11_b1_c"]), "s11_b1_max": float(r["s11_b1_max"]),
        "s11_b2_c": float(r["s11_b2_c"]), "s11_b2_max": float(r["s11_b2_max"]),
        "bw1_10_mhz": float(r["bw1_ghz"] * 1000), "bw2_10_mhz": float(r["bw2_ghz"] * 1000),
        "bw1_6_mhz": float(r["bw1_6db_ghz"] * 1000), "bw2_6_mhz": float(r["bw2_6db_ghz"] * 1000),
    }


def run_fine_robust_mf_controls(ab_npz):
    """Block 3: 升格至 Fine PML_8 (~284k) 的频偏鲁棒多保真闭环及同预算三方公平对照。"""
    print("\n================ [V7-BLOCK 3] Fine-PML8 Robust Multi-Fidelity Closed Loop (4 Anchors + 8 Fine HF) ================", flush=True)
    X_lf = ab_npz["X_lf"]
    y_lf = ab_npz["y_lf"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    U_lf = norm_u(X_lf)

    # 1. 零额外 LF 仿真构建面向 J_rob 的冻结双通道 LF 基代理
    sdb_lf = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    y_lf_rob = compute_robust_cost_from_s11_vec(F_SUB_GHZ, sdb_lf)
    lf_ps = PowerSpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=700).fit(U_lf, S_lf)
    lf_sc_rob = ScalarGPR(n_restarts=3, random_state=750).fit(U_lf, y_lf_rob)
    lf_base = RobustDualChannelLFBase(lf_ps, lf_sc_rob)

    # 2. 4 个共享 Fine PML_8 初始锚点（按 LF 优解分散度选取：3 个不同优解 + 1 个远端全局锚点）
    anchor_ids = select_hf_anchors(X_lf, y_lf, n_top=3, n_spread=1)
    print(f"  Running 4 shared Fine PML_8 anchors at LF indices {[i+1 for i in anchor_ids]}...", flush=True)
    anc_res = _eval_fine_pair([X_lf[anchor_ids[0]], X_lf[anchor_ids[1]]], "v7_anc_p0") + \
              _eval_fine_pair([X_lf[anchor_ids[2]], X_lf[anchor_ids[3]]], "v7_anc_p1")
    anc_X = [np.array(r["x"], dtype=float) for r in anc_res]
    anc_y_rob = [float(r["j_rob"]) for r in anc_res]
    anc_y_nom = [float(r["cost"]) for r in anc_res]
    anc_recs = [_pack_fine_record(i + 1, "anchor", r) for i, r in enumerate(anc_res)]
    for i, (aid, r) in enumerate(zip(anchor_ids, anc_res)):
        print(
            f"    Fine Anchor #{i+1} (LF#{aid+1}): J_nom={r['cost']:+6.2f}, J_rob={r['j_rob']:+6.2f} | "
            f"B1={r['s11_b1_c']:6.2f}(max {r['s11_b1_max']:5.2f}) | B2={r['s11_b2_c']:6.2f}(max {r['s11_b2_max']:5.2f})",
            flush=True,
        )

    tr_radii = [0.10, 0.075, 0.050, 0.030]
    kappas = [0.80, 0.55, 0.30, 0.10]

    # ---------- Control A: TR-Random (+8 Fine PML_8) ----------
    print("  --- [Control A] TR-Random (4 shared Fine anchors + 8 Fine PML_8) ---", flush=True)
    rng_r = np.random.default_rng(801)
    X_tr, yr_tr, yn_tr = [x.copy() for x in anc_X], list(anc_y_rob), list(anc_y_nom)
    recs_tr = list(anc_recs)
    for rd in range(4):
        U_cur = norm_u(np.array(X_tr))
        u_best = U_cur[int(np.argmin(yr_tr))]
        rad = tr_radii[rd]
        pair_x = []
        for slot, (rm, dm) in enumerate([(1.0, 0.008), (1.35, 0.014)]):
            reff = min(0.18, rad * rm)
            lo_u, hi_u = np.clip(u_best - reff, 0.0, 1.0), np.clip(u_best + reff, 0.0, 1.0)
            U_ref = U_cur if slot == 0 else np.vstack([U_cur, norm_u(pair_x[0])[None, :]])
            cand = None
            for _ in range(200):
                xt = repair_design(BOUNDS_LOW + (lo_u + rng_r.random(len(BOUNDS_LOW)) * (hi_u - lo_u)) * (BOUNDS_HIGH - BOUNDS_LOW))
                if np.min(np.linalg.norm(U_ref - norm_u(xt)[None, :], axis=1)) >= dm:
                    cand = xt; break
            pair_x.append(cand if cand is not None else repair_design(BOUNDS_LOW + (lo_u + rng_r.random(len(BOUNDS_LOW)) * (hi_u - lo_u)) * (BOUNDS_HIGH - BOUNDS_LOW)))
        res_p = _eval_fine_pair(pair_x, f"v7_tr_r{rd}")
        for r in res_p:
            X_tr.append(np.array(r["x"], dtype=float)); yr_tr.append(float(r["j_rob"])); yn_tr.append(float(r["cost"]))
            recs_tr.append(_pack_fine_record(len(yr_tr), f"tr_r{rd+1}", r))
        print(f"    [TR-Random Rd {rd+1}/4] J_rob={[round(r['j_rob'],2) for r in res_p]} (J_nom={[round(r['cost'],2) for r in res_p]}) | best_rob={min(yr_tr):.2f}", flush=True)

    # ---------- Control B: MF-ConstBias (+8 Fine PML_8) ----------
    print("  --- [Control B] MF-ConstBias (4 shared Fine anchors + 8 Fine PML_8) ---", flush=True)
    cb_mod = RobustConstBiasMultiFidelity(lf_base)
    X_cb, yr_cb, yn_cb = [x.copy() for x in anc_X], list(anc_y_rob), list(anc_y_nom)
    recs_cb = list(anc_recs)
    for rd in range(4):
        U_cur, y_cur = norm_u(np.array(X_cb)), np.array(yr_cb, dtype=float)
        cb_mod.fit(U_cur, y_cur)
        u_best = U_cur[int(np.argmin(y_cur))]
        rad = tr_radii[rd]
        x1, m1, s1 = pso_minimize_lcb(cb_mod, U_cur, kappa=0.0, d_min=0.008, seed=700 + 10 * rd + 1, tr_center=u_best, tr_radius=rad)
        U_aug = np.vstack([U_cur, norm_u(x1)[None, :]])
        x2, m2, s2 = pso_minimize_lcb(cb_mod, U_aug, kappa=kappas[rd], d_min=0.014, seed=700 + 10 * rd + 2, tr_center=u_best, tr_radius=min(0.18, rad * 1.35))
        res_p = _eval_fine_pair([x1, x2], f"v7_cb_r{rd}")
        for r, pm, ps in zip(res_p, [m1, m2], [s1, s2]):
            X_cb.append(np.array(r["x"], dtype=float)); yr_cb.append(float(r["j_rob"])); yn_cb.append(float(r["cost"]))
            rec = _pack_fine_record(len(yr_cb), f"cb_r{rd+1}", r)
            rec["pred_mu"], rec["pred_sd"] = float(pm), float(ps)
            recs_cb.append(rec)
        print(f"    [MF-ConstBias Rd {rd+1}/4] b={cb_mod.bias:+.2f} | J_rob={[round(r['j_rob'],2) for r in res_p]} (J_nom={[round(r['cost'],2) for r in res_p]}) | best_rob={min(yr_cb):.2f}", flush=True)

    # ---------- Proposed: MF-AR1-GP (+8 Fine PML_8, Robust AR1 Co-Kriging) ----------
    print("  --- [Proposed] MF-AR1-GP (4 shared Fine anchors + 8 Fine PML_8, Robust AR1 Co-Kriging) ---", flush=True)
    ar1_mod = RobustAR1MultiFidelity(lf_base, seed=700)
    X_ar, yr_ar, yn_ar = [x.copy() for x in anc_X], list(anc_y_rob), list(anc_y_nom)
    recs_ar = list(anc_recs)
    online_rounds = []
    for rd in range(4):
        U_cur, y_cur = norm_u(np.array(X_ar)), np.array(yr_ar, dtype=float)
        ar1_mod.fit(U_cur, y_cur, rd=rd)
        # 同步记录在线常数偏置预测以便做无未来泄漏三方前向对比
        j_lf_cur, _ = lf_base.predict_cost(U_cur)
        b_cb_onl = float(np.mean(y_cur - j_lf_cur))

        u_best = U_cur[int(np.argmin(y_cur))]
        rad = tr_radii[rd]
        x1, m1, s1 = pso_minimize_lcb(ar1_mod, U_cur, kappa=0.0, d_min=0.008, seed=700 + 10 * rd + 1, tr_center=u_best, tr_radius=rad)
        U_aug = np.vstack([U_cur, norm_u(x1)[None, :]])
        x2, m2, s2 = pso_minimize_lcb(ar1_mod, U_aug, kappa=kappas[rd], d_min=0.014, seed=700 + 10 * rd + 2, tr_center=u_best, tr_radius=min(0.18, rad * 1.35))
        U_new = norm_u(np.array([x1, x2]))
        j_lf_new, _ = lf_base.predict_cost(U_new)
        cb_new = j_lf_new + b_cb_onl

        res_p = _eval_fine_pair([x1, x2], f"v7_ar1_r{rd}")
        for r, pm, ps in zip(res_p, [m1, m2], [s1, s2]):
            X_ar.append(np.array(r["x"], dtype=float)); yr_ar.append(float(r["j_rob"])); yn_ar.append(float(r["cost"]))
            rec = _pack_fine_record(len(yr_ar), f"ar1_r{rd+1}", r)
            rec["pred_mu"], rec["pred_sd"] = float(pm), float(ps)
            recs_ar.append(rec)
        online_rounds.append({
            "round": rd + 1, "n_train": len(U_cur), "rho_j": ar1_mod.rho_j, "bias_j": ar1_mod.bias_j, "const_bias": b_cb_onl,
            "true_rob": [float(r["j_rob"]) for r in res_p],
            "lf_pred": j_lf_new.tolist(), "cb_pred": cb_new.tolist(), "ar1_pred": [float(m1), float(m2)],
        })
        print(
            f"    [MF-AR1-GP Rd {rd+1}/4] rho={ar1_mod.rho_j:.3f}, b={ar1_mod.bias_j:+.2f} | "
            f"J_rob={[round(r['j_rob'],2) for r in res_p]} (pred {[round(m1,2), round(m2,2)]}) | "
            f"J_nom={[round(r['cost'],2) for r in res_p]} | best_rob={min(yr_ar):.2f}",
            flush=True,
        )

    # 3. 完整 12 点 & 局部 (J_rob < 10) LOOCV + 8 点在线无泄漏前向误差统计
    U_all12 = norm_u(np.array(X_ar))
    y_all12 = np.array(yr_ar, dtype=float)
    j_lf_all12, _ = lf_base.predict_cost(U_all12)
    y_cb_loo = np.zeros(12)
    y_ar1_loo = np.zeros(12)
    for i in range(12):
        mk = np.arange(12) != i
        y_cb_loo[i] = j_lf_all12[i] + float(np.mean(y_all12[mk] - j_lf_all12[mk]))
        mod_i = RobustAR1MultiFidelity(lf_base, seed=700).fit(U_all12[mk], y_all12[mk], rd=i)
        mu_i, _ = mod_i.predict_cost(U_all12[i:i + 1])
        y_ar1_loo[i] = float(mu_i[0])

    def _m(yt, yp):
        return {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)),
        }

    m_loc = y_all12 < 10.0
    t_onl = [v for r in online_rounds for v in r["true_rob"]]
    lf_onl = [v for r in online_rounds for v in r["lf_pred"]]
    cb_onl = [v for r in online_rounds for v in r["cb_pred"]]
    ar_onl = [v for r in online_rounds for v in r["ar1_pred"]]
    fine_ar1_fit = RobustAR1MultiFidelity(lf_base, seed=700).fit(U_all12, y_all12, rd=99)

    hf_audit = {
        "y_true_rob": y_all12.tolist(), "y_true_nom": yn_ar,
        "y_lf_pred": j_lf_all12.tolist(), "y_cb_loo": y_cb_loo.tolist(), "y_ar1_loo": y_ar1_loo.tolist(),
        "full12_rho_j": fine_ar1_fit.rho_j, "full12_bias_j": fine_ar1_fit.bias_j,
        "all12_lf": _m(y_all12, j_lf_all12), "all12_cb": _m(y_all12, y_cb_loo), "all12_ar1": _m(y_all12, y_ar1_loo),
        "local_mask_count": int(np.sum(m_loc)),
        "local_lf": _m(y_all12[m_loc], j_lf_all12[m_loc]),
        "local_cb": _m(y_all12[m_loc], y_cb_loo[m_loc]),
        "local_ar1": _m(y_all12[m_loc], y_ar1_loo[m_loc]),
        "online_rounds": online_rounds,
        "online8_lf": _m(t_onl, lf_onl), "online8_cb": _m(t_onl, cb_onl), "online8_ar1": _m(t_onl, ar_onl),
    }
    print(
        f"  [Fine-PML8 HF Audit] All12 MAE: LF={hf_audit['all12_lf']['mae']:.2f}, CB={hf_audit['all12_cb']['mae']:.2f}, AR1={hf_audit['all12_ar1']['mae']:.2f} | "
        f"Local({hf_audit['local_mask_count']}) MAE: LF={hf_audit['local_lf']['mae']:.2f}, CB={hf_audit['local_cb']['mae']:.2f}, AR1={hf_audit['local_ar1']['mae']:.2f} | "
        f"Online8 MAE: LF={hf_audit['online8_lf']['mae']:.2f}, CB={hf_audit['online8_cb']['mae']:.2f}, AR1={hf_audit['online8_ar1']['mae']:.2f}",
        flush=True,
    )

    def _best(X_l, yr_l, yn_l, recs):
        bi = int(np.argmin(yr_l))
        return {"best_idx": bi + 1, "best_x": X_l[bi].tolist(), "best_j_rob": float(yr_l[bi]), "best_j_nom": float(yn_l[bi]), "records": recs}

    return {
        "anchor_lf_ids": [i + 1 for i in anchor_ids],
        "tr_random": _best(X_tr, yr_tr, yn_tr, recs_tr),
        "mf_const_bias": _best(X_cb, yr_cb, yn_cb, recs_cb),
        "mf_ar1_gp": _best(X_ar, yr_ar, yn_ar, recs_ar),
        "hf_audit": hf_audit,
    }


def extract_ludwig3_patterns(nf2d, eff_db):
    """按 IEEE Std 145 Ludwig-3 定义提取 x 极化天线的 E/H 面共极化与交叉极化增益方向图。"""
    th_deg = nf2d["theta_deg"]
    ph_deg = nf2d["phi_deg"]  # [0, 90]
    eth = nf2d["E_theta"]
    eph = nf2d["E_phi"]
    g_tot = nf2d["D_dBi"] + eff_db

    ph_rad = np.deg2rad(ph_deg)[None, :]
    e_co = eth * np.cos(ph_rad) - eph * np.sin(ph_rad)
    e_xp = eth * np.sin(ph_rad) + eph * np.cos(ph_rad)
    p_tot = np.maximum(np.abs(eth) ** 2 + np.abs(eph) ** 2, 1e-30)
    g_co = g_tot + 10.0 * np.log10(np.maximum(np.abs(e_co) ** 2 / p_tot, 1e-8))
    g_xp = g_tot + 10.0 * np.log10(np.maximum(np.abs(e_xp) ** 2 / p_tot, 1e-8))
    return g_tot, g_co, g_xp


def run_blind_497k_and_authoritative_char(ab_sum, dpso65, fine_mf):
    """
    Block 4:
    1) 6 组冻结冠军统一在 Fine PML_8 (284k) 与 独立盲测 49.7 万超精 PML_8 (1.05mm, sub_cells=5, 5e-5) 上公平评测
    2) 新 Design B (MF-AR1-GP 冠军) 单源权威 Fine PML_8 (NF2FF 2° 细密 2D/3D + Ludwig-3 交叉极化 + 表面电流)
    3) 新 Design B 完整 4 档固定 PML_8 纯网格加密 (21.5万 / 28.4万 / 34.8万 / 49.7万)
    4) Design A 4.90 GHz 表面电流对照 + Design B 去回缩 (Ln=0) 独立变量物理对照
    """
    print("\n================ [V7-BLOCK 4] Independent Blind 497k Ultra-Fine Verification & Authoritative Characterization ================", flush=True)
    champs_x = {
        "direct_pso_65lf":   dpso65["best_x"],
        "scalar_gpr_65lf":   ab_sum["ablation_champions"]["scalar_gpr_sapso"]["x"],
        "ps_gpr_65lf":       ab_sum["ablation_champions"]["cs_gpr_sapso"]["x"],
        "tr_random_12hf":    fine_mf["tr_random"]["best_x"],
        "mf_const_bias_12hf": fine_mf["mf_const_bias"]["best_x"],
        "mf_ar1_gp_12hf":    fine_mf["mf_ar1_gp"]["best_x"],
    }

    # 1. 新 Design B 单源权威 Fine PML_8 仿真（表 2、表 3、图 5、图 6、图 7 严格共用同一次仿真，零差异！）
    x_new_b = champs_x["mf_ar1_gp_12hf"]
    print("  1) Running single-source authoritative Fine PML_8 (NF2FF + Surface Current) on NEW Design B...", flush=True)
    f_targets_hz = [BAND1_CENTER * 1e9, BAND2_CENTER * 1e9]
    res_b_auth = simulate_antenna(
        x_new_b, run_name="v7_design_b_auth_hf", fidelity="hf",
        enable_nf2ff=True, nf2ff_freqs_hz=f_targets_hz,
        enable_current_dump=True, dump_freqs_hz=f_targets_hz,
        num_threads=16, cleanup=False,
    )
    res_b_auth["j_rob"] = float(compute_robust_cost_from_s11_vec(res_b_auth["freq_ghz"], res_b_auth["s11_db"])[0]) + float(res_b_auth["bs_penalty"])
    print(
        f"     [Auth Fine B] cells={res_b_auth['n_cells']:,} ({res_b_auth['elapsed_s']:.1f}s) | "
        f"J_nom={res_b_auth['cost']:+.2f}, J_rob={res_b_auth['j_rob']:+.2f} | "
        f"B1={res_b_auth['s11_b1_c']:.2f} (max {res_b_auth['s11_b1_max']:.2f}, BW10={res_b_auth['bw1_ghz']*1000:.0f}) | "
        f"B2={res_b_auth['s11_b2_c']:.2f} (max {res_b_auth['s11_b2_max']:.2f}, BW10={res_b_auth['bw2_ghz']*1000:.0f})",
        flush=True,
    )

    # 2° 细密 2D + 2°x5° 细密 3D NF2FF（彻底消除 3D 峰值 < 主切面峰值矛盾，并提取 Ludwig-3 交叉极化！）
    sim_dir_b = res_b_auth["sim_dir"]
    theta_2d = np.arange(-180.0, 181.0, 2.0)
    phi_2d = np.array([0.0, 90.0])
    theta_3d = np.arange(0.0, 181.0, 2.0)
    phi_3d = np.arange(0.0, 361.0, 5.0)
    i_th0 = int(np.argmin(np.abs(theta_2d - 0.0)))
    i_th180 = int(np.argmin(np.abs(theta_2d - 180.0)))

    nf_b = {}
    pat_arrays = {"theta_2d": theta_2d, "theta_3d": theta_3d, "phi_3d": phi_3d}
    for lbl, fhz in [("3p5", 3.50e9), ("4p9", 4.90e9)]:
        nf2d = run_nf2ff(sim_dir_b, fhz, theta_2d, phi_2d, out_name=f"nf2ff_2d_{lbl}")
        nf3d = run_nf2ff(sim_dir_b, fhz, theta_3d, phi_3d, out_name=f"nf2ff_3d_{lbl}")
        idx_f = int(np.argmin(np.abs(res_b_auth["freq_ghz"] - fhz / 1e9)))
        p_acc = float(res_b_auth["p_acc"][idx_f])
        p_rad = float(nf2d["Prad"])
        s11_sq = float(np.abs(res_b_auth["s11_complex"][idx_f]) ** 2)
        rad_eff = float(p_rad / max(p_acc, 1e-30))
        tot_eff = float(rad_eff * (1.0 - s11_sq))
        eff_db = 10.0 * np.log10(max(rad_eff, 1e-4))
        tot_db = 10.0 * np.log10(max(tot_eff, 1e-4))

        g_tot, g_co, g_xp = extract_ludwig3_patterns(nf2d, eff_db)
        g_3d = nf3d["D_dBi"] + eff_db
        g2d_peak = float(np.max(g_tot))
        g3d_peak = float(np.max(g_3d))
        g0 = float(g_tot[i_th0, 0])
        rg0 = float(nf2d["D_dBi"][i_th0, 0] + tot_db)
        g_back = float(g_tot[i_th180, 0])
        fbr = float(g0 - g_back)
        th_pk_e, hpbw_e = calc_hpbw_deg(theta_2d, g_tot[:, 0])
        th_pk_h, hpbw_h = calc_hpbw_deg(theta_2d, g_tot[:, 1])

        # 主瓣内（|theta|<=30°）与法向（0°）交叉极化鉴别度 XPD
        xpd_0_e = float(g_co[i_th0, 0] - g_xp[i_th0, 0])
        xpd_0_h = float(g_co[i_th0, 1] - g_xp[i_th0, 1])
        m30 = np.abs(theta_2d) <= 30.0
        xp_max_e30 = float(np.max(g_xp[m30, 0]))
        xp_max_h30 = float(np.max(g_xp[m30, 1]))

        nf_b[lbl] = {
            "freq_ghz": fhz / 1e9, "Prad_W": p_rad, "Pacc_W": p_acc,
            "rad_eff_pct": rad_eff * 100.0, "tot_eff_pct": tot_eff * 100.0,
            "gain_2d_peak_dBi": g2d_peak, "gain_3d_peak_dBi": g3d_peak,
            "G0_dBi": g0, "RG0_dBi": rg0, "FBR_dB": fbr,
            "E_peak_deg": th_pk_e, "E_HPBW_deg": hpbw_e, "H_peak_deg": th_pk_h, "H_HPBW_deg": hpbw_h,
            "XPD_0deg_E_dB": xpd_0_e, "XPD_0deg_H_dB": xpd_0_h,
            "Xpol_max_E_30deg_dBi": xp_max_e30, "Xpol_max_H_30deg_dBi": xp_max_h30,
        }
        pat_arrays[f"G_e_{lbl}"] = g_tot[:, 0]; pat_arrays[f"G_h_{lbl}"] = g_tot[:, 1]
        pat_arrays[f"Gco_e_{lbl}"] = g_co[:, 0]; pat_arrays[f"Gxp_e_{lbl}"] = g_xp[:, 0]
        pat_arrays[f"Gco_h_{lbl}"] = g_co[:, 1]; pat_arrays[f"Gxp_h_{lbl}"] = g_xp[:, 1]
        pat_arrays[f"G_3d_{lbl}"] = g_3d
        print(
            f"     [NF2FF {lbl}] 2D_peak={g2d_peak:.2f}, 3D_peak={g3d_peak:.2f} dBi | G0={g0:+.2f} (RG0={rg0:+.2f}) dBi | "
            f"FBR={fbr:.1f} dB | RadEff={rad_eff*100:.2f}%, TotEff={tot_eff*100:.2f}% | "
            f"XPD(0°)={min(xpd_0_e, xpd_0_h):.1f} dB, Xpol(|θ|<=30° E/H)={xp_max_e30:.1f}/{xp_max_h30:.1f} dBi",
            flush=True,
        )

    cur_b = extract_surface_current_h5(os.path.join(sim_dir_b, "patch_J_fd.h5"))
    cur_keys_b = sorted(cur_b["fields"].keys())

    # 2. 其余 5 组冠军在 Fine PML_8 (284k) 上的统一评测（与 New Design B 同标准）
    print("  2) Evaluating remaining 5 champions on Fine PML_8 (~284k)...", flush=True)
    fine_6 = {"mf_ar1_gp_12hf": _pack_fine_record(1, "auth_fine", res_b_auth)}
    fine_s11 = {"mf_ar1_gp_12hf": res_b_auth["s11_db"].astype(float)}
    other_names = ["direct_pso_65lf", "scalar_gpr_65lf", "ps_gpr_65lf", "tr_random_12hf", "mf_const_bias_12hf"]
    for idx_start in range(0, len(other_names), 2):
        batch_names = other_names[idx_start:idx_start + 2]
        res_p = _eval_fine_pair([champs_x[nm] for nm in batch_names], f"v7_fin6_{idx_start}")
        for nm, r in zip(batch_names, res_p):
            fine_6[nm] = _pack_fine_record(1, "fine_verify", r)
            fine_s11[nm] = r["s11_db"].astype(float)
            frec = fine_6[nm]
            print(
                f"     [Fine 284k] {nm:20s}: J_nom={frec['j_nom']:+6.2f}, J_rob={frec['j_rob']:+6.2f} | "
                f"B1={frec['s11_b1_c']:6.2f}/{frec['s11_b1_max']:5.2f} | B2={frec['s11_b2_c']:6.2f}/{frec['s11_b2_max']:5.2f} (f2={frec['f2_dip_ghz']:.2f})",
                flush=True,
            )

    # 3. 全部 6 组冻结冠军统一进入未参与搜索的 49.7 万超精 PML_8 独立盲测！
    print("  3) Independent BLIND verification of ALL 6 frozen champions on 497k Ultra-Fine PML_8...", flush=True)
    ultra_6 = {}
    ultra_s11 = {}
    all_names = ["direct_pso_65lf", "scalar_gpr_65lf", "ps_gpr_65lf", "tr_random_12hf", "mf_const_bias_12hf", "mf_ar1_gp_12hf"]
    for nm in all_names:
        rm = run_controlled_mesh_sim(champs_x[nm], f"v7_ultra_{nm}", 1.05, 3.2, 0.50, num_threads=16)
        rm["x"] = [float(v) for v in champs_x[nm]]
        rm["j_rob"] = float(compute_robust_cost_from_s11_vec(rm["freq_ghz"], rm["s11_db"])[0]) + float(rm["bs_penalty"])
        ultra_6[nm] = _pack_fine_record(1, "ultra_497k", rm)
        ultra_s11[nm] = rm["s11_db"].astype(float)
        u = ultra_6[nm]
        print(
            f"     [BLIND 497k] {nm:20s}: cells={u['n_cells']:,} ({u['elapsed_s']:.1f}s) | "
            f"J_nom={u['j_nom']:+6.2f} | B1={u['s11_b1_c']:6.2f}/{u['s11_b1_max']:5.2f} (BW10={u['bw1_10_mhz']:3.0f}) | "
            f"B2={u['s11_b2_c']:6.2f}/{u['s11_b2_max']:5.2f} (BW10={u['bw2_10_mhz']:3.0f}, f2={u['f2_dip_ghz']:.2f})",
            flush=True,
        )

    # 4. 新 Design B 完整 4 档固定 PML_8 纯网格加密 (21.5万 / 28.4万标准精 / 34.8万 / 49.7万)
    print("  4) Running complete 4-tier fixed-PML8 mesh refinement on NEW Design B...", flush=True)
    mesh4 = {}
    mesh4_s11 = {}
    for tag, p_res, a_res, mg in [("fixed_coarse_215k", 1.75, 4.2, 0.80), ("fixed_fine_348k", 1.35, 3.8, 0.65)]:
        rm = run_controlled_mesh_sim(x_new_b, f"v7_m4_{tag}", p_res, a_res, mg, num_threads=16)
        rm["x"] = [float(v) for v in x_new_b]
        rm["j_rob"] = float(compute_robust_cost_from_s11_vec(rm["freq_ghz"], rm["s11_db"])[0]) + float(rm["bs_penalty"])
        mesh4[tag] = _pack_fine_record(1, tag, rm)
        mesh4_s11[tag] = rm["s11_db"].astype(float)
        print(f"     [Mesh4 {tag}] cells={mesh4[tag]['n_cells']:,} | J_nom={mesh4[tag]['j_nom']:+.2f} | f1={mesh4[tag]['f1_dip_ghz']:.2f}, f2={mesh4[tag]['f2_dip_ghz']:.2f}", flush=True)
    mesh4["std_fine_284k"] = fine_6["mf_ar1_gp_12hf"]
    mesh4["fixed_ultra_497k"] = ultra_6["mf_ar1_gp_12hf"]
    mesh4_s11["std_fine_284k"] = fine_s11["mf_ar1_gp_12hf"]
    mesh4_s11["fixed_ultra_497k"] = ultra_s11["mf_ar1_gp_12hf"]

    # 5. Design A 4.90 GHz 表面电流提取（补齐图 6 物理机理直接对照！）
    print("  5) Extracting Design A 4.90 GHz surface current for Fig. 6 three-panel comparison...", flush=True)
    with open(os.path.join(DATA_DIR, "design_a_unconstrained", "final_verification_metrics.json"), "r", encoding="utf-8") as f:
        ma = json.load(f)
    x_a_vec = [ma["x_opt"][k] for k in ["Lp", "Wp", "Ls", "Ws", "Wt", "xf"]]
    res_a_cur = simulate_antenna(
        x_a_vec, run_name="v7_design_a_cur49", fidelity="hf",
        enable_current_dump=True, dump_freqs_hz=[4.90e9], num_threads=16, cleanup=False,
    )
    cur_a = extract_surface_current_h5(os.path.join(res_a_cur["sim_dir"], "patch_J_fd.h5"))
    cur_key_a = sorted(cur_a["fields"].keys())[0]
    shutil.rmtree(res_a_cur["sim_dir"], ignore_errors=True)
    print(f"     [Design A 4.90 GHz Current] grid=({len(cur_a['x_mm'])}, {len(cur_a['y_mm'])}) extracted cleanly!", flush=True)

    # 6. 物理机理单变量剥离实验：Design B 保持完全相同外形与馈点，仅令 Ln = 0（绕过 repair_design 6D 边界裁剪，保持严格单变量！）
    print("  6) Running Ln=0 single-factor disentanglement check (exact same Wp, Lp, Ls, Ws, Wt, xf; Ln=0)...", flush=True)
    from openems_driver import write_openems_xml, OPENEMS_BIN, parse_lumped_port
    import subprocess
    x_ln0_7d = [x_new_b[0], x_new_b[1], x_new_b[2], x_new_b[3], x_new_b[4], 0.0, x_new_b[6]]
    sdir_ln0 = os.path.join(SIM_WORK_ROOT, "v7_ln0_exact")
    if os.path.exists(sdir_ln0):
        shutil.rmtree(sdir_ln0, ignore_errors=True)
    os.makedirs(sdir_ln0, exist_ok=True)
    write_openems_xml(
        os.path.join(sdir_ln0, "sim.xml"), x_ln0_7d, fidelity="hf",
        enable_nf2ff=True, nf2ff_freqs_hz=[3.50e9, 4.90e9],
    )
    proc_ln0 = subprocess.run([OPENEMS_BIN, "sim.xml", "--numThreads=16"], cwd=sdir_ln0, capture_output=True, text=True, timeout=600)
    if proc_ln0.returncode != 0:
        raise RuntimeError(f"Ln=0 openEMS failed: {proc_ln0.stdout[-500:]}")
    pr_ln0 = parse_lumped_port(sdir_ln0, F_EVAL_GHZ, FEED_R)
    ob_ln0 = compute_objective(pr_ln0["freq_ghz"], pr_ln0["s11_db"], pr_ln0["broadside_metrics"])
    res_ln0 = {**pr_ln0, **ob_ln0, "sim_dir": sdir_ln0}
    nf_ln0_49 = run_nf2ff(res_ln0["sim_dir"], 4.90e9, theta_2d, phi_2d, out_name="nf2ff_ln0_49")
    idx_49 = int(np.argmin(np.abs(res_ln0["freq_ghz"] - 4.90)))
    eff_ln0 = float(nf_ln0_49["Prad"] / max(float(res_ln0["p_acc"][idx_49]), 1e-30))
    g0_ln0_49 = float(nf_ln0_49["D_dBi"][i_th0, 0] + 10.0 * np.log10(max(eff_ln0, 1e-4)))
    gpk_ln0_49 = float(np.max(nf_ln0_49["D_dBi"]) + 10.0 * np.log10(max(eff_ln0, 1e-4)))
    m2_ln0 = (res_ln0["freq_ghz"] >= 4.0) & (res_ln0["freq_ghz"] <= 5.6)
    f2_ln0 = float(res_ln0["freq_ghz"][m2_ln0][int(np.argmin(res_ln0["s11_db"][m2_ln0]))])
    s2_ln0_dip = float(np.min(res_ln0["s11_db"][m2_ln0]))
    ln0_summary = {
        "x_7d_ln0": x_ln0_7d, "s11_3p5_db": float(res_ln0["s11_b1_c"]), "s11_4p9_db": float(res_ln0["s11_b2_c"]),
        "f2_dip_ghz": f2_ln0, "s2_dip_db": s2_ln0_dip,
        "G0_4p9_dBi": g0_ln0_49, "Gpk_4p9_dBi": gpk_ln0_49, "H_dip_4p9_dB": float(gpk_ln0_49 - g0_ln0_49),
    }
    shutil.rmtree(res_ln0["sim_dir"], ignore_errors=True)
    print(
        f"     [Ln=0 Disentanglement] 3.50GHz S11={ln0_summary['s11_3p5_db']:.2f} dB, 4.90GHz S11={ln0_summary['s11_4p9_db']:.2f} dB "
        f"(f2 shifts to {f2_ln0:.2f} GHz, {s2_ln0_dip:.2f} dB), 4.90GHz G0={g0_ln0_49:+.2f} dBi (peak {gpk_ln0_49:.2f}, dip {ln0_summary['H_dip_4p9_dB']:.1f} dB)",
        flush=True,
    )

    # 7. 更新 MATLAB 参考脚本使其与最新 Design B 最优尺寸 100% 一致
    write_matlab_reference_script(x_new_b)

    # 8. 同时用最新 Design B 更新粗网格 MUR 与经验初始 Fine 参考（保证图 5 / 表 3 全部闭环一致）
    res_init_hf = simulate_antenna(INITIAL_DESIGN, run_name="v7_init_hf", fidelity="hf", num_threads=16, cleanup=True)

    return {
        "new_design_b_x": {n: float(v) for n, v in zip(VAR_NAMES, x_new_b)},
        "new_design_b_area_mm2": float(x_new_b[0] * x_new_b[1]),
        "new_design_b_auth_fine": fine_6["mf_ar1_gp_12hf"],
        "new_design_b_farfield": nf_b,
        "init_fine": {
            "s11_b1_c": float(res_init_hf["s11_b1_c"]), "s11_b2_c": float(res_init_hf["s11_b2_c"]),
            "cost": float(res_init_hf["cost"]),
        },
        "fine_6_champions": fine_6,
        "blind_ultra_497k_champions": ultra_6,
        "mesh4_fixed_pml8": mesh4,
        "ln0_disentanglement": ln0_summary,
        "npz_pack": {
            "freq_ghz": F_EVAL_GHZ,
            "x_opt_b": np.array(x_new_b, dtype=float),
            "x_opt_a": np.array(x_a_vec, dtype=float),
            "s11_init_db": res_init_hf["s11_db"].astype(float),
            "s11_opt_db": res_b_auth["s11_db"].astype(float),
            "zin_opt_re": np.real(res_b_auth["z_in"]).astype(float),
            "zin_opt_im": np.imag(res_b_auth["z_in"]).astype(float),
            "vswr_opt": res_b_auth["vswr"].astype(float),
            **{f"fine_s11_{k}": v for k, v in fine_s11.items()},
            **{f"ultra_s11_{k}": v for k, v in ultra_s11.items()},
            **{f"mesh4_s11_{k}": v for k, v in mesh4_s11.items()},
            **pat_arrays,
            "cur_b_x": cur_b["x_mm"], "cur_b_y": cur_b["y_mm"],
            "cur_b_Jmag_3p5": cur_b["fields"][cur_keys_b[0]]["Jmag"],
            "cur_b_Jx_3p5": cur_b["fields"][cur_keys_b[0]]["Jx_real"],
            "cur_b_Jy_3p5": cur_b["fields"][cur_keys_b[0]]["Jy_real"],
            "cur_b_Jmag_4p9": cur_b["fields"][cur_keys_b[-1]]["Jmag"],
            "cur_b_Jx_4p9": cur_b["fields"][cur_keys_b[-1]]["Jx_real"],
            "cur_b_Jy_4p9": cur_b["fields"][cur_keys_b[-1]]["Jy_real"],
            "cur_a_x": cur_a["x_mm"], "cur_a_y": cur_a["y_mm"],
            "cur_a_Jmag_4p9": cur_a["fields"][cur_key_a]["Jmag"],
            "cur_a_Jx_4p9": cur_a["fields"][cur_key_a]["Jx_real"],
            "cur_a_Jy_4p9": cur_a["fields"][cur_key_a]["Jy_real"],
        },
    }


def main():
    t0 = time.perf_counter()
    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"), allow_pickle=True)
    with open(os.path.join(DATA_DIR, "ablation_summary_v5.json"), "r", encoding="utf-8") as f:
        ab_sum = json.load(f)

    ckpt_dir = os.path.join(SIM_WORK_ROOT, "v7_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    p_b1 = os.path.join(ckpt_dir, "b1_cv6.json")
    p_b2 = os.path.join(ckpt_dir, "b2_dpso65.json")
    p_b3 = os.path.join(ckpt_dir, "b3_fine_mf.json")

    if os.path.exists(p_b1):
        cv6 = json.load(open(p_b1, "r", encoding="utf-8"))
        print("Loaded cached V7 Block 1 (6-Rep CV).", flush=True)
    else:
        cv6 = run_6rep_unified_js_cv(ab_npz)
        json.dump(cv6, open(p_b1, "w", encoding="utf-8"), indent=2)

    if os.path.exists(p_b2):
        dpso65 = json.load(open(p_b2, "r", encoding="utf-8"))
        print("Loaded cached V7 Block 2 (Direct PSO 65 LF).", flush=True)
    else:
        dpso65 = run_direct_pso_65lf(seed=101)
        json.dump(dpso65, open(p_b2, "w", encoding="utf-8"), indent=2)

    if os.path.exists(p_b3):
        fine_mf = json.load(open(p_b3, "r", encoding="utf-8"))
        print("Loaded cached V7 Block 3 (Fine-PML8 Robust MF).", flush=True)
    else:
        fine_mf = run_fine_robust_mf_controls(ab_npz)
        json.dump(fine_mf, open(p_b3, "w", encoding="utf-8"), indent=2)

    char = run_blind_497k_and_authoritative_char(ab_sum, dpso65, fine_mf)

    npz_pack = char.pop("npz_pack")
    out_json = {
        "wall_time_s": float(time.perf_counter() - t0),
        "cv_6rep_js_5fold": cv6,
        "direct_pso_65lf": dpso65,
        "fine_robust_mf": fine_mf,
        **char,
    }
    json_path = os.path.join(DATA_DIR, "v7_closedloop_results.json")
    npz_path = os.path.join(DATA_DIR, "v7_closedloop_results.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    np.savez(npz_path, **npz_pack)

    print(f"\n================ V7 CLOSED-LOOP COMPLETED in {out_json['wall_time_s']:.1f}s ================", flush=True)
    print("Saved:", json_path)
    print("Saved:", npz_path)


if __name__ == "__main__":
    main()
