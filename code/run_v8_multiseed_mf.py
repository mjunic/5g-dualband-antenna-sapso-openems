"""
V8 10 组配对随机种子同预算多保真重复统计基准 (10-Seed Paired Multi-Fidelity Benchmark):
彻底回应审稿人 P0 首要意见（“仅凭单随机种子既不能证明随机搜索普遍更优，也不能判定随机搜索优势属于偶然”）：
- 全部 10 组可交换配对试验（seed_idx = 0..9）严格统一出发点与计算预算：
  * 复用 V7 权威 4 个共享 Fine PML_8 初始锚点（LF #58/#61/#56/#25，初始最优锚点 J_rob = −0.86，避免锚点锁定平局）；
  * 每组试验 k 使用独立分层子采样（85% = 55/65 LF：35/41 LHS + 20/24 加点）重新拟合双通道 LF 基代理，并配对独立随机种子，确保全部三种方法在 10 组试验中均具备非退化的独立随机变异；
  * 在严格相同的 +8 次 Fine PML_8 预算（总计 12 次 Fine PML_8）与相同收缩信赖域半径 [0.10, 0.075, 0.050, 0.030] 下，并行公平对比：
    1) TR-Random (信赖域随机局部搜索)
    2) MF-ConstBias (常数偏置多保真代理)
    3) MF-AR1-GP (本文自回归残差 GP 多保真代理)
  * 全部 30 个冻结精网格冠军统一提交完全未参与搜索的独立盲测超精网格 PML_8 (~42万单元, patch_res=1.05mm, sub_cells=5, 5e-5)，严格核算名义代价 J_nom、频偏鲁棒代价 J_rob 与双频 −6 dB 达标率！
- 输出：
  * 均值 ± 标准差、中位数 / 四分位距 (IQR)、最优/最差值、双频 −6 dB 达标率、后 8 加点均值质量与配对 Wilcoxon 符号秩检验 p 值；
  * 逐种子断点续算 (v8_ms_ckpts_canon/seed_k.json)，汇总至 data/v8_multiseed_10seeds.json。
"""
import os
import sys
import json
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import wilcoxon

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    DATA_DIR, SIM_WORK_ROOT, BOUNDS_LOW, BOUNDS_HIGH,
    repair_design,
)
from openems_driver import simulate_antenna
from surrogate_models import norm_u, ScalarGPR, PowerSpectrumGPR
from run_mf_ablation import pso_minimize_lcb
from run_rigorous_supplements import run_controlled_mesh_sim
from run_v7_robust_mf_closedloop import (
    F_SUB_GHZ,
    compute_robust_cost_from_s11_vec,
    RobustDualChannelLFBase,
    RobustAR1MultiFidelity,
    RobustConstBiasMultiFidelity,
    _pack_fine_record,
)


def _eval_fine_batch(xs, prefix, max_workers=2, num_threads=8):
    """2 路并行 × 8 线程执行 Fine PML_8 (~28万单元)，兼顾高吞吐与稳定功耗。"""
    def _one(idx_x):
        i, xv = idx_x
        r = simulate_antenna(xv, run_name=f"{prefix}_{i}", fidelity="hf", num_threads=num_threads, cleanup=True)
        r["j_rob"] = float(compute_robust_cost_from_s11_vec(r["freq_ghz"], r["s11_db"])[0]) + float(r["bs_penalty"])
        return r
    with ThreadPoolExecutor(max_workers=min(max_workers, len(xs))) as ex:
        return list(ex.map(_one, enumerate(xs)))


def _eval_ultra_batch(items, prefix, max_workers=2, num_threads=8):
    """2 路并行 × 8 线程执行独立盲测超精网格 PML_8 (~42万单元)。"""
    def _one(name_x):
        nm, xv = name_x
        rm = run_controlled_mesh_sim(xv, f"{prefix}_{nm}", 1.05, 3.2, 0.50, num_threads=num_threads)
        rm["x"] = [float(v) for v in xv]
        rm["j_rob"] = float(compute_robust_cost_from_s11_vec(rm["freq_ghz"], rm["s11_db"])[0]) + float(rm["bs_penalty"])
        return nm, _pack_fine_record(1, "ultra_420k", rm)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        return dict(ex.map(_one, items))


def run_one_paired_seed(seed_idx, X_lf_all, S_lf_all, sdb_lf_all, canon_anc_recs):
    """执行第 seed_idx 组配对试验（统一 4 个权威精网格锚点 + 独立 55/65 LF 重采样 + 3 算法各 +8 Fine + 盲测超精）。"""
    t0 = time.perf_counter()
    rng_split = np.random.default_rng(1100 + seed_idx * 41)

    # 分层子采样 55/65 LF（35/41 LHS + 20/24 infill），确保 10 组试验中代理基与随机搜索均具独立变异
    idx_lhs = np.sort(rng_split.choice(np.arange(0, 41), size=35, replace=False))
    idx_inf = np.sort(rng_split.choice(np.arange(41, 65), size=20, replace=False))
    sub_idx = np.concatenate([idx_lhs, idx_inf])

    U_lf = norm_u(X_lf_all[sub_idx])
    S_lf = S_lf_all[sub_idx]
    sdb_lf = sdb_lf_all[sub_idx]

    # 1. 训练该试验专属双通道 LF 基代理 (面向 J_rob，零额外 LF 仿真)
    y_lf_rob = compute_robust_cost_from_s11_vec(F_SUB_GHZ, sdb_lf)
    lf_ps = PowerSpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=2100 + seed_idx * 17).fit(U_lf, S_lf)
    lf_sc_rob = ScalarGPR(n_restarts=3, random_state=2600 + seed_idx * 17).fit(U_lf, y_lf_rob)
    lf_base = RobustDualChannelLFBase(lf_ps, lf_sc_rob)

    anc_X = [np.array(rec["x"], dtype=float) for rec in canon_anc_recs]
    anc_y_rob = [float(rec["j_rob"]) for rec in canon_anc_recs]
    anc_y_nom = [float(rec["j_nom"]) for rec in canon_anc_recs]

    tr_radii = [0.10, 0.075, 0.050, 0.030]
    kappas = [0.80, 0.55, 0.30, 0.10]

    rng_r = np.random.default_rng(3100 + seed_idx * 107)
    X_tr, yr_tr, yn_tr, recs_tr = [x.copy() for x in anc_X], list(anc_y_rob), list(anc_y_nom), list(canon_anc_recs)
    X_cb, yr_cb, yn_cb, recs_cb = [x.copy() for x in anc_X], list(anc_y_rob), list(anc_y_nom), list(canon_anc_recs)
    X_ar, yr_ar, yn_ar, recs_ar = [x.copy() for x in anc_X], list(anc_y_rob), list(anc_y_nom), list(canon_anc_recs)

    cb_mod = RobustConstBiasMultiFidelity(lf_base)
    ar1_mod = RobustAR1MultiFidelity(lf_base, seed=4100 + seed_idx * 53)

    for rd in range(4):
        rad = tr_radii[rd]

        # (a) TR-Random 2 个候选
        U_tr = norm_u(np.array(X_tr))
        u_best_tr = U_tr[int(np.argmin(yr_tr))]
        pair_tr = []
        for slot, (rm, dm) in enumerate([(1.0, 0.008), (1.35, 0.014)]):
            reff = min(0.18, rad * rm)
            lo_u, hi_u = np.clip(u_best_tr - reff, 0.0, 1.0), np.clip(u_best_tr + reff, 0.0, 1.0)
            U_ref = U_tr if slot == 0 else np.vstack([U_tr, norm_u(pair_tr[0])[None, :]])
            cand = None
            for _ in range(200):
                xt = repair_design(BOUNDS_LOW + (lo_u + rng_r.random(len(BOUNDS_LOW)) * (hi_u - lo_u)) * (BOUNDS_HIGH - BOUNDS_LOW))
                if np.min(np.linalg.norm(U_ref - norm_u(xt)[None, :], axis=1)) >= dm:
                    cand = xt
                    break
            pair_tr.append(cand if cand is not None else repair_design(BOUNDS_LOW + (lo_u + rng_r.random(len(BOUNDS_LOW)) * (hi_u - lo_u)) * (BOUNDS_HIGH - BOUNDS_LOW)))

        # (b) MF-ConstBias 2 个候选
        U_cb = norm_u(np.array(X_cb))
        cb_mod.fit(U_cb, np.array(yr_cb, dtype=float))
        u_best_cb = U_cb[int(np.argmin(yr_cb))]
        cb_x1, _, _ = pso_minimize_lcb(cb_mod, U_cb, kappa=0.0, d_min=0.008, seed=5100 + seed_idx * 100 + 10 * rd + 1, tr_center=u_best_cb, tr_radius=rad)
        cb_x2, _, _ = pso_minimize_lcb(cb_mod, np.vstack([U_cb, norm_u(cb_x1)[None, :]]), kappa=kappas[rd], d_min=0.014, seed=5100 + seed_idx * 100 + 10 * rd + 2, tr_center=u_best_cb, tr_radius=min(0.18, rad * 1.35))

        # (c) MF-AR1-GP 2 个候选
        U_ar = norm_u(np.array(X_ar))
        ar1_mod.fit(U_ar, np.array(yr_ar, dtype=float), rd=rd)
        u_best_ar = U_ar[int(np.argmin(yr_ar))]
        ar_x1, _, _ = pso_minimize_lcb(ar1_mod, U_ar, kappa=0.0, d_min=0.008, seed=6100 + seed_idx * 100 + 10 * rd + 1, tr_center=u_best_ar, tr_radius=rad)
        ar_x2, _, _ = pso_minimize_lcb(ar1_mod, np.vstack([U_ar, norm_u(ar_x1)[None, :]]), kappa=kappas[rd], d_min=0.014, seed=6100 + seed_idx * 100 + 10 * rd + 2, tr_center=u_best_ar, tr_radius=min(0.18, rad * 1.35))

        all6 = [pair_tr[0], pair_tr[1], cb_x1, cb_x2, ar_x1, ar_x2]
        res6 = _eval_fine_batch(all6, f"v8c_s{seed_idx}_r{rd}", max_workers=2, num_threads=8)

        for r in res6[0:2]:
            X_tr.append(np.array(r["x"], dtype=float)); yr_tr.append(float(r["j_rob"])); yn_tr.append(float(r["cost"]))
            recs_tr.append(_pack_fine_record(len(yr_tr), f"tr_r{rd+1}", r))
        for r in res6[2:4]:
            X_cb.append(np.array(r["x"], dtype=float)); yr_cb.append(float(r["j_rob"])); yn_cb.append(float(r["cost"]))
            recs_cb.append(_pack_fine_record(len(yr_cb), f"cb_r{rd+1}", r))
        for r in res6[4:6]:
            X_ar.append(np.array(r["x"], dtype=float)); yr_ar.append(float(r["j_rob"])); yn_ar.append(float(r["cost"]))
            recs_ar.append(_pack_fine_record(len(yr_ar), f"ar1_r{rd+1}", r))
        print(
            f"    [Seed {seed_idx} Rd {rd+1}/4 @ {time.perf_counter()-t0:.0f}s] best_Fine_Jrob: "
            f"TR={min(yr_tr):+.2f} | CB={min(yr_cb):+.2f} | AR1={min(yr_ar):+.2f}",
            flush=True,
        )

    bi_tr = int(np.argmin(yr_tr))
    bi_cb = int(np.argmin(yr_cb))
    bi_ar = int(np.argmin(yr_ar))
    ultra = _eval_ultra_batch(
        [("tr_random", X_tr[bi_tr]), ("mf_const_bias", X_cb[bi_cb]), ("mf_ar1_gp", X_ar[bi_ar])],
        prefix=f"v8c_ult_s{seed_idx}", max_workers=2, num_threads=8,
    )

    added_mean_rob = {
        "tr_random": float(np.mean(yr_tr[4:])),
        "mf_const_bias": float(np.mean(yr_cb[4:])),
        "mf_ar1_gp": float(np.mean(yr_ar[4:])),
    }

    seed_res = {
        "seed_idx": seed_idx,
        "elapsed_s": float(time.perf_counter() - t0),
        "lf_subset_ids_1based": [int(i + 1) for i in sub_idx],
        "anchor_best_fine_j_rob": float(min(anc_y_rob)),
        "added8_mean_j_rob": added_mean_rob,
        "fine_champions": {
            "tr_random": recs_tr[bi_tr],
            "mf_const_bias": recs_cb[bi_cb],
            "mf_ar1_gp": recs_ar[bi_ar],
        },
        "blind_ultra_champions": ultra,
        "fine_trajectories_j_rob": {
            "tr_random": [float(v) for v in yr_tr],
            "mf_const_bias": [float(v) for v in yr_cb],
            "mf_ar1_gp": [float(v) for v in yr_ar],
        },
    }
    print(
        f"  [Seed {seed_idx} DONE in {seed_res['elapsed_s']:.1f}s] "
        f"Fine J_rob (TR/CB/AR1) = {yr_tr[bi_tr]:+.2f} / {yr_cb[bi_cb]:+.2f} / {yr_ar[bi_ar]:+.2f} | "
        f"Added8 mean = {added_mean_rob['tr_random']:+.2f} / {added_mean_rob['mf_const_bias']:+.2f} / {added_mean_rob['mf_ar1_gp']:+.2f} | "
        f"Blind420k J_nom = {ultra['tr_random']['j_nom']:+.2f} / {ultra['mf_const_bias']['j_nom']:+.2f} / {ultra['mf_ar1_gp']['j_nom']:+.2f} | "
        f"Blind420k J_rob = {ultra['tr_random']['j_rob']:+.2f} / {ultra['mf_const_bias']['j_rob']:+.2f} / {ultra['mf_ar1_gp']['j_rob']:+.2f}",
        flush=True,
    )
    return seed_res


def _safe_wilcoxon(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) == 0:
        return {"stat": 0.0, "p_two_sided": 1.0, "wins_a_lt_b": 0, "ties": int(len(diff)), "losses": 0}
    stat, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "stat": float(stat),
        "p_two_sided": float(p),
        "wins_a_lt_b": int(np.sum(diff < -1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "losses": int(np.sum(diff > 1e-9)),
    }


def summarize_10seeds(seeds):
    methods = ["tr_random", "mf_const_bias", "mf_ar1_gp"]
    summary = {}
    for m in methods:
        f_rob = np.array([s["fine_champions"][m]["j_rob"] for s in seeds])
        f_nom = np.array([s["fine_champions"][m]["j_nom"] for s in seeds])
        u_nom = np.array([s["blind_ultra_champions"][m]["j_nom"] for s in seeds])
        u_rob = np.array([s["blind_ultra_champions"][m]["j_rob"] for s in seeds])
        add8 = np.array([s["added8_mean_j_rob"][m] for s in seeds])
        u_pass6 = np.array([
            (s["blind_ultra_champions"][m]["s11_b1_max"] <= -6.0) and (s["blind_ultra_champions"][m]["s11_b2_max"] <= -6.0)
            for s in seeds
        ], dtype=bool)
        def _st(arr):
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)),
                "median": float(np.median(arr)),
                "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "values": [float(v) for v in arr],
            }
        summary[m] = {
            "fine_j_rob": _st(f_rob),
            "fine_j_nom": _st(f_nom),
            "added8_mean_j_rob": _st(add8),
            "blind_ultra_j_nom": _st(u_nom),
            "blind_ultra_j_rob": _st(u_rob),
            "blind_ultra_pass6db_count": int(np.sum(u_pass6)),
            "blind_ultra_pass6db_rate_pct": float(np.mean(u_pass6) * 100.0),
        }

    tests = {}
    for metric_key, src_fn in [
        ("fine_j_rob",        lambda s, m: s["fine_champions"][m]["j_rob"]),
        ("added8_mean_j_rob", lambda s, m: s["added8_mean_j_rob"][m]),
        ("blind_ultra_j_nom", lambda s, m: s["blind_ultra_champions"][m]["j_nom"]),
        ("blind_ultra_j_rob", lambda s, m: s["blind_ultra_champions"][m]["j_rob"]),
    ]:
        ar_v = [src_fn(s, "mf_ar1_gp") for s in seeds]
        tr_v = [src_fn(s, "tr_random") for s in seeds]
        cb_v = [src_fn(s, "mf_const_bias") for s in seeds]
        tests[metric_key] = {
            "ar1_vs_tr": _safe_wilcoxon(ar_v, tr_v),
            "ar1_vs_cb": _safe_wilcoxon(ar_v, cb_v),
            "tr_vs_cb":  _safe_wilcoxon(tr_v, cb_v),
        }
    return {"per_method": summary, "wilcoxon_paired": tests}


def main():
    t_all = time.perf_counter()
    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"), allow_pickle=True)
    v7 = json.load(open(os.path.join(DATA_DIR, "v7_closedloop_results.json"), "r", encoding="utf-8"))

    X_lf_all = ab_npz["X_lf"]
    S_lf_all = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    sdb_lf_all = 20.0 * np.log10(np.clip(np.abs(S_lf_all), 1e-4, 0.999999))
    canon_anc_recs = v7["fine_robust_mf"]["tr_random"]["records"][:4]

    ckpt_dir = os.path.join(SIM_WORK_ROOT, "v8_ms_ckpts_canon")
    os.makedirs(ckpt_dir, exist_ok=True)

    n_seeds = 10
    seeds_out = []
    print(f"================ [V8-MULTISEED] Starting {n_seeds}-Seed Paired Benchmark (Canonical 4 Fine Anchors: LF #58/#61/#56/#25) ================", flush=True)
    for k in range(n_seeds):
        sp = os.path.join(ckpt_dir, f"seed_{k}.json")
        if os.path.exists(sp):
            sr = json.load(open(sp, "r", encoding="utf-8"))
            print(f"  [Seed {k}] Loaded cached checkpoint.", flush=True)
        else:
            sr = run_one_paired_seed(k, X_lf_all, S_lf_all, sdb_lf_all, canon_anc_recs)
            with open(sp, "w", encoding="utf-8") as f:
                json.dump(sr, f, indent=2)
        seeds_out.append(sr)

    stats = summarize_10seeds(seeds_out)
    out = {
        "n_seeds": n_seeds,
        "protocol": "10 exchangeable paired trials on canonical 4 Fine PML_8 anchors (LF #58/#61/#56/#25, best anchor J_rob=-0.86) with independent 85% stratified LF bootstrap (55/65) and independent seeds (+8 Fine PML_8 + blind 420k ultra-fine check).",
        "wall_time_s": float(time.perf_counter() - t_all),
        "summary_stats": stats,
        "seeds": seeds_out,
    }
    out_path = os.path.join(DATA_DIR, "v8_multiseed_10seeds.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n================ 10-SEED PAIRED SUMMARY ({out['wall_time_s']:.1f}s) ================", flush=True)
    for m in ["tr_random", "mf_const_bias", "mf_ar1_gp"]:
        pm = stats["per_method"][m]
        print(
            f"  [{m:14s}] Fine J_rob: med={pm['fine_j_rob']['median']:+.2f} (mean {pm['fine_j_rob']['mean']:+.2f}±{pm['fine_j_rob']['std']:.2f}) | "
            f"Added8 mean={pm['added8_mean_j_rob']['mean']:+.2f} | "
            f"Blind420k J_nom: med={pm['blind_ultra_j_nom']['median']:+.2f} (mean {pm['blind_ultra_j_nom']['mean']:+.2f}±{pm['blind_ultra_j_nom']['std']:.2f}) | "
            f"Blind420k J_rob: med={pm['blind_ultra_j_rob']['median']:+.2f} (mean {pm['blind_ultra_j_rob']['mean']:+.2f}±{pm['blind_ultra_j_rob']['std']:.2f}) | "
            f"Pass−6dB={pm['blind_ultra_pass6db_count']}/{n_seeds}",
            flush=True,
        )
    print("  Wilcoxon paired tests:", json.dumps(stats["wilcoxon_paired"], indent=2), flush=True)
    print("Saved:", out_path, flush=True)


if __name__ == "__main__":
    main()
