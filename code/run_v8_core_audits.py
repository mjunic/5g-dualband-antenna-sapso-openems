"""
V8 核心公平审计与物理机理验证脚本：
1. Block 1 — 9 模型公平融合 5 折交叉验证（统一纯匹配 J_S，12 模态 / 32 MC / 同核预算）：
   - 5 种单模型：Log-dB、Complex [Re,Im]、Linear-Mag |Γ|、Power |Γ|² (PS-GPR)、Scalar-GPR
   - 4 种等权双通道融合：Log-dB+Scalar、Complex [Re,Im]+Scalar、Linear-Mag+Scalar、Power |Γ|²+Scalar
   - 完整输出每折 RMSE 与 5 折胜场，彻底消除“仅功率谱获融合机会”的对比偏差
2. Block 2 — 统一新版 Yee 对齐驱动下的 Design A 重跑 + Design B 标准 2×2 析因实验 (Wp × Ln)：
   - 6 组受控全波 Fine PML_8 仿真（绕过 repair_design 裁剪，严格单因素/析因对照），全部输出 2° 细密 NF2FF、Ludwig-3 交叉极化、法向增益 G0 与含失配法向实现增益 RG0
   - 精确量化无回缩/有回缩条件下的缩窄宽度主效应与 Wp×Ln 交互效应，纠正 7.78+1.69 dB 的混杂归因
   - 同步核实 3.50 GHz H 面 |θ|≤30° 最小 XPD 与 4.90 GHz θ=±34° 交叉极化功率占比
3. Block 3 — 全量频移压力测试与盲测超精鲁棒代价 J_rob 核算（−20 / 0 / +30 MHz）
"""
import os
import sys
import json
import time
import shutil
import subprocess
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
    DATA_DIR, SIM_WORK_ROOT, F_EVAL_GHZ, FEED_R, BAND1_RANGE, BAND2_RANGE,
    compute_cost_from_s11_vec, compute_objective,
)
from openems_driver import write_openems_xml, OPENEMS_BIN, parse_lumped_port, run_nf2ff
from surrogate_models import norm_u, ScalarGPR
from run_v7_robust_mf_closedloop import compute_robust_cost_from_s11_vec, extract_ludwig3_patterns
from postprocess_and_verify import calc_hpbw_deg

F_SUB_IDX = np.arange(0, len(F_EVAL_GHZ), 2)
F_SUB_GHZ = F_EVAL_GHZ[F_SUB_IDX]


def run_9model_fair_fusion_cv(ab_npz):
    """Block 1: 5 单模型 + 4 等权双通道融合模型，严格统一纯匹配 J_S、12 模态、32 MC 与同一 5 折划分。"""
    print("\n================ [V8-BLOCK 1] 9-Model Fair Fusion 5-Fold CV (5 Standalone + 4 Hybrids) ================", flush=True)
    X_lf = ab_npz["X_lf"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    U_lf = norm_u(X_lf)
    true_sdb = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    y_js = compute_cost_from_s11_vec(F_SUB_GHZ, true_sdb)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    n = len(y_js)
    base_keys = ["log_db", "complex_ri", "linear_mag", "power_spec", "scalar"]
    hyb_keys = ["log_db_hyb", "complex_ri_hyb", "linear_mag_hyb", "power_spec_hyb"]
    all_keys = base_keys + hyb_keys
    preds = {k: np.zeros(n) for k in all_keys}
    fold_ids = np.zeros(n, dtype=int)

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
        fold_ids[te] = fold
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
        for sp in ["log_db", "complex_ri", "linear_mag", "power_spec"]:
            preds[f"{sp}_hyb"][te] = 0.5 * (preds[sp][te] + preds["scalar"][te])

    out = {}
    for k in all_keys:
        yp = preds[k]
        fold_rmses = [float(np.sqrt(mean_squared_error(y_js[fold_ids == f], yp[fold_ids == f]))) for f in range(5)]
        out[k] = {
            "r2": float(r2_score(y_js, yp)),
            "rmse": float(np.sqrt(mean_squared_error(y_js, yp))),
            "mae_all": float(mean_absolute_error(y_js, yp)),
            "mae_init41": float(mean_absolute_error(y_js[:41], yp[:41])),
            "mae_infill24": float(mean_absolute_error(y_js[41:], yp[41:])),
            "spearman_all": float(spearmanr(y_js, yp).statistic),
            "fold_rmses": fold_rmses,
        }
        print(
            f"  [{k:15s}] R2={out[k]['r2']:.4f} | RMSE={out[k]['rmse']:.3f} | "
            f"MAE={out[k]['mae_all']:.3f} (infill24={out[k]['mae_infill24']:.3f}) | "
            f"Spearman={out[k]['spearman_all']:.4f} | folds={[round(v, 2) for v in fold_rmses]}",
            flush=True,
        )

    c_vs_p_wins = sum(1 for f in range(5) if out["complex_ri_hyb"]["fold_rmses"][f] < out["power_spec_hyb"]["fold_rmses"][f])
    out["pairwise_fold_wins"] = {"complex_hyb_beats_power_hyb_of_5": int(c_vs_p_wins)}
    print(f"  -> Complex+Scalar beats Power+Scalar RMSE on {c_vs_p_wins}/5 folds.", flush=True)
    return out


def _run_exact_7d_hf_nf2ff(tag, x_7d, num_threads=8):
    """在完全统一的 V7/V8 Yee 对齐 Fine PML_8 驱动下执行精确 7D 仿真（无 repair_design 裁剪）与 2° NF2FF。"""
    sdir = os.path.join(SIM_WORK_ROOT, f"v8_fac_{tag}")
    if os.path.exists(sdir):
        shutil.rmtree(sdir, ignore_errors=True)
    os.makedirs(sdir, exist_ok=True)
    t0 = time.perf_counter()
    n_cells = write_openems_xml(
        os.path.join(sdir, "sim.xml"), x_7d, fidelity="hf",
        enable_nf2ff=True, nf2ff_freqs_hz=[3.50e9, 4.90e9],
    )
    proc = subprocess.run([OPENEMS_BIN, "sim.xml", f"--numThreads={num_threads}"], cwd=sdir, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"openEMS failed for {tag}: {proc.stdout[-400:]}\n{proc.stderr[-300:]}")
    elapsed = time.perf_counter() - t0
    pr = parse_lumped_port(sdir, F_EVAL_GHZ, FEED_R)
    ob = compute_objective(pr["freq_ghz"], pr["s11_db"], pr["broadside_metrics"])
    j_rob = float(compute_robust_cost_from_s11_vec(pr["freq_ghz"], pr["s11_db"])[0]) + float(ob["bs_penalty"])

    theta_2d = np.arange(-180.0, 181.0, 2.0)
    phi_2d = np.array([0.0, 90.0])
    i_th0 = int(np.argmin(np.abs(theta_2d)))
    i_th180 = int(np.argmin(np.abs(theta_2d - 180.0)))
    m30 = np.abs(theta_2d) <= 30.0
    i_th34 = int(np.argmin(np.abs(theta_2d - 34.0)))

    ff = {}
    for lbl, fhz in [("3p5", 3.50e9), ("4p9", 4.90e9)]:
        nf2d = run_nf2ff(sdir, fhz, theta_2d, phi_2d, out_name=f"nf2d_{lbl}")
        idx_f = int(np.argmin(np.abs(pr["freq_ghz"] - fhz / 1e9)))
        p_acc = float(pr["p_acc"][idx_f])
        p_rad = float(nf2d["Prad"])
        s11_sq = float(np.abs(pr["s11_complex"][idx_f]) ** 2)
        rad_eff = float(p_rad / max(p_acc, 1e-30))
        tot_eff = float(rad_eff * (1.0 - s11_sq))
        eff_db = 10.0 * np.log10(max(rad_eff, 1e-4))
        tot_db = 10.0 * np.log10(max(tot_eff, 1e-4))
        g_tot, g_co, g_xp = extract_ludwig3_patterns(nf2d, eff_db)
        g0 = float(g_tot[i_th0, 0])
        rg0 = float(nf2d["D_dBi"][i_th0, 0] + tot_db)
        gpk_h = float(np.max(g_tot[:, 1]))
        gpk_2d = float(np.max(g_tot))
        fbr = float(g0 - g_tot[i_th180, 0])
        xpd_h_30_min = float(np.min(g_co[m30, 1] - g_xp[m30, 1]))
        xpd_e_30_min = float(np.min(g_co[m30, 0] - g_xp[m30, 0]))
        hco_34 = float(g_co[i_th34, 1])
        hxp_34 = float(g_xp[i_th34, 1])
        htot_34 = float(g_tot[i_th34, 1])
        xpd_h_34 = float(hco_34 - hxp_34)
        xp_frac_34 = float(10.0 ** (hxp_34 / 10.0) / max(10.0 ** (hco_34 / 10.0) + 10.0 ** (hxp_34 / 10.0), 1e-30)) * 100.0
        _, hpbw_e = calc_hpbw_deg(theta_2d, g_tot[:, 0])
        _, hpbw_h = calc_hpbw_deg(theta_2d, g_tot[:, 1])
        ff[lbl] = {
            "s11_db": float(pr["s11_db"][idx_f]),
            "rad_eff_pct": rad_eff * 100.0,
            "tot_eff_pct": tot_eff * 100.0,
            "G0_dBi": g0,
            "RG0_dBi": rg0,
            "gain_2d_peak_dBi": gpk_2d,
            "H_peak_dBi": gpk_h,
            "H_dip_dB": float(gpk_h - g0),
            "FBR_dB": fbr,
            "E_HPBW_deg": hpbw_e,
            "H_HPBW_deg": hpbw_h,
            "XPD_H_min_30deg_dB": xpd_h_30_min,
            "XPD_E_min_30deg_dB": xpd_e_30_min,
            "H_34deg_tot_dBi": htot_34,
            "H_34deg_co_dBi": hco_34,
            "H_34deg_xp_dBi": hxp_34,
            "H_34deg_XPD_dB": xpd_h_34,
            "H_34deg_xp_power_pct": xp_frac_34,
        }

    m1 = (pr["freq_ghz"] >= 3.2) & (pr["freq_ghz"] <= 3.8)
    m2 = (pr["freq_ghz"] >= 4.4) & (pr["freq_ghz"] <= 5.8)
    rec = {
        "tag": tag,
        "x_7d": [float(v) for v in x_7d],
        "n_cells": int(n_cells),
        "elapsed_s": float(elapsed),
        "j_nom": float(ob["cost"]),
        "j_rob": float(j_rob),
        "f1_dip_ghz": float(pr["freq_ghz"][m1][int(np.argmin(pr["s11_db"][m1]))]),
        "f2_dip_ghz": float(pr["freq_ghz"][m2][int(np.argmin(pr["s11_db"][m2]))]),
        "s11_b1_c": float(ob["s11_b1_c"]), "s11_b1_max": float(ob["s11_b1_max"]),
        "s11_b2_c": float(ob["s11_b2_c"]), "s11_b2_max": float(ob["s11_b2_max"]),
        "bw1_10_mhz": float(ob["bw1_ghz"] * 1000), "bw1_6_mhz": float(ob["bw1_6db_ghz"] * 1000),
        "bw2_10_mhz": float(ob["bw2_ghz"] * 1000), "bw2_6_mhz": float(ob["bw2_6db_ghz"] * 1000),
        "farfield": ff,
    }
    shutil.rmtree(sdir, ignore_errors=True)
    return rec


def run_unified_driver_and_2x2_factorial(v7, ckpt_dir):
    """Block 2: 统一新版驱动重跑 Design A + Design B 标准 2×2 析因实验 (Wp × Ln)，支持逐算例断点缓存。"""
    print("\n================ [V8-BLOCK 2] Unified-Driver Design A + 2x2 Factorial (Wp x Ln) ================", flush=True)
    with open(os.path.join(DATA_DIR, "design_a_unconstrained", "final_verification_metrics.json"), "r", encoding="utf-8") as f:
        ma = json.load(f)
    xa = ma["x_opt"]
    xb = v7["new_design_b_x"]

    cases = [
        ("design_a_unified",   [xa["Lp"], xa["Wp"], xa["Ls"], xa["Ws"], xa["Wt"], 0.0, xa["xf"]]),
        ("design_a_narrow_wp", [xa["Lp"], xb["Wp"], xa["Ls"], xa["Ws"], xa["Wt"], 0.0, xa["xf"]]),
        ("b_wide_ln0",         [xb["Lp"], xa["Wp"], xb["Ls"], xb["Ws"], xb["Wt"], 0.0, xb["xf"]]),
        ("b_narrow_ln0",       [xb["Lp"], xb["Wp"], xb["Ls"], xb["Ws"], xb["Wt"], 0.0, xb["xf"]]),
        ("b_wide_ln8",         [xb["Lp"], xa["Wp"], xb["Ls"], xb["Ws"], xb["Wt"], xb["Ln"], xb["xf"]]),
        ("b_narrow_ln8_final", [xb["Lp"], xb["Wp"], xb["Ls"], xb["Ws"], xb["Wt"], xb["Ln"], xb["xf"]]),
    ]
    results = {}
    pending = []
    for tag, vec in cases:
        cp = os.path.join(ckpt_dir, f"fac_{tag}.json")
        if os.path.exists(cp):
            results[tag] = json.load(open(cp, "r", encoding="utf-8"))
            print(f"  [{tag:20s}] Loaded cached factorial result.", flush=True)
        else:
            pending.append((tag, vec, cp))

    if pending:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [(tag, cp, ex.submit(_run_exact_7d_hf_nf2ff, tag, vec, 10)) for tag, vec, cp in pending]
            for tag, cp, fut in futs:
                r = fut.result()
                results[tag] = r
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(r, f, indent=2)
                f49 = r["farfield"]["4p9"]
                f35 = r["farfield"]["3p5"]
                print(
                    f"  [{tag:20s}] cells={r['n_cells']:,} ({r['elapsed_s']:.1f}s) | 4.9G S11={f49['s11_db']:+6.2f} dB (f2={r['f2_dip_ghz']:.2f}) | "
                    f"G0={f49['G0_dBi']:+6.2f}, RG0={f49['RG0_dBi']:+6.2f} dBi, H_dip={f49['H_dip_dB']:5.2f} dB | "
                    f"3.5G minXPD30={f35['XPD_H_min_30deg_dB']:.2f} dB | 4.9G@34deg XPD={f49['H_34deg_XPD_dB']:+.2f} dB ({f49['H_34deg_xp_power_pct']:.1f}% XP)",
                    flush=True,
                )

    g00 = results["b_wide_ln0"]["farfield"]["4p9"]["G0_dBi"]
    g10 = results["b_narrow_ln0"]["farfield"]["4p9"]["G0_dBi"]
    g01 = results["b_wide_ln8"]["farfield"]["4p9"]["G0_dBi"]
    g11 = results["b_narrow_ln8_final"]["farfield"]["4p9"]["G0_dBi"]

    rg00 = results["b_wide_ln0"]["farfield"]["4p9"]["RG0_dBi"]
    rg10 = results["b_narrow_ln0"]["farfield"]["4p9"]["RG0_dBi"]
    rg01 = results["b_wide_ln8"]["farfield"]["4p9"]["RG0_dBi"]
    rg11 = results["b_narrow_ln8_final"]["farfield"]["4p9"]["RG0_dBi"]

    summary_2x2 = {
        "G0_delta_width_at_Ln0_dB": float(g10 - g00),
        "G0_delta_width_at_Ln8_dB": float(g11 - g01),
        "G0_delta_Ln_at_wide_dB": float(g01 - g00),
        "G0_delta_Ln_at_narrow_dB": float(g11 - g10),
        "G0_interaction_dB": float((g11 - g01) - (g10 - g00)),
        "RG0_delta_width_at_Ln0_dB": float(rg10 - rg00),
        "RG0_delta_width_at_Ln8_dB": float(rg11 - rg01),
        "RG0_delta_Ln_at_narrow_dB": float(rg11 - rg10),
        "RG0_total_designB_vs_wide_ln0_dB": float(rg11 - rg00),
        "designA_to_designB_G0_lift_unified_dB": float(g11 - results["design_a_unified"]["farfield"]["4p9"]["G0_dBi"]),
        "designA_to_designB_RG0_lift_unified_dB": float(rg11 - results["design_a_unified"]["farfield"]["4p9"]["RG0_dBi"]),
    }
    print(
        f"  -> 2x2 G0 Effects: Width(Ln=0)={summary_2x2['G0_delta_width_at_Ln0_dB']:+.2f} dB, "
        f"Width(Ln=8.21)={summary_2x2['G0_delta_width_at_Ln8_dB']:+.2f} dB, "
        f"Interaction={summary_2x2['G0_interaction_dB']:+.2f} dB | "
        f"Ln(narrow)={summary_2x2['G0_delta_Ln_at_narrow_dB']:+.2f} dB (RG0: {summary_2x2['RG0_delta_Ln_at_narrow_dB']:+.2f} dB)!",
        flush=True,
    )
    return {"cases": results, "factorial_2x2_summary": summary_2x2}


def compute_shift_stress_audit(v7, v7_npz):
    """Block 3: 全面计算 Fine 与 Blind Ultra-Fine 下 −20 / 0 / +30 MHz 频移压测与达标率。"""
    print("\n================ [V8-BLOCK 3] Frequency-Shift Stress Test (−20 / 0 / +30 MHz) ================", flush=True)
    f = v7_npz["freq_ghz"]

    def _eval_shifts(s_db):
        out = {}
        for lbl, sh in [("dn20MHz", -0.020), ("nom0MHz", 0.0), ("up30MHz", +0.030)]:
            # s_shifted(f) = s(f - sh): +30MHz resonant up-shift shifts curve right -> inspect f - 0.030
            s_sh = np.interp(np.clip(f - sh, f[0], f[-1]), f, s_db)
            m1 = (f >= BAND1_RANGE[0]) & (f <= BAND1_RANGE[1])
            m2 = (f >= BAND2_RANGE[0]) & (f <= BAND2_RANGE[1])
            w1 = float(np.max(s_sh[m1]))
            w2 = float(np.max(s_sh[m2]))
            j_val = float(compute_cost_from_s11_vec(f, s_sh[None, :])[0])
            out[lbl] = {
                "b1_worst_db": w1, "b2_worst_db": w2,
                "pass_6db_both": bool(w1 <= -6.0 and w2 <= -6.0),
                "j_val": j_val,
            }
        out["j_nom"] = out["nom0MHz"]["j_val"]
        out["j_rob"] = float(0.5 * out["nom0MHz"]["j_val"] + 0.5 * max(out["up30MHz"]["j_val"], out["dn20MHz"]["j_val"]))
        return out

    stress = {"fine_280k": {}, "blind_ultra_420k": {}}
    methods = ["direct_pso_65lf", "scalar_gpr_65lf", "ps_gpr_65lf", "tr_random_12hf", "mf_const_bias_12hf", "mf_ar1_gp_12hf"]
    for m in methods:
        stress["fine_280k"][m] = _eval_shifts(v7_npz[f"fine_s11_{m}"])
        stress["blind_ultra_420k"][m] = _eval_shifts(v7_npz[f"ultra_s11_{m}"])
        sf = stress["fine_280k"][m]
        su = stress["blind_ultra_420k"][m]
        print(
            f"  [{m:19s}] Fine J_nom/J_rob={sf['j_nom']:+6.2f}/{sf['j_rob']:+6.2f} (up30 B1={sf['up30MHz']['b1_worst_db']:5.2f}, pass={sf['up30MHz']['pass_6db_both']}) | "
            f"Ultra J_nom/J_rob={su['j_nom']:+6.2f}/{su['j_rob']:+6.2f} (nom pass={su['nom0MHz']['pass_6db_both']}, up30 B1={su['up30MHz']['b1_worst_db']:5.2f})",
            flush=True,
        )
    return stress


def main():
    t0 = time.perf_counter()
    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"), allow_pickle=True)
    v7 = json.load(open(os.path.join(DATA_DIR, "v7_closedloop_results.json"), "r", encoding="utf-8"))
    v7_npz = np.load(os.path.join(DATA_DIR, "v7_closedloop_results.npz"))

    ckpt_dir = os.path.join(SIM_WORK_ROOT, "v8_core_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    p_cv9 = os.path.join(ckpt_dir, "b1_cv9.json")
    if os.path.exists(p_cv9):
        cv9 = json.load(open(p_cv9, "r", encoding="utf-8"))
        print("Loaded cached V8 Block 1 (9-Model Fair Fusion CV).", flush=True)
    else:
        cv9 = run_9model_fair_fusion_cv(ab_npz)
        with open(p_cv9, "w", encoding="utf-8") as f:
            json.dump(cv9, f, indent=2)

    fac2x2 = run_unified_driver_and_2x2_factorial(v7, ckpt_dir)
    stress = compute_shift_stress_audit(v7, v7_npz)

    out = {
        "wall_time_s": float(time.perf_counter() - t0),
        "cv_9model_fair_fusion": cv9,
        "unified_driver_2x2_factorial": fac2x2,
        "shift_stress_audit": stress,
    }
    out_path = os.path.join(DATA_DIR, "v8_core_audits.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n================ V8 CORE AUDITS COMPLETED in {out['wall_time_s']:.1f}s -> {out_path} ================", flush=True)


if __name__ == "__main__":
    main()
