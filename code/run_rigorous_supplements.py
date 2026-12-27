"""
严谨同行评审补充验证与全量公平审计脚本 (V6 Supplements):
1. 离线代理公平审计（纯匹配目标 J_S，统一 12 阶 PCA / 32 次 MC / 相同核超参预算）：
   - 5 种表征（标量、复数实虚部、对数 dB 谱、功率反射谱、双通道融合）严格同口径 5 折 CV（含 Spearman 排名与盆地误差）
   - 12 点全部 vs 11 点局部盆地 (J<10) 完整 HF LOOCV（含仅 LF、常数偏置、AR1 残差 GP 三方对照）
   - 严格无未来信息泄漏的在线顺序前向预测误差（第 1~4 轮逐轮拟合 4/6/8/10 点预测新 2 点）及逐轮 (rho_J, b_J)
   - 全 65 样本宽带谱 RMSE 分位数分布（最小/P25/中位/P90/最大）与 ±1σ 覆盖率，以及 24 个 LF 加点的在线预测 MAE
2. 同预算多保真度公平对照（严格固定同一 65 LF + 同一 4 个 PML_8 锚点 + 同一收缩信赖域 +8 次中网格 PML_8）：
   - Control A: 信赖域随机局部搜索 (TR-Random, 65 LF + 12 HF)
   - Control B: 常数偏置多保真校正 (MF-ConstBias, 65 LF + 12 HF, 仅 b_J 无斜率无残差 GP)
   - Proposed : 归档的 AR1 残差 GP 多保真 (MF-AR1-GP, 65 LF + 12 HF)
3. 全部 6 组冻结冠军几何在同一 28.4 万精网格 PML_8 (EndCriteria=5e-5) 下的独立终验对比
4. 固定边界 PML_8、固定空气域、固定终止判据 5e-5 的纯网格密度加密收敛检验（中/精/超精三档）
5. 原始未裁剪功率平衡比 (Prad / Pacc) 与 3D 全空间峰值增益核查
"""
import os
import sys
import csv
import json
import time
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
    F_EVAL_GHZ, BAND1_RANGE, BAND2_RANGE, BAND1_CENTER, BAND2_CENTER,
    GND_L, GND_W, SUB_H, EPS_R, TAN_D, FEED_R,
    repair_design, compute_cost_from_s11_vec, compute_objective,
)
from openems_driver import (
    simulate_antenna, unpack_geometry, smooth_mesh_1d,
    OPENEMS_BIN, parse_lumped_port, run_nf2ff, C0, EPS0,
)
from surrogate_models import norm_u, ScalarGPR, PowerSpectrumGPR, MultiFidelitySpectrumGPR
from run_mf_ablation import pso_minimize_lcb, eval_batch

F_SUB_IDX = np.arange(0, len(F_EVAL_GHZ), 2)
F_SUB_GHZ = F_EVAL_GHZ[F_SUB_IDX]


class ConstBiasMultiFidelityModel:
    """同预算对照模型 B：复用完全相同的冻结 LF 双通道基模型，仅做常数偏置平移 (无斜率 rho，无残差 GP)。"""

    def __init__(self, lf_ps: PowerSpectrumGPR, lf_sc: ScalarGPR):
        self.lf_ps = lf_ps
        self.lf_sc = lf_sc
        self.bias = 0.0
        self.res_sd = 0.0

    def _predict_lf_base(self, U: np.ndarray):
        j_ps, sd_ps = self.lf_ps.predict_cost(U)
        j_sc, sd_sc = self.lf_sc.predict_cost(U)
        return 0.5 * (j_ps + j_sc), np.sqrt(0.25 * (sd_ps ** 2 + sd_sc ** 2))

    def fit_bias(self, U_hf: np.ndarray, y_hf: np.ndarray):
        j_lf, _ = self._predict_lf_base(U_hf)
        diff = np.asarray(y_hf, dtype=float) - j_lf
        self.bias = float(np.mean(diff))
        self.res_sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        return self

    def predict_cost(self, U: np.ndarray):
        j_lf, sd_lf = self._predict_lf_base(U)
        return j_lf + self.bias, sd_lf


def run_controlled_mesh_sim(x, run_name, patch_res, air_res, min_gap, num_threads=16):
    """
    固定 PML_8、固定空气域 (air_xy=16, air_z_top=22, air_z_bot=12)、固定时间截断 (EndCriteria=5e-5, nr_ts=55000)，
    仅改变贴片/空气网格步长以隔离纯空间离散误差。
    """
    import subprocess
    import shutil

    x_rep = repair_design(x)
    Lp, Wp, Ls, Ws, Wt, Ln, xf = unpack_geometry(x_rep)

    sim_dir = os.path.join(SIM_WORK_ROOT, run_name)
    os.makedirs(sim_dir, exist_ok=True)
    xml_path = os.path.join(sim_dir, "sim.xml")

    # 构造固定物理域、仅改变网格分辨率的网格
    x_patch_edges = [-Lp / 2.0, Lp / 2.0 - Ls, Lp / 2.0]
    if Ln > 0.2:
        x_patch_edges.append(Lp / 2.0 - Ln)
    y_patch_edges = [
        -Wp / 2.0, -(Wt / 2.0 + Ws), -Wt / 2.0, 0.0,
        Wt / 2.0, Wt / 2.0 + Ws, Wp / 2.0,
    ]
    air_xy, air_z_top, air_z_bot = 16.0, 22.0, 12.0
    sub_cells = 5 if patch_res <= 1.15 else 4

    x_inner = np.linspace(-Lp / 2.0, Lp / 2.0, max(10, int(np.ceil(Lp / patch_res)) + 1))
    y_inner = np.linspace(-Wp / 2.0, Wp / 2.0, max(14, int(np.ceil(Wp / patch_res)) + 1))
    x_min, x_max = -GND_L / 2.0 - air_xy, GND_L / 2.0 + air_xy
    y_min, y_max = -GND_W / 2.0 - air_xy, GND_W / 2.0 + air_xy
    z_min, z_max = -air_z_bot, SUB_H + air_z_top

    x_fixed = list(x_patch_edges) + list(x_inner) + [xf, -GND_L / 2.0, GND_L / 2.0, x_min, x_max]
    y_fixed = list(y_patch_edges) + list(y_inner) + [-GND_W / 2.0, GND_W / 2.0, y_min, y_max]
    z_fixed = list(np.linspace(0.0, SUB_H, sub_cells + 1)) + [SUB_H + 15.0, z_min, z_max]

    def clean_lines(raw_pts, must_keep, gap):
        mk_sorted = np.sort(np.unique(np.round(np.asarray(must_keep, dtype=float), 5)))
        kept = []
        for p in mk_sorted:
            if not kept or abs(p - kept[-1]) >= gap:
                kept.append(p)
        for p in np.unique(np.round(np.asarray(raw_pts, dtype=float), 5)):
            if np.min(np.abs(np.asarray(kept) - p)) >= gap:
                kept.append(p)
        return np.sort(np.unique(np.round(kept, 5)))

    x_must = x_patch_edges + [xf, -GND_L / 2.0, GND_L / 2.0, x_min, x_max]
    y_must = y_patch_edges + [-GND_W / 2.0, GND_W / 2.0, y_min, y_max]
    z_must = list(np.linspace(0.0, SUB_H, sub_cells + 1)) + [SUB_H + 15.0, z_min, z_max]

    x_lines = smooth_mesh_1d(clean_lines(x_fixed, x_must, min_gap), air_res, ratio=1.45)
    y_lines = smooth_mesh_1d(clean_lines(y_fixed, y_must, min_gap), air_res, ratio=1.45)
    z_lines = smooth_mesh_1d(clean_lines(z_fixed, z_must, 0.50), air_res, ratio=1.45)

    def enforce_min_step(lines, min_step=0.48):
        arr = np.sort(np.unique(np.round(lines, 5)))
        out = [arr[0]]
        for p in arr[1:-1]:
            if p - out[-1] >= min_step and arr[-1] - p >= min_step:
                out.append(p)
        out.append(arr[-1])
        return np.asarray(out, dtype=float)

    x_lines = enforce_min_step(x_lines, min(0.55, min_gap))
    y_lines = enforce_min_step(y_lines, min(0.55, min_gap))
    z_lines = enforce_min_step(z_lines, 0.48)

    def add_pml(lines, n_pml=8):
        dl_l = lines[1] - lines[0]
        dl_r = lines[-1] - lines[-2]
        left = [lines[0] - k * dl_l for k in range(n_pml, 0, -1)]
        right = [lines[-1] + k * dl_r for k in range(1, n_pml + 1)]
        return np.concatenate([left, lines, right])

    x_lines = add_pml(x_lines, 8)
    y_lines = add_pml(y_lines, 8)
    z_lines = add_pml(z_lines, 8)

    def snap_x(v): return float(x_lines[int(np.argmin(np.abs(x_lines - v)))])
    def snap_y(v): return float(y_lines[int(np.argmin(np.abs(y_lines - v)))])

    xf_s = snap_x(xf)
    z_probe = float(z_lines[int(np.argmin(np.abs(z_lines - (SUB_H + 15.0))))])
    x0_s, xs_s, x1_s = snap_x(-Lp / 2.0), snap_x(Lp / 2.0 - Ls), snap_x(Lp / 2.0)
    xc_s = snap_x(Lp / 2.0 - Ln) if Ln > 0.2 else x1_s
    y_bot, y_sbo, y_sbi = snap_y(-Wp / 2.0), snap_y(-(Wt / 2.0 + Ws)), snap_y(-Wt / 2.0)
    y_sti, y_sto, y_top = snap_y(Wt / 2.0), snap_y(Wt / 2.0 + Ws), snap_y(Wp / 2.0)
    gx0, gx1 = snap_x(-GND_L / 2.0), snap_x(GND_L / 2.0)
    gy0, gy1 = snap_y(-GND_W / 2.0), snap_y(GND_W / 2.0)

    f0, fc = 4.2e9, 2.4e9
    kappa = TAN_D * 2.0 * np.pi * f0 * EPS0 * EPS_R
    nr_ts, end_crit = 55000, 5e-5
    pad_eps = 1e-3

    def fmt_arr(arr): return ",".join(f"{v:.5f}" for v in arr)
    def box_xml(p1, p2, prio):
        return (
            f'        <Box Priority="{prio}">\n'
            f'          <P1 X="{p1[0]:.5f}" Y="{p1[1]:.5f}" Z="{p1[2]:.5f}"/>\n'
            f'          <P2 X="{p2[0]:.5f}" Y="{p2[1]:.5f}" Z="{p2[2]:.5f}"/>\n'
            f'        </Box>\n'
        )

    patch_boxes = ""
    patch_boxes += box_xml([x0_s - pad_eps, y_bot - pad_eps, SUB_H], [xs_s + pad_eps, y_top + pad_eps, SUB_H], 10)
    patch_boxes += box_xml([xs_s - pad_eps, y_sbi - pad_eps, SUB_H], [xc_s + pad_eps, y_sti + pad_eps, SUB_H], 10)
    patch_boxes += box_xml([xs_s - pad_eps, y_bot - pad_eps, SUB_H], [x1_s + pad_eps, y_sbo + pad_eps, SUB_H], 10)
    patch_boxes += box_xml([xs_s - pad_eps, y_sto - pad_eps, SUB_H], [x1_s + pad_eps, y_top + pad_eps, SUB_H], 10)

    xml_content = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<openEMS>
  <FDTD NumberOfTimesteps="{nr_ts}" f_max="{f0+fc:.6e}" endCriteria="{end_crit:.2e}" TimeStepFactor="0.90">
    <Excitation Type="0" f0="{f0:.6e}" fc="{fc:.6e}"/>
    <BoundaryCond xmin="PML_8" xmax="PML_8" ymin="PML_8" ymax="PML_8" zmin="PML_8" zmax="PML_8"/>
  </FDTD>
  <ContinuousStructure CoordSystem="0">
    <Properties>
      <Material Name="substrate">
        <Property Epsilon="{EPS_R:.5f}" Mue="1" Kappa="{kappa:.8e}"/>
        <Primitives>
{box_xml([-GND_L/2.0, -GND_W/2.0, 0.0], [GND_L/2.0, GND_W/2.0, SUB_H], 0)}        </Primitives>
      </Material>
      <Metal Name="gnd">
        <Primitives>
{box_xml([-GND_L/2.0, -GND_W/2.0, 0.0], [GND_L/2.0, GND_W/2.0, 0.0], 10)}        </Primitives>
      </Metal>
      <Metal Name="patch">
        <Primitives>
{patch_boxes}        </Primitives>
      </Metal>
      <LumpedElement Name="port_resist_1" Direction="2" Caps="1" R="{FEED_R:.3f}">
        <Primitives>
{box_xml([xf_s, 0.0, 0.0], [xf_s, 0.0, SUB_H], 5)}        </Primitives>
      </LumpedElement>
      <Excitation Name="port_excite_1" Type="0" Excite="0,0,-1">
        <Primitives>
{box_xml([xf_s, 0.0, 0.0], [xf_s, 0.0, SUB_H], 5)}        </Primitives>
      </Excitation>
      <ProbeBox Name="port_ut1" Type="0" Weight="-1">
        <Primitives>
{box_xml([xf_s, 0.0, 0.0], [xf_s, 0.0, SUB_H], 5)}        </Primitives>
      </ProbeBox>
      <ProbeBox Name="port_it1" Type="1" Weight="1" NormDir="2">
        <Primitives>
{box_xml([xf_s, 0.0, SUB_H/2.0], [xf_s, 0.0, SUB_H/2.0], 5)}        </Primitives>
      </ProbeBox>
      <ProbeBox Name="broadside_ex" Type="0" Weight="1">
        <Primitives>
{box_xml([-2.0, 0.0, z_probe], [2.0, 0.0, z_probe], 0)}        </Primitives>
      </ProbeBox>
    </Properties>
    <RectilinearGrid DeltaUnit="0.001" CoordSystem="0">
      <XLines>{fmt_arr(x_lines)}</XLines>
      <YLines>{fmt_arr(y_lines)}</YLines>
      <ZLines>{fmt_arr(z_lines)}</ZLines>
    </RectilinearGrid>
  </ContinuousStructure>
</openEMS>
"""
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(xml_content)

    n_cells = int(len(x_lines) * len(y_lines) * len(z_lines))
    t0 = time.perf_counter()
    proc = subprocess.run(
        [OPENEMS_BIN, "sim.xml", f"--numThreads={num_threads}"],
        cwd=sim_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"openEMS failed ({run_name}):\n{proc.stdout[-800:]}")
    pr = parse_lumped_port(sim_dir, F_EVAL_GHZ, FEED_R)
    obj = compute_objective(pr["freq_ghz"], pr["s11_db"], pr["broadside_metrics"])
    shutil.rmtree(sim_dir, ignore_errors=True)
    return {
        "n_cells": n_cells, "elapsed_s": float(elapsed),
        "actual_snapped_mm": {
            "Lp_eff": round(x1_s - x0_s, 4), "Wp_eff": round(y_top - y_bot, 4),
            "Ls_eff": round(x1_s - xs_s, 4), "Ln_eff": round(x1_s - xc_s, 4),
            "Wt_eff": round(y_sti - y_sbi, 4), "xf_eff": round(xf_s, 4),
        },
        **pr, **obj,
    }


def run_offline_surrogate_audit(ab_npz, ab_sum):
    print("\n================ [BLOCK 1] Strict Offline Surrogate Audit ================", flush=True)
    X_lf = ab_npz["X_lf"]
    y_lf_full = ab_npz["y_lf"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    X_hf = ab_npz["X_hf"]
    y_hf = ab_npz["y_hf"]
    S_hf = ab_npz["S_hf_re"] + 1j * ab_npz["S_hf_im"]

    U_lf = norm_u(X_lf)
    U_hf = norm_u(X_hf)
    true_sdb = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    y_lf_js = compute_cost_from_s11_vec(F_SUB_GHZ, true_sdb)  # 纯匹配代价 J_S (所有方法严格统一目标!)

    # 1.1 统一口径 5 折 CV（纯匹配代价 J_S，全部表征统一 12 阶 PCA + 32 次 MC + 相同核超参预算）
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    n_lf = len(y_lf_js)
    preds = {k: np.zeros(n_lf) for k in ["scalar", "complex_ri", "log_db", "power_spec", "hybrid"]}
    pred_ps_sdb = np.zeros((n_lf, len(F_SUB_GHZ)))
    std_ps_sdb = np.zeros((n_lf, len(F_SUB_GHZ)))

    def _fit_pca_gp_fold(U_tr, U_te, Y_tr, back_fn, n_modes=12, n_mc=32, seed=42):
        mu = Y_tr.mean(axis=0)
        Yc = Y_tr - mu
        _, _, Vt = np.linalg.svd(Yc, full_matrices=False)
        k = min(n_modes, Vt.shape[0], len(U_tr) - 2)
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
        eps = rng.standard_normal((n_mc, 1, k))
        Ys = (Zmu[None, :, :] + eps * Zsd[None, :, :]) @ Vk + mu
        sdbs = back_fn(Ys)
        M, N, Nf = sdbs.shape
        js = compute_cost_from_s11_vec(F_SUB_GHZ, sdbs.reshape(M * N, Nf)).reshape(M, N).mean(axis=0)
        return js, sdbs

    Y_ri = np.hstack([np.real(S_lf), np.imag(S_lf)])
    Y_db = np.clip(true_sdb, -45.0, -0.01)
    Y_pw = np.clip(np.abs(S_lf) ** 2, 1e-5, 0.999999)

    for fold, (tr, te) in enumerate(kf.split(U_lf)):
        sg = ScalarGPR(n_restarts=3, random_state=42 + fold).fit(U_lf[tr], y_lf_js[tr])
        preds["scalar"][te], _ = sg.predict_cost(U_lf[te])

        preds["complex_ri"][te], _ = _fit_pca_gp_fold(
            U_lf[tr], U_lf[te], Y_ri[tr],
            lambda Y: 20.0 * np.log10(np.clip(np.abs(Y[..., :len(F_SUB_GHZ)] + 1j * Y[..., len(F_SUB_GHZ):]), 1e-4, 0.999999)),
            n_modes=12, n_mc=32, seed=42 + fold,
        )
        preds["log_db"][te], _ = _fit_pca_gp_fold(
            U_lf[tr], U_lf[te], Y_db[tr],
            lambda Y: np.clip(Y, -45.0, -0.01),
            n_modes=12, n_mc=32, seed=42 + fold,
        )
        preds["power_spec"][te], ps_samps = _fit_pca_gp_fold(
            U_lf[tr], U_lf[te], Y_pw[tr],
            lambda Y: 10.0 * np.log10(np.clip(Y, 1e-4, 0.999999)),
            n_modes=12, n_mc=32, seed=42 + fold,
        )
        pred_ps_sdb[te] = np.mean(ps_samps, axis=0)
        std_ps_sdb[te] = np.std(ps_samps, axis=0)
        preds["hybrid"][te] = 0.5 * (preds["scalar"][te] + preds["power_spec"][te])

    cv_js_metrics = {}
    for k, p in preds.items():
        rho_all = float(spearmanr(y_lf_js, p).statistic)
        rho_24 = float(spearmanr(y_lf_js[41:], p[41:]).statistic)
        cv_js_metrics[k] = {
            "r2": float(r2_score(y_lf_js, p)),
            "rmse": float(np.sqrt(mean_squared_error(y_lf_js, p))),
            "mae_all": float(mean_absolute_error(y_lf_js, p)),
            "mae_init41": float(mean_absolute_error(y_lf_js[:41], p[:41])),
            "mae_infill24": float(mean_absolute_error(y_lf_js[41:], p[41:])),
            "spearman_all": rho_all,
            "spearman_infill24": rho_24,
        }
        print(
            f"  [Unified J_S 5-Fold CV] {k:11s}: R2={cv_js_metrics[k]['r2']:.4f} | "
            f"RMSE={cv_js_metrics[k]['rmse']:.3f} | MAE={cv_js_metrics[k]['mae_all']:.3f} "
            f"(init41={cv_js_metrics[k]['mae_init41']:.3f}, infill24={cv_js_metrics[k]['mae_infill24']:.3f}) | "
            f"Spearman={rho_all:.4f}",
            flush=True,
        )

    # 1.2 全 65 样本谱预测 RMSE 分位数分布（从已归档 5 折预测复算，完全一致）
    arch_pred_sdb = ab_npz["pred_cs_cv_sdb"]
    arch_std_sdb = ab_npz["std_cs_cv_sdb"]
    sample_rmse_db = np.sqrt(np.mean((true_sdb - arch_pred_sdb) ** 2, axis=1))
    order_rmse = np.argsort(sample_rmse_db)
    med_idx = int(order_rmse[len(order_rmse) // 2])
    p90_idx = int(order_rmse[int(0.9 * len(order_rmse))])
    in_1sig = float(np.mean(np.abs(true_sdb - arch_pred_sdb) <= arch_std_sdb) * 100.0)
    spec_dist = {
        "overall_rmse_db": float(np.sqrt(np.mean((true_sdb - arch_pred_sdb) ** 2))),
        "min_db": float(np.min(sample_rmse_db)),
        "p25_db": float(np.percentile(sample_rmse_db, 25)),
        "median_db": float(np.median(sample_rmse_db)),
        "p75_db": float(np.percentile(sample_rmse_db, 75)),
        "p90_db": float(np.percentile(sample_rmse_db, 90)),
        "max_db": float(np.max(sample_rmse_db)),
        "median_sample_id": med_idx + 1,
        "median_sample_rmse_db": float(sample_rmse_db[med_idx]),
        "sample61_rmse_db": float(sample_rmse_db[60]),
        "p90_sample_id": p90_idx + 1,
        "p90_sample_rmse_db": float(sample_rmse_db[p90_idx]),
        "pointwise_1sigma_cov_pct": in_1sig,
    }
    print(f"  [65-Sample Spec RMSE Dist] median=#{med_idx+1} ({spec_dist['median_db']:.3f} dB), "
          f"P90=#{p90_idx+1} ({spec_dist['p90_db']:.3f} dB), max={spec_dist['max_db']:.3f} dB, "
          f"1sigma_cov={in_1sig:.1f}%", flush=True)

    # 1.3 读取 24 个 LF 加点时的真实在线预测 MAE
    online_lf_errs = []
    with open(os.path.join(DATA_DIR, "design_b_mf_dataset.csv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["phase"] == "cs_infill" and row.get("pred_mu"):
                online_lf_errs.append(abs(float(row["cost"]) - float(row["pred_mu"])))
    online_lf_mae = float(np.mean(online_lf_errs)) if online_lf_errs else None
    print(f"  [Online LF Infill (#42..#65)] true sequential pred MAE = {online_lf_mae:.3f}", flush=True)

    # 1.4 完整 12 点 vs 11 点局部 (J<10) LOOCV（LF-only / Const-Bias / MF-AR1-GP）
    hlo = ab_sum["hf_loocv_cokriging"]
    y_true_hf = np.array(hlo["y_hf_true"], dtype=float)
    y_lf_hf = np.array(hlo["y_hf_lf_pred"], dtype=float)
    y_mf_hf = np.array(hlo["y_hf_mf_pred"], dtype=float)

    # 常数偏置 LOO 基线
    y_cb_hf = np.zeros_like(y_true_hf)
    for i in range(len(y_true_hf)):
        mask = np.arange(len(y_true_hf)) != i
        b_i = float(np.mean(y_true_hf[mask] - y_lf_hf[mask]))
        y_cb_hf[i] = y_lf_hf[i] + b_i

    def _m(yt, yp):
        return {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)),
        }

    m_loc = y_true_hf < 10.0
    loocv_table = {
        "all12_lf_only": _m(y_true_hf, y_lf_hf),
        "all12_const_bias": _m(y_true_hf, y_cb_hf),
        "all12_mf_ar1": _m(y_true_hf, y_mf_hf),
        "local11_lf_only": _m(y_true_hf[m_loc], y_lf_hf[m_loc]),
        "local11_const_bias": _m(y_true_hf[m_loc], y_cb_hf[m_loc]),
        "local11_mf_ar1": _m(y_true_hf[m_loc], y_mf_hf[m_loc]),
        "infill8_loocv_lf_only": _m(y_true_hf[4:], y_lf_hf[4:]),
        "infill8_loocv_const_bias": _m(y_true_hf[4:], y_cb_hf[4:]),
        "infill8_loocv_mf_ar1": _m(y_true_hf[4:], y_mf_hf[4:]),
    }
    print("  [HF LOOCV Complete Table]", flush=True)
    for k, v in loocv_table.items():
        print(f"    {k:26s}: MAE={v['mae']:.3f}, RMSE={v['rmse']:.3f}, R2={v['r2']:.4f}", flush=True)

    # 1.5 严格无未来信息泄漏的在线顺序前向预测误差（Rounds 1..4，分别用 4/6/8/10 个先验 HF 点预测新 2 点）
    mf_base = MultiFidelitySpectrumGPR(F_SUB_GHZ, n_modes=12, n_restarts=2, n_mc=32, random_state=700)
    mf_base.lf_model.fit(U_lf, S_lf)
    mf_base.lf_scalar.fit(U_lf, y_lf_full)
    mf_base.k = mf_base.lf_model.k
    j_lf_on_hf, sd_lf_on_hf = mf_base._predict_lf_base(U_hf)

    online_rounds = []
    pred_onl_lf, pred_onl_cb, pred_onl_ar1 = [], [], []
    true_onl = []
    for rd in range(4):
        n_tr = 4 + 2 * rd
        U_tr, y_tr, j_tr = U_hf[:n_tr], y_hf[:n_tr], j_lf_on_hf[:n_tr]
        U_te, y_te, j_te = U_hf[n_tr:n_tr + 2], y_hf[n_tr:n_tr + 2], j_lf_on_hf[n_tr:n_tr + 2]

        # 常数偏置在线模型
        b_cb = float(np.mean(y_tr - j_tr))
        p_cb = j_te + b_cb

        # AR1 残差 GP 在线模型（与 run_mf_ablation.py 第 271-284 行完全一致）
        A = np.column_stack([j_tr, np.ones(len(j_tr))])
        coef, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
        rho_r = float(np.clip(coef[0], 0.85, 1.15))
        bias_r = float(np.clip(coef[1], -8.0, 8.0))
        res_r = y_tr - (rho_r * j_tr + bias_r)
        kern_d = (
            ConstantKernel(4.0, (1e-3, 120.0))
            * Matern(length_scale=0.18, length_scale_bounds=(0.03, 5.0), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 4.0))
        )
        d_gp = GaussianProcessRegressor(
            kernel=kern_d, n_restarts_optimizer=4, normalize_y=False, random_state=700 + 100 + rd
        ).fit(U_tr, res_r)
        d_mu, d_sd = d_gp.predict(U_te, return_std=True)
        p_ar1 = rho_r * j_te + bias_r + d_mu

        pred_onl_lf.extend(j_te.tolist())
        pred_onl_cb.extend(p_cb.tolist())
        pred_onl_ar1.extend(p_ar1.tolist())
        true_onl.extend(y_te.tolist())
        online_rounds.append({
            "round": rd + 1, "n_train_hf": n_tr,
            "rho_j": rho_r, "bias_j": bias_r, "const_bias": b_cb,
            "true_pair": y_te.tolist(), "lf_pred_pair": j_te.tolist(),
            "cb_pred_pair": p_cb.tolist(), "ar1_pred_pair": p_ar1.tolist(),
        })
        print(
            f"  [Online Forward Rd {rd+1} (n_tr={n_tr:2d})] rho={rho_r:.3f}, b={bias_r:+.3f}, cb={b_cb:+.3f} | "
            f"true={[round(v,2) for v in y_te]} | LF={[round(v,2) for v in j_te]} | "
            f"CB={[round(v,2) for v in p_cb]} | AR1={[round(v,2) for v in p_ar1]}",
            flush=True,
        )

    online_hf_summary = {
        "rounds": online_rounds,
        "lf_only": _m(true_onl, pred_onl_lf),
        "const_bias": _m(true_onl, pred_onl_cb),
        "mf_ar1_gp": _m(true_onl, pred_onl_ar1),
    }
    print(
        f"  [Online Forward 8-Pt Summary] LF MAE={online_hf_summary['lf_only']['mae']:.3f}, "
        f"ConstBias MAE={online_hf_summary['const_bias']['mae']:.3f}, "
        f"AR1-GP MAE={online_hf_summary['mf_ar1_gp']['mae']:.3f}",
        flush=True,
    )

    return {
        "unified_js_5fold_cv": cv_js_metrics,
        "spectrum_rmse_dist": spec_dist,
        "online_lf_infill24_mae": online_lf_mae,
        "hf_loocv_complete": loocv_table,
        "hf_online_forward": online_hf_summary,
        "frozen_lf_ps": mf_base.lf_model,
        "frozen_lf_sc": mf_base.lf_scalar,
    }


def run_same_budget_hf_controls(ab_npz, lf_ps, lf_sc):
    print("\n================ [BLOCK 2] Same-Budget +8 HF PML_8 Controls ================", flush=True)
    X_hf_init = ab_npz["X_hf"][:4].copy()
    y_hf_init = ab_npz["y_hf"][:4].copy()
    tr_radii = [0.10, 0.075, 0.050, 0.030]
    kappas = [0.80, 0.55, 0.30, 0.10]

    # ---------- Control A: 信赖域随机局部搜索 (TR-Random, 4 shared anchors + 4x2=8 HF) ----------
    print("  --- Control A: Trust-Region Random Local Search (4 anchors + 8 HF PML_8) ---", flush=True)
    rng_r = np.random.default_rng(801)
    X_tr = [x.copy() for x in X_hf_init]
    y_tr = [float(v) for v in y_hf_init]
    tr_rows = []
    for rd in range(4):
        U_cur = norm_u(np.array(X_tr))
        u_best = U_cur[int(np.argmin(y_tr))]
        rad = tr_radii[rd]
        pair_x = []
        for slot, (r_mult, d_min) in enumerate([(1.0, 0.008), (1.35, 0.014)]):
            r_eff = min(0.18, rad * r_mult)
            lo_u = np.clip(u_best - r_eff, 0.0, 1.0)
            hi_u = np.clip(u_best + r_eff, 0.0, 1.0)
            cand = None
            U_ref = U_cur if slot == 0 else np.vstack([U_cur, norm_u(pair_x[0])[None, :]])
            for _ in range(200):
                u_try = lo_u + rng_r.random(len(BOUNDS_LOW)) * (hi_u - lo_u)
                x_try = repair_design(BOUNDS_LOW + u_try * (BOUNDS_HIGH - BOUNDS_LOW))
                u_f = norm_u(x_try)
                if np.min(np.linalg.norm(U_ref - u_f[None, :], axis=1)) >= d_min:
                    cand = x_try
                    break
            if cand is None:
                cand = repair_design(BOUNDS_LOW + (lo_u + rng_r.random(len(BOUNDS_LOW)) * (hi_u - lo_u)) * (BOUNDS_HIGH - BOUNDS_LOW))
            pair_x.append(cand)

        res_pair = eval_batch(pair_x, f"ctrl_tr_rand_r{rd}", fidelity="mf", max_workers=2, threads_per_worker=10)
        for r in res_pair:
            X_tr.append(np.array(r["x"], dtype=float))
            y_tr.append(float(r["cost"]))
            tr_rows.append({
                "hf_id": len(y_tr), "round": rd + 1, "x": [float(v) for v in r["x"]],
                "cost": float(r["cost"]), "cost_s11_only": float(r["cost_s11_only"]),
                "s11_b1_c": float(r["s11_b1_c"]), "s11_b1_max": float(r["s11_b1_max"]),
                "s11_b2_c": float(r["s11_b2_c"]), "s11_b2_max": float(r["s11_b2_max"]),
                "bw1_mhz": float(r["bw1_ghz"] * 1000), "bw2_mhz": float(r["bw2_ghz"] * 1000),
                "elapsed_s": float(r["elapsed_s"]), "n_cells": int(r["n_cells"]),
            })
        print(
            f"    [TR-Random Rd {rd+1}/4] pair={[round(r['cost'],2) for r in res_pair]} | best_HF={min(y_tr):.2f}",
            flush=True,
        )
    best_tr_i = int(np.argmin(y_tr))

    # ---------- Control B: 常数偏置多保真校正 (MF-ConstBias, 4 shared anchors + 4x2=8 HF) ----------
    print("  --- Control B: Constant-Bias Multi-Fidelity (4 anchors + 8 HF PML_8) ---", flush=True)
    cb_model = ConstBiasMultiFidelityModel(lf_ps, lf_sc)
    X_cb = [x.copy() for x in X_hf_init]
    y_cb = [float(v) for v in y_hf_init]
    cb_rows = []
    for rd in range(4):
        U_cur = norm_u(np.array(X_cb))
        y_cur = np.array(y_cb, dtype=float)
        cb_model.fit_bias(U_cur, y_cur)
        u_best = U_cur[int(np.argmin(y_cur))]
        rad = tr_radii[rd]
        x1, m1, s1 = pso_minimize_lcb(
            cb_model, U_cur, kappa=0.0, d_min=0.008, seed=700 + 10 * rd + 1,
            tr_center=u_best, tr_radius=rad,
        )
        U_aug = np.vstack([U_cur, norm_u(x1)[None, :]])
        x2, m2, s2 = pso_minimize_lcb(
            cb_model, U_aug, kappa=kappas[rd], d_min=0.014, seed=700 + 10 * rd + 2,
            tr_center=u_best, tr_radius=min(0.18, rad * 1.35),
        )
        res_pair = eval_batch([x1, x2], f"ctrl_cb_r{rd}", fidelity="mf", max_workers=2, threads_per_worker=10)
        for r, pm, ps in zip(res_pair, [m1, m2], [s1, s2]):
            X_cb.append(np.array(r["x"], dtype=float))
            y_cb.append(float(r["cost"]))
            cb_rows.append({
                "hf_id": len(y_cb), "round": rd + 1, "x": [float(v) for v in r["x"]],
                "bias": cb_model.bias, "pred_mu": float(pm), "pred_sd": float(ps),
                "cost": float(r["cost"]), "cost_s11_only": float(r["cost_s11_only"]),
                "s11_b1_c": float(r["s11_b1_c"]), "s11_b1_max": float(r["s11_b1_max"]),
                "s11_b2_c": float(r["s11_b2_c"]), "s11_b2_max": float(r["s11_b2_max"]),
                "bw1_mhz": float(r["bw1_ghz"] * 1000), "bw2_mhz": float(r["bw2_ghz"] * 1000),
                "elapsed_s": float(r["elapsed_s"]), "n_cells": int(r["n_cells"]),
            })
        print(
            f"    [MF-ConstBias Rd {rd+1}/4] b={cb_model.bias:+.2f} | pair={[round(r['cost'],2) for r in res_pair]} | best_HF={min(y_cb):.2f}",
            flush=True,
        )
    best_cb_i = int(np.argmin(y_cb))

    return {
        "tr_random": {
            "y_hf": y_tr, "X_hf": np.array(X_tr).tolist(), "infill_rows": tr_rows,
            "best_idx": best_tr_i + 1, "best_mf_cost": float(y_tr[best_tr_i]), "best_x": X_tr[best_tr_i].tolist(),
        },
        "mf_const_bias": {
            "y_hf": y_cb, "X_hf": np.array(X_cb).tolist(), "infill_rows": cb_rows,
            "best_idx": best_cb_i + 1, "best_mf_cost": float(y_cb[best_cb_i]), "best_x": X_cb[best_cb_i].tolist(),
        },
    }


def run_unified_fine_verification(ab_sum, hf_controls):
    print("\n================ [BLOCK 3] Unified Fine PML_8 (~284k) Verification of ALL 6 Champions ================", flush=True)
    champs = {
        "direct_pso": ab_sum["ablation_champions"]["direct_pso"]["x"],
        "scalar_gpr_sapso": ab_sum["ablation_champions"]["scalar_gpr_sapso"]["x"],
        "ps_gpr_sapso": ab_sum["ablation_champions"]["cs_gpr_sapso"]["x"],
        "tr_random_12hf": hf_controls["tr_random"]["best_x"],
        "mf_const_bias_12hf": hf_controls["mf_const_bias"]["best_x"],
        "mf_ar1_gp_12hf": ab_sum["ablation_champions"]["mf_cs_gpr_sapso"]["x"],
    }
    fine_results = {}
    fine_s11 = {}
    for name, x in champs.items():
        r = simulate_antenna(x, run_name=f"fine_verify_{name}", fidelity="hf", num_threads=16, cleanup=True)
        m1 = (r["freq_ghz"] >= 3.20) & (r["freq_ghz"] <= 3.80)
        m2 = (r["freq_ghz"] >= 4.60) & (r["freq_ghz"] <= 5.30)
        f1_dip = float(r["freq_ghz"][m1][int(np.argmin(r["s11_db"][m1]))])
        f2_dip = float(r["freq_ghz"][m2][int(np.argmin(r["s11_db"][m2]))])
        fine_results[name] = {
            "x": [float(v) for v in x],
            "n_cells": int(r["n_cells"]), "elapsed_s": float(r["elapsed_s"]),
            "cost": float(r["cost"]), "cost_s11_only": float(r["cost_s11_only"]),
            "bs_penalty": float(r["bs_penalty"]),
            "f1_dip_ghz": f1_dip, "s11_b1_c": float(r["s11_b1_c"]), "s11_b1_max": float(r["s11_b1_max"]),
            "bw1_10_mhz": float(r["bw1_ghz"] * 1000), "bw1_6_mhz": float(r["bw1_6db_ghz"] * 1000),
            "bw1_10_range": [float(v) for v in r["bw1_range"]],
            "bw1_6_range": [float(v) for v in r["bw1_6db_range"]],
            "f2_dip_ghz": f2_dip, "s11_b2_c": float(r["s11_b2_c"]), "s11_b2_max": float(r["s11_b2_max"]),
            "bw2_10_mhz": float(r["bw2_ghz"] * 1000), "bw2_6_mhz": float(r["bw2_6db_ghz"] * 1000),
            "bw2_10_range": [float(v) for v in r["bw2_range"]],
            "bw2_6_range": [float(v) for v in r["bw2_6db_range"]],
            "ex_bs_3p5_db": float(r["broadside_metrics"].get("ex_bs_3p5_db", np.nan)),
            "ex_bs_4p9_db": float(r["broadside_metrics"].get("ex_bs_4p9_db", np.nan)),
        }
        fine_s11[name] = r["s11_db"].astype(float)
        fr = fine_results[name]
        print(
            f"  [Fine PML_8] {name:20s}: cells={fr['n_cells']:,} ({fr['elapsed_s']:.1f}s) | "
            f"J_fine={fr['cost']:+6.2f} | B1={fr['s11_b1_c']:6.2f}dB (max {fr['s11_b1_max']:5.2f}, BW10={fr['bw1_10_mhz']:3.0f}) | "
            f"B2={fr['s11_b2_c']:6.2f}dB (max {fr['s11_b2_max']:5.2f}, BW10={fr['bw2_10_mhz']:3.0f}, f2={fr['f2_dip_ghz']:.2f})",
            flush=True,
        )

    print("\n================ [BLOCK 4] Fixed-PML / Fixed-Domain Pure Mesh Refinement (Design B) ================", flush=True)
    x_b = champs["mf_ar1_gp_12hf"]
    mesh_tiers = [
        ("pml8_fixed_coarse", 1.75, 4.2, 0.80),
        ("pml8_fixed_fine",   1.35, 3.8, 0.65),
        ("pml8_fixed_ultra",  1.05, 3.2, 0.50),
    ]
    mesh_conv = {}
    mesh_s11 = {}
    for tag, p_res, a_res, mg in mesh_tiers:
        rm = run_controlled_mesh_sim(x_b, f"mesh_ctrl_{tag}", p_res, a_res, mg, num_threads=16)
        m1 = (rm["freq_ghz"] >= 3.20) & (rm["freq_ghz"] <= 3.80)
        m2 = (rm["freq_ghz"] >= 4.60) & (rm["freq_ghz"] <= 5.30)
        f1_d = float(rm["freq_ghz"][m1][int(np.argmin(rm["s11_db"][m1]))])
        f2_d = float(rm["freq_ghz"][m2][int(np.argmin(rm["s11_db"][m2]))])
        mesh_conv[tag] = {
            "patch_res_mm": p_res, "n_cells": int(rm["n_cells"]), "elapsed_s": float(rm["elapsed_s"]),
            "actual_snapped_mm": rm["actual_snapped_mm"],
            "cost": float(rm["cost"]), "f1_dip_ghz": f1_d, "f2_dip_ghz": f2_d,
            "s11_b1_c": float(rm["s11_b1_c"]), "s11_b1_max": float(rm["s11_b1_max"]),
            "s11_b2_c": float(rm["s11_b2_c"]), "s11_b2_max": float(rm["s11_b2_max"]),
            "bw1_10_mhz": float(rm["bw1_ghz"] * 1000), "bw2_10_mhz": float(rm["bw2_ghz"] * 1000),
            "bw1_6_mhz": float(rm["bw1_6db_ghz"] * 1000), "bw2_6_mhz": float(rm["bw2_6db_ghz"] * 1000),
        }
        mesh_s11[tag] = rm["s11_db"].astype(float)
        mc = mesh_conv[tag]
        print(
            f"  [Fixed-PML8 {tag:18s}] cells={mc['n_cells']:,} ({mc['elapsed_s']:.1f}s) | "
            f"J={mc['cost']:+6.2f} | f1={mc['f1_dip_ghz']:.2f} ({mc['s11_b1_c']:.2f}, max {mc['s11_b1_max']:.2f}) | "
            f"f2={mc['f2_dip_ghz']:.2f} ({mc['s11_b2_c']:.2f}, max {mc['s11_b2_max']:.2f})",
            flush=True,
        )

    # 额外检查 Design B 精细 NF2FF 原始未裁剪效率与 3D 峰值
    power_balance = {}
    opt_sdir = os.path.join(SIM_WORK_ROOT, "design_b_opt_hf")
    if os.path.exists(os.path.join(opt_sdir, "port_ut1")) and os.path.exists(os.path.join(opt_sdir, "nf2ff_E_zp.h5")):
        pr_opt = parse_lumped_port(opt_sdir, F_EVAL_GHZ, FEED_R)
        th2d = np.arange(-180.0, 181.0, 2.0)
        ph2d = np.array([0.0, 90.0])
        for lbl, fhz in [("3p5GHz", 3.50e9), ("4p9GHz", 4.90e9)]:
            nf = run_nf2ff(opt_sdir, fhz, th2d, ph2d, out_name=f"nf2ff_chk_{lbl}")
            i_f = int(np.argmin(np.abs(pr_opt["freq_ghz"] - fhz / 1e9)))
            p_acc = float(pr_opt["p_acc"][i_f])
            p_rad = float(nf["Prad"])
            raw_eff = p_rad / max(p_acc, 1e-30) * 100.0
            s11_sq = float(np.abs(pr_opt["s11_complex"][i_f]) ** 2)
            power_balance[lbl] = {
                "Prad_W": p_rad, "Pacc_W": p_acc,
                "unclipped_rad_eff_pct": raw_eff,
                "unclipped_tot_eff_pct": raw_eff * (1.0 - s11_sq),
            }
            print(f"  [Power Balance {lbl}] Prad={p_rad:.4e} W, Pacc={p_acc:.4e} W -> raw RadEff={raw_eff:.2f}%", flush=True)

    return fine_results, fine_s11, mesh_conv, mesh_s11, power_balance


def main():
    t_start = time.perf_counter()
    only_block4 = "--only-block4" in sys.argv
    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"), allow_pickle=True)
    with open(os.path.join(DATA_DIR, "ablation_summary_v5.json"), "r", encoding="utf-8") as f:
        ab_sum = json.load(f)

    json_path = os.path.join(DATA_DIR, "rigorous_supplements_v6.json")
    npz_path = os.path.join(DATA_DIR, "rigorous_supplements_v6.npz")

    if only_block4 and os.path.exists(json_path) and os.path.exists(npz_path):
        print("Running ONLY Block 4 (Fixed-PML8 pure mesh refinement) and patching v6 JSON/NPZ...", flush=True)
        with open(json_path, "r", encoding="utf-8") as f:
            out_json = json.load(f)
        old_npz = dict(np.load(npz_path, allow_pickle=True))
        x_b = ab_sum["ablation_champions"]["mf_cs_gpr_sapso"]["x"]
        mesh_tiers = [
            ("pml8_fixed_coarse", 1.75, 4.2, 0.80),
            ("pml8_fixed_fine",   1.35, 3.8, 0.65),
            ("pml8_fixed_ultra",  1.05, 3.2, 0.50),
        ]
        mesh_conv = {}
        for tag, p_res, a_res, mg in mesh_tiers:
            rm = run_controlled_mesh_sim(x_b, f"mesh_ctrl_{tag}", p_res, a_res, mg, num_threads=16)
            m1 = (rm["freq_ghz"] >= 3.20) & (rm["freq_ghz"] <= 3.80)
            m2 = (rm["freq_ghz"] >= 4.60) & (rm["freq_ghz"] <= 5.30)
            f1_d = float(rm["freq_ghz"][m1][int(np.argmin(rm["s11_db"][m1]))])
            f2_d = float(rm["freq_ghz"][m2][int(np.argmin(rm["s11_db"][m2]))])
            mesh_conv[tag] = {
                "patch_res_mm": p_res, "n_cells": int(rm["n_cells"]), "elapsed_s": float(rm["elapsed_s"]),
                "actual_snapped_mm": rm["actual_snapped_mm"],
                "cost": float(rm["cost"]), "f1_dip_ghz": f1_d, "f2_dip_ghz": f2_d,
                "s11_b1_c": float(rm["s11_b1_c"]), "s11_b1_max": float(rm["s11_b1_max"]),
                "s11_b2_c": float(rm["s11_b2_c"]), "s11_b2_max": float(rm["s11_b2_max"]),
                "bw1_10_mhz": float(rm["bw1_ghz"] * 1000), "bw2_10_mhz": float(rm["bw2_ghz"] * 1000),
                "bw1_6_mhz": float(rm["bw1_6db_ghz"] * 1000), "bw2_6_mhz": float(rm["bw2_6db_ghz"] * 1000),
            }
            old_npz[f"mesh_s11_{tag}"] = rm["s11_db"].astype(float)
            mc = mesh_conv[tag]
            print(
                f"  [Fixed-PML8 {tag:18s}] cells={mc['n_cells']:,} ({mc['elapsed_s']:.1f}s) | "
                f"J={mc['cost']:+6.2f} | f1={mc['f1_dip_ghz']:.2f} ({mc['s11_b1_c']:.2f}, max {mc['s11_b1_max']:.2f}) | "
                f"f2={mc['f2_dip_ghz']:.2f} ({mc['s11_b2_c']:.2f}, max {mc['s11_b2_max']:.2f})",
                flush=True,
            )
        out_json["fixed_pml8_pure_mesh_refinement"] = mesh_conv
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(out_json, f, indent=2, ensure_ascii=False)
        np.savez(npz_path, **old_npz)
        print(f"Patched Block 4 cleanly in {time.perf_counter()-t_start:.1f}s!", flush=True)
        return

    audit = run_offline_surrogate_audit(ab_npz, ab_sum)
    hf_controls = run_same_budget_hf_controls(ab_npz, audit["frozen_lf_ps"], audit["frozen_lf_sc"])
    fine_res, fine_s11, mesh_conv, mesh_s11, power_balance = run_unified_fine_verification(ab_sum, hf_controls)

    out_json = {
        "wall_time_s": float(time.perf_counter() - t_start),
        "unified_js_5fold_cv": audit["unified_js_5fold_cv"],
        "spectrum_rmse_dist": audit["spectrum_rmse_dist"],
        "online_lf_infill24_mae": audit["online_lf_infill24_mae"],
        "hf_loocv_complete": audit["hf_loocv_complete"],
        "hf_online_forward": audit["hf_online_forward"],
        "same_budget_hf_controls": hf_controls,
        "unified_fine_pml8_champions": fine_res,
        "fixed_pml8_pure_mesh_refinement": mesh_conv,
        "unclipped_power_balance": power_balance,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    save_dict = {"freq_ghz": F_EVAL_GHZ}
    for k, arr in fine_s11.items():
        save_dict[f"fine_s11_{k}"] = arr
    for k, arr in mesh_s11.items():
        save_dict[f"mesh_s11_{k}"] = arr
    np.savez(npz_path, **save_dict)

    print(f"\nALL RIGOROUS SUPPLEMENTS COMPLETED in {out_json['wall_time_s']:.1f}s!", flush=True)
    print("Saved:", json_path)
    print("Saved:", npz_path)


if __name__ == "__main__":
    main()
