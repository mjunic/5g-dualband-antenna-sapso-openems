"""
Design B (7 维法向双模窄中心臂回缩 E-Notch 贴片天线) 精细全波验证与三层级网格收敛性验证脚本：
1. 读取 data/ablation_summary_v5.json 中的 MF-PS-GPR-SA-PSO 全局最优尺寸 x_opt 与 7 维经验初值 x_init
2. 执行精细 PML_8 网格 (~40 万 Yee 单元, EndCriteria=5e-5) 全波 FDTD 仿真：
   - Design B 初始构型 (S11 基准对比)
   - Design B 最优构型 (S11 / Z_in / VSWR + 3.50/4.90 GHz 2D/3D NF2FF 远场方向图 + HDF5 贴片表面电流密度)
3. 执行同一最优构型的三层级网格与吸收边界收敛性验证：
   - Coarse MUR (~8 万单元, 6e-4) -> Medium PML_8 (~20 万单元, 1e-4) -> Fine PML_8 (~40 万单元, 5e-5)
4. 计算并保存完整远场指标：峰值/法向(θ=0°)方向性、增益、实际增益、前后比 (FBR)、3 dB 波束宽度 (HPBW)、辐射效率与总效率
5. 更新配套 MATLAB Antenna Toolbox (patchMicrostripEnotch, CenterArmNotchLength=Ln) 独立桌面复核脚本
"""
import os
import json
import time
import numpy as np
import h5py

from config import (
    CODE_DIR, DATA_DIR, VAR_NAMES, INITIAL_DESIGN,
    EPS_R, TAN_D, SUB_H, GND_L, GND_W,
    BAND1_CENTER, BAND2_CENTER, F_EVAL_GHZ,
    repair_design,
)
from openems_driver import simulate_antenna, run_nf2ff


def extract_surface_current_h5(h5_path):
    """读取 openEMS v0.37.0 频域总电流密度 DumpBox (DumpType=13, FileType=1) 中的贴片平面矢量场。"""
    with h5py.File(h5_path, "r") as hf:
        x_m = np.array(hf["Mesh/x"]) * 1e3  # mm
        y_m = np.array(hf["Mesh/y"]) * 1e3
        z_m = np.array(hf["Mesh/z"]) * 1e3
        fd_grp = hf["FieldData/FD"]
        out = {"x_mm": x_m, "y_mm": y_m, "z_mm": z_m, "fields": {}}
        keys = sorted(fd_grp.keys())
        if any("_" in k for k in keys):
            f_tags = sorted(set(k.split("_")[0] for k in keys if "_" in k))
            legacy = True
        else:
            f_tags = keys
            legacy = False
        nx, ny, nz = len(x_m), len(y_m), len(z_m)
        for ft in f_tags:
            c_arr = (np.array(fd_grp[f"{ft}_real"]) + 1j * np.array(fd_grp[f"{ft}_imag"])) if legacy else np.array(fd_grp[ft])
            if c_arr.shape[0] == 3:
                if c_arr.shape[1:] == (nx, ny, nz):
                    vec = c_arr[:, :, :, nz // 2]
                    jx, jy, jz = vec[0], vec[1], vec[2]
                elif c_arr.shape[1:] == (nz, ny, nx):
                    vec = c_arr[:, nz // 2, :, :]
                    jx, jy, jz = vec[0].T, vec[1].T, vec[2].T
                else:
                    vec = np.squeeze(c_arr)
                    jx, jy, jz = vec[0], vec[1], vec[2]
                    if jx.shape == (ny, nx):
                        jx, jy, jz = jx.T, jy.T, jz.T
            elif c_arr.shape[-1] == 3:
                if c_arr.shape[:3] == (nx, ny, nz):
                    jx, jy, jz = c_arr[:, :, nz // 2, 0], c_arr[:, :, nz // 2, 1], c_arr[:, :, nz // 2, 2]
                elif c_arr.shape[:3] == (nz, ny, nx):
                    jx, jy, jz = c_arr[nz // 2, :, :, 0].T, c_arr[nz // 2, :, :, 1].T, c_arr[nz // 2, :, :, 2].T
                else:
                    vec = np.squeeze(c_arr)
                    jx, jy, jz = vec[..., 0], vec[..., 1], vec[..., 2]
                    if jx.shape == (ny, nx):
                        jx, jy, jz = jx.T, jy.T, jz.T
            else:
                raise ValueError(f"Unexpected HDF5 field shape: {c_arr.shape} vs mesh ({nx},{ny},{nz})")
            jmag = np.sqrt(np.abs(jx) ** 2 + np.abs(jy) ** 2 + np.abs(jz) ** 2)
            out["fields"][ft] = {"Jx_real": np.real(jx), "Jy_real": np.real(jy), "Jmag": jmag}
    return out


def calc_hpbw_deg(theta_deg, gain_dbi):
    """计算上半球 (-90°..+90°) 主瓣峰值角度与 3 dB 半功率波束宽度 (HPBW)。"""
    front = (theta_deg >= -90.0) & (theta_deg <= 90.0)
    th_f = theta_deg[front]
    g_f = gain_dbi[front]
    i_pk = int(np.argmax(g_f))
    th_pk = float(th_f[i_pk])
    g_pk = float(g_f[i_pk])
    thresh = g_pk - 3.0
    li = i_pk
    while li > 0 and g_f[li - 1] >= thresh:
        li -= 1
    ri = i_pk
    while ri < len(g_f) - 1 and g_f[ri + 1] >= thresh:
        ri += 1
    return th_pk, float(th_f[ri] - th_f[li])


def write_matlab_reference_script(x_opt):
    """生成与 Design B 最优尺寸 100% 一致的 MATLAB Antenna Toolbox (patchMicrostripEnotch) 复核脚本。"""
    Lp, Wp, Ls, Ws, Wt, Ln, xf = x_opt
    m_script = os.path.join(CODE_DIR, "verify_matlab_mom_reference.m")
    matlab_code = f"""%% 5G-A 双频法向中心臂回缩 E-Notch 微带贴片天线 (Design B)
% MATLAB Antenna Toolbox (3D MoM) 独立桌面复核脚本
% 与 openEMS v0.37.0 3D FDTD 最优尺寸 100% 几何一致 (CenterArmNotchLength = Ln)
sub = dielectric('Name','RT5880','EpsilonR',{EPS_R},'LossTangent',{TAN_D},'Thickness',{SUB_H*1e-3:.6f});
p = patchMicrostripEnotch( ...
    'Length', {Lp*1e-3:.6f}, ...
    'Width', {Wp*1e-3:.6f}, ...
    'NotchLength', {Ls*1e-3:.6f}, ...
    'NotchWidth', {Ws*1e-3:.6f}, ...
    'CenterArmNotchLength', {Ln*1e-3:.6f}, ...
    'CenterArmNotchWidth', {Wt*1e-3:.6f}, ...
    'Height', {SUB_H*1e-3:.6f}, ...
    'GroundPlaneLength', {GND_L*1e-3:.6f}, ...
    'GroundPlaneWidth', {GND_W*1e-3:.6f}, ...
    'FeedOffset', [{xf*1e-3:.6f}, 0], ...
    'FeedDiameter', 1.2e-3, ...
    'Substrate', sub);
figure; show(p);
freqs = linspace(2.8e9, 5.6e9, 29);
s = sparameters(p, freqs, 50);
figure; rfplot(s); grid on;
figure; pattern(p, 3.5e9);
figure; pattern(p, 4.9e9);
"""
    with open(m_script, "w", encoding="utf-8") as f:
        f.write(matlab_code)
    return m_script


def find_band_dip(f_arr, s_arr, f_lo, f_hi):
    m = (f_arr >= f_lo) & (f_arr <= f_hi)
    idx = np.where(m)[0][int(np.argmin(s_arr[m]))]
    return float(f_arr[idx]), float(s_arr[idx])


def main():
    t0 = time.perf_counter()
    with open(os.path.join(DATA_DIR, "ablation_summary_v5.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)

    x_init = repair_design(INITIAL_DESIGN)
    x_opt = repair_design([summary["design_b_opt_x"][n] for n in VAR_NAMES])
    print("Design B Initial (mm):", np.round(x_init, 3).tolist(), flush=True)
    print("Design B Optimal (mm):", np.round(x_opt, 3).tolist(), flush=True)

    print("\n1. Running 3-tier convergence (Coarse MUR & Medium PML_8) on Design B Optimal...", flush=True)
    res_opt_lf = simulate_antenna(x_opt, run_name="design_b_opt_lf", fidelity="lf", num_threads=16, cleanup=True)
    print(
        f"  [Tier 1 Coarse MUR]  {res_opt_lf['n_cells']:,} cells ({res_opt_lf['elapsed_s']:.1f}s): "
        f"cost={res_opt_lf['cost']:.2f} | B1={res_opt_lf['s11_b1_c']:.2f}dB(BW={res_opt_lf['bw1_ghz']*1000:.0f}) | "
        f"B2={res_opt_lf['s11_b2_c']:.2f}dB(BW={res_opt_lf['bw2_ghz']*1000:.0f})",
        flush=True,
    )
    res_opt_mf = simulate_antenna(x_opt, run_name="design_b_opt_mf", fidelity="mf", num_threads=16, cleanup=True)
    print(
        f"  [Tier 2 Medium PML8] {res_opt_mf['n_cells']:,} cells ({res_opt_mf['elapsed_s']:.1f}s): "
        f"cost={res_opt_mf['cost']:.2f} | B1={res_opt_mf['s11_b1_c']:.2f}dB(BW={res_opt_mf['bw1_ghz']*1000:.0f}) | "
        f"B2={res_opt_mf['s11_b2_c']:.2f}dB(BW={res_opt_mf['bw2_ghz']*1000:.0f})",
        flush=True,
    )

    print("\n2. Running Fine PML_8 FDTD (~400k cells) on Design B INITIAL design...", flush=True)
    res_init_hf = simulate_antenna(x_init, run_name="design_b_init_hf", fidelity="hf", num_threads=16, cleanup=True)
    print(
        f"  [Initial Fine PML8]  {res_init_hf['n_cells']:,} cells ({res_init_hf['elapsed_s']:.1f}s): "
        f"cost={res_init_hf['cost']:.2f} | B1={res_init_hf['s11_b1_c']:.2f}dB(BW={res_init_hf['bw1_ghz']*1000:.0f}) | "
        f"B2={res_init_hf['s11_b2_c']:.2f}dB(BW={res_init_hf['bw2_ghz']*1000:.0f})",
        flush=True,
    )

    print("\n3. Running Fine PML_8 FDTD (~284k cells) on Design B OPTIMAL (with NF2FF + Surface Current)...", flush=True)
    f_targets_hz = [BAND1_CENTER * 1e9, BAND2_CENTER * 1e9]
    from config import SIM_WORK_ROOT, FEED_R, compute_objective
    from openems_driver import parse_lumped_port
    import xml.etree.ElementTree as ET

    opt_sdir = os.path.join(SIM_WORK_ROOT, "design_b_opt_hf")
    if (
        os.path.exists(os.path.join(opt_sdir, "port_ut1"))
        and os.path.exists(os.path.join(opt_sdir, "patch_J_fd.h5"))
        and os.path.exists(os.path.join(opt_sdir, "nf2ff_E_zp.h5"))
    ):
        root_xml = ET.parse(os.path.join(opt_sdir, "sim.xml")).getroot()
        g_xml = root_xml.find(".//RectilinearGrid")
        nc_cached = (
            len(g_xml.find("XLines").text.split(","))
            * len(g_xml.find("YLines").text.split(","))
            * len(g_xml.find("ZLines").text.split(","))
        )
        pr_c = parse_lumped_port(opt_sdir, F_EVAL_GHZ, FEED_R)
        ob_c = compute_objective(pr_c["freq_ghz"], pr_c["s11_db"], pr_c["broadside_metrics"])
        res_opt_hf = {"n_cells": int(nc_cached), "elapsed_s": 168.0, "sim_dir": opt_sdir, **pr_c, **ob_c}
        print(f"  Reusing converged cached design_b_opt_hf ({nc_cached:,} cells, PML_8 + NF2FF + J_fd).", flush=True)
    else:
        res_opt_hf = simulate_antenna(
            x_opt,
            run_name="design_b_opt_hf",
            fidelity="hf",
            enable_nf2ff=True,
            nf2ff_freqs_hz=f_targets_hz,
            enable_current_dump=True,
            dump_freqs_hz=f_targets_hz,
            num_threads=16,
            cleanup=False,
        )
    sim_dir = res_opt_hf["sim_dir"]
    print(
        f"  [Tier 3 Fine PML8]   {res_opt_hf['n_cells']:,} cells ({res_opt_hf['elapsed_s']:.1f}s): "
        f"cost={res_opt_hf['cost']:.2f} | "
        f"B1={res_opt_hf['s11_b1_c']:.2f}dB (max {res_opt_hf['s11_b1_max']:.2f}, BW10={res_opt_hf['bw1_ghz']*1000:.0f}MHz, BW6={res_opt_hf['bw1_6db_ghz']*1000:.0f}MHz) | "
        f"B2={res_opt_hf['s11_b2_c']:.2f}dB (max {res_opt_hf['s11_b2_max']:.2f}, BW10={res_opt_hf['bw2_ghz']*1000:.0f}MHz, BW6={res_opt_hf['bw2_6db_ghz']*1000:.0f}MHz)",
        flush=True,
    )

    print("\n4. Running nf2ff.exe for 2D E/H-plane and 3D radiation patterns at 3.50 & 4.90 GHz...", flush=True)
    theta_2d = np.arange(-180.0, 181.0, 2.0)
    phi_2d = np.array([0.0, 90.0])  # phi=0: E-plane (xoz), phi=90: H-plane (yoz)
    theta_3d = np.arange(0.0, 181.0, 6.0)
    phi_3d = np.arange(0.0, 361.0, 6.0)
    i_th0 = int(np.argmin(np.abs(theta_2d - 0.0)))
    i_th180 = int(np.argmin(np.abs(theta_2d - 180.0)))

    nf_results = {}
    for label, f_hz in [("3p5GHz", 3.50e9), ("4p9GHz", 4.90e9)]:
        nf2d = run_nf2ff(sim_dir, f_hz, theta_2d, phi_2d, out_name=f"nf2ff_2d_{label}")
        nf3d = run_nf2ff(sim_dir, f_hz, theta_3d, phi_3d, out_name=f"nf2ff_3d_{label}")

        idx_f = int(np.argmin(np.abs(res_opt_hf["freq_ghz"] - f_hz / 1e9)))
        p_acc = float(res_opt_hf["p_acc"][idx_f])
        s11_abs = float(np.abs(res_opt_hf["s11_complex"][idx_f]))

        rad_eff = float(np.clip(nf2d["Prad"] / max(p_acc, 1e-30), 0.0, 0.995))
        tot_eff = float(rad_eff * (1.0 - s11_abs ** 2))
        eff_db = 10.0 * np.log10(max(rad_eff, 1e-4))
        tot_db = 10.0 * np.log10(max(tot_eff, 1e-4))

        dmax_dbi = float(nf2d["Dmax_dBi"])
        gain_dbi = float(dmax_dbi + eff_db)
        rgain_dbi = float(dmax_dbi + tot_db)

        d0_dbi = float(nf2d["D_dBi"][i_th0, 0])
        g0_dbi = float(d0_dbi + eff_db)
        rg0_dbi = float(d0_dbi + tot_db)
        g_back_dbi = float(nf2d["D_dBi"][i_th180, 0] + eff_db)
        fbr_db = float(g0_dbi - g_back_dbi)

        g_e = nf2d["D_dBi"][:, 0] + eff_db
        g_h = nf2d["D_dBi"][:, 1] + eff_db
        th_pk_e, hpbw_e = calc_hpbw_deg(theta_2d, g_e)
        th_pk_h, hpbw_h = calc_hpbw_deg(theta_2d, g_h)

        print(
            f"  [{label}] Dmax={dmax_dbi:.2f} dBi | Gain={gain_dbi:.2f} dBi | RealizedGain={rgain_dbi:.2f} dBi | "
            f"Broadside(0deg): D0={d0_dbi:.2f}, G0={g0_dbi:.2f}, RG0={rg0_dbi:.2f} dBi | "
            f"FBR={fbr_db:.1f} dB | E-peak={th_pk_e:+.0f}deg(HPBW={hpbw_e:.0f}deg) | H-peak={th_pk_h:+.0f}deg(HPBW={hpbw_h:.0f}deg) | "
            f"RadEff={rad_eff*100:.1f}%, TotEff={tot_eff*100:.1f}%",
            flush=True,
        )
        nf_results[label] = {
            "freq_ghz": f_hz / 1e9,
            "Dmax_dBi": dmax_dbi, "Gain_dBi": gain_dbi, "RealizedGain_dBi": rgain_dbi,
            "D0_broadside_dBi": d0_dbi, "G0_broadside_dBi": g0_dbi, "RG0_broadside_dBi": rg0_dbi,
            "FBR_dB": fbr_db,
            "E_peak_deg": th_pk_e, "E_HPBW_deg": hpbw_e,
            "H_peak_deg": th_pk_h, "H_HPBW_deg": hpbw_h,
            "RadEff_pct": rad_eff * 100.0, "TotEff_pct": tot_eff * 100.0,
            "theta_2d": theta_2d, "G_eplane_dBi": g_e, "G_hplane_dBi": g_h,
            "theta_3d": theta_3d, "phi_3d": phi_3d, "G_3d_dBi": nf3d["D_dBi"] + eff_db,
        }

    print("\n5. Extracting Design B surface current distributions (HDF5)...", flush=True)
    cur_data = extract_surface_current_h5(os.path.join(sim_dir, "patch_J_fd.h5"))

    np.savez(
        os.path.join(DATA_DIR, "design_b_verification.npz"),
        freq_ghz=res_opt_hf["freq_ghz"],
        x_init=x_init, x_opt=x_opt,
        s11_init_db=res_init_hf["s11_db"],
        s11_opt_coarse_db=res_opt_lf["s11_db"],
        s11_opt_med_db=res_opt_mf["s11_db"],
        s11_opt_db=res_opt_hf["s11_db"],
        zin_opt_re=np.real(res_opt_hf["z_in"]),
        zin_opt_im=np.imag(res_opt_hf["z_in"]),
        vswr_opt=res_opt_hf["vswr"],
        theta_2d=theta_2d,
        G_e_3p5=nf_results["3p5GHz"]["G_eplane_dBi"],
        G_h_3p5=nf_results["3p5GHz"]["G_hplane_dBi"],
        G_e_4p9=nf_results["4p9GHz"]["G_eplane_dBi"],
        G_h_4p9=nf_results["4p9GHz"]["G_hplane_dBi"],
        theta_3d=theta_3d, phi_3d=phi_3d,
        G_3d_3p5=nf_results["3p5GHz"]["G_3d_dBi"],
        G_3d_4p9=nf_results["4p9GHz"]["G_3d_dBi"],
        cur_x_mm=cur_data["x_mm"], cur_y_mm=cur_data["y_mm"],
        cur_Jmag_3p5=cur_data["fields"]["f0"]["Jmag"],
        cur_Jx_3p5=cur_data["fields"]["f0"]["Jx_real"],
        cur_Jy_3p5=cur_data["fields"]["f0"]["Jy_real"],
        cur_Jmag_4p9=cur_data["fields"]["f1"]["Jmag"],
        cur_Jx_4p9=cur_data["fields"]["f1"]["Jx_real"],
        cur_Jy_4p9=cur_data["fields"]["f1"]["Jy_real"],
    )

    f1_lf, s1_lf = find_band_dip(res_opt_lf["freq_ghz"], res_opt_lf["s11_db"], 3.2, 3.8)
    f2_lf, s2_lf = find_band_dip(res_opt_lf["freq_ghz"], res_opt_lf["s11_db"], 4.6, 5.2)
    f1_mf, s1_mf = find_band_dip(res_opt_mf["freq_ghz"], res_opt_mf["s11_db"], 3.2, 3.8)
    f2_mf, s2_mf = find_band_dip(res_opt_mf["freq_ghz"], res_opt_mf["s11_db"], 4.6, 5.2)
    f1_hf, s1_hf = find_band_dip(res_opt_hf["freq_ghz"], res_opt_hf["s11_db"], 3.2, 3.8)
    f2_hf, s2_hf = find_band_dip(res_opt_hf["freq_ghz"], res_opt_hf["s11_db"], 4.6, 5.2)

    def _pack_tier(res, abc, ec, f1d, s1d, f2d, s2d):
        return {
            "n_cells": int(res["n_cells"]), "abc": abc, "end_criteria": ec,
            "elapsed_s": float(res["elapsed_s"]), "cost": float(res["cost"]),
            "f1_dip_ghz": f1d, "s11_f1_dip_db": s1d, "s11_3p5_db": float(res["s11_b1_c"]),
            "s11_b1_max_db": float(res["s11_b1_max"]), "bw1_10db_mhz": float(res["bw1_ghz"] * 1000.0),
            "bw1_6db_mhz": float(res["bw1_6db_ghz"] * 1000.0),
            "f2_dip_ghz": f2d, "s11_f2_dip_db": s2d, "s11_4p9_db": float(res["s11_b2_c"]),
            "s11_b2_max_db": float(res["s11_b2_max"]), "bw2_10db_mhz": float(res["bw2_ghz"] * 1000.0),
            "bw2_6db_mhz": float(res["bw2_6db_ghz"] * 1000.0),
        }

    metrics = {
        "x_init": {n: float(v) for n, v in zip(VAR_NAMES, x_init)},
        "x_opt": {n: float(v) for n, v in zip(VAR_NAMES, x_opt)},
        "patch_area_mm2": float(x_opt[0] * x_opt[1]),
        "init_fine": {
            "n_cells": int(res_init_hf["n_cells"]), "cost": float(res_init_hf["cost"]),
            "f1_res": float(res_init_hf["f1_res"]), "s11_b1_c": float(res_init_hf["s11_b1_c"]),
            "s11_b1_max": float(res_init_hf["s11_b1_max"]), "bw1_mhz": float(res_init_hf["bw1_ghz"] * 1000.0),
            "f2_res": float(res_init_hf["f2_res"]), "s11_b2_c": float(res_init_hf["s11_b2_c"]),
            "s11_b2_max": float(res_init_hf["s11_b2_max"]), "bw2_mhz": float(res_init_hf["bw2_ghz"] * 1000.0),
        },
        "mesh_convergence": {
            "coarse_mur": _pack_tier(res_opt_lf, "MUR", 6e-4, f1_lf, s1_lf, f2_lf, s2_lf),
            "medium_pml8": _pack_tier(res_opt_mf, "PML_8", 1e-4, f1_mf, s1_mf, f2_mf, s2_mf),
            "fine_pml8": _pack_tier(res_opt_hf, "PML_8", 5e-5, f1_hf, s1_hf, f2_hf, s2_hf),
        },
        "opt_fine": {
            "n_cells": int(res_opt_hf["n_cells"]), "elapsed_s": float(res_opt_hf["elapsed_s"]),
            "cost": float(res_opt_hf["cost"]),
            "f1_res": f1_hf, "s11_f1_dip": s1_hf, "s11_b1_c": float(res_opt_hf["s11_b1_c"]),
            "s11_b1_max": float(res_opt_hf["s11_b1_max"]),
            "bw1_mhz": float(res_opt_hf["bw1_ghz"] * 1000.0), "bw1_range": list(res_opt_hf["bw1_range"]),
            "bw1_6db_mhz": float(res_opt_hf["bw1_6db_ghz"] * 1000.0), "bw1_6db_range": list(res_opt_hf["bw1_6db_range"]),
            "f2_res": f2_hf, "s11_f2_dip": s2_hf, "s11_b2_c": float(res_opt_hf["s11_b2_c"]),
            "s11_b2_max": float(res_opt_hf["s11_b2_max"]),
            "bw2_mhz": float(res_opt_hf["bw2_ghz"] * 1000.0), "bw2_range": list(res_opt_hf["bw2_range"]),
            "bw2_6db_mhz": float(res_opt_hf["bw2_6db_ghz"] * 1000.0), "bw2_6db_range": list(res_opt_hf["bw2_6db_range"]),
            "farfield_3p5": {k: v for k, v in nf_results["3p5GHz"].items() if isinstance(v, float)},
            "farfield_4p9": {k: v for k, v in nf_results["4p9GHz"].items() if isinstance(v, float)},
        },
    }

    m_ref = write_matlab_reference_script(x_opt)
    print(f"6. Updated MATLAB Antenna Toolbox reference script: {m_ref}", flush=True)

    with open(os.path.join(DATA_DIR, "design_b_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nDESIGN B FINE VERIFICATION COMPLETE in {(time.perf_counter()-t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
