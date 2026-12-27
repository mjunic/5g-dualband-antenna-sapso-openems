"""
纯 Python 驱动 openEMS v0.37.0 (3D 全波 FDTD) 与 nf2ff.exe 多保真度联调引擎
支持：
1. 同时兼容 6D E 形贴片 (Ln=0, Design A) 与 7D 中心臂回缩 E-Notch 贴片 (Ln>=0, Design B)
2. 支持三层级保真度配置：
   - fidelity="lf"：优化低保真网格（MUR 边界，~8 万 Yee 单元，EndCriteria=6e-4，单次 ~18-25 s）
   - fidelity="mf"：Co-Kriging 在线校准高保真网格（PML_8 边界，~22 万 Yee 单元，EndCriteria=1e-4，单次 ~110-140 s）
   - fidelity="hf"：终验精细网格（PML_8 边界，~40 万 Yee 单元，EndCriteria=5e-5，含 NF2FF 与表面电流导出）
3. 内置零额外耗时法向 (+z 轴) 电场探针 (broadside_ex)，无需开启 NF2FF 即可实时监测双频法向辐射纯度
"""
import os
import shutil
import subprocess
import time
import numpy as np
import h5py

from config import (
    OPENEMS_ROOT, SIM_WORK_ROOT,
    EPS_R, TAN_D, SUB_H, GND_L, GND_W, FEED_R,
    F_EVAL_GHZ, BAND1_CENTER, BAND2_CENTER,
    repair_design, compute_objective,
)

C0 = 299792458.0
EPS0 = 8.854187817e-12


def _resolve_openems_binary(exe_name):
    candidates = [
        os.path.join(OPENEMS_ROOT, "openEMS", exe_name),
        os.path.join(OPENEMS_ROOT, exe_name),
        shutil.which(exe_name) or "",
        shutil.which(exe_name.replace(".exe", "")) or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return candidates[0]


OPENEMS_BIN = _resolve_openems_binary("openEMS.exe")
NF2FF_BIN = _resolve_openems_binary("nf2ff.exe")


def unpack_geometry(x):
    """统一解包 6D (Ln=0) 或 7D 几何参数。"""
    arr = np.asarray(x, dtype=float)
    if len(arr) == 6:
        Lp, Wp, Ls, Ws, Wt, xf = arr
        Ln = 0.0
    elif len(arr) == 7:
        Lp, Wp, Ls, Ws, Wt, Ln, xf = arr
    else:
        raise ValueError(f"Expected 6D or 7D vector, got shape {arr.shape}")
    return float(Lp), float(Wp), float(Ls), float(Ws), float(Wt), float(Ln), float(xf)


def smooth_mesh_1d(fixed_lines, max_res, ratio=1.4):
    pts = np.sort(np.unique(np.round(np.asarray(fixed_lines, dtype=float), 5)))
    out = [pts[0]]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        span = b - a
        if span < 1e-4:
            continue
        if span <= max_res:
            out.append(b)
            continue
        n = int(np.ceil(span / max_res))
        out.extend(np.linspace(a, b, n + 1)[1:].tolist())
    arr = np.unique(np.round(np.asarray(out, dtype=float), 5))
    for _ in range(6):
        new_pts = [arr[0]]
        changed = False
        for i in range(len(arr) - 1):
            a, b = arr[i], arr[i + 1]
            d = b - a
            d_prev = (arr[i] - arr[i - 1]) if i > 0 else d
            d_next = (arr[i + 2] - arr[i + 1]) if i < len(arr) - 2 else d
            d_allow = min(max_res, ratio * min(d_prev, d_next))
            if d > d_allow * 1.15 and d > 0.4:
                n = max(2, int(np.ceil(d / max(d_allow, 0.4))))
                new_pts.extend(np.linspace(a, b, n + 1)[1:].tolist())
                changed = True
            else:
                new_pts.append(b)
        arr = np.unique(np.round(np.asarray(new_pts, dtype=float), 5))
        if not changed:
            break
    return arr


def build_grid(x, fidelity="lf"):
    """为 6D/7D E-Notch 贴片生成三层级保真度非均匀 FDTD 网格（单位：mm）。"""
    Lp, Wp, Ls, Ws, Wt, Ln, xf = unpack_geometry(x)

    x_patch_edges = [-Lp / 2.0, Lp / 2.0 - Ls, Lp / 2.0]
    if Ln > 0.2:
        x_patch_edges.append(Lp / 2.0 - Ln)
    y_patch_edges = [
        -Wp / 2.0,
        -(Wt / 2.0 + Ws),
        -Wt / 2.0,
        0.0,
        Wt / 2.0,
        Wt / 2.0 + Ws,
        Wp / 2.0,
    ]

    if fidelity == "hf":
        patch_res, air_res, sub_cells = 1.35, 3.8, 4
        air_xy, air_z_top, air_z_bot = 16.0, 22.0, 12.0
        use_pml, min_gap = True, 0.65
    elif fidelity == "mf":
        patch_res, air_res, sub_cells = 1.75, 4.2, 4
        air_xy, air_z_top, air_z_bot = 15.0, 20.0, 10.0
        use_pml, min_gap = True, 0.80
    else:  # "lf"
        patch_res, air_res, sub_cells = 1.80, 4.3, 4
        air_xy, air_z_top, air_z_bot = 15.0, 20.0, 10.0
        use_pml, min_gap = False, 0.85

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

    x_lines = smooth_mesh_1d(clean_lines(x_fixed, x_must, min_gap), air_res, ratio=1.5)
    y_lines = smooth_mesh_1d(clean_lines(y_fixed, y_must, min_gap), air_res, ratio=1.5)
    z_lines = smooth_mesh_1d(clean_lines(z_fixed, z_must, 0.55), air_res, ratio=1.5)

    def enforce_min_step(lines, min_step=0.55):
        arr = np.sort(np.unique(np.round(lines, 5)))
        out = [arr[0]]
        for p in arr[1:-1]:
            if p - out[-1] >= min_step and arr[-1] - p >= min_step:
                out.append(p)
        out.append(arr[-1])
        return np.asarray(out, dtype=float)

    x_lines = enforce_min_step(x_lines, 0.55)
    y_lines = enforce_min_step(y_lines, 0.55)
    z_lines = enforce_min_step(z_lines, 0.50)

    if use_pml:
        def add_pml(lines, n_pml=8):
            dl_l = lines[1] - lines[0]
            dl_r = lines[-1] - lines[-2]
            left = [lines[0] - k * dl_l for k in range(n_pml, 0, -1)]
            right = [lines[-1] + k * dl_r for k in range(1, n_pml + 1)]
            return np.concatenate([left, lines, right])

        x_lines = add_pml(x_lines, 8)
        y_lines = add_pml(y_lines, 8)
        z_lines = add_pml(z_lines, 8)
        pad = 10
    else:
        pad = 3

    nf2ff_box = (
        [x_lines[pad], y_lines[pad], z_lines[pad]],
        [x_lines[-pad - 1], y_lines[-pad - 1], z_lines[-pad - 1]],
    )
    return x_lines, y_lines, z_lines, nf2ff_box, use_pml


def write_openems_xml(
    xml_path,
    x,
    fidelity="lf",
    enable_nf2ff=False,
    nf2ff_freqs_hz=None,
    enable_current_dump=False,
    dump_freqs_hz=None,
):
    """生成标准 openEMS v0.37.0 / CSXCAD XML 输入文件（兼容 6D 与 7D 回缩中心臂 E-Notch）。"""
    Lp, Wp, Ls, Ws, Wt, Ln, xf = unpack_geometry(x)
    x_lines, y_lines, z_lines, nf2ff_box, use_pml = build_grid(x, fidelity=fidelity)
    xf = float(x_lines[int(np.argmin(np.abs(x_lines - xf)))])
    z_probe = float(z_lines[int(np.argmin(np.abs(z_lines - (SUB_H + 15.0))))])

    f0, fc = 4.2e9, 2.4e9
    f_max = f0 + fc
    kappa = TAN_D * 2.0 * np.pi * f0 * EPS0 * EPS_R

    if fidelity == "hf":
        nr_ts, end_crit = 45000, 5e-5
    elif fidelity == "mf":
        nr_ts, end_crit = 35000, 1e-4
    else:
        nr_ts, end_crit = 25000, 6e-4
    bc_tag = "PML_8" if use_pml else "MUR"

    def fmt_arr(arr):
        return ",".join(f"{v:.5f}" for v in arr)

    def box_xml(p1, p2, prio):
        return (
            f'          <Box Priority="{prio}">\n'
            f'            <P1 X="{p1[0]:.5f}" Y="{p1[1]:.5f}" Z="{p1[2]:.5f}"/>\n'
            f'            <P2 X="{p2[0]:.5f}" Y="{p2[1]:.5f}" Z="{p2[2]:.5f}"/>\n'
            f'          </Box>\n'
        )

    # 将贴片关键边界与馈电点精确对齐至 Yee 网格线并施加 1e-4 mm 数值容差外扩，
    # 彻底消除 CSXCAD 浮点舍入导致的边缘 Yee 单元随机丢弃与 1 单元断缝问题！
    def _snap(lines, val):
        return float(lines[int(np.argmin(np.abs(lines - val)))])

    x0 = _snap(x_lines, -Lp / 2.0)
    x_slot = _snap(x_lines, Lp / 2.0 - Ls)
    x_notch = _snap(x_lines, Lp / 2.0 - Ln) if Ln > 0.2 else _snap(x_lines, Lp / 2.0)
    x1 = _snap(x_lines, Lp / 2.0)
    y_lo = _snap(y_lines, -Wp / 2.0)
    y_sl_lo = _snap(y_lines, -(Wt / 2.0 + Ws))
    y_arm_lo = _snap(y_lines, -Wt / 2.0)
    y_arm_hi = _snap(y_lines, Wt / 2.0)
    y_sl_hi = _snap(y_lines, Wt / 2.0 + Ws)
    y_hi = _snap(y_lines, Wp / 2.0)
    eps = 1e-3  # 1 micrometer outward pad (<< 0.5 mm Yee cell) guarantees exact edge inclusion in CSXCAD

    # 4 块严格共线搭接矩形（与 MATLAB patchMicrostripEnotch 几何 100% 等价）
    patch_boxes = [
        ([x0 - eps, y_lo - eps, SUB_H], [x_slot + eps, y_hi + eps, SUB_H]),           # 后端主干
        ([x_slot - eps, y_arm_lo - eps, SUB_H], [x_notch + eps, y_arm_hi + eps, SUB_H]), # 中心臂(可回缩 Ln)
        ([x_slot - eps, y_sl_hi - eps, SUB_H], [x1 + eps, y_hi + eps, SUB_H]),        # 上外臂
        ([x_slot - eps, y_lo - eps, SUB_H], [x1 + eps, y_sl_lo + eps, SUB_H]),        # 下外臂
    ]
    patch_prims = "".join(box_xml(p1, p2, 10) for p1, p2 in patch_boxes if p2[0] > p1[0] + 0.05)

    nf2ff_xml = ""
    if enable_nf2ff and nf2ff_freqs_hz:
        freq_str = ",".join(f"{f:.6e}" for f in nf2ff_freqs_hz)
        s0, s1 = nf2ff_box
        planes = [
            ("xn", [s0[0], s0[1], s0[2]], [s0[0], s1[1], s1[2]]),
            ("xp", [s1[0], s0[1], s0[2]], [s1[0], s1[1], s1[2]]),
            ("yn", [s0[0], s0[1], s0[2]], [s1[0], s0[1], s1[2]]),
            ("yp", [s0[0], s1[1], s0[2]], [s1[0], s1[1], s1[2]]),
            ("zn", [s0[0], s0[1], s0[2]], [s1[0], s1[1], s0[2]]),
            ("zp", [s0[0], s0[1], s1[2]], [s1[0], s1[1], s1[2]]),
        ]
        for tag, p1, p2 in planes:
            for field, dtype in [("E", 10), ("H", 11)]:
                name = f"nf2ff_{field}_{tag}"
                nf2ff_xml += (
                    f'      <DumpBox Name="{name}" DumpType="{dtype}" DumpMode="1" FileType="1">\n'
                    f'        <FD_Samples>{freq_str}</FD_Samples>\n'
                    f'        <Primitives>\n'
                    f'{box_xml(p1, p2, 0)}'
                    f'        </Primitives>\n'
                    f'      </DumpBox>\n'
                )

    cur_xml = ""
    if enable_current_dump and dump_freqs_hz:
        freq_str = ",".join(f"{f:.6e}" for f in dump_freqs_hz)
        p1_c = [-Lp / 2.0 - 2.0, -Wp / 2.0 - 2.0, SUB_H]
        p2_c = [Lp / 2.0 + 2.0, Wp / 2.0 + 2.0, SUB_H]
        cur_xml += (
            f'      <DumpBox Name="patch_J_fd" DumpType="13" DumpMode="1" FileType="1">\n'
            f'        <FD_Samples>{freq_str}</FD_Samples>\n'
            f'        <Primitives>\n'
            f'{box_xml(p1_c, p2_c, 0)}'
            f'        </Primitives>\n'
            f'      </DumpBox>\n'
        )

    # 零额外耗时 +z 轴法向共极化电场探针 (x方向线积分)
    bs_probe_xml = (
        f'      <ProbeBox Name="broadside_ex" Type="0" Weight="1">\n'
        f'        <Primitives>\n'
        f'{box_xml([-2.0, 0.0, z_probe], [2.0, 0.0, z_probe], 0)}'
        f'        </Primitives>\n'
        f'      </ProbeBox>\n'
    )

    xml_content = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<openEMS>
  <FDTD NumberOfTimesteps="{nr_ts}" f_max="{f_max:.6e}" endCriteria="{end_crit:.2e}" TimeStepFactor="0.90">
    <Excitation Type="0" f0="{f0:.6e}" fc="{fc:.6e}"/>
    <BoundaryCond xmin="{bc_tag}" xmax="{bc_tag}" ymin="{bc_tag}" ymax="{bc_tag}" zmin="{bc_tag}" zmax="{bc_tag}"/>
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
{patch_prims}        </Primitives>
      </Metal>
      <LumpedElement Name="port_resist_1" Direction="2" Caps="1" R="{FEED_R:.3f}">
        <Primitives>
{box_xml([xf, 0.0, 0.0], [xf, 0.0, SUB_H], 5)}        </Primitives>
      </LumpedElement>
      <Excitation Name="port_excite_1" Type="0" Excite="0,0,-1">
        <Primitives>
{box_xml([xf, 0.0, 0.0], [xf, 0.0, SUB_H], 5)}        </Primitives>
      </Excitation>
      <ProbeBox Name="port_ut1" Type="0" Weight="-1">
        <Primitives>
{box_xml([xf, 0.0, 0.0], [xf, 0.0, SUB_H], 5)}        </Primitives>
      </ProbeBox>
      <ProbeBox Name="port_it1" Type="1" Weight="1" NormDir="2">
        <Primitives>
{box_xml([xf, 0.0, SUB_H/2.0], [xf, 0.0, SUB_H/2.0], 5)}        </Primitives>
      </ProbeBox>
{bs_probe_xml}{nf2ff_xml}{cur_xml}    </Properties>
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
    return len(x_lines) * len(y_lines) * len(z_lines)


def dft_time2freq(t, val, freq_hz):
    dt = t[1] - t[0]
    phase = np.exp(-1j * 2.0 * np.pi * np.outer(freq_hz, t))
    return 2.0 * dt * (phase @ val)


def parse_lumped_port(sim_dir, freq_ghz=F_EVAL_GHZ, ref_z=FEED_R):
    u_data = np.loadtxt(os.path.join(sim_dir, "port_ut1"), comments="%")
    i_data = np.loadtxt(os.path.join(sim_dir, "port_it1"), comments="%")
    t_u, u_t = u_data[:, 0], u_data[:, 1]
    t_i, i_t = i_data[:, 0], i_data[:, 1]

    freq_hz = np.asarray(freq_ghz, dtype=float) * 1e9
    u_f = dft_time2freq(t_u, u_t, freq_hz)
    i_f = dft_time2freq(t_i, i_t, freq_hz)

    z_in = u_f / i_f
    uf_inc = 0.5 * (u_f + i_f * ref_z)
    if_inc = 0.5 * (i_f + u_f / ref_z)
    uf_ref = u_f - uf_inc
    s11 = uf_ref / uf_inc
    s11_mag = np.clip(np.abs(s11), 1e-6, 0.999999)
    s11_db = 20.0 * np.log10(s11_mag)
    vswr = (1.0 + s11_mag) / np.maximum(1.0 - s11_mag, 1e-6)
    p_acc = 0.5 * np.real(u_f * np.conj(i_f))
    p_inc = 0.5 * np.real(uf_inc * np.conj(if_inc))

    # 读取零耗时 +z 法向电场探针（若存在）
    bs_metrics = {}
    bs_path = os.path.join(sim_dir, "broadside_ex")
    if os.path.exists(bs_path):
        e_data = np.loadtxt(bs_path, comments="%")
        e_f = dft_time2freq(e_data[:, 0], e_data[:, 1], np.array([BAND1_CENTER * 1e9, BAND2_CENTER * 1e9]))
        i35 = int(np.argmin(np.abs(freq_ghz - BAND1_CENTER)))
        i49 = int(np.argmin(np.abs(freq_ghz - BAND2_CENTER)))
        r35 = np.abs(e_f[0]) / max(np.abs(uf_inc[i35]), 1e-30)
        r49 = np.abs(e_f[1]) / max(np.abs(uf_inc[i49]), 1e-30)
        bs_metrics["ex_bs_3p5_db"] = float(20.0 * np.log10(max(r35, 1e-12)))
        bs_metrics["ex_bs_4p9_db"] = float(20.0 * np.log10(max(r49, 1e-12)))

    return {
        "freq_ghz": np.asarray(freq_ghz, dtype=float),
        "s11_complex": s11,
        "s11_db": s11_db,
        "z_in": z_in,
        "vswr": vswr,
        "p_acc": p_acc,
        "p_inc": p_inc,
        "broadside_metrics": bs_metrics,
    }


def run_nf2ff(sim_dir, freq_hz, theta_deg, phi_deg, center_m=(0.0, 0.0, SUB_H * 0.5e-3), out_name="nf2ff_res"):
    theta_rad = np.deg2rad(theta_deg)
    phi_rad = np.deg2rad(phi_deg)
    planes_xml = ""
    for tag in ["xn", "xp", "yn", "yp", "zn", "zp"]:
        e_file, h_file = f"nf2ff_E_{tag}.h5", f"nf2ff_H_{tag}.h5"
        if os.path.exists(os.path.join(sim_dir, e_file)) and os.path.exists(os.path.join(sim_dir, h_file)):
            planes_xml += f'  <Planes E_Field="{e_file}" H_Field="{h_file}"/>\n'

    xml_str = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<nf2ff Outfile="{out_name}.h5" LegacyHDF5="1" freq="{freq_hz:.6e}" Center="{center_m[0]:.6e},{center_m[1]:.6e},{center_m[2]:.6e}">
{planes_xml}  <theta>{",".join(f"{v:.6f}" for v in theta_rad)}</theta>
  <phi>{",".join(f"{v:.6f}" for v in phi_rad)}</phi>
</nf2ff>
"""
    with open(os.path.join(sim_dir, f"{out_name}.xml"), "w", encoding="utf-8") as f:
        f.write(xml_str)

    proc = subprocess.run([NF2FF_BIN, f"{out_name}.xml"], cwd=sim_dir, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"nf2ff failed: {proc.stderr}\n{proc.stdout}")

    with h5py.File(os.path.join(sim_dir, f"{out_name}.h5"), "r") as hf:
        nf_grp = hf["nf2ff"]
        p_rad = float(np.squeeze(nf_grp.attrs["Prad"]))
        d_max = float(np.squeeze(nf_grp.attrs["Dmax"]))
        e_theta = np.array(hf["nf2ff/E_theta/FD/f0_real"]) + 1j * np.array(hf["nf2ff/E_theta/FD/f0_imag"])
        e_phi = np.array(hf["nf2ff/E_phi/FD/f0_real"]) + 1j * np.array(hf["nf2ff/E_phi/FD/f0_imag"])
        p_rad_pat = np.array(hf["nf2ff/P_rad/FD/f0"])

    n_th, n_ph = len(theta_deg), len(phi_deg)
    if p_rad_pat.shape == (n_ph, n_th) and n_ph != n_th:
        p_rad_pat, e_theta, e_phi = p_rad_pat.T, e_theta.T, e_phi.T
    d_lin = 4.0 * np.pi * p_rad_pat / max(p_rad, 1e-30)
    d_dbi = 10.0 * np.log10(np.maximum(d_lin, 1e-6))

    return {
        "freq_ghz": freq_hz / 1e9,
        "Prad": p_rad,
        "Dmax_lin": d_max,
        "Dmax_dBi": 10.0 * np.log10(max(d_max, 1e-6)),
        "theta_deg": np.asarray(theta_deg),
        "phi_deg": np.asarray(phi_deg),
        "D_dBi": d_dbi,
        "E_theta": e_theta,
        "E_phi": e_phi,
    }


def simulate_antenna(
    x,
    run_name="test_run",
    fidelity="lf",
    fine_mode=None,
    enable_nf2ff=False,
    nf2ff_freqs_hz=None,
    enable_current_dump=False,
    dump_freqs_hz=None,
    num_threads=12,
    cleanup=True,
):
    """执行一次完整的 openEMS 3D FDTD 仿真，返回复数 S11、阻抗、法向探针与目标函数。"""
    if fine_mode is not None:
        fidelity = "hf" if fine_mode else "lf"
    x = repair_design(x)
    sim_dir = os.path.join(SIM_WORK_ROOT, run_name)
    if os.path.exists(sim_dir):
        shutil.rmtree(sim_dir, ignore_errors=True)
    os.makedirs(sim_dir, exist_ok=True)

    n_cells = write_openems_xml(
        os.path.join(sim_dir, "sim.xml"),
        x,
        fidelity=fidelity,
        enable_nf2ff=enable_nf2ff,
        nf2ff_freqs_hz=nf2ff_freqs_hz,
        enable_current_dump=enable_current_dump,
        dump_freqs_hz=dump_freqs_hz,
    )

    t0 = time.perf_counter()
    sim_timeout = 900 if fidelity == "hf" else 300
    proc = subprocess.run(
        [OPENEMS_BIN, "sim.xml", f"--numThreads={num_threads}"],
        cwd=sim_dir,
        capture_output=True,
        text=True,
        timeout=sim_timeout,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"openEMS failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout[-800:]}")

    port_res = parse_lumped_port(sim_dir, F_EVAL_GHZ, FEED_R)
    if not np.all(np.isfinite(port_res["s11_db"])):
        raise RuntimeError(f"Non-finite S11 detected for x={x}")
    obj_res = compute_objective(port_res["freq_ghz"], port_res["s11_db"], port_res["broadside_metrics"])

    out = {
        "x": x.tolist(),
        "fidelity": fidelity,
        "n_cells": int(n_cells),
        "elapsed_s": float(elapsed),
        "sim_dir": sim_dir,
        **port_res,
        **obj_res,
    }
    if cleanup and not enable_nf2ff and not enable_current_dump:
        shutil.rmtree(sim_dir, ignore_errors=True)
        out["sim_dir"] = None
    return out
