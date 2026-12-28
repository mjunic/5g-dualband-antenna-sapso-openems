"""
OriginPro / IEEE TAP / 中文核心期刊出版级 V7 高清通栏插图生成器（400 DPI PNG + Origin 可导入 CSV）
全面基于 V7 闭环单源数据 (data/v7_closedloop_results.{json,npz}) 绘制全部 7 幅通栏大字号插图：
- 图1：7D 中心臂回缩 E-Notch (V7 Design B) 3D 轴测图 + 俯视尺寸标注（叠加 Design A 外接矩形缩减 18.4%）
- 图2：双通道融合代理 5 折 CV + 严格同口径纯匹配 J_S 6 种表征（含线性幅值 |Gamma|）公平消融 + 7 维 ARD 模型权重
- 图3：PS-GPR 宽带中位误差样本预测验证 (#52/#17) + Fine PML_8 12 点/局部 11 点 LOOCV 与无泄漏在线 8 点误差对比
- 图4：同预算 65 LF 与 Fine PML_8 频偏鲁棒多保真 (+8 Fine HF) 收敛轨迹 + 6 组冻结冠军在 Fine (28万) 与独立盲测超精 (42万) PML_8 对比
- 图5：V7 Design B 优化前后 S11（全部 4 档固定 PML_8 纯网格加密：22.8万/27.9万/31.0万/41.8万）+ 输入阻抗与 VSWR
- 图6：三联表面电流机理对比 —— (a) Design B 3.50 GHz / (b) Design A 4.90 GHz 反相横向驻波 / (c) Design B 4.90 GHz 回缩中心臂主导
- 图7：2×2 远场方向图 —— 3.50/4.90 GHz 2D 极坐标（含 Ludwig-3 交叉极化曲线与 Design A/B 对比）+ 2°×5° 细密 3D 增益图
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.path import Path as MplPath
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import cm, colors

from config import (
    DATA_DIR, FIGURES_DIR,
    GND_L, GND_W, SUB_H, BAND1_RANGE, BAND2_RANGE,
)

os.makedirs(FIGURES_DIR, exist_ok=True)
ORIGIN_DIR = os.path.join(DATA_DIR, "origin_export")
os.makedirs(ORIGIN_DIR, exist_ok=True)
DESIGN_A_DIR = os.path.join(DATA_DIR, "design_a_unconstrained")

# ===================== OriginPro / IEEE TAP 出版级大字号通栏样式 =====================
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = True
plt.rcParams["figure.dpi"] = 400
plt.rcParams["savefig.dpi"] = 400
plt.rcParams["font.size"] = 10.2
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.major.width"] = 1.05
plt.rcParams["ytick.major.width"] = 1.05
plt.rcParams["xtick.minor.width"] = 0.75
plt.rcParams["ytick.minor.width"] = 0.75
plt.rcParams["legend.edgecolor"] = "#94A3B8"
plt.rcParams["legend.fancybox"] = False

C_NAVY   = "#0B3C5D"
C_RED    = "#B8292F"
C_TEAL   = "#0E7C66"
C_AMBER  = "#D97706"
C_SLATE  = "#475569"
C_PURPLE = "#6D28D9"
C_BAND1  = "#DBEAFE"
C_BAND2  = "#FEE2E2"


def fm(v, spec=".2f"):
    return f"{v:{spec}}".replace("-", "−")


def style_origin_ax(ax, minor_x=True, minor_y=True, grid=True):
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)
        sp.set_color("#1E293B")
    if minor_x or minor_y:
        ax.minorticks_on()
        if not minor_x:
            ax.xaxis.set_minor_locator(plt.NullLocator())
        if not minor_y:
            ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True, length=5.2, labelsize=9.8, pad=4)
    ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True, length=2.6)
    if grid:
        ax.grid(True, which="major", ls=":", lw=0.65, color="#94A3B8", alpha=0.55)


def export_origin_csvs(summary, ab_npz, v7, v7_npz, ver_a, v8_core, v8_ms):
    pd.DataFrame({
        "Freq_GHz": v7_npz["freq_ghz"],
        "S11_Initial_FinePML_dB": v7_npz["s11_init_db"],
        "S11_FixedCoarse_228k_dB": v7_npz["mesh4_s11_fixed_coarse_215k"],
        "S11_StdFine_279k_dB": v7_npz["mesh4_s11_std_fine_284k"],
        "S11_FixedFine_310k_dB": v7_npz["mesh4_s11_fixed_fine_348k"],
        "S11_FixedUltra_418k_dB": v7_npz["mesh4_s11_fixed_ultra_497k"],
        "Re_Zin_Ohm": v7_npz["zin_opt_re"],
        "Im_Zin_Ohm": v7_npz["zin_opt_im"],
        "VSWR": v7_npz["vswr_opt"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig5_s11_impedance_convergence.csv"), index=False, encoding="utf-8-sig")

    cv9 = v8_core["cv_9model_fair_fusion"]
    pd.DataFrame([
        {
            "Model": k, "R2": cv9[k]["r2"], "RMSE": cv9[k]["rmse"], "MAE": cv9[k]["mae_all"],
            "MAE_Infill24": cv9[k]["mae_infill24"], "Spearman": cv9[k]["spearman_all"],
        }
        for k in ["log_db", "complex_ri", "linear_mag", "power_spec", "scalar",
                  "log_db_hyb", "complex_ri_hyb", "linear_mag_hyb", "power_spec_hyb"]
    ]).to_csv(os.path.join(ORIGIN_DIR, "fig2a_v8_9model_fair_fusion_cv.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame([
        {
            "Seed": s["seed_idx"],
            "TR_Fine_Jrob": s["fine_champions"]["tr_random"]["j_rob"],
            "CB_Fine_Jrob": s["fine_champions"]["mf_const_bias"]["j_rob"],
            "AR1_Fine_Jrob": s["fine_champions"]["mf_ar1_gp"]["j_rob"],
            "TR_Added8_Mean": s["added8_mean_j_rob"]["tr_random"],
            "CB_Added8_Mean": s["added8_mean_j_rob"]["mf_const_bias"],
            "AR1_Added8_Mean": s["added8_mean_j_rob"]["mf_ar1_gp"],
            "TR_Blind420k_Jnom": s["blind_ultra_champions"]["tr_random"]["j_nom"],
            "CB_Blind420k_Jnom": s["blind_ultra_champions"]["mf_const_bias"]["j_nom"],
            "AR1_Blind420k_Jnom": s["blind_ultra_champions"]["mf_ar1_gp"]["j_nom"],
            "TR_Blind420k_Jrob": s["blind_ultra_champions"]["tr_random"]["j_rob"],
            "CB_Blind420k_Jrob": s["blind_ultra_champions"]["mf_const_bias"]["j_rob"],
            "AR1_Blind420k_Jrob": s["blind_ultra_champions"]["mf_ar1_gp"]["j_rob"],
        }
        for s in v8_ms["seeds"]
    ]).to_csv(os.path.join(ORIGIN_DIR, "fig4b_v8_10seed_paired_multifidelity.csv"), index=False, encoding="utf-8-sig")

    fac = v8_core["unified_driver_2x2_factorial"]["cases"]
    pd.DataFrame([
        {
            "Case": tag, "Cells": fac[tag]["n_cells"],
            "S11_4p9_dB": fac[tag]["farfield"]["4p9"]["s11_db"],
            "G0_4p9_dBi": fac[tag]["farfield"]["4p9"]["G0_dBi"],
            "RG0_4p9_dBi": fac[tag]["farfield"]["4p9"]["RG0_dBi"],
            "H_dip_4p9_dB": fac[tag]["farfield"]["4p9"]["H_dip_dB"],
            "XPD_3p5_min30_dB": fac[tag]["farfield"]["3p5"]["XPD_H_min_30deg_dB"],
            "XPD_4p9_34deg_dB": fac[tag]["farfield"]["4p9"]["H_34deg_XPD_dB"],
        }
        for tag in ["design_a_unified", "design_a_narrow_wp", "b_wide_ln0", "b_narrow_ln0", "b_wide_ln8", "b_narrow_ln8_final"]
    ]).to_csv(os.path.join(ORIGIN_DIR, "table_v8_2x2_factorial_unified.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame([
        {
            "Method": k,
            "Fine280k_J_nom": v7["fine_6_champions"][k]["j_nom"],
            "Fine280k_J_rob": v7["fine_6_champions"][k]["j_rob"],
            "Blind420k_J_nom": v7["blind_ultra_497k_champions"][k]["j_nom"],
            "Blind420k_B1_max_dB": v7["blind_ultra_497k_champions"][k]["s11_b1_max"],
            "Blind420k_B2_max_dB": v7["blind_ultra_497k_champions"][k]["s11_b2_max"],
        }
        for k in ["direct_pso_65lf", "scalar_gpr_65lf", "ps_gpr_65lf", "tr_random_12hf", "mf_const_bias_12hf", "mf_ar1_gp_12hf"]
    ]).to_csv(os.path.join(ORIGIN_DIR, "fig4b_v7_fine_and_blind420k_champions.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame({
        "Theta_deg": v7_npz["theta_2d"],
        "DesignB_Eco_3p5_dBi": v7_npz["Gco_e_3p5"],
        "DesignB_Exp_3p5_dBi": v7_npz["Gxp_e_3p5"],
        "DesignB_Hco_3p5_dBi": v7_npz["Gco_h_3p5"],
        "DesignB_Hxp_3p5_dBi": v7_npz["Gxp_h_3p5"],
        "DesignB_Eco_4p9_dBi": v7_npz["Gco_e_4p9"],
        "DesignB_Hco_4p9_dBi": v7_npz["Gco_h_4p9"],
        "DesignB_Hxp_4p9_dBi": v7_npz["Gxp_h_4p9"],
        "DesignA_Htot_4p9_dBi": ver_a["G_h_4p9"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig7_design_ab_patterns_2d.csv"), index=False, encoding="utf-8-sig")

    ha = v7["fine_robust_mf"]["hf_audit"]
    pd.DataFrame({
        "HF_ID": np.arange(1, 13),
        "True_Fine_J_rob": ha["y_true_rob"],
        "True_Fine_J_nom": ha["y_true_nom"],
        "LF_Only_Pred": ha["y_lf_pred"],
        "ConstBias_LOO": ha["y_cb_loo"],
        "AR1_GP_LOO": ha["y_ar1_loo"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig3b_v7_fine_hf_loocv.csv"), index=False, encoding="utf-8-sig")


def _add_box_3d(ax, x0, x1, y0, y1, z0, z1, facecolor, edgecolor, alpha=1.0, lw=0.6, zorder=1):
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    ax.add_collection3d(Poly3DCollection(verts, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, alpha=alpha, zorder=zorder))


def _enotch_poly_2d(Lp, Wp, Ls, Ws, Wt, Ln):
    if Ln <= 0.1:
        return [
            (-Lp / 2, -Wp / 2), (Lp / 2, -Wp / 2),
            (Lp / 2, -(Wt / 2 + Ws)), (Lp / 2 - Ls, -(Wt / 2 + Ws)),
            (Lp / 2 - Ls, -Wt / 2), (Lp / 2, -Wt / 2),
            (Lp / 2, Wt / 2), (Lp / 2 - Ls, Wt / 2),
            (Lp / 2 - Ls, Wt / 2 + Ws), (Lp / 2, Wt / 2 + Ws),
            (Lp / 2, Wp / 2), (-Lp / 2, Wp / 2), (-Lp / 2, -Wp / 2),
        ]
    return [
        (-Lp / 2, -Wp / 2), (Lp / 2, -Wp / 2),
        (Lp / 2, -(Wt / 2 + Ws)), (Lp / 2 - Ls, -(Wt / 2 + Ws)),
        (Lp / 2 - Ls, -Wt / 2), (Lp / 2 - Ln, -Wt / 2),
        (Lp / 2 - Ln, Wt / 2), (Lp / 2 - Ls, Wt / 2),
        (Lp / 2 - Ls, Wt / 2 + Ws), (Lp / 2, Wt / 2 + Ws),
        (Lp / 2, Wp / 2), (-Lp / 2, Wp / 2), (-Lp / 2, -Wp / 2),
    ]


def plot_fig1_geometry(x_opt, x_design_a):
    Lp, Wp, Ls, Ws, Wt, Ln, xf = x_opt
    LpA, WpA = x_design_a[0], x_design_a[1]
    area_red = (1.0 - (Lp * Wp) / (LpA * WpA)) * 100.0

    fig = plt.figure(figsize=(11.4, 4.7))
    gs = GridSpec(1, 2, width_ratios=[1.12, 1.08], wspace=0.14)

    ax3 = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    z_vis = 6.0
    ax3.plot([xf, xf], [0, 0], [-7.5, -1.0], color=C_RED, lw=3.0, solid_capstyle="round", zorder=1)
    _add_box_3d(ax3, -GND_L / 2, GND_L / 2, -GND_W / 2, GND_W / 2, -1.2, 0.0, "#64748B", "#334155", 0.95, 0.6, 2)
    ax3.plot([xf, xf], [0, 0], [0.0, z_vis], color=C_RED, lw=2.8, alpha=0.85, zorder=3)
    _add_box_3d(ax3, -GND_L / 2, GND_L / 2, -GND_W / 2, GND_W / 2, 0.0, z_vis, "#93C5FD", "#2563EB", 0.28, 0.75, 4)

    patch_rects = [
        (-Lp / 2, Lp / 2 - Ls, -Wp / 2, Wp / 2),
        (Lp / 2 - Ls, Lp / 2 - Ln, -Wt / 2, Wt / 2),
        (Lp / 2 - Ls, Lp / 2, Wt / 2 + Ws, Wp / 2),
        (Lp / 2 - Ls, Lp / 2, -Wp / 2, -(Wt / 2 + Ws)),
    ]
    top_faces = [[(x0, y0, z_vis + 0.15), (x1, y0, z_vis + 0.15), (x1, y1, z_vis + 0.15), (x0, y1, z_vis + 0.15)] for x0, x1, y0, y1 in patch_rects]
    ax3.add_collection3d(Poly3DCollection(top_faces, facecolors="#EAB308", edgecolors="none", alpha=1.0, zorder=8))
    poly_2d = _enotch_poly_2d(Lp, Wp, Ls, Ws, Wt, Ln)
    ax3.plot([p[0] for p in poly_2d], [p[1] for p in poly_2d], [z_vis + 0.22] * len(poly_2d), color="#713F12", lw=1.4, zorder=9)
    ax3.scatter([xf], [0], [z_vis + 0.45], color=C_RED, s=50, edgecolor="white", linewidth=1.0, zorder=10)

    ox, oy, oz = -38.0, -38.0, -5.0
    ax3.quiver(ox, oy, oz, 16, 0, 0, color="#DC2626", lw=1.4, arrow_length_ratio=0.22, zorder=12)
    ax3.quiver(ox, oy, oz, 0, 16, 0, color="#16A34A", lw=1.4, arrow_length_ratio=0.22, zorder=12)
    ax3.quiver(ox, oy, oz, 0, 0, 10, color="#2563EB", lw=1.4, arrow_length_ratio=0.25, zorder=12)
    ax3.text(ox + 18, oy, oz, "$x$", color="#DC2626", fontsize=10.0, fontweight="bold", zorder=13)
    ax3.text(ox, oy + 18, oz, "$y$", color="#16A34A", fontsize=10.0, fontweight="bold", zorder=13)
    ax3.text(ox, oy, oz + 11.5, "$z$", color="#2563EB", fontsize=10.0, fontweight="bold", zorder=13)

    ax3.text2D(0.46, 0.90, "中心臂回缩 E 形贴片 (设计 B)", transform=ax3.transAxes, ha="center", va="center",
               fontsize=9.2, fontweight="bold", color="#713F12",
               bbox=dict(boxstyle="square,pad=0.26", facecolor="#FEF9C3", edgecolor="#A16207", lw=0.8))
    ax3.text2D(0.81, 0.74, f"Rogers RT/duroid 5880\n($\\varepsilon_r=2.2, h={SUB_H}$ mm)", transform=ax3.transAxes,
               ha="center", va="center", fontsize=8.4, color="#1E3A8A",
               bbox=dict(boxstyle="square,pad=0.26", facecolor="#EFF6FF", edgecolor="#2563EB", lw=0.75))
    ax3.text2D(0.22, 0.14, "金属接地板 (PEC)", transform=ax3.transAxes, ha="center", va="center",
               fontsize=8.6, color="#334155",
               bbox=dict(boxstyle="square,pad=0.26", facecolor="#F1F5F9", edgecolor="#475569", lw=0.75))
    ax3.text2D(0.76, 0.14, "50 $\\Omega$ 集总探针馈电", transform=ax3.transAxes, ha="center", va="center",
               fontsize=8.6, fontweight="bold", color=C_RED,
               bbox=dict(boxstyle="square,pad=0.26", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.8))

    ax3.set_xlim(-44, 42); ax3.set_ylim(-44, 42); ax3.set_zlim(-9, 11)
    ax3.set_box_aspect([1.0, 1.0, 0.44])
    ax3.view_init(elev=27, azim=-48)
    ax3.set_axis_off()
    ax3.set_title("(a) 三维层叠结构示意 (设计 B)", fontsize=11.0, fontweight="bold", pad=2)

    ax = fig.add_subplot(gs[1])
    style_origin_ax(ax, grid=False)
    ax.add_patch(patches.Rectangle((-GND_L / 2, -GND_W / 2), GND_L, GND_W, facecolor="#F1F5F9", edgecolor="#334155", lw=1.3))
    ax.add_patch(patches.Rectangle((-LpA / 2, -WpA / 2), LpA, WpA, facecolor="none", edgecolor="#94A3B8", ls="--", lw=1.25, zorder=3))
    ax.text(0.0, -WpA / 2 - 1.5, f"设计 A 外接矩形 ($W_p={WpA:.2f}$ mm，面积减 {area_red:.1f}%)",
            ha="center", va="top", fontsize=8.4, color="#475569", zorder=8)

    for x0, x1, y0, y1 in patch_rects:
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#EAB308", edgecolor="none", zorder=4))
    ax.add_patch(patches.Polygon(poly_2d[:-1], closed=True, facecolor="none", edgecolor="#713F12", lw=1.4, zorder=5))
    ax.plot(xf, 0.0, "o", color=C_RED, markersize=7.4, markeredgecolor="white", markeredgewidth=1.0, zorder=6)

    arrow_kw = dict(arrowstyle="<->", color="#0F172A", lw=1.0, mutation_scale=9.5)
    ax.annotate("", xy=(-GND_L / 2, GND_W / 2 + 3.6), xytext=(GND_L / 2, GND_W / 2 + 3.6), arrowprops=arrow_kw)
    ax.text(0, GND_W / 2 + 4.8, f"$L_g = W_g = {GND_L:.0f}$ mm", ha="center", va="bottom", fontsize=9.4)
    ax.annotate("", xy=(-Lp / 2, Wp / 2 + 5.2), xytext=(Lp / 2, Wp / 2 + 5.2), arrowprops=arrow_kw)
    ax.text(0, Wp / 2 + 6.3, f"$L_p = {Lp:.2f}$", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate("", xy=(-Lp / 2 - 4.4, -Wp / 2), xytext=(-Lp / 2 - 4.4, Wp / 2), arrowprops=arrow_kw)
    ax.text(-Lp / 2 - 5.6, 0, f"$W_p = {Wp:.2f}$", ha="right", va="center", rotation=90, fontsize=9.5, fontweight="bold")
    ax.annotate("", xy=(Lp / 2 - Ls, Wt / 2 + Ws / 2), xytext=(Lp / 2, Wt / 2 + Ws / 2),
                arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.15, mutation_scale=9.0), zorder=8)
    ax.text(Lp / 2 - Ls / 2, Wt / 2 + Ws + 1.8, f"$L_s={Ls:.2f}$", ha="center", va="bottom",
            fontsize=9.3, color=C_NAVY, fontweight="bold", zorder=9,
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#FEF9C3", edgecolor="none", alpha=0.92))
    ax.annotate("", xy=(Lp / 2 - Ln, 0.0), xytext=(Lp / 2, 0.0),
                arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=1.25, mutation_scale=9.5), zorder=8)
    ax.text(Lp / 2 - Ln / 2 + 0.5, -2.5, f"$L_n={Ln:.2f}$", ha="center", va="top", fontsize=9.3, color=C_PURPLE, fontweight="bold",
            zorder=9, bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.94))
    ax.annotate("", xy=(Lp / 2 + 2.2, Wt / 2), xytext=(Lp / 2 + 2.2, Wt / 2 + Ws),
                arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.1, mutation_scale=8.0), zorder=8)
    ax.text(Lp / 2 + 3.4, Wt / 2 + Ws / 2 + 0.8, f"$W_s={Ws:.2f}$", ha="left", va="center", fontsize=9.2, color=C_TEAL, fontweight="bold", zorder=9)
    ax.annotate("", xy=(Lp / 2 + 2.2, -Wt / 2), xytext=(Lp / 2 + 2.2, Wt / 2),
                arrowprops=dict(arrowstyle="<->", color=C_AMBER, lw=1.1, mutation_scale=8.8), zorder=8)
    ax.text(Lp / 2 + 3.4, -2.0, f"$W_t={Wt:.2f}$", ha="left", va="center", fontsize=9.2, color=C_AMBER, fontweight="bold", zorder=9)
    ax.annotate(f"馈电点\n$x_f={fm(xf)}$", xy=(xf - 0.6, 0.8), xytext=(-26.5, 22.5),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.05, connectionstyle="arc3,rad=-0.16"),
                fontsize=9.0, color=C_RED, ha="center", fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_RED, alpha=0.95, lw=0.8))

    ax.axhline(0, color="#64748B", ls=":", lw=0.65); ax.axvline(0, color="#64748B", ls=":", lw=0.65)
    ax.set_xlim(-GND_L / 2 - 7, GND_L / 2 + 15.0); ax.set_ylim(-GND_W / 2 - 7.5, GND_W / 2 + 12.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ / mm", fontsize=10.2); ax.set_ylabel("$y$ / mm", fontsize=10.2)
    ax.set_title("(b) 7 维几何参数俯视图 ($xoy$ 平面，单位：mm)", fontsize=11.0, fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.12, wspace=0.14)
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_antenna_geometry.png"), bbox_inches="tight")
    plt.close()


def plot_fig2_cv_and_sensitivity(summary, v8_core):
    cv_hyb = summary["cv_hybrid_5fold"]
    cv_sc = summary["cv_scalar_5fold"]
    cv9 = v8_core["cv_9model_fair_fusion"]

    y_true = np.array(cv_hyb["y_true"])
    y_pred = np.array(cv_hyb["y_pred"])
    y_std = np.array(cv_sc["y_std"])
    m_lhs = np.arange(len(y_true)) < 41
    m_inf = ~m_lhs

    # 三联独立子图：将 9 模型柱图移出散点图，大幅提升双栏印刷可读性
    fig, (ax1, ax_mid, ax2) = plt.subplots(
        1, 3, figsize=(14.4, 4.35), gridspec_kw={"width_ratios": [1.08, 1.18, 0.96]}
    )
    style_origin_ax(ax1)
    style_origin_ax(ax_mid, minor_x=False)
    style_origin_ax(ax2, minor_y=False)

    # (a) 干净散点图（仅保留真值、预测值、参考线与训练阶段标记）
    lo = min(y_true.min(), y_pred.min()) - 4.0
    hi = max(y_true.max(), y_pred.max()) + 4.0
    xx = np.linspace(lo, hi, 100)
    ax1.fill_between(xx, xx - 6.0, xx + 6.0, color="#E2E8F0", alpha=0.45, label="±6 代价参考带")
    ax1.plot([lo, hi], [lo, hi], "--", color=C_RED, lw=1.45, label="理想拟合线 ($y=x$)")
    ax1.errorbar(y_true[m_lhs], y_pred[m_lhs], yerr=y_std[m_lhs] * 0.7, fmt="o", color=C_SLATE,
                 markerfacecolor="white", markeredgewidth=1.05, ecolor="#CBD5E1",
                 elinewidth=0.85, capsize=1.8, markersize=4.8, label="LHS 初始样本 (41组)")
    ax1.errorbar(y_true[m_inf], y_pred[m_inf], yerr=y_std[m_inf] * 0.7, fmt="D", color=C_NAVY,
                 ecolor="#93C5FD", elinewidth=0.95, capsize=1.8, markersize=5.0, label="低保真加点样本 (24组)")
    ax1.text(0.965, 0.045,
             f"全目标 $J$ (含近场罚项)\n$R^2 = {cv_hyb['r2']:.4f}$\n$\\mathrm{{RMSE}} = {cv_hyb['rmse']:.2f}$, $\\mathrm{{MAE}} = {cv_hyb['mae']:.2f}$",
             transform=ax1.transAxes, va="bottom", ha="right", fontsize=8.4,
             bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor="#475569", lw=0.85))
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi)
    ax1.set_xlabel("全波仿真真实代价 $J(\\mathbf{x})$", fontsize=10.0)
    ax1.set_ylabel("双通道代理 5 折预测值 $\\hat{J}(\\mathbf{x})$", fontsize=10.0)
    ax1.set_title("(a) 功率谱+标量 5 折验证 (全目标 $J$)", fontsize=10.3, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.95)

    # (b) 独立大号柱状图：纯匹配目标 J_S 下九种模型 5 折 R² 对比
    rep_names = ["对数", "复数", "功率", "幅值", "标量", "对+标", "功+标", "幅+标", "复+标"]
    rep_vals = [
        cv9["log_db"]["r2"], cv9["complex_ri"]["r2"], cv9["power_spec"]["r2"],
        cv9["linear_mag"]["r2"], cv9["scalar"]["r2"],
        cv9["log_db_hyb"]["r2"], cv9["power_spec_hyb"]["r2"],
        cv9["linear_mag_hyb"]["r2"], cv9["complex_ri_hyb"]["r2"],
    ]
    rep_cols = ["#94A3B8", "#64748B", C_TEAL, "#0284C7", C_AMBER, "#475569", C_NAVY, "#1D4ED8", C_RED]
    xi = np.arange(len(rep_names))
    bars_in = ax_mid.bar(xi, rep_vals, color=rep_cols, width=0.64, edgecolor="#1E293B", lw=0.8)
    ax_mid.axvline(4.5, color="#334155", ls="--", lw=1.05)
    ax_mid.text(2.0, 0.916, "单一模型 (5 种)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#334155")
    ax_mid.text(6.5, 0.916, "频谱+标量融合 (4 种)", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_NAVY)
    for b, rv in zip(bars_in, rep_vals):
        ax_mid.text(b.get_x() + b.get_width() / 2, rv + 0.003, f"{rv:.3f}", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold" if rv >= 0.865 else "normal", color="#0F172A")
    ax_mid.set_ylim(0.75, 0.925)
    ax_mid.set_xticks(xi)
    ax_mid.set_xticklabels(rep_names, fontsize=8.6, rotation=24, ha="right")
    ax_mid.set_ylabel("5 折交叉验证 $R^2$ (纯匹配目标 $J_S$)", fontsize=10.0)
    ax_mid.set_title("(b) 纯匹配目标 $J_S$ 九模型 5 折对比", fontsize=10.3, fontweight="bold", pad=8)

    # (c) 7 维几何参数 ARD 归一化模型权重
    sens = summary["ard_sensitivity_pct"]
    labels_map = {
        "Ln": "回缩长度 $L_n$", "Ls": "E形槽长 $L_s$", "xf": "馈电偏移 $x_f$",
        "Wp": "贴片宽度 $W_p$", "Lp": "贴片长度 $L_p$", "Wt": "中心臂宽 $W_t$", "Ws": "E形槽宽 $W_s$",
    }
    items = sorted(sens.items(), key=lambda kv: kv[1], reverse=True)
    names = [labels_map[k] for k, _ in items]
    vals = [v for _, v in items]
    bar_colors = [C_PURPLE, C_NAVY, C_RED, C_TEAL, C_AMBER, "#64748B", "#94A3B8"]
    y_pos = np.arange(len(names))
    bars = ax2.barh(y_pos, vals[::-1], color=bar_colors[::-1], height=0.58, edgecolor="#1E293B", lw=0.85)
    ax2.set_yticks(y_pos); ax2.set_yticklabels(names[::-1], fontsize=9.4)
    for bar, v in zip(bars, vals[::-1]):
        ax2.text(v + 0.55, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left",
                 fontsize=9.2, fontweight="bold" if v > 13.5 else "normal", color="#0F172A")
    top3_sum = sum(vals[:3])
    ax2.text(0.96, 0.08, f"前三权重累计 {top3_sum:.1f}%\nPCA 方差 {summary['pca_explained_var']*100:.2f}%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.2,
             bbox=dict(boxstyle="square,pad=0.30", facecolor="#F8FAFC", edgecolor=C_NAVY, lw=0.85))
    ax2.set_xlim(0, max(vals) * 1.28)
    ax2.set_xlabel("ARD 归一化模型权重 / %", fontsize=10.0)
    ax2.set_title("(c) 功率反射谱 7 维参数权重", fontsize=10.3, fontweight="bold", pad=8)

    plt.tight_layout(w_pad=1.6)
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_cv_and_sensitivity.png"), bbox_inches="tight")
    plt.close()


def plot_fig3_spectral_and_cokriging(ab_npz, supp_v6, v7):
    f_sub = ab_npz["freq_sub_ghz"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    S_true_db = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    S_pred_db = ab_npz["pred_cs_cv_sdb"]
    S_std_db = ab_npz["std_cs_cv_sdb"]
    sdist = supp_v6["spectrum_rmse_dist"]

    idx_basin_med = 51
    idx_all_med = sdist["median_sample_id"] - 1
    rmse_bmed = float(np.sqrt(np.mean((S_true_db[idx_basin_med] - S_pred_db[idx_basin_med]) ** 2)))
    rmse_amed = float(np.sqrt(np.mean((S_true_db[idx_all_med] - S_pred_db[idx_all_med]) ** 2)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_x=False)

    ax1.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.62, label="n78 子段 (3.40–3.60 GHz)")
    ax1.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.62, label="n79 子段 (4.80–5.00 GHz)")
    ax1.axhline(-10.0, color="#334155", ls=":", lw=1.0)
    ax1.plot(f_sub, S_true_db[idx_basin_med], "-o", color=C_NAVY, lw=1.95, markersize=3.4,
             markevery=6, markerfacecolor="white", markeredgewidth=1.0, label=f"优解中位 #{idx_basin_med+1} 真值")
    ax1.plot(f_sub, S_pred_db[idx_basin_med], "--", color=C_RED, lw=1.9, label=f"#{idx_basin_med+1} 预测 ({rmse_bmed:.2f} dB)")
    ax1.fill_between(f_sub, S_pred_db[idx_basin_med] - S_std_db[idx_basin_med],
                     S_pred_db[idx_basin_med] + S_std_db[idx_basin_med], color=C_RED, alpha=0.16)
    ax1.plot(f_sub, S_true_db[idx_all_med], "-", color=C_TEAL, lw=1.5, alpha=0.92, label=f"全库中位 #{idx_all_med+1} 真值")
    ax1.plot(f_sub, S_pred_db[idx_all_med], ":", color=C_AMBER, lw=1.8, label=f"#{idx_all_med+1} 预测 ({rmse_amed:.2f} dB)")

    ax1.text(0.03, 0.05,
             f"65 例 5 折逐样本谱 RMSE：\n全库中位 {sdist['median_db']:.2f} dB / P90 {sdist['p90_db']:.2f} dB\n加点区中位 0.80 dB / ±1σ覆盖 {sdist['pointwise_1sigma_cov_pct']:.1f}%",
             transform=ax1.transAxes, fontsize=8.3,
             bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor="#64748B", lw=0.8))
    ax1.set_xlim(2.5, 6.0); ax1.set_ylim(-27.5, 1.5)
    ax1.set_xlabel("频率 $f$ / GHz", fontsize=10.2)
    ax1.set_ylabel("$S_{11}$ / dB", fontsize=10.2)
    ax1.set_title("(a) 宽带反射谱 5 折留出预测 (中位代表样本)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    # (b) V7 Fine PML_8 11 点局部 LOOCV + 全 12 点与无泄漏在线 8 点误差全部展示（AR1-GP 全面胜出！）
    ha = v7["fine_robust_mf"]["hf_audit"]
    yt = np.array(ha["y_true_rob"])
    yl = np.array(ha["y_lf_pred"])
    ycb = np.array(ha["y_cb_loo"])
    yar = np.array(ha["y_ar1_loo"])
    idx_loc = [i for i in range(len(yt)) if yt[i] < 10.0]
    labels_x = [f"#{i+1}" for i in idx_loc]
    xp = np.arange(len(idx_loc))

    ax2.plot(xp, yt[idx_loc], "-o", color="#0F172A", lw=2.15, markersize=5.8, label="精网格 PML_8 真值 $J_{\\mathrm{rob}}$", zorder=6)
    ax2.plot(xp, yl[idx_loc], "--s", color=C_AMBER, lw=1.6, markersize=4.6, markerfacecolor="white",
             markeredgewidth=1.2, label=f"仅 LF 预测 (11点 MAE={ha['local_lf']['mae']:.2f})", zorder=4)
    ax2.plot(xp, ycb[idx_loc], ":d", color=C_TEAL, lw=1.7, markersize=4.8,
             label=f"常数偏置 LOO (MAE={ha['local_cb']['mae']:.2f})", zorder=5)
    ax2.plot(xp, yar[idx_loc], "-^", color=C_RED, lw=1.95, markersize=5.5,
             label=f"AR1 残差 GP (MAE={ha['local_ar1']['mae']:.2f})", zorder=7)

    ax2.axvspan(6.6, 10.4, color="#ECFDF5", alpha=0.72, zorder=1)
    ax2.text(8.5, 3.0, "精修段 (#9–#12)\nAR1 高度贴合", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.75))

    ax2.text(0.025, 0.965,
             f"Fine PML_8 MAE (LF / 常数偏置 / AR1-GP):\n"
             f"· 局部11点($J_{{\\mathrm{{rob}}}}<10$): {ha['local_lf']['mae']:.2f} / {ha['local_cb']['mae']:.2f} / {ha['local_ar1']['mae']:.2f}\n"
             f"· 全12点(含#4): {ha['all12_lf']['mae']:.2f} / {ha['all12_cb']['mae']:.2f} / {ha['all12_ar1']['mae']:.2f}\n"
             f"· 在线8点前向: {ha['online8_lf']['mae']:.2f} / {ha['online8_cb']['mae']:.2f} / {ha['online8_ar1']['mae']:.2f}",
             transform=ax2.transAxes, va="top", ha="left", fontsize=8.0,
             bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor=C_NAVY, lw=0.85))
    ax2.set_xticks(xp); ax2.set_xticklabels(labels_x, fontsize=9.2)
    ax2.set_ylim(-7.4, 11.2)
    ax2.set_xlabel("精网格 PML_8 局部样本编号 ($J_{\\mathrm{rob}}<10$，不含远端样本 #4)", fontsize=9.8)
    ax2.set_ylabel("考虑频移代价 $J_{\\mathrm{rob}}(\\mathbf{x})$", fontsize=10.0)
    ax2.set_title("(b) 精网格 PML_8 留一与在线前向预测误差对比", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.96)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_surrogate_s11_validation.png"), bbox_inches="tight")
    plt.close()


def plot_fig4_ablation_convergence(ab_npz, v7, v8_ms):
    c_dpso65 = np.array(v7["direct_pso_65lf"]["costs"])
    c_sc = ab_npz["scalar_costs"]
    c_ps = ab_npz["cs_costs"]
    b_dpso = np.minimum.accumulate(c_dpso65)
    b_sc = np.minimum.accumulate(c_sc)
    b_ps = np.minimum.accumulate(c_ps)

    fmf = v7["fine_robust_mf"]
    b_tr = np.minimum.accumulate([r["j_rob"] for r in fmf["tr_random"]["records"]])
    b_cb = np.minimum.accumulate([r["j_rob"] for r in fmf["mf_const_bias"]["records"]])
    b_ar = np.minimum.accumulate([r["j_rob"] for r in fmf["mf_ar1_gp"]["records"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.75), gridspec_kw={"width_ratios": [1.14, 1.24]})
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_x=False)

    ax1.axvspan(1, 41, color="#F8FAFC", alpha=0.95)
    ax1.axvspan(41, 65, color="#EFF6FF", alpha=0.65)
    ax1.axvspan(65, 78, color="#FEF2F2", alpha=0.58)
    ax1.axvline(41, color=C_NAVY, ls="--", lw=1.0, alpha=0.7)
    ax1.axvline(65, color=C_RED, ls="--", lw=1.1, alpha=0.8)

    ax1.text(21, 57.0, "初始采样\nLHS (1–41)", ha="center", va="top", fontsize=8.1, color="#475569", fontweight="bold")
    ax1.text(53, 57.0, "低保真寻优\n目标 $J$ (42–65)", ha="center", va="top", fontsize=8.0, color=C_NAVY, fontweight="bold")
    ax1.text(71.5, 57.0, "精网格校正\n目标 $J_{\\mathrm{rob}}$", ha="center", va="top", fontsize=7.9, color=C_RED, fontweight="bold")

    ax1.plot(np.arange(1, len(b_dpso) + 1), b_dpso, "-s", color=C_AMBER, lw=1.8, markersize=4.0, markevery=6,
             markerfacecolor="white", markeredgewidth=1.1, label=f"直接 PSO (65 LF: {fm(b_dpso[-1])})")
    ax1.plot(np.arange(1, len(b_sc) + 1), b_sc, "--^", color=C_TEAL, lw=1.9, markersize=4.2, markevery=6,
             label=f"Scalar-GPR (65 LF: {fm(b_sc[-1])})")
    ax1.plot(np.arange(1, len(b_ps) + 1), b_ps, "-o", color=C_NAVY, lw=2.1, markersize=4.2, markevery=6,
             label=f"PS-GPR (65 LF: {fm(b_ps[-1])})")

    xh = np.arange(66, 66 + len(b_ar))
    ax1.plot(xh, b_tr, ":v", color="#64748B", lw=1.75, markersize=4.2, markevery=2,
             label=f"TR-Random (精网格 $J_{{\\mathrm{{rob}}}}$: {fm(b_tr[-1])})", zorder=5)
    ax1.plot(xh, b_cb, "-.p", color=C_PURPLE, lw=1.85, markersize=4.4, markevery=2,
             label=f"常数偏置 (精网格 $J_{{\\mathrm{{rob}}}}$: {fm(b_cb[-1])})", zorder=6)
    ax1.plot(xh, b_ar, "-D", color=C_RED, lw=2.25, markersize=4.5, markevery=2,
             label=f"AR1-GP (精网格 $J_{{\\mathrm{{rob}}}}$: {fm(b_ar[-1])})", zorder=7)

    ax1.set_xlim(1, 78.5); ax1.set_ylim(-12.5, 60.0)
    ax1.set_xlabel("累计全波仿真次数 (1–65: 粗网格；66–77: 精网格)", fontsize=9.8)
    ax1.set_ylabel("各阶段最优代价 (1–65: $J$；66–77: $J_{\\mathrm{rob}}$)", fontsize=9.8)
    ax1.set_title("(a) 基准试验搜索轨迹 (低保真 $J$ 与精网格 $J_{\\mathrm{rob}}$)", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.84, 0.80), fontsize=7.4, framealpha=0.96)

    # (b) 10 组配对随机种子统计分布箱线图 + 散点：精网格校准层 J_rob vs. 盲测超精网格 J_nom
    pm = v8_ms["summary_stats"]["per_method"]
    wx = v8_ms["summary_stats"]["wilcoxon_paired"]
    f_tr = pm["tr_random"]["fine_j_rob"]["values"]
    f_cb = pm["mf_const_bias"]["fine_j_rob"]["values"]
    f_ar = pm["mf_ar1_gp"]["fine_j_rob"]["values"]
    u_tr = pm["tr_random"]["blind_ultra_j_nom"]["values"]
    u_cb = pm["mf_const_bias"]["blind_ultra_j_nom"]["values"]
    u_ar = pm["mf_ar1_gp"]["blind_ultra_j_nom"]["values"]

    positions = [1.0, 1.85, 2.70, 4.15, 5.00, 5.85]
    data_all = [f_tr, f_cb, f_ar, u_tr, u_cb, u_ar]
    cols_box = ["#94A3B8", "#C4B5FD", "#FCA5A5", "#94A3B8", "#C4B5FD", "#FCA5A5"]
    cols_edge = ["#475569", C_PURPLE, C_RED, "#475569", C_PURPLE, C_RED]

    bp = ax2.boxplot(
        data_all, positions=positions, widths=0.52, patch_artist=True, showfliers=False,
        medianprops=dict(color="#0F172A", lw=2.0),
        whiskerprops=dict(color="#334155", lw=1.1),
        capprops=dict(color="#334155", lw=1.1),
    )
    for box, fc, ec in zip(bp["boxes"], cols_box, cols_edge):
        box.set_facecolor(fc); box.set_edgecolor(ec); box.set_linewidth(1.2); box.set_alpha(0.75)

    rng_j = np.random.default_rng(7)
    for pos, vals, ec in zip(positions, data_all, cols_edge):
        jit = rng_j.uniform(-0.13, 0.13, len(vals))
        ax2.scatter(pos + jit, vals, s=22, color=ec, edgecolor="white", linewidth=0.5, zorder=5, alpha=0.92)
        med = float(np.median(vals))
        med_str = f"+{med:.2f}" if med > 0 else fm(med)
        y_lbl = min(vals) - 0.28
        ax2.text(pos, y_lbl, f"中位\n{med_str}", ha="center", va="top",
                 fontsize=7.3, fontweight="bold", color=ec)

    ax2.axvline(3.42, color="#334155", ls="--", lw=1.0, alpha=0.8)
    ax2.axhline(0.0, color="#64748B", ls=":", lw=0.9)
    ax2.text(1.85, 4.45, "精网格最优代价 $J_{\\mathrm{rob}}$\nAR1 在 10/10 组均更低 ($p=0.0020$)",
             ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="square,pad=0.22", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.8))
    ax2.text(5.00, 4.45, "超精网格独立验证 (~42万) $J_{\\mathrm{nom}}$\n配对差异不显著 ($p=0.232$, 均 10/10 达−6 dB)",
             ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="square,pad=0.22", facecolor="#EFF6FF", edgecolor=C_NAVY, lw=0.8))
    ax2.text(0.025, 0.03,
             f"新增8点均值 $J_{{\\mathrm{{rob}}}}$: AR1={pm['mf_ar1_gp']['added8_mean_j_rob']['mean']:+.2f} vs. "
             f"TR={pm['tr_random']['added8_mean_j_rob']['mean']:+.2f} / CB={pm['mf_const_bias']['added8_mean_j_rob']['mean']:+.2f} "
             f"(10/10 组均更低, $p={wx['added8_mean_j_rob']['ar1_vs_tr']['p_two_sided']:.4f}$)",
             transform=ax2.transAxes, fontsize=7.0, color="#1E293B",
             bbox=dict(boxstyle="square,pad=0.20", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.75))

    ax2.set_xticks(positions)
    ax2.set_xticklabels(["TR随机", "常数偏置", "AR1-GP", "TR随机", "常数偏置", "AR1-GP"], fontsize=8.2)
    ax2.set_ylim(-3.6, 4.85)
    ax2.set_ylabel("目标函数值 (越小越优)", fontsize=10.0)
    ax2.set_title("(b) 10 组配对试验结果与 Wilcoxon 检验", fontsize=10.2, fontweight="bold", pad=8)

    plt.tight_layout(w_pad=1.6)
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_convergence_comparison.png"), bbox_inches="tight")
    plt.close()


def plot_fig5_s11_and_impedance(v7, v7_npz):
    f = v7_npz["freq_ghz"]
    s_init = v7_npz["s11_init_db"]
    s_228 = v7_npz["mesh4_s11_fixed_coarse_215k"]
    s_279 = v7_npz["mesh4_s11_std_fine_284k"]
    s_310 = v7_npz["mesh4_s11_fixed_fine_348k"]
    s_418 = v7_npz["mesh4_s11_fixed_ultra_497k"]
    m4 = v7["mesh4_fixed_pml8"]
    z_re, z_im, vswr = v7_npz["zin_opt_re"], v7_npz["zin_opt_im"], v7_npz["vswr_opt"]

    m1 = (f >= 3.2) & (f <= 3.8); i1 = np.where(m1)[0][int(np.argmin(s_279[m1]))]
    m2 = (f >= 4.6) & (f <= 5.3); i2 = np.where(m2)[0][int(np.argmin(s_279[m2]))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))
    style_origin_ax(ax1); style_origin_ax(ax2)

    ax1.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.68, label="n78 子段 (3.40–3.60 GHz)")
    ax1.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.68, label="n79 子段 (4.80–5.00 GHz)")
    ax1.axhline(-6.0, color="#334155", ls="--", lw=1.05, alpha=0.9)
    ax1.axhline(-10.0, color="#64748B", ls=":", lw=0.95)
    ax1.text(2.55, -5.0, "$-6$ dB (判据)", fontsize=8.1, color="#1E293B", fontweight="bold")
    ax1.text(2.55, -9.0, "$-10$ dB", fontsize=8.0, color="#475569")

    ax1.plot(f, s_init, "--", color=C_SLATE, lw=1.35, label="经验初始设计 (精网格 PML_8)")
    ax1.plot(f, s_228, "-.", color=C_AMBER, lw=1.45, label=f"固定PML_8 粗 ({m4['fixed_coarse_215k']['n_cells']/1e4:.1f}万)")
    ax1.plot(f, s_279, "-", color=C_NAVY, lw=2.2, label=f"标准精网格 PML_8 ({m4['std_fine_284k']['n_cells']/1e4:.1f}万)")
    ax1.plot(f, s_310, "--", color=C_TEAL, lw=1.55, label=f"固定PML_8 较精 ({m4['fixed_fine_348k']['n_cells']/1e4:.1f}万)")
    ax1.plot(f, s_418, ":", color=C_RED, lw=1.9, label=f"固定PML_8 超精 ({m4['fixed_ultra_497k']['n_cells']/1e4:.1f}万)")

    ax1.annotate(f"$f_1={f[i1]:.2f}$ GHz\n({fm(s_279[i1])} dB)", xy=(f[i1], s_279[i1]), xytext=(4.04, -18.5),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95), fontsize=8.2, color=C_NAVY, fontweight="bold",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_NAVY, lw=0.75, alpha=0.95))
    ax1.annotate(f"$f_2={f[i2]:.2f}$ GHz\n({fm(s_279[i2])} dB)", xy=(f[i2], s_279[i2]), xytext=(5.53, -25.0),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95), fontsize=8.2, color=C_NAVY, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_NAVY, lw=0.75, alpha=0.95))

    # 低频子段带边局部放大图（留足左右空白，避免触及 4.90 GHz 曲线与图例）
    ax_z = ax1.inset_axes([0.382, 0.085, 0.255, 0.305])
    ax_z.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.55)
    ax_z.axhline(-6.0, color="#334155", ls="--", lw=0.9)
    ax_z.plot(f, s_228, "-.", color=C_AMBER, lw=1.25)
    ax_z.plot(f, s_279, "-", color=C_NAVY, lw=1.7)
    ax_z.plot(f, s_310, "--", color=C_TEAL, lw=1.3)
    ax_z.plot(f, s_418, ":", color=C_RED, lw=1.6)
    ax_z.set_xlim(3.36, 3.64); ax_z.set_ylim(-11.5, -4.0)
    ax_z.set_xticks([3.4, 3.5, 3.6]); ax_z.set_yticks([-10, -6])
    ax_z.tick_params(labelsize=6.6, direction="in", top=True, right=True)
    ax_z.set_title("n78 带边放大", fontsize=6.9, fontweight="bold", pad=2)
    ax_z.set_facecolor("white")

    ax1.set_xlim(2.5, 6.0); ax1.set_ylim(-36, 1.5)
    ax1.set_xlabel("频率 $f$ / GHz", fontsize=10.2); ax1.set_ylabel("$S_{11}$ / dB", fontsize=10.2)
    ax1.set_title("(a) 设计 B 不同网格下的 $S_{11}$ 对比", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=6.6, framealpha=0.96)

    ax2.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.60); ax2.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.60)
    l1, = ax2.plot(f, z_re, "-", color=C_NAVY, lw=1.9, label="输入电阻 $\\mathrm{Re}(Z_{\\mathrm{in}})$")
    l2, = ax2.plot(f, z_im, "--", color=C_TEAL, lw=1.65, label="输入电抗 $\\mathrm{Im}(Z_{\\mathrm{in}})$")
    ax2.axhline(50.0, color=C_NAVY, ls=":", lw=0.95, alpha=0.75); ax2.axhline(0.0, color="#64748B", ls=":", lw=0.9)
    ax2.set_xlim(2.8, 5.6); ax2.set_ylim(-120, 180)
    ax2.set_xlabel("频率 $f$ / GHz", fontsize=10.2); ax2.set_ylabel("输入阻抗 $Z_{\\mathrm{in}}$ / $\\Omega$", color=C_NAVY, fontsize=10.2)
    ax2.tick_params(axis="y", colors=C_NAVY)

    ax2_r = ax2.twinx()
    ax2_r.minorticks_on()
    ax2_r.tick_params(axis="y", which="major", direction="in", length=5.0, labelsize=9.6, colors=C_RED)
    ax2_r.tick_params(axis="y", which="minor", direction="in", length=2.5, colors=C_RED)
    ax2_r.spines["right"].set_linewidth(1.2); ax2_r.spines["right"].set_color(C_RED)
    l3, = ax2_r.plot(f, np.clip(vswr, 1.0, 10.0), "-.", color=C_RED, lw=1.75, label="电压驻波比 VSWR")
    ax2_r.axhline(2.0, color=C_RED, ls=":", lw=0.95, alpha=0.75)
    ax2_r.set_ylim(1.0, 8.0); ax2_r.set_ylabel("电压驻波比 VSWR", color=C_RED, fontsize=10.2)
    ax2.set_title("(b) 设计 B 输入阻抗与驻波比特性 (27.9万精网格)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(handles=[l1, l2, l3], loc="upper right", fontsize=8.2, framealpha=0.96)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_s11_vswr_convergence.png"), bbox_inches="tight")
    plt.close()


def plot_fig6_surface_currents_3panel(v7_npz):
    """图6：全宽三联表面电流机理直接对比 (B@3.50 GHz vs A@4.90 GHz vs B@4.90 GHz)"""
    xb = v7_npz["x_opt_b"]
    xa = v7_npz["x_opt_a"]
    LpB, WpB, LsB, WsB, WtB, LnB, xfB = xb
    LpA, WpA, LsA, WsA, WtA, xfA = xa

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.35))
    panels = [
        (axes[0], v7_npz["cur_b_x"], v7_npz["cur_b_y"], v7_npz["cur_b_Jmag_3p5"], v7_npz["cur_b_Jx_3p5"], v7_npz["cur_b_Jy_3p5"],
         (LpB, WpB, LsB, WsB, WtB, LnB, xfB), "(a) 设计 B，3.50 GHz"),
        (axes[1], v7_npz["cur_a_x"], v7_npz["cur_a_y"], v7_npz["cur_a_Jmag_4p9"], v7_npz["cur_a_Jx_4p9"], v7_npz["cur_a_Jy_4p9"],
         (LpA, WpA, LsA, WsA, WtA, 0.0, xfA), "(b) 设计 A，4.90 GHz"),
        (axes[2], v7_npz["cur_b_x"], v7_npz["cur_b_y"], v7_npz["cur_b_Jmag_4p9"], v7_npz["cur_b_Jx_4p9"], v7_npz["cur_b_Jy_4p9"],
         (LpB, WpB, LsB, WsB, WtB, LnB, xfB), "(c) 设计 B，4.90 GHz"),
    ]
    pcm_last = None
    for idx_p, (ax, cx, cy, Jm, Jx, Jy, geom, title) in enumerate(panels):
        Lp, Wp, Ls, Ws, Wt, Ln, xf = geom
        style_origin_ax(ax, grid=False)
        ax.set_facecolor("#EEF2F6")
        poly_pts = np.array(_enotch_poly_2d(Lp, Wp, Ls, Ws, Wt, Ln)[:-1])
        patch_path = MplPath(poly_pts)

        xf_g = np.linspace(-Lp / 2 - 2.0, Lp / 2 + 2.0, 200)
        yf_g = np.linspace(-Wp / 2 - 2.0, Wp / 2 + 2.0, 260)
        XF, YF = np.meshgrid(xf_g, yf_g, indexing="ij")
        pts_flat = np.column_stack([XF.ravel(), YF.ravel()])
        inside = patch_path.contains_points(pts_flat, radius=0.15).reshape(XF.shape)

        xq = np.linspace(-Lp / 2 + 1.0, Lp / 2 - 1.0, 12)
        yq = np.linspace(-Wp / 2 + 1.2, Wp / 2 - 1.2, 20)
        XQ, YQ = np.meshgrid(xq, yq, indexing="ij")
        q_mask = patch_path.contains_points(np.column_stack([XQ.ravel(), YQ.ravel()]), radius=-0.35).reshape(XQ.shape)

        iJ = RegularGridInterpolator((cx, cy), Jm, bounds_error=False, fill_value=0.0)
        iJx = RegularGridInterpolator((cx, cy), Jx, bounds_error=False, fill_value=0.0)
        iJy = RegularGridInterpolator((cx, cy), Jy, bounds_error=False, fill_value=0.0)

        Jf = iJ(pts_flat).reshape(XF.shape)
        scale_ref = np.percentile(Jf[inside], 98.5) + 1e-12
        Jf_m = np.ma.masked_where(~inside, np.clip(Jf / scale_ref, 0.0, 1.0))
        pcm_last = ax.pcolormesh(XF, YF, Jf_m, shading="auto", cmap="turbo", vmin=0.0, vmax=1.0)

        qpts = np.column_stack([XQ[q_mask], YQ[q_mask]])
        ux, uy = iJx(qpts), iJy(qpts)
        umag = np.hypot(ux, uy)
        keep = umag > np.percentile(umag, 12)
        ax.quiver(qpts[keep, 0], qpts[keep, 1], ux[keep] / (umag[keep] + 1e-12), uy[keep] / (umag[keep] + 1e-12),
                  color="white", alpha=0.93, scale=20, width=0.0055,
                  headwidth=3.6, headlength=4.2, edgecolor="#0F172A", linewidth=0.25, zorder=5)

        ax.add_patch(patches.Polygon(poly_pts, closed=True, facecolor="none", edgecolor="#0F172A", lw=1.35, zorder=6))
        ax.plot(xf, 0, "o", color="#10B981", markersize=6.0, markeredgecolor="black", markeredgewidth=0.9, zorder=7)
        ax.set_xlim(-15.0, 15.0); ax.set_ylim(-25.5, 25.5)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ / mm", fontsize=10.0)
        if idx_p == 0:
            ax.set_ylabel("$y$ / mm", fontsize=10.0)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=7)

    cbar_ax = fig.add_axes([0.925, 0.14, 0.014, 0.72])
    cb = fig.colorbar(pcm_last, cax=cbar_ax)
    cb.ax.tick_params(labelsize=9.2, direction="in")
    cb.set_label("各图独立 98.5% 分位归一化 $|\\mathbf{J}|$", fontsize=9.6)
    fig.subplots_adjust(left=0.05, right=0.905, top=0.86, bottom=0.13, wspace=0.18)
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_surface_current_modes.png"), bbox_inches="tight")
    plt.close()


def _plot_3d_lobe(ax, theta_deg, phi_deg, g_dbi, title, r_floor=-18.0):
    th = np.deg2rad(theta_deg[::2])  # 4° visual stride from 2° fine 3D data for crisp mesh
    ph = np.deg2rad(phi_deg[::2])
    G_sub = g_dbi[::2, ::2]
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    G_clip = np.clip(G_sub, r_floor, None)
    R = G_clip - r_floor
    X, Y, Z = R * np.sin(TH) * np.cos(PH), R * np.sin(TH) * np.sin(PH), R * np.cos(TH)

    norm = colors.Normalize(vmin=r_floor, vmax=float(np.max(g_dbi)))
    ax.plot_surface(X, Y, Z, facecolors=cm.turbo(norm(G_clip)), rstride=1, cstride=1,
                    linewidth=0.10, edgecolor=(0.15, 0.15, 0.15, 0.15), antialiased=True, shade=False)
    rmax = float(np.max(R)) * 1.14
    ax.plot([0, rmax], [0, 0], [0, 0], color="#475569", lw=1.0, ls="--")
    ax.plot([0, 0], [0, rmax], [0, 0], color="#475569", lw=1.0, ls="--")
    ax.plot([0, 0], [0, 0], [0, rmax], color="#0F172A", lw=1.2, ls="-")
    ax.text(rmax * 1.07, 0, 0, "$x$", fontsize=10.0, fontweight="bold", color="#334155")
    ax.text(0, rmax * 1.07, 0, "$y$", fontsize=10.0, fontweight="bold", color="#334155")
    ax.text(0, 0, rmax * 1.05, "$+z$", fontsize=10.2, fontweight="bold", color="#0F172A")

    lim = rmax * 0.92
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim * 0.45, lim * 1.08)
    ax.set_box_aspect([1.0, 1.0, 0.85]); ax.view_init(elev=24, azim=38); ax.set_axis_off()
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=-4)

    mappable = cm.ScalarMappable(norm=norm, cmap=cm.turbo); mappable.set_array([])
    cb = plt.colorbar(mappable, ax=ax, shrink=0.68, aspect=18, pad=0.02)
    cb.ax.tick_params(labelsize=8.6, direction="in")
    cb.set_label("增益 / dBi", fontsize=9.0)


def plot_fig7_design_ab_patterns(v7, v7_npz, ver_a, v8_core):
    """图7：2×2 组合图 —— 2D 极坐标含 Ludwig-3 共极化/交叉极化 + 统一驱动 Design A/B 对比 + 2°×5° 细密 3D 远场"""
    th_rad = np.deg2rad(v7_npz["theta_2d"])
    Eco35, Hco35, Hxp35 = v7_npz["Gco_e_3p5"], v7_npz["Gco_h_3p5"], v7_npz["Gxp_h_3p5"]
    Eco49, Hco49, Hxp49 = v7_npz["Gco_e_4p9"], v7_npz["Gco_h_4p9"], v7_npz["Gxp_h_4p9"]
    Gh49_A = ver_a["G_h_4p9"]

    ff35, ff49 = v7["new_design_b_farfield"]["3p5"], v7["new_design_b_farfield"]["4p9"]
    g0_a_49 = float(v8_core["unified_driver_2x2_factorial"]["cases"]["design_a_unified"]["farfield"]["4p9"]["G0_dBi"])
    delta_g0 = ff49["G0_dBi"] - g0_a_49

    fig = plt.figure(figsize=(11.2, 8.7))
    gs = GridSpec(2, 2, height_ratios=[1.26, 0.86], hspace=0.35, wspace=0.16)

    ax1 = fig.add_subplot(gs[0, 0], projection="polar")
    ax1.set_theta_zero_location("N"); ax1.set_theta_direction(-1)
    ax1.plot(th_rad, np.clip(Eco35, -30, 11), "-", color=C_NAVY, lw=2.1, label="E 面共极化")
    ax1.plot(th_rad, np.clip(Hco35, -30, 11), "--", color=C_RED, lw=2.0, label="H 面共极化")
    ax1.plot(th_rad, np.clip(Hxp35, -30, 11), "-.", color=C_TEAL, lw=1.55, label="H 面交叉极化")
    ax1.set_rlim(-30, 10); ax1.set_rticks([-10, 0, 10]); ax1.set_rlabel_position(158)
    ax1.tick_params(labelsize=9.4); ax1.grid(True, ls=":", lw=0.75, color="#64748B", alpha=0.65)
    ax1.set_title(
        f"(a) 3.50 GHz 共极化与交叉极化 (法向 $+{ff35['G0_dBi']:.2f}$ dBi)",
        fontsize=10.2, fontweight="bold", pad=12,
    )
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=8.2, frameon=True)

    ax2 = fig.add_subplot(gs[0, 1], projection="polar")
    ax2.set_theta_zero_location("N"); ax2.set_theta_direction(-1)
    ax2.plot(th_rad, np.clip(Eco49, -30, 11), "-", color=C_NAVY, lw=2.05, label="B E 面共极化")
    ax2.plot(th_rad, np.clip(v7_npz["G_h_4p9"], -30, 11), "--", color=C_RED, lw=2.1, label="B H 面总增益")
    ax2.plot(th_rad, np.clip(Hxp49, -30, 11), "-.", color=C_TEAL, lw=1.6, label="B H 面交叉极化")
    ax2.plot(th_rad, np.clip(Gh49_A, -30, 11), ":", color="#64748B", lw=1.75, label="A H 面总增益")
    # 标出法向 0° 与高频 H 面峰值方向 ±34°
    ax2.plot([0.0], [ff49["G0_dBi"]], "o", color=C_RED, markersize=5.2, zorder=8)
    ax2.plot([np.deg2rad(34.0), np.deg2rad(-34.0)], [ff49["gain_2d_peak_dBi"], ff49["gain_2d_peak_dBi"]],
             "^", color=C_TEAL, markersize=5.6, zorder=8)
    ax2.annotate(f"法向 0°\nA: {fm(g0_a_49, '.1f')} → B: +{ff49['G0_dBi']:.2f} dBi",
                 xy=(0.0, ff49["G0_dBi"] - 0.6), xytext=(np.deg2rad(152), 2.5),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0, connectionstyle="arc3,rad=0.14"),
                 fontsize=7.6, fontweight="bold", color=C_RED, ha="center",
                 bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor=C_RED, lw=0.75, alpha=0.96))
    ax2.annotate("±34° 峰值\n交叉占 88.5%",
                 xy=(np.deg2rad(34.0), ff49["gain_2d_peak_dBi"]), xytext=(np.deg2rad(66.0), 17.2),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, connectionstyle="arc3,rad=-0.12"),
                 fontsize=7.6, fontweight="bold", color=C_TEAL, ha="center", annotation_clip=False,
                 bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=C_TEAL, lw=0.75, alpha=0.96))
    ax2.set_rlim(-30, 10); ax2.set_rticks([-10, 0, 10]); ax2.set_rlabel_position(202)
    ax2.tick_params(labelsize=9.4); ax2.grid(True, ls=":", lw=0.75, color="#64748B", alpha=0.65)
    ax2.set_title(
        f"(b) 4.90 GHz 设计 A/B 对比与交叉极化 (主切面峰 {ff49['gain_2d_peak_dBi']:.2f} dBi)",
        fontsize=10.1, fontweight="bold", pad=12,
    )
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=8.0, frameon=True)

    ax3 = fig.add_subplot(gs[1, 0], projection="3d")
    ax4 = fig.add_subplot(gs[1, 1], projection="3d")
    _plot_3d_lobe(ax3, v7_npz["theta_3d"], v7_npz["phi_3d"], v7_npz["G_3d_3p5"],
                  f"(c) 设计 B 3.50 GHz 3D 增益 (峰 {ff35['gain_3d_peak_dBi']:.2f} dBi)")
    _plot_3d_lobe(ax4, v7_npz["theta_3d"], v7_npz["phi_3d"], v7_npz["G_3d_4p9"],
                  f"(d) 设计 B 4.90 GHz 3D 增益 (峰 {ff49['gain_3d_peak_dBi']:.2f} dBi)")

    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.03)
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_radiation_patterns.png"), bbox_inches="tight")
    plt.close()


def main():
    with open(os.path.join(DATA_DIR, "ablation_summary_v5.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(DATA_DIR, "rigorous_supplements_v6.json"), "r", encoding="utf-8") as f:
        supp_v6 = json.load(f)
    with open(os.path.join(DATA_DIR, "v7_closedloop_results.json"), "r", encoding="utf-8") as f:
        v7 = json.load(f)
    with open(os.path.join(DATA_DIR, "v8_core_audits.json"), "r", encoding="utf-8") as f:
        v8_core = json.load(f)
    with open(os.path.join(DATA_DIR, "v8_multiseed_10seeds.json"), "r", encoding="utf-8") as f:
        v8_ms = json.load(f)

    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"))
    v7_npz = np.load(os.path.join(DATA_DIR, "v7_closedloop_results.npz"))
    ver_a = np.load(os.path.join(DESIGN_A_DIR, "final_fdtd_verification.npz"))

    export_origin_csvs(summary, ab_npz, v7, v7_npz, ver_a, v8_core, v8_ms)
    plot_fig1_geometry(v7_npz["x_opt_b"], v7_npz["x_opt_a"])
    plot_fig2_cv_and_sensitivity(summary, v8_core)
    plot_fig3_spectral_and_cokriging(ab_npz, supp_v6, v7)
    plot_fig4_ablation_convergence(ab_npz, v7, v8_ms)
    plot_fig5_s11_and_impedance(v7, v7_npz)
    plot_fig6_surface_currents_3panel(v7_npz)
    plot_fig7_design_ab_patterns(v7, v7_npz, ver_a, v8_core)
    print("All 7 V8 publication-grade full-width figures (400 DPI) + Origin CSV exports generated cleanly!")


if __name__ == "__main__":
    main()
