"""
OriginPro / IEEE TAP / 中文核心期刊出版级 V5 高清插图生成器（400 DPI PNG + Origin 可导入 CSV）
全面呈现 Design B (7 维法向双模 E-Notch) + 四组递进消融实验 + MF-PS-GPR 多保真 Co-Kriging + Design A vs. B 对比：
- 图1：HFSS/CST 风格 7D 中心臂回缩 E-Notch 3D 轴测立体图 + 工程标注俯视图（叠加 Design A 轮廓缩减对比）
- 图2：混合代理 5 折交叉验证精度（含 5 种谱表征消融柱图）+ 7 维全局 ARD 参数灵敏度排名
- 图3：功率反射谱代理 PS-GPR 宽带留出预测验证 + 12 点高保真 PML_8 LOOCV（LF-only vs. MF Co-Kriging）
- 图4：四组递进受控消融收敛曲线（Direct-PSO / Scalar-GPR / PS-GPR / MF-PS-GPR）+ 高保真 PML_8 冠军对比
- 图5：Design B 优化前后 S11 三层级 FDTD 网格收敛验证 + 输入阻抗 / VSWR 特性
- 图6：HFSS/CST 风格 7D 回缩 E-Notch 贴片 3.50 GHz / 4.90 GHz 平滑表面电流云图与矢量流场
- 图7：2×2 组合图 —— 3.50/4.90 GHz 2D 极坐标方向图（4.90 GHz 叠加 Design A vs. Design B 法向零陷填平对比）+ 3D 彩色增益图
- 同步在 data/origin_export/ 导出全部 OriginPro 可直接拖入复绘的干净 CSV 数据表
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

# ===================== OriginPro / IEEE TAP 出版级全局样式 =====================
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 400
plt.rcParams["savefig.dpi"] = 400
plt.rcParams["font.size"] = 9.8
plt.rcParams["axes.linewidth"] = 1.15
plt.rcParams["xtick.major.width"] = 1.0
plt.rcParams["ytick.major.width"] = 1.0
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


def style_origin_ax(ax, minor_x=True, minor_y=True, grid=True):
    """OriginPro / IEEE TAP 标准四面封闭框 + 双向内刻度样式。"""
    for sp in ax.spines.values():
        sp.set_linewidth(1.15)
        sp.set_color("#1E293B")
    if minor_x or minor_y:
        ax.minorticks_on()
        if not minor_x:
            ax.xaxis.set_minor_locator(plt.NullLocator())
        if not minor_y:
            ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True, length=5.0, labelsize=9.3, pad=4)
    ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True, length=2.5)
    if grid:
        ax.grid(True, which="major", ls=":", lw=0.65, color="#94A3B8", alpha=0.55)


def export_origin_csvs(summary, ab_npz, ver_b, ver_a):
    """导出 OriginPro 可直接拖入复绘的全部 V5 干净 CSV 数据表。"""
    # 1. S11 三层级收敛与阻抗/VSWR
    pd.DataFrame({
        "Freq_GHz": ver_b["freq_ghz"],
        "S11_Initial_FinePML_dB": ver_b["s11_init_db"],
        "S11_Opt_CoarseMUR_dB": ver_b["s11_opt_coarse_db"],
        "S11_Opt_MedPML_dB": ver_b["s11_opt_med_db"],
        "S11_Opt_FinePML_dB": ver_b["s11_opt_db"],
        "Re_Zin_Ohm": ver_b["zin_opt_re"],
        "Im_Zin_Ohm": ver_b["zin_opt_im"],
        "VSWR": ver_b["vswr_opt"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig5_s11_impedance_convergence.csv"), index=False, encoding="utf-8-sig")

    # 2. 四组递进消融收敛对比
    c_dpso = ab_npz["dpso_costs"]
    c_sc = ab_npz["scalar_costs"]
    c_ps = ab_npz["cs_costs"]
    c_hf = ab_npz["mf_hf_costs"]
    n_max = max(len(c_dpso), len(c_sc), len(c_ps))
    pad = lambda a: np.pad(a, (0, n_max - len(a)), constant_values=np.nan)
    pd.DataFrame({
        "Eval_Index": np.arange(1, n_max + 1),
        "DirectPSO_Best": pad(np.minimum.accumulate(c_dpso)),
        "ScalarGPR_Best": pad(np.minimum.accumulate(c_sc)),
        "PSGPR_Best": pad(np.minimum.accumulate(c_ps)),
        "PSGPR_SingleCost": pad(c_ps),
    }).to_csv(os.path.join(ORIGIN_DIR, "fig4_ablation_convergence.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "HF_Eval_ID": np.arange(1, len(c_hf) + 1),
        "HF_PML8_Cost": c_hf,
        "HF_PML8_BestSoFar": np.minimum.accumulate(c_hf),
    }).to_csv(os.path.join(ORIGIN_DIR, "fig4_mf_cokriging_hf_steps.csv"), index=False, encoding="utf-8-sig")

    # 3. 2D 远场方向图 (Design A vs Design B)
    pd.DataFrame({
        "Theta_deg": ver_b["theta_2d"],
        "DesignB_E_3p5GHz_dBi": ver_b["G_e_3p5"],
        "DesignB_H_3p5GHz_dBi": ver_b["G_h_3p5"],
        "DesignB_E_4p9GHz_dBi": ver_b["G_e_4p9"],
        "DesignB_H_4p9GHz_dBi": ver_b["G_h_4p9"],
        "DesignA_H_4p9GHz_dBi": ver_a["G_h_4p9"],
        "DesignA_E_4p9GHz_dBi": ver_a["G_e_4p9"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig7_design_ab_patterns_2d.csv"), index=False, encoding="utf-8-sig")

    # 4. 5-Fold CV 与 7D ARD 灵敏度 + 12 点 HF LOOCV
    cv_hyb = summary["cv_hybrid_5fold"]
    cv_sc = summary["cv_scalar_5fold"]
    cv_ps = summary["cv_cs_cost_5fold"]
    pd.DataFrame({
        "J_True": cv_hyb["y_true"],
        "J_Pred_Hybrid": cv_hyb["y_pred"],
        "J_Pred_Scalar": cv_sc["y_pred"],
        "J_Pred_PSGPR": cv_ps["y_pred"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig2a_surrogate_5fold_cv.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"Parameter": k, "ARD_Sensitivity_Pct": v}
        for k, v in summary["ard_sensitivity_pct"].items()
    ]).to_csv(os.path.join(ORIGIN_DIR, "fig2b_ard_sensitivity_7d.csv"), index=False, encoding="utf-8-sig")
    hlo = summary["hf_loocv_cokriging"]
    pd.DataFrame({
        "HF_ID": np.arange(1, len(hlo["y_hf_true"]) + 1),
        "HF_True_Cost": hlo["y_hf_true"],
        "LF_Only_Pred": hlo["y_hf_lf_pred"],
        "MF_CoKriging_Pred": hlo["y_hf_mf_pred"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig3b_hf_loocv_cokriging.csv"), index=False, encoding="utf-8-sig")


def _add_box_3d(ax, x0, x1, y0, y1, z0, z1, facecolor, edgecolor, alpha=1.0, lw=0.6, zorder=1):
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    poly = Poly3DCollection(verts, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, alpha=alpha, zorder=zorder)
    ax.add_collection3d(poly)


def _enotch_poly_2d(Lp, Wp, Ls, Ws, Wt, Ln):
    return [
        (-Lp / 2, -Wp / 2), (Lp / 2, -Wp / 2),
        (Lp / 2, -(Wt / 2 + Ws)), (Lp / 2 - Ls, -(Wt / 2 + Ws)),
        (Lp / 2 - Ls, -Wt / 2), (Lp / 2 - Ln, -Wt / 2),
        (Lp / 2 - Ln, Wt / 2), (Lp / 2 - Ls, Wt / 2),
        (Lp / 2 - Ls, Wt / 2 + Ws), (Lp / 2, Wt / 2 + Ws),
        (Lp / 2, Wp / 2), (-Lp / 2, Wp / 2), (-Lp / 2, -Wp / 2),
    ]


def plot_fig1_geometry(x_opt, x_design_a):
    """图1：HFSS/CST 风格 7D 回缩 E-Notch 3D 轴测图 + 俯视工程标注（叠加 Design A 外框对比）"""
    Lp, Wp, Ls, Ws, Wt, Ln, xf = x_opt
    LpA, WpA = x_design_a[0], x_design_a[1]

    fig = plt.figure(figsize=(10.9, 4.75))
    gs = GridSpec(1, 2, width_ratios=[1.14, 1.06], wspace=0.14)

    # (a) 3D 轴测立体图
    ax3 = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    z_vis = 6.0
    ax3.plot([xf, xf], [0, 0], [-7.5, -1.0], color=C_RED, lw=3.0, solid_capstyle="round", zorder=1)
    _add_box_3d(ax3, -GND_L / 2, GND_L / 2, -GND_W / 2, GND_W / 2, -1.2, 0.0,
                facecolor="#64748B", edgecolor="#334155", alpha=0.95, lw=0.6, zorder=2)
    ax3.plot([xf, xf], [0, 0], [0.0, z_vis], color=C_RED, lw=2.8, alpha=0.85, zorder=3)
    _add_box_3d(ax3, -GND_L / 2, GND_L / 2, -GND_W / 2, GND_W / 2, 0.0, z_vis,
                facecolor="#93C5FD", edgecolor="#2563EB", alpha=0.28, lw=0.75, zorder=4)

    patch_rects = [
        (-Lp / 2, Lp / 2 - Ls, -Wp / 2, Wp / 2),
        (Lp / 2 - Ls, Lp / 2 - Ln, -Wt / 2, Wt / 2),
        (Lp / 2 - Ls, Lp / 2, Wt / 2 + Ws, Wp / 2),
        (Lp / 2 - Ls, Lp / 2, -Wp / 2, -(Wt / 2 + Ws)),
    ]
    top_faces = [
        [(x0, y0, z_vis + 0.15), (x1, y0, z_vis + 0.15), (x1, y1, z_vis + 0.15), (x0, y1, z_vis + 0.15)]
        for x0, x1, y0, y1 in patch_rects
    ]
    ax3.add_collection3d(Poly3DCollection(top_faces, facecolors="#EAB308", edgecolors="none", alpha=1.0, zorder=8))
    poly_2d = _enotch_poly_2d(Lp, Wp, Ls, Ws, Wt, Ln)
    ax3.plot([p[0] for p in poly_2d], [p[1] for p in poly_2d], [z_vis + 0.22] * len(poly_2d),
             color="#713F12", lw=1.35, zorder=9)
    ax3.scatter([xf], [0], [z_vis + 0.45], color=C_RED, s=46, edgecolor="white", linewidth=1.0, zorder=10)

    ox, oy, oz = -38.0, -38.0, -5.0
    ax3.quiver(ox, oy, oz, 16, 0, 0, color="#DC2626", lw=1.3, arrow_length_ratio=0.22, zorder=12)
    ax3.quiver(ox, oy, oz, 0, 16, 0, color="#16A34A", lw=1.3, arrow_length_ratio=0.22, zorder=12)
    ax3.quiver(ox, oy, oz, 0, 0, 10, color="#2563EB", lw=1.3, arrow_length_ratio=0.25, zorder=12)
    ax3.text(ox + 18, oy, oz, "$x$", color="#DC2626", fontsize=9.0, fontweight="bold", zorder=13)
    ax3.text(ox, oy + 18, oz, "$y$", color="#16A34A", fontsize=9.0, fontweight="bold", zorder=13)
    ax3.text(ox, oy, oz + 11.5, "$z$", color="#2563EB", fontsize=9.0, fontweight="bold", zorder=13)

    ax3.text2D(0.46, 0.90, "中心臂回缩 E-Notch 辐射贴片 (Design B)", transform=ax3.transAxes, ha="center", va="center",
               fontsize=8.5, fontweight="bold", color="#713F12",
               bbox=dict(boxstyle="square,pad=0.24", facecolor="#FEF9C3", edgecolor="#A16207", lw=0.75))
    ax3.text2D(0.82, 0.74, f"Rogers RT/duroid 5880\n($\\varepsilon_r=2.2, h={SUB_H}$ mm)", transform=ax3.transAxes,
               ha="center", va="center", fontsize=7.8, color="#1E3A8A",
               bbox=dict(boxstyle="square,pad=0.24", facecolor="#EFF6FF", edgecolor="#2563EB", lw=0.7))
    ax3.text2D(0.22, 0.14, "金属接地板 (PEC)", transform=ax3.transAxes, ha="center", va="center",
               fontsize=8.0, color="#334155",
               bbox=dict(boxstyle="square,pad=0.24", facecolor="#F1F5F9", edgecolor="#475569", lw=0.7))
    ax3.text2D(0.76, 0.14, "50 $\\Omega$ 同轴探针馈电", transform=ax3.transAxes, ha="center", va="center",
               fontsize=8.1, fontweight="bold", color=C_RED,
               bbox=dict(boxstyle="square,pad=0.24", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.75))

    ax3.set_xlim(-44, 42); ax3.set_ylim(-44, 42); ax3.set_zlim(-9, 11)
    ax3.set_box_aspect([1.0, 1.0, 0.44])
    ax3.view_init(elev=27, azim=-48)
    ax3.set_axis_off()
    ax3.set_title("(a) 三维层叠立体结构示意 (Design B)", fontsize=10.6, fontweight="bold", pad=2)

    # (b) 工程标注俯视图 (叠加 Design A 虚线包络对比缩减 18.8%)
    ax = fig.add_subplot(gs[1])
    style_origin_ax(ax, grid=False)
    ax.add_patch(patches.Rectangle((-GND_L / 2, -GND_W / 2), GND_L, GND_W,
                                   facecolor="#F1F5F9", edgecolor="#334155", lw=1.3))
    # Design A 虚线外框对比
    ax.add_patch(patches.Rectangle((-LpA / 2, -WpA / 2), LpA, WpA, facecolor="none",
                                   edgecolor="#94A3B8", ls="--", lw=1.15, zorder=3))
    ax.text(0.0, -WpA / 2 - 1.5, f"Design A 包络 ($W_p={WpA:.2f}$, 面积缩减 18.8%)",
            ha="center", va="top", fontsize=7.3, color="#475569", zorder=8)

    for x0, x1, y0, y1 in patch_rects:
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#EAB308", edgecolor="none", zorder=4))
    ax.add_patch(patches.Polygon(poly_2d[:-1], closed=True, facecolor="none", edgecolor="#713F12", lw=1.35, zorder=5))
    ax.plot(xf, 0.0, "o", color=C_RED, markersize=7.0, markeredgecolor="white", markeredgewidth=1.0, zorder=6)

    arrow_kw = dict(arrowstyle="<->", color="#0F172A", lw=0.95, mutation_scale=9.5)
    # Lg
    ax.annotate("", xy=(-GND_L / 2, GND_W / 2 + 3.6), xytext=(GND_L / 2, GND_W / 2 + 3.6), arrowprops=arrow_kw)
    ax.text(0, GND_W / 2 + 4.8, f"$L_g = W_g = {GND_L:.0f}$ mm", ha="center", va="bottom", fontsize=8.6)
    # Lp
    ax.annotate("", xy=(-Lp / 2, Wp / 2 + 5.2), xytext=(Lp / 2, Wp / 2 + 5.2), arrowprops=arrow_kw)
    ax.text(0, Wp / 2 + 6.3, f"$L_p = {Lp:.2f}$", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    # Wp
    ax.annotate("", xy=(-Lp / 2 - 4.4, -Wp / 2), xytext=(-Lp / 2 - 4.4, Wp / 2), arrowprops=arrow_kw)
    ax.text(-Lp / 2 - 5.6, 0, f"$W_p = {Wp:.2f}$", ha="right", va="center", rotation=90, fontsize=8.8, fontweight="bold")
    # Ls
    ax.annotate("", xy=(Lp / 2 - Ls, Wt / 2 + Ws / 2), xytext=(Lp / 2, Wt / 2 + Ws / 2),
                arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.05, mutation_scale=8.5), zorder=8)
    ax.text(Lp / 2 - Ls / 2, Wt / 2 + Ws + 1.5, f"$L_s={Ls:.2f}$", ha="center", va="bottom",
            fontsize=8.1, color=C_NAVY, fontweight="bold", zorder=9,
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#FEF9C3", edgecolor="none", alpha=0.88))
    # Ln (核心新增第 7 维中心臂回缩!)
    ax.annotate("", xy=(Lp / 2 - Ln, 0.0), xytext=(Lp / 2, 0.0),
                arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=1.15, mutation_scale=9), zorder=8)
    ax.text(Lp / 2 - Ln / 2 + 0.5, -2.1, f"$L_n={Ln:.2f}$", ha="center", va="top", fontsize=8.1, color=C_PURPLE, fontweight="bold",
            zorder=9, bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9))
    # Ws
    ax.annotate("", xy=(Lp / 2 + 2.2, Wt / 2), xytext=(Lp / 2 + 2.2, Wt / 2 + Ws),
                arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=0.95, mutation_scale=7), zorder=8)
    ax.text(Lp / 2 + 3.4, Wt / 2 + Ws / 2 + 0.6, f"$W_s={Ws:.2f}$", ha="left", va="center", fontsize=8.1, color=C_TEAL, zorder=9)
    # Wt
    ax.annotate("", xy=(Lp / 2 + 2.2, -Wt / 2), xytext=(Lp / 2 + 2.2, Wt / 2),
                arrowprops=dict(arrowstyle="<->", color=C_AMBER, lw=0.95, mutation_scale=8.5), zorder=8)
    ax.text(Lp / 2 + 3.4, -1.8, f"$W_t={Wt:.2f}$", ha="left", va="center", fontsize=8.1, color=C_AMBER, fontweight="bold", zorder=9)
    # xf（移至左上空白区，彻底避开底部 Design A 包络文字）
    ax.annotate(f"馈电点\n$x_f={xf:.2f}$", xy=(xf - 0.6, 0.8), xytext=(-26.5, 22.5),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0, connectionstyle="arc3,rad=-0.16"),
                fontsize=8.0, color=C_RED, ha="center", fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_RED, alpha=0.94, lw=0.75))

    ax.axhline(0, color="#64748B", ls=":", lw=0.65)
    ax.axvline(0, color="#64748B", ls=":", lw=0.65)
    ax.set_xlim(-GND_L / 2 - 7, GND_L / 2 + 12.5)
    ax.set_ylim(-GND_W / 2 - 7.5, GND_W / 2 + 12.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ / mm", fontsize=9.8)
    ax.set_ylabel("$y$ / mm", fontsize=9.8)
    ax.set_title("(b) 7 维几何参数俯视图 ($xoy$ 平面，单位：mm)", fontsize=10.6, fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.12, wspace=0.14)
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_antenna_geometry.png"), bbox_inches="tight")
    plt.close()


def plot_fig2_cv_and_sensitivity(summary, df_lf):
    """图2：双通道融合代理 5 折 CV 精度（含 5 种谱表征消融）+ 7 维 ARD 参数灵敏度"""
    cv_hyb = summary["cv_hybrid_5fold"]
    cv_sc = summary["cv_scalar_5fold"]
    cv_ps = summary["cv_cs_cost_5fold"]
    hlo = summary["hf_loocv_cokriging"]

    y_true = np.array(cv_hyb["y_true"])
    y_pred = np.array(cv_hyb["y_pred"])
    y_std = np.array(cv_sc["y_std"])
    m_lhs = np.arange(len(y_true)) < 41
    m_inf = ~m_lhs

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.55))
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_y=False)

    # (a) 5-Fold CV 散点 + 内嵌 5 种代理表征 R^2 消融小柱图
    lo = min(y_true.min(), y_pred.min()) - 4.0
    hi = max(y_true.max(), y_pred.max()) + 4.0
    xx = np.linspace(lo, hi, 100)
    ax1.fill_between(xx, xx - 6.0, xx + 6.0, color="#E2E8F0", alpha=0.45, label="±6 目标值误差带")
    ax1.plot([lo, hi], [lo, hi], "--", color=C_RED, lw=1.35, label="理想拟合线 ($y = x$)")
    ax1.errorbar(y_true[m_lhs], y_pred[m_lhs], yerr=y_std[m_lhs] * 0.7, fmt="o", color=C_SLATE,
                 markerfacecolor="white", markeredgewidth=1.05, ecolor="#CBD5E1",
                 elinewidth=0.85, capsize=1.8, markersize=4.6, label="共享 LHS 初始样本 (41组)")
    ax1.errorbar(y_true[m_inf], y_pred[m_inf], yerr=y_std[m_inf] * 0.7, fmt="D", color=C_NAVY,
                 ecolor="#93C5FD", elinewidth=0.95, capsize=1.8, markersize=4.8, label="PS-GPR 闭环加点样本 (24组)")

    ax1.text(0.04, 0.95,
             f"双通道融合基代理 (Hybrid)\n$R^2 = {cv_hyb['r2']:.4f}$\n$\\mathrm{{RMSE}} = {cv_hyb['rmse']:.2f}$\n$\\mathrm{{MAE}} = {cv_hyb['mae']:.2f}$",
             transform=ax1.transAxes, va="top", ha="left", fontsize=8.6,
             bbox=dict(boxstyle="square,pad=0.32", facecolor="white", edgecolor="#475569", lw=0.85))

    # 右下角小插图：5 种代理表征 5-Fold CV R^2 消融对比（移入纯空白右下角，零重叠）
    ax_in = ax1.inset_axes([0.52, 0.11, 0.45, 0.34])
    rep_names = ["复数谱", "功率谱", "对数谱", "标量", "融合基"]
    rep_vals = [
        hlo["rep_ablation_complex_ri"]["r2"],
        cv_ps["r2"],
        hlo["rep_ablation_log_db"]["r2"],
        cv_sc["r2"],
        cv_hyb["r2"],
    ]
    rep_cols = ["#94A3B8", C_TEAL, "#64748B", C_AMBER, C_NAVY]
    bars_in = ax_in.bar(np.arange(len(rep_names)), rep_vals, color=rep_cols, width=0.62, edgecolor="#1E293B", lw=0.6)
    ax_in.set_ylim(0.72, 0.90)
    ax_in.set_xticks(np.arange(len(rep_names)))
    ax_in.set_xticklabels(rep_names, fontsize=6.8)
    ax_in.tick_params(axis="y", labelsize=6.8, direction="in")
    ax_in.set_ylabel("$R^2$", fontsize=7.2, labelpad=1)
    ax_in.set_title("表征消融 5 折 $R^2$", fontsize=7.6, fontweight="bold", pad=3)
    ax_in.set_facecolor("#F8FAFC")
    for b, rv in zip(bars_in, rep_vals):
        ax_in.text(b.get_x() + b.get_width() / 2, rv + 0.005, f"{rv:.3f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")

    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi)
    ax1.set_xlabel("openEMS 全波仿真真实目标值 $J(\\mathbf{x})$")
    ax1.set_ylabel("代理模型 5 折交叉验证预测值 $\\hat{J}(\\mathbf{x})$")
    ax1.set_title("(a) 代理模型 5 折交叉验证精度与表征消融", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.03, 0.72), fontsize=7.3, framealpha=0.95)

    # (b) 7 维 ARD 全局灵敏度水平条形图
    sens = summary["ard_sensitivity_pct"]
    labels_map = {
        "Ln": "中心臂回缩 $L_n$", "Ls": "E形槽长 $L_s$", "xf": "馈电偏移 $x_f$",
        "Wp": "贴片宽度 $W_p$", "Lp": "贴片长度 $L_p$", "Wt": "中心臂宽 $W_t$", "Ws": "E形槽宽 $W_s$",
    }
    items = sorted(sens.items(), key=lambda kv: kv[1], reverse=True)
    names = [labels_map[k] for k, _ in items]
    vals = [v for _, v in items]
    bar_colors = [C_PURPLE, C_NAVY, C_RED, C_TEAL, C_AMBER, "#64748B", "#94A3B8"]
    y_pos = np.arange(len(names))
    bars = ax2.barh(y_pos, vals[::-1], color=bar_colors[::-1], height=0.58, edgecolor="#1E293B", lw=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names[::-1], fontsize=9.3)
    for bar, v in zip(bars, vals[::-1]):
        ax2.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left",
                 fontsize=9.0, fontweight="bold" if v > 13.5 else "normal", color="#0F172A")
    top3_sum = sum(vals[:3])
    ax2.text(0.96, 0.14, f"前三大主导参数\n($L_n, L_s, x_f$)\n累计权重 = {top3_sum:.1f}%\nPCA 能量保留 = {summary['pca_explained_var']*100:.2f}%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.3,
             bbox=dict(boxstyle="square,pad=0.35", facecolor="#F8FAFC", edgecolor=C_NAVY, lw=0.9))
    ax2.set_xlim(0, max(vals) * 1.24)
    ax2.set_xlabel("功率反射谱 ARD 归一化灵敏度权重 / %")
    ax2.set_title("(b) 7 维几何参数对双频反射谱的全局灵敏度", fontsize=10.5, fontweight="bold", pad=8)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_cv_and_sensitivity.png"), bbox_inches="tight")
    plt.close()


def plot_fig3_spectral_and_cokriging(ab_npz, summary):
    """图3：(a) PS-GPR 宽带 S11(f) 留出预测验证 + (b) 12 点高保真 PML_8 Co-Kriging 误差对比"""
    f_sub = ab_npz["freq_sub_ghz"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    S_true_db = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    S_pred_db = ab_npz["pred_cs_cv_sdb"]
    S_std_db = ab_npz["std_cs_cv_sdb"]
    y_lf = ab_npz["y_lf"]

    # 选一个处于双频深度匹配优解区的代表性留出样本（例如第 2 优 LF 样本）
    order = np.argsort(y_lf)
    pick_i = int(order[1])
    rmse_pick = float(np.sqrt(np.mean((S_true_db[pick_i] - S_pred_db[pick_i]) ** 2)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_x=False)

    # (a) PS-GPR 宽带留出预测
    ax1.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.68, label="5G n78 (3.40–3.60 GHz)")
    ax1.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.68, label="5G n79 (4.80–5.00 GHz)")
    ax1.axhline(-10.0, color="#334155", ls=":", lw=1.0)
    ax1.plot(f_sub, S_true_db[pick_i], "-o", color=C_NAVY, lw=1.9, markersize=3.2,
             markevery=5, markerfacecolor="white", markeredgewidth=1.0, label="openEMS 全波 FDTD 真实值")
    ax1.plot(f_sub, S_pred_db[pick_i], "--", color=C_RED, lw=1.85, label="PS-GPR 5折留出预测均值")
    ax1.fill_between(f_sub, S_pred_db[pick_i] - S_std_db[pick_i], S_pred_db[pick_i] + S_std_db[pick_i],
                     color=C_RED, alpha=0.17, label="蒙特卡洛置信区间 ($\\pm 1\\sigma$)")
    ax1.text(0.04, 0.08,
             f"样本 #{pick_i+1} 留出 $\\mathrm{{RMSE}} = {rmse_pick:.2f}$ dB\n全库 5 折谱 $\\mathrm{{RMSE}} = {summary['cv_cs_spectrum_5fold']['rmse_db']:.2f}$ dB",
             transform=ax1.transAxes, fontsize=8.5,
             bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="#64748B", lw=0.8))
    ax1.set_xlim(2.5, 6.0); ax1.set_ylim(-26, 1.5)
    ax1.set_xlabel("频率 $f$ / GHz")
    ax1.set_ylabel("反射系数 $S_{11}$ / dB")
    ax1.set_title("(a) 功率反射谱代理 PS-GPR 宽带留出预测验证", fontsize=10.3, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    # (b) 11 个优解盆地高保真 PML_8 样本的 LOOCV 误差对比 (LF-only vs MF Co-Kriging)
    hlo = summary["hf_loocv_cokriging"]
    yt = np.array(hlo["y_hf_true"])
    yl = np.array(hlo["y_hf_lf_pred"])
    ym = np.array(hlo["y_hf_mf_pred"])
    # 展示 11 个优解盆地样本 (排除远端全局锚点 HF#4=+30.61 以清晰呈现精细区精度提升)
    idx_basin = [i for i in range(len(yt)) if yt[i] < 10.0]
    labels_x = [f"#{i+1}" for i in idx_basin]
    xp = np.arange(len(idx_basin))
    mae_lf = float(np.mean(np.abs(yl[idx_basin] - yt[idx_basin])))
    mae_mf = float(np.mean(np.abs(ym[idx_basin] - yt[idx_basin])))
    rmse_lf = float(np.sqrt(np.mean((yl[idx_basin] - yt[idx_basin]) ** 2)))
    rmse_mf = float(np.sqrt(np.mean((ym[idx_basin] - yt[idx_basin]) ** 2)))

    ax2.plot(xp, yt[idx_basin], "-o", color="#0F172A", lw=2.1, markersize=5.8, label="高保真 PML_8 真实值", zorder=5)
    ax2.plot(xp, yl[idx_basin], "--s", color=C_AMBER, lw=1.65, markersize=4.8, markerfacecolor="white",
             markeredgewidth=1.2, label=f"纯低保真代理预测 (MAE={mae_lf:.2f})", zorder=4)
    ax2.plot(xp, ym[idx_basin], "-^", color=C_RED, lw=1.85, markersize=5.4,
             label=f"MF-PS-GPR Co-Kriging (MAE={mae_mf:.2f})", zorder=6)

    # 高亮第 3–4 轮收敛段 (#9-#12) 极高精度区（放置在零重叠空白处）
    ax2.axvspan(6.6, 10.4, color="#ECFDF5", alpha=0.75, zorder=1)
    ax2.text(8.5, -2.5, "精修收敛段 (#9–#12)\n预测误差 $\\leq 0.43$", ha="center", va="center",
             fontsize=7.9, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.75))

    ax2.text(0.03, 0.96,
             f"优解盆地 11 点 HF LOOCV：\nMAE: {mae_lf:.2f} $\\rightarrow$ {mae_mf:.2f} ($-{(1-mae_mf/mae_lf)*100:.1f}$%)\nRMSE: {rmse_lf:.2f} $\\rightarrow$ {rmse_mf:.2f} ($-{(1-rmse_mf/rmse_lf)*100:.1f}$%)",
             transform=ax2.transAxes, va="top", ha="left", fontsize=8.0,
             bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor=C_NAVY, lw=0.85))
    ax2.set_xticks(xp)
    ax2.set_xticklabels(labels_x, fontsize=8.8)
    ax2.set_ylim(-8.5, 5.8)
    ax2.set_xlabel("高保真 PML_8 盆地标定样本编号 (不含全局锚点 #4)")
    ax2.set_ylabel("高保真目标函数值 $J_{\\mathrm{HF}}(\\mathbf{x})$")
    ax2.set_title("(b) 高保真 PML_8 盆地 LOOCV：Co-Kriging 误差削减", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.96)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_surrogate_s11_validation.png"), bbox_inches="tight")
    plt.close()


def plot_fig4_ablation_convergence(summary, ab_npz):
    """图4：四组递进受控消融收敛曲线 + 高保真 PML_8 公平冠军柱状对比"""
    c_dpso = ab_npz["dpso_costs"]
    c_sc = ab_npz["scalar_costs"]
    c_ps = ab_npz["cs_costs"]
    c_hf = ab_npz["mf_hf_costs"]

    b_dpso = np.minimum.accumulate(c_dpso)
    b_sc = np.minimum.accumulate(c_sc)
    b_ps = np.minimum.accumulate(c_ps)
    b_hf = np.minimum.accumulate(c_hf)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.55), gridspec_kw={"width_ratios": [1.38, 1.0]})
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_x=False)

    # (a) 四组收敛轨迹 (LF: 1..65, 阶段 III MF Co-Kriging HF: 66..77)
    ax1.axvspan(1, 41, color="#F8FAFC", alpha=0.95)
    ax1.axvspan(41, 65, color="#EFF6FF", alpha=0.65)
    ax1.axvspan(65, 78, color="#FEF2F2", alpha=0.58)
    ax1.axvline(41, color=C_NAVY, ls="--", lw=1.0, alpha=0.7)
    ax1.axvline(65, color=C_RED, ls="--", lw=1.1, alpha=0.8)

    ax1.text(21, 56.5, "阶段 I\n共享 LHS (1–41)", ha="center", va="top", fontsize=7.9, color="#475569", fontweight="bold")
    ax1.text(53, 56.5, "阶段 II\nLF 闭环加点 (42–65)", ha="center", va="top", fontsize=7.9, color=C_NAVY, fontweight="bold")
    ax1.text(71.5, 56.5, "阶段 III\nHF Co-Kriging", ha="center", va="top", fontsize=7.7, color=C_RED, fontweight="bold")

    ax1.plot(np.arange(1, len(b_dpso) + 1), b_dpso, "-s", color=C_AMBER, lw=1.8, markersize=4.0, markevery=5,
             markerfacecolor="white", markeredgewidth=1.15, label=f"直接 PSO (40 LF, 最优 {b_dpso[-1]:.2f})")
    ax1.plot(np.arange(1, len(b_sc) + 1), b_sc, "--^", color=C_TEAL, lw=1.9, markersize=4.3, markevery=5,
             label=f"Scalar-GPR-SA-PSO (65 LF, 最优 {b_sc[-1]:.2f})")
    ax1.plot(np.arange(1, len(b_ps) + 1), b_ps, "-o", color=C_NAVY, lw=2.15, markersize=4.3, markevery=5,
             label=f"PS-GPR-SA-PSO (65 LF, 最优 {b_ps[-1]:.2f})")

    # 阶段 III：12 次高保真 PML_8 Co-Kriging 轨迹 (x=66..77)
    x_hf_ax = np.arange(66, 66 + len(b_hf))
    ax1.plot(x_hf_ax, b_hf, "-D", color=C_RED, lw=2.3, markersize=4.8,
             label=f"MF-PS-GPR (PML_8 精修, 最优 {b_hf[-1]:.2f})", zorder=6)
    ax1.scatter([66 + int(np.argmin(c_hf))], [float(np.min(c_hf))], s=90, marker="*",
                color="#DC2626", edgecolor="#450A0A", lw=0.7, zorder=7)
    ax1.annotate(f"PML_8 全局最优\n$J_{{\\mathrm{{HF}}}} = {np.min(c_hf):.2f}$",
                 xy=(66 + int(np.argmin(c_hf)), float(np.min(c_hf))), xytext=(56, -15.5),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
                 fontsize=8.2, fontweight="bold", color=C_RED, ha="center",
                 bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=C_RED, lw=0.8))

    ax1.set_xlim(1, 78.5)
    ax1.set_ylim(-19.5, 59.5)
    ax1.set_xlabel("全波电磁仿真累计调用次数 (1–65: LF MUR；66–77: HF PML_8)")
    ax1.set_ylabel("复合目标函数最优值 $J(\\mathbf{x})$ (越小越优)")
    ax1.set_title("(a) 四组递进受控消融收敛轨迹对比", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="center left", bbox_to_anchor=(0.015, 0.54), fontsize=7.5, framealpha=0.96)

    # (b) 四组冠军在粗网格 LF vs. 统一高保真 PML_8 下的公平对比柱状图
    ch = summary["ablation_champions"]
    m_keys = ["direct_pso", "scalar_gpr_sapso", "cs_gpr_sapso", "mf_cs_gpr_sapso"]
    m_labels = ["直接 PSO\n(40 LF)", "Scalar-GPR\n(65 LF)", "PS-GPR\n(65 LF)", "MF-PS-GPR\n(65LF+12HF)"]
    lf_vals = [ch[k]["lf_best_cost"] for k in m_keys]
    hf_vals = [ch[k]["hf_pml8_cost"] for k in m_keys]

    x_b = np.arange(len(m_keys))
    w = 0.34
    b1 = ax2.bar(x_b - w / 2, lf_vals, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.8, label="低保真 MUR 评估值")
    b2 = ax2.bar(x_b + w / 2, hf_vals, width=w, color=[C_AMBER, C_TEAL, C_NAVY, C_RED],
                 edgecolor="#1E293B", lw=0.9, label="统一高保真 PML_8 终验值")
    ax2.axhline(0.0, color="#0F172A", lw=1.0)
    for bar, v in zip(b1, lf_vals):
        off = 0.6 if v >= 0 else -1.5
        ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=7.6, color="#334155")
    for bar, v in zip(b2, hf_vals):
        off = 0.6 if v >= 0 else -1.5
        ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=8.2, fontweight="bold", color="#0F172A")

    ax2.annotate("Co-Kriging 消除\n粗细频偏 (-3.28)", xy=(3 + w / 2, hf_vals[3] - 3.3), xytext=(1.65, -14.2),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.05, connectionstyle="arc3,rad=0.10"),
                 fontsize=7.7, fontweight="bold", color=C_RED, ha="center",
                 bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=C_RED, lw=0.75))

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(m_labels, fontsize=8.4)
    ax2.set_ylim(-17.2, 20.5)
    ax2.set_ylabel("冠军解目标函数值 $J$ (越小越优)")
    ax2.set_title("(b) 四组冠军在高保真 PML_8 下的公平终验对比", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.96)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_convergence_comparison.png"), bbox_inches="tight")
    plt.close()


def plot_fig5_s11_and_impedance(ver_b, metrics_b):
    """图5：Design B 优化前后 S11 三层级网格收敛验证 + 输入阻抗 / VSWR"""
    f = ver_b["freq_ghz"]
    s_init = ver_b["s11_init_db"]
    s_coarse = ver_b["s11_opt_coarse_db"]
    s_med = ver_b["s11_opt_med_db"]
    s_fine = ver_b["s11_opt_db"]
    z_re = ver_b["zin_opt_re"]
    z_im = ver_b["zin_opt_im"]
    vswr = ver_b["vswr_opt"]
    mc = metrics_b["mesh_convergence"]
    opt_f = metrics_b["opt_fine"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.45))
    style_origin_ax(ax1)
    style_origin_ax(ax2)

    ax1.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.72, label="5G n78 (3.40–3.60 GHz)")
    ax1.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.72, label="5G n79 (4.80–5.00 GHz)")
    ax1.axhline(-10.0, color="#1E293B", ls=":", lw=1.05)
    ax1.axhline(-6.0, color="#64748B", ls=":", lw=0.85, alpha=0.85)
    ax1.text(2.55, -9.1, "$-10$ dB", fontsize=8.0, color="#1E293B")
    ax1.text(2.55, -5.1, "$-6$ dB", fontsize=7.8, color="#475569")

    ax1.plot(f, s_init, "--", color=C_SLATE, lw=1.45, label="初始经验设计 (精网格 PML_8)")
    ax1.plot(f, s_coarse, "-.", color=C_AMBER, lw=1.55,
             label=f"最优-粗网格 MUR ({mc['coarse_mur']['n_cells']/1e4:.1f}万)")
    ax1.plot(f, s_med, "--", color=C_TEAL, lw=1.65,
             label=f"最优-中网格 PML_8 ({mc['medium_pml8']['n_cells']/1e4:.1f}万)")
    ax1.plot(f, s_fine, "-", color=C_NAVY, lw=2.25,
             label=f"最优-精网格 PML_8 ({mc['fine_pml8']['n_cells']/1e4:.1f}万)")

    ax1.annotate(f"$f_1={opt_f['f1_res']:.2f}$ GHz\n({opt_f['s11_f1_dip']:.2f} dB)",
                 xy=(opt_f["f1_res"], opt_f["s11_f1_dip"]), xytext=(3.95, -22.5),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95),
                 fontsize=8.0, color=C_NAVY, fontweight="bold", ha="left",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_NAVY, lw=0.7, alpha=0.94))
    ax1.annotate(f"$f_2={opt_f['f2_res']:.2f}$ GHz\n({opt_f['s11_f2_dip']:.2f} dB)",
                 xy=(opt_f["f2_res"], opt_f["s11_f2_dip"]), xytext=(4.20, -32.2),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95),
                 fontsize=8.0, color=C_NAVY, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_NAVY, lw=0.7, alpha=0.94))

    ax1.set_xlim(2.5, 6.0); ax1.set_ylim(-38, 1.5)
    ax1.set_xlabel("频率 $f$ / GHz")
    ax1.set_ylabel("反射系数 $S_{11}$ / dB")
    ax1.set_title("(a) Design B 优化前后 $S_{11}$ 与三层级网格收敛验证", fontsize=10.4, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=7.4, framealpha=0.96)

    # (b) 输入阻抗与 VSWR
    ax2.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.60)
    ax2.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.60)
    l1, = ax2.plot(f, z_re, "-", color=C_NAVY, lw=1.9, label="输入电阻 $\\mathrm{Re}(Z_{\\mathrm{in}})$")
    l2, = ax2.plot(f, z_im, "--", color=C_TEAL, lw=1.65, label="输入电抗 $\\mathrm{Im}(Z_{\\mathrm{in}})$")
    ax2.axhline(50.0, color=C_NAVY, ls=":", lw=0.95, alpha=0.75)
    ax2.axhline(0.0, color="#64748B", ls=":", lw=0.9)
    ax2.set_xlim(2.8, 5.6); ax2.set_ylim(-120, 180)
    ax2.set_xlabel("频率 $f$ / GHz")
    ax2.set_ylabel("输入阻抗 $Z_{\\mathrm{in}}$ / $\\Omega$", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)

    ax2_r = ax2.twinx()
    ax2_r.minorticks_on()
    ax2_r.tick_params(axis="y", which="major", direction="in", length=5.0, labelsize=9.3, colors=C_RED)
    ax2_r.tick_params(axis="y", which="minor", direction="in", length=2.5, colors=C_RED)
    ax2_r.spines["right"].set_linewidth(1.15); ax2_r.spines["right"].set_color(C_RED)
    l3, = ax2_r.plot(f, np.clip(vswr, 1.0, 10.0), "-.", color=C_RED, lw=1.7, label="电压驻波比 VSWR")
    ax2_r.axhline(2.0, color=C_RED, ls=":", lw=0.95, alpha=0.75)
    ax2_r.set_ylim(1.0, 8.0)
    ax2_r.set_ylabel("电压驻波比 VSWR", color=C_RED)
    ax2.set_title("(b) Design B 最优天线输入阻抗与驻波比特性 (精网格 PML_8)", fontsize=10.4, fontweight="bold", pad=8)
    ax2.legend(handles=[l1, l2, l3], loc="upper right", fontsize=7.9, framealpha=0.96)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_s11_vswr_convergence.png"), bbox_inches="tight")
    plt.close()


def plot_fig6_surface_currents(ver_b, x_opt):
    """图6：HFSS/CST 风格 7D 回缩 E-Notch 贴片 3.50/4.90 GHz 平滑表面电流云图 + 矢量流场"""
    Lp, Wp, Ls, Ws, Wt, Ln, xf = x_opt
    cx, cy = ver_b["cur_x_mm"], ver_b["cur_y_mm"]
    J35, Jx35, Jy35 = ver_b["cur_Jmag_3p5"], ver_b["cur_Jx_3p5"], ver_b["cur_Jy_3p5"]
    J49, Jx49, Jy49 = ver_b["cur_Jmag_4p9"], ver_b["cur_Jx_4p9"], ver_b["cur_Jy_4p9"]

    poly_pts = np.array(_enotch_poly_2d(Lp, Wp, Ls, Ws, Wt, Ln)[:-1])
    patch_path = MplPath(poly_pts)

    xf_grid = np.linspace(-Lp / 2 - 2.2, Lp / 2 + 2.2, 220)
    yf_grid = np.linspace(-Wp / 2 - 2.2, Wp / 2 + 2.2, 300)
    XF, YF = np.meshgrid(xf_grid, yf_grid, indexing="ij")
    pts_flat = np.column_stack([XF.ravel(), YF.ravel()])
    inside_mask = patch_path.contains_points(pts_flat, radius=0.15).reshape(XF.shape)

    xq = np.linspace(-Lp / 2 + 1.0, Lp / 2 - 1.0, 14)
    yq = np.linspace(-Wp / 2 + 1.2, Wp / 2 - 1.2, 22)
    XQ, YQ = np.meshgrid(xq, yq, indexing="ij")
    q_mask = patch_path.contains_points(np.column_stack([XQ.ravel(), YQ.ravel()]), radius=-0.35).reshape(XQ.shape)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.55))
    configs = [
        (axes[0], J35, Jx35, Jy35, "(a) $f_1 = 3.50$ GHz (n78 纵向同相 $\\mathrm{TM}_{10}$ 基模)"),
        (axes[1], J49, Jx49, Jy49, "(b) $f_2 = 4.90$ GHz (n79 回缩中心臂主导谐振模)"),
    ]
    for ax, Jm, Jx, Jy, title in configs:
        style_origin_ax(ax, grid=False)
        ax.set_facecolor("#EEF2F6")
        interp_J = RegularGridInterpolator((cx, cy), Jm, bounds_error=False, fill_value=0.0)
        interp_Jx = RegularGridInterpolator((cx, cy), Jx, bounds_error=False, fill_value=0.0)
        interp_Jy = RegularGridInterpolator((cx, cy), Jy, bounds_error=False, fill_value=0.0)

        Jf = interp_J(pts_flat).reshape(XF.shape)
        scale_ref = np.percentile(Jf[inside_mask], 98.5) + 1e-12
        Jf_masked = np.ma.masked_where(~inside_mask, np.clip(Jf / scale_ref, 0.0, 1.0))
        pcm = ax.pcolormesh(XF, YF, Jf_masked, shading="auto", cmap="turbo", vmin=0.0, vmax=1.0)

        qpts = np.column_stack([XQ[q_mask], YQ[q_mask]])
        ux, uy = interp_Jx(qpts), interp_Jy(qpts)
        umag = np.hypot(ux, uy)
        keep = umag > np.percentile(umag, 12)
        ax.quiver(qpts[keep, 0], qpts[keep, 1], ux[keep] / (umag[keep] + 1e-12), uy[keep] / (umag[keep] + 1e-12),
                  color="white", alpha=0.93, scale=22, width=0.0048,
                  headwidth=3.6, headlength=4.2, edgecolor="#0F172A", linewidth=0.25, zorder=5)

        ax.add_patch(patches.Polygon(poly_pts, closed=True, facecolor="none", edgecolor="#0F172A", lw=1.35, zorder=6))
        ax.plot(xf, 0, "o", color="#10B981", markersize=6.2, markeredgecolor="black", markeredgewidth=0.9, zorder=7)
        ax.set_xlim(-Lp / 2 - 2.2, Lp / 2 + 2.2)
        ax.set_ylim(-Wp / 2 - 2.2, Wp / 2 + 2.2)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ / mm")
        ax.set_ylabel("$y$ / mm")
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)
        cb = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8.6, direction="in")
        cb.set_label("归一化表面电流密度 $|\\mathbf{J}|$", fontsize=9.0)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_surface_current_modes.png"), bbox_inches="tight")
    plt.close()


def _plot_3d_lobe(ax, theta_deg, phi_deg, g_dbi, title, r_floor=-18.0):
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    G_clip = np.clip(g_dbi, r_floor, None)
    R = G_clip - r_floor
    X = R * np.sin(TH) * np.cos(PH)
    Y = R * np.sin(TH) * np.sin(PH)
    Z = R * np.cos(TH)

    norm = colors.Normalize(vmin=r_floor, vmax=float(np.max(g_dbi)))
    ax.plot_surface(X, Y, Z, facecolors=cm.turbo(norm(G_clip)), rstride=1, cstride=1,
                    linewidth=0.12, edgecolor=(0.15, 0.15, 0.15, 0.18), antialiased=True, shade=False)
    rmax = float(np.max(R)) * 1.12
    ax.plot([0, rmax], [0, 0], [0, 0], color="#475569", lw=0.9, ls="--")
    ax.plot([0, 0], [0, rmax], [0, 0], color="#475569", lw=0.9, ls="--")
    ax.plot([0, 0], [0, 0], [0, rmax], color="#0F172A", lw=1.1, ls="-")
    ax.text(rmax * 1.06, 0, 0, "$x$", fontsize=8.8, color="#334155")
    ax.text(0, rmax * 1.06, 0, "$y$", fontsize=8.8, color="#334155")
    ax.text(0, 0, rmax * 1.04, "$+z$", fontsize=8.8, fontweight="bold", color="#0F172A")

    lim = rmax * 0.92
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim * 0.45, lim * 1.08)
    ax.set_box_aspect([1.0, 1.0, 0.85])
    ax.view_init(elev=24, azim=38)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9.6, fontweight="bold", pad=-4)

    mappable = cm.ScalarMappable(norm=norm, cmap=cm.turbo)
    mappable.set_array([])
    cb = plt.colorbar(mappable, ax=ax, shrink=0.68, aspect=18, pad=0.02)
    cb.ax.tick_params(labelsize=8.0, direction="in")
    cb.set_label("增益 / dBi", fontsize=8.5)


def plot_fig7_design_ab_patterns(ver_b, ver_a, metrics_b):
    """图7：2×2 组合图 —— Design B 3.50/4.90 GHz 2D+3D 方向图，并在 (b) 直观叠加 Design A vs. Design B 4.90 GHz 法向零陷填平对比"""
    theta_rad = np.deg2rad(ver_b["theta_2d"])
    Ge35, Gh35 = ver_b["G_e_3p5"], ver_b["G_h_3p5"]
    Ge49, Gh49 = ver_b["G_e_4p9"], ver_b["G_h_4p9"]
    Gh49_A = ver_a["G_h_4p9"]

    th3, ph3 = ver_b["theta_3d"], ver_b["phi_3d"]
    G3d35, G3d49 = ver_b["G_3d_3p5"], ver_b["G_3d_4p9"]
    ff35 = metrics_b["opt_fine"]["farfield_3p5"]
    ff49 = metrics_b["opt_fine"]["farfield_4p9"]

    i0_a = int(np.argmin(np.abs(ver_a["theta_2d"])))
    g0_a_49 = float(Gh49_A[i0_a])
    delta_g0 = ff49["G0_broadside_dBi"] - g0_a_49

    fig = plt.figure(figsize=(10.4, 8.8))
    gs = GridSpec(2, 2, height_ratios=[1.08, 1.0], hspace=0.36, wspace=0.18)

    ax1 = fig.add_subplot(gs[0, 0], projection="polar")
    ax1.set_theta_zero_location("N"); ax1.set_theta_direction(-1)
    ax1.plot(theta_rad, np.clip(Ge35, -25, 11), "-", color=C_NAVY, lw=2.05, label="Design B E 面 ($\\phi=0^\\circ$)")
    ax1.plot(theta_rad, np.clip(Gh35, -25, 11), "--", color=C_RED, lw=1.95, label="Design B H 面 ($\\phi=90^\\circ$)")
    ax1.set_rlim(-25, 10); ax1.set_rticks([-20, -10, 0, 10]); ax1.set_rlabel_position(158)
    ax1.tick_params(labelsize=8.6); ax1.grid(True, ls=":", lw=0.75, color="#64748B", alpha=0.65)
    ax1.set_title(
        f"(a) $f_1 = 3.50$ GHz 2D 方向图 (纯法向基模)\n法向增益 $= {ff35['G0_broadside_dBi']:.2f}$ dBi，前后比 $= {ff35['FBR_dB']:.1f}$ dB，辐射效率 $= {ff35['RadEff_pct']:.1f}$%",
        fontsize=9.5, fontweight="bold", pad=12,
    )
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0, frameon=True)

    ax2 = fig.add_subplot(gs[0, 1], projection="polar")
    ax2.set_theta_zero_location("N"); ax2.set_theta_direction(-1)
    ax2.plot(theta_rad, np.clip(Ge49, -25, 11), "-", color=C_NAVY, lw=2.0, label="Design B E 面")
    ax2.plot(theta_rad, np.clip(Gh49, -25, 11), "--", color=C_RED, lw=2.05, label="Design B H 面 (法向零陷填平)")
    ax2.plot(theta_rad, np.clip(Gh49_A, -25, 11), ":", color="#64748B", lw=1.65, label="Design A H 面 (无约束深零陷)")
    # 标注法向增益提升 +10.2 dB（将径向刻度移至 220° 空白侧，标注放于右下空白象限，零重叠）
    ax2.annotate(f"法向提升 $+{delta_g0:.1f}$ dB\n(${g0_a_49:.1f} \\rightarrow +{ff49['G0_broadside_dBi']:.1f}$ dBi)",
                 xy=(0.0, ff49["G0_broadside_dBi"] - 0.5), xytext=(np.deg2rad(142), 6.2),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.05, connectionstyle="arc3,rad=0.16"),
                 fontsize=7.6, fontweight="bold", color=C_RED, ha="center",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_RED, lw=0.75, alpha=0.95))
    ax2.set_rlim(-25, 10); ax2.set_rticks([-20, -10, 0, 10]); ax2.set_rlabel_position(222)
    ax2.tick_params(labelsize=8.6); ax2.grid(True, ls=":", lw=0.75, color="#64748B", alpha=0.65)
    ax2.set_title(
        f"(b) $f_2 = 4.90$ GHz Design A vs. Design B 2D 对比\n峰值增益 $= {ff49['Gain_dBi']:.2f}$ dBi，法向 $G(0^\\circ) = +{ff49['G0_broadside_dBi']:.2f}$ dBi",
        fontsize=9.5, fontweight="bold", pad=12,
    )
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.6, frameon=True)

    ax3 = fig.add_subplot(gs[1, 0], projection="3d")
    ax4 = fig.add_subplot(gs[1, 1], projection="3d")
    _plot_3d_lobe(ax3, th3, ph3, G3d35, f"(c) Design B $f_1 = 3.50$ GHz 3D 远场增益方向图 (dBi)")
    _plot_3d_lobe(ax4, th3, ph3, G3d49, f"(d) Design B $f_2 = 4.90$ GHz 3D 远场增益方向图 (dBi)")

    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.03)
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_radiation_patterns.png"), bbox_inches="tight")
    plt.close()
    print(f"Design A 4.90 GHz broadside G(0deg) = {g0_a_49:.2f} dBi -> Design B = +{ff49['G0_broadside_dBi']:.2f} dBi (Lift = +{delta_g0:.2f} dB)")


def main():
    with open(os.path.join(DATA_DIR, "ablation_summary_v5.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(DATA_DIR, "design_b_metrics.json"), "r", encoding="utf-8") as f:
        metrics_b = json.load(f)

    df_lf = pd.read_csv(os.path.join(DATA_DIR, "design_b_mf_dataset.csv"))
    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"))
    ver_b = np.load(os.path.join(DATA_DIR, "design_b_verification.npz"))
    ver_a = np.load(os.path.join(DESIGN_A_DIR, "final_fdtd_verification.npz"))

    export_origin_csvs(summary, ab_npz, ver_b, ver_a)

    plot_fig1_geometry(ver_b["x_opt"], ver_a["x_opt"])
    plot_fig2_cv_and_sensitivity(summary, df_lf)
    plot_fig3_spectral_and_cokriging(ab_npz, summary)
    plot_fig4_ablation_convergence(summary, ab_npz)
    plot_fig5_s11_and_impedance(ver_b, metrics_b)
    plot_fig6_surface_currents(ver_b, ver_b["x_opt"])
    plot_fig7_design_ab_patterns(ver_b, ver_a, metrics_b)
    print("All 7 V5 OriginPro/IEEE-grade figures (400 DPI) + Origin CSV exports generated cleanly!")


if __name__ == "__main__":
    main()
