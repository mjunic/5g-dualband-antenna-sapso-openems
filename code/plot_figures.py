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
    ax.text(0.0, -WpA / 2 - 1.5, f"Design A 外接矩形 ($W_p={WpA:.2f}$, 外接面积缩减 18.8%)",
            ha="center", va="top", fontsize=7.6, color="#475569", zorder=8)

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


def plot_fig2_cv_and_sensitivity(summary, df_lf, supp_v6):
    """图2：双通道融合代理 5 折 CV 精度（含同口径纯匹配 J_S 五种表征公平消融）+ 7 维 ARD 参数灵敏度"""
    cv_hyb = summary["cv_hybrid_5fold"]
    cv_sc = summary["cv_scalar_5fold"]
    cv_js = supp_v6["unified_js_5fold_cv"]

    y_true = np.array(cv_hyb["y_true"])
    y_pred = np.array(cv_hyb["y_pred"])
    y_std = np.array(cv_sc["y_std"])
    m_lhs = np.arange(len(y_true)) < 41
    m_inf = ~m_lhs

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.60))
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_y=False)

    # (a) 5-Fold CV 散点 + 内嵌统一纯匹配代价 J_S (12模态/32MC) 五种表征消融柱图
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

    ax1.text(0.035, 0.955,
             f"双通道融合基 (全目标 $J$ / 纯匹配 $J_S$)\n$R^2 = {cv_hyb['r2']:.4f}$ / ${cv_js['hybrid']['r2']:.4f}$\n"
             f"$\\mathrm{{RMSE}} = {cv_hyb['rmse']:.2f}$ / ${cv_js['hybrid']['rmse']:.2f}$\n"
             f"$\\mathrm{{MAE}} = {cv_hyb['mae']:.2f}$ / ${cv_js['hybrid']['mae_all']:.2f}$",
             transform=ax1.transAxes, va="top", ha="left", fontsize=8.4,
             bbox=dict(boxstyle="square,pad=0.30", facecolor="white", edgecolor="#475569", lw=0.85))

    # 右下角小插图：严格同口径纯匹配 J_S (统一 12 模态 / 32 MC) 5-Fold CV R^2 消融对比
    ax_in = ax1.inset_axes([0.53, 0.08, 0.44, 0.34])
    rep_names = ["对数谱", "复数谱", "功率谱", "标量", "融合基"]
    rep_vals = [
        cv_js["log_db"]["r2"],
        cv_js["complex_ri"]["r2"],
        cv_js["power_spec"]["r2"],
        cv_js["scalar"]["r2"],
        cv_js["hybrid"]["r2"],
    ]
    rep_cols = ["#64748B", "#94A3B8", C_TEAL, C_AMBER, C_NAVY]
    bars_in = ax_in.bar(np.arange(len(rep_names)), rep_vals, color=rep_cols, width=0.62, edgecolor="#1E293B", lw=0.65)
    ax_in.set_ylim(0.75, 0.91)
    ax_in.set_xticks(np.arange(len(rep_names)))
    ax_in.set_xticklabels(rep_names, fontsize=7.0)
    ax_in.tick_params(axis="y", labelsize=6.8, direction="in")
    ax_in.set_ylabel("$R^2$", fontsize=7.3, labelpad=1)
    ax_in.set_title("同口径 $J_S$ 5 折 $R^2$ (12模态/32MC)", fontsize=7.2, fontweight="bold", pad=3,
                    bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92))
    ax_in.set_facecolor("#F8FAFC")
    for b, rv in zip(bars_in, rep_vals):
        ax_in.text(b.get_x() + b.get_width() / 2, rv + 0.005, f"{rv:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi)
    ax1.set_xlabel("openEMS 全波仿真真实目标值 $J(\\mathbf{x})$")
    ax1.set_ylabel("代理模型 5 折交叉验证预测值 $\\hat{J}(\\mathbf{x})$")
    ax1.set_title("(a) 代理模型 5 折交叉验证与同口径 $J_S$ 表征消融", fontsize=10.4, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.03, 0.70), fontsize=7.4, framealpha=0.95)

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
    ax2.set_yticklabels(names[::-1], fontsize=9.6)
    for bar, v in zip(bars, vals[::-1]):
        ax2.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left",
                 fontsize=9.3, fontweight="bold" if v > 13.5 else "normal", color="#0F172A")
    top3_sum = sum(vals[:3])
    ax2.text(0.96, 0.14, f"前三大 ARD 权重\n($L_n, L_s, x_f$)\n累计 = {top3_sum:.1f}%\nPCA 解释方差 = {summary['pca_explained_var']*100:.2f}%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.5,
             bbox=dict(boxstyle="square,pad=0.35", facecolor="#F8FAFC", edgecolor=C_NAVY, lw=0.9))
    ax2.set_xlim(0, max(vals) * 1.24)
    ax2.set_xlabel("功率反射谱 ARD 归一化模型权重 / %")
    ax2.set_title("(b) 7 维几何参数对双频反射谱的 ARD 模型权重", fontsize=10.4, fontweight="bold", pad=8)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_cv_and_sensitivity.png"), bbox_inches="tight")
    plt.close()


def plot_fig3_spectral_and_cokriging(ab_npz, summary, supp_v6):
    """图3：(a) PS-GPR 宽带代表性中位误差样本预测验证 + (b) 局部 11 点与全 12 点/在线 8 点高保真校正误差对比"""
    f_sub = ab_npz["freq_sub_ghz"]
    S_lf = ab_npz["S_lf_re"] + 1j * ab_npz["S_lf_im"]
    S_true_db = 20.0 * np.log10(np.clip(np.abs(S_lf), 1e-4, 0.999999))
    S_pred_db = ab_npz["pred_cs_cv_sdb"]
    S_std_db = ab_npz["std_cs_cv_sdb"]
    sdist = supp_v6["spectrum_rmse_dist"]

    # 选取真正具有代表性的中位误差样本：加点优解区中位样本 #52 (0.75 dB) + 全库 65 例中位样本 #17 (1.81 dB)
    idx_basin_med = 51   # #52
    idx_all_med = sdist["median_sample_id"] - 1  # #17
    rmse_bmed = float(np.sqrt(np.mean((S_true_db[idx_basin_med] - S_pred_db[idx_basin_med]) ** 2)))
    rmse_amed = float(np.sqrt(np.mean((S_true_db[idx_all_med] - S_pred_db[idx_all_med]) ** 2)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.45))
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_x=False)

    # (a) PS-GPR 宽带留出预测（优解区中位 #52 + 全库中位 #17，杜绝挑优样本偏差）
    ax1.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.62, label="n78 子段 (3.40–3.60 GHz)")
    ax1.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.62, label="n79 子段 (4.80–5.00 GHz)")
    ax1.axhline(-10.0, color="#334155", ls=":", lw=1.0)
    ax1.plot(f_sub, S_true_db[idx_basin_med], "-o", color=C_NAVY, lw=1.9, markersize=3.2,
             markevery=6, markerfacecolor="white", markeredgewidth=1.0, label=f"优解中位样本 #{idx_basin_med+1} 真值")
    ax1.plot(f_sub, S_pred_db[idx_basin_med], "--", color=C_RED, lw=1.85, label=f"#{idx_basin_med+1} 预测 (RMSE={rmse_bmed:.2f} dB)")
    ax1.fill_between(f_sub, S_pred_db[idx_basin_med] - S_std_db[idx_basin_med],
                     S_pred_db[idx_basin_med] + S_std_db[idx_basin_med], color=C_RED, alpha=0.16)
    ax1.plot(f_sub, S_true_db[idx_all_med], "-", color=C_TEAL, lw=1.45, alpha=0.90, label=f"全库中位样本 #{idx_all_med+1} 真值")
    ax1.plot(f_sub, S_pred_db[idx_all_med], ":", color=C_AMBER, lw=1.75, label=f"#{idx_all_med+1} 预测 (RMSE={rmse_amed:.2f} dB)")

    ax1.text(0.03, 0.05,
             f"65 例 5 折逐样本谱 RMSE 分布：\n"
             f"全库中位 {sdist['median_db']:.2f} dB / P90 {sdist['p90_db']:.2f} dB\n"
             f"加点区中位 0.80 dB / ±1σ 覆盖 {sdist['pointwise_1sigma_cov_pct']:.1f}%",
             transform=ax1.transAxes, fontsize=7.9,
             bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor="#64748B", lw=0.8))
    ax1.set_xlim(2.5, 6.0); ax1.set_ylim(-27.5, 1.5)
    ax1.set_xlabel("频率 $f$ / GHz")
    ax1.set_ylabel("反射系数 $s(f)$ / dB")
    ax1.set_title("(a) PS-GPR 宽带 5 折留出预测（优解中位与全库中位样本）", fontsize=10.1, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=7.1, framealpha=0.95)

    # (b) 局部 11 点 (J<10) 高保真 LOOCV 三方对照（LF / 常数偏置 / AR1-GP），并透明披露全 12 点与在线 8 点误差
    hlo = summary["hf_loocv_cokriging"]
    yt = np.array(hlo["y_hf_true"])
    yl = np.array(hlo["y_hf_lf_pred"])
    ym = np.array(hlo["y_hf_mf_pred"])
    # 复算常数偏置 LOO 预测
    ycb = np.array([yl[i] + float(np.mean(yt[np.arange(len(yt)) != i] - yl[np.arange(len(yt)) != i])) for i in range(len(yt))])
    idx_basin = [i for i in range(len(yt)) if yt[i] < 10.0]
    labels_x = [f"#{i+1}" for i in idx_basin]
    xp = np.arange(len(idx_basin))

    lc = supp_v6["hf_loocv_complete"]
    onl = supp_v6["hf_online_forward"]

    ax2.plot(xp, yt[idx_basin], "-o", color="#0F172A", lw=2.1, markersize=5.6, label="中网格 PML_8 真实值", zorder=6)
    ax2.plot(xp, yl[idx_basin], "--s", color=C_AMBER, lw=1.55, markersize=4.5, markerfacecolor="white",
             markeredgewidth=1.15, label=f"仅 LF 预测 (11点 MAE={lc['local11_lf_only']['mae']:.2f})", zorder=4)
    ax2.plot(xp, ycb[idx_basin], ":d", color=C_TEAL, lw=1.65, markersize=4.6,
             label=f"常数偏置 LOO (MAE={lc['local11_const_bias']['mae']:.2f})", zorder=5)
    ax2.plot(xp, ym[idx_basin], "-^", color=C_RED, lw=1.85, markersize=5.3,
             label=f"AR1 残差 GP (MAE={lc['local11_mf_ar1']['mae']:.2f})", zorder=7)

    ax2.axvspan(6.6, 10.4, color="#ECFDF5", alpha=0.72, zorder=1)
    ax2.text(8.5, -2.3, "第 3–4 轮 (#9–#12)\nLOOCV 误差 $\\leq 0.43$", ha="center", va="center",
             fontsize=7.8, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor=C_TEAL, lw=0.75))

    ax2.text(0.025, 0.965,
             f"MAE 对比 (LF / 常数偏置 / AR1-GP):\n"
             f"· 局部11点($J<10$): {lc['local11_lf_only']['mae']:.2f} / {lc['local11_const_bias']['mae']:.2f} / {lc['local11_mf_ar1']['mae']:.2f}\n"
             f"· 全12点(含#4): {lc['all12_lf_only']['mae']:.2f} / {lc['all12_const_bias']['mae']:.2f} / {lc['all12_mf_ar1']['mae']:.2f}\n"
             f"· 在线8点前向: {onl['lf_only']['mae']:.2f} / {onl['const_bias']['mae']:.2f} / {onl['mf_ar1_gp']['mae']:.2f}",
             transform=ax2.transAxes, va="top", ha="left", fontsize=7.6,
             bbox=dict(boxstyle="square,pad=0.26", facecolor="white", edgecolor=C_NAVY, lw=0.85))
    ax2.set_xticks(xp)
    ax2.set_xticklabels(labels_x, fontsize=8.8)
    ax2.set_ylim(-8.6, 7.6)
    ax2.set_xlabel("中网格 PML_8 局部子集样本编号 ($J<10$，不含远端锚点 #4)")
    ax2.set_ylabel("中网格目标函数值 $J_{\\mathrm{MF}}(\\mathbf{x})$")
    ax2.set_title("(b) 中网格 PML_8 局部留一交叉验证与在线前向误差对比", fontsize=10.1, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.1, framealpha=0.96)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_surrogate_s11_validation.png"), bbox_inches="tight")
    plt.close()


def plot_fig4_ablation_convergence(summary, ab_npz, supp_v6):
    """图4：(a) 递进对照与同预算 +8 HF 收敛轨迹 + (b) 全部 6 组冻结冠军在中网格与独立精网格 PML_8 的跨保真度对比"""
    c_dpso = ab_npz["dpso_costs"]
    c_sc = ab_npz["scalar_costs"]
    c_ps = ab_npz["cs_costs"]
    c_hf_ar1 = ab_npz["mf_hf_costs"]
    c_hf_tr = np.array(supp_v6["same_budget_hf_controls"]["tr_random"]["y_hf"])
    c_hf_cb = np.array(supp_v6["same_budget_hf_controls"]["mf_const_bias"]["y_hf"])

    b_dpso = np.minimum.accumulate(c_dpso)
    b_sc = np.minimum.accumulate(c_sc)
    b_ps = np.minimum.accumulate(c_ps)
    b_ar1 = np.minimum.accumulate(c_hf_ar1)
    b_tr = np.minimum.accumulate(c_hf_tr)
    b_cb = np.minimum.accumulate(c_hf_cb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.65), gridspec_kw={"width_ratios": [1.22, 1.16]})
    style_origin_ax(ax1)
    style_origin_ax(ax2, minor_x=False)

    # (a) 收敛轨迹：区分独立 40 LF 直接 PSO 与共享 41 LHS 的代理算法，及阶段 III 三组同预算 +8 HF 对照
    ax1.axvspan(1, 41, color="#F8FAFC", alpha=0.95)
    ax1.axvspan(41, 65, color="#EFF6FF", alpha=0.65)
    ax1.axvspan(65, 78, color="#FEF2F2", alpha=0.58)
    ax1.axvline(41, color=C_NAVY, ls="--", lw=1.0, alpha=0.7)
    ax1.axvline(65, color=C_RED, ls="--", lw=1.1, alpha=0.8)

    ax1.text(21, 56.8, "阶段 I\nLHS 初始库 (1–41)", ha="center", va="top", fontsize=7.8, color="#475569", fontweight="bold")
    ax1.text(53, 56.8, "阶段 II\nLF 加点 (42–65)", ha="center", va="top", fontsize=7.8, color=C_NAVY, fontweight="bold")
    ax1.text(71.5, 56.8, "阶段 III\n同预算+8 HF", ha="center", va="top", fontsize=7.6, color=C_RED, fontweight="bold")

    ax1.plot(np.arange(1, len(b_dpso) + 1), b_dpso, "-s", color=C_AMBER, lw=1.75, markersize=3.8, markevery=5,
             markerfacecolor="white", markeredgewidth=1.1, label=f"直接 PSO (独立40 LF: {b_dpso[-1]:.2f})")
    ax1.plot(np.arange(1, len(b_sc) + 1), b_sc, "--^", color=C_TEAL, lw=1.85, markersize=4.1, markevery=5,
             label=f"Scalar-GPR (65 LF: {b_sc[-1]:.2f})")
    ax1.plot(np.arange(1, len(b_ps) + 1), b_ps, "-o", color=C_NAVY, lw=2.05, markersize=4.1, markevery=5,
             label=f"PS-GPR (65 LF: {b_ps[-1]:.2f})")

    x_hf_ax = np.arange(66, 66 + len(b_ar1))
    ax1.plot(x_hf_ax, b_tr, ":v", color="#64748B", lw=1.7, markersize=4.0, markevery=2,
             label=f"TR-Random (+12 HF: {b_tr[-1]:.2f})", zorder=5)
    ax1.plot(x_hf_ax, b_cb, "-.p", color=C_PURPLE, lw=1.8, markersize=4.2, markevery=2,
             label=f"MF-ConstBias (+12 HF: {b_cb[-1]:.2f})", zorder=6)
    ax1.plot(x_hf_ax, b_ar1, "-D", color=C_RED, lw=2.2, markersize=4.4, markevery=2,
             label=f"MF-AR1-GP (+12 HF: {b_ar1[-1]:.2f})", zorder=7)

    ax1.set_xlim(1, 78.5)
    ax1.set_ylim(-14.5, 59.5)
    ax1.set_xlabel("累计全波仿真次数 (1–65: 粗 MUR；66–77: 中网格 PML_8)")
    ax1.set_ylabel("各阶段累计最优代价 $J$ (越小越优)")
    ax1.set_title("(a) 单保真与同预算多保真 (+8 HF) 搜索收敛轨迹", fontsize=10.3, fontweight="bold", pad=8)
    ax1.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), fontsize=7.1, framealpha=0.96)

    # (b) 全部 6 组冻结冠军：中网格 PML_8 (搜索层) vs. 统一精网格 PML_8 (~284k 独立终验层)
    ch = summary["ablation_champions"]
    fin = supp_v6["unified_fine_pml8_champions"]
    m_order = [
        ("direct_pso",         "直接PSO\n(40 LF)",      ch["direct_pso"]["hf_pml8_cost"],       fin["direct_pso"]["cost"]),
        ("scalar_gpr_sapso",   "Scalar\n(65 LF)",       ch["scalar_gpr_sapso"]["hf_pml8_cost"], fin["scalar_gpr_sapso"]["cost"]),
        ("ps_gpr_sapso",       "PS-GPR\n(65 LF)",       ch["cs_gpr_sapso"]["hf_pml8_cost"],     fin["ps_gpr_sapso"]["cost"]),
        ("tr_random_12hf",     "TR随机\n(+12HF)",       supp_v6["same_budget_hf_controls"]["tr_random"]["best_mf_cost"], fin["tr_random_12hf"]["cost"]),
        ("mf_const_bias_12hf", "常数偏置\n(+12HF)",     supp_v6["same_budget_hf_controls"]["mf_const_bias"]["best_mf_cost"], fin["mf_const_bias_12hf"]["cost"]),
        ("mf_ar1_gp_12hf",     "AR1-GP\n(+12HF)",       ch["mf_cs_gpr_sapso"]["hf_pml8_cost"],  fin["mf_ar1_gp_12hf"]["cost"]),
    ]
    labels_b = [m[1] for m in m_order]
    med_vals = [m[2] for m in m_order]
    fin_vals = [m[3] for m in m_order]

    x_b = np.arange(len(m_order))
    w = 0.36
    b1 = ax2.bar(x_b - w / 2, med_vals, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.8, label="中网格 PML_8 (搜索校准层 ~188k)")
    b2 = ax2.bar(x_b + w / 2, fin_vals, width=w, color=[C_AMBER, C_TEAL, C_NAVY, "#64748B", C_PURPLE, C_RED],
                 edgecolor="#1E293B", lw=0.9, label="独立精网格 PML_8 终验 (~284k)")
    ax2.axhline(0.0, color="#0F172A", lw=1.0)
    for bar, v in zip(b1, med_vals):
        off = 0.55 if v >= 0 else -0.65
        ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=7.0, color="#334155")
    for bar, v in zip(b2, fin_vals):
        off = 0.55 if v >= 0 else -0.65
        ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=7.3, fontweight="bold", color="#0F172A")

    ax2.annotate("精网格跨层鲁棒最优\n($J_{\\mathrm{fine}}=-5.10$)", xy=(2 + w / 2, fin_vals[2] - 1.9), xytext=(1.65, -13.0),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0, connectionstyle="arc3,rad=0.10"),
                 fontsize=7.4, fontweight="bold", color=C_NAVY, ha="center",
                 bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor=C_NAVY, lw=0.75))
    ax2.annotate("中保真过拟合揭示\n(AR1 优于常数偏置 1.97)", xy=(5 + w / 2, fin_vals[5] - 1.9), xytext=(4.35, -13.0),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0, connectionstyle="arc3,rad=-0.10"),
                 fontsize=7.2, fontweight="bold", color=C_RED, ha="center",
                 bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor=C_RED, lw=0.75))

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(labels_b, fontsize=7.9)
    ax2.set_ylim(-16.0, 21.0)
    ax2.set_ylabel("冻结冠军目标函数值 $J$ (越小越优)")
    ax2.set_title("(b) 6 组冻结冠军：中网格校准层 vs. 独立精网格终验", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.4, framealpha=0.96)

    plt.tight_layout(w_pad=1.6)
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_convergence_comparison.png"), bbox_inches="tight")
    plt.close()


def plot_fig5_s11_and_impedance(ver_b, metrics_b, supp_v6, supp_npz):
    """图5：Design B 优化前后 S11（含固定 PML_8/域/判据三档纯网格加密收敛）+ 输入阻抗 / VSWR"""
    f = ver_b["freq_ghz"]
    s_init = ver_b["s11_init_db"]
    s_fine_284 = ver_b["s11_opt_db"]
    s_mc_c = supp_npz["mesh_s11_pml8_fixed_coarse"]
    s_mc_f = supp_npz["mesh_s11_pml8_fixed_fine"]
    s_mc_u = supp_npz["mesh_s11_pml8_fixed_ultra"]
    mc_fix = supp_v6["fixed_pml8_pure_mesh_refinement"]
    z_re = ver_b["zin_opt_re"]
    z_im = ver_b["zin_opt_im"]
    vswr = ver_b["vswr_opt"]
    opt_f = metrics_b["opt_fine"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.45))
    style_origin_ax(ax1)
    style_origin_ax(ax2)

    ax1.axvspan(*BAND1_RANGE, color=C_BAND1, alpha=0.70, label="n78 子段 (3.40–3.60 GHz)")
    ax1.axvspan(*BAND2_RANGE, color=C_BAND2, alpha=0.70, label="n79 子段 (4.80–5.00 GHz)")
    ax1.axhline(-10.0, color="#1E293B", ls=":", lw=1.05)
    ax1.axhline(-6.0, color="#64748B", ls=":", lw=0.85, alpha=0.85)
    ax1.text(2.55, -9.1, "$-10$ dB", fontsize=8.0, color="#1E293B")
    ax1.text(2.55, -5.1, "$-6$ dB", fontsize=7.8, color="#475569")

    ax1.plot(f, s_init, "--", color=C_SLATE, lw=1.4, label="经验初始设计 (精网格 PML_8)")
    ax1.plot(f, s_mc_c, "-.", color=C_AMBER, lw=1.55,
             label=f"固定PML_8 粗 ({mc_fix['pml8_fixed_coarse']['n_cells']/1e4:.1f}万, 5e-5)")
    ax1.plot(f, s_fine_284, "-", color=C_NAVY, lw=2.2,
             label=f"标准精网格 PML_8 ({metrics_b['opt_fine']['n_cells']/1e4:.1f}万, 5e-5)")
    ax1.plot(f, s_mc_u, ":", color=C_RED, lw=1.85,
             label=f"固定PML_8 超精 ({mc_fix['pml8_fixed_ultra']['n_cells']/1e4:.1f}万, 5e-5)")

    ax1.annotate(f"$f_1={opt_f['f1_res']:.2f}$ GHz\n({opt_f['s11_f1_dip']:.2f} dB)",
                 xy=(opt_f["f1_res"], opt_f["s11_f1_dip"]), xytext=(3.92, -22.2),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95),
                 fontsize=8.0, color=C_NAVY, fontweight="bold", ha="left",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_NAVY, lw=0.7, alpha=0.94))
    ax1.annotate(f"$f_2={opt_f['f2_res']:.2f}$ GHz\n({opt_f['s11_f2_dip']:.2f} dB)",
                 xy=(opt_f["f2_res"], opt_f["s11_f2_dip"]), xytext=(5.53, -27.5),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95),
                 fontsize=8.0, color=C_NAVY, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=C_NAVY, lw=0.7, alpha=0.95))

    ax1.set_xlim(2.5, 6.0); ax1.set_ylim(-38, 1.5)
    ax1.set_xlabel("频率 $f$ / GHz")
    ax1.set_ylabel("反射系数 $s(f)$ / dB")
    ax1.set_title("(a) Design B 优化前后 $S_{11}$ 与固定 PML_8 纯网格加密收敛", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=7.0, framealpha=0.96)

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
    ax2.set_title("(b) Design B 最优天线输入阻抗与驻波比特性 (精网格 PML_8)", fontsize=10.2, fontweight="bold", pad=8)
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
        cb.set_label("单频独立 98.5% 分位归一化 $|\\mathbf{J}|$", fontsize=8.8)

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
    ax2.plot(theta_rad, np.clip(Gh49, -25, 11), "--", color=C_RED, lw=2.05, label="Design B H 面 (法向凹陷减轻)")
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
    with open(os.path.join(DATA_DIR, "rigorous_supplements_v6.json"), "r", encoding="utf-8") as f:
        supp_v6 = json.load(f)

    df_lf = pd.read_csv(os.path.join(DATA_DIR, "design_b_mf_dataset.csv"))
    ab_npz = np.load(os.path.join(DATA_DIR, "ablation_all_results.npz"))
    supp_npz = np.load(os.path.join(DATA_DIR, "rigorous_supplements_v6.npz"))
    ver_b = np.load(os.path.join(DATA_DIR, "design_b_verification.npz"))
    ver_a = np.load(os.path.join(DESIGN_A_DIR, "final_fdtd_verification.npz"))

    export_origin_csvs(summary, ab_npz, ver_b, ver_a)
    # 同步导出 V6 补充精网格终验与固定 PML_8 网格加密 CSV
    pd.DataFrame([
        {"Method": k, **{m: v for m, v in d.items() if not isinstance(v, list)}}
        for k, d in supp_v6["unified_fine_pml8_champions"].items()
    ]).to_csv(os.path.join(ORIGIN_DIR, "fig4b_unified_fine_pml8_champions.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "Freq_GHz": supp_npz["freq_ghz"],
        "FixedPML8_Coarse_215k_dB": supp_npz["mesh_s11_pml8_fixed_coarse"],
        "FixedPML8_Fine_348k_dB": supp_npz["mesh_s11_pml8_fixed_fine"],
        "FixedPML8_Ultra_497k_dB": supp_npz["mesh_s11_pml8_fixed_ultra"],
    }).to_csv(os.path.join(ORIGIN_DIR, "fig5a_fixed_pml8_mesh_refinement.csv"), index=False, encoding="utf-8-sig")

    plot_fig1_geometry(ver_b["x_opt"], ver_a["x_opt"])
    plot_fig2_cv_and_sensitivity(summary, df_lf, supp_v6)
    plot_fig3_spectral_and_cokriging(ab_npz, summary, supp_v6)
    plot_fig4_ablation_convergence(summary, ab_npz, supp_v6)
    plot_fig5_s11_and_impedance(ver_b, metrics_b, supp_v6, supp_npz)
    plot_fig6_surface_currents(ver_b, ver_b["x_opt"])
    plot_fig7_design_ab_patterns(ver_b, ver_a, metrics_b)
    print("All 7 V6 OriginPro/IEEE-grade figures (400 DPI) + Origin CSV exports generated cleanly!")


if __name__ == "__main__":
    main()
