"""
5G-A 双频（n78: 3.40–3.60 GHz / n79: 4.80–5.00 GHz）微带开槽贴片天线
全波电磁仿真（openEMS v0.37.0 FDTD）与多保真度复数频谱代理辅助优化配置（Design A & Design B）
"""
import os
import numpy as np

# 项目路径配置（完全相对化，支持任意目录及 GitHub 克隆后直接运行）
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
PAPER_DIR = os.path.join(PROJECT_ROOT, "paper")

# openEMS 纯 ASCII 运行路径（避免 C++/HDF5 在中文路径下出错；可通过环境变量自定义）
_DEFAULT_SCRATCH = r"C:\Users\mjuni\.gemini\antigravity\brain\1e6be0e3-69cc-4043-aa70-53b15a770a4d\scratch"
SCRATCH_ROOT = os.environ.get(
    "OPENEMS_SCRATCH_DIR",
    _DEFAULT_SCRATCH if os.path.isdir(_DEFAULT_SCRATCH) else os.path.join(os.path.expanduser("~"), "openems_work"),
)
OPENEMS_ROOT = os.environ.get("OPENEMS_ROOT", os.path.join(SCRATCH_ROOT, "openEMS"))
SIM_WORK_ROOT = os.path.join(SCRATCH_ROOT, "openems_runs")

# 介质基板参数：Rogers RT/duroid 5880 (工业标准高频低损耗板材，Design A 与 Design B 严格同基板对比)
SUBSTRATE_NAME = "Rogers RT/duroid 5880"
EPS_R = 2.2
TAN_D = 0.0009
SUB_H = 3.175        # 基板厚度 (mm), 标准 125 mil
GND_L = 72.0         # 接地板/基板长度 X 方向 (mm)
GND_W = 72.0         # 接地板/基板宽度 Y 方向 (mm)
FEED_R = 50.0        # 馈电端口特征阻抗 (Ohm)

# 目标频段（5G-A Sub-6 GHz 双主力频段）
F_MIN_GHZ = 2.5
F_MAX_GHZ = 6.0
F_EVAL_GHZ = np.linspace(2.5, 6.0, 351)   # 步进 10 MHz

BAND1_RANGE = (3.40, 3.60)   # 5G n78 核心频段 (GHz)
BAND1_CENTER = 3.50          # GHz
BAND2_RANGE = (4.80, 5.00)   # 5G n79 核心频段 (GHz)
BAND2_CENTER = 4.90          # GHz

# ===================== Design A (6维无方向图约束基线) =====================
VAR_NAMES_6D = ["Lp", "Wp", "Ls", "Ws", "Wt", "xf"]
BOUNDS_LOW_6D  = np.array([22.5, 38.0, 12.5, 1.2,  6.5, -12.0], dtype=float)
BOUNDS_HIGH_6D = np.array([31.0, 56.0, 24.5, 6.0, 18.0,  -2.0], dtype=float)
INITIAL_DESIGN_6D = np.array([26.0, 42.0, 16.0, 2.5, 10.0, -5.0], dtype=float)

# ===================== Design B (7维法向双模窄中心臂回缩 E-Notch 构型) =====================
# x = [Lp, Wp, Ls, Ws, Wt, Ln, xf]
# 物理机理：
#   - 约束 Wp <= 38.5 mm (< 0.90 * lambda_g@4.9GHz) 彻底抑制横向反相 TM02 分裂波束模
#   - 引入窄中心臂 (Wt in [5.5, 11.5] mm) 与回缩长度 Ln (CenterArmNotchLength in [5.0, 9.5] mm)，
#     提升 4.90 GHz 中心臂特征阻抗并独立激励纯法向 TM10 高频主瓣
#   - 两侧外臂长度 Lp 结合中等深度宽槽 (Ls in [10.0, 15.5], Ws in [2.5, 5.5]) 协同激励 3.50 GHz 纯法向 TM10 模
VAR_NAMES = ["Lp", "Wp", "Ls", "Ws", "Wt", "Ln", "xf"]
VAR_LABELS_CN = [
    "贴片总长 Lp (mm)",
    "贴片总宽 Wp (mm)",
    "E形槽长 Ls (mm)",
    "E形槽宽 Ws (mm)",
    "中心臂宽 Wt (mm)",
    "中心臂回缩 Ln (mm)",
    "馈电偏移 xf (mm)",
]
BOUNDS_LOW  = np.array([23.5, 31.0, 10.0, 2.5,  5.5,  5.0, -6.5], dtype=float)
BOUNDS_HIGH = np.array([27.5, 38.5, 15.5, 5.5, 11.5,  9.5, -1.5], dtype=float)
# 经验初始设计（按半波长初算的未优化 7D 初始构型，用于量化优化前后的性能跃升）
INITIAL_DESIGN = np.array([26.8, 36.5, 14.8, 3.0, 10.0, 5.6, -5.8], dtype=float)


def repair_design(x: np.ndarray) -> np.ndarray:
    """将 6D 或 7D 设计向量投影到严格合法的几何可行域内。"""
    arr = np.asarray(x, dtype=float).copy()
    if len(arr) == 6:
        arr = np.clip(arr, BOUNDS_LOW_6D, BOUNDS_HIGH_6D)
        Lp, Wp, Ls, Ws, Wt, xf = arr
        Ls = min(Ls, Lp - 3.5)
        max_inner = Wp - 5.0
        if Wt + 2.0 * Ws > max_inner:
            scale = max_inner / (Wt + 2.0 * Ws)
            Wt = max(Wt * scale, BOUNDS_LOW_6D[4])
            Ws = max(Ws * scale, BOUNDS_LOW_6D[3])
        xf = np.clip(xf, -Lp / 2.0 + 2.0, Lp / 2.0 - 2.0)
        return np.array([Lp, Wp, Ls, Ws, Wt, xf], dtype=float)

    arr = np.clip(arr, BOUNDS_LOW, BOUNDS_HIGH)
    Lp, Wp, Ls, Ws, Wt, Ln, xf = arr
    # 1. 槽长小于贴片总长至少 3.5 mm，保证后端完整连接区
    Ls = min(Ls, Lp - 3.5)
    # 2. 中心臂回缩量 Ln 严格小于槽长 Ls 至少 1.8 mm，且中心臂有效总长 Lp - Ln >= 13.0 mm
    Ln = min(Ln, Ls - 1.8, Lp - 13.0)
    Ln = max(Ln, BOUNDS_LOW[5])
    # 3. 两侧外臂各保留至少 2.5 mm 宽度：Wt + 2*Ws <= Wp - 5.0
    max_inner = Wp - 5.0
    if Wt + 2.0 * Ws > max_inner:
        scale = max_inner / (Wt + 2.0 * Ws)
        Wt = max(Wt * scale, BOUNDS_LOW[4])
        Ws = max(Ws * scale, BOUNDS_LOW[3])
        if Wt + 2.0 * Ws > max_inner:
            Wt = max(BOUNDS_LOW[4], max_inner - 2.0 * Ws)
    # 4. 同轴馈电点必须严格位于中心臂金属内部，距左沿 (-Lp/2) 与中心臂回缩右沿 (Lp/2 - Ln) 均 >= 1.8 mm
    xf_lo = -Lp / 2.0 + 1.8
    xf_hi = Lp / 2.0 - Ln - 1.8
    if xf_hi < xf_lo:
        xf = 0.5 * (xf_lo + xf_hi)
    else:
        xf = float(np.clip(xf, xf_lo, xf_hi))
    return np.array([Lp, Wp, Ls, Ws, Wt, Ln, xf], dtype=float)


def compute_cost_from_s11_vec(freq_ghz: np.ndarray, s11_db_batch: np.ndarray) -> np.ndarray:
    """向量化计算一批 S11(dB) 曲线的双频复合目标函数值 J(x)，供复数频谱代理与 PSO 高速调用。"""
    s_arr = np.atleast_2d(s11_db_batch)
    m1 = (freq_ghz >= BAND1_RANGE[0]) & (freq_ghz <= BAND1_RANGE[1])
    m2 = (freq_ghz >= BAND2_RANGE[0]) & (freq_ghz <= BAND2_RANGE[1])
    i1c = int(np.argmin(np.abs(freq_ghz - BAND1_CENTER)))
    i2c = int(np.argmin(np.abs(freq_ghz - BAND2_CENTER)))

    s1_max = np.max(s_arr[:, m1], axis=1)
    s2_max = np.max(s_arr[:, m2], axis=1)
    s1_c = s_arr[:, i1c]
    s2_c = s_arr[:, i2c]

    b1_w = np.maximum(s1_max, -20.0)
    b2_w = np.maximum(s2_max, -20.0)
    b1_c = np.maximum(s1_c, -28.0)
    b2_c = np.maximum(s2_c, -28.0)

    pen1 = np.maximum(0.0, s1_max + 10.0) * 1.8
    pen2 = np.maximum(0.0, s2_max + 10.0) * 1.8
    # 兼顾双频中心点达到 -15 dB 以上的柔和引导，避免某一频段浅谐振停滞
    c_pen1 = np.maximum(0.0, s1_c + 12.0) * 0.6
    c_pen2 = np.maximum(0.0, s2_c + 12.0) * 0.6

    cost = 0.35 * (b1_w + b2_w) + 0.15 * (b1_c + b2_c) + pen1 + pen2 + c_pen1 + c_pen2
    return cost


def compute_objective(freq_ghz: np.ndarray, s11_db: np.ndarray, broadside_metrics: dict = None) -> dict:
    """计算 5G-A 双频（n78/n79）复合目标函数及全部带宽/谐振指标。"""
    m1 = (freq_ghz >= BAND1_RANGE[0]) & (freq_ghz <= BAND1_RANGE[1])
    m2 = (freq_ghz >= BAND2_RANGE[0]) & (freq_ghz <= BAND2_RANGE[1])
    i1c = int(np.argmin(np.abs(freq_ghz - BAND1_CENTER)))
    i2c = int(np.argmin(np.abs(freq_ghz - BAND2_CENTER)))

    s11_b1_max = float(np.max(s11_db[m1]))
    s11_b1_min = float(np.min(s11_db[m1]))
    s11_b1_c   = float(s11_db[i1c])
    f1_res     = float(freq_ghz[m1][np.argmin(s11_db[m1])])

    s11_b2_max = float(np.max(s11_db[m2]))
    s11_b2_min = float(np.min(s11_db[m2]))
    s11_b2_c   = float(s11_db[i2c])
    f2_res     = float(freq_ghz[m2][np.argmin(s11_db[m2])])

    def calc_bw(f_arr, s_arr, f_center, thresh=-10.0):
        near = np.where((f_arr >= f_center - 0.45) & (f_arr <= f_center + 0.45))[0]
        if len(near) == 0:
            return 0.0, 0.0, 0.0
        best_i = near[int(np.argmin(s_arr[near]))]
        if s_arr[best_i] > thresh:
            return 0.0, float(f_arr[best_i]), float(f_arr[best_i])
        l_i = r_i = best_i
        while l_i > 0 and s_arr[l_i - 1] <= thresh:
            l_i -= 1
        while r_i < len(f_arr) - 1 and s_arr[r_i + 1] <= thresh:
            r_i += 1
        return float(f_arr[r_i] - f_arr[l_i]), float(f_arr[l_i]), float(f_arr[r_i])

    bw1, bw1_l, bw1_h = calc_bw(freq_ghz, s11_db, BAND1_CENTER, -10.0)
    bw2, bw2_l, bw2_h = calc_bw(freq_ghz, s11_db, BAND2_CENTER, -10.0)
    bw1_6, bw1_6l, bw1_6h = calc_bw(freq_ghz, s11_db, BAND1_CENTER, -6.0)
    bw2_6, bw2_6l, bw2_6h = calc_bw(freq_ghz, s11_db, BAND2_CENTER, -6.0)

    cost = float(compute_cost_from_s11_vec(freq_ghz, s11_db)[0])
    # 若提供了零额外耗时法向电场探针指标且法向辐射出现严重凹陷（<-21 dB 对应反相分裂波束），施加模式纯度惩罚
    bs_pen = 0.0
    if broadside_metrics is not None:
        e_35 = broadside_metrics.get("ex_bs_3p5_db", -15.0)
        e_49 = broadside_metrics.get("ex_bs_4p9_db", -15.0)
        # 正常法向主瓣时归一化 |Ex/U_inc| 约 -12 ~ -19 dB；若发生反相凹陷 (D0 < 0 dBi) 会跌破 -22 dB
        if e_49 < -21.5:
            bs_pen += (-21.5 - e_49) * 1.2
        if e_35 < -21.5:
            bs_pen += (-21.5 - e_35) * 1.2

    return {
        "cost": float(cost + bs_pen),
        "cost_s11_only": float(cost),
        "bs_penalty": float(bs_pen),
        "s11_b1_max": s11_b1_max,
        "s11_b1_min": s11_b1_min,
        "s11_b1_c": s11_b1_c,
        "f1_res": f1_res,
        "bw1_ghz": bw1,
        "bw1_range": (bw1_l, bw1_h),
        "bw1_6db_ghz": bw1_6,
        "bw1_6db_range": (bw1_6l, bw1_6h),
        "s11_b2_max": s11_b2_max,
        "s11_b2_min": s11_b2_min,
        "s11_b2_c": s11_b2_c,
        "f2_res": f2_res,
        "bw2_ghz": bw2,
        "bw2_range": (bw2_l, bw2_h),
        "bw2_6db_ghz": bw2_6,
        "bw2_6db_range": (bw2_6l, bw2_6h),
    }
