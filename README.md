# 基于多保真度功率反射谱代理的 5G-A 双频开槽微带天线智能综合

> **Multi-Fidelity Power-Reflectance Surrogate-Assisted Synthesis of a Compact Dual-Band Slotted Microstrip Patch Antenna for 5G-Advanced Sub-6 GHz Applications (`MF-PS-GPR-SA-PSO` + `openEMS` 3D FDTD)**

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![openEMS](https://img.shields.io/badge/openEMS-v0.37.0%203D%20FDTD-0E7C7B.svg)](https://openems.de/)
[![Target Bands](https://img.shields.io/badge/5G--A%20Sub--6%20GHz-n78%20(3.5G)%20%2F%20n79%20(4.9G)-C0392B.svg)](#二核心实验与消融成果key-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**开源仓库**：`https://github.com/mjunic/5g-dualband-antenna-sapso-openems`

---

## 一、项目亮点（Highlights）

本项目搭建了一套**完全基于开源生态**的频偏鲁棒多保真度三维全波电磁仿真与物理感知代理优化闭环平台，面向 **5G-A Sub-6 GHz 双核心子频段（n78：3.40–3.60 GHz；n79：4.80–5.00 GHz）**，在同款 `Rogers RT/duroid 5880` 基板（$\varepsilon_r=2.2, \tan\delta=0.0009, h=3.175\text{ mm}$）上系统完成了 **7 维中心臂回缩 E-Notch 紧凑微带天线（Design B）** 与 **6 维无约束 E 形贴片（Design A）** 的自动化综合、多保真受控对照、独立盲测超精网格验证与电磁机理解析：

- **无数值抖动 Yee 网格对齐引擎**：定位并修复 `CSXCAD` 10 nm 浮点舍入引发的边缘 Yee 单元随机丢弃问题（顶点精确吸附 + `1 μm` 微米级外扩容差，将 0.005 mm 步进三点邻域目标极差由 `20.55` 压降至 `0.15`，降幅 **137 倍**），并内置零额外开销 `+z` 近场法向电场探针（`broadside_ex`）；
- **统一口径 6 种频谱表征公平消融（含线性幅值 $|\Gamma|$）**：在严格统一纯匹配代价 $J_S$ 与相同建模预算（12 阶 PCA 保留 **99.27%** 解释方差、32 次蒙特卡洛抽样、相同 ARD Matérn-5/2 超参）下，功率反射谱 $|\Gamma|^2$（$R^2=0.8335$，加点区 MAE `2.60` 较标量 `4.10` 降 **36.6%**）与线性幅值 $|\Gamma|$（$R^2=0.8365$，加点区 MAE `2.39`）均全面超越对数谱（`0.7984`）与复数谱（`0.8209`），双通道融合基跃升至 **$R^2 = 0.8689$**（全目标 $J$ 为 `0.8597`）；
- **精网格 `PML_8` 频偏鲁棒多保真闭环与独立盲测超精验证**：将阶段 III 校准层直接升格至 ~28 万单元精网格 `PML_8` 并引入极小极大频偏鲁棒目标 $J_{\mathrm{rob}} = 0.5\,J + 0.5\max(J_{+30\text{MHz}}, J_{-20\text{MHz}})$，**AR1 残差 GP 在全部三项误差维度上全面胜出**（全 12 点 LOOCV MAE `3.66/2.37 → 1.83`、局部 11 点 `3.46/2.36 → 0.99`、无泄漏在线 8 点前向 `3.13/2.85 → 1.68`）；在完全未参与搜索的 **~42 万单元独立盲测超精 `PML_8` 网格** 上，所提 `MF-AR1-GP`（`J_nom = −0.40`，两段最差 `−6.55 / −7.61 dB`）严格守住 `−6 dB` 门限并显著击败单保真 `PS-GPR (+1.30)`、`Scalar-GPR (+1.64)`、`MF-ConstBias (+2.69)` 与同预算 `65 LF` 直接 PSO（n78 未达 `−6 dB`）；
- **完整电磁物理机理与可复现资产**：涵盖 4 档固定 `PML_8` 纯网格加密收敛（22.8 万 → 27.9 万 → 31.0 万 → 41.8 万，频偏 `≤0.86% / ≤0.61%`）、$L_n=0$ 单因素解耦、三联表面电流机理对比（Design B @ 3.5 GHz vs. Design A/B @ 4.9 GHz）、统一 `2°` 2D/3D NF2FF 与 Ludwig-3 交叉极化审计、7 幅全通栏 400 DPI 出版级插图、OriginPro CSV 与几何等价 MATLAB 参考脚本。

```mermaid
flowchart LR
    A["阶段 I：共享 LHS 初始采样<br/>(41 组 LF MUR 3D FDTD)"] --> B["阶段 II：PS-GPR 功率谱代理<br/>12阶PCA(99.27%) + ARD GPR<br/>12轮×2 LCB 并行寻优 (65 LF)"]
    B --> C["阶段 III：精网格频偏鲁棒多保真<br/>Kennedy-O'Hagan AR1-GP + J_rob<br/>收缩信赖域 (4锚+8精网格 Fine PML_8)"]
    C --> D["独立盲测超精 (41.8万) 与<br/>4档固定 PML_8 纯网格加密收敛"]
    D --> E["2° NF2FF 2D/3D + 交叉极化 +<br/>三联表面电流 + L_n=0 单因素解耦"]
```

---

## 二、核心实验与消融成果（Key Results）

### 1. 同预算 6 组优化对照：精网格 `PML_8` (~28 万) vs. 独立盲测超精网格 `PML_8` (~42 万)

| 优化算法 | 全波计算预算 | 粗 `MUR` $J$ | 精网格 $J_{\mathrm{nom}} / J_{\mathrm{rob}}$ | **盲测超精 $J_{\mathrm{nom}}$** | 盲测 n78 中心/最差 (dB) | 盲测 n79 中心/最差 (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 直接 PSO（同预算无代理） | 独立 65 LF | `−7.35` | `+0.23 / +2.98` | `−0.91*` | `−19.48 / −5.64`（未达 `−6`） | `−18.73 / −8.86` |
| `Scalar-GPR-SA-PSO` | 共享 41 + 24 LF | `−6.69` | `−2.42 / +0.43` | `+1.64` | `−25.30 / −7.07` | `−11.82 / −6.38` |
| `PS-GPR-SA-PSO` | 共享 41 + 24 LF | **`−8.06`** | `−4.97 / −0.86` | `+1.30` | `−20.86 / −6.56` | `−15.86 / −7.01` |
| `TR-Random`（同预算对照） | 65 LF + 4 锚 + 8 Fine | —（沿用 65 LF） | `−4.95 / −1.71` | `−3.07` | `−24.19 / −6.88` | `−20.55 / −8.17` |
| `MF-ConstBias`（同预算对照） | 65 LF + 4 锚 + 8 Fine | —（沿用 65 LF） | `−6.61 / −1.92` | `+2.69`（精网格过拟合） | `−20.59 / −6.38` | `−14.38 / −6.67` |
| **`MF-AR1-GP`（Design B）** | **65 LF + 4 锚 + 8 Fine** | —（沿用 65 LF） | **`−4.82 / −1.42`** | **`−0.40`（双段守住 `−6 dB`）** | **`−21.13 / −6.55`** | **`−18.65 / −7.61`** |

> **统一纯匹配 $J_S$（12 模态 / 32 MC）6 种表征 5 折 CV**：`对数谱 (0.7984) < 复数谱 (0.8209) < 功率谱 |Γ|² (0.8335) ≈ 线性幅值 |Γ| (0.8365) < 标量 (0.8470) < 双通道融合基 (0.8689, RMSE 6.52, MAE 4.91)`。  
> **精网格 `PML_8` 频偏鲁棒目标 $J_{\mathrm{rob}}$ 误差审计（LF / 常数偏置 / AR1-GP）**：全 12 点 LOOCV MAE `3.66 / 2.37 / 1.83`；局部 11 点 LOOCV MAE `3.46 / 2.36 / 0.99`；无泄漏在线 8 点前向 MAE `3.13 / 2.85 / 1.68`。  
> **7 维 ARD 模型权重排序**：中心臂回缩量 $L_n$（**26.6%**）> 槽长 $L_s$（**19.0%**）> 馈电偏移 $x_f$（**14.2%**）> 贴片宽 $W_p$（**13.8%**）> 贴片长 $L_p$（**13.1%**）> 中心臂宽 $W_t$（**7.7%**）> 槽宽 $W_s$（**5.7%**）。

### 2. Design B 最优尺寸、同基板 Design A 对比及 4 档固定 `PML_8` 网格加密

- **Design B 最优 7 维尺寸 (mm)**：$L_p=25.34, W_p=38.13, L_s=13.15, W_s=3.39, W_t=5.96, L_n=8.21, x_f=-6.50$

| 性能指标 | Design A（6D 无约束，40.5 万 `PML_8`） | **Design B（27.9 万权威精 `PML_8`）** | Design B（41.8 万超精 `PML_8`） |
| :--- | :---: | :---: | :---: |
| **贴片外接矩形面积（$L_p\times W_p$）** | `25.28 × 46.84 mm²` (`1184.0 mm²`) | **`25.34 × 38.13 mm²` (`966.4 mm²`, −18.4%)** | 同左 |
| **5G n78 子段 (3.40–3.60 GHz) 谷点/中心/最差** | `3.53 / −14.45 / −6.28 dB` | **`3.49 / −21.14 / −7.24 dB`** | `3.51 / −21.13 / −6.55 dB` |
| **5G n78 −10 / −6 dB 带宽** | `140 / 270 MHz` | **`130 / 240 MHz` (`3.38–3.62 GHz`)** | `130 / 240 MHz` |
| **5G n79 子段 (4.80–5.00 GHz) 谷点/中心/最差** | `4.92 / −24.63 / −9.86 dB` | **`4.90 / −26.48 / −8.43 dB`** | `4.93 / −18.65 / −7.61 dB` |
| **5G n79 −10 / −6 dB 带宽** | `230 / 430 MHz` | **`170 / 300 MHz` (`4.74–5.04 GHz`)** | `170 / 300 MHz` |
| **3.50 GHz 2D/3D 峰值与法向增益** | `8.43 / +8.43 dBi` (`TotEff 95.1%`) | **`8.18 (3D 8.18) / +8.17 dBi` (`FBR 24.0 dB, TotEff 97.0%`)** | — |
| **4.90 GHz 2D/3D 峰值与法向增益** | `7.50 / −8.94 dBi`（H 面深凹陷 16.4 dB） | **`6.71 (3D 6.88) / +0.53 dBi`（法向提升 +9.47 dB，H 凹陷 6.2 dB）** | — |
| **未裁剪辐射效率 $P_{\mathrm{rad}}/P_{\mathrm{acc}}$ (3.5/4.9)** | `98.7% / 98.6%` | **`97.7% / 98.0%`**（理想 PEC 模型预测） | — |

> **$L_n=0$ 单因素解耦**：保持 Design B 其余 6 维不变仅置 $L_n=0$ 时，4.90 GHz 法向增益升至 `−1.16 dBi`（缩窄宽度单独贡献 `+7.78 dB`）但高频谐振跳至 `5.60 GHz` 致 4.90 GHz 失配（`−1.26 dB`）；引入 $L_n=8.21\text{ mm}$ 既恢复 `−26.48 dB` 深匹配又额外提供 `+1.69 dB` 法向增益抬升（合计 **`+9.47 dB`**）。

---

## 三、论文配图精选（全通栏 400 DPI 出版级图表）

| 精网格多保真轨迹与盲测超精对比（图 4） | 四档固定 `PML_8` 纯网格加密收敛（图 5） |
| :---: | :---: |
| ![图4](figures/fig4_convergence_comparison.png) | ![图5](figures/fig5_s11_vswr_convergence.png) |
| **Design B/A 三联表面电流机理对比（图 6）** | **Design A/B 2D 交叉极化与 3D 远场（图 7）** |
| ![图6](figures/fig6_surface_current_modes.png) | ![图7](figures/fig7_radiation_patterns.png) |

---

## 四、目录结构（Directory Structure）

```text
.
├── README.md                                                        # 项目说明文档
├── LICENSE                                                          # MIT 开源协议
├── requirements.txt                                                 # Python 依赖清单
├── figures/                                                         # 7 幅全通栏 400 DPI 高清插图
│   ├── fig1_antenna_geometry.png
│   ├── fig2_cv_and_sensitivity.png
│   ├── fig3_surrogate_s11_validation.png
│   ├── fig4_convergence_comparison.png
│   ├── fig5_s11_vswr_convergence.png
│   ├── fig6_surface_current_modes.png
│   └── fig7_radiation_patterns.png
├── code/                                                            # 全部可复现仿真、优化与绘图源码
│   ├── config.py                                                    # 基板、7D 几何约束、法向探针约束与向量化目标函数
│   ├── openems_driver.py                                            # Yee 对齐 1 μm 容差无抖动 openEMS FDTD 与 NF2FF 驱动
│   ├── surrogate_models.py                                          # ScalarGPR / PS-GPR / MF-PS-GPR (AR1 Co-Kriging)
│   ├── run_mf_ablation.py                                           # 阶段 I/II 65 LF 主消融、5 折 CV 与 ARD 权重脚本
│   ├── run_rigorous_supplements.py                                  # 中网格补充审计、在线前向误差与中位谱统计脚本
│   ├── run_v7_robust_mf_closedloop.py                               # 6 表征 CV、同预算 65 LF Direct PSO、Fine PML_8 频偏鲁棒多保真闭环、42万盲测超精验证、4档纯网格加密、2°交叉极化与 L_n=0 解耦主脚本
│   ├── postprocess_and_verify.py                                    # 精细终验、3D NF2FF 与 HDF5 表面电流提取脚本
│   ├── plot_figures.py                                              # 7 幅全通栏 400 DPI 插图与 OriginPro CSV 一键生成器
│   └── verify_matlab_mom_reference.m                                # 几何等价 MATLAB patchMicrostripEnotch 参考脚本
└── data/                                                            # 全部真实全波仿真数据集
    ├── v7_closedloop_results.json / v7_closedloop_results.npz       # 完整精网格频偏鲁棒多保真闭环、6表征CV、42万盲测、4档网格、交叉极化与L_n=0解耦权威数据集
    ├── ablation_summary_v5.json / ablation_all_results.npz          # 阶段 I/II 65 LF 样本库、5 折 CV 与 ARD 权重汇总
    ├── rigorous_supplements_v6.json / rigorous_supplements_v6.npz   # 中网格对照、谱 RMSE 分位分布与历史跨网格审计归档
    ├── design_b_mf_dataset.csv / design_b_hf_dataset.csv            # 65 LF + HF 全波明细表
    ├── design_b_verification.npz / design_b_metrics.json            # 历史 Design B 验证归档
    ├── design_a_unconstrained/                                      # 同基板 6D 无约束 Design A 完整基线归档
    └── origin_export/                                               # 全部 OriginPro 可直接拖入复绘的干净 CSV 数据表
```

---

## 五、快速复现指南（Quick Start）

```bash
# 1) 安装依赖
pip install -r requirements.txt

# 2) 配置 openEMS v0.37.0 纯 ASCII 路径（仅重跑全波仿真时需要）
# PowerShell: $env:OPENEMS_ROOT = "C:\openEMS"

# 3) 运行阶段 I/II 65 LF 代理优化基线
python code/run_mf_ablation.py

# 4) 运行精网格 PML_8 频偏鲁棒多保真闭环、42万盲测超精验证、4档纯网格加密、交叉极化与 L_n=0 解耦（约 25 分钟）
python code/run_v7_robust_mf_closedloop.py

# 5) 基于已保存的真实仿真数据直接重绘 7 幅全通栏 400 DPI 插图与 OriginPro CSV（无需 openEMS，约 12 秒）
python code/plot_figures.py
```

---

## 六、开源许可协议

本项目全部代码与多保真仿真数据集基于 [MIT License](LICENSE) 开源发布。
