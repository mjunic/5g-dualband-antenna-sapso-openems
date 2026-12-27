# 基于多保真度功率反射谱代理的 5G-A 双频开槽微带天线智能综合

> **Multi-Fidelity Power-Reflectance Surrogate-Assisted Synthesis of a Compact Dual-Band Slotted Microstrip Patch Antenna for 5G-Advanced Sub-6 GHz Applications (`MF-PS-GPR-SA-PSO` + `openEMS` 3D FDTD)**

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![openEMS](https://img.shields.io/badge/openEMS-v0.37.0%203D%20FDTD-0E7C7B.svg)](https://openems.de/)
[![Target Bands](https://img.shields.io/badge/5G--A%20Sub--6%20GHz-n78%20(3.5G)%20%2F%20n79%20(4.9G)-C0392B.svg)](#二核心实验与消融成果key-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**开源仓库**：`https://github.com/mjunic/5g-dualband-antenna-sapso-openems`

---

## 一、项目亮点（Highlights）

本项目搭建了一套**完全基于开源生态**的多保真度三维全波电磁仿真与物理感知代理优化闭环平台，面向 **5G-A Sub-6 GHz 双主力频段（n78：3.40–3.60 GHz；n79：4.80–5.00 GHz）**，在同款 `Rogers RT/duroid 5880` 基板（$\varepsilon_r=2.2, \tan\delta=0.0009, h=3.175\text{ mm}$）上系统完成了 **7 维中心臂回缩 E-Notch 紧凑微带天线（Design B）** 与 **6 维无约束 E 形贴片（Design A）** 的自动化综合、四组递进受控消融与全波电磁机理解析：

- **无数值抖动 Yee 网格对齐引擎**：排查并修复 `CSXCAD` 10 nm 浮点舍入引发的边缘 Yee 单元随机丢弃问题（通过顶点精确吸附与 `1 μm` 微米级外扩容差，将 0.005 mm 步进三点邻域目标极差由 `20.55` 压降至 `0.15`，降幅 **137 倍**），并内置零额外开销 `+z` 近场法向电场探针（`broadside_ex`）；
- **统一口径功率反射谱代理（`PS-GPR`）与 5 种表征公平消融**：在严格统一纯匹配代价 $J_S$ 与相同建模预算（12 阶 PCA 保留 **99.27%** 中心化解释方差、32 次蒙特卡洛抽样与相同核超参）下，`PS-GPR`（$R^2=0.8335$，加点区 MAE `2.60` 较标量 `4.10` 降 **36.6%**）优于对数谱（`0.7984`）与复数谱（`0.8209`），双通道融合基跃升至 **$R^2 = 0.8689$**（全目标 $J$ 为 `0.8597`）；
- **两保真度 AR1 残差 GP 校准与完整跨网格审计**：复用 65 组低保真 `MUR` 样本并仅追加 4 个同址锚点 + 8 次中网格 `PML_8` 收缩信赖域仿真，严格无未来信息泄漏的 8 点在线前向预测 MAE 由 `1.52`（仅 LF）与 `1.81`（常数偏置）降至 **`1.01`**，局部 11 点（$J<10$）留一 MAE 降低 **32.6%**（`2.13 → 1.43`，全 12 点含远端锚点 `#4` 为 `2.00 → 2.17`）；进一步通过同预算 `+8 HF` 双对照及 6 组冻结冠军统一精网格 `PML_8`（约 28.4 万单元）独立终验，客观揭示中保真过拟合效应与跨网格鲁棒边界；
- **完整可复现产出**：包含全部 Python–openEMS 联调源码、四组与同预算 `+8 HF` 补充消融完整数据集、固定 `PML_8` 纯网格加密收敛数据、Design A / Design B 同基板验证数据、7 幅 400 DPI OriginPro/HFSS 级插图、OriginPro 可直接导入 CSV 数据表以及几何等价 MATLAB Antenna Toolbox 参考脚本。

```mermaid
flowchart LR
    A["阶段 I：共享 LHS 初始采样<br/>(41 组 LF MUR 3D FDTD)"] --> B["阶段 II：PS-GPR 功率谱代理<br/>12阶PCA(99.27%) + ARD GPR<br/>12轮×2 LCB 并行寻优 (65 LF)"]
    B --> C["阶段 III：嵌套 MF-PS-GPR<br/>Kennedy-O'Hagan AR1 Co-Kriging<br/>+ 收缩信赖域 (仅+12 HF PML_8)"]
    C --> D["三层级 FDTD 网格收敛验证<br/>(6.5万 MUR → 18.8万 → 28.4万 PML_8)"]
    D --> E["NF2FF 2D/3D 远场方向图 +<br/>表面电流机理 + Design A/B 对比"]
```

---

## 二、核心实验与消融成果（Key Results）

### 1. 6 组优化对照：搜索层中网格 `PML_8` vs. 统一独立精网格 `PML_8`（约 28.4 万单元）终验

| 优化算法 | 全波计算预算 | 粗 `MUR` $J$ | 搜索层中 `PML_8` $J$ | **独立精 `PML_8` $J$** | 精 n78 中心/最差 (dB) | 精 n79 中心/最差 (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 直接 PSO（独立无代理） | 独立 40 LF | `+13.43` | `+15.76` | `+16.60` | `-2.29 / -1.48`（失配） | `-21.11 / -8.62` |
| `Scalar-GPR-SA-PSO` | 共享 41 + 24 LF | `-6.69` | `-2.35` | `-2.43` | `-23.89 / -7.29` | `-16.11 / -7.79` |
| **`PS-GPR-SA-PSO`** | **共享 41 + 24 LF** | **`-8.06`** | `-3.74` | **`-5.10`（跨层最稳健）** | **`-20.39 / -7.17`** | **`-25.66 / -8.73`** |
| `TR-Random`（同预算对照） | 65 LF + 4 锚 + 8 HF | —（沿用 65 LF） | `-6.10` | `-3.81` | `-19.97 / -6.65` | `-27.42 / -8.56` |
| `MF-ConstBias`（同预算对照） | 65 LF + 4 锚 + 8 HF | —（沿用 65 LF） | **`-7.28`** | `+1.48`（中网格过拟合） | `-25.01 / -6.95` | `-13.14 / -6.45` |
| **`MF-AR1-GP`（Design B）** | **65 LF + 4 锚 + 8 HF** | `-7.73`（#11 配对） | **`-7.02`** | **`-0.49`（较常数偏置优 1.97）** | **`-24.09 / -7.11`** | **`-15.82 / -7.07`** |

> **统一纯匹配 $J_S$（12 模态 / 32 MC）5 折 CV**：`对数谱 (0.7984) < 复数谱 (0.8209) < 功率谱 PS-GPR (0.8335，加点区 MAE 2.60 较标量 4.10 降 36.6%) < 标量 (0.8470) < 双通道融合基 (0.8689, RMSE 6.52, MAE 4.91)`。  
> **在线无泄漏 8 点前向预测 MAE**：`仅 LF (1.52)` / `常数偏置 (1.81)` / **`AR1 残差 GP (1.01)`**。  
> **7 维 ARD 模型权重排序**：中心臂回缩量 $L_n$（**26.6%**）> 槽长 $L_s$（**19.0%**）> 馈电偏移 $x_f$（**14.2%**）> 贴片宽 $W_p$（**13.8%**）> 贴片长 $L_p$（**13.1%**）> 中心臂宽 $W_t$（**7.7%**）> 槽宽 $W_s$（**5.7%**）。

### 2. Design B 最优几何尺寸与同基板 Design A 精细 `PML_8` 终验对比

- **Design B 最优 7 维尺寸 (mm)**：$L_p=25.23, W_p=38.12, L_s=13.10, W_s=3.63, W_t=6.12, L_n=8.55, x_f=-6.50$

| 性能指标 | Design A（6D 无约束，40.5 万 `PML_8`） | **Design B（7D 回缩 E-Notch，28.4 万 `PML_8`）** | 相对演进 |
| :--- | :---: | :---: | :---: |
| **贴片外接矩形面积（$L_p\times W_p$）** | `25.28 × 46.84 mm²` (`1184.0 mm²`) | **`25.23 × 38.12 mm²` (`961.8 mm²`)** | **外接面积缩减 18.8%** |
| **5G n78 子段 (3.40–3.60 GHz) $S_{11}$ / 最差** | `-14.45 / -7.52 dB` (`3.53 GHz`) | **`-24.63 / -7.04 dB` (`3.50 GHz`)** | 满足 `-6 dB` 覆盖 |
| **5G n78 −10 / −6 dB 带宽** | `140 / 270 MHz` | **`130 / 240 MHz` (`3.39–3.63 GHz`)** | 覆盖目标子频段 |
| **5G n79 子段 (4.80–5.00 GHz) $S_{11}$ / 最差** | `-24.63 / -10.50 dB` (`4.92 GHz`) | **`-15.76 / -7.08 dB` (谷点 `4.95 GHz / -27.99 dB`)** | 满足 `-6 dB` 覆盖 |
| **5G n79 −10 / −6 dB 带宽** | `230 / 430 MHz` | **`180 / 320 MHz` (`4.78–5.10 GHz`)** | 覆盖目标子频段 |
| **3.50 GHz 主切面(3D)峰值 / 法向增益** | `8.43 / +8.43 dBi` (`TotEff 95.1%`) | **`8.20 (8.19) / +8.18 dBi` (`FBR 24.0 dB, TotEff 97.5%`)** | 总效率 **+2.4%** |
| **4.90 GHz 主切面(3D)峰值 / 法向增益** | `7.50 / -8.94 dBi`（H 面深凹陷 16.4 dB） | **`6.62 (6.79) / +1.30 dBi`（法向实现 `+1.19 dBi`，H 面凹陷 5.3 dB）** | **法向增益 +10.25 dB** |
| **未裁剪辐射效率 $P_{\mathrm{rad}}/P_{\mathrm{acc}}$ (3.5/4.9)** | `98.7% / 98.6%` | **`97.8% / 98.3%`**（理想 PEC 模型预测） | 双频 >97.7% |

---

## 三、论文配图精选（400 DPI OriginPro / HFSS 级图表）

| 四组递进受控消融对比（图 4） | 三层级网格收敛与阻抗/VSWR（图 5） |
| :---: | :---: |
| ![图4](figures/fig4_convergence_comparison.png) | ![图5](figures/fig5_s11_vswr_convergence.png) |
| **7D E-Notch 双频表面电流流场（图 6）** | **Design A vs. Design B 2D/3D 远场对比（图 7）** |
| ![图6](figures/fig6_surface_current_modes.png) | ![图7](figures/fig7_radiation_patterns.png) |

---

## 四、目录结构（Directory Structure）

```text
.
├── README.md                                                        # 项目说明文档
├── LICENSE                                                          # MIT 开源协议
├── requirements.txt                                                 # Python 依赖清单
├── figures/                                                         # 7 幅 400 DPI 高清结果插图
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
│   ├── surrogate_models.py                                          # ScalarGPR / PS-GPR / MF-PS-GPR (AR1 Co-Kriging + FSM)
│   ├── run_mf_ablation.py                                           # 四组递进消融、5 折 CV 与 12 点 HF LOOCV 主脚本
│   ├── run_rigorous_supplements.py                                  # 统一 J_S 表征审计、同预算 +8 HF 双对照、6 组精网格终验与固定 PML_8 纯网格加密
│   ├── postprocess_and_verify.py                                    # Design B 精细终验、3D NF2FF 与 HDF5 表面电流提取
│   ├── plot_figures.py                                              # 7 幅 400 DPI 插图与 OriginPro CSV 一键生成器
│   └── verify_matlab_mom_reference.m                                # 几何等价 MATLAB patchMicrostripEnotch 参考脚本
└── data/                                                            # 全部真实全波仿真数据集
    ├── ablation_summary_v5.json / ablation_all_results.npz          # 主消融冠军、5 折 CV、HF LOOCV 与 ARD 权重汇总
    ├── rigorous_supplements_v6.json / rigorous_supplements_v6.npz   # 统一 J_S CV、在线前向误差、+8 HF 对照、6 组精网格终验与纯网格加密数据
    ├── design_b_mf_dataset.csv / design_b_hf_dataset.csv            # Design B 65 LF + 12 HF 全波明细表
    ├── design_b_verification.npz / design_b_metrics.json            # Design B 三层级收敛、2D/3D 远场与表面电流数据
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

# 3) 运行完整四组递进受控消融与多保真 MF-PS-GPR 优化（约 30 分钟）
python code/run_mf_ablation.py

# 4) 运行 Design B 精细 PML_8 终验、三层级收敛、2D/3D NF2FF 与表面电流提取
python code/postprocess_and_verify.py

# 5) 基于已保存的真实仿真数据直接重绘 7 幅 400 DPI 插图与 OriginPro CSV（无需 openEMS，约 10 秒）
python code/plot_figures.py
```

---

## 六、开源许可协议

本项目全部代码与多保真仿真数据集基于 [MIT License](LICENSE) 开源发布。
