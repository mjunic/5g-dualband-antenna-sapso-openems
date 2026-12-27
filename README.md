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

- **无数值抖动 Yee 网格对齐引擎**：排查并修复 `CSXCAD` 10 nm 浮点舍入引发的边缘 Yee 单元随机丢弃问题（通过顶点精确吸附与 `1 μm` 微米级外扩容差，将 0.005 mm 邻域目标跳变由 `20.5` 压降至 `0.03`），并内置零额外耗时 `+z` 法向电场探针（`broadside_ex`）；
- **能量守恒功率反射谱代理（`PS-GPR`）与 5 种表征消融**：以相位不变、无对数奇点的功率反射比谱 $R(f)=|S_{11}(f)|^2\in[0,1]$ 进行 12 阶 PCA 降维（保留 **99.27%** 能量）并融合标量 ARD Matérn-5/2 GPR，5 折交叉验证跃升至 **$R^2 = 0.8597$**；
- **嵌套式两保真度 Co-Kriging（`MF-PS-GPR-SA-PSO`）**：基于 Kennedy–O'Hagan AR1 偏差层与频率空间映射，复用 65 组低保真 `MUR` 样本并仅追加 **12 次高保真 `PML_8` 收缩信赖域仿真**，使优解盆地 LOOCV 平均绝对误差降低 **32.6%**（`2.13 → 1.43`），彻底消除粗细网格频偏；
- **完整可复现产出**：包含全部 Python–openEMS 联调源码、四组受控消融完整数据集、Design A / Design B 同基板验证数据、7 幅 400 DPI OriginPro/HFSS 级插图、OriginPro 可直接导入 CSV 数据表以及几何等价 MATLAB Antenna Toolbox 桌面复核脚本。

```mermaid
flowchart LR
    A["阶段 I：共享 LHS 初始采样<br/>(41 组 LF MUR 3D FDTD)"] --> B["阶段 II：PS-GPR 功率谱代理<br/>12阶PCA(99.27%) + ARD GPR<br/>12轮×2 LCB 并行寻优 (65 LF)"]
    B --> C["阶段 III：嵌套 MF-PS-GPR<br/>Kennedy-O'Hagan AR1 Co-Kriging<br/>+ 收缩信赖域 (仅+12 HF PML_8)"]
    C --> D["三层级 FDTD 网格收敛验证<br/>(6.5万 MUR → 18.8万 → 28.4万 PML_8)"]
    D --> E["NF2FF 2D/3D 远场方向图 +<br/>表面电流机理 + Design A/B 对比"]
```

---

## 二、核心实验与消融成果（Key Results）

### 1. 四组递进受控消融（完全共享 41 组 LHS 初始库，统一 `PML_8` 高保真终验）

| 优化算法 | 全波计算预算 | 代理验证精度 | 低保真 MUR 最优 $J$ | **高保真 `PML_8` 真值 $J$** | n78 $S_{11}$ (dB) / BW (MHz) | n79 $S_{11}$ (dB) / BW (MHz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 常规直接 PSO（无代理） | 40 LF + 0 HF | — | `+13.43` | `+15.76` | `-2.68` (100) | `-14.71` (180) |
| `Scalar-GPR-SA-PSO` | 65 LF + 0 HF | 5 折 $R^2=0.8534$ | `-6.69` | `-2.35` | `-16.58` (150) | `-14.20` (170) |
| `PS-GPR-SA-PSO` | 65 LF + 0 HF | 5 折 $R^2=0.8152$ | `-8.06` | `-3.74` | `-20.35` (140) | `-16.34` (170) |
| **`MF-PS-GPR-SA-PSO`（本文）** | **65 LF + 12 HF** | **融合 $R^2=0.8597$ / 盆地 MAE −32.6%** | **`-8.06`** | **`-7.02`** | **`-26.21` (150)** | **`-16.13` (170)** |

> **7 维 ARD 全局灵敏度排序**：中心臂回缩量 $L_n$（**26.6%**）> 槽长 $L_s$（**19.0%**）> 馈电偏移 $x_f$（**14.2%**）> 贴片宽 $W_p$（**13.8%**）> 贴片长 $L_p$（**13.1%**）> 中心臂宽 $W_t$（**7.7%**）> 槽宽 $W_s$（**5.7%**）。

### 2. Design B 最优几何尺寸与同基板 Design A 精细 `PML_8` 终验对比

- **Design B 最优 7 维尺寸 (mm)**：$L_p=25.23, W_p=38.12, L_s=13.10, W_s=3.63, W_t=6.12, L_n=8.55, x_f=-6.50$

| 性能指标 | Design A（6D 无约束，40.5 万 `PML_8`） | **Design B（7D 回缩 E-Notch，28.4 万 `PML_8`）** | 相对演进 |
| :--- | :---: | :---: | :---: |
| **贴片尺寸与面积** | `25.28 × 46.84 mm²` (`1184.0 mm²`) | **`25.23 × 38.12 mm²` (`961.8 mm²`)** | **面积缩减 18.8%** |
| **5G n78 (3.50 GHz) $S_{11}$ / 谷点** | `-14.45 dB` (`3.53 GHz`) | **`-24.63 dB` (`3.50 GHz` 精准居中)** | **深化 +10.18 dB** |
| **5G n78 −10 / −6 dB 带宽** | `140 / 270 MHz` | **`130 / 240 MHz` (`3.39–3.63 GHz` 全覆盖)** | 完整覆盖 n78 |
| **5G n79 (4.90 GHz) $S_{11}$ / 谷点** | `-24.63 dB` (`4.92 GHz`) | **`-15.76 dB` (谷点 `4.95 GHz / -27.99 dB`)** | 深谐振匹配 |
| **5G n79 −10 / −6 dB 带宽** | `230 / 430 MHz` | **`180 / 320 MHz` (`4.78–5.10 GHz` 全覆盖)** | 完整覆盖 n79 |
| **3.50 GHz 峰值 / 法向 $\theta=0^\circ$ 增益** | `8.43 / +8.43 dBi` (`TotEff 95.1%`) | **`8.20 / +8.18 dBi` (`FBR 24.0 dB, TotEff 97.5%`)** | 总效率 **+2.4%** |
| **4.90 GHz 峰值 / 法向 $\theta=0^\circ$ 增益** | `7.50 / -8.94 dBi`（H 面深零陷 16.4 dB） | **`6.62 / +1.30 dBi`（H 面凹陷仅 5.3 dB）** | **法向增益 +10.25 dB** |
| **辐射效率 (3.50 / 4.90 GHz)** | `98.7% / 98.6%` | **`97.8% / 98.3%`** | 双频 >97.7% |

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
│   ├── run_mf_ablation.py                                           # 四组递进受控消融、5 种表征 CV 与 12 点 HF LOOCV 主脚本
│   ├── postprocess_and_verify.py                                    # Design B 三层级网格收敛、3D NF2FF 与 HDF5 表面电流提取
│   ├── plot_figures.py                                              # 7 幅 400 DPI 插图与 OriginPro CSV 一键生成器
│   └── verify_matlab_mom_reference.m                                # 几何等价 MATLAB patchMicrostripEnotch 桌面复核脚本
└── data/                                                            # 全部真实全波仿真数据集
    ├── ablation_summary_v5.json                                     # 四组消融冠军、5 折 CV、HF LOOCV 与 ARD 灵敏度汇总
    ├── ablation_all_results.npz                                     # 四组消融完整复数频谱与迭代轨迹数组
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
