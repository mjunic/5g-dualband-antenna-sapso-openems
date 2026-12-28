# 基于多保真代理模型的 5G-A 双频开槽微带天线优化设计

> **Multi-Fidelity Surrogate-Based Optimization of a Dual-Band Slotted Microstrip Antenna for 5G-A Sub-Band Applications (`openEMS` 3D FDTD + Dual-Channel Surrogate + AR1 Co-Kriging)**

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![openEMS](https://img.shields.io/badge/openEMS-v0.37.0%203D%20FDTD-0E7C7B.svg)](https://openems.de/)
[![Target Bands](https://img.shields.io/badge/5G--A%20Sub--6%20GHz-n78%20(3.5G)%20%2F%20n79%20(4.9G)-C0392B.svg)](#二核心实验与统计审计成果key-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**开源仓库**：`https://github.com/mjunic/5g-dualband-antenna-sapso-openems`

---

## 一、项目亮点（Highlights）

本项目搭建了一套**完全基于开源生态**的软鲁棒多保真度三维全波电磁仿真与双通道代理优化闭环平台，面向 **5G-A Sub-6 GHz 双核心子频段（n78：3.40–3.60 GHz；n79：4.80–5.00 GHz）**，在同款 `Rogers RT/duroid 5880` 基板（$\varepsilon_r=2.2, \tan\delta=0.0009, h=3.175\text{ mm}$）上系统完成了 **7 维中心臂回缩 E-Notch 紧凑微带天线（Design B）** 与 **6 维无约束 E 形贴片（Design A）** 的自动化综合、**9 模型公平融合消融**、**10 组配对随机种子多保真统计基准（270 次全波仿真）**、**统一驱动 `2×2` 析因机理分解**与 **Ludwig-3 交叉极化审计**：

- **Yee 网格对齐与边缘外扩处理**：修复 `CSXCAD` 10 nm 浮点舍入引发的边缘 Yee 单元丢弃问题（顶点吸附 + `1 μm` 外扩容差，使 0.005 mm 步进三点邻域目标极差由 `20.55` 降至 `0.15`），并同步记录贴片上方 `+z` 近场电场探针（`broadside_ex`）；
- **统一纯匹配 $J_S$ 九模型 5 折对比（5 单一模型 + 4 等权融合）**：在相同建模预算（12 阶 PCA 保留 **99.27%** 解释方差、32 次蒙特卡洛抽样、相同 ARD Matérn-5/2 核与相同 5 折划分）下，**四类频谱与标量 GPR 等权融合均优于全部单一模型**——对数融合 `R²=0.8672`、功率谱融合 `R²=0.8689`、线性幅值融合 `R²=0.8727`，**复数 `[Re, Im]` 融合达最高五折 `R²=0.8907`（RMSE `5.95`、MAE `4.51`，在 5 折中有 4 折 RMSE 低于功率谱融合）**；
- **精网格 `PML_8` 残差校正与 10 组配对试验（270 次全波仿真）**：
  - 精网格 `PML_8` 预测误差分析表明，AR1 残差模型在全 12 点留一 MAE（`3.66/2.37 → 1.83`）、局部 11 点（`3.46/2.36 → 0.99`）与仅用历史样本预测新增 8 点的在线前向 MAE（`3.13/2.85 → 1.68`）上均低于仅低保真预测与常数偏置；
  - 完整披露单次基准试验中 `TR-Random` 在超精网格取得更低代价（`−3.07 / +1.46`），并开展 **10 组配对试验**（共用 4 个精网格初始样本 + 独立 85% 分层 LF 重采样 + 各 8 次新增评估 + 30 组 ~42 万超精网格独立验证）：在精网格上，`AR1-GP` 中位 $J_{\mathrm{rob}} = -1.73$（`−1.70 ± 0.12`）与新增 8 点均值 `+1.49` 在 **10/10 组均低于** `TR-Random`（`−1.19` / `+4.71`，Wilcoxon `p = 0.0020`）与常数偏置（`−0.86` / `+5.78`，`p = 0.0020`）；在 ~42 万超精网格独立验证中，三者均达 **10/10 双频 `−6 dB` 达标**，`AR1-GP` 中位代价最低（`+0.84 / +4.70`），但与 `TR-Random` 的名义代价和鲁棒代价配对差异均未达到统计显著水平（`p = 0.232` / `p = 0.193`）；
- **相同驱动 `2×2` 受控几何对照、频移边界与交叉极化分析**：
  - 相同网格对齐驱动下重算设计 A（38.7 万单元），并固定设计 B 其余 5 维执行 `2×2` 受控对照（$W_p \in \{46.84, 38.13\}\text{ mm} \times L_n \in \{0, 8.21\}\text{ mm}$）：两因素对法向增益 $G_0$ 的交互量为 **`+2.75 dB`**；固定其余 5 维不变时共同使 4.90 GHz 法向实现增益 $RG_0$ 提高 **`+7.04 dB`**；完整设计 B（`+0.52 dBi`）相比完整设计 A（`−9.32 dBi`）提高 **`+9.84 dB`**（贴片外接矩形面积减小 **18.4%**，接地板尺寸不变）；
  - 明确考虑频移的目标 $J_{\mathrm{rob}}$ 允许频段补偿（`+30 MHz` 假设频移下低频带边退化至 `−5.78 dB`，超精网格叠加 `+30 MHz` 退化至 `−4.95 dB`），并披露 **3.50 GHz H 面 $|\theta|\le 30^\circ$ 最小 XPD = `17.45 dB`** 及 **4.90 GHz H 面 $\theta=\pm 34^\circ$ 交叉极化鉴别率 `XPD = −8.84 dB`（占该方向辐射功率的 `88.5%`）**。

```mermaid
flowchart LR
    A["阶段 I：共享 LHS 初始采样<br/>(41 组 LF MUR 3D FDTD)"] --> B["阶段 II：双通道代理寻优<br/>9 模型公平融合 5 折审计 +<br/>12 轮×2 LCB 并行 (65 LF)"]
    B --> C["阶段 III：精网格软鲁棒多保真<br/>Kennedy-O'Hagan AR1-GP + J_rob<br/>基准种子 + 10 组配对 Wilcoxon 检验"]
    C --> D["独立盲测超精 (~42 万) +<br/>4 档固定 PML_8 加密 +<br/>−20/0/+30 MHz 频移压测"]
    D --> E["统一驱动 Design A + 2×2 析因<br/>(Wp × Ln) + 三联电流 +<br/>2° 2D/3D NF2FF 与 XPD 审计"]
```

---

## 二、核心实验与统计审计成果（Key Results）

### 1. 统一纯匹配 $J_S$ 九模型公平融合 5 折交叉验证（65 组低保真样本，12 阶 PCA / 32 MC）

| 代理模型类别 | 具体表征方案 | $R^2$ ↑ | RMSE ↓ | 全库 MAE ↓ | 24 稠密加点区 MAE ↓ | Spearman $\rho$ ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 单模型（5 组） | 对数回波谱 $s(f)$ | `0.7984` | `8.085` | `5.230` | `2.388` | `0.8588` |
| 单模型 | 复数实虚部谱 $[\mathrm{Re}\,\Gamma, \mathrm{Im}\,\Gamma]$ | `0.8209` | `7.621` | `5.236` | **`1.866`** | `0.8693` |
| 单模型 | 功率反射谱 $\|\Gamma(f)\|^2$ | `0.8335` | `7.348` | `5.313` | `2.599` | `0.8758` |
| 单模型 | 线性幅值谱 $\|\Gamma(f)\|$ | `0.8365` | `7.281` | `4.973` | `2.393` | `0.8819` |
| 单模型 | 标量直接回归 `Scalar-GPR` | `0.8470` | `7.045` | `5.399` | `4.100` | `0.8763` |
| 公平双通道融合（4 组） | 对数谱 + 标量等权融合 | `0.8672` | `6.562` | `4.605` | `2.707` | `0.9035` |
| 公平双通道融合 | 功率谱 + 标量等权融合（闭环基模型） | `0.8689` | `6.521` | `4.909` | `2.833` | `0.9074` |
| 公平双通道融合 | 线性幅值 + 标量等权融合 | `0.8727` | `6.426` | `4.783` | `2.735` | `0.9087` |
| **公平双通道融合** | **复数 `[Re, Im]` + 标量等权融合** | **`0.8907`** | **`5.953`** | **`4.506`** | **`2.290`** | **`0.9148`** |

> 复数 `[Re, Im]` 融合在 5 折中的 **4 折** RMSE 低于功率谱融合；四类频谱融合均大幅超越全部 5 个单模型，证实双通道互补机制。

### 2. 基准种子 6 组冻结终验 & 10 组配对随机种子统计检验（含盲测超精 $J_{\mathrm{nom}}/J_{\mathrm{rob}}$）

| 优化算法 | 全波计算预算 | 粗 LF / 后 8 加点均值 | 精网格 (~28 万) $J_{\mathrm{nom}} / J_{\mathrm{rob}}$ | 盲测超精 (~42 万) $J_{\mathrm{nom}} / J_{\mathrm{rob}}$ | 盲测 n78/n79 最差 (dB) 或达标率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 直接 PSO（基准种子） | 独立 65 LF | `−7.35` | `+0.23 / +2.98` | `−0.91 / +3.17` | `−5.64 / −8.86`（n78 未达 `−6`） |
| `Scalar-GPR`（基准） | 共享 41 + 24 LF | `−6.69` | `−2.42 / +0.43` | `+1.64 / +6.04` | `−7.07 / −6.38` |
| `PS-GPR`（基准） | 共享 41 + 24 LF | **`−8.06`** | `−4.97 / −0.86` | `+1.30 / +5.15` | `−6.56 / −7.01` |
| `TR-Random`（基准） | 65 LF + 12 Fine | — | `−4.95 / −1.71` | `−3.07 / +1.46` | `−6.88 / −8.17`（单一基准种子最优） |
| `MF-ConstBias`（基准） | 65 LF + 12 Fine | — | `−6.61 / −1.92` | `+2.69 / +6.60` | `−6.38 / −6.67` |
| `MF-AR1-GP`（Design B） | 65 LF + 12 Fine | — | `−4.82 / −1.42` | `−0.40 / +3.68` | `−6.55 / −7.61` |
| `TR-Random`（**10 组配对**） | 各 4 锚 + 8 Fine | 加点均 `+4.71` | 中位 `−1.19` (`−1.16±0.26`) | 中位 `+1.24 / +5.12` | `10/10` 达 `−6 dB`（均 `+0.70±1.05`） |
| `MF-ConstBias`（**10 组配对**） | 各 4 锚 + 8 Fine | 加点均 `+5.78` | 中位 `−0.86` (`−0.88±0.07`) | 中位 `+1.28 / +5.14` | `10/10` 达 `−6 dB`（均 `+1.32±0.34`） |
| **`MF-AR1-GP`（10 组配对）** | **各 4 锚 + 8 Fine** | **加点均 `+1.49`*** | **中位 `−1.73`* (`−1.70±0.12`)** | **中位 `+0.84 / +4.70`** | **`10/10` 达 `−6 dB`（均 `+1.14±1.17`）** |

> `*` 表示双侧配对 Wilcoxon 符号秩检验 `10/10` 胜出（`p = 0.0020`）。在独立 ~42 万盲测超精层，`MF-AR1-GP` 取得最低中位代价，但与 `TR-Random` 的均值配对差异无统计显著性（`J_nom p = 0.232`，`J_rob p = 0.193`）。

### 3. 统一驱动 Design A、Design B 四档网格、2×2 析因分解与交叉极化审计

- **Design B 最优 7 维尺寸 (mm)**：$L_p=25.34, W_p=38.13, L_s=13.15, W_s=3.39, W_t=5.96, L_n=8.21, x_f=-6.50$（外接面积较 Design A 缩减 **18.4%**）
- **统一驱动 `2×2` 析因实验（4.90 GHz，固定其余 5 维，收敛判据 $2\times 10^{-5}$）**：

| 析因工况（固定 $L_p, L_s, W_s, W_t, x_f$） | 4.90 GHz $S_{11}$ | 高频谷点 $f_2$ | 法向辐射增益 $G_0$ | 法向实现增益 $RG_0$ | H 面凹陷 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Design A 原始（统一新版驱动 38.7 万） | `−14.64 dB` | `4.97 GHz` | `−9.17 dBi` | `−9.32 dBi` | `16.7 dB` |
| Design A 仅收窄宽度（$W_p=38.13$） | `−0.87 dB` | `5.86 GHz` | `+1.61 dBi` | `−5.81 dBi` | — |
| Design B `(宽 46.84, 无回缩 0)` | `−8.33 dB` | `4.89 GHz` | `−5.82 dBi` | `−6.51 dBi` | `13.7 dB` |
| Design B `(窄 38.13, 无回缩 0)` | `−1.26 dB` | `5.64 GHz` | `−1.14 dBi` | `−7.14 dBi` | `7.2 dB` |
| Design B `(宽 46.84, 有回缩 8.21)` | `−0.74 dB` | `5.79 GHz` | `−6.88 dBi` | `−14.91 dBi` | `14.5 dB` |
| **Design B `(窄 38.13, 有回缩 8.21)`（最终设计）** | **`−26.71 dB`** | **`4.90 GHz`** | **`+0.54 dBi`** | **`+0.53 dBi`** | **`6.2 dB`** |

> **关键机理解耦**：辐射增益 $G_0$ 上宽度效应在 $L_n=0$ 为 `+4.68 dB`、在 $L_n=8.21$ 为 `+7.42 dB`，交互项 **`+2.75 dB`**；实现增益 $RG_0$ 上单一改动均因严重失配而恶化（`−0.63 / −8.40 dB`），唯有协同带来 **`+7.04 dB`**（较统一驱动 Design A 净升 **`+9.85 dB`**，与 `5×10⁻⁵` 判据权威远场 `+0.53/+0.52 dBi` 在 `0.01 dB` 内一致）。
> **交叉极化与频移边界**：Design B 在 3.50 GHz 的 H 面 $|\theta|\le 30^\circ$ 最小 XPD 为 **`17.45 dB`**；在 4.90 GHz H 面 $\theta=\pm 34^\circ$ 处，总增益 `+6.71 dBi` 由共极化 `−2.67 dBi` 与交叉极化 `+6.17 dBi` 合成（**`XPD = −8.84 dB`，交叉极化占 `88.5%` 辐射功率**），有效共极化覆盖集中于法向（`+0.53 dBi`，`XPD > 40 dB`）。在极端 `+30 MHz` 频移压测下，Design B n78 带边退化至 `−5.78 dB`（41.8 万超精网格叠加额外 `+30 MHz` 压测退化至 `−4.95 dB`），明确了软鲁棒目标的工程边界。

---

## 三、论文配图精选（全通栏 400 DPI 出版级图表）

| 9 模型公平融合消融与 ARD 权重（图 2） | 10 组配对统计分布与 Wilcoxon 检验（图 4） |
| :---: | :---: |
| ![图2](figures/fig2_cv_and_sensitivity.png) | ![图4](figures/fig4_convergence_comparison.png) |
| **Design B/A 三联表面电流机理对比（图 6）** | **2D 交叉极化审计与 3D 远场方向图（图 7）** |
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
├── code/                                                            # 全部可复现仿真、统计审计与绘图源码
│   ├── config.py                                                    # 基板、7D 几何约束、法向探针约束与向量化目标函数
│   ├── openems_driver.py                                            # Yee 对齐 1 μm 容差无抖动 openEMS FDTD 与 NF2FF 驱动
│   ├── surrogate_models.py                                          # ScalarGPR / PS-GPR / MF-PS-GPR (AR1 Co-Kriging)
│   ├── run_mf_ablation.py                                           # 阶段 I/II 65 LF 主消融、5 折 CV 与 ARD 权重脚本
│   ├── run_rigorous_supplements.py                                  # 中网格补充审计、在线前向误差与中位谱统计脚本
│   ├── run_v7_robust_mf_closedloop.py                               # 基准种子 6 组冻结终验、Fine PML_8 闭环、4 档纯网格加密与 2° 远场脚本
│   ├── run_v8_core_audits.py                                        # 9 模型公平融合 CV、统一驱动 Design A + 2×2 析因与 −20/0/+30 MHz 频移压测脚本
│   ├── run_v8_multiseed_mf.py                                       # 10 组配对随机种子多保真统计基准 (270 次 openEMS 仿真 + Wilcoxon 检验) 脚本
│   ├── postprocess_and_verify.py                                    # 精细终验、3D NF2FF 与 HDF5 表面电流提取脚本
│   ├── plot_figures.py                                              # 7 幅全通栏 400 DPI 插图与 OriginPro CSV 一键生成器
│   └── verify_matlab_mom_reference.m                                # 几何等价 MATLAB patchMicrostripEnotch 参考脚本
└── data/                                                            # 全部真实全波仿真与统计审计数据集
    ├── v8_core_audits.json                                          # 9 模型公平融合 CV、统一驱动 2×2 析因与频移压力测试权威数据集
    ├── v8_multiseed_10seeds.json                                    # 10 组配对随机种子 (270 次全波仿真) 与配对 Wilcoxon 检验完整数据集
    ├── v7_closedloop_results.json / v7_closedloop_results.npz       # 基准种子 Fine PML_8 闭环、42 万盲测、4 档网格加密与 2° 交叉极化数据集
    ├── ablation_summary_v5.json / ablation_all_results.npz          # 阶段 I/II 65 LF 样本库、5 折 CV 与 ARD 权重汇总
    ├── rigorous_supplements_v6.json / rigorous_supplements_v6.npz   # 中网格对照、谱 RMSE 分位分布与历史跨网格审计归档
    ├── design_b_mf_dataset.csv / design_b_hf_dataset.csv            # 65 LF + HF 全波明细表
    ├── design_b_verification.npz / design_b_metrics.json            # 历史 Design B 验证归档
    ├── design_a_unconstrained/                                      # 同基板 6D 无约束 Design A 完整基线归档
    └── origin_export/                                               # 全部 OriginPro 可直接拖入复绘的干净 CSV（含 9 模型融合、10 组配对与 2×2 析因表）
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

# 4) 运行基准种子精网格闭环、4 档纯网格加密与 2° 远场交叉极化审计（约 25 分钟）
python code/run_v7_robust_mf_closedloop.py

# 5) 运行 9 模型公平融合 CV、统一驱动 Design A + 2×2 析因与频移压力测试（约 25 分钟）
python code/run_v8_core_audits.py

# 6) 运行 10 组配对随机种子多保真统计基准与 Wilcoxon 检验（270 次全波仿真，约 95 分钟）
python code/run_v8_multiseed_mf.py

# 7) 基于已保存的真实仿真数据一键重绘 7 幅全通栏 400 DPI 插图与 OriginPro CSV（无需 openEMS，约 12 秒）
python code/plot_figures.py
```

---

## 六、开源许可协议

本项目全部代码与多保真仿真数据集基于 [MIT License](LICENSE) 开源发布。
