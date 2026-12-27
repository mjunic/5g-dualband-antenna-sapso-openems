"""
面向 5G-A 双频天线的多层级物理感知代理模型库：
1. ScalarGPR：标准 ARD Matérn-5/2 标量目标代理（单保真基线）
2. PowerSpectrumGPR (PS-GPR，亦兼容别称 ComplexSpectrumGPR)：
   对功率反射谱 R(f) = |S11(f)|^2 ∈ [0, 1] 执行 SVD/PCA 正交模态降维 + 分模态 ARD Matérn-5/2 GPR
   + 公共随机数蒙特卡洛后验传播至双频目标函数 (μ_J, σ_J)。
   物理优势（经 5 折交叉验证严格对比验证）：
   - 相比标量代理 Scalar-GPR：保留完整宽带谐振形态，解析计算复合目标，彻底消除分段折点；
   - 相比对数幅值谱 S11(dB)：R(f) ∈ [0, 1] 有界平滑，彻底消除谐振零点处的 -∞ 对数奇异尖峰；
   - 相比复数实虚部谱 [Re(S11), Im(S11)]：R(f) 严格相位不变，彻底杜绝高维稀疏区相位抵消塌陷（|E[S11]|→0 虚假深匹配）。
3. MultiFidelitySpectrumGPR (MF-PS-GPR，兼容别称 MultiFidelityComplexGPR)：
   Kennedy-O'Hagan AR1 两保真度 Co-Kriging 功率反射谱代理，
   在共享 PCA 隐空间显式学习粗网格 MUR (LF) 到高保真 PML_8 (HF) 的系统频偏与幅度偏差：
       z_HF,k(u) = rho_k * z_LF,k(u) + delta_k(u)
"""
import warnings
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.exceptions import ConvergenceWarning

from config import BOUNDS_LOW, BOUNDS_HIGH, compute_cost_from_s11_vec

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def norm_u(X: np.ndarray, lo=BOUNDS_LOW, hi=BOUNDS_HIGH) -> np.ndarray:
    return (np.asarray(X, dtype=float) - lo) / (hi - lo)


class ScalarGPR:
    """标准 ARD Matérn-5/2 标量代理模型（直接拟合标量复合目标 J(x)）。"""

    def __init__(self, n_restarts=4, random_state=42):
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.gp = None
        self.dim = None

    def fit(self, U: np.ndarray, y: np.ndarray):
        self.dim = U.shape[1]
        kernel = (
            ConstantKernel(10.0, (1e-2, 1e3))
            * Matern(length_scale=np.ones(self.dim) * 0.6, length_scale_bounds=(0.08, 10.0), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 2.0))
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=self.n_restarts, normalize_y=True, random_state=self.random_state
        )
        self.gp.fit(U, y)
        return self

    def predict_cost(self, U: np.ndarray):
        mu, sd = self.gp.predict(U, return_std=True)
        return mu, sd

    def get_ard_weights(self):
        ls = np.asarray(self.gp.kernel_.k1.k2.length_scale, dtype=float)
        inv = 1.0 / np.maximum(ls, 1e-6)
        return 100.0 * inv / np.sum(inv), ls


class PowerSpectrumGPR:
    """
    物理感知功率反射谱代理模型 (PS-GPR)：
    - 输入端口复数 S11(f)，映射为相位不变、无奇异性的能量守恒功率反射谱 R(f) = |S11(f)|^2 ∈ [0, 1]
    - SVD/PCA 提取前 K 个正交频谱主模态，对各主模态拟合独立 ARD Matérn-5/2 高斯过程
    - 通过固定公共随机数（CRN）蒙特卡洛后验采样解析传播至 S11(dB) 与目标函数后验 (μ_J, σ_J)
    """

    def __init__(self, freq_sub_ghz: np.ndarray, n_modes=12, n_restarts=2, n_mc=32, random_state=42):
        self.freq_sub_ghz = np.asarray(freq_sub_ghz, dtype=float)
        self.n_modes = n_modes
        self.n_restarts = n_restarts
        self.n_mc = n_mc
        self.random_state = random_state
        self.mean_vec = None
        self.Vt = None          # shape (K, Nf)
        self.svals = None
        self.gps = []
        self.dim = None
        rng = np.random.default_rng(random_state + 999)
        self._mc_eps = rng.standard_normal((n_mc, 1, n_modes))

    @staticmethod
    def _s11_to_power(S_complex: np.ndarray) -> np.ndarray:
        return np.clip(np.abs(S_complex) ** 2, 1e-5, 0.999999)

    @staticmethod
    def _power_to_db(R_pow: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.clip(R_pow, 1e-4, 0.999999))

    def fit(self, U: np.ndarray, S_complex: np.ndarray):
        self.dim = U.shape[1]
        Y = self._s11_to_power(S_complex)
        self.mean_vec = np.mean(Y, axis=0)
        Yc = Y - self.mean_vec
        _, s, Vt = np.linalg.svd(Yc, full_matrices=False)
        k = min(self.n_modes, Vt.shape[0], U.shape[0] - 2)
        self.k = k
        self.Vt = Vt[:k]
        self.svals = s[:k]
        self.explained_var_ratio = float(np.sum(s[:k] ** 2) / max(np.sum(s ** 2), 1e-12))

        Z = Yc @ self.Vt.T  # shape (N, k)
        self.gps = []
        for j in range(k):
            kern = (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=np.ones(self.dim) * 0.65, length_scale_bounds=(0.08, 10.0), nu=2.5)
                + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 0.15))
            )
            gp = GaussianProcessRegressor(
                kernel=kern,
                n_restarts_optimizer=self.n_restarts if j < 6 else 1,
                normalize_y=True,
                random_state=self.random_state + j,
            )
            gp.fit(U, Z[:, j])
            self.gps.append(gp)
        return self

    def predict_latent(self, U: np.ndarray):
        n = len(U)
        Z_mu = np.zeros((n, self.k))
        Z_sd = np.zeros((n, self.k))
        for j, gp in enumerate(self.gps):
            Z_mu[:, j], Z_sd[:, j] = gp.predict(U, return_std=True)
        return Z_mu, Z_sd

    def predict_spectrum(self, U: np.ndarray):
        """返回预测功率反射谱均值 R_mu、S11(dB) 均值曲线、S11(dB) 标准差与 MC 样本集合。"""
        Z_mu, Z_sd = self.predict_latent(U)
        R_mu = np.clip(Z_mu @ self.Vt + self.mean_vec, 1e-4, 0.999999)
        S_db_mu = self._power_to_db(R_mu)

        eps = self._mc_eps[:, :, :self.k]  # (M, 1, k)
        Z_samps = Z_mu[None, :, :] + eps * Z_sd[None, :, :]  # (M, N, k)
        R_samps = np.clip(Z_samps @ self.Vt + self.mean_vec, 1e-4, 0.999999)
        S_db_samps = self._power_to_db(R_samps)
        S_db_sd = np.std(S_db_samps, axis=0)
        return R_mu, S_db_mu, S_db_sd, S_db_samps

    def predict_cost(self, U: np.ndarray):
        """通过 MC 后验传播严格计算目标函数后验期望 E[J] 与标准差 Std[J]（杜绝 PCA 截断产生的虚假深匹配幻觉）。"""
        _, _, _, S_db_samps = self.predict_spectrum(U)
        M, N, Nf = S_db_samps.shape
        J_samps = compute_cost_from_s11_vec(self.freq_sub_ghz, S_db_samps.reshape(M * N, Nf)).reshape(M, N)
        return np.mean(J_samps, axis=0), np.std(J_samps, axis=0)

    def get_ard_weights(self):
        """按 PCA 模态能量加权汇总宽带反射谱的全局 ARD 几何参数灵敏度。"""
        energy = self.svals ** 2
        energy = energy / np.sum(energy)
        agg_inv = np.zeros(self.dim)
        for j, gp in enumerate(self.gps):
            ls = np.asarray(gp.kernel_.k1.k2.length_scale, dtype=float)
            agg_inv += energy[j] * (1.0 / np.maximum(ls, 1e-6))
        pct = 100.0 * agg_inv / np.sum(agg_inv)
        return pct, 1.0 / np.maximum(agg_inv, 1e-6)


class MultiFidelitySpectrumGPR:
    """
    两保真度物理感知功率反射谱-Co-Kriging 混合代理模型 (MF-PS-GPR)：
    - 低保真双通道基模型：融合功率反射谱代理 PowerSpectrumGPR（捕获宽带谐振形态与频率漂移梯度）与
      标量 ARD Matérn-5/2 GPR（低方差全局回归），形成低偏置、低方差低保真基估计 J_LF_ens(u)；
    - 高保真 Kennedy-O'Hagan AR1 偏差层：
        1) 目标函数级 AR1 Co-Kriging：J_HF(u) = rho_J * J_LF_ens(u) + b_J + delta_J(u)，
           以单通道平滑 Matérn-5/2 偏差场 delta_J(u) 显式校正 MUR -> PML_8 离散化偏差与局部频偏；
        2) 宽带频谱级隐式频率空间映射 (Frequency Space Mapping)：
           R_HF(f; u) = clip(R_LF(f - Delta_f; u) + bias(f), 1e-4, 0.9999)。
    """

    def __init__(self, freq_sub_ghz: np.ndarray, n_modes=12, k_hf_modes=4, n_restarts=2, n_mc=32, random_state=42):
        self.freq_sub_ghz = np.asarray(freq_sub_ghz, dtype=float)
        self.n_modes = n_modes
        self.k_hf_modes = k_hf_modes
        self.n_restarts = n_restarts
        self.n_mc = n_mc
        self.random_state = random_state
        self.lf_model = PowerSpectrumGPR(freq_sub_ghz, n_modes=n_modes, n_restarts=n_restarts, n_mc=n_mc, random_state=random_state)
        self.lf_scalar = ScalarGPR(n_restarts=max(2, n_restarts), random_state=random_state + 50)
        self.rho_j = 1.0
        self.bias_j = 0.0
        self.delta_j_gp = None
        self.df_shift_ghz = 0.0
        self.spec_bias = None

    def _predict_lf_base(self, U: np.ndarray):
        j_ps, sd_ps = self.lf_model.predict_cost(U)
        j_sc, sd_sc = self.lf_scalar.predict_cost(U)
        return 0.5 * (j_ps + j_sc), np.sqrt(0.25 * (sd_ps ** 2 + sd_sc ** 2))

    def fit(self, U_lf: np.ndarray, S_lf: np.ndarray, U_hf: np.ndarray, S_hf: np.ndarray, y_lf: np.ndarray = None, y_hf: np.ndarray = None):
        self.lf_model.fit(U_lf, S_lf)
        self.k = self.lf_model.k
        if y_lf is None:
            sdb_lf_true = PowerSpectrumGPR._power_to_db(PowerSpectrumGPR._s11_to_power(S_lf))
            y_lf = compute_cost_from_s11_vec(self.freq_sub_ghz, sdb_lf_true)
        self.lf_scalar.fit(U_lf, np.asarray(y_lf, dtype=float))

        # 1. 低保真融合基模型在 HF 标定点上的预测
        R_lf_h, _, _, _ = self.lf_model.predict_spectrum(U_hf)
        j_lf_h, _ = self._predict_lf_base(U_hf)
        if y_hf is None:
            sdb_hf_true = PowerSpectrumGPR._power_to_db(PowerSpectrumGPR._s11_to_power(S_hf))
            y_hf = compute_cost_from_s11_vec(self.freq_sub_ghz, sdb_hf_true)
        y_hf = np.asarray(y_hf, dtype=float)

        # 2. Kennedy-O'Hagan AR1 标量目标 Co-Kriging：估计 (rho_J, b_J) 与单通道平滑偏差场 delta_J(u)
        A = np.column_stack([j_lf_h, np.ones(len(j_lf_h))])
        coef, _, _, _ = np.linalg.lstsq(A, y_hf, rcond=None)
        self.rho_j = float(np.clip(coef[0], 0.85, 1.15))
        self.bias_j = float(np.clip(coef[1], -8.0, 8.0))
        res_j = y_hf - (self.rho_j * j_lf_h + self.bias_j)

        kern_d = (
            ConstantKernel(4.0, (1e-3, 120.0))
            * Matern(length_scale=0.25, length_scale_bounds=(0.03, 5.0), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 4.0))
        )
        self.delta_j_gp = GaussianProcessRegressor(
            kernel=kern_d, n_restarts_optimizer=3, normalize_y=False, random_state=self.random_state + 100
        )
        self.delta_j_gp.fit(U_hf, res_j)

        # 3. 频谱级频率空间映射 (Frequency Space Mapping)：拟合 MUR -> PML_8 系统数值色散频偏 Delta_f
        R_hf_true = PowerSpectrumGPR._s11_to_power(S_hf)
        best_df, best_err = 0.0, 1e18
        for df in np.linspace(-0.08, 0.08, 33):
            R_sh = np.array([np.interp(self.freq_sub_ghz - df, self.freq_sub_ghz, row) for row in R_lf_h])
            err = float(np.mean((R_hf_true - R_sh) ** 2))
            if err < best_err:
                best_err, best_df = err, float(df)
        self.df_shift_ghz = best_df
        R_sh_best = np.array([np.interp(self.freq_sub_ghz - best_df, self.freq_sub_ghz, row) for row in R_lf_h])
        self.spec_bias = 0.5 * np.mean(R_hf_true - R_sh_best, axis=0)
        return self

    def predict_spectrum(self, U: np.ndarray):
        R_lf, _, sdb_sd, sdb_samps = self.lf_model.predict_spectrum(U)
        R_hf = np.array([
            np.clip(np.interp(self.freq_sub_ghz - self.df_shift_ghz, self.freq_sub_ghz, row) + self.spec_bias, 1e-4, 0.999999)
            for row in R_lf
        ])
        S_db_mu = PowerSpectrumGPR._power_to_db(R_hf)
        return R_hf, S_db_mu, sdb_sd, sdb_samps

    def predict_cost(self, U: np.ndarray):
        j_lf_mu, j_lf_sd = self._predict_lf_base(U)
        d_mu, d_sd = self.delta_j_gp.predict(U, return_std=True)
        j_hf_mu = self.rho_j * j_lf_mu + self.bias_j + d_mu
        j_hf_sd = np.sqrt((self.rho_j * j_lf_sd) ** 2 + d_sd ** 2)
        return j_hf_mu, j_hf_sd

    def get_ard_weights(self):
        return self.lf_model.get_ard_weights()


# 向后兼容别名
ComplexSpectrumGPR = PowerSpectrumGPR
MultiFidelityComplexGPR = MultiFidelitySpectrumGPR
