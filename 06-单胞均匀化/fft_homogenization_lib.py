# -*- coding: utf-8 -*-
"""
FFT 谱方法均匀化求解器（Moulinec-Suquet 交替格式 / CG-Krylov 双路径）。

用途：FEM（homogenization_lib，Dong 149 行代码移植）之外的第二套独立求解器，
批产（步骤 4）前的求解器交叉验证（2026-11-20 用户指令，停检点 C 前置条件）。

方法（两路径共用同一 Green 算子与残差定义）：
  - "anderson"：Lippmann-Schwinger 基本迭代（交替格式）
        eps <- E + Γ̃*[(C(x)-C⁰):eps]
    + 逐工况 Anderson 加速（Tikhonov 阻尼外推，残差恶化自动回退）。
    中等对比度快而稳；无限对比度（E_void=0 的多孔结构）渐近停滞。
  - "cg"：Krylov 共轭梯度解 (I + Γ_lit·ΔC)ε = E（Michel-Moulinec-Suquet
    2000 路线）。Γ̃ 自伴（对称谱核）+ ΔC 主对称 ⇒ 算子在欧氏内积下自伴，
    标准 CG 三递推即可，无限对比度也能收敛。真实单胞默认推荐。

Green 算子（声张量闭式，与参考仓库 4 阶 Γ 张量公式数学等价）：
  对照移植自 07-外部代码参考/FFT-based-Homogenization/
  standardFFT-linear-elastic.py（Moulinec & Suquet 1994/1998）。
  平衡 iξ·(C⁰:ε̃ + τ)̂ = 0 给出 A(ξ)û = b（b = iξ·τ̂），
  A(ξ) = μ0|ξ|²I + (λ0+μ0)ξ⊗ξ，
  A⁻¹ = I/(μ0|ξ|²) - (λ0+μ0)ξ⊗ξ / [μ0(λ0+2μ0)|ξ|⁴]，
  应变修正 ε̃̂ = sym(iξ⊗û) = +i·sym(ξ⊗A⁻¹b)。
  注意符号：本库 apply() 输出即 ε̃ 本身（文献 Γ 算子取其相反数，
  故文献写作 ε = E - Γ*τ，两者等价；2026-11-20 层状解析例抓出过
  一次符号翻转 bug，均匀固体例因 τ≡0 对符号不敏感）。

参考介质 C⁰ = 两相体积平均（同参考仓库）。

收敛判据（同参考仓库的平衡残差形式，逐工况报告）：
  err = ||iξ·σ̂||_rms / |σ̂(0)|，全部 6 个应变工况 err < tol 判收敛。
  CG 路径内部用相对线性残差 ||r||/||E_k|| < tol^2 驱动迭代，
  出口统一用上式平衡残差复核。

空相说明：E_void=0 为无限对比度，基本格式停滞，用 "cg"；如 CG 也
不收敛，可给空相极小刚度（E_void=1e-4 对 CH 影响 <0.3%，低于
交叉验证 3% 判据），实际使用值必须写入报告。

Voigt 顺序 [eps11, eps22, eps33, gamma23, gamma13, gamma12]（工程剪切），
与 homogenization_lib 完全一致，CH 可直接逐分量比对（21 个独立分量）。

体素场预处理复用 hlib.largest_solid_component（与 FEM 路径完全相同），
保证两套求解器计算的是同一个去掉孤岛后的结构。
"""

import numpy as np
from scipy import fft as sfft
from scipy.sparse.linalg import LinearOperator, gmres

from homogenization_lib import (
    isotropic_stiffness,
    lame_parameters,
    largest_solid_component,
)

__all__ = [
    "fft_homogenize",
    "fft_homogenize_case",
    "self_test_uniform_solid",
    "self_test_laminate",
    "laminate_analytic_stiffness",
]


# ==========================================
# 相场本构与极化应力
# ==========================================

def _stress(eps, lam, mu):
    """各向同性应力 σ = C(x):eps，返回新数组（工程剪切约定）。

    eps: (..., 6, N,N,N)；lam/mu: (N,N,N)。
    """
    tr = eps[..., 0, :, :, :] + eps[..., 1, :, :, :] + eps[..., 2, :, :, :]
    sig = np.empty_like(eps)
    for a in range(3):
        sig[..., a, :, :, :] = lam * tr + 2.0 * mu * eps[..., a, :, :, :]
    for a in range(3, 6):
        sig[..., a, :, :, :] = mu * eps[..., a, :, :, :]
    return sig


def _polarization(sig, eps, lam0, mu0):
    """τ = σ - C⁰:eps（C⁰ 为均匀参考介质，标量 λ0/μ0），返回新数组。"""
    tr = eps[..., 0, :, :, :] + eps[..., 1, :, :, :] + eps[..., 2, :, :, :]
    tau = np.empty_like(sig)
    for a in range(3):
        tau[..., a, :, :, :] = (sig[..., a, :, :, :]
                                - lam0 * tr - 2.0 * mu0 * eps[..., a, :, :, :])
    for a in range(3, 6):
        tau[..., a, :, :, :] = sig[..., a, :, :, :] - mu0 * eps[..., a, :, :, :]
    return tau


# ==========================================
# 频域 Green 算子（声张量闭式）
# ==========================================

class _GreenOperator:
    """rfft 半谱网格上的 Γ 算子：给定 τ̂ 返回应变修正谱 ε̃̂（Voigt 分量）。

    kind="spectral"（默认，标准 Moulinec-Suquet 选择）：连续谱 Green 算子
      在离散频率上取样（k_i = 2πξ_i，单位立方）。偶数网格的 Nyquist 面
      整面置零——rfft 半谱在 k=±N/2 处无法保持实场所需的面内 Hermitian
      对称（奇性因子 i·ξ 在 ±N/2 别名叠加不自洽），置零后求解在
      "无 Nyquist 子空间"上自洽（第一轮修复·任务二核查结论：这是自洽
      的谱离散约定而非代码错误；但残差度量须同步屏蔽该面，否则含不可
      消除的底噪；代价是最高频面信息不参与求解，偏软）。
    kind="sine"（第一轮修复·任务二对照实现）：与中心差分离散导数一致
      的 Green 算子，波数 k̃_i = N_i·sin(2πξ_i/N_i)。差分散度与差分梯度
      互为离散伴随（周期离散内积下 Dᵀ=−D）；Nyquist 模式 k̃=0 自动失效
      （中心差分在最高频恒为零），无需屏蔽，残差度量即完整离散模型
      的平衡。

    ξ=0 模式全部置零（均值漂移为零，宏观应变由每步重注入 E 保持）。
    """

    def __init__(self, shape, lam0, mu0, kind="spectral"):
        self.kind = kind
        n0, n1, n2 = shape
        fx_raw = np.fft.fftfreq(n0) * n0
        fy_raw = np.fft.fftfreq(n1) * n1
        fz_raw = np.fft.rfftfreq(n2) * n2      # 最后一轴用 rfft 半谱
        if kind == "sine":
            fx = n0 * np.sin(2.0 * np.pi * fx_raw / n0)
            fy = n1 * np.sin(2.0 * np.pi * fy_raw / n1)
            fz = n2 * np.sin(2.0 * np.pi * fz_raw / n2)
            # Nyquist（偶数网格）：中心差分波数恰为零，显式归零防浮点残留
            if n0 % 2 == 0:
                fx[np.abs(fx_raw) == n0 / 2] = 0.0
            if n1 % 2 == 0:
                fy[np.abs(fy_raw) == n1 / 2] = 0.0
            if n2 % 2 == 0:
                fz[np.abs(fz_raw) == n2 / 2] = 0.0
        elif kind == "spectral":
            fx, fy, fz = fx_raw, fy_raw, fz_raw
        else:
            raise ValueError(f"未知 Green 算子类型: {kind}")
        self.kx, self.ky, self.kz = np.meshgrid(fx, fy, fz, indexing="ij")
        q2 = self.kx**2 + self.ky**2 + self.kz**2
        if kind == "sine":
            keep = q2 > 0.0                    # Nyquist 已由 k̃=0 自然失效
        else:
            # Nyquist 频率面（|k|=N/2，偶数网格才有）必须整面丢弃：
            # rfft 半谱在该面无法保持实场所需的面内 Hermitian 对称，
            # 点乘复系数后 irfftn 会静默丢弃不一致部分 → 算子不自洽，
            # 所有求解器在同水平残差底噪上停滞、CH 系统性偏差（2026-11-20
            # DB1403 实测：Anderson/CG/GMRES 全部卡在 1e-3~6e-3，C 软分量
            # 偏 35%；参考仓库用 N=31 奇数网格规避了此问题；50% 层状方波
            # 只有奇次谐波、不触 Nyquist，故解析自验证未暴露）。
            keep = ((np.abs(self.kx) < n0 // 2) if n0 % 2 == 0
                    else np.ones_like(self.kx, dtype=bool))
            keep &= ((np.abs(self.ky) < n1 // 2) if n1 % 2 == 0
                     else np.ones_like(self.ky, dtype=bool))
            keep &= ((self.kz < n2 // 2) if n2 % 2 == 0
                     else np.ones_like(self.kz, dtype=bool))
            keep = keep & (q2 > 0)
        self.keep = keep
        with np.errstate(divide="ignore", invalid="ignore"):
            self.s1 = np.where(self.keep, 1.0 / (mu0 * q2), 0.0)
            c2 = (lam0 + mu0) / (mu0 * (lam0 + 2.0 * mu0))
            self.tx = np.where(self.keep, c2 * self.kx / q2**2, 0.0)
            self.ty = np.where(self.keep, c2 * self.ky / q2**2, 0.0)
            self.tz = np.where(self.keep, c2 * self.kz / q2**2, 0.0)

    def apply(self, tauh):
        """tauh: (ncase, 6, n0, n1, nh) 复谱 -> 应变修正谱（同形，新数组）。

        Voigt 分量在轴 1（τ 的张量分量 ↔ Voigt 序：11,22,33,23,13,12）。
        """
        kx, ky, kz = self.kx, self.ky, self.kz
        b1 = 1j * (kx * tauh[:, 0] + ky * tauh[:, 5] + kz * tauh[:, 4])
        b2 = 1j * (kx * tauh[:, 5] + ky * tauh[:, 1] + kz * tauh[:, 3])
        b3 = 1j * (kx * tauh[:, 4] + ky * tauh[:, 3] + kz * tauh[:, 2])
        qdotb = kx * b1 + ky * b2 + kz * b3
        u1 = self.s1 * b1 - qdotb * self.tx
        u2 = self.s1 * b2 - qdotb * self.ty
        u3 = self.s1 * b3 - qdotb * self.tz
        out = np.empty_like(tauh)
        out[:, 0] = 1j * (kx * u1)                       # ε̃11
        out[:, 1] = 1j * (ky * u2)                       # ε̃22
        out[:, 2] = 1j * (kz * u3)                       # ε̃33
        out[:, 3] = 1j * (ky * u3 + kz * u2)             # γ̃23 = 2ε̃23
        out[:, 4] = 1j * (kx * u3 + kz * u1)             # γ̃13
        out[:, 5] = 1j * (kx * u2 + ky * u1)             # γ̃12
        return out


def _equilibrium_residuals(sig_hat, green):
    """参考仓库式平衡残差：err_k = ||iξ·σ̂||_rms / |σ̂(0)|，逐工况 (ncase,)。

    Nyquist 面（green.keep 为 False 的模式）与算子同步排除，否则残差
    度量永远含不可修正的底噪。
    """
    kx, ky, kz = green.kx, green.ky, green.kz
    sh = sig_hat
    div1 = 1j * (kx * sh[:, 0] + ky * sh[:, 5] + kz * sh[:, 4])
    div2 = 1j * (kx * sh[:, 5] + ky * sh[:, 1] + kz * sh[:, 3])
    div3 = 1j * (kx * sh[:, 4] + ky * sh[:, 3] + kz * sh[:, 2])
    power = (np.abs(div1)**2 + np.abs(div2)**2 + np.abs(div3)**2) * green.keep
    nom = np.sqrt(np.mean(power, axis=(-3, -2, -1)))
    denom = np.sqrt(np.sum(np.abs(sh[:, :, 0, 0, 0])**2, axis=1))
    return nom / np.maximum(denom, 1e-300)


# ==========================================
# 主求解器
# ==========================================

def _prepare(chi, E_solid=1.0, nu_solid=0.3, E_void=0.0, nu_void=0.3,
             remove_islands=True, reference="mean", operator="spectral"):
    """公共装配：体素场 -> 相场、参考介质、Green 算子与修正算子闭包。"""
    chi = np.asarray(chi, dtype=bool)
    if remove_islands:
        chi, removed, conn = largest_solid_component(chi, return_info=True)
    else:
        removed, conn = 0, None
    shape = chi.shape
    lam_s, mu_s = lame_parameters(E_solid, nu_solid)
    lam_v, mu_v = lame_parameters(E_void, nu_void)
    lam = np.where(chi, lam_s, lam_v)
    mu = np.where(chi, mu_s, mu_v)
    if reference == "mean":
        lam0, mu0 = float(lam.mean()), float(mu.mean())
    elif reference == "void":
        lam0, mu0 = float(lam_v), float(mu_v)
    else:
        raise ValueError(f"未知 reference: {reference}")
    green = _GreenOperator(shape, lam0, mu0, kind=operator)

    def green_correction(src):
        """物理空间应变修正 ε̃ = Γ̃*((C(x)-C⁰):src)，src (n,6,N,N,N)。"""
        sig = _stress(src, lam, mu)
        tau = _polarization(sig, src, lam0, mu0)
        tauh = sfft.rfftn(tau, axes=(-3, -2, -1))
        return sfft.irfftn(green.apply(tauh), s=shape, axes=(-3, -2, -1))

    return {
        "shape": shape, "lam": lam, "mu": mu, "lam0": lam0, "mu0": mu0,
        "green": green, "green_correction": green_correction,
        "removed": int(removed), "density": float(chi.mean()),
        "reference_kind": reference, "operator_kind": operator,
        "connectivity": conn,
    }


def _residuals_of(prep, eps_fields):
    """平衡残差（参考仓库式）与应力，供各求解路径共用。"""
    sig = _stress(eps_fields, prep["lam"], prep["mu"])
    sig_hat = sfft.rfftn(sig, axes=(-3, -2, -1))
    return sig, _equilibrium_residuals(sig_hat, prep["green"])


def _solve_case_gmres(prep, case, rtol, restart, max_restarts, verbose):
    """单应变工况 GMRES：解 (I - Γ̃ΔC)ε = E_case，返回 CH 列与诊断。

    路线说明：mean 参考下算子自伴但 ΔC 变号（不定），欧氏 CG 数学上
    无效（DB1403 实测 ~780 迭代撞负曲率 p·Ap≤0 中止）；C⁰=void 时
    ΔC 半正定但尺度病态（CG 龟速）。GMRES 对谱无要求，为多孔结构
    的可靠选择。DB1403 单工况 rtol=1e-10 约 1600 matvecs；1e-7 减半。
    """
    shape = prep["shape"]
    nvec = 6 * int(np.prod(shape))
    counter = [0]

    def matvec(v):
        counter[0] += 1
        f = v.reshape((1, 6) + shape)
        return (f - prep["green_correction"](f)).ravel()

    operator = LinearOperator((nvec, nvec), matvec=matvec)
    e_k = np.zeros((6,) + shape)
    e_k[case] = 1.0
    x, info = gmres(operator, e_k.ravel(), restart=restart,
                    maxiter=max_restarts, rtol=rtol, atol=0.0)
    eps = x.reshape((6,) + shape)
    sig, errs = _residuals_of(prep, eps[None])
    return {
        "case": case,
        "column": sig[0].reshape(6, -1).mean(axis=1),
        "matvecs": counter[0],
        "info": int(info),
        "eq_res": float(errs[0]),
    }


def fft_homogenize_case(chi, case, E_solid=1.0, nu_solid=0.3, E_void=1e-5,
                        nu_void=0.3, rtol=1e-7, restart=50,
                        max_restarts=120, remove_islands=True,
                        reference="mean", operator="spectral", verbose=False):
    """单工况独立入口（driver 的 spawn 进程池并行用）。

    operator："spectral"（标准 M-S 连续谱算子，偶数网格丢 Nyquist 面）
    或 "sine"（中心差分一致算子，无 Nyquist 问题，第一轮修复·任务二）。

    返回 dict：case、column（CH 的第 case 列 = <sigma>_V）、matvecs、
    info（0=GMRES 达 rtol）、eq_res（平衡残差）、E_void、density、
    removed_island_voxels、connectivity。
    """
    prep = _prepare(chi, E_solid, nu_solid, E_void, nu_void,
                    remove_islands, reference, operator)
    result = _solve_case_gmres(prep, case, rtol, restart, max_restarts,
                               verbose)
    result.update({"E_void": E_void, "density": prep["density"],
                   "removed_island_voxels": prep["removed"],
                   "connectivity": prep["connectivity"],
                   "operator": prep["operator_kind"]})
    return result


def fft_homogenize(chi, E_solid=1.0, nu_solid=0.3, E_void=0.0, nu_void=0.3,
                   tol=1e-8, max_iter=30000, anderson_depth=8,
                   restart_every=500, remove_islands=True, solver="anderson",
                   reference="mean", rtol=1e-7, gmres_restart=50,
                   gmres_max_restarts=120, operator="spectral",
                   verbose=False):
    """体素场 chi (n,n,n) -> 等效弹性矩阵 CH（Voigt 序同 hlib）。

    solver 路径（同一 Green 算子、同一平衡残差定义）：
      "anderson"：M-S 基本格式 + 逐工况 Anderson 阻尼外推（默认）。
        中等对比度快而稳（层状解析例 1 次迭代）；无限对比度渐近停滞。
      "gmres"：重启 GMRES（scipy），谱无要求，多孔/高对比度推荐路线
        （第一轮修复·任务三：欧氏 CG 已被数值证明非自伴，GMRES 为
        默认可靠求解路线）；大规模单胞建议用 fft_homogenize_case
        做进程级并行。
      "cg"：加权共轭梯度（Michel-Moulinec-Suquet 合法路线），要求
        reference="void"（ΔC 半正定），内积 <a,b>_W = Σ a:(ΔC:b)。
      "cg_euclid"：旧欧氏 CG，**实验性/仅对照**——数值验证表明 A 在
        欧氏内积下一般非自伴（Γ̃ 与逐点乘子 ΔC 不对易），会在数百迭代
        后撞负曲率中止（见 测试_FFT算子.py），不得用于生产。

    reference："mean"（两相体积平均，同参考仓库）或 "void"（空相刚度）。
    operator："spectral"（默认）或 "sine"（中心差分一致算子，对照）。

    remove_islands=True（默认）与 FEM 路径完全一致地剔除孤岛（周期
    感知版）；仅解析闭式自验证用 False。

    返回 dict：CH、converged、iterations、residuals（各工况最终平衡
    残差）、removed_island_voxels、density、reference (lam0,mu0)、
    E_void、n_iter_run、operator、connectivity。
    """
    prep = _prepare(chi, E_solid, nu_solid, E_void, nu_void,
                    remove_islands, reference, operator)
    shape = prep["shape"]
    lam, mu = prep["lam"], prep["mu"]

    E_voigt = np.zeros((6, 6) + shape)
    for k in range(6):
        E_voigt[k, k] = 1.0

    if solver == "anderson":
        eps, iterations, converged = _anderson_solve(
            prep, E_voigt, tol, max_iter, anderson_depth, restart_every,
            verbose)
        sig_final, errs = _residuals_of(prep, eps)
        CH = np.empty((6, 6))
        for k in range(6):
            CH[:, k] = sig_final[k].reshape(6, -1).mean(axis=1)
        converged = bool(converged and errs.max() < 10.0 * tol)
    elif solver == "cg":
        if prep["reference_kind"] != "void":
            raise ValueError(
                "solver='cg'（加权 CG）要求 reference='void'：ΔC=C−C⁰ 须"
                "半正定，Michel-Moulinec-Suquet 的 CG 合法性依赖该条件；"
                "reference='mean' 时请用 solver='gmres'。")
        eps, iterations, converged = _cg_solve(
            prep, E_voigt, tol, max_iter, verbose)
        sig_final, errs = _residuals_of(prep, eps)
        CH = np.empty((6, 6))
        for k in range(6):
            CH[:, k] = sig_final[k].reshape(6, -1).mean(axis=1)
        converged = bool(converged and errs.max() < 10.0 * tol)
    elif solver == "gmres":
        CH = np.empty((6, 6))
        iterations, errs = [], []
        converged = True
        for k in range(6):
            result = _solve_case_gmres(prep, k, rtol, gmres_restart,
                                       gmres_max_restarts, verbose)
            CH[:, k] = result["column"]
            iterations.append(result["matvecs"])
            errs.append(result["eq_res"])
            converged = converged and result["info"] == 0
            if verbose:
                print(f"    case {k}: matvecs={result['matvecs']} "
                      f"info={result['info']} eq_res={result['eq_res']:.1e}",
                      flush=True)
        converged = bool(converged and max(errs) < 1e-5)
    elif solver == "cg_euclid":
        import warnings
        warnings.warn("solver='cg_euclid' 为实验性对照路线：A 在欧氏内积下"
                      "一般非自伴，不得用于生产（见 测试_FFT算子.py）。",
                      RuntimeWarning)
        eps, iterations, converged = _cg_solve_euclid(
            prep, E_voigt, tol, max_iter, verbose)
    else:
        raise ValueError(f"未知 solver: {solver}")

    CH = 0.5 * (CH + CH.T)
    return {
        "CH": CH,
        "converged": converged,
        "iterations": iterations,
        "residuals": np.asarray(errs),
        "removed_island_voxels": prep["removed"],
        "density": prep["density"],
        "reference": (prep["lam0"], prep["mu0"]),
        "E_void": E_void,
        "n_iter_run": int(max(iterations)),
        "operator": prep["operator_kind"],
        "connectivity": prep["connectivity"],
    }


def _cg_solve(prep, E_voigt, tol, max_iter, verbose):
    """逐工况加权共轭梯度（Michel-Moulinec-Suquet 合法路线，任务三）。

    算子 A = I − Γ̃ΔC（= I + Γ_lit·ΔC）。在 ΔC 加权内积
        <a, b>_W = Σ_voxels a:(ΔC(x):b)，  W = ΔC = C(x) − C⁰
    下，B = Γ_lit·ΔC 自伴（Γ_lit 自伴 + ΔC 主对称 + 加权定义自洽），
    且当 ΔC 半正定（reference="void"，C⁰=空相刚度）时经典结果给出
    eigen(B) ⊆ [0, 2)，故 eigen(A) ⊆ [1, 3)，A 在 <·,·>_W 下自伴正定，
    标准 CG 三递推合法。W(a) = C(x):a − C⁰:a 用现有极化机制计算。
    欧氏内积版本见 _cg_solve_euclid（实验性，数值上非自伴）。
    """
    ncase = E_voigt.shape[0]
    eps = np.empty_like(E_voigt)
    iterations = [0] * ncase
    converged = True

    def apply_A(v):
        return v - prep["green_correction"](v[None])[0]

    def w_apply(v):
        sig = _stress(v, prep["lam"], prep["mu"])
        return _polarization(sig, v, prep["lam0"], prep["mu0"])

    def ip_w(a, b):
        return float(np.sum(w_apply(a) * b))

    for k in range(ncase):
        e_k = E_voigt[k]
        x = e_k.copy()
        r = e_k - apply_A(x)
        p = r.copy()
        rr = ip_w(r, r)
        e_norm = ip_w(e_k, e_k)
        ok = False
        if rr <= tol * tol * e_norm:     # 初值即解（如均匀固体 τ≡0）
            eps[k] = x
            iterations[k] = 0
            continue
        for it in range(1, max_iter + 1):
            ap = apply_A(p)
            pap = ip_w(p, ap)
            if pap <= 0.0:               # 理论不应发生（A 加权正定）
                converged = False
                break
            alpha = rr / pap
            x += alpha * p
            r -= alpha * ap
            rr_new = ip_w(r, r)
            if rr_new <= tol * tol * e_norm:
                ok = True
                break
            p = r + (rr_new / rr) * p
            rr = rr_new
            if verbose and it % 50 == 0:
                print(f"    case {k} iter {it:6d}  "
                      f"|r|_W={np.sqrt(rr_new):.3e}", flush=True)
        iterations[k] = it
        converged = converged and ok
        eps[k] = x
        if verbose:
            print(f"    case {k}: {it} iters, |r|_W={np.sqrt(rr_new):.2e}, "
                  f"ok={ok}", flush=True)
    return eps, iterations, converged


def _cg_solve_euclid(prep, E_voigt, tol, max_iter, verbose):
    """逐工况欧氏 CG。**实验性对照**：A 在欧氏内积下一般非自伴
    （Γ̃ 与逐点乘子 ΔC 不对易，见 测试_FFT算子.py 的数值证据），
    会在数百迭代后撞 p·Ap≤0 中止；仅用于对照实验，禁止生产使用。"""
    ncase = E_voigt.shape[0]
    eps = np.empty_like(E_voigt)
    iterations = [0] * ncase
    converged = True

    def apply_A(v):
        return v - prep["green_correction"](v[None])[0]

    for k in range(ncase):
        e_k = E_voigt[k]
        x = e_k.copy()
        r = e_k - apply_A(x)
        p = r.copy()
        rr = float(np.sum(r * r))
        e_norm = float(np.sum(e_k * e_k))
        ok = False
        if rr < tol * tol * e_norm:      # 初值即解（如均匀固体 τ≡0）
            eps[k] = x
            iterations[k] = 0
            continue
        for it in range(1, max_iter + 1):
            ap = apply_A(p)
            pap = float(np.sum(p * ap))
            if pap <= 0.0:               # 负曲率：算子非正定，CG 无效
                converged = False
                break
            alpha = rr / pap
            x += alpha * p
            r -= alpha * ap
            rr_new = float(np.sum(r * r))
            if rr_new < tol * tol * e_norm:
                ok = True
                break
            p = r + (rr_new / rr) * p
            rr = rr_new
            if verbose and it % 50 == 0:
                print(f"    case {k} iter {it:6d}  |r|={np.sqrt(rr_new):.3e}",
                      flush=True)
        iterations[k] = it
        converged = converged and ok
        eps[k] = x
        if verbose:
            print(f"    case {k}: {it} iters, |r|={np.sqrt(rr_new):.2e}, "
                  f"ok={ok}", flush=True)
    return eps, iterations, converged


def _anderson_solve(prep, E_voigt, tol, max_iter, anderson_depth,
                    restart_every, verbose):
    """M-S 基本格式（批次 6 工况）+ 逐工况 Anderson 阻尼外推。

    每工况独立外推：g_new = g + Σ β_i (g_i - g)，β 为带 Tikhonov 阻尼
    （相对残差范数 1e-3）的最小二乘拟合残差差分。安全阀：残差严重恶化
    （>5×）或周期性重启时回退普通迭代并清空历史。
    """
    ncase = E_voigt.shape[0]
    eps = E_voigt.copy()
    iterations = [0] * ncase
    prev_max = np.inf
    converged = False
    hist_g, hist_r = [], []

    for it in range(1, max_iter + 1):
        g = E_voigt + prep["green_correction"](eps)
        _, errs = _residuals_of(prep, g)
        for k in range(ncase):
            if iterations[k] == 0 and errs[k] < tol:
                iterations[k] = it
        if errs.max() < tol:
            eps = g                    # 收敛态就是本次基本迭代输出
            converged = True
            break

        hist_g.append(g)
        hist_r.append(g - eps)
        if len(hist_g) > anderson_depth:
            hist_g.pop(0)
            hist_r.pop(0)

        g_new = g.copy()
        if len(hist_g) > 1:
            base_g, base_r = hist_g[-1], hist_r[-1]
            ncol = len(hist_g) - 1
            for k in range(ncase):
                D = np.column_stack([
                    (hist_r[i][k] - base_r[k]).ravel() for i in range(ncol)])
                damping = 1e-3 * max(np.linalg.norm(base_r[k]), 1e-30)
                D_reg = np.vstack([D, damping * np.eye(ncol)])
                rhs = np.concatenate([-base_r[k].ravel(), np.zeros(ncol)])
                beta, *_ = np.linalg.lstsq(D_reg, rhs, rcond=None)
                step = np.zeros_like(base_g[k])
                for i, bi in enumerate(beta):
                    step += bi * (hist_g[i][k] - base_g[k])
                g_new[k] = base_g[k] + step

        # 安全阀：残差严重恶化（外推失稳）或周期性重启 -> 回退普通迭代
        if errs.max() > 5.0 * prev_max or (restart_every
                                           and it % restart_every == 0):
            hist_g, hist_r = [], []
            g_new = g
        eps = g_new
        prev_max = errs.max()
        if verbose and it % 25 == 0:
            print(f"    iter {it:6d}  max_err={errs.max():.3e}", flush=True)
    return eps, iterations, converged


# ==========================================
# 自验证（用于对比真实单胞前的资格检查）
# ==========================================

def self_test_uniform_solid(n=32, tol=1e-10):
    """均匀固体：解析 CH = 各向同性刚度，τ=0 应 1 次迭代收敛。"""
    chi = np.ones((n, n, n), dtype=bool)
    result = fft_homogenize(chi, E_solid=1.0, nu_solid=0.3, tol=1e-12,
                            max_iter=5, solver="anderson")
    exact = isotropic_stiffness(1.0, 0.3)
    error = float(np.abs(result["CH"] - exact).max() / np.abs(exact).max())
    passed = error < tol and result["iterations"][0] <= 2
    return passed, error, result


def laminate_analytic_stiffness(f, lam_s, mu_s, lam_v, mu_v):
    """层状复合材料（层法向 x）等效刚度的精确闭式（体积加权谐/算术混合）。

    推导自层内等应变、层间等应力与 σ11 逐层平衡（C12 为串联加权 λ，
    C22/C23 含耦合修正项）。离对角项上下三角都要填：只填上三角会被
    末尾对称化砍半（2026-11-20 层状自验证抓出过该 bug）。
    """
    c11_s, c11_v = lam_s + 2 * mu_s, lam_v + 2 * mu_v
    h_inv = lambda a, b: (f / a + (1 - f) / b)   # 串联（法向）调和
    arith = lambda a, b: f * a + (1 - f) * b     # 并联（面内）算术
    C11 = 1.0 / h_inv(c11_s, c11_v)
    C12 = arith(lam_s / c11_s, lam_v / c11_v) * C11
    mix = C12**2 / C11 - arith(lam_s**2 / c11_s, lam_v**2 / c11_v)
    C22 = arith(c11_s, c11_v) + mix
    C23 = arith(lam_s, lam_v) + mix
    C44 = arith(mu_s, mu_v)
    C55 = 1.0 / h_inv(mu_s, mu_v)
    C = np.zeros((6, 6))
    C[0, 0] = C11
    C[1, 1] = C[2, 2] = C22
    C[0, 1] = C[1, 0] = C12
    C[0, 2] = C[2, 0] = C12
    C[1, 2] = C[2, 1] = C23
    C[3, 3] = C44
    C[4, 4] = C[5, 5] = C55
    return 0.5 * (C + C.T)


def self_test_laminate(n=64, width=4, E_void=1e-2, tol=1e-2):
    """层状两相（有限对比度）：FFT vs 精确闭式，21 分量全查。

    层法向 x，8 个完整周期（n=64、width=4、f=0.5）。
    空相给有限刚度避免闭式退化；判各分量相对偏差 < tol。
    """
    chi = np.zeros((n, n, n), dtype=bool)
    index = np.arange(n)
    chi[(index // width) % 2 == 0, :, :] = True
    f = chi.mean()
    lam_s, mu_s = lame_parameters(1.0, 0.3)
    lam_v, mu_v = lame_parameters(E_void, 0.3)
    exact = laminate_analytic_stiffness(f, lam_s, mu_s, lam_v, mu_v)
    result = fft_homogenize(chi, E_solid=1.0, nu_solid=0.3,
                            E_void=E_void, nu_void=0.3, tol=1e-9,
                            remove_islands=False, solver="anderson")
    worst = 0.0
    worst_comp = ""
    for i in range(6):
        for j in range(i, 6):
            if abs(exact[i, j]) > 1e-8:
                rel = abs(result["CH"][i, j] - exact[i, j]) / abs(exact[i, j])
                if rel > worst:
                    worst, worst_comp = rel, f"C{i+1}{j+1}"
    passed = worst < tol and result["converged"]
    return passed, worst, worst_comp, result


if __name__ == "__main__":
    import time

    chi = np.ones((32,) * 3, dtype=bool)
    for solver in ("anderson", "cg", "gmres"):
        t0 = time.perf_counter()
        res = fft_homogenize(chi, E_void=1e-5, tol=1e-12, max_iter=5,
                             solver=solver)
        err = np.abs(res["CH"] - isotropic_stiffness(1.0, 0.3)).max()
        print(f"[{solver}] 均匀固体: 误差 {err:.2e}, "
              f"迭代 {res['iterations']}, {time.perf_counter() - t0:.1f}s",
              flush=True)

    t0 = time.perf_counter()
    ok, worst, comp, res = self_test_laminate()
    print(f"[anderson] 层状解析: {'PASS' if ok else 'FAIL'} 最差 {comp} "
          f"{worst:.4%}, 迭代 {res['iterations']}, "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    # GMRES 路径 vs 同一解析闭式（有限对比度，收敛应快）
    chi_lam = np.zeros((64, 64, 64), dtype=bool)
    index = np.arange(64)
    chi_lam[(index // 4) % 2 == 0, :, :] = True
    t0 = time.perf_counter()
    res = fft_homogenize(chi_lam, E_void=1e-2, solver="gmres", rtol=1e-9,
                         remove_islands=False, verbose=True)
    exact = laminate_analytic_stiffness(
        0.5, *lame_parameters(1.0, 0.3), *lame_parameters(1e-2, 0.3))
    worst = max(abs(res["CH"][i, j] - exact[i, j]) / abs(exact[i, j])
                for i in range(6) for j in range(i, 6)
                if abs(exact[i, j]) > 1e-8)
    print(f"[gmres] 层状解析: 最差分量偏差 {worst:.4%}, "
          f"matvecs {res['iterations']}, eq_res {res['residuals'].max():.1e}, "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
