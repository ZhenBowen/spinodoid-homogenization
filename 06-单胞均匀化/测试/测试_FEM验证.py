# -*- coding: utf-8 -*-
"""测试 3：FEM 求解器验证增强（第一轮修复·任务四/五）。

  1. 真实求解残差记录（新接口 solve_residuals）
  2. 能量一致性：随机宏观应变下三条独立路径
     (a) 能量法公式 W=½αᵀCHα
     (b) 直接高斯积分（应变→应力→σ:ε，独立实现路径）
     (c) 应力平均法公式 W=½αᵀCH_stress α（Hill 条件）
  3. CH 性质：对称 / 正定 / Voigt-Reuss Loewner 界 / 均匀解析 / 轴置换
  4. Hex8 锁定专项（任务五）：
     前提核验（同几何/同密度/同 BC）+ 同几何 1×/2×/3× 加密序列
     + ν=0.0 vs 0.3 对照（区分体积锁定与剪切/插值误差）
     + FFT 高分辨率参考
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import homogenization_lib as hlib

E_SOLID, NU_SOLID = 1.0, 0.3
RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition)))
    print(f"[{'OK' if condition else '!!'}] {name} {detail}", flush=True)


def deterministic_field(n, rho, seed):
    """确定性随机场（不依赖旋节线生成器），取最大周期连通分量。"""
    rng = np.random.default_rng(seed)
    for trial in range(seed, seed + 10):
        rng = np.random.default_rng(trial)
        chi = rng.random((n, n, n)) < rho
        chi_clean, removed, info = hlib.largest_solid_component(
            chi, max_removed_fraction=1.0, return_info=True)
        if info["n_components_periodic"] >= 1:
            return chi_clean
    raise RuntimeError("10 个种子内未得到周期连通场")


# ---------- 1. 真实残差 ----------
chi = deterministic_field(16, 0.5, 3)
result = hlib.homogenize_voxels(chi)
check("求解残差全部达标（新接口）",
      all(r < 1e-8 for r in result["solve_residuals"]),
      f"(max {max(result['solve_residuals']):.1e}, "
      f"迭代 {result['iterations']})")
check("应力法与能量法 CH 一致（Hill）",
      result["stress_vs_energy_rel"] < 1e-6,
      f"(相对差 {result['stress_vs_energy_rel']:.1e})")

# ---------- 2. 能量一致性（随机宏观应变，三条独立路径） ----------
def fem_energy_paths(chi, alphas, E=1.0, nu=0.3):
    """镜像装配管线，返回 (CH, CH_stress, [W_quad per alpha])。"""
    chi_clean, _, _ = hlib.largest_solid_component(chi, return_info=True)
    nx, ny, nz = chi_clean.shape
    lam0, mu0 = hlib.lame_parameters(E, nu)
    ke_l, ke_m, fe_l, fe_m = hlib.hexahedron(
        0.5 / nx, 0.5 / ny, 0.5 / nz)
    edof = hlib.periodic_element_dofs(nx, ny, nz)
    solid, edof_map, K, F, ndof = hlib.assemble(
        edof, chi_clean, lam0, mu0, ke_l, ke_m, fe_l, fe_m)
    X, sinfo = hlib.solve_load_cases(K, F)
    corners = hlib.element_corner_positions(
        nx, ny, nz, 1.0, 1.0, 1.0, subset=solid)
    lam_s = np.full(solid.size, lam0)
    mu_s = np.full(solid.size, mu0)
    CH = hlib.homogenized_stiffness(edof_map, X, corners, lam_s, mu_s,
                                    ke_l, ke_m, 1.0)
    CHs = hlib.stress_average_CH(edof_map, X, corners, lam_s, mu_s,
                                 volume_fraction=solid.size / (nx * ny * nz))
    # 直接高斯积分路径
    B_gp, w_gp = hlib._gauss_strain_operators(0.5 / nx, 0.5 / ny, 0.5 / nz)
    X0 = hlib._homogeneous_element_displacements(corners)
    D = X0 - X[edof_map]                        # (ns, 24, 6)
    W_quad = []
    for alpha in alphas:
        Dc = D @ alpha                           # (ns, 24)
        strain = np.einsum("gab,eb->ega", B_gp, Dc)      # (ns, ngp, 6)
        tr = strain[:, :, 0] + strain[:, :, 1] + strain[:, :, 2]
        sig = np.empty_like(strain)
        for a in range(3):
            sig[:, :, a] = lam_s[:, None] * tr + 2.0 * mu_s[:, None] * strain[:, :, a]
        for a in range(3, 6):
            sig[:, :, a] = mu_s[:, None] * strain[:, :, a]
        dens = np.einsum("g,eg->e", w_gp, 0.5 * np.einsum("ega,ega->eg", sig, strain)) / w_gp.sum()
        # 能量 = Σ_e 密度_e × 单元体积（= 1/n_total；空相单元不在求和内，
        # 其能量密度为零，全体积平均自动成立）
        W_quad.append(float(dens.sum()) / (nx * ny * nz))
    return CH, CHs, np.array(W_quad), sinfo

rng = np.random.default_rng(21)
alphas = [np.array([1.0, 0, 0, 0, 0, 0]),
          rng.standard_normal(6) * 0.7,
          rng.standard_normal(6) * 0.7]
CH, CHs, W_quad, sinfo = fem_energy_paths(chi, alphas)
worst_a, worst_c = 0.0, 0.0
for alpha, W_b in zip(alphas, W_quad):
    W_a = 0.5 * alpha @ CH @ alpha
    W_c = 0.5 * alpha @ CHs @ alpha
    worst_a = max(worst_a, abs(W_a - W_b) / W_b)
    worst_c = max(worst_c, abs(W_c - W_b) / W_b)
check("能量一致性：公式 vs 高斯积分（随机应变）", worst_a < 1e-6,
      f"(最差相对差 {worst_a:.2e})")
check("能量一致性：应力平均法 vs 高斯积分", worst_c < 1e-6,
      f"(最差相对差 {worst_c:.2e})")

# ---------- 3. CH 性质 ----------
check("CH 对称", np.abs(CH - CH.T).max() < 1e-12)
check("CH 正定", np.linalg.eigvalsh(CH).min() > 0,
      f"(min 特征值 {np.linalg.eigvalsh(CH).min():.3e})")
C_V, C_R = hlib.voigt_reuss_bounds(chi)
check("Voigt 上界（Loewner：C_V−CH 半正定）",
      np.linalg.eigvalsh(C_V - CH).min() > -1e-9,
      f"(min {np.linalg.eigvalsh(C_V - CH).min():.2e})")
check("Reuss 下界（Loewner：CH−C_R 半正定）",
      np.linalg.eigvalsh(CH - C_R).min() > -1e-9,
      f"(min {np.linalg.eigvalsh(CH - C_R).min():.2e})")

# 均匀固体解析 + 工程剪切约定（C44=μ；张量约定对角=2μ）
chi_u = np.ones((8, 8, 8), dtype=bool)
r_u = hlib.homogenize_voxels(chi_u)
C_exact = hlib.isotropic_stiffness(1.0, 0.3)
check("均匀固体解析", np.abs(r_u["CH"] - C_exact).max() < 1e-9)
lam_e, mu_e = hlib.lame_parameters(1.0, 0.3)
check("工程剪切约定 C44=μ（非张量剪切的 2μ 或 μ/2）",
      abs(r_u["CH"][3, 3] - mu_e) < 1e-12, f"(C44={r_u['CH'][3, 3]:.6f}, μ={mu_e:.6f})")

# 轴置换一致：单板 ⊥z 场 vs 手工换轴（x↔z）后的场
n = 12
chi_slab = np.zeros((n, n, n), dtype=bool)
chi_slab[:, :, 0:4] = True                     # 单板，连通
CH1 = hlib.homogenize_voxels(chi_slab)["CH"]
chi_swap = np.transpose(chi_slab, (2, 1, 0))   # 板变为 ⊥x
CH2 = hlib.homogenize_voxels(chi_swap)["CH"]
perm = [2, 1, 0, 5, 4, 3]                      # x↔z 的 Voigt 置换
CH2_expect = CH1[np.ix_(perm, perm)]
check("轴置换一致（x↔z）",
      np.abs(CH2 - CH2_expect).max() < 1e-9,
      f"(最大差 {np.abs(CH2 - CH2_expect).max():.2e})")

# ---------- 4. Hex8 锁定专项（任务五） ----------
print("\n-- Hex8 锁定专项（16³ 基准场，1×/2×/3× 加密 + FFT 参考） --",
      flush=True)
base = deterministic_field(16, 0.35, 5)
rho_base = base.mean()

def refine(chi, factor):
    return np.repeat(np.repeat(np.repeat(chi, factor, 0), factor, 1),
                     factor, 2)

# 前提核验：np.repeat 保持同一物理几何与密度，周期 BC 由网格参数保证
for factor in (2, 3):
    assert np.isclose(refine(base, factor).mean(), rho_base)
    assert np.array_equal(refine(base, factor)[::factor, ::factor, ::factor], base)
check("加密前提：同几何同密度（np.repeat 逐体素复制）", True,
      f"(rho={rho_base:.4f})")

series = {}
for nu in (0.3, 0.0):
    for factor in (1, 2, 3):
        if nu == 0.0 and factor == 3:
            continue                           # ν 对照只需 1×/2×
        chi_r = refine(base, factor)
        t0 = time.perf_counter()
        r = hlib.homogenize_voxels(chi_r, nu_solid=nu)
        series[(nu, factor)] = r["CH"][0, 0]
        print(f"    FEM nu={nu} {factor}x({chi_r.shape[0]}^3): "
              f"C11={r['CH'][0, 0]:.5f} "
              f"(残差 {max(r['solve_residuals']):.0e}, "
              f"{time.perf_counter() - t0:.0f}s)", flush=True)

# FFT 高分辨率参考（同几何 4×=64³，spectral 算子，单工况 case 0）
import fft_homogenization_lib as flib
chi_r4 = refine(base, 4)
t0 = time.perf_counter()
fft_ref = flib.fft_homogenize_case(chi_r4, 0, E_void=1e-4, rtol=1e-7)
print(f"    FFT 参考 4x(64^3) spectral: C11={fft_ref['column'][0]:.5f} "
      f"(matvecs={fft_ref['matvecs']}, eq_res={fft_ref['eq_res']:.0e}, "
      f"{time.perf_counter() - t0:.0f}s)", flush=True)
fft32 = flib.fft_homogenize(refine(base, 2), E_void=1e-4, solver="gmres",
                            rtol=1e-7)
print(f"    FFT 2x(32^3) spectral: C11={fft32['CH'][0, 0]:.5f} "
      f"(matvecs={fft32['iterations'][0]})", flush=True)

f1, f2, f3 = series[(0.3, 1)], series[(0.3, 2)], series[(0.3, 3)]
truth = fft_ref["column"][0]
print(f"    收敛序列: FEM1x={f1:.5f} FEM2x={f2:.5f} FEM3x={f3:.5f} "
      f"FFT64={truth:.5f}")
check("FEM 同几何加密单调下降（锁定方向一致）", f2 < f1 and f3 < f2,
      f"(1x→2x {(f2 / f1 - 1) * 100:+.1f}%, 2x→3x {(f3 / f2 - 1) * 100:+.1f}%)")
check("FFT 参考低于全部 FEM 档（FEM 偏刚方向一致）", truth < f3,
      f"(FEM3x−FFT64 = {(f3 / truth - 1) * 100:+.1f}%)")
g1, g2 = series[(0.0, 1)], series[(0.0, 2)]
drop03 = (f2 / f1 - 1) * 100
drop00 = (g2 / g1 - 1) * 100
check("ν 对照：ν=0.3 与 ν=0.0 的加密降幅同量级"
      "（偏差非体积锁定独占 → 剪切/插值主导）",
      abs(drop03 - drop00) < 0.5 * abs(drop03) or drop00 < -0.5,
      f"(ν=0.3: {drop03:+.1f}%, ν=0.0: {drop00:+.1f}%)")

print()
n_pass = sum(1 for _, ok in RESULTS if ok)
print(f"FEM 验证测试：{n_pass}/{len(RESULTS)} 项通过")
if n_pass != len(RESULTS):
    sys.exit(1)
