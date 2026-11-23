# -*- coding: utf-8 -*-
"""测试 2：FFT Green 算子数学核查（第一轮修复·任务二/三）。

  A. rfft 半谱实现 vs 显式全谱实现的一致性（Hermitian/自洽性验证）
  B. Nyquist 整面置零的必要性演示（不带屏蔽的算子在偶数网格不自洽）
  C. spectral（连续谱）与 sine（中心差分）两算子在解析层状上的正确性
  D. CG 线性算子 A=I−Γ̃ΔC 的自伴性数值证据（欧氏 vs ΔC 加权内积）
  E. 加权 CG 与 GMRES 在合法配置下解的一致性
"""
import os
import sys

import numpy as np
from scipy import fft as sfft

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import fft_homogenization_lib as flib

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition)))
    print(f"[{'OK' if condition else '!!'}] {name} {detail}")


def random_tau(shape, rng):
    """随机实对称应力场（Voigt 6 分量，均值为零）。"""
    tau = rng.standard_normal((6,) + shape)
    tau -= tau.mean(axis=(-3, -2, -1), keepdims=True)
    return tau


# ---------- A. rfft 半谱路径 vs 显式全谱路径 ----------
def full_spectrum_apply(tau, kind):
    """显式在完整 fftn 频谱上施加 Green 算子（独立实现路径）。

    spectral：|k|=N/2 平面整面置零（与半谱实现同一约定）；
    sine：k̃ = N·sin(2πξ/N)（含 Nyquist 处 k̃=0）。
    """
    shape = tau.shape[1:]
    freqs = [np.fft.fftfreq(n) * n for n in shape]
    grids = np.meshgrid(*freqs, indexing="ij")
    kvecs = []
    for axis, (n, k) in enumerate(zip(shape, grids)):
        if kind == "sine":
            kk = n * np.sin(2.0 * np.pi * k / n)
            kk[np.abs(k) == n / 2] = 0.0
        else:
            kk = k.copy()
        kvecs.append(kk)
    kx, ky, kz = kvecs
    # 参考介质（数值与库内 prep 无关紧要：只验证算子结构，
    # 取固定各向同性参考）
    lam0, mu0 = 0.5, 0.4
    q2 = kx**2 + ky**2 + kz**2
    if kind == "spectral":
        drop = ((np.abs(kx) == shape[0] / 2) if shape[0] % 2 == 0
                else np.zeros_like(q2, dtype=bool))
        for axis in (1, 2):
            drop |= ((np.abs(kvecs[axis]) == shape[axis] / 2)
                     if shape[axis] % 2 == 0
                     else np.zeros_like(q2, dtype=bool))
        keep = (q2 > 0) & (~drop)
    else:
        keep = q2 > 0
    s1 = np.where(keep, 1.0 / (mu0 * q2), 0.0)
    c2 = (lam0 + mu0) / (mu0 * (lam0 + 2 * mu0))
    t = [np.where(keep, c2 * k / q2**2, 0.0) for k in (kx, ky, kz)]

    tauh = sfft.fftn(tau, axes=(-3, -2, -1))
    b = [1j * (kx * tauh[0] + ky * tauh[5] + kz * tauh[4]),
         1j * (kx * tauh[5] + ky * tauh[1] + kz * tauh[3]),
         1j * (kx * tauh[4] + ky * tauh[3] + kz * tauh[2])]
    qdotb = kx * b[0] + ky * b[1] + kz * b[2]
    u = [s1 * b[i] - qdotb * t[i] for i in range(3)]
    out = np.empty_like(tauh)
    out[0] = 1j * (kx * u[0])
    out[1] = 1j * (ky * u[1])
    out[2] = 1j * (kz * u[2])
    out[3] = 1j * (ky * u[2] + kz * u[1])
    out[4] = 1j * (kx * u[2] + kz * u[0])
    out[5] = 1j * (kx * u[1] + ky * u[0])
    return np.real(sfft.ifftn(out, axes=(-3, -2, -1)))


rng = np.random.default_rng(7)
for shape in [(16, 16, 16), (15, 15, 15)]:
    for kind in ("spectral", "sine"):
        green = flib._GreenOperator(shape, 0.5, 0.4, kind=kind)
        tau = random_tau(shape, rng)
        half = sfft.irfftn(green.apply(sfft.rfftn(tau[None], axes=(-3, -2, -1))),
                           s=shape, axes=(-3, -2, -1))[0]
        full = full_spectrum_apply(tau, kind)
        err = np.abs(half - full).max() / np.abs(full).max()
        check(f"半谱路径 vs 全谱路径一致 {shape} {kind}", err < 1e-12,
              f"(最大相对差 {err:.2e})")

# ---------- B. Nyquist 屏蔽必要性（不带屏蔽的谱算子不自洽） ----------
shape = (16, 16, 16)
green = flib._GreenOperator(shape, 0.5, 0.4, kind="spectral")
tau = random_tau(shape, rng)
# 非一致版本：把 Nyquist 面也当作普通模式施加（旧 bug 行为）
kx, ky, kz = green.kx, green.ky, green.kz
q2 = kx**2 + ky**2 + kz**2
with np.errstate(divide="ignore", invalid="ignore"):
    s1_bad = np.where(q2 > 0, 1.0 / (0.4 * q2), 0.0)
    c2 = (0.5 + 0.4) / (0.4 * (0.5 + 0.8))
    t_bad = [np.where(q2 > 0, c2 * k / q2**2, 0.0) for k in (kx, ky, kz)]

def apply_coeffs(tauh6, s1f, tf):
    b = [1j * (kx * tauh6[0] + ky * tauh6[5] + kz * tauh6[4]),
         1j * (kx * tauh6[5] + ky * tauh6[1] + kz * tauh6[3]),
         1j * (kx * tauh6[4] + ky * tauh6[3] + kz * tauh6[2])]
    qdotb = kx * b[0] + ky * b[1] + kz * b[2]
    u = [s1f * b[i] - qdotb * tf[i] for i in range(3)]
    out = np.empty_like(tauh6)
    out[0] = 1j * (kx * u[0]); out[1] = 1j * (ky * u[1]); out[2] = 1j * (kz * u[2])
    out[3] = 1j * (ky * u[2] + kz * u[1])
    out[4] = 1j * (kx * u[2] + kz * u[0])
    out[5] = 1j * (kx * u[1] + ky * u[0])
    return out

tauh = sfft.rfftn(tau[None], axes=(-3, -2, -1))
bad = sfft.irfftn(apply_coeffs(tauh[0], s1_bad, t_bad), s=shape,
                  axes=(-3, -2, -1))
good = sfft.irfftn(green.apply(tauh), s=shape, axes=(-3, -2, -1))[0]
full = full_spectrum_apply(tau, "spectral")
check("Nyquist 屏蔽必要性：不屏蔽版本 ≠ 自洽全谱版本",
      np.abs(bad - full).max() > 1e-6 * np.abs(full).max(),
      f"(不一致差 {np.abs(bad - full).max():.2e}；屏蔽版与全谱一致 "
      f"{np.abs(good - full).max():.2e})")

# ---------- C. 两算子在解析层状上 ----------
for kind in ("spectral", "sine"):
    chi = np.zeros((32, 32, 32), dtype=bool)
    idx = np.arange(32)
    chi[(idx // 4) % 2 == 0, :, :] = True
    exact = flib.laminate_analytic_stiffness(
        0.5, *flib.lame_parameters(1.0, 0.3), *flib.lame_parameters(1e-2, 0.3))
    r = flib.fft_homogenize(chi, E_void=1e-2, solver="gmres", rtol=1e-9,
                            remove_islands=False, operator=kind)
    worst = max(abs(r["CH"][i, j] - exact[i, j]) / abs(exact[i, j])
                for i in range(6) for j in range(i, 6)
                if abs(exact[i, j]) > 1e-8)
    check(f"解析层状（{kind} 算子）", r["converged"] and worst < 1e-3,
          f"(最差分量 {worst:.4%}, matvecs {r['iterations']})")

# ---------- D. A 的自伴性：欧氏 vs ΔC 加权 ----------
def make_prep(shape, reference, rng, contrast=1e-2):
    chi = rng.random(shape) < 0.5
    prep = flib._prepare(chi, E_void=contrast, reference=reference,
                         remove_islands=False)
    return prep

rng = np.random.default_rng(11)
shape = (12, 12, 12)
for reference in ("mean", "void"):
    prep = make_prep(shape, reference, rng)
    scale_ref = np.abs(prep["green_correction"](
        rng.standard_normal((1, 6) + shape))).max()
    asym_euclid = []
    asym_weighted = []

    def w_apply(v):
        sig = flib._stress(v, prep["lam"], prep["mu"])
        return flib._polarization(sig, v, prep["lam0"], prep["mu0"])

    for trial in range(3):
        a = rng.standard_normal((6,) + shape)
        b = rng.standard_normal((6,) + shape)
        Aa = a - prep["green_correction"](a[None])[0]
        Ab = b - prep["green_correction"](b[None])[0]
        ip1 = float(np.sum(a * Ab))
        ip2 = float(np.sum(Aa * b))
        denom = max(float(np.sum(a * a)) ** 0.5 * float(np.sum(b * b)) ** 0.5, 1e-30)
        asym_euclid.append(abs(ip1 - ip2) / denom)
        # 加权内积
        ip1w = float(np.sum(w_apply(a) * Ab))
        ip2w = float(np.sum(a * w_apply(Ab)))
        asym_weighted.append(abs(ip1w - ip2w)
                             / max(abs(ip1w) + abs(ip2w), 1e-30))
    ae = max(asym_euclid)
    aw = max(asym_weighted)
    print(f"    reference={reference}: 欧氏内积非自伴度 {ae:.2e}, "
          f"ΔC 加权内积非自伴度 {aw:.2e}")
    if reference == "mean":
        check("A 欧氏内积非自伴（reference=mean，CG 不合法的证据）",
              ae > 1e-6, f"(非自伴度 {ae:.2e})")
        check("A 加权内积自伴（reference=mean 仍成立，但缺正定性）",
              aw < 1e-8, f"(非自伴度 {aw:.2e})")
    else:
        check("A 欧氏内积非自伴（reference=void）", ae > 1e-6,
              f"(非自伴度 {ae:.2e})")
        check("A ΔC 加权内积自伴且配置合法（reference=void）", aw < 1e-8,
              f"(非自伴度 {aw:.2e})")

# ---------- E. 加权 CG vs GMRES 解一致性（合法配置） ----------
prep_chi = rng.random((12, 12, 12)) < 0.5
r_cg = flib.fft_homogenize(prep_chi, E_void=1e-2, solver="cg",
                           reference="void", tol=1e-10, max_iter=5000,
                           remove_islands=False)
r_gm = flib.fft_homogenize(prep_chi, E_void=1e-2, solver="gmres",
                           reference="void", rtol=1e-10,
                           remove_islands=False)
dev = (np.abs(r_cg["CH"] - r_gm["CH"]).max()
       / np.abs(r_gm["CH"]).max())
check("加权 CG 与 GMRES 解一致（reference=void）",
      r_cg["converged"] and dev < 1e-6,
      f"(最大相对差 {dev:.2e}；CG 迭代 {r_cg['iterations']}, "
      f"GMRES matvecs {r_gm['iterations']})")

# cg 门控：mean 参考下应拒绝
try:
    flib.fft_homogenize(prep_chi, E_void=1e-2, solver="cg", reference="mean",
                        remove_islands=False)
    check("solver='cg' 在 reference='mean' 下被拒绝", False)
except ValueError:
    check("solver='cg' 在 reference='mean' 下被拒绝", True)

print()
n_pass = sum(1 for _, ok in RESULTS if ok)
print(f"FFT 算子与 CG 合法性测试：{n_pass}/{len(RESULTS)} 项通过")
if n_pass != len(RESULTS):
    sys.exit(1)
