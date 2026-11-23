# -*- coding: utf-8 -*-
"""测试 4：FEM vs FFT 交叉验证（第一轮修复·阶段 D，小网格 12/16/24/32³）。

评价指标（按送审要求扩展，不再单看 21 分量 3%）：
  - Frobenius 范数相对误差 e_F = ‖ΔC‖_F / ‖C_FEM‖_F
  - 最大绝对误差 e_max
  - 主刚度分量相对误差（|参考|≥0.01 才判相对）
  - 近零耦合项：绝对误差判据，尺度取 0.03·‖C_ref‖_F（有明确尺度依据）
  - 刚度特征值相对偏差

几何（确定性，不依赖旋节线生成器）：
  - 单板（slab ⊥z，面内纯并联，含已知解析分量）
  - 确定性随机场（固定种子的二值场，周期连通清理）

空相模型说明（送审要求明确记录）：FEM 为严格零刚度空相；FFT 默认
E_void=1e-4（小刚度空相），另在 24³ 档加测 1e-6 以界定空相刚度影响。
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import homogenization_lib as hlib
import fft_homogenization_lib as flib

RESULTS = []
ROWS = []
TINY = 0.01
MAIN = ["C11", "C22", "C33", "C12", "C13", "C23",
        "C44", "C55", "C66"]
VOIGT_MAIN = {"C11": (0, 0), "C22": (1, 1), "C33": (2, 2),
              "C12": (0, 1), "C13": (0, 2), "C23": (1, 2),
              "C44": (3, 3), "C55": (4, 4), "C66": (5, 5)}


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition)))
    print(f"[{'OK' if condition else '!!'}] {name} {detail}", flush=True)


def compare_CH(name, C_ref, C_test, tol_main=0.03, tol_frob=0.03):
    """扩展指标对比。参考 = C_ref。返回 (通过, 指标 dict)。"""
    diff = C_test - C_ref
    frob = float(np.linalg.norm(diff) / np.linalg.norm(C_ref))
    max_abs = float(np.abs(diff).max())
    scale = float(np.linalg.norm(C_ref))
    worst_main, worst_name = 0.0, ""
    near_zero_violations = 0
    for comp in MAIN:
        i, j = VOIGT_MAIN[comp]
        ref, val = C_ref[i, j], C_test[i, j]
        if abs(ref) >= TINY:
            rel = abs(val - ref) / abs(ref)
            if rel > worst_main:
                worst_main, worst_name = rel, comp
        else:
            if abs(val - ref) > 0.03 * scale:
                near_zero_violations += 1
    eig_ref = np.sort(np.linalg.eigvalsh(C_ref))
    eig_test = np.sort(np.linalg.eigvalsh(C_test))
    eig_dev = float(np.abs(eig_test - eig_ref).max() / eig_ref.max())
    passed = (frob <= tol_frob and worst_main <= tol_main
              and near_zero_violations == 0)
    metrics = {"Frobenius": f"{frob:.4f}", "e_max": f"{max_abs:.4f}",
               "主分量最差": f"{worst_name} {worst_main:.2%}",
               "近零越限项": str(near_zero_violations),
               "特征值偏差": f"{eig_dev:.4f}", "PASS": passed}
    ROWS.append({"对象": name, **metrics})
    return passed, metrics


def slab_field(n, layers=2):
    chi = np.zeros((n, n, n), dtype=bool)
    chi[:, :, :n // layers] = True
    return chi


def random_field(n, rho, seed):
    for trial in range(seed, seed + 10):
        rng = np.random.default_rng(trial)
        chi = rng.random((n, n, n)) < rho
        chi_clean, removed, info = hlib.largest_solid_component(
            chi, max_removed_fraction=1.0, return_info=True)
        if info["n_components_periodic"] >= 1:
            return chi_clean
    raise RuntimeError("未得到周期连通场")


geometries = [
    ("单板slab", lambda n: slab_field(n, 2)),
    ("随机场0.45", lambda n: random_field(n, 0.45, 9)),
]

for geo_name, geo_fn in geometries:
    for n in (12, 16, 24, 32):
        chi = geo_fn(n)
        t0 = time.perf_counter()
        r_fem = hlib.homogenize_voxels(chi)
        fem_time = time.perf_counter() - t0
        C_fem = r_fem["CH"]
        # slab 的解析并联分量（面内）：C11=C22=rho*C11_s, C12=rho*lam,
        # C66=rho*mu；z 向分量为 0（零空相不连通方向）
        if geo_name.startswith("单板"):
            rho = chi.mean()
            lam, mu = hlib.lame_parameters(1.0, 0.3)
            C_exact = np.zeros((6, 6))
            C_exact[0, 0] = C_exact[1, 1] = rho * (lam + 2 * mu)
            C_exact[0, 1] = C_exact[1, 0] = rho * lam
            C_exact[5, 5] = rho * mu
            ok, m = compare_CH(f"{geo_name} {n}^3 FEM vs 解析", C_exact, C_fem)
            check(f"{geo_name} {n}^3: FEM vs 解析并联分量",
                  ok and max(r_fem["solve_residuals"]) < 1e-8,
                  f"(Fro {m['Frobenius']}, 主分量 {m['主分量最差']})")
        for op in ("spectral", "sine"):
            e_voids = (1e-4, 1e-6) if n == 24 else (1e-4,)
            for ev in e_voids:
                t0 = time.perf_counter()
                r_fft = flib.fft_homogenize(
                    chi, E_void=ev, solver="gmres", rtol=1e-7,
                    operator=op)
                fft_time = time.perf_counter() - t0
                ok, m = compare_CH(
                    f"{geo_name} {n}^3 FEM vs FFT({op},Ev={ev:g})",
                    C_fem, r_fft["CH"])
                print(f"    [{geo_name} {n}^3] {op} Ev={ev:g}: "
                      f"Fro={m['Frobenius']} 主分量={m['主分量最差']} "
                      f"近零越限={m['近零越限项']} "
                      f"({r_fft['n_iter_run']} matvecs, "
                      f"FEM {fem_time:.0f}s/FFT {fft_time:.0f}s)",
                      flush=True)
                if not r_fft["converged"]:
                    check(f"{geo_name} {n}^3 {op} Ev={ev:g} 收敛", False)
        # 谱截断下界观察：spectral vs sine 的差异记录（不判 PASS）
        r_sp = flib.fft_homogenize(chi, E_void=1e-4, solver="gmres",
                                   rtol=1e-7, operator="spectral")
        r_si = flib.fft_homogenize(chi, E_void=1e-4, solver="gmres",
                                   rtol=1e-7, operator="sine")
        _, m = compare_CH(f"{geo_name} {n}^3 FFT spectral vs sine",
                          r_sp["CH"], r_si["CH"])
        print(f"    [{geo_name} {n}^3] spectral vs sine: "
              f"Fro={m['Frobenius']}", flush=True)

print()
n_pass = sum(1 for _, ok in RESULTS if ok)
print(f"交叉验证测试：{n_pass}/{len(RESULTS)} 项通过")
out = os.path.join(HERE, "测试_交叉验证结果.csv")
import csv
with open(out, "w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(ROWS[0].keys()))
    writer.writeheader()
    writer.writerows(ROWS)
print(f"指标明细已写出：{out}")
if n_pass != len(RESULTS):
    sys.exit(1)
