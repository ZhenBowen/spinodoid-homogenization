# -*- coding: utf-8 -*-
"""
停检点 C 决定性诊断 2：用论文协议（κ=100、100³ 网格、N=1000、单位立方）
复算数字化对标中 FAIL 最重的三个点，判定偏差归因（管线 vs 协议 m）。

背景（2026-11-19 WebPlotDigitizer 数字化对标后）：
  主分量 32/40 PASS；FAIL 呈系统模式——低密度端（ρ=0.3 复现偏低 10~30%）
  与软方向分量（Lamellar C11 偏低 20~26%、Columnar C33 偏低 13~22%）。
  已知 ρ=0.5 Iso 的论文协议复算 C11=0.2276 ≈ 数字化值 0.2340（-2.7%），
  而 m=5/n=64 为 0.2122（-9.3%）→ 特征尺寸效应嫌疑最大。

三个复算点（种子延续数据库规则 seed=20261117+全局号*100+r）：
  DB1000 Iso ρ=0.3  (90,90,90)：数字化 C11=0.0334，我们 m=5 均值 0.0264（-20.8%）
  DB1002 Col ρ=0.3  (0,30,30)：数字化论文取向 C33=0.0942 ↔ 排序域 C11，
                        我们 m=5 置换后 0.0734（-22.1%）
  DB1403 Lam ρ=0.7  (0,0,30)：数字化论文取向 C11=0.326 ↔ 排序域 C33，
                        我们 m=5 置换后 0.2623（-19.5%）

判读：
  - 若复算值落到数字化值 ±8% 内 → 管线正确，偏差来自协议（m 特征尺寸
    + 网格），数据库按方案维持 m=5 并在论文中注明即可；
  - 若复算值仍显著偏离数字化值 → 管线与论文实现存在实质差异，需再查。

内存注意：n=100³ 单进程峰值 ~8-10GB，必须独占顺序运行（7 单元约 45-60 分钟）。
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "05-任意锥角单胞生成"))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import spinodal_cell_lib as cell_lib
import homogenization_lib as hlib

KAPPA_PAPER = 100.0
M_PAPER = KAPPA_PAPER / (2 * np.pi)   # ≈ 15.915
N_GRID = 100
BASE_SEED = 20261117

# (名称, 排序域 theta, rho, 全局号, 实现数, 数字化论文值(论文取向), 排序域对应分量)
CASES = [
    ("DB1000_Iso_rho0.3", (90, 90, 90), 0.3, 1000, 3,
     {"C11": 0.0334}, "C11"),
    ("DB1002_Col_rho0.3", (0, 30, 30), 0.3, 1002, 2,
     {"C11(排序域)↔论文C33": 0.0942, "C66(排序域)↔论文C66": 0.0008}, "C11"),
    ("DB1403_Lam_rho0.7", (0, 0, 30), 0.7, 1403, 2,
     {"C33(排序域)↔论文C11": 0.3260, "C22(排序域)↔论文C22": 0.6797}, "C33"),
]

VOIGT_DIAG = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 3), (4, 4), (5, 5)]
VOIGT_NAME = ["C11", "C22", "C33", "C12", "C13", "C23", "C44", "C55", "C66"]


def main():
    lines = ["论文协议复算 2：三个最重 FAIL 点（κ=100、100³、N=1000、单位立方）", ""]
    for name, theta, rho, gid, n_r, ref_note, key in CASES:
        lines.append(f"== {name}  数字化参考: {ref_note}")
        print(lines[-1], flush=True)
        values = []
        for r in range(n_r):
            started = time.perf_counter()
            chi = cell_lib.compute_solid_voxels(
                *theta, rho=rho, m=M_PAPER, L=1.0, N=1000,
                seed=BASE_SEED + gid * 100 + r, res=N_GRID)
            result = hlib.homogenize_voxels(chi, side_length=1.0)
            CH = result["CH"]
            comp = " ".join(
                f"{nm}={CH[i, j]:.4f}" for (i, j), nm in zip(VOIGT_DIAG, VOIGT_NAME))
            ki, kj = dict(zip(VOIGT_NAME, VOIGT_DIAG))[key]
            values.append(CH[ki, kj])
            lines.append(f"  r={r}: {comp} 孤岛={result['removed_island_voxels']} "
                         f"({time.perf_counter() - started:.0f}s)")
            print(lines[-1], flush=True)
        mean = float(np.mean(values))
        ref = list(ref_note.values())[0]
        dev = (mean - ref) / ref
        lines.append(f"  均值 {key}={mean:.4f} vs 数字化 {ref:.4f} "
                     f"({dev * 100:+.1f}%)")
        print(lines[-1], flush=True)
        lines.append("")
    out = os.path.join(HERE, "07_论文协议复算2.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("已写入", out)


if __name__ == "__main__":
    main()
