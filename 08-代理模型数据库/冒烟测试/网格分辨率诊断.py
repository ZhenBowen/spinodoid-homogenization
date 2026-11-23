# -*- coding: utf-8 -*-
"""
停检点 C 诊断实验：极端密度下的网格分辨率效应。

背景：对标偏差呈系统模式——ρ=0.3 端复现值偏低 40~80%，ρ=0.7 端偏高
18~60%（层状/柱状硬向最重）。此前的 48/64/80 收敛研究只在 ρ=0.5 做过。
ρ=0.7 的空洞通道细，64³ 体素化可能部分封闭细通道 → 刚度虚高；
ρ=0.3 的细固体壁则可能被粗网格削弱。

取三个代表单胞（同一实现 seed=r0）在 n=64/80/96 三档计算 CH：
  DB1000 Isotropic ρ=0.3（n=64 基准 C11=0.0300）
  DB1400 Isotropic ρ=0.7（n=64 基准 C11=0.5417）
  DB1402 Columnar  ρ=0.7（n=64 基准 C11=0.6708，硬向）
判据：若 n=96 相对 n=64 的变化 >5%，网格离散为主因之一；<2% 可排除。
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

CASES = [
    # (名称, 排序域 theta, rho, 全局号, n64基准C11)
    ("DB1000_Iso_rho0.3", (90, 90, 90), 0.3, 1000, 0.0300),
    ("DB1400_Iso_rho0.7", (90, 90, 90), 0.7, 1400, 0.5417),
    ("DB1402_Col_rho0.7", (0, 30, 30), 0.7, 1402, 0.6708),
]


def main():
    lines = ["诊断：极端密度下的网格分辨率效应（同实现 seed=20261117+全局号*100）", ""]
    for name, theta, rho, gid, base64 in CASES:
        seed = 20261117 + gid * 100
        row = f"{name}: n=64 基准 C11={base64:.4f}"
        for n in (80, 96):
            chi = cell_lib.compute_solid_voxels(
                *theta, rho=rho, m=5, L=10.0, N=1000, seed=seed, res=n)
            started = time.perf_counter()
            result = hlib.homogenize_voxels(chi, side_length=1.0)
            seconds = time.perf_counter() - started
            c11 = result["CH"][0, 0]
            row += (f" | n={n}: C11={c11:.4f} "
                    f"({100 * (c11 - base64) / base64:+.1f}%, 孤岛={result['removed_island_voxels']}, "
                    f"{seconds:.0f}s)")
            print(row, flush=True)
        lines.append(row)
    out = os.path.join(HERE, "05_网格分辨率诊断.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("已写入", out)


if __name__ == "__main__":
    main()
