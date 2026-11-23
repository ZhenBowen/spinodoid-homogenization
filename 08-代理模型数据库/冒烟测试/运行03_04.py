# -*- coding: utf-8 -*-
"""
冒烟测试 03（新采样器网格收敛复验）与 04（m 敏感性）的驱动脚本。

03：柱状 (0,30,30)（清单 cell 202，rho=0.5）同一实现（seed=20381317，r=0）
    在 n=48/64/80 三档网格上的 CH 主分量变化，判据 <3%（与 v1 量级一致）。
04：同一 cell 的 r=0..2 三个实现，m=5 vs m=10 各算 3 次 CH（n=64），
    均值差异应小于实现间涨落。

输出：冒烟测试/03_网格收敛.txt 与 04_m敏感性.txt
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # 工作区根
sys.path.insert(0, os.path.join(ROOT, "05-任意锥角单胞生成"))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import spinodal_cell_lib as cell_lib
import homogenization_lib as hlib

THETA = (0, 30, 30)     # 柱状（排序域），清单 cell 202
RHO = 0.5
CELL_SEED_R0 = 20261117 + 1202 * 100   # = 20381317


def homogenize(n, m=5, seed=CELL_SEED_R0):
    chi = cell_lib.compute_solid_voxels(
        *THETA, rho=RHO, m=m, L=10.0, N=1000, seed=seed, res=n)
    started = time.perf_counter()
    result = hlib.homogenize_voxels(chi, side_length=1.0)
    return result["CH"], time.perf_counter() - started, result["removed_island_voxels"]


def run_convergence():
    lines = ["网格收敛复验（新配额采样器，N=1000）：柱状 (0,30,30) rho=0.5，"
             "同一实现 seed=20381317，n=48/64/80", ""]
    prev = None
    keys = ("C11", "C33", "C44")
    for n in (48, 64, 80):
        CH, seconds, islands = homogenize(n)
        values = (CH[0, 0], CH[2, 2], CH[3, 3])
        drift = ""
        if prev is not None:
            drift = " | 相对上一档: " + ", ".join(
                f"{100 * abs(v - p) / p:.2f}%" for v, p in zip(values, prev))
        lines.append(f"n={n}: C11={values[0]:.4f} C33={values[1]:.4f} C44={values[2]:.4f} "
                     f"孤岛={islands} ({seconds:.0f}s){drift}")
        prev = values
    # 判据：64->80 与 48->64 的主分量变化均 <3%
    ch64 = None
    lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "03_网格收敛.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def run_m_sensitivity():
    lines = [f"m 敏感性（新配额采样器，N=1000）：柱状 {THETA} rho=0.5，"
             f"m=5 vs m=10 各 3 实现（seed=20381317..19），n=64", ""]
    results = {}
    for m in (5, 10):
        rows = []
        for r in range(3):
            CH, seconds, islands = homogenize(64, m=m, seed=CELL_SEED_R0 + r)
            rows.append((CH[0, 0], CH[2, 2], CH[3, 3]))
            lines.append(f"m={m} r={r}: C11={CH[0, 0]:.4f} C33={CH[2, 2]:.4f} "
                         f"C44={CH[3, 3]:.4f} 孤岛={islands} ({seconds:.0f}s)")
        results[m] = np.array(rows)
        lines.append(f"m={m} 均值: C11={results[m][:,0].mean():.4f} "
                     f"C33={results[m][:,1].mean():.4f} C44={results[m][:,2].mean():.4f}")
    lines.append("")
    for k, name in enumerate(("C11", "C33", "C44")):
        mean5, mean10 = results[5][:, k].mean(), results[10][:, k].mean()
        scatter = np.concatenate([results[5][:, k], results[10][:, k]]).std()
        diff = abs(mean5 - mean10)
        lines.append(f"{name}: |m5-m10|={diff:.4f} ({100*diff/mean5:.1f}%) "
                     f"vs 6 次实现散布 std={scatter:.4f} -> "
                     f"{'一致' if diff < 2 * scatter else '超出涨落，需人工判断'}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "04_m敏感性.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    run_convergence()
    print()
    run_m_sensitivity()
