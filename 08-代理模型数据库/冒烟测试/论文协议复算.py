# -*- coding: utf-8 -*-
"""
停检点 C 决定性诊断：按论文 SI S1.2 的原协议复算一个各向同性单胞。

论文协议（SI S1.2）：单位立方、κ=100（即每边约 15.9 个波长，m=κL/2π）、
100³ 体素网格、N=1000、15 次实现取均值。本实验跑 3 个实现（种子延续
数据库规则），与我们的数据库协议（m=5、64³）同点对比：

  Isotropic ρ=0.5，我们 m=5/n=64 的 15 实现均值 C11 = 0.2122

判读：
  - 若 κ=100/n=100 的均值 ≈ 0.21 → m 与网格不影响均值，
    对标偏差只能来自"参考读图值错误"或"论文实现细节差异"；
  - 若 ≈ 0.165（精读值）→ 每箱波长数 m 系统性影响均值，数据库协议需修订。

内存注意：n=100³ 单进程峰值 ~8-10GB，必须独占运行。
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

KAPPA_PAPER = 100.0          # 论文 κ
M_PAPER = KAPPA_PAPER / (2 * np.pi)   # ≈ 15.915（单位立方上每边波长数）
N_GRID = 100                 # 论文 100³ 网格
REALIZATIONS = 3
SEED_R0 = 20261117 + 1200 * 100   # DB1200（Iso ρ=0.5）的 r=0 种子


def main():
    lines = [f"论文协议复算：Isotropic ρ=0.5，单位立方 κ=100（m={M_PAPER:.3f}），"
             f"{N_GRID}³ 网格，N=1000，{REALIZATIONS} 实现", ""]
    values = []
    for r in range(REALIZATIONS):
        started = time.perf_counter()
        chi = cell_lib.compute_solid_voxels(
            90, 90, 90, rho=0.5, m=M_PAPER, L=1.0, N=1000,
            seed=SEED_R0 + r, res=N_GRID)
        result = hlib.homogenize_voxels(chi, side_length=1.0)
        c11 = result["CH"][0, 0]
        c44 = result["CH"][3, 3]
        values.append((c11, c44))
        lines.append(f"r={r}: C11={c11:.4f} C44={c44:.4f} "
                     f"孤岛={result['removed_island_voxels']} "
                     f"({time.perf_counter() - started:.0f}s)")
        print(lines[-1], flush=True)
    mean = np.mean(values, axis=0)
    lines.append("")
    lines.append(f"均值: C11={mean[0]:.4f} C44={mean[1]:.4f}")
    lines.append("对照: 我们 m=5/n=64 的 15 实现均值 C11=0.2122；"
                 "论文 Fig 3b 粗读 0.23 / 精读 0.165")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "06_论文协议复算.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
