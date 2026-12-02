# -*- coding: utf-8 -*-
"""修改前后对比：旧（非周期剪裁）vs 新（周期剪裁）对 FEM CH 的实际影响。

取周期连通修复中误删最重的三个对标单胞（DB1203 旧剔312、DB1201 旧剔268、
DB1200 旧剔156 个体素，新剪裁均不再剔除或大幅少剔）。
"""
import os
import sys

import numpy as np

ROOT = r"D:\Academic_Workspace\01-Projects\03-竞赛与大创\轻质高刚度-翟怡静\01-旋节线单胞可视化"
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))
import homogenization_lib as hlib

VOX = os.path.join(ROOT, "08-代理模型数据库", "数据库", "体素场")
CELLS = [
    ("DB1203 层状 ρ=0.5", "DB1203_rho-0.5_t1-00_t2-00_t3-30"),
    ("DB1201 立方 ρ=0.5", "DB1201_rho-0.5_t1-30_t2-30_t3-30"),
    ("DB1200 各向同性 ρ=0.5", "DB1200_rho-0.5_t1-90_t2-90_t3-90"),
    ("DB1000 各向同性 ρ=0.3", "DB1000_rho-0.3_t1-90_t2-90_t3-90"),
]

print("单胞 | 旧剔体素 | 新剔体素 | CH 主分量 旧→新（相对变化）")
for name, stem in CELLS:
    chi = np.load(os.path.join(VOX, f"{stem}_r00_chi.npy"))
    chi_old, rem_old = hlib.largest_solid_component(chi, periodic=False)
    chi_new, rem_new = hlib.largest_solid_component(chi, periodic=True)
    r_old = hlib.homogenize_voxels(chi_old)
    r_new = hlib.homogenize_voxels(chi_new)
    parts = []
    for comp, (i, j) in {"C11": (0, 0), "C22": (1, 1), "C33": (2, 2),
                         "C44": (3, 3), "C66": (5, 5)}.items():
        a, b = r_old["CH"][i, j], r_new["CH"][i, j]
        parts.append(f"{comp}:{a:.4f}→{b:.4f}({(b / a - 1) * 100:+.2f}%)")
    print(f"{name} | {rem_old} | {rem_new} | " + " ".join(parts), flush=True)
