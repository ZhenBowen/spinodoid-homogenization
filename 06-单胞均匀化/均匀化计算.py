# -*- coding: utf-8 -*-
"""
旋节线单胞均匀化单点调试脚本（v2）。

**批量计算已被 08-代理模型数据库/数据库计算.py 取代（多进程、断点续跑、
500 单胞清单），本脚本仅保留作单点调试**：改参数面板与角度列表后运行，
对每组角度做 1 次完整的"体素场 -> CH -> CSV -> 弹性曲面 PNG"链路。

用法：改下面的参数面板和角度列表，直接运行本文件即可。
文件命名与 05-任意锥角单胞生成 的单胞 PNG 共用同一 stem，跨环节同序对应。
"""

import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "05-任意锥角单胞生成"))

import spinodal_cell_lib as cell_lib
import homogenization_lib as hlib

# ================== 参数面板 ==================
E_SOLID, NU_SOLID = 1.0, 0.3    # 基体材料（论文取值，结果无量纲）
VOXEL_N = 64                    # 均匀化网格边长（每轴向体素数；64 即每波长 12.8 体素）
REALIZATIONS = 1                # 调试用单次实现（论文协议 15 次由 08 执行）

RHO = 0.5                       # 与 05 保持一致
M = 5
L = 10.0
N_WAVES = 1000                  # v2 协议（论文 S1.2）

# 第 i 个单胞第 r 次实现用 SEED + i*100 + r（与 08 数据库同公式；
# v1 的 26 组即全局号 0..25，数据库从 1000 起，永不冲突）
SEED = 20261117

PREFIX = "Spinodal"
SAVE_VOXELS = True              # 体素场 .npy 存档（每件约 0.26 MB）

# 与 05-任意锥角单胞生成/生成单胞.py 完全一致的 26 组角度
THETA_LIST = [
    # 1. 各向同性 (无限制)
    (90, 90, 90),

    # 2. 立方类及其邻近过渡
    (30, 30, 30),
    (15, 15, 15),
    (45, 45, 45),

    # 3. 柱状类 (两个角大，一个角为0) 及其向全向的过渡
    (30, 30, 0),
    (45, 45, 0),
    (60, 60, 0),
    (75, 75, 0),
    (90, 90, 0),

    # 4. 层状类 (一个角大，两个角为0) 及其向全向的过渡
    (30, 0, 0),
    (45, 0, 0),
    (60, 0, 0),
    (90, 0, 0),

    # 5. 从柱状向层状过渡 (固定 theta1=30，变化 theta2, theta3)
    (30, 15, 0),

    # 6. 其他中间过渡形态
    (45, 30, 0),
    (60, 30, 0),
    (45, 30, 15),
    (60, 45, 0),
    (60, 15, 0),
    (75, 30, 0),
    (75, 45, 15),
    (60, 30, 15),
    (75, 30, 15),
    (90, 30, 0),
    (90, 45, 0),
    (90, 60, 0)
]
# ==============================================

OUT_DIR = os.path.join(HERE, "结果")
SURFACE_DIR = os.path.join(OUT_DIR, "弹性曲面")
VOXEL_DIR = os.path.join(OUT_DIR, "体素场")
CSV_PATH = os.path.join(OUT_DIR, "均匀化汇总.csv")

VOIGT_UPPER = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2),
               (3, 3), (4, 4), (5, 5))

CSV_COLUMNS = (
    ["stem", "theta1", "theta2", "theta3", "rho", "m", "N_waves",
     "voxel_n", "seed", "realization"]
    + [f"c{i + 1}{j + 1}" for i, j in VOIGT_UPPER]
    + ["E_max", "E_max_theta_deg", "E_max_phi_deg",
       "E_min", "E_min_theta_deg", "E_min_phi_deg",
       "anisotropy_ratio", "iterations", "status"]
)


def process_one(index, theta, realization):
    seed = None if SEED is None else SEED + index * 100 + realization
    stem = cell_lib.build_basename(theta, RHO, M, PREFIX, pad=True)

    chi = cell_lib.compute_solid_voxels(
        *theta, rho=RHO, m=M, L=L, N=N_WAVES, seed=seed, res=VOXEL_N
    )
    started = time.perf_counter()
    result = hlib.homogenize_voxels(
        chi, E_solid=E_SOLID, nu_solid=NU_SOLID, side_length=1.0
    )
    elapsed = time.perf_counter() - started

    CH = result["CH"]
    E_grid, TH, PH = hlib.directional_young_modulus(CH)
    extrema = hlib.youngs_extrema(E_grid, TH, PH)

    if SAVE_VOXELS:
        np_path = os.path.join(VOXEL_DIR, stem + "_chi.npy")
        cell_lib.np.save(np_path, chi)

    surface_path = os.path.join(SURFACE_DIR, stem + "_Esurface.png")
    info_lines = [
        f"theta1: {theta[0]:g} deg",
        f"theta2: {theta[1]:g} deg",
        f"theta3: {theta[2]:g} deg",
        f"rho: {RHO:g}   m: {M:g}   n: {VOXEL_N}",
        f"E_max: {extrema['E_max']:.4f} "
        f"(theta {extrema['E_max_theta_deg']:.0f}, phi {extrema['E_max_phi_deg']:.0f})",
        f"E_min: {extrema['E_min']:.4f} "
        f"(theta {extrema['E_min_theta_deg']:.0f}, phi {extrema['E_min_phi_deg']:.0f})",
    ]
    hlib.render_youngs_surface(E_grid, TH, PH, surface_path, info_lines=info_lines)

    row = {
        "stem": stem,
        "theta1": theta[0], "theta2": theta[1], "theta3": theta[2],
        "rho": RHO, "m": M, "N_waves": N_WAVES,
        "voxel_n": VOXEL_N,
        "seed": "" if seed is None else seed,
        "realization": realization,
        **{f"c{i + 1}{j + 1}": f"{CH[i, j]:.6f}" for i, j in VOIGT_UPPER},
        "E_max": f"{extrema['E_max']:.6f}",
        "E_max_theta_deg": f"{extrema['E_max_theta_deg']:.1f}",
        "E_max_phi_deg": f"{extrema['E_max_phi_deg']:.1f}",
        "E_min": f"{extrema['E_min']:.6f}",
        "E_min_theta_deg": f"{extrema['E_min_theta_deg']:.1f}",
        "E_min_phi_deg": f"{extrema['E_min_phi_deg']:.1f}",
        "anisotropy_ratio": f"{extrema['E_max'] / extrema['E_min']:.4f}",
        "iterations": max(result["iterations"]),
        "status": ("OK"
                   if result["removed_island_voxels"] == 0
                   else f"OK (剔除孤岛 {result['removed_island_voxels']} 体素)"),
    }
    return row, elapsed


def main():
    os.makedirs(SURFACE_DIR, exist_ok=True)
    os.makedirs(VOXEL_DIR, exist_ok=True)
    write_header = not os.path.exists(CSV_PATH)

    total = len(THETA_LIST) * REALIZATIONS
    done = 0
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            handle.flush()

        for index, theta in enumerate(THETA_LIST):
            for realization in range(REALIZATIONS):
                done += 1
                try:
                    row, elapsed = process_one(index, theta, realization)
                except Exception as exc:
                    row = {key: "" for key in CSV_COLUMNS}
                    row.update({"theta1": theta[0], "theta2": theta[1],
                                "theta3": theta[2], "status": f"失败: {exc}"})
                    elapsed = 0.0
                writer.writerow(row)
                handle.flush()

                if row["status"] == "OK":
                    print(f"[{done}/{total}] {row['stem']} "
                          f"C11={row['c11']} Emax/Emin={row['anisotropy_ratio']} "
                          f"({elapsed:.0f} s)")
                else:
                    print(f"[{done}/{total}] theta={theta} {row['status']}")

    print(f"\n完成，汇总表: {CSV_PATH}")


if __name__ == "__main__":
    main()
