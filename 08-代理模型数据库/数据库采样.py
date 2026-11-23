# -*- coding: utf-8 -*-
"""
生成代理模型数据库的 500 单胞采样清单（步骤 2）。

设计（见同目录 方案.md §3）：
  - 每 ρ 100 组 = 15 锚点（§3.1 顺序，前 4 个为论文四经典类、兼对标）+ 85 LHS；
  - LHS 于 [0,90]^3 一套共享（种子 20261117，可复现），取整、组内排序、
    与锚点及彼此去重（不够就补采）；
  - theta 一律排序为 t1<=t2<=t3，cell_id = rho_index*100 + 组内序号
    （锚点 0..14，LHS 15..99），全局号 = 1000 + cell_id；
  - seed(r) = 20261117 + 全局号*100 + r。

运行输出 采样清单/500单胞清单.csv，并打印分类统计与锚点表。
"""

import csv
import os

import numpy as np
from scipy.stats import qmc

HERE = os.path.dirname(os.path.abspath(__file__))

# ================== 参数面板 ==================
RHO_LEVELS = [0.3, 0.4, 0.5, 0.6, 0.7]
N_LHS = 85
LHS_SEED = 20261117
BASE_SEED = 20261117
GLOBAL_OFFSET = 1000   # 数据库全局号从 1000 起，与 v1 的 0..25 永不冲突
# ==============================================

OUT_DIR = os.path.join(HERE, "采样清单")
OUT_CSV = os.path.join(OUT_DIR, "500单胞清单.csv")

# 15 个锚点（方案 §3.1 顺序；theta 已排序 t1<=t2<=t3；前 4 个兼对标）
ANCHORS = [
    ((90, 90, 90), "锚点-对标"),   # Isotropic
    ((30, 30, 30), "锚点-对标"),   # Cubic
    ((0, 30, 30), "锚点-对标"),    # Columnar（论文 (30,30,0) 排序后）
    ((0, 0, 30), "锚点-对标"),     # Lamellar（论文 (30,0,0) 排序后）
    ((0, 0, 45), "锚点"),
    ((0, 0, 60), "锚点"),
    ((0, 0, 90), "锚点"),
    ((0, 45, 45), "锚点"),
    ((0, 60, 60), "锚点"),
    ((0, 75, 75), "锚点"),
    ((15, 15, 15), "锚点"),
    ((45, 45, 45), "锚点"),
    ((60, 60, 60), "锚点"),
    ((0, 45, 90), "锚点"),
    ((15, 30, 60), "锚点"),
]

CSV_COLUMNS = ["cell_id", "全局号", "rho", "theta1", "theta2", "theta3",
               "类别", "stem", "seed_r0"]


def build_stem(global_id, rho, theta):
    """方案 §4：DB{全局号:04d}_rho-{rho:g}_t1-{:02d}_t2-{:02d}_t3-{:02d}。"""
    return (f"DB{global_id:04d}_rho-{rho:g}"
            f"_t1-{theta[0]:02d}_t2-{theta[1]:02d}_t3-{theta[2]:02d}")


def sample_lhs_points():
    """一套共享的 85 个 LHS 整数角度组（排序、去重、避开锚点）。

    连续 LHS 值取整后可能与锚点或彼此撞车（概率低），撞车即补采，
    直至集齐 85 个唯一组合。
    """
    anchor_set = {theta for theta, _ in ANCHORS}
    sampler = qmc.LatinHypercube(d=3, seed=LHS_SEED)
    collected = []
    seen = set(anchor_set)
    batch = N_LHS + 20
    while len(collected) < N_LHS:
        points = np.rint(sampler.random(batch) * 90.0).astype(int)
        for row in points:
            theta = tuple(sorted(int(v) for v in row))
            if theta not in seen:
                collected.append(theta)
                seen.add(theta)
                if len(collected) == N_LHS:
                    break
        batch = 20   # 后续只小批补采
    return collected


def main():
    lhs_points = sample_lhs_points()
    rows = []
    for rho_index, rho in enumerate(RHO_LEVELS):
        for group_index in range(100):
            if group_index < len(ANCHORS):
                theta, category = ANCHORS[group_index]
            else:
                theta, category = lhs_points[group_index - len(ANCHORS)], "LHS"
            cell_id = rho_index * 100 + group_index
            global_id = GLOBAL_OFFSET + cell_id
            rows.append({
                "cell_id": cell_id,
                "全局号": global_id,
                "rho": rho,
                "theta1": theta[0], "theta2": theta[1], "theta3": theta[2],
                "类别": category,
                "stem": build_stem(global_id, rho, theta),
                "seed_r0": BASE_SEED + global_id * 100,
            })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # 完整性自检：cell_id 唯一、全局号唯一、theta 排序、总数 500
    ids = [r["cell_id"] for r in rows]
    globals_ = [r["全局号"] for r in rows]
    assert len(set(ids)) == 500 and len(set(globals_)) == 500
    assert all(r["theta1"] <= r["theta2"] <= r["theta3"] for r in rows)
    n_anchor = sum(1 for r in rows if r["类别"].startswith("锚点"))
    n_benchmark = sum(1 for r in rows if r["类别"] == "锚点-对标")
    print(f"清单已写入: {OUT_CSV}")
    print(f"共 {len(rows)} 行 | 锚点 {n_anchor}（其中对标 {n_benchmark}）| LHS {len(rows) - n_anchor}")
    print(f"全局号范围: {min(globals_)}..{max(globals_)}")
    print("锚点预览:")
    for r in rows[:15]:
        print(f"  cell {r['cell_id']:03d}  {r['stem']}  {r['类别']}")


if __name__ == "__main__":
    main()
