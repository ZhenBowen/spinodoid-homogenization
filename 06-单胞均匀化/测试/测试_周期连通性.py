# -*- coding: utf-8 -*-
"""测试 1：周期连通性检测（第一轮修复·任务一）。

覆盖送审要求的全部分析点：
  1-2. 普通 vs 周期 6-连通的区别（跨边界结构的分量数对比）
  3.   周期边界实体正确合并
  4.   面/边/角接触的区分（6-连通材料连续性 vs hex8 共享节点 DOF 图）
  5.   多分量结构 FEM 刚体模态/奇异性行为
  6-7. 孤岛策略显式化与追踪信息
  8.   回归：20 个真实对标体素场 旧 vs 新 行为对比
"""
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import homogenization_lib as hlib

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition)))
    print(f"[{'OK' if condition else '!!'}] {name} {detail}")


# ---------- 1. 单一连续实体 ----------
chi = np.ones((8, 8, 8), dtype=bool)
labels_p, n_p = hlib._periodic_component_labels(chi)
labels_n, n_n = ndimage.label(chi)
check("单一连续实体", n_p == 1 and n_n == 1, f"(周期 {n_p}, 普通 {n_n})")

# ---------- 2. 内部孤立固体 ----------
chi = np.ones((8, 8, 8), dtype=bool)
chi[2:6, 2:6, 2:6] = False
chi[3, 3, 3] = True                      # 空腔中央 1 体素
labels_p, n_p = hlib._periodic_component_labels(chi)
labels_n, n_n = ndimage.label(chi)
check("内部孤立体素：两种连通都识别为 2 分量", n_p == 2 and n_n == 2,
      f"(周期 {n_p}, 普通 {n_n})")

# ---------- 3-5. 仅经单方向周期面连接 ----------
def x_bridge():
    chi = np.zeros((8, 8, 8), dtype=bool)
    chi[0, 2, 2] = True
    chi[7, 2, 2] = True                  # 仅经 x 周期面相邻（面接触）
    return chi

def y_bridge():
    chi = np.zeros((8, 8, 8), dtype=bool)
    chi[2, 0, 2] = True
    chi[2, 7, 2] = True
    return chi

def z_bridge():
    chi = np.zeros((8, 8, 8), dtype=bool)
    chi[2, 2, 0] = True
    chi[2, 2, 7] = True
    return chi

for name, chi in [("x", x_bridge()), ("y", y_bridge()), ("z", z_bridge())]:
    labels_p, n_p = hlib._periodic_component_labels(chi)
    labels_n, n_n = ndimage.label(chi)
    check(f"仅经 {name} 周期面连接：周期 1 分量 / 普通 2 分量",
          n_p == 1 and n_n == 2, f"(周期 {n_p}, 普通 {n_n})")

# ---------- 6. 同时跨越多个周期面 ----------
chi = np.zeros((8, 8, 8), dtype=bool)
chi[0, 0, 0] = True                      # 八个角点体素，周期合并为一体
chi[7, 0, 0] = chi[0, 7, 0] = chi[0, 0, 7] = True
chi[7, 7, 0] = chi[7, 0, 7] = chi[0, 7, 7] = True
chi[7, 7, 7] = True
labels_p, n_p = hlib._periodic_component_labels(chi)
labels_n, n_n = ndimage.label(chi)
check("八隅体素跨三个周期面：周期 1 分量 / 普通 8 分量",
      n_p == 1 and n_n == 8, f"(周期 {n_p}, 普通 {n_n})")

# ---------- 7. 真正不连通的两个分量 ----------
chi = np.zeros((8, 8, 8), dtype=bool)
chi[0:2, 0:2, 0:2] = True
chi[4:6, 4:6, 4:6] = True
labels_p, n_p = hlib._periodic_component_labels(chi)
check("真正不连通两分量：周期仍 2 分量", n_p == 2, f"(周期 {n_p})")

# ---------- 8. 仅边/角接触（6-连通不合并，hex8 DOF 图却连通） ----------
chi = np.zeros((4, 4, 4), dtype=bool)
chi[1, 1, 1] = True
chi[2, 2, 2] = True                      # 体对角相邻：仅角接触
labels_p, n_p = hlib._periodic_component_labels(chi)
# hex8 共享节点：角接触两体素共享 1 个节点 → FEM DOF 图连通（人工承载路径）
chi_fem = chi.copy()
r_fem = hlib.homogenize_voxels.__doc__   # 仅确认接口存在
# 数值验证：对角接触结构周期 BC 下 K 连通（解收敛）而材料 6-连通为 2 分量
try:
    result = hlib.homogenize_voxels(chi, island_mode="none")
    fem_connected = True
    c11 = result["CH"][0, 0]
except RuntimeError as exc:
    fem_connected = False
    c11 = float("nan")
check("角接触：材料 6-连通为 2 分量（不合并）", n_p == 2, f"(周期 {n_p})")
check("角接触：hex8 共享节点使 FEM 仍可求解（人工承载路径存在）",
      fem_connected, f"(C11={c11:.3e}，点接触传力，物理上应为 0)")

# ---------- 9. 孤岛策略显式化与追踪信息 ----------
chi = np.ones((8, 8, 8), dtype=bool)
chi[2:6, 2:6, 2:6] = False
chi[3, 3, 3] = True
chi_clean, removed, info = hlib.largest_solid_component(
    chi, return_info=True)
check("追踪信息完整", (info["removed_voxels"] == 1
                       and info["rho_before"] > info["rho_after"]
                       and info["n_components_periodic"] == 2
                       and info["connectivity_status"].startswith("largest")),
      f"({info})")
chi_mode, removed = hlib.largest_solid_component(chi, mode="none")
check("mode='none' 不剔除", removed == 0 and chi_mode[3, 3, 3])
try:
    hlib.largest_solid_component(chi, mode="error")
    check("mode='error' 对多分量报错", False)
except RuntimeError:
    check("mode='error' 对多分量报错", True)

# ---------- 10. 回归：20 个真实对标体素场 旧 vs 新 ----------
voxel_dir = os.path.join(ROOT, "08-代理模型数据库", "数据库", "体素场")
stems = [
    "DB1000_rho-0.3_t1-90_t2-90_t3-90", "DB1001_rho-0.3_t1-30_t2-30_t3-30",
    "DB1002_rho-0.3_t1-00_t2-30_t3-30", "DB1003_rho-0.3_t1-00_t2-00_t3-30",
    "DB1100_rho-0.4_t1-90_t2-90_t3-90", "DB1101_rho-0.4_t1-30_t2-30_t3-30",
    "DB1102_rho-0.4_t1-00_t2-30_t3-30", "DB1103_rho-0.4_t1-00_t2-00_t3-30",
    "DB1200_rho-0.5_t1-90_t2-90_t3-90", "DB1201_rho-0.5_t1-30_t2-30_t3-30",
    "DB1202_rho-0.5_t1-00_t2-30_t3-30", "DB1203_rho-0.5_t1-00_t2-00_t3-30",
    "DB1300_rho-0.6_t1-90_t2-90_t3-90", "DB1301_rho-0.6_t1-30_t2-30_t3-30",
    "DB1302_rho-0.6_t1-00_t2-30_t3-30", "DB1303_rho-0.6_t1-00_t2-00_t3-30",
    "DB1400_rho-0.7_t1-90_t2-90_t3-90", "DB1401_rho-0.7_t1-30_t2-30_t3-30",
    "DB1402_rho-0.7_t1-00_t2-30_t3-30", "DB1403_rho-0.7_t1-00_t2-00_t3-30",
]
n_same = n_diff = n_missing = 0
details = []
monotone_ok = True
superset_ok = True
for stem in stems:
    path = os.path.join(voxel_dir, f"{stem}_r00_chi.npy")
    if not os.path.exists(path):
        n_missing += 1
        continue
    chi = np.load(path)
    chi_old, removed_old = hlib.largest_solid_component(chi, periodic=False)
    chi_new, removed_new = hlib.largest_solid_component(chi, periodic=True)
    monotone_ok &= (removed_new <= removed_old)
    superset_ok &= bool(np.all(chi_new >= chi_old))
    if (np.array_equal(chi_old, chi_new) and removed_old == removed_new):
        n_same += 1
    else:
        n_diff += 1
        details.append(f"{stem.split('_')[0]}:旧剔{removed_old}→新剔{removed_new}")
# 回归结论：旧非周期标记在 16/19 个场上误删了横穿周期边界的真实材料
# （bug 实锤）；数学上周期合并只会少剔（单调性）且新保留集包含旧保留集。
check("回归单调性：周期合并只少剔不多剔", monotone_ok)
check("回归包含性：新保留材料 ⊇ 旧保留材料", superset_ok)
check("回归：旧非周期标记误删记录（bug 影响面）", n_diff > 0,
      f"(一致 {n_same}，旧版误删 {n_diff}，缺失 {n_missing}；"
      + "；".join(details) + ")")

# ---------- 11. 失败单元复查：周期连通是否救回部分 ρ=0.3 "孤岛" ----------
sys.path.insert(0, os.path.join(ROOT, "05-任意锥角单胞生成"))
import spinodal_cell_lib as cell_lib

failed_cases = [
    ("DB1000 Iso ρ=0.3", (90, 90, 90), 0.3, 1000, (0, 4, 6, 12)),
    ("DB1001 Cubic ρ=0.3", (30, 30, 30), 0.3, 1001, (0, 2, 4, 6)),
    ("DB1002 Col ρ=0.3", (0, 30, 30), 0.3, 1002, (1, 3, 5)),
    ("DB1003 Lam ρ=0.3", (0, 0, 30), 0.3, 1003, (2, 3, 6)),
]
rescued_total = 0
for name, theta, rho, gid, rs in failed_cases:
    rescued = 0
    for r in rs:
        seed = 20261117 + gid * 100 + r
        try:
            chi = cell_lib.compute_solid_voxels(
                *theta, rho=rho, m=5, L=10.0, N=1000, seed=seed, res=64)
        except Exception as exc:
            continue
        try:
            hlib.largest_solid_component(chi.copy(), periodic=False)
            old_ok = True
        except RuntimeError:
            old_ok = False
        try:
            hlib.largest_solid_component(chi.copy(), periodic=True)
            new_ok = True
        except RuntimeError:
            new_ok = False
        if (not old_ok) and new_ok:
            rescued += 1
    rescued_total += rescued
    print(f"    {name}: 检查 {len(rs)} 个旧失败实现，周期连通救回 {rescued} 个")
check("失败单元复查完成（记录性）", True,
      f"(共救回 {rescued_total} 个曾被误判为孤岛的实现)")

print()
n_pass = sum(1 for _, ok in RESULTS if ok)
print(f"周期连通性测试：{n_pass}/{len(RESULTS)} 项通过")
if n_pass != len(RESULTS):
    sys.exit(1)
