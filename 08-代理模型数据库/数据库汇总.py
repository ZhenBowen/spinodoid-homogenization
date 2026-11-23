# -*- coding: utf-8 -*-
"""
数据库汇总交付（步骤 5 使用；本步骤 1 只建骨架 + 置换对称工具函数）。

合并 数据库/分块/ 全部 500 个 cell（对标 cell 的 15 次实现取前 5 次，
与批产 R=5 口径一致）：
  - 数据库/数据库明细.csv   2500 行（500 × r0..4，逐实现全分量）
  - 数据库/数据库汇总.csv   500 行（21 分量 mean±std + 均值 CH 的 E 统计）
  - 数据库/完整刚度矩阵.npz (500, 5, 6, 6) + 元数据

置换对称工具 permute_ch()：数据库只存排序域 (t1<=t2<=t3)，查询任意顺序
theta 时先在本函数换轴（Voigt 法向分量随轴置换、剪切随轴对置换）。
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ================== 参数面板 ==================
CHUNK_DIR = os.path.join(HERE, "数据库", "分块")
LIST_CSV = os.path.join(HERE, "采样清单", "500单胞清单.csv")
DB_DIR = os.path.join(HERE, "数据库")
R_DATABASE = 5   # 数据库口径：每 cell 取 r=0..4（对标 cell 的 15 次取前 5）
# ==============================================

# Voigt 剪切分量下标 <-> 轴对：3=(23), 4=(13), 5=(12)（轴 0,1,2 = x,y,z）
_PAIR_OF_INDEX = {3: (1, 2), 4: (0, 2), 5: (0, 1)}
_INDEX_OF_PAIR = {pair: index for index, pair in _PAIR_OF_INDEX.items()}


def _shear_index(axis_a, axis_b):
    return _INDEX_OF_PAIR[tuple(sorted((axis_a, axis_b)))]


def permute_ch(sorted_ch, sorted_theta, target_theta):
    """把排序域 (t1<=t2<=t3) 的 6x6 CH 换到 target_theta 的轴顺序。

    sorted_theta 与 target_theta 必须互为排列（同组数值）。设新轴 k 上的
    锥角 = target_theta[k]，它对应 sorted 域的某根轴 p(k)，则：
    法向分量 C'[i,j] = C[p(i), p(j)]；剪切分量 C'[(ab),(cd)] =
    C[(p(a)p(b)), (p(c)p(d))]（轴对映射到 Voigt 剪切下标）。

    注：theta 含重复值时（如 (0,30,30)），等值轴的对应关系不唯一，
    任选一种都成立（两者恰差 target 自身的一根对称轴，对代理模型统计
    等价）；本实现按数值贪心匹配，结果确定可复现。
    """
    sorted_ch = np.asarray(sorted_ch, dtype=float)
    if sorted(sorted_theta) != sorted(target_theta):
        raise ValueError("sorted_theta 与 target_theta 必须是同一组数值的排列。")

    # order[k] = 新轴 k 对应的 sorted 域轴号（等值轴贪心匹配）
    used = [False] * 3
    order = []
    for value in target_theta:
        for candidate in range(3):
            if not used[candidate] and sorted_theta[candidate] == value:
                order.append(candidate)
                used[candidate] = True
                break

    out = np.empty((6, 6))
    for i in range(3):                       # 法向 x 法向
        for j in range(3):
            out[i, j] = sorted_ch[order[i], order[j]]
    for i in range(3):                       # 法向 x 剪切
        for k, (a, b) in _PAIR_OF_INDEX.items():
            value = sorted_ch[order[i], _shear_index(order[a], order[b])]
            out[i, k] = value
            out[k, i] = value
    for k, (a, b) in _PAIR_OF_INDEX.items():  # 剪切 x 剪切
        for m, (c, d) in _PAIR_OF_INDEX.items():
            out[k, m] = sorted_ch[_shear_index(order[a], order[b]),
                                  _shear_index(order[c], order[d])]
    return out


def main():
    # TODO(步骤 5)：合并分块、mean±std、明细/汇总 CSV、npz、README 收尾
    raise NotImplementedError("骨架：步骤 5 完成实现与运行")


if __name__ == "__main__":
    main()
