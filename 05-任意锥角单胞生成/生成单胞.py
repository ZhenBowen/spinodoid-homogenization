# -*- coding: utf-8 -*-
"""
旋节线单胞按需渲染工具（v2）。

批量生成已由 08-代理模型数据库/数据库计算.py 接管；本脚本保留用于
单点调试与论文定稿时按需挑代表单胞渲染 PNG。参数面板与角度列表
可直接改，运行即出图（SAVE_PLY=True 时另加同名 .ply）。

种子规则与 08 数据库的 r=0 对齐：第 i 组角度用 SEED + i*100，
因此此处渲染的单胞与数据库同参数的第 0 次实现是同一微结构。
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spinodal_cell_lib as lib

# ================== 参数面板 ==================
RHO = 0.5     # 密度
M = 5         # 域内波长个数（网格分辨率 = 5 * 25 = 125）
L = 10.0      # 域边长
N = 1000      # 波矢个数（v2 协议，与 08 数据库一致）

PREFIX = "Spinodal"               # 文件名固定前缀
ALPHA, BETA, GAMMA = 0.0, 0.0, 0.0  # 空间旋转角（度）
COLOR = "#4E9FE1"                 # 单胞颜色

SEED = 20261117   # 第 i 个单胞用 SEED + i*100（与 08 数据库 r=0 一一对应）
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "输出")

SAVE_PNG = True
SAVE_PLY = False   # 本轮先不出 PLY，需要时改 True
PAD_FILENAME = True  # 数字补零，保证文件名文本排序 = 数值排序
SHOW_WINDOW = False  # True 时逐个弹窗预览（需手动关闭才继续）

# ================== 角度列表 ==================
# 每行 (theta1, theta2, theta3)，单位度；写几行就生成几个单胞。
# 个别行想单独覆盖参数时，可改写字典行，例如 {"theta": (45, 30, 15), "rho": 0.6}
theta_combinations = [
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


def main():
    total = len(theta_combinations)
    failures = []

    for index, row in enumerate(theta_combinations):
        if isinstance(row, dict):
            theta = row["theta"]
            overrides = {key: value for key, value in row.items() if key != "theta"}
        else:
            theta, overrides = row, {}

        kwargs = dict(
            rho=RHO, m=M, L=L, N=N,
            alpha_deg=ALPHA, beta_deg=BETA, gamma_deg=GAMMA,
            prefix=PREFIX, color=COLOR,
            seed=None if SEED is None else SEED + index * 100,
            out_dir=OUT_DIR,
            save_png=SAVE_PNG, save_ply=SAVE_PLY,
            pad=PAD_FILENAME, show=SHOW_WINDOW,
        )
        kwargs.update(overrides)

        started = time.perf_counter()
        try:
            result = lib.generate_spinodal_cell(*theta, **kwargs)
        except Exception as exc:
            failures.append((theta, exc))
            print(f"[{index + 1}/{total}] theta={theta} 失败: {exc}")
            continue
        elapsed = time.perf_counter() - started

        outputs = [os.path.basename(p) for p in (result["png"], result["ply"]) if p]
        print(f"[{index + 1}/{total}] theta={theta} -> {', '.join(outputs)} "
              f"({result['n_points']} 点 / {result['n_faces']} 面, {elapsed:.1f} s)")

    if failures:
        print(f"\n{len(failures)} 个组合失败:")
        for theta, exc in failures:
            print(f"  {theta}: {exc}")
    else:
        print(f"\n全部 {total} 个单胞生成完毕，输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
