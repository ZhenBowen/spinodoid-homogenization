# -*- coding: utf-8 -*-
"""
弹性曲面交互视图生成脚本：双击即开的 HTML，浏览器里鼠标拖动旋转查看。

输出两类文件（互为补充）：
  A. 弹性曲面-交互总览.html —— plotly 单文件，装下全部 26 个弹性曲面，
     底部滑块 / 左上下拉菜单按 theta 顺序切换（与单胞 PNG 同序），
     颜色范围全局统一，跨单胞可比；
  B. {stem}_Esurface.html —— pyvista 导出的逐单胞页面，与同名 PNG 同网格同色带。

完整 6x6 刚度矩阵从体素场重算（CSV 只存了 9 个正交分量，缺法向-剪切耦合项），
结果缓存到 完整刚度矩阵.npz，改导出参数重跑时不必再算 FEM。
"""

import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "05-任意锥角单胞生成"))

import homogenization_lib as hlib
import spinodal_cell_lib as cell_lib

# ================== 参数面板 ==================
GEN_OVERVIEW = True    # A: plotly 单文件总览
GEN_PER_CELL = True    # B: pyvista 逐单胞页面

OVERVIEW_GRID = (81, 161)   # 总览用球面网格 (n_theta, n_phi)，控制文件体积
CELL_GRID = (181, 361)      # 单页用网格，与 PNG 一致

# 基体参数（与 均匀化计算.py 保持一致）
E_SOLID, NU_SOLID = 1.0, 0.3
VOXEL_N = 64

RESULT_DIR = os.path.join(HERE, "结果")
OUT_DIR = os.path.join(RESULT_DIR, "弹性曲面-交互")
CSV_PATH = os.path.join(RESULT_DIR, "均匀化汇总.csv")
CACHE_PATH = os.path.join(RESULT_DIR, "完整刚度矩阵.npz")
# ==============================================


def read_rows():
    """读汇总 CSV。兼容 utf-8-sig 与 GBK（CSV 若被 Excel 以 ANSI 另存会变 GBK）。"""
    for encoding in ("utf-8-sig", "gbk"):
        try:
            with open(CSV_PATH, encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"无法解码 {CSV_PATH}（尝试过 utf-8 与 GBK）")


def load_stiffness_matrices(rows):
    """取全部单胞的完整 6x6 CH：优先用缓存，否则从体素场重算 FEM。"""
    stems = np.array([row["stem"] for row in rows])
    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH, allow_pickle=True)
        if np.array_equal(cache["stems"], stems):
            print("使用刚度缓存（完整刚度矩阵.npz），跳过 FEM 重算")
            return cache["CH"]

    matrices = []
    for index, row in enumerate(rows):
        chi = np.load(os.path.join(RESULT_DIR, "体素场", row["stem"] + "_chi.npy"))
        started = time.perf_counter()
        result = hlib.homogenize_voxels(
            chi, E_solid=E_SOLID, nu_solid=NU_SOLID, side_length=1.0
        )
        matrices.append(result["CH"])
        print(f"  [{index + 1}/{len(rows)}] FEM 重算 {row['stem']}"
              f" ({time.perf_counter() - started:.0f} s)", flush=True)
    matrices = np.array(matrices)
    np.savez(CACHE_PATH, stems=stems, CH=matrices)
    return matrices


def surface_arrays(CH, grid):
    """球面网格上的径向曲面坐标与 E 值（坐标 = E * n）。"""
    E, TH, PH = hlib.directional_young_modulus(CH, *grid)
    n1 = np.sin(TH) * np.cos(PH)
    n2 = np.sin(TH) * np.sin(PH)
    n3 = np.cos(TH)
    # 显示 4 位小数足够，同时把 HTML 体积压到 ~10 MB 量级
    return (np.round(E * n1, 4), np.round(E * n2, 4),
            np.round(E * n3, 4), np.round(E, 4))


def short_label(row):
    return (f"({float(row['theta1']):g},{float(row['theta2']):g},"
            f"{float(row['theta3']):g})")


def generate_overview(rows, matrices):
    import plotly.graph_objects as go

    arrays = [surface_arrays(CH, OVERVIEW_GRID) for CH in matrices]
    e_min = min(a[3].min() for a in arrays)
    e_max = max(a[3].max() for a in arrays)

    figure = go.Figure()
    for index, ((x, y, z, E), row) in enumerate(zip(arrays, rows)):
        figure.add_trace(go.Surface(
            x=x, y=y, z=z, surfacecolor=E,
            colorscale="Jet", cmin=e_min, cmax=e_max,
            colorbar=dict(title="E / E_solid"),
            name=short_label(row),
            visible=(index == 0),
            hovertemplate="E = %{surfacecolor:.4f}<extra></extra>",
        ))

    def visibility(active):
        return [i == active for i in range(len(rows))]

    steps = [
        dict(method="restyle", label=short_label(row),
             args=[{"visible": visibility(index)}])
        for index, row in enumerate(rows)
    ]
    buttons = [
        dict(method="restyle", label=short_label(row),
             args=[{"visible": visibility(index)}])
        for index, row in enumerate(rows)
    ]

    figure.update_layout(
        title="旋节线单胞弹性曲面交互总览"
              "（拖动旋转 / 滚轮缩放；滑块或下拉菜单切换单胞）",
        scene=dict(
            aspectmode="data",
            bgcolor="white",
            xaxis_title="x", yaxis_title="y", zaxis_title="z",
        ),
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="单胞 theta = "),
            steps=steps,
            pad=dict(t=50),
        )],
        updatemenus=[dict(
            type="dropdown",
            buttons=buttons,
            direction="down",
            pad=dict(t=0, r=10),
            x=1.0, y=1.15, xanchor="right",
        )],
    )

    path = os.path.join(OUT_DIR, "弹性曲面-交互总览.html")
    figure.write_html(path, include_plotlyjs=True)
    print(f"A 总览: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def generate_per_cell(rows, matrices):
    import pyvista as pv

    for index, (row, CH) in enumerate(zip(rows, matrices)):
        E, TH, PH = hlib.directional_young_modulus(CH, *CELL_GRID)
        n1 = np.sin(TH) * np.cos(PH)
        n2 = np.sin(TH) * np.sin(PH)
        n3 = np.cos(TH)
        grid = pv.StructuredGrid()
        grid.points = np.column_stack(
            ((E * n1).ravel(), (E * n2).ravel(), (E * n3).ravel())
        )
        grid.dimensions = E.shape + (1,)

        plotter = pv.Plotter(off_screen=True)
        plotter.set_background("white")
        plotter.add_mesh(
            grid, scalars=E.ravel(), cmap="rainbow",
            clim=(float(E.min()), float(E.max())),
            scalar_bar_args={"title": "E / E_solid", "vertical": True},
        )
        plotter.add_axes()
        path = os.path.join(OUT_DIR, row["stem"] + "_Esurface.html")
        plotter.export_html(path)
        plotter.close()
        print(f"  [{index + 1}/{len(rows)}] {os.path.basename(path)}"
              f" ({os.path.getsize(path) / 1e6:.1f} MB)", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = read_rows()
    print(f"读取 {len(rows)} 个单胞记录")

    matrices = load_stiffness_matrices(rows)

    if GEN_OVERVIEW:
        generate_overview(rows, matrices)
    if GEN_PER_CELL:
        print("B 逐单胞页面:")
        generate_per_cell(rows, matrices)

    print(f"\n完成，输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
