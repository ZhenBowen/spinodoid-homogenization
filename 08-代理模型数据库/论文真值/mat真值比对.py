# -*- coding: utf-8 -*-
"""
mat 真值比对（2026-11-21 用户指令）。

数据源：Fernando 力学隐身代码自带的 coefficients_3d.mat（本科毕设复现
目标论文的配套数据；已复制到本目录，原位置只读未动）。

文件结构解读（脚本内自动验证）：
  4 个变量 CH_isotropic / CH_cubic / CH_columnar_xy / CH_lamelar_x，
  各 (6,6,5)：5 层 = 4 次多项式系数，层序倒读（第 1 层配 ρ⁴，第 5 层
  配 ρ⁰），D(ρ) = Σ_s CH[:,:,s]·ρ^(4-s)，即论文 SI 的拟合曲线本体；
  层状组的层法向在 y 轴（图在 x 轴），按值匹配用 Voigt 置换 [1,0,2,4,3,5]
  换回论文图取向。

流程：
  1) mat 多项式 vs 用户 WebPlotDigitizer 数字化值（全部可用点）
     —— 验证"mat 与论文图是同一套数据"；
  2) 一致则 mat 为真值：FEM 对标均值（20 单胞 × 15 实现平均，已换论文
     取向）vs mat 真值，逐类逐 ρ；
  3) FFT（已算的 3 个单胞 r=00，排序域换论文取向）vs mat 真值。
  |真值|<0.01 的微小分量只报绝对差（读图/拟合误差量级）。

输出：本目录 mat真值比对报告.txt + mat真值比对明细.csv
"""

import csv
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BENCH_DIR = os.path.join(ROOT, "08-代理模型数据库")
sys.path.insert(0, BENCH_DIR)

from 对标报告 import (  # noqa: E402
    COMPONENTS_OF_CLASS,
    COMPONENT_INDEX,
    PAPER_ORIENTATION,
    REFERENCE,
    load_benchmark_chunks,
)

MAT_PATH = os.path.join(HERE, "coefficients_3d.mat")
FFT_CSV = os.path.join(BENCH_DIR, "冒烟测试", "08_FFT交叉验证对比表.csv")

MAT_CLASS = {
    "Isotropic": "CH_isotropic",
    "Cubic": "CH_cubic",
    "Columnar": "CH_columnar_xy",
    "Lamellar": "CH_lamelar_x",
}
# mat 层状取向（法向 y）-> 论文图取向（法向 x）的 Voigt 置换
LAMELLAR_PERM = [1, 0, 2, 4, 3, 5]

VOIGT_21 = [(i, j) for i in range(6) for j in range(i, 6)]
TINY = 0.01


def mat_matrix(category, rho, mat=None):
    """mat 拟合多项式在 rho 处的 6x6 CH（论文图取向）。mat 为已加载字典。"""
    layers = (mat if mat is not None
              else sio.loadmat(MAT_PATH))[MAT_CLASS[category]]
    D = np.zeros((6, 6))
    for s in range(5):
        D += layers[:, :, s] * rho ** (4 - s)
    if category == "Lamellar":
        D = D[np.ix_(LAMELLAR_PERM, LAMELLAR_PERM)]
    return 0.5 * (D + D.T)


def main():
    raw = sio.loadmat(MAT_PATH)
    lines = ["mat 真值比对（coefficients_3d.mat = 论文拟合多项式系数）", ""]
    rows = []

    # ---------- 第 1 步：mat vs 数字化 ----------
    lines.append("== 第 1 步：mat 多项式 vs WebPlotDigitizer 数字化值")
    devs_ok, devs_all = [], []
    worst = ("", 0.0)
    for category, rhos in REFERENCE.items():
        for rho, comps in rhos.items():
            D = mat_matrix(category, rho, mat=raw)
            for name, digitized in comps.items():
                if digitized is None:
                    continue
                i, j = COMPONENT_INDEX[name]
                value = float(D[i, j])
                dev = (value - digitized) / digitized
                rows.append({
                    "步骤": "1-mat vs 数字化", "类别": category, "rho": rho,
                    "分量": name, "mat真值": f"{value:.4f}",
                    "对照值": f"{digitized:.4f}",
                    "相对偏差": f"{dev * 100:+.1f}%",
                })
                devs_all.append(abs(dev))
                if abs(digitized) >= TINY:
                    devs_ok.append(abs(dev))
                    if abs(dev) > worst[1]:
                        worst = (f"{category} ρ={rho} {name}", abs(dev))
    n_all = len(devs_all)
    devs_ok = np.array(devs_ok)
    lines.append(f"   可比点 {n_all} 个；其中 |数字化|≥{TINY} 的 "
                 f"{len(devs_ok)} 个（读图误差影响小、可判相对偏差）：")
    lines.append(f"   中位偏差 {np.median(devs_ok) * 100:.1f}%，"
                 f"90 分位 {np.percentile(devs_ok, 90) * 100:.1f}%，"
                 f"最大 {worst[1] * 100:.1f}%（{worst[0]}）")
    agree = np.median(devs_ok) < 0.03 and np.percentile(devs_ok, 90) < 0.08
    lines.append(f"   判定：{'一致（mat 与论文图同源，可作为真值）' if agree else '不一致，需人工复核'}")
    print("\n".join(lines[-4:]), flush=True)

    # ---------- 第 2 步：FEM vs mat ----------
    lines += ["", "== 第 2 步：FEM 对标均值（m=5/n=64 协议，15 实现平均）vs mat 真值"]
    loaded = load_benchmark_chunks()
    fem_stats = []
    for category, rho, CH, stem, theta, n_ok in loaded:
        D = mat_matrix(category, rho, mat=raw)
        cell_rows = []
        for name in COMPONENTS_OF_CLASS[category]:
            i, j = COMPONENT_INDEX[name]
            fem = float(CH[i, j])
            value = float(D[i, j])
            if abs(value) >= TINY:
                dev = (fem - value) / value
                fem_stats.append((category, rho, name, dev))
                entry = f"{dev * 100:+.1f}%"
            else:
                entry = f"Δ={fem - value:+.2e}"
            cell_rows.append(f"{name}:{entry}")
            rows.append({
                "步骤": "2-FEM vs mat", "类别": category, "rho": rho,
                "分量": name, "mat真值": f"{value:.4f}",
                "对照值": f"{fem:.4f}", "相对偏差": entry,
            })
        lines.append(f"   {category:10s} ρ={rho}: " + " ".join(cell_rows))
    devs = np.array([abs(d) for _, _, _, d in fem_stats])
    lines.append(f"   汇总（{len(devs)} 个 |真值|≥{TINY} 分量）："
                 f"中位 {np.median(devs) * 100:.1f}%，最大 {devs.max() * 100:.1f}%")
    for cat in MAT_CLASS:
        sub = np.array([abs(d) for c, _, _, d in fem_stats if c == cat])
        if sub.size:
            lines.append(f"     {cat:10s}: 中位 {np.median(sub) * 100:.1f}% "
                         f"最大 {sub.max() * 100:.1f}%")
    print("\n".join(lines[-5:]), flush=True)

    # ---------- 第 3 步：FFT vs mat ----------
    lines += ["", "== 第 3 步：FFT（r=00 单实现，64³，E_void=1e-4）vs mat 真值"]
    fft_cells = {}
    with open(FFT_CSV, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            name = row["单胞"].split(" ")[0]
            fft_cells.setdefault(name, {})[row["分量"]] = (
                float(row["FEM"]), float(row["FFT"]))
    from 数据库汇总 import permute_ch
    fft_map = {
        "DB1403": ("Lamellar", (0, 0, 30), (30, 0, 0)),
        "DB1000": ("Isotropic", (90, 90, 90), (90, 90, 90)),
        "DB1202": ("Columnar", (0, 30, 30), (30, 30, 0)),
    }
    fft_rho = {"DB1403": 0.7, "DB1000": 0.3, "DB1202": 0.5}
    fft_stats = []
    for stem, (category, theta_sorted, theta_paper) in fft_map.items():
        comps = fft_cells.get(stem)
        if not comps:
            continue
        CH_fft = np.zeros((6, 6))
        CH_fem_single = np.zeros((6, 6))
        for (i, j) in VOIGT_21:
            fem_v, fft_v = comps[f"C{i + 1}{j + 1}"]
            CH_fft[i, j] = CH_fft[j, i] = fft_v
            CH_fem_single[i, j] = CH_fem_single[j, i] = fem_v
        CH_fft_paper = permute_ch(CH_fft, theta_sorted, theta_paper)
        D = mat_matrix(category, fft_rho[stem], mat=raw)
        cell_rows = []
        for name in COMPONENTS_OF_CLASS[category]:
            i, j = COMPONENT_INDEX[name]
            value = float(D[i, j])
            fft = float(CH_fft_paper[i, j])
            if abs(value) >= TINY:
                dev = (fft - value) / value
                fft_stats.append((stem, name, dev))
                entry = f"{dev * 100:+.1f}%"
            else:
                entry = f"Δ={fft - value:+.2e}"
            cell_rows.append(f"{name}:{entry}")
            rows.append({
                "步骤": "3-FFT vs mat", "类别": f"{category} ρ={fft_rho[stem]}",
                "rho": fft_rho[stem], "分量": name,
                "mat真值": f"{value:.4f}", "对照值": f"{fft:.4f}",
                "相对偏差": entry,
            })
        lines.append(f"   {stem}（{category} ρ={fft_rho[stem]}）: "
                     + " ".join(cell_rows))
    if fft_stats:
        devs = np.array([abs(d) for _, _, d in fft_stats])
        lines.append(f"   汇总（{len(devs)} 个 |真值|≥{TINY} 分量）："
                     f"中位 {np.median(devs) * 100:.1f}%，最大 {devs.max() * 100:.1f}%")
    print("\n".join(lines[-4:]), flush=True)

    out_txt = os.path.join(HERE, "mat真值比对报告.txt")
    with open(out_txt, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    out_csv = os.path.join(HERE, "mat真值比对明细.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已写出：{out_txt} / {out_csv}")


if __name__ == "__main__":
    main()
