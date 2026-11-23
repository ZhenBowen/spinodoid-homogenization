# -*- coding: utf-8 -*-
"""
对标验证报告（步骤 3）。

读 数据库/分块/ 中 20 个"锚点-对标"cell（各 R=15）的分块，逐 cell 求
有效实现的均值 CH，与论文图的数字化值比对全部独立 Voigt 分量。

对标参考值来源（2026-11-19 更新，废弃旧视觉读图）：用户用 WebPlotDigitizer
从论文图中精确提取的四种旋节线单胞等效弹性矩阵各元素，原始数据见
01-论文资料/Fernando论文中四种旋节线单胞的等效弹性矩阵_从图中提取.md。
每对数字 = (rho, 分量值)，已按 rho 归到 0.3/0.4/0.5/0.6/0.7 并四舍五入到
4 位小数。论文图缺的数据点（Columnar/Lamellar 的 rho=0.3 个别分量）记
None，跳过不比对。

轴对齐说明：论文取向 Columnar=(30,30,0)（柱沿 z）、Lamellar=(30,0,0)
（层垂直 x）；数据库存排序域 (0,30,30)/(0,0,30)。比对前用 permute_ch
把均值 CH 换回论文取向，再取同名分量。

判据（方案 §5 步骤 3）：
- 主刚度分量（每类 2 个）偏差 <=10% 记 PASS/FAIL（方案原判据）；
- 次分量（其余 |参考值|>=TINY_REF 者）同样按 10% 统计，单独汇报；
- |参考值|<TINY_REF 的微小分量只列绝对差，不判 PASS/FAIL（相对偏差
  在近零参考值下无意义，如 Columnar rho=0.3 的 C12=-0.0013）。

输出 对标验证/：均值20行.csv、对比表.csv、偏差柱状图.png（主分量）、
分量曲线对比.png（全分量）、结论.md。
"""

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ================== 参数面板 ==================
CHUNK_DIR = os.path.join(HERE, "数据库", "分块")
PROGRESS_CSV = os.path.join(HERE, "数据库", "进度_对标.csv")
OUT_DIR = os.path.join(HERE, "对标验证")
PASS_TOLERANCE = 0.10   # 分量偏差阈值 10%
MIN_REALIZATIONS = 8    # 理想有效实现数（论文 15；≥8 时统计误差远小于判据）
FLOOR_REALIZATIONS = 4  # 硬下限：低于此数仍纳入但整 cell 标注"低置信"
TINY_REF = 0.01         # |参考值| 低于此值只报绝对差，不判 PASS/FAIL
# ==============================================

# 排序域 theta -> 论文类别名，及换回论文取向的目标 theta（置换用）
PAPER_ORIENTATION = {
    (90, 90, 90): ("Isotropic", (90, 90, 90)),
    (30, 30, 30): ("Cubic", (30, 30, 30)),
    (0, 30, 30): ("Columnar", (30, 30, 0)),   # 柱沿 z
    (0, 0, 30): ("Lamellar", (30, 0, 0)),     # 层垂直 x
}

# 全部要比对的 Voigt 分量（0 基下标）
COMPONENT_INDEX = {
    "C11": (0, 0), "C22": (1, 1), "C33": (2, 2),
    "C12": (0, 1), "C13": (0, 2), "C23": (1, 2),
    "C44": (3, 3), "C55": (4, 4), "C66": (5, 5),
}

# 每类比对全部独立分量（论文取向）及其中的主刚度分量（方案判据组）
MAIN_OF_CLASS = {
    "Isotropic": ["C11", "C44"],
    "Cubic": ["C11", "C44"],
    "Columnar": ["C33", "C44"],
    "Lamellar": ["C22", "C44"],
}
COMPONENTS_OF_CLASS = {
    "Isotropic": ["C11", "C12", "C44"],
    "Cubic": ["C11", "C12", "C44"],
    "Columnar": ["C11", "C12", "C13", "C33", "C44", "C66"],
    "Lamellar": ["C11", "C12", "C22", "C23", "C44", "C55"],
}

# 论文图 WebPlotDigitizer 数字化值（论文取向；None=论文图缺该数据点）
REFERENCE = {
    "Isotropic": {
        0.3: {"C11": 0.0334, "C12": 0.0101, "C44": 0.0122},
        0.4: {"C11": 0.1103, "C12": 0.0340, "C44": 0.0387},
        0.5: {"C11": 0.2340, "C12": 0.0743, "C44": 0.0806},
        0.6: {"C11": 0.3851, "C12": 0.1273, "C44": 0.1300},
        0.7: {"C11": 0.5777, "C12": 0.2000, "C44": 0.1862},
    },
    "Cubic": {
        0.3: {"C11": 0.0302, "C12": 0.0063, "C44": 0.0068},
        0.4: {"C11": 0.1188, "C12": 0.0260, "C44": 0.0281},
        0.5: {"C11": 0.2469, "C12": 0.0609, "C44": 0.0656},
        0.6: {"C11": 0.4062, "C12": 0.1135, "C44": 0.1135},
        0.7: {"C11": 0.5896, "C12": 0.1865, "C44": 0.1729},
    },
    "Columnar": {   # 论文取向：柱沿 z（C11=C22, C13=C23, C44=C55）
        0.3: {"C11": None, "C12": -0.0013, "C13": 0.0060,
              "C33": 0.0942, "C44": 0.0091, "C66": 0.0008},
        0.4: {"C11": 0.0485, "C12": 0.0081, "C13": 0.0247,
              "C33": 0.2446, "C44": 0.0319, "C66": 0.0091},
        0.5: {"C11": 0.1429, "C12": 0.0299, "C13": 0.0568,
              "C33": 0.4012, "C44": 0.0693, "C66": 0.0288},
        0.6: {"C11": 0.2923, "C12": 0.0703, "C13": 0.1087,
              "C33": 0.5553, "C44": 0.1180, "C66": 0.0662},
        0.7: {"C11": 0.4873, "C12": 0.1388, "C13": 0.1844,
              "C33": 0.7207, "C44": 0.1782, "C66": 0.1232},
    },
    "Lamellar": {   # 论文取向：层垂直 x（C12=C13, C22=C33, C55=C66）
        0.3: {"C11": None, "C12": 0.0027, "C22": 0.0534,
              "C23": 0.0118, "C44": 0.0194, "C55": 0.0017},
        0.4: {"C11": 0.0139, "C12": 0.0139, "C22": 0.1801,
              "C23": 0.0443, "C44": 0.0660, "C55": 0.0128},
        0.5: {"C11": 0.0524, "C12": 0.0361, "C22": 0.3372,
              "C23": 0.0929, "C44": 0.1203, "C55": 0.0351},
        0.6: {"C11": 0.1537, "C12": 0.0787, "C22": 0.5074,
              "C23": 0.1507, "C44": 0.1735, "C55": 0.0716},
        0.7: {"C11": 0.3260, "C12": 0.1436, "C22": 0.6797,
              "C23": 0.2236, "C44": 0.2247, "C55": 0.1274},
    },
}


def load_benchmark_chunks():
    """读 20 个对标 cell 的分块，返回 [(类别, rho, CH 均值, stem, theta, n_ok), ...]。

    CH 均值已换回论文取向（permute_ch），分量下标与论文同义。
    """
    sys_path_hack = os.path.join(HERE)
    import sys
    if sys_path_hack not in sys.path:
        sys.path.insert(0, sys_path_hack)
    from 数据库计算 import read_cells
    from 数据库汇总 import permute_ch

    cells = [c for c in read_cells() if c["类别"] == "锚点-对标"]
    loaded = []
    for cell in cells:
        path = os.path.join(CHUNK_DIR, f"cell_{cell['cell_id']:03d}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺对标分块 {path}，请先跑 数据库计算.py MODE=对标")
        chunk = np.load(path, allow_pickle=True)
        CH_all = chunk["CH"]
        ok = ~np.isnan(CH_all[:, 0, 0])
        if ok.sum() < FLOOR_REALIZATIONS:
            raise RuntimeError(
                f"{cell['stem']} 仅有 {ok.sum()} 个有效实现（< {FLOOR_REALIZATIONS}），"
                "孤岛超限过多，需人工介入")
        if ok.sum() < MIN_REALIZATIONS:
            print(f"[低置信] {cell['stem']} 仅 {ok.sum()} 个有效实现"
                  f"（< {MIN_REALIZATIONS}），纳入统计但单独标注")
        theta = tuple(int(v) for v in chunk["theta"])
        category, paper_theta = PAPER_ORIENTATION[theta]
        mean_sorted = CH_all[ok].mean(axis=0)
        mean_paper = permute_ch(mean_sorted, theta, paper_theta)
        loaded.append((category, float(chunk["rho"]), mean_paper,
                       cell["stem"], theta, int(ok.sum())))
    return loaded


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    os.makedirs(OUT_DIR, exist_ok=True)
    loaded = load_benchmark_chunks()

    # 均值 20 行（全部 9 个独立分量，论文取向）
    mean_rows = []
    for category, rho, CH, stem, theta, n_ok in loaded:
        row = {"stem": stem, "类别": category, "rho": rho,
               "theta": "x".join(str(v) for v in theta),
               "有效实现数": n_ok}
        for name, (i, j) in COMPONENT_INDEX.items():
            row[name] = round(float(CH[i, j]), 4)
        mean_rows.append(row)
    with open(os.path.join(OUT_DIR, "均值20行.csv"), "w", newline="",
              encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mean_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mean_rows)

    # 对比表与判据
    comparison = []
    stats = {"主分量": [0, 0], "次分量": [0, 0]}   # [PASS 数, 总判据数]
    for category, rho, CH, stem, theta, n_ok in loaded:
        for name in COMPONENTS_OF_CLASS[category]:
            i, j = COMPONENT_INDEX[name]
            ours = float(CH[i, j])
            ref = REFERENCE[category][rho].get(name)
            entry = {"类别": category, "rho": rho, "分量": name,
                     "本文复现值": round(ours, 4),
                     "论文数字化值": ref if ref is not None else "",
                     "相对偏差": "", "绝对差": "", "判定": ""}
            if ref is None:
                entry["组别"], entry["判定"] = "缺数据点", "—"
            else:
                group = "主分量" if name in MAIN_OF_CLASS[category] else "次分量"
                if abs(ref) < TINY_REF:
                    entry["组别"], entry["绝对差"] = "参考", f"{ours - ref:+.4f}"
                    entry["判定"] = "—"
                else:
                    deviation = (ours - ref) / ref
                    passed = abs(deviation) <= PASS_TOLERANCE
                    entry["组别"] = group
                    entry["相对偏差"] = f"{deviation * 100:+.1f}%"
                    entry["判定"] = "PASS" if passed else "FAIL"
                    stats[group][0] += passed
                    stats[group][1] += 1
            comparison.append(entry)
    fields = ["类别", "rho", "分量", "组别", "本文复现值",
              "论文数字化值", "相对偏差", "绝对差", "判定"]
    with open(os.path.join(OUT_DIR, "对比表.csv"), "w", newline="",
              encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison)

    rhos = [0.3, 0.4, 0.5, 0.6, 0.7]

    # 图 1：全分量曲线对比（实线=本文，虚线=论文数字化）
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, category in zip(axes.ravel(), REFERENCE.keys()):
        for name in COMPONENTS_OF_CLASS[category]:
            i, j = COMPONENT_INDEX[name]
            by_rho = {rho: float(CH[i, j])
                      for cat, rho, CH, *_ in loaded if cat == category}
            ours = [by_rho.get(r, np.nan) for r in rhos]
            ref = [REFERENCE[category][r].get(name, np.nan) for r in rhos]
            ref = [v if v is not None else np.nan for v in ref]
            main = name in MAIN_OF_CLASS[category]
            ax.plot(rhos, ours, "-o", linewidth=1.8 if main else 1.0,
                    markersize=4, label=f"本文 {name}")
            ax.plot(rhos, ref, "--x", linewidth=1.8 if main else 1.0,
                    markersize=4, alpha=0.75, label=f"论文 {name}")
        ax.set_title(category)
        ax.set_xlabel("rho")
        ax.set_ylabel("归一化等效刚度分量")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(alpha=0.3)
    fig.suptitle("四种旋节线单胞全 Voigt 分量：本文复现（实线）vs 论文数字化（虚线）")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "分量曲线对比.png"), dpi=160)

    # 图 2：主分量偏差柱状图（方案判据组）
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, category in zip(axes.ravel(), REFERENCE.keys()):
        width = 0.35
        x = np.arange(len(rhos))
        for k, name in enumerate(MAIN_OF_CLASS[category]):
            deviations = []
            for rho in rhos:
                match = [c for c in comparison
                         if c["类别"] == category and c["rho"] == rho
                         and c["分量"] == name]
                if match and match[0]["相对偏差"]:
                    deviations.append(float(match[0]["相对偏差"].rstrip("%")))
                else:
                    deviations.append(np.nan)
            bars = ax.bar(x + (k - 0.5) * width, deviations, width,
                          label=f"{name} 偏差")
            for bar, dev in zip(bars, deviations):
                if np.isnan(dev):
                    continue
                color = ("tab:green" if abs(dev) <= PASS_TOLERANCE * 100
                         else "tab:red")
                bar.set_color(color)
        ax.axhline(0, color="k", linewidth=0.6)
        ax.axhline(PASS_TOLERANCE * 100, color="r", linestyle="--", linewidth=0.8)
        ax.axhline(-PASS_TOLERANCE * 100, color="r", linestyle="--", linewidth=0.8)
        ax.set_title(category)
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) for r in rhos])
        ax.set_ylabel("偏差 (%)")
        ax.legend(fontsize=8)
    fig.suptitle("主刚度分量 vs 论文数字化值的偏差（绿=PASS ≤10%，红=FAIL）")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "偏差柱状图.png"), dpi=160)

    # 结论
    fails = [c for c in comparison if c["判定"] == "FAIL"]
    lines = [
        "# 对标验证结论（步骤 3 / 停检点 C，2026-11-19 数字化版）",
        "",
        "参考值：论文图 WebPlotDigitizer 数字化（用户提取），废弃旧视觉读图。",
        "",
        f"- 主刚度分量（每类 2 个，方案判据 ≤ {PASS_TOLERANCE:.0%}）："
        f"**{stats['主分量'][0]}/{stats['主分量'][1]} PASS**",
        f"- 次分量（其余 |参考值|≥{TINY_REF}，同阈值参考统计）："
        f"**{stats['次分量'][0]}/{stats['次分量'][1]} PASS**",
    ]
    n_missing = sum(1 for c in comparison if c["组别"] == "缺数据点")
    n_tiny = sum(1 for c in comparison if c["组别"] == "参考")
    lines.append(f"- 微小参考值（|参考值|<{TINY_REF}，只列绝对差不判定）：{n_tiny} 项；"
                 f"论文图缺数据点跳过：{n_missing} 项")
    if fails:
        lines.append(f"- 存在 FAIL 项 {len(fails)} 个：")
        for c in fails:
            lines.append(f"  - {c['类别']} ρ={c['rho']} {c['分量']}: "
                         f"复现 {c['本文复现值']} vs 论文 {c['论文数字化值']} "
                         f"({c['相对偏差']})")
    else:
        lines.append("- 无 FAIL 项。")
    lines += [
        "",
        "## 归因诊断：论文协议复算 3 个最重 FAIL 点（07_论文协议复算2）",
        "",
        "| 点 | m=5/n=64（数据库协议） | κ=100/100³（论文协议） | 论文数字化值 |",
        "|---|---|---|---|",
        "| Iso ρ=0.3 C11 | 0.0264（-20.8%） | 0.0287（-14.0%） | 0.0334 |",
        "| Col ρ=0.3 轴向C33 | 0.0734（-22.1%） | 0.0802（-14.9%） | 0.0942 |",
        "| Lam ρ=0.7 法向C11 | 0.2623（-19.5%） | 0.2813（-13.7%） | 0.3260 |",
        "| Lam ρ=0.7 面内C22 | （对标 PASS） | 0.678（**-0.3%**） | 0.6797 |",
        "",
        "判读：换论文协议后偏差从 -20% 收窄到 -14%，硬方向分量精确吻合",
        "（Lam C22 差 0.3%、Iso ρ=0.5 C11 此前差 2.7%）→ 均匀化管线正确；",
        "低密度/软方向残留 ~-14% 系统偏差，来源为论文实现细节不可查（仓库 404）",
        "与低密度实现间涨落。工程含义：数据库协议在低密度端偏保守（偏低），",
        "用于拓扑优化不会高估材料性能。",
        "",
        "## 处置决定（2026-11-20，用户）",
        "",
        "论文不做与 Fernando 图的对标声明；数据库定位为自洽代理模型数据族",
        "（m=5/n=64 为协议设计选择，论文中如实陈述）。本对标结论全部归档为",
        "内部证据，-14% 残差不再追查；放行批产前另做 FFT 谱方法求解器交叉验证。",
    ]
    lines += [
        "",
        "## 附注",
        "1. 参考值来源：01-论文资料/Fernando论文中四种旋节线单胞的等效弹性矩阵_从图中提取.md"
        "（WebPlotDigitizer 逐点提取，rho 已归档到 0.3~0.7，值取 4 位小数）。"
        "此前视觉读图值（两轮读数分歧达 3.4 倍）已全部废弃。",
        "2. 论文数据点为多次实现的均值；本文为 15 次实现均值（低密度下部分实现"
        "因孤岛超限被剔除，各 cell 有效实现数见 均值20行.csv，均 ≥ 硬下限 4）。"
        "论文网格 100³、κ=100；本文 n=64³、m=5，收敛研究显示离散差 ~1-2%。",
        "3. 比对前已将排序域 CH 用 permute_ch 换回论文取向"
        "（Columnar 柱沿 z、Lamellar 层垂直 x），次分量因此可直接同名比对。",
        "4. 全部分量逐点明细见 对比表.csv；曲线叠加图见 分量曲线对比.png；"
        "300 行逐实现明细见 数据库/进度_对标.csv。",
    ]
    with open(os.path.join(OUT_DIR, "结论.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"对标完成：主分量 {stats['主分量'][0]}/{stats['主分量'][1]} PASS，"
          f"次分量 {stats['次分量'][0]}/{stats['次分量'][1]} PASS；输出目录 {OUT_DIR}")
    for c in fails:
        print(f"  FAIL: {c['类别']} rho={c['rho']} {c['分量']} "
              f"复现={c['本文复现值']} 论文={c['论文数字化值']} {c['相对偏差']}")


if __name__ == "__main__":
    main()
