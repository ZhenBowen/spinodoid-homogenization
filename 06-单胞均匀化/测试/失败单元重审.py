# -*- coding: utf-8 -*-
"""失败单元重审（阶段一收尾·任务二，2026-12-02）。

对 进度_对标.csv 中 33 个旧"孤岛失败"实现，按各自 seed 重新生成体素场
（m=5、L=10.0、N=1000、res=64，theta/rho 取自该行），分别用旧规则
（非周期 6-连通）与新规则（周期 6-连通）判定，分类：
  真实失败   ——周期规则下剔除仍 >1%（结构确实破碎）
  旧规则误判 ——周期连通完好（新规则剔除 0）
  边界情形   ——周期规则剔除 0<孤岛≤1%（可正常进入计算，如实记录）
只做连通性判定，不做任何 FEM 重算。

产出：失败单元重审.csv + 失败单元重审_输出.txt（类别×rho 汇总与
修正后的 ρ=0.3 真实失败率口径）。
"""
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import ndimage

ROOT = r"D:\Academic_Workspace\01-Projects\03-竞赛与大创\轻质高刚度-翟怡静\01-旋节线单胞可视化"
sys.path.insert(0, os.path.join(ROOT, "05-任意锥角单胞生成"))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import spinodal_cell_lib as cell_lib
import homogenization_lib as hlib

CSV_IN = os.path.join(ROOT, "08-代理模型数据库", "数据库", "进度_对标.csv")
OUT_DIR = os.path.join(ROOT, "06-单胞均匀化", "测试")


def judge(chi):
    """返回 (旧剔除数, 新剔除数, 旧失败, 新失败, 新周期分量数)。"""
    n_solid = int(chi.sum())
    # 旧规则：非周期 6-连通
    labels_old, n_old = ndimage.label(chi)
    sizes = np.bincount(labels_old.ravel())
    sizes[0] = 0
    removed_old = n_solid - int(sizes.max())
    old_fail = removed_old > 0.01 * n_solid
    # 新规则：周期 6-连通
    labels_new, n_new = hlib._periodic_component_labels(chi)
    sizes = np.bincount(labels_new.ravel())
    sizes[0] = 0
    removed_new = n_solid - int(sizes.max())
    new_fail = removed_new > 0.01 * n_solid
    return removed_old, removed_new, old_fail, new_fail, int(n_new)


def main():
    for enc in ("utf-8-sig", "gbk"):
        try:
            rows = list(csv.DictReader(open(CSV_IN, encoding=enc, newline="")))
            break
        except UnicodeDecodeError:
            continue
    failed = [r for r in rows if r["status"].startswith("失败")]
    print(f"进度_对标.csv 共 {len(rows)} 行，失败 {len(failed)} 行", flush=True)

    out_rows = []
    for row in failed:
        seed = int(row["seed"])
        theta = (int(row["theta1"]), int(row["theta2"]), int(row["theta3"]))
        rho = float(row["rho"])
        chi = cell_lib.compute_solid_voxels(
            *theta, rho=rho, m=5, L=10.0, N=1000, seed=seed, res=64)
        removed_old, removed_new, old_fail, new_fail, n_new = judge(chi)
        assert old_fail, f"{row['stem']} r={row['realization']} 旧规则未复现失败？"
        if new_fail:
            category = "真实失败"
        elif removed_new == 0:
            category = "旧规则误判"
        else:
            category = "边界情形"
        out_rows.append({
            "stem": row["stem"], "realization": row["realization"],
            "seed": seed, "rho": rho, "类别": row["类别"],
            "旧判定剔除数": removed_old, "新判定剔除数": removed_new,
            "结论": category,
        })
        print(f"  {row['stem']} r={row['realization']:>2}: "
              f"旧剔 {removed_old:>4} -> 新剔 {removed_new:>3} "
              f"({category})", flush=True)

    csv_out = os.path.join(OUT_DIR, "失败单元重审.csv")
    with open(csv_out, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    # 汇总
    by = defaultdict(Counter)
    for r in out_rows:
        by[r["rho"]][r["结论"]] += 1
    lines = [f"失败单元重审汇总（{len(out_rows)} 个旧失败实现）", ""]
    for rho in sorted(by):
        c = by[rho]
        total = sum(c.values())
        lines.append(f"rho={rho}: 共 {total} 个旧失败"
                     f" = 真实失败 {c['真实失败']} + 旧规则误判 {c['旧规则误判']}"
                     f" + 边界情形 {c['边界情形']}")
    lines.append("")
    # 修正口径：对标批 300 单元中 rho=0.3 共 60 个（4 类 × 15 实现）
    n03 = sum(1 for r in rows if r["rho"] == "0.3")
    real03 = by[0.3]["真实失败"]
    lines.append(f"修正后的 rho=0.3 失败率口径：{n03} 个实现中真实失败 "
                 f"{real03} 个 = {real03 / n03:.1%}（旧口径 "
                 f"{by[0.3]['真实失败'] + by[0.3]['旧规则误判'] + by[0.3]['边界情形']}"
                 f"/{n03} = "
                 f"{(by[0.3]['真实失败'] + by[0.3]['旧规则误判'] + by[0.3]['边界情形']) / n03:.1%}）")
    lines.append("注：边界情形指周期规则下仍有 ≤1% 孤岛需剔除、可正常进入"
                 "计算；旧规则误判指周期连通完好、旧非周期标记错误删除。")
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    with open(os.path.join(OUT_DIR, "失败单元重审_输出.txt"), "w",
              encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(f"已写出：{csv_out}")


if __name__ == "__main__":
    main()
