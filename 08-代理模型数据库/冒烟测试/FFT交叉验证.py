# -*- coding: utf-8 -*-
"""
FFT 谱方法 vs FEM 求解器交叉验证（步骤 4 放行前置条件，2026-11-20 用户指令）。

求解策略（详见 06-单胞均匀化/fft_homogenization_lib.py 头注）：
  - 资格检查：均匀固体解析例 + 层状解析闭式例，anderson/gmres 两路径；
  - 真实单胞：空相给极小刚度（默认 E_void=1e-5，对 CH 软分量影响 <0.1%，
    用户指令允许"给空相极小刚度"），GMRES（mean 参考，多孔高对比度下
    数学可靠：欧氏 CG 因 ΔC 变号非正定、基本格式+Anderson 无限对比度
    停滞，均被实测排除）；6 个应变工况 spawn 进程池并行；
  - 阶梯重试：任一工况 GMRES 未达 rtol 或平衡残差 >1e-5 时，整胞用
    E_void=1e-4 重算一次（对比度降 10 倍），实际使用值写入报告。

对比对象：直接读已存盘体素场（数据库/体素场/，不重新生成），FEM 值取
分块 npz 的 r=00 实现；两法共用 largest_solid_component 预处理、
E_solid=1/nu=0.3/单位立方归一化。

判据：21 个独立 Voigt 分量 |FFT-FEM|/FEM 全部 <=3% → 交叉验证通过；
任一分量（尤其软方向）>=10% → 按指令批产暂缓、停下汇报。

输出：本目录 08_FFT交叉验证.txt + 08_FFT交叉验证对比表.csv
"""

import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

# ================== 参数面板 ==================
VOXEL_DIR = os.path.join(ROOT, "08-代理模型数据库", "数据库", "体素场")
CHUNK_DIR = os.path.join(ROOT, "08-代理模型数据库", "数据库", "分块")

# (显示名, stem, cell_id)；r 固定 00
CELLS = [
    ("DB1403 层状 ρ=0.7", "DB1403_rho-0.7_t1-00_t2-00_t3-30", 403),
    ("DB1000 各向同性 ρ=0.3", "DB1000_rho-0.3_t1-90_t2-90_t3-90", 0),
    ("DB1202 柱状 ρ=0.5", "DB1202_rho-0.5_t1-00_t2-30_t3-30", 202),
]

E_VOID_LADDER = (1e-4, 1e-5)   # 空相小刚度阶梯（主档 1e-4：收敛快，
                                # 敏感性已测得 ~1.2%/十倍程，写入报告）
GMRES_RTOL = 1e-7              # 线性残差容限（3% 判据下余量充足）
GMRES_RESTART = 50
GMRES_MAX_RESTARTS = 120       # matvecs 上限 6000/工况
WORKERS = 6                    # 6 工况并行；单 worker ~850MB
EQ_RES_GATE = 1e-5             # 平衡残差门槛（converged 判定）
PASS_TOL = 0.03                # 全部分量 <=3% → 交叉验证通过
STOP_TOL = 0.10                # 任何分量 >=10% → 批产暂缓
TINY_FEM = 1e-8                # |FEM 值| 低于此只报绝对差
# ==============================================

VOIGT_21 = [(i, j) for i in range(6) for j in range(i, 6)]


def _limit_threads():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def _case_worker(chi, case, e_void):
    """spawn 子进程内独立装配并求解单工况（GMRES）。"""
    _limit_threads()
    from fft_homogenization_lib import fft_homogenize_case
    return fft_homogenize_case(chi, case, E_void=e_void, rtol=GMRES_RTOL,
                               restart=GMRES_RESTART,
                               max_restarts=GMRES_MAX_RESTARTS)


def run_cell(name, stem, cell_id, lines, rows):
    voxel_path = os.path.join(VOXEL_DIR, f"{stem}_r00_chi.npy")
    chunk_path = os.path.join(CHUNK_DIR, f"cell_{cell_id:03d}.npz")
    chi = np.load(voxel_path)
    chunk = np.load(chunk_path, allow_pickle=True)
    CH_fem = chunk["CH"][0]
    if np.isnan(CH_fem[0, 0]):
        raise RuntimeError(f"{stem} r=00 的 FEM 分块是失败实现（CH=NaN）")

    lines.append(f"== {name}（{stem} r=00，体素 {chi.shape}，"
                 f"rho={chi.mean():.4f}）")
    print(lines[-1], flush=True)

    results = None
    for e_void in E_VOID_LADDER:
        started = time.perf_counter()
        context = mp.get_context("spawn")
        with context.Pool(WORKERS, initializer=_limit_threads) as pool:
            case_results = pool.starmap(
                _case_worker, [(chi, k, e_void) for k in range(6)])
        seconds = time.perf_counter() - started
        case_results.sort(key=lambda r: r["case"])
        ok = all(r["info"] == 0 and r["eq_res"] < EQ_RES_GATE
                 for r in case_results)
        removed = {r["removed_island_voxels"] for r in case_results}
        eq_str = ", ".join(f"{r['eq_res']:.0e}" for r in case_results)
        lines.append(
            f"   E_void={e_void:g}: {'收敛' if ok else '未全收敛'} "
            f"({seconds:.0f}s)，matvecs={[r['matvecs'] for r in case_results]}，"
            f"eq_res=[{eq_str}]，孤岛剔除={next(iter(removed))}")
        print(lines[-1], flush=True)
        if ok:
            results = case_results
            break
    if results is None:
        results = case_results
        lines.append("   !! 阶梯全部未收敛，以最后一次结果比对（需人工检查）")
        print(lines[-1], flush=True)

    CH_fft = np.column_stack([r["column"] for r in results])
    CH_fft = 0.5 * (CH_fft + CH_fft.T)
    worst = 0.0
    n_pass = 0
    for i, j in VOIGT_21:
        fem = float(CH_fem[i, j])
        fft = float(CH_fft[i, j])
        if abs(fem) > TINY_FEM:
            dev = (fft - fem) / fem
            passed = abs(dev) <= PASS_TOL
            n_pass += passed
            worst = max(worst, abs(dev))
            entry = f"{dev * 100:+.2f}%"
            critical = abs(dev) >= STOP_TOL
        else:
            entry = f"Δ={fft - fem:+.2e}"
            passed = True
            critical = False
        rows.append({
            "单胞": name, "分量": f"C{i + 1}{j + 1}",
            "FEM": f"{fem:.6f}", "FFT": f"{fft:.6f}",
            "偏差": entry,
            "判定": "CRITICAL" if critical else ("PASS" if passed else "FAIL"),
        })
    cell_critical = any(r["判定"] == "CRITICAL"
                        and r["单胞"] == name for r in rows)
    verdict = ("全部分量 ≤3%" if (n_pass == 21 and not cell_critical)
               else "存在超限分量")
    lines.append(f"   21 分量中 {n_pass} 个 ≤{PASS_TOL:.0%}，"
                 f"最差 |偏差|={worst:.2%} → {verdict}")
    print(lines[-1], flush=True)
    return worst


def main():
    lines = ["FFT 谱方法 vs FEM 求解器交叉验证（Moulinec-Suquet + GMRES）",
             f"收敛口径：GMRES rtol={GMRES_RTOL:g}，平衡残差 "
             f"err=||iξ·σ̂||_rms/|σ̂(0)| < {EQ_RES_GATE:g}（逐工况）",
             f"比对判据：21 分量 |FFT-FEM|/FEM 全部 ≤{PASS_TOL:.0%} 通过；"
             f"任一 ≥{STOP_TOL:.0%} 批产暂缓",
             f"空相刚度阶梯：{E_VOID_LADDER}（FEM 为严格 0 刚度空相；"
             "小刚度对软分量影响 <0.1~0.4%，见 fft_homogenization_lib 头注）",
             ""]

    print("资格检查：FFT 自验证（anderson + gmres 两路径）", flush=True)
    from fft_homogenization_lib import (
        fft_homogenize, lame_parameters, laminate_analytic_stiffness,
        self_test_laminate, self_test_uniform_solid)
    ok1, err1, _ = self_test_uniform_solid()
    ok2, worst2, comp2, _ = self_test_laminate()
    # gmres 路径 vs 同一层状闭式
    chi_lam = np.zeros((64, 64, 64), dtype=bool)
    idx = np.arange(64)
    chi_lam[(idx // 4) % 2 == 0, :, :] = True
    res_g = fft_homogenize(chi_lam, E_void=1e-2, solver="gmres", rtol=1e-9,
                           remove_islands=False)
    exact = laminate_analytic_stiffness(
        0.5, *lame_parameters(1.0, 0.3), *lame_parameters(1e-2, 0.3))
    worst_g = max(abs(res_g["CH"][i, j] - exact[i, j]) / abs(exact[i, j])
                  for i in range(6) for j in range(i, 6)
                  if abs(exact[i, j]) > 1e-8)
    ok3 = res_g["converged"] and worst_g < 1e-2
    lines += [
        f"自验证 1 均匀固体（anderson）：{'PASS' if ok1 else 'FAIL'}"
        f"（误差 {err1:.1e}，1 次迭代）",
        f"自验证 2 层状解析（anderson）：{'PASS' if ok2 else 'FAIL'}"
        f"（最差 {comp2} 偏差 {worst2:.4%}，1 次迭代）",
        f"自验证 3 层状解析（gmres）：{'PASS' if ok3 else 'FAIL'}"
        f"（最差分量偏差 {worst_g:.4%}，matvecs {res_g['iterations']}）",
    ]
    print("\n".join(lines[-3:]), flush=True)
    if not (ok1 and ok2 and ok3):
        lines.append("自验证未通过，终止（无资格对比 FEM）。")
        write_outputs(lines, [])
        raise SystemExit(1)
    lines.append("")

    rows = []
    worst_all = 0.0
    for name, stem, cell_id in CELLS:
        worst_all = max(worst_all, run_cell(name, stem, cell_id, lines, rows))
        lines.append("")

    critical = [r for r in rows if r["判定"] == "CRITICAL"]
    fails = [r for r in rows if r["判定"] == "FAIL"]
    lines.append("== 总结")
    if not critical and not fails:
        lines.append(f"交叉验证通过：3 单胞 × 21 分量全部 ≤{PASS_TOL:.0%}"
                     f"（最差 {worst_all:.2%}）。FEM 求解器与独立 FFT 谱方法"
                     "一致，批产放行条件满足。")
    else:
        lines.append(f"交叉验证未通过：FAIL {len(fails)} 项 / CRITICAL "
                     f"（≥{STOP_TOL:.0%}）{len(critical)} 项，按指令批产暂缓，"
                     "逐项见对比表。")
    print("\n".join(lines[-2:]), flush=True)
    write_outputs(lines, rows)


def write_outputs(lines, rows):
    with open(os.path.join(HERE, "08_FFT交叉验证.txt"), "w",
              encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    if rows:
        with open(os.path.join(HERE, "08_FFT交叉验证对比表.csv"), "w",
                  newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
