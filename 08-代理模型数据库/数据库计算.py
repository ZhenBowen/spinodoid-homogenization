# -*- coding: utf-8 -*-
"""
代理模型数据库的多进程执行器（步骤 3 对标 / 步骤 4 批产共用）。

MODE = "对标" : 清单中 20 个"锚点-对标"cell（4 经典类 × 5 ρ）× R=15 → 300 单元
MODE = "批产" : 480 个非对标 cell × R=5 → 2400 单元
                （对标 20 cell 的 r=0..4 由步骤 3 结果直接并入，数据库汇总时处理）

断点续跑：每完成一个 cell 写 数据库/分块/cell_XXX.npz，重跑自动跳过已有分块。
体素场：SAVE_VOXELS=True 时按 {stem}_r{rr}_chi.npy 存 数据库/体素场/。
进度：每个单元完成即追加 数据库/进度_{MODE}.csv（崩溃保留进度）。

种子规则（方案 §2）：seed = 20261117 + 全局号*100 + r。
"""

import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "05-任意锥角单胞生成"))
sys.path.insert(0, os.path.join(ROOT, "06-单胞均匀化"))

import spinodal_cell_lib as cell_lib   # v2 起无顶层 pyvista，FEM worker 不加载 VTK
import homogenization_lib as hlib

# ================== 参数面板 ==================
MODE = "对标"          # "对标" | "批产" | "补算" | "试产"
WORKERS = 4            # 实测 n=64 单 worker 峰值 ~6GB；n≥80 的模式必须 ≤2 进程
N_WAVES = 1000
VOXEL_N = 64
RESCUE_N = 80          # 补算模式用的加密网格（方案 §7 预案：失败单元单独升档）
M, L = 5, 10.0
E_SOLID, NU_SOLID = 1.0, 0.3
SAVE_VOXELS = True     # 全量 2500 个 npy 约 650MB，磁盘紧张可关
# ==============================================

BASE_SEED = 20261117
REALIZATIONS = {"对标": 15, "批产": 5, "试产": 3}
# 补算模式：对对标/批产已完成 cell 中失败(孤岛超限)的单元，用 RESCUE_N 网格
# 同种子重试一次，成功则回填分块并在 status 标注"OK(n=80补算)"

# 试产：rho=0.5 的三个代表单胞（各向同性/柱状/层状，排序域），
# cell_id 沿用正式清单，产物写入 冒烟测试/，R=3 的不完整分块不污染正式目录
TRIAL_RHO = 0.5
TRIAL_THETAS = {(90, 90, 90), (0, 30, 30), (0, 0, 30)}

LIST_CSV = os.path.join(HERE, "采样清单", "500单胞清单.csv")
DB_DIR = os.path.join(HERE, "数据库")
SMOKE_DIR = os.path.join(HERE, "冒烟测试")

# 目录由 MODE 在模块级推导（spawn 子进程重新 import 本模块，main 里的
# 运行期赋值不会传给 worker，必须让配置落在文件里）
if MODE == "试产":
    CHUNK_DIR = os.path.join(SMOKE_DIR, "试产分块")
    VOXEL_DIR = os.path.join(SMOKE_DIR, "试产体素场")
    PROGRESS_CSV = os.path.join(SMOKE_DIR, "进度_试产.csv")
else:
    CHUNK_DIR = os.path.join(DB_DIR, "分块")
    VOXEL_DIR = os.path.join(DB_DIR, "体素场")
    PROGRESS_CSV = os.path.join(DB_DIR, f"进度_{MODE}.csv")

# 21 个独立 Voigt 分量（上三角，行主序）
VOIGT_21 = [(i, j) for i in range(6) for j in range(i, 6)]

ROW_COLUMNS = (
    ["cell_id", "全局号", "rho", "theta1", "theta2", "theta3", "类别",
     "stem", "realization", "seed"]
    + [f"c{i + 1}{j + 1}" for i, j in VOIGT_21]
    + ["E_max", "E_max_theta_deg", "E_max_phi_deg",
       "E_min", "E_min_theta_deg", "E_min_phi_deg",
       "anisotropy_ratio", "iterations", "removed_island_voxels",
       "seconds", "status"]
)


def _limit_threads():
    """worker 内锁死 BLAS 线程数，防止 4 进程 × 多线程超订阅 16 核。"""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def _peak_rss_mb():
    """当前进程峰值工作集（Windows peak_wset）；psutil 缺失时返回 None。"""
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e6
    except Exception:
        return None


def work_unit(unit):
    """一个计算单元：生成体素场 -> FEM 均匀化 -> E(n) 统计。在 worker 内执行。

    unit = (cell 清单行, r 实现号, n_override)；n_override 为 None 时用 VOXEL_N，
    补算模式传 RESCUE_N（Pool.imap 不解包参数，故收单个元组）。
    返回 {"row": 明细行, "CH": 6x6 或 None, "r": 实现号, "seconds": 耗时,
    "peak_rss_mb": 峰值内存}。异常不抛出（避免拖垮 Pool），记入 row["status"]。
    """
    cell, r, n_override = unit
    n = VOXEL_N if n_override is None else n_override
    started = time.perf_counter()
    seed = BASE_SEED + cell["全局号"] * 100 + r
    row = {key: cell[key] for key in
           ("cell_id", "全局号", "rho", "theta1", "theta2", "theta3", "类别", "stem")}
    row["realization"] = r
    row["seed"] = seed
    try:
        chi = cell_lib.compute_solid_voxels(
            cell["theta1"], cell["theta2"], cell["theta3"],
            rho=cell["rho"], m=M, L=L, N=N_WAVES, seed=seed, res=n,
        )
        result = hlib.homogenize_voxels(
            chi, E_solid=E_SOLID, nu_solid=NU_SOLID, side_length=1.0
        )
        CH = result["CH"]
        E, TH, PH = hlib.directional_young_modulus(CH)
        extrema = hlib.youngs_extrema(E, TH, PH)
        if SAVE_VOXELS:
            np.save(os.path.join(VOXEL_DIR, f"{cell['stem']}_r{r:02d}_chi.npy"), chi)

        row.update({f"c{i + 1}{j + 1}": f"{CH[i, j]:.6f}" for i, j in VOIGT_21})
        row["E_max"] = f"{extrema['E_max']:.6f}"
        row["E_max_theta_deg"] = f"{extrema['E_max_theta_deg']:.1f}"
        row["E_max_phi_deg"] = f"{extrema['E_max_phi_deg']:.1f}"
        row["E_min"] = f"{extrema['E_min']:.6f}"
        row["E_min_theta_deg"] = f"{extrema['E_min_theta_deg']:.1f}"
        row["E_min_phi_deg"] = f"{extrema['E_min_phi_deg']:.1f}"
        row["anisotropy_ratio"] = f"{extrema['E_max'] / extrema['E_min']:.4f}"
        row["iterations"] = max(result["iterations"])
        row["removed_island_voxels"] = result["removed_island_voxels"]
        row["status"] = "OK" if n_override is None else f"OK(n={n}补算)"
        return {"row": row, "CH": CH.tolist(), "r": r,
                "seconds": time.perf_counter() - started,
                "peak_rss_mb": _peak_rss_mb()}
    except Exception as exc:  # 记录失败，不中断整批
        row["status"] = f"失败: {exc}"
        return {"row": row, "CH": None, "r": r,
                "seconds": time.perf_counter() - started,
                "peak_rss_mb": _peak_rss_mb()}


def read_cells():
    """读采样清单（兼容被 WPS 另存成 GBK 的情况）。"""
    for encoding in ("utf-8-sig", "gbk"):
        try:
            with open(LIST_CSV, encoding=encoding, newline="") as handle:
                rows = list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
        for row in rows:
            row["cell_id"] = int(row["cell_id"])
            row["全局号"] = int(row["全局号"])
            row["rho"] = float(row["rho"])
            for key in ("theta1", "theta2", "theta3"):
                row[key] = int(row[key])
        return rows
    raise UnicodeDecodeError(f"无法解码 {LIST_CSV}（尝试过 utf-8 与 GBK）")


def chunk_path(cell_id):
    return os.path.join(CHUNK_DIR, f"cell_{cell_id:03d}.npz")


def select_cells(cells):
    """按 MODE 过滤清单：对标=4 经典锚点；批产=其余 480 个；试产=3 个代表单胞。"""
    if MODE == "对标":
        return [c for c in cells if c["类别"] == "锚点-对标"]
    if MODE == "批产":
        return [c for c in cells if c["类别"] != "锚点-对标"]
    if MODE == "试产":
        return [c for c in cells
                if c["rho"] == TRIAL_RHO
                and (c["theta1"], c["theta2"], c["theta3"]) in TRIAL_THETAS]
    raise ValueError(f"未知 MODE: {MODE}")


def save_chunk(cell, results):
    """一个 cell 的全部实现完成即写分块（断点续跑的最小单位）。"""
    CH = np.array([item["CH"] if item["CH"] is not None else np.full((6, 6), np.nan)
                   for item in results])
    np.savez(
        chunk_path(cell["cell_id"]),
        cell_id=cell["cell_id"], global_id=cell["全局号"], rho=cell["rho"],
        theta=np.array([cell["theta1"], cell["theta2"], cell["theta3"]]),
        category=cell["类别"], stem=cell["stem"], base_seed=cell["全局号"] * 100,
        CH=CH,
        rows=np.array([item["row"] for item in results], dtype=object),
    )


def main():
    assert MODE in REALIZATIONS, "MODE 必须是 '对标' 或 '批产'"
    R = REALIZATIONS[MODE]
    os.makedirs(CHUNK_DIR, exist_ok=True)
    if SAVE_VOXELS:
        os.makedirs(VOXEL_DIR, exist_ok=True)

    cells = select_cells(read_cells())
    todo = [c for c in cells if not os.path.exists(chunk_path(c["cell_id"]))]
    skipped = len(cells) - len(todo)
    units = [(cell, r, None) for cell in todo for r in range(R)]
    print(f"模式={MODE}  R={R}  cell {len(todo)}/{len(cells)} 待算"
          f"（{skipped} 个已有分块跳过）  单元 {len(units)}  WORKERS={WORKERS}")
    print(f"分块目录: {CHUNK_DIR}")

    write_header = not os.path.exists(PROGRESS_CSV)
    progress = open(PROGRESS_CSV, "a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(progress, fieldnames=ROW_COLUMNS)
    if write_header:
        writer.writeheader()

    context = mp.get_context("spawn")
    started = time.perf_counter()
    done_units = 0
    failures = []
    peak_rss = 0.0

    with context.Pool(WORKERS, initializer=_limit_threads) as pool:
        # 单元按 cell 主序、r 次序提交，imap 保序返回，cell 边界处落盘分块
        for cell in todo:
            results = []
            for item in pool.imap(work_unit, ((cell, r) for r in range(R))):
                results.append(item)
                done_units += 1
                row = item["row"]
                progress_row = {key: row.get(key, "") for key in ROW_COLUMNS}
                progress_row["seconds"] = f"{item['seconds']:.1f}"
                writer.writerow(progress_row)
                progress.flush()
                if row["status"] != "OK":
                    failures.append((row["stem"], row["realization"], row["status"]))
                if item.get("peak_rss_mb"):
                    peak_rss = max(peak_rss, item["peak_rss_mb"])
                mark = row["c11"] if row["status"] == "OK" else row["status"]
                print(f"[{done_units}/{len(units)}] {row['stem']} r={row['realization']:02d} "
                      f"C11={mark} 孤岛={row.get('removed_island_voxels', '-')} "
                      f"({item['seconds']:.0f} s)", flush=True)
            save_chunk(cell, results)

    progress.close()
    elapsed = time.perf_counter() - started
    avg = elapsed / max(done_units, 1)
    print(f"\n完成：{done_units} 单元 / {len(todo)} cell，总耗时 {elapsed / 3600:.2f} h，"
          f"平均 {avg:.0f} s/单元，吞吐 {done_units / max(elapsed, 1):.3f} 单元/s（{WORKERS} 进程）")
    if peak_rss:
        print(f"worker 峰值内存（单进程 working set）: {peak_rss:.0f} MB；"
              f"{WORKERS} 进程合计上限约 {peak_rss * WORKERS / 1000:.1f} GB")
    if failures:
        print(f"失败单元 {len(failures)} 个:")
        for stem, r, message in failures:
            print(f"  {stem} r={r}: {message}")


def rescue_main():
    """补算模式：扫描对标 cell 的已有分块，对失败单元（孤岛超限）用
    RESCUE_N 网格同种子重试一次，成功则回填分块并在 status 标注。
    对应方案 §7 预案："该 cell 单独升 n=80 重算并在明细标注"。
    """
    cells = [c for c in read_cells() if c["类别"] == "锚点-对标"]
    cache = {}
    units = []
    for cell in cells:
        path = chunk_path(cell["cell_id"])
        if not os.path.exists(path):
            continue
        chunk = np.load(path, allow_pickle=True)
        failed = [r for r in range(chunk["CH"].shape[0])
                  if np.isnan(chunk["CH"][r, 0, 0])]
        cache[cell["cell_id"]] = [path, chunk["CH"], chunk["rows"], False]
        units.extend((cell, r, RESCUE_N) for r in failed)
    print(f"补算模式：{len(units)} 个失败单元将用 n={RESCUE_N} 重试，"
          f"涉及 {len({u[0]['cell_id'] for u in units})} 个 cell")
    if not units:
        return

    write_header = not os.path.exists(PROGRESS_CSV)
    progress = open(PROGRESS_CSV, "a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(progress, fieldnames=ROW_COLUMNS)
    if write_header:
        writer.writeheader()

    context = mp.get_context("spawn")
    started = time.perf_counter()
    rescued = 0
    with context.Pool(WORKERS, initializer=_limit_threads) as pool:
        for (cell, r, _), item in zip(units, pool.imap(work_unit, units)):
            row = item["row"]
            writer.writerow({key: row.get(key, "") for key in ROW_COLUMNS})
            progress.flush()
            note = row["status"]
            if item["CH"] is not None:
                entry = cache[cell["cell_id"]]
                entry[1][r] = np.array(item["CH"])
                entry[2][r] = row
                entry[3] = True
                rescued += 1
            print(f"[{cell['stem']} r={r:02d}] {note} ({item['seconds']:.0f} s)",
                  flush=True)

    for cell_id, (path, CH, rows, changed) in cache.items():
        if changed:
            stem_cell = next(c for c in cells if c["cell_id"] == cell_id)
            np.savez(path, cell_id=cell_id, global_id=stem_cell["全局号"],
                     rho=stem_cell["rho"],
                     theta=np.array([stem_cell["theta1"], stem_cell["theta2"],
                                     stem_cell["theta3"]]),
                     category=stem_cell["类别"], stem=stem_cell["stem"],
                     base_seed=stem_cell["全局号"] * 100, CH=CH, rows=rows)
    progress.close()
    print(f"\n补算完成：{rescued}/{len(units)} 个失败单元被救回，"
          f"总耗时 {(time.perf_counter() - started) / 60:.1f} 分钟；"
          f"其余仍失败单元将在对标报告中按有效实现数(<15)记录")


if __name__ == "__main__":
    if MODE == "补算":
        rescue_main()
    else:
        main()
