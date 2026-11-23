# -*- coding: utf-8 -*-
"""
导出 26 个单胞的等效弹性张量为 xlsx：每个单胞一个工作表（完整 6x6 矩阵），
另附一个"总览"索引表（E_max/E_min、各向异性比、跳转链接）。

数据来源：结果/完整刚度矩阵.npz（完整 6x6，含法向-剪切耦合项；
CSV 只存了 9 个正交分量，不适合展示完整张量）。
直接运行本文件即可。
"""

import csv
import os
import sys

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.hyperlink import Hyperlink

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(HERE, "结果")
CSV_PATH = os.path.join(RESULT_DIR, "均匀化汇总.csv")
CACHE_PATH = os.path.join(RESULT_DIR, "完整刚度矩阵.npz")
OUT_PATH = os.path.join(RESULT_DIR, "等效弹性张量.xlsx")

VOIGT_LABELS = ["11", "22", "33", "23", "13", "12"]

HEADER_FILL = PatternFill("solid", fgColor="D9E2F3")
INFO_FILL = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="999999")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center")


def read_rows():
    """读汇总 CSV（兼容被 WPS 另存成 GBK 的情况）。"""
    for encoding in ("utf-8-sig", "gbk"):
        try:
            with open(CSV_PATH, encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"无法解码 {CSV_PATH}（尝试过 utf-8 与 GBK）")


def sheet_name(row):
    """工作表名：t90-90-90 形式（Excel 表名限 31 字符且不含特殊符号）。"""
    return "t{theta1:g}-{theta2:g}-{theta3:g}".format(
        theta1=float(row["theta1"]),
        theta2=float(row["theta2"]),
        theta3=float(row["theta3"]),
    )


def write_matrix_sheet(workbook, row, CH):
    sheet = workbook.create_sheet(sheet_name(row))

    info_rows = [
        ("单胞标识 (stem)", row["stem"]),
        ("theta1 / theta2 / theta3",
         f"{float(row['theta1']):g} / {float(row['theta2']):g} / {float(row['theta3']):g} deg"),
        ("rho / m / 体素网格", f"{row['rho']} / {row['m']} / {row['voxel_n']}^3"),
        ("E_max", f"{float(row['E_max']):.6f}  "
                  f"(theta {float(row['E_max_theta_deg']):.0f} deg, "
                  f"phi {float(row['E_max_phi_deg']):.0f} deg)"),
        ("E_min", f"{float(row['E_min']):.6f}  "
                  f"(theta {float(row['E_min_theta_deg']):.0f} deg, "
                  f"phi {float(row['E_min_phi_deg']):.0f} deg)"),
        ("各向异性比 E_max/E_min", row["anisotropy_ratio"]),
        ("说明", "Voigt 顺序 [11, 22, 33, 23, 13, 12]（23/13/12 为工程剪切分量）；"
                "基体 E=1、nu=0.3，矩阵无量纲"),
    ]
    sheet.cell(row=1, column=1, value="等效弹性矩阵 CH（Voigt 记法）").font = Font(bold=True)
    for i, (label, value) in enumerate(info_rows, start=2):
        sheet.cell(row=i, column=1, value=label).font = Font(bold=True)
        sheet.cell(row=i, column=1).fill = INFO_FILL
        sheet.cell(row=i, column=2, value=value)

    # 6x6 矩阵区：表头行/列 + 数值
    top = len(info_rows) + 3
    sheet.cell(row=top, column=1, value="CH").font = Font(bold=True)
    sheet.cell(row=top, column=1).fill = HEADER_FILL
    for j, label in enumerate(VOIGT_LABELS):
        cell = sheet.cell(row=top, column=2 + j, value=label)
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER
    for i, row_label in enumerate(VOIGT_LABELS):
        cell = sheet.cell(row=top + 1 + i, column=1, value=row_label)
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER
        for j in range(6):
            cell = sheet.cell(row=top + 1 + i, column=2 + j,
                              value=float(CH[i, j]))
            cell.number_format = "0.000000"
            cell.border = BORDER

    sheet.column_dimensions["A"].width = 30
    for column in "BCDEFG":
        sheet.column_dimensions[column].width = 12
    sheet.freeze_panes = "B2"
    return sheet


def write_overview_sheet(workbook, rows):
    sheet = workbook.active
    sheet.title = "总览"
    sheet.cell(row=1, column=1,
               value="26 个旋节线单胞的等效弹性张量索引"
                     "（点击最后一列跳转到对应 6x6 矩阵）").font = Font(bold=True)

    headers = ["序号", "theta1", "theta2", "theta3",
               "E_max", "E_min", "E_max/E_min", "跳转"]
    for j, header in enumerate(headers, start=1):
        cell = sheet.cell(row=3, column=j, value=header)
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER

    for i, row in enumerate(rows):
        values = [i + 1, float(row["theta1"]), float(row["theta2"]),
                  float(row["theta3"]), float(row["E_max"]),
                  float(row["E_min"]), float(row["anisotropy_ratio"])]
        for j, value in enumerate(values, start=1):
            cell = sheet.cell(row=4 + i, column=j, value=value)
            cell.border = BORDER
            if j >= 2:
                cell.number_format = "0" if j <= 4 else "0.000000"
                cell.alignment = CENTER
        link = sheet.cell(row=4 + i, column=8, value=sheet_name(row))
        link.hyperlink = Hyperlink(ref=link.coordinate,
                                   location=f"'{sheet_name(row)}'!A1")
        link.font = Font(color="0563C1", underline="single")
        link.border = BORDER
        link.alignment = CENTER

    widths = [6, 8, 8, 8, 10, 10, 12, 12]
    for j, width in enumerate(widths, start=1):
        sheet.column_dimensions[chr(64 + j)].width = width
    sheet.freeze_panes = "A4"


def main():
    rows = read_rows()
    cache = np.load(CACHE_PATH, allow_pickle=True)
    if not np.array_equal(cache["stems"],
                          np.array([row["stem"] for row in rows])):
        raise RuntimeError("完整刚度矩阵.npz 与汇总 CSV 的单胞列表不一致，"
                           "请先重跑 生成交互视图.py 刷新缓存。")
    matrices = cache["CH"]

    workbook = Workbook()
    write_overview_sheet(workbook, rows)
    for row, CH in zip(rows, matrices):
        write_matrix_sheet(workbook, row, CH)

    workbook.save(OUT_PATH)
    print(f"完成: {OUT_PATH}（总览 + {len(rows)} 个单胞工作表, "
          f"{os.path.getsize(OUT_PATH) / 1e3:.0f} KB）")


if __name__ == "__main__":
    main()
