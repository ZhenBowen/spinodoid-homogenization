# spinodoid-homogenization

Batch generation and computational homogenization of spinodoid unit cells, building an effective stiffness database for surrogate modeling and multiscale topology optimization.

# 工作区总览 —— 旋节线单胞可视化与均匀化

按项目环节编号组织文件夹；`01~04` 为原有资料/代码（**只读，不修改**），`05` 以后为本次工作新增。每个环节的方案、代码、输出全部收在自己文件夹内，方案文档统一命名 `方案.md`。

## 目录地图

| 文件夹 | 属性 | 内容 |
|---|---|---|
| `01-论文资料/` | 原有 | Fernando 论文正文与 SI 的 PDF/Markdown、博士论文对应章节 |
| `02-原版单胞生成代码/` | 原有（只读） | `Spinodal_Professional_Studio.py`：四种固定锥角（各向同性/立方/层状/柱状）单胞生成，已由 05 取代 |
| `03-原版平滑衔接图代码/` | 原有（只读） | `Spinodal_Transition_Studio.py`：两单胞平滑衔接（不在本项目范围） |
| `04-原版衔接过程代码/` | 原有（只读） | `generate_transition_process_figures.py`：衔接过程展示（不在本项目范围） |
| `05-任意锥角单胞生成/` | 新增 | 任意 theta1/theta2/theta3 锥角单胞生成：`方案.md`、`spinodal_cell_lib.py`（函数库，v2 起配额采样 + pyvista 惰性导入）、`生成单胞.py`（v2 起为按需渲染工具，种子与 08 的 r=0 对齐）、`输出-存档-v1-N100/`（v1 的 26 张 PNG，已存档） |
| `06-单胞均匀化/` | 新增 | 计算均匀化求等效弹性矩阵 CH + 方向杨氏模量弹性曲面：`方案.md`、`homogenization_lib.py`（v2 起 pyvista 惰性导入）、`均匀化计算.py`（v2 起为单点调试用，批量已移交 08）、`自检.py`、`生成交互视图.py`、`导出弹性张量表.py`、`结果-存档-v1-单实现N100/`（v1 全部 84 项结果，已存档） |
| `07-外部代码参考/` | 新增 | 克隆的外部仓库供审读：`homogenization/`（Dong 149 行 Matlab 均匀化，06 的移植蓝本）、`FFT-based-Homogenization/`（FFT 方法参考） |
| `08-代理模型数据库/` | 新增（**当前主线**） | 为多尺度拓扑优化建代理模型数据库（输入 rho+3θ → 输出 CH）：`方案.md` 为 **v2 修订版交接文档**（分步停检制五步执行；26 组重算已取消）。脚本：`数据库采样.py`（500 单胞清单）、`数据库计算.py`（多进程执行器，对标/批产共用）、`对标报告.py`（步骤 3）、`数据库汇总.py`（步骤 5，含置换对称工具）；输出目录 `采样清单/ 冒烟测试/ 对标验证/ 数据库/ 展示图/` |

## 流水线

```
01-论文资料 ──理论依据──▶ 05-任意锥角单胞生成 ──同 seed/同实现──▶ 06-单胞均匀化
      02-原版单胞生成代码 ──升级参照──▶ 05                          │
      07-外部代码参考/homogenization ──移植蓝本──▶ 06              ▼
                                    08-代理模型数据库（当前主线：500 单胞清单 →
                                        多进程批产 → 对标验证 → 汇总，分步停检制）

v1 产物（26 组、N=100、单实现）已存档：
  05/输出-存档-v1-N100/（26 张 PNG）、06/结果-存档-v1-单实现N100/（84 项）
```

## 运行方式（均为"改参数面板后直接运行"，无命令行参数）

```bash
# 08 主线（按方案.md 分步停检制推进）
D:/Anaconda3/envs/py311/python.exe 08-代理模型数据库/数据库采样.py
D:/Anaconda3/envs/py311/python.exe 08-代理模型数据库/数据库计算.py   # 改 MODE=对标/批产

# 05/06 辅助工具
D:/Anaconda3/envs/py311/python.exe 05-任意锥角单胞生成/生成单胞.py   # 按需渲染单胞 PNG
D:/Anaconda3/envs/py311/python.exe 06-单胞均匀化/均匀化计算.py       # 单点调试
D:/Anaconda3/envs/py311/python.exe 06-单胞均匀化/自检.py             # 验证套件
```

Python 解释器固定使用 `D:\Anaconda3\envs\py311\python.exe`（Python 3.11，numpy/scipy/scikit-image/pyvista/pyamg/plotly 齐备；pyamg 供 06 的 AMG 预条件（缺失时自动回退块 Jacobi），plotly 与 pyvista[jupyter] 供交互 HTML 导出）。

## 命名规范

- **单胞 stem**：所有环节的输出共用同一 stem，保证跨环节同序对应——
  `Spinodal_rho-0.5_m-05_theta1-30_theta2-30_theta3-00`
  （字段顺序 rho → m → theta1/2/3；数字补零，文件管理器文本排序 = 数值排序）
- **stem 后缀**：单胞渲染图 `.png` / 几何模型 `.ply` / 均匀化弹性曲面 `_Esurface.png` / 体素场 `_chi.npy`
- **文档**：每个环节的方案统一叫 `方案.md`，放在该环节文件夹内；根目录只留本 README
- **结果汇总**：均匀化结果统一收在 `06-单胞均匀化/结果/`，汇总表固定名 `均匀化汇总.csv`
