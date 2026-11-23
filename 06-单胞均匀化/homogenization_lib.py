# -*- coding: utf-8 -*-
"""
旋节线体素单胞的计算均匀化：等效弹性矩阵 CH 与方向杨氏模量弹性曲面。

方法移植自 Dong, Tang & Zhao (2018) 的 149 行 Matlab 均匀化代码
(A 149 Line Homogenization Code for Three-Dimensional Cellular Materials
Written in Matlab, ASME J. Eng. Mater. Technol., doi:10.1115/1.4040555；
原码见 07-外部代码参考/homogenization/)，要点：

  - hex8 单元 + 3x3x3 高斯积分，单元刚度按 Lame 参数 lambda/mu 分解预计算；
  - 周期性边界通过对面节点合并实现（周期节点网格 nx*ny*nz）；
  - 6 个单位宏观应变工况，载荷为单元级特征应变 F = ∫ B^T C(x) eps0；
  - 空洞体素刚度为 0、相关自由度直接消元（无 Ersatz 模量）；
  - PCG 求解（Matlab ichol 预条件换为 scipy spilu，失败退回 Jacobi）；
  - CH 由能量双重求和得到。

Voigt 顺序全程统一为 [eps11, eps22, eps33, gamma23, gamma13, gamma12]
（gamma 为工程剪切），与 Dong 代码 2025-05 修复后的版本一致。

体素场 chi 由 05-任意锥角单胞生成/spinodal_cell_lib.compute_solid_voxels 提供。
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage

# pyvista 仅渲染弹性曲面时需要，惰性导入（见 render_youngs_surface），
# 使 FEM 子进程 import 本库不加载 VTK（每 worker 省约 300MB 内存）。

# 单元 8 个角点在 (di,dj,dk)∈{0,1}^3 下的局部编号顺序，
# 与 hexahedron() 的 B 矩阵节点顺序一一对应
_LOCAL_CORNERS = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)

# 求解器
SOLVER_RTOL = 1e-8
SOLVER_MAXITER = 5000


# ==========================================
# 材料与单元
# ==========================================

def lame_parameters(E, nu):
    """各向同性 Lame 参数 (lambda, mu)。"""
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


def isotropic_stiffness(E, nu):
    """各向同性 6x6 Voigt 刚度矩阵（工程剪切约定），用作解析参照。"""
    lam, mu = lame_parameters(E, nu)
    C = np.zeros((6, 6))
    C[:3, :3] = lam * np.ones((3, 3)) + 2.0 * mu * np.eye(3)
    C[3:, 3:] = mu * np.eye(3)
    return C


def hexahedron(a, b, c):
    """边长 2a x 2b x 2c 的 hex8 单元（3x3x3 高斯积分）。

    返回 lambda/mu 分解的单元刚度 (24x24) 与特征应变载荷 (24x6)，
    局部自由度顺序 = 8 节点 x (ux,uy,uz)，节点顺序同 _LOCAL_CORNERS。
    """
    C_mu = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    C_lambda = np.zeros((6, 6))
    C_lambda[:3, :3] = 1.0

    # 参考单元角点坐标（与 _LOCAL_CORNERS 同序）
    corners = np.array([
        [-a, a, a, -a, -a, a, a, -a],
        [-b, -b, b, b, -b, -b, b, b],
        [-c, -c, -c, -c, c, c, c, c],
    ])  # (3, 8)

    gauss = (-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0))
    weights = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)

    ke_lambda = np.zeros((24, 24))
    ke_mu = np.zeros((24, 24))
    fe_lambda = np.zeros((24, 6))
    fe_mu = np.zeros((24, 6))

    # 参考单元角点符号（与 _LOCAL_CORNERS 同序），形函数
    # N_a = (1+s_x·x)(1+s_y·y)(1+s_z·z)/8，导数按符号组合直接生成
    signs = np.array([
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ])

    for i, x in enumerate(gauss):
        for j, y in enumerate(gauss):
            for k, z in enumerate(gauss):
                reference_grad = np.empty((3, 8))
                for a, (sx, sy, sz) in enumerate(signs):
                    reference_grad[0, a] = sx * (1 + sy * y) * (1 + sz * z) / 8.0
                    reference_grad[1, a] = sy * (1 + sx * x) * (1 + sz * z) / 8.0
                    reference_grad[2, a] = sz * (1 + sx * x) * (1 + sy * y) / 8.0

                jac = reference_grad @ corners.T               # (3, 3)
                det_jac = np.linalg.det(jac)
                if det_jac <= 0.0:
                    raise RuntimeError("单元雅可比行列式非正，角点顺序配置有误。")
                grad = np.linalg.solve(jac, reference_grad)    # dN/dx (3, 8)

                B = np.zeros((6, 24))
                for node in range(8):
                    gx, gy, gz = grad[:, node]
                    B[:, 3 * node:3 * node + 3] = [
                        [gx, 0.0, 0.0],
                        [0.0, gy, 0.0],
                        [0.0, 0.0, gz],
                        [0.0, gz, gy],
                        [gz, 0.0, gx],
                        [gy, gx, 0.0],
                    ]

                w = det_jac * weights[i] * weights[j] * weights[k]
                ke_lambda += w * B.T @ C_lambda @ B
                ke_mu += w * B.T @ C_mu @ B
                fe_lambda += w * B.T @ C_lambda
                fe_mu += w * B.T @ C_mu

    return ke_lambda, ke_mu, fe_lambda, fe_mu


# ==========================================
# 网格拓扑（周期性边界）
# ==========================================

def periodic_element_dofs(nx, ny, nz):
    """(nel, 24) 单元自由度表，对面节点已合并（周期节点编号 i+j*nx+k*nx*ny）。

    单元顺序与 chi.ravel() 的 C 顺序一致（i 最快），两者直接按行对应。
    """
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    edof = np.empty((nx * ny * nz, 24), dtype=np.int32)
    for slot, (di, dj, dk) in enumerate(_LOCAL_CORNERS):
        node = (((i + di) % nx) + ((j + dj) % ny) * nx
                + ((k + dk) % nz) * nx * ny).ravel()
        edof[:, 3 * slot] = 3 * node
        edof[:, 3 * slot + 1] = 3 * node + 1
        edof[:, 3 * slot + 2] = 3 * node + 2
    return edof


def element_corner_positions(nx, ny, nz, lx, ly, lz, subset=None):
    """各单元 8 个角点的物理坐标 (nel, 8, 3)（合并前的真实坐标，用于均匀应变场）。

    subset 给定时只返回对应单元（用于只取固体单元）。
    """
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    if subset is not None:
        i, j, k = i.ravel()[subset], j.ravel()[subset], k.ravel()[subset]
    else:
        i, j, k = i.ravel(), j.ravel(), k.ravel()
    origin = np.stack((i * dx, j * dy, k * dz), axis=1)        # (nel, 3)
    corners = np.empty((origin.shape[0], 8, 3))
    for slot, (di, dj, dk) in enumerate(_LOCAL_CORNERS):
        corners[:, slot, 0] = origin[:, 0] + di * dx
        corners[:, slot, 1] = origin[:, 1] + dj * dy
        corners[:, slot, 2] = origin[:, 2] + dk * dz
    return corners


def _periodic_component_labels(chi):
    """周期 6-连通分量标记（任务一核心实现）。

    数学依据：6-连通（面共享）意义下，任何穿越周期边界的连通路径都必
    经过某一对相对面上的共位固体素对（x: (0,j,k)~(nx-1,j,k)，y、z 同
    理）。因此先做普通 6-连通标记，再对三对相对面上共位固体素的标签做
    并查集合并，即得环面（商空间）上的连通分量。面接触以外的边/角接触
    在 6-连通下不合并——材料连续性的物理定义就是面共享。
    """
    labels, n = ndimage.label(chi)            # 普通 6-连通（默认结构）
    if n <= 1:
        return labels, int(n)
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb

    if chi.shape[0] > 1:
        mask = chi[0] & chi[-1]
        for a, b in zip(labels[0][mask], labels[-1][mask]):
            union(a, b)
    if chi.shape[1] > 1:
        mask = chi[:, 0] & chi[:, -1]
        for a, b in zip(labels[:, 0][mask], labels[:, -1][mask]):
            union(a, b)
    if chi.shape[2] > 1:
        mask = chi[:, :, 0] & chi[:, :, -1]
        for a, b in zip(labels[:, :, 0][mask], labels[:, :, -1][mask]):
            union(a, b)

    lookup = np.zeros(n + 1, dtype=np.int64)
    roots = {}
    for lab in range(1, n + 1):
        root = find(lab)
        if root not in roots:
            roots[root] = len(roots) + 1
        lookup[lab] = roots[root]
    return lookup[labels], len(roots)


def largest_solid_component(chi, max_removed_fraction=0.01, periodic=True,
                            mode="largest", return_info=False):
    """固体连通性预处理（v3：周期感知、策略可配置、全程可追踪）。

    2026-11-23 修改（第一轮修复·任务一）：
      - 旧行为的 ndimage.label 是普通 6-连通，不感知周期边界：横穿边界
        的层/柱会被误判成多个分量，甚至触发"结构破碎"误报。
      - 新默认 periodic=True：普通 6-连通标记 + 三对相对面共实体素的
        标签合并（周期 6-连通）。periodic=False 可复现旧行为。
      - mode（孤岛策略，显式化）：
          "largest"  保留最大分量；孤岛体素占比 > max_removed_fraction
                     时报错（旧默认行为，但现在带周期信息）；
          "none"     不剔除，原样返回（多分量时 FEM 刚度矩阵会因各浮动
                     分量的刚体模态而奇异，调用方自负）；
          "error"    存在多于一个分量即报错。
      - return_info=True 时返回 (chi, removed, info)，info 含
        rho_before / rho_after / n_components_nonperiodic /
        n_components_periodic / removed_voxels / removed_fraction /
        connectivity_status。
    默认返回 (chi, removed)，与旧调用方完全兼容。
    """
    chi = np.asarray(chi, dtype=bool)
    labels_np, n_np = ndimage.label(chi)                 # 普通 6-连通
    if periodic:
        labels, n_comp = _periodic_component_labels(chi)
    else:
        labels, n_comp = labels_np, int(n_np)

    info = {
        "rho_before": float(chi.mean()),
        "rho_after": float(chi.mean()),
        "n_components_nonperiodic": int(n_np),
        "n_components_periodic": int(n_comp),
        "removed_voxels": 0,
        "removed_fraction": 0.0,
        "connectivity_status": "single" if n_comp == 1 else "multi",
    }
    removed = 0
    if n_comp > 1:
        if mode == "error":
            raise RuntimeError(
                f"固体含 {n_comp} 个周期{'（periodic=True）' if periodic else ''}"
                f"连通分量（普通 6-连通为 {int(n_np)} 个），mode='error' 拒绝处理。")
        if mode == "none":
            if return_info:
                return chi, 0, info
            return chi, 0
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = int(sizes.argmax())
        n_solid = int(chi.sum())
        removed = n_solid - int(sizes[largest])
        if removed > max_removed_fraction * n_solid:
            raise RuntimeError(
                f"固体体素含 {n_comp} 个互不连通的团块（周期连通 "
                f"{n_comp}，普通 6-连通 {int(n_np)}），剔除孤岛将移除 "
                f"{removed}/{n_solid}（>{max_removed_fraction:.0%}）个体素，"
                "结构疑似破碎，请检查 rho/锥角或提高网格分辨率；"
                "如确认需保留多分量，可用 mode='none'。")
        chi = labels == largest
        info.update(rho_after=float(chi.mean()), removed_voxels=int(removed),
                    removed_fraction=removed / max(n_solid, 1),
                    connectivity_status=f"largest_kept_of_{n_comp}")
    if return_info:
        return chi, removed, info
    return chi, removed


# ==========================================
# 装配与求解
# ==========================================

def assemble(edof, chi, lam0, mu0, ke_lambda, ke_mu, fe_lambda, fe_mu, chunk=32768):
    """装配周期自由度上的 K 与 F，只装配固体单元（空洞单元刚度为零）。

    返回 (edof_map, K, F, ndof)：edof_map 为固体单元自由度到压缩编号的映射。
    """
    solid = np.flatnonzero(chi.ravel())
    edof_solid = edof[solid]                                  # (nsolid, 24)
    active_dofs, inverse = np.unique(edof_solid.ravel(), return_inverse=True)
    edof_map = inverse.reshape(edof_solid.shape).astype(np.int32)
    ndof = active_dofs.size

    lam_solid = np.full(solid.size, lam0)
    mu_solid = np.full(solid.size, mu0)

    k_rows, k_cols, k_vals = [], [], []
    f_rows, f_cols, f_vals = [], [], []

    for start in range(0, solid.size, chunk):
        stop = min(start + chunk, solid.size)
        rows = np.repeat(edof_map[start:stop], 24, axis=1).ravel()
        cols = np.tile(edof_map[start:stop], (1, 24)).ravel()
        vals = (np.outer(lam_solid[start:stop], ke_lambda.ravel())
                + np.outer(mu_solid[start:stop], ke_mu.ravel()))
        k_rows.append(rows)
        k_cols.append(cols)
        k_vals.append(vals.ravel())

        fe = (lam_solid[start:stop, None, None] * fe_lambda[None]
              + mu_solid[start:stop, None, None] * fe_mu[None])   # (nc, 24, 6)
        f_rows.append(np.repeat(edof_map[start:stop], 6, axis=1).ravel())
        f_cols.append(np.tile(np.arange(6), 24 * (stop - start)))
        f_vals.append(fe.ravel())

    K = sp.coo_matrix(
        (np.concatenate(k_vals), (np.concatenate(k_rows), np.concatenate(k_cols))),
        shape=(ndof, ndof),
    ).tocsr()
    F = sp.coo_matrix(
        (np.concatenate(f_vals),
         (np.concatenate(f_rows), np.concatenate(f_cols))),
        shape=(ndof, 6),
    ).tocsr().toarray()
    # ke 对称保证 K 天然对称（浮点求和顺序差异 ~1e-16，不再显式对称化省内存）
    return solid, edof_map, K, F, ndof


def _node_block_jacobi(K_ff):
    """节点块 Jacobi 预条件子：每节点 3x3 对角块的逆，保持对称正定。

    对弹性问题比对角 Jacobi 快数倍，且不引入任何外部依赖。
    （钉住整节点后，剩余自由度按节点 3 个一组连续排列，块划分自然对齐。）
    """
    n_dof = K_ff.shape[0]
    coo = K_ff.tocoo()
    same_node = coo.row // 3 == coo.col // 3
    blocks = np.zeros((n_dof // 3, 3, 3))
    blocks[coo.row[same_node] // 3,
           coo.row[same_node] % 3,
           coo.col[same_node] % 3] = coo.data[same_node]
    inverse_blocks = np.linalg.inv(blocks)

    def apply(vector):
        return np.einsum("nij,nj->ni", inverse_blocks,
                         vector.reshape(-1, 3)).ravel()

    return spla.LinearOperator((n_dof, n_dof), matvec=apply)


def _amg_preconditioner(K_ff):
    """pyamg 平滑聚合 AMG，以 3 个刚体平移作为近似零空间。

    弹性问题配 AMG 后 PCG 迭代数从 ~1000 降到 ~35（实测 n=48 柱状单胞），
    是全量 26 个单胞能在分钟级完成的关键。pyamg 未安装时返回 None，
    由调用方回退到块 Jacobi。
    """
    try:
        import pyamg
    except ImportError:
        return None
    n_dof = K_ff.shape[0]
    translations = np.zeros((n_dof, 3))
    for component in range(3):
        translations[component::3, component] = 1.0
    hierarchy = pyamg.smoothed_aggregation_solver(
        K_ff.tocsr(), B=translations, max_coarse=10
    )
    return hierarchy.aspreconditioner()


def solve_load_cases(K, F, rtol=SOLVER_RTOL, maxiter=SOLVER_MAXITER):
    """钉住最小活跃节点消除刚体平动，PCG 逐工况求解 6 个载荷向量。

    预条件子优先 AMG（pyamg），缺失时回退节点块 Jacobi；两者都对称正定，
    与 CG 兼容。（Matlab 原码用 ichol 的 L·L'；scipy 的 spilu 是非对称
    不完全 LU，直接喂给 CG 会破坏收敛性，故不采用。）

    2026-11-23 修改（第一轮修复·任务四）：旧版只检查 scipy cg 的返回
    标志 info（非零=达到 maxiter），不计算真实残差——AMG 预条件下
    info=0 但实际残差未达 rtol 的情况会被漏判。现对每工况计算真实
    相对残差 r = ||K_ff x − F_f|| / ||F_f||（零右端项时退化为绝对残差
    并以 1e-10 判收敛），返回值从 (X, iterations) 改为 (X, info)，
    info = {"iterations", "residuals", "converged"}。唯一调用方
    homogenize_voxels 已同步更新。
    """
    ndof = K.shape[0]
    diag = np.asarray(K.diagonal())
    if np.any(diag <= 0.0):
        raise RuntimeError("刚度矩阵存在非正对角自由度，装配可能出错。")
    pinned = np.arange(3)
    free = np.setdiff1d(np.arange(ndof), pinned)

    K_ff = K[free][:, free].tocsc()
    F_ff = F[free]
    M = _amg_preconditioner(K_ff) or _node_block_jacobi(K_ff)

    X = np.zeros((ndof, 6))
    info = {"iterations": [], "residuals": [], "converged": []}
    for case in range(6):
        b = F_ff[:, case]
        b_norm = float(np.linalg.norm(b))
        history = []
        solution, cg_info = spla.cg(
            K_ff, b, rtol=rtol, maxiter=maxiter, M=M,
            callback=lambda _x: history.append(1),
        )
        residual = float(np.linalg.norm(K_ff @ solution - b))
        if b_norm > 0.0:
            rel = residual / b_norm
            converged = (cg_info == 0) and (rel <= rtol)
        else:                       # 零右端项：解应为零，用绝对残差
            rel = residual
            converged = (cg_info == 0) and (rel <= 1e-10)
        if not converged:
            raise RuntimeError(
                f"PCG 第 {case + 1} 工况未收敛：scipy info={cg_info}，"
                f"真实相对残差 {rel:.3e} > rtol={rtol:.1e}"
                + ("（零右端项，绝对残差）" if b_norm == 0 else ""))
        X[free, case] = solution
        info["iterations"].append(len(history))
        info["residuals"].append(rel)
        info["converged"].append(converged)
    return X, info


# ==========================================
# 均匀化
# ==========================================

def _homogeneous_element_displacements(corners):
    """6 个单位宏观应变对应的单元节点位移 (nel, 24, 6)。

    均匀应变场的位移 u_i = eps0[i,j] * x_j 对线性单元精确，满足 ke·X0 = fe。
    局部自由度顺序与 edof 一致：节点序号 * 3 + 位移分量。
    """
    strain_tensor = np.zeros((6, 3, 3))  # [工况][位移分量][坐标分量]
    strain_tensor[0, 0, 0] = 1.0                    # eps11
    strain_tensor[1, 1, 1] = 1.0                    # eps22
    strain_tensor[2, 2, 2] = 1.0                    # eps33
    strain_tensor[3, 1, 2] = strain_tensor[3, 2, 1] = 0.5   # gamma23
    strain_tensor[4, 0, 2] = strain_tensor[4, 2, 0] = 0.5   # gamma13
    strain_tensor[5, 0, 1] = strain_tensor[5, 1, 0] = 0.5   # gamma12

    u = np.einsum("eaj,cij->eaic", corners, strain_tensor)  # (nel, 8, 3, 6)
    return u.reshape(corners.shape[0], 24, 6)


def homogenized_stiffness(edof_map, X, corners, lam, mu,
                          ke_lambda, ke_mu, volume):
    """能量法求 6x6 CH：CH_ij = <eps(u_i) : C(x) : eps(u_j)>。"""
    X0 = _homogeneous_element_displacements(corners)          # (ns, 24, 6)
    D = X0 - X[edof_map]                                     # 总位移（波动+均匀）
    D_lambda = np.einsum("eai,ab->ebi", D, ke_lambda)         # ke·D 逐单元
    D_mu = np.einsum("eai,ab->ebi", D, ke_mu)
    quad_lambda = np.einsum("eai,eaj->eij", D, D_lambda)      # (ns, 6, 6)
    quad_mu = np.einsum("eai,eaj->eij", D, D_mu)
    CH = (np.einsum("e,eij->ij", lam, quad_lambda)
          + np.einsum("e,eij->ij", mu, quad_mu))
    CH /= volume
    return 0.5 * (CH + CH.T)


def _gauss_strain_operators(a, b, c):
    """与 hexahedron() 同一 3×3×3 高斯格式的应变算子 (ngp, 6, 24) 与权重。

    独立于 ke 的实现路径：直接给出每个高斯点的 B 矩阵，供应力平均法
    （Hill 条件校验）与逐点能量复核使用。节点顺序同 _LOCAL_CORNERS。
    """
    corners = np.array([
        [-a, a, a, -a, -a, a, a, -a],
        [-b, -b, b, b, -b, -b, b, b],
        [-c, -c, -c, -c, c, c, c, c],
    ])
    gauss = (-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0))
    weights = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)
    signs = np.array([
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ])
    B_list, w_list = [], []
    for i, x in enumerate(gauss):
        for j, y in enumerate(gauss):
            for k, z in enumerate(gauss):
                reference_grad = np.empty((3, 8))
                for node, (sx, sy, sz) in enumerate(signs):
                    reference_grad[0, node] = sx * (1 + sy * y) * (1 + sz * z) / 8.0
                    reference_grad[1, node] = sy * (1 + sx * x) * (1 + sz * z) / 8.0
                    reference_grad[2, node] = sz * (1 + sx * x) * (1 + sy * y) / 8.0
                jac = reference_grad @ corners.T
                grad = np.linalg.solve(jac, reference_grad)
                B = np.zeros((6, 24))
                for node in range(8):
                    gx, gy, gz = grad[:, node]
                    B[:, 3 * node:3 * node + 3] = [
                        [gx, 0.0, 0.0],
                        [0.0, gy, 0.0],
                        [0.0, 0.0, gz],
                        [0.0, gz, gy],
                        [gz, 0.0, gx],
                        [gy, gx, 0.0],
                    ]
                B_list.append(B)
                w_list.append(weights[i] * weights[j] * weights[k])
    return np.array(B_list), np.array(w_list)


def stress_average_CH(edof_map, X, corners, lam, mu, volume_fraction,
                      chunk=32768):
    """应力平均法等效刚度（Hill 条件独立校验路径，2026-11-23 新增）。

    CH_stress[:, k] = <sigma>_{E_k=1}：对每个单位宏观应变工况，由总位移
    场（仿射+波动）在高斯点求应变、经 C(x) 得应力、对整个 RVE 体积平均
    （空相单元不在装配集中应力为零，故需乘 volume_fraction =
    n_solid/n_total 把固相平均换算到全体积）。周期 BC 下 Hill 条件保证
    它与能量法 CH 一致，差异仅来自迭代残差——这是与能量法不同的独立
    同化公式，可校验 CH 组装与求解的正确性。
    """
    # 所有单元同尺寸（体素网格），由任一单元角点反推半边长
    dx = corners[0, 1, 0] - corners[0, 0, 0]
    dy = corners[0, 3, 1] - corners[0, 0, 1]
    dz = corners[0, 4, 2] - corners[0, 0, 2]
    B_gp, w_gp = _gauss_strain_operators(dx / 2.0, dy / 2.0, dz / 2.0)
    w_sum = float(w_gp.sum())
    X0 = _homogeneous_element_displacements(corners)      # (ns, 24, 6)
    D = X0 - X[edof_map]                                  # (ns, 24, 6)
    CH = np.zeros((6, 6))
    n = D.shape[0]
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        D_c = D[start:stop]                               # (nc, 24, 6)
        strain = np.einsum("gab,ebc->egac", B_gp, D_c)    # (nc, ngp, 6, 6)
        tr = strain[:, :, 0, :] + strain[:, :, 1, :] + strain[:, :, 2, :]
        sig = np.empty_like(strain)
        for a_ in range(3):
            sig[:, :, a_, :] = (lam[start:stop, None, None] * tr
                                + 2.0 * mu[start:stop, None, None]
                                * strain[:, :, a_, :])
        for a_ in range(3, 6):
            sig[:, :, a_, :] = (mu[start:stop, None, None]
                                * strain[:, :, a_, :])
        # 高斯加权平均 -> 单元平均应力 (nc, 6, 6cases)，再体积平均
        elem_sigma = np.einsum("g,egci->eci", w_gp, sig) / w_sum
        CH[:, :] += np.einsum("eci->ic", elem_sigma) / n
    CH *= volume_fraction         # 空相应力为零：固相平均 -> 全体积平均
    return 0.5 * (CH + CH.T)


def homogenize_voxels(chi, E_solid=1.0, nu_solid=0.3, side_length=1.0,
                      rtol=SOLVER_RTOL, island_mode="largest",
                      island_periodic=True):
    """主入口：固体体素场 chi (nx,ny,nz) -> 等效弹性矩阵 CH。

    side_length 为单胞边长（结果对尺度不敏感，只影响中间量纲）。
    island_mode / island_periodic 透传给 largest_solid_component
    （2026-11-23 第一轮修复·任务一：孤岛策略显式化、周期感知连通）。
    返回 dict：CH、CH_stress（应力平均法独立校验）、solve_residuals、
    connectivity 等诊断信息。
    """
    chi = np.asarray(chi, dtype=bool)
    if chi.ndim != 3 or chi.shape[0] < 2:
        raise ValueError("chi 必须是不小于 2x2x2 的三维数组。")
    chi, removed_islands, conn = largest_solid_component(
        chi, mode=island_mode, periodic=island_periodic,
        return_info=True)
    nx, ny, nz = chi.shape

    lam0, mu0 = lame_parameters(E_solid, nu_solid)
    ke_lambda, ke_mu, fe_lambda, fe_mu = hexahedron(
        side_length / nx / 2.0, side_length / ny / 2.0, side_length / nz / 2.0
    )
    edof = periodic_element_dofs(nx, ny, nz)
    solid, edof_map, K, F, ndof = assemble(
        edof, chi, lam0, mu0, ke_lambda, ke_mu, fe_lambda, fe_mu
    )
    X, solve_info = solve_load_cases(K, F, rtol=rtol)
    corners = element_corner_positions(nx, ny, nz, side_length,
                                       side_length, side_length, subset=solid)
    lam_solid = np.full(solid.size, lam0)
    mu_solid = np.full(solid.size, mu0)
    CH = homogenized_stiffness(
        edof_map, X, corners, lam_solid, mu_solid, ke_lambda, ke_mu,
        side_length ** 3,
    )
    # 应力平均法独立校验（Hill 条件）：与能量法 CH 之差应仅为求解残差量级
    CH_stress = stress_average_CH(edof_map, X, corners, lam_solid, mu_solid,
                                  volume_fraction=solid.size / (nx * ny * nz))
    scale = float(np.abs(CH).max())
    stress_check = float(np.abs(CH - CH_stress).max()) / scale
    return {
        "CH": CH,
        "CH_stress": CH_stress,
        "stress_vs_energy_rel": stress_check,
        "iterations": solve_info["iterations"],
        "solve_residuals": solve_info["residuals"],
        "solve_converged": solve_info["converged"],
        "n_dof": ndof,
        "nnz": int(K.nnz),
        "n_solid_voxels": int(solid.size),
        "density": float(chi.mean()),
        "removed_island_voxels": int(removed_islands),
        "connectivity": conn,
    }


def voigt_reuss_bounds(chi, E_solid=1.0, nu_solid=0.3):
    """Voigt（应变均匀）上界与 Reuss（应力均匀）下界的体积平均估计。"""
    lam0, mu0 = lame_parameters(E_solid, nu_solid)
    C_solid = isotropic_stiffness(E_solid, nu_solid)
    C_void = np.zeros((6, 6))
    fraction = float(chi.mean())
    C_voigt = fraction * C_solid + (1.0 - fraction) * C_void
    S_reuss = fraction * np.linalg.inv(C_solid) + (1.0 - fraction) * np.linalg.inv(C_void + 1e-12 * np.eye(6))
    return C_voigt, np.linalg.inv(S_reuss)


# ==========================================
# 方向杨氏模量与弹性曲面
# ==========================================

def directional_young_modulus(CH, n_theta=181, n_phi=361):
    """球面角网格上的方向杨氏模量 E(n) 及角度网格。"""
    S = np.linalg.inv(CH)
    theta = np.linspace(0.0, np.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    n1, n2, n3 = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)

    inverse_E = (
        S[0, 0] * n1**4 + S[1, 1] * n2**4 + S[2, 2] * n3**4
        + 2.0 * (S[0, 1] * n1**2 * n2**2 + S[0, 2] * n1**2 * n3**2
                 + S[1, 2] * n2**2 * n3**2)
        + S[3, 3] * n2**2 * n3**2 + S[4, 4] * n1**2 * n3**2
        + S[5, 5] * n1**2 * n2**2
    )
    return 1.0 / inverse_E, TH, PH


def youngs_extrema(E, TH, PH):
    """E 的最大/最小值及方向（theta 自 z 轴量起，phi 在 xy 面内自 x 轴量起，度）。"""
    flat = np.argmax(E)
    i_max, j_max = np.unravel_index(flat, E.shape)
    flat = np.argmin(E)
    i_min, j_min = np.unravel_index(flat, E.shape)
    return {
        "E_max": float(E[i_max, j_max]),
        "E_max_theta_deg": float(np.degrees(TH[i_max, j_max])),
        "E_max_phi_deg": float(np.degrees(PH[i_max, j_max])),
        "E_min": float(E[i_min, j_min]),
        "E_min_theta_deg": float(np.degrees(TH[i_min, j_min])),
        "E_min_phi_deg": float(np.degrees(PH[i_min, j_min])),
    }


def _times_bold_font():
    import os
    font_path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"),
                             "Fonts", "timesbd.ttf")
    return font_path if os.path.exists(font_path) else None


def add_info_text(plotter, text):
    """与 05 单胞图同款的信息框（左上角黑字 Times Bold）。"""
    kwargs = dict(text=text, position=(0.03, 0.95), font_size=24,
                  color="black", viewport=True, render=False)
    font_file = _times_bold_font()
    if font_file:
        kwargs["font_file"] = font_file
    else:
        kwargs["font"] = "times"
    actor = plotter.add_text(**kwargs)
    if hasattr(actor, "GetTextProperty"):
        prop = actor.GetTextProperty()
        prop.BoldOn()
        prop.SetJustificationToLeft()
        prop.SetVerticalJustificationToTop()


def render_youngs_surface(E, TH, PH, path, info_lines=None, cmap="rainbow"):
    """方向杨氏模量弹性曲面：r = E(n)，按 E 值着色，白底 + 色标 + 坐标轴。"""
    import pyvista as pv  # 惰性导入：FEM 路径不加载 VTK

    n1 = np.sin(TH) * np.cos(PH)
    n2 = np.sin(TH) * np.sin(PH)
    n3 = np.cos(TH)
    points = np.column_stack(
        ((E * n1).ravel(), (E * n2).ravel(), (E * n3).ravel())
    )
    grid = pv.StructuredGrid()
    grid.points = points
    grid.dimensions = (E.shape[0], E.shape[1], 1)

    plotter = pv.Plotter(off_screen=True, window_size=[2400, 1600])
    plotter.set_background("white")
    if info_lines:
        add_info_text(plotter, "\n".join(info_lines))
    plotter.add_mesh(
        grid,
        scalars=E.ravel(),
        cmap=cmap,
        clim=(float(E.min()), float(E.max())),
        show_scalar_bar=True,
        scalar_bar_args={"title": "E / E_solid", "vertical": True},
        smooth_shading=True,
        specular=0.5,
        ambient=0.35,
    )
    plotter.add_axes()
    plotter.view_isometric()
    plotter.camera.zoom(0.95)
    plotter.screenshot(path)
    plotter.close()
