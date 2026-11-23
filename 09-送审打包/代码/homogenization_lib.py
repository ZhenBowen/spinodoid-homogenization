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


def largest_solid_component(chi, max_removed_fraction=0.01):
    """返回最大连通固体分量；微小孤岛（合计 <1% 固体体素）直接剔除。

    粗网格阈值化偶尔产生几十个体素的孤立团块，它们在消元法中不承载，
    剔除对密度与 CH 的影响可忽略；若孤岛占比超过 1% 则视为结构本身破碎，
    明确报错而不是静默修改输入。
    """
    labels, n_components = ndimage.label(chi)
    if n_components == 1:
        return chi, 0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = int(sizes.argmax())
    n_solid = int(chi.sum())
    removed = n_solid - int(sizes[largest])
    if removed > max_removed_fraction * n_solid:
        raise RuntimeError(
            f"固体体素含 {n_components} 个互不连通的团块，剔除孤岛将移除 "
            f"{removed}/{n_solid}（>{max_removed_fraction:.0%}）个体素，"
            "结构疑似破碎，请检查 rho/锥角或提高网格分辨率。"
        )
    return labels == largest, removed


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
    iterations = []
    for case in range(6):
        history = []
        solution, info = spla.cg(
            K_ff, F_ff[:, case], rtol=rtol, maxiter=maxiter, M=M,
            callback=lambda _x: history.append(1),
        )
        if info != 0:
            raise RuntimeError(f"PCG 第 {case + 1} 工况未收敛（info={info}）。")
        X[free, case] = solution
        iterations.append(len(history))
    return X, iterations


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


def homogenize_voxels(chi, E_solid=1.0, nu_solid=0.3, side_length=1.0,
                      rtol=SOLVER_RTOL):
    """主入口：固体体素场 chi (nx,ny,nz) -> 等效弹性矩阵 CH。

    side_length 为单胞边长（结果对尺度不敏感，只影响中间量纲）。
    返回 dict：CH、迭代次数、自由度数、非零元数等诊断信息。
    """
    chi = np.asarray(chi, dtype=bool)
    if chi.ndim != 3 or chi.shape[0] < 2:
        raise ValueError("chi 必须是不小于 2x2x2 的三维数组。")
    chi, removed_islands = largest_solid_component(chi)
    nx, ny, nz = chi.shape

    lam0, mu0 = lame_parameters(E_solid, nu_solid)
    ke_lambda, ke_mu, fe_lambda, fe_mu = hexahedron(
        side_length / nx / 2.0, side_length / ny / 2.0, side_length / nz / 2.0
    )
    edof = periodic_element_dofs(nx, ny, nz)
    solid, edof_map, K, F, ndof = assemble(
        edof, chi, lam0, mu0, ke_lambda, ke_mu, fe_lambda, fe_mu
    )
    X, iterations = solve_load_cases(K, F, rtol=rtol)
    corners = element_corner_positions(nx, ny, nz, side_length,
                                       side_length, side_length, subset=solid)
    lam_solid = np.full(solid.size, lam0)
    mu_solid = np.full(solid.size, mu0)
    CH = homogenized_stiffness(
        edof_map, X, corners, lam_solid, mu_solid, ke_lambda, ke_mu,
        side_length ** 3,
    )
    return {
        "CH": CH,
        "iterations": iterations,
        "n_dof": ndof,
        "nnz": int(K.nnz),
        "n_solid_voxels": int(solid.size),
        "density": float(chi.mean()),
        "removed_island_voxels": int(removed_islands),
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
