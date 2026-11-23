# -*- coding: utf-8 -*-
"""
任意锥角旋节线单胞生成库。

理论依据 Fernando et al., "Optimally-Tailored Spinodal Architected Materials
for Multiscale Design and Manufacturing", Supporting Information:

    phi(x)  = sqrt(2/N) * sum_i cos( kappa * n_i . x + mu_i )        (S2)
    phi_cut = sqrt(2) * erfinv(2*rho - 1),  phi <= phi_cut 为固体    (S3)
    波矢 n_i 均匀采自单位球面上三个圆锥的并集，锥绕 +-e1/+-e2/+-e3,
    半角为 theta1/theta2/theta3；最终集合中恰好 15% 的波矢不受限制、
    落在球面任意位置，其余 85% 限锥（配额制实现，S4）

对外主入口: generate_spinodal_cell()。参数面板式的用法见同目录 生成单胞.py。
pyvista 为惰性导入（仅渲染函数用到），FEM 子进程 import 本库不会加载 VTK。
"""

import os

import numpy as np
import scipy.special as special
from skimage import measure

# 每个波长内的采样点数，网格分辨率 res = m * POINTS_PER_WAVELENGTH
POINTS_PER_WAVELENGTH = 25

# 自由波矢配额比例：最终集合中 round(FREE_WAVE_FRACTION*N) 个全域 + 其余限锥
FREE_WAVE_FRACTION = 0.15

# 拒绝采样总候选数上限，防止极小锥角组合下无限循环
MAX_CANDIDATES = 100_000_000


# ==========================================
# 输入校验
# ==========================================

def validate_inputs(theta_deg, rho, m, L, N, alpha_deg, beta_deg, gamma_deg):
    theta = np.asarray(theta_deg, dtype=float)
    if theta.shape != (3,):
        raise ValueError("theta 必须是 (theta1, theta2, theta3) 三个数。")
    if np.any(theta < 0.0) or np.any(theta > 90.0):
        raise ValueError(f"锥角 {tuple(theta)} 超出 [0, 90] 度范围。")
    if np.all(theta == 0.0):
        raise ValueError(
            "theta1/theta2/theta3 不能全为 0：三个锥的并集是空集，85% 的波矢无从采样。"
        )
    if not 0.0 < rho < 1.0:
        raise ValueError(f"rho = {rho} 越界，erfinv 要求 rho 取 (0, 1)。")
    if m <= 0.0:
        raise ValueError(f"m = {m} 必须为正数。")
    if L <= 0.0:
        raise ValueError(f"L = {L} 必须为正数。")
    if int(N) != N or N < 1:
        raise ValueError(f"N = {N} 必须是正整数。")
    for name, value in (("alpha", alpha_deg), ("beta", beta_deg), ("gamma", gamma_deg)):
        if not -180.0 <= value <= 180.0:
            raise ValueError(f"{name} = {value} 越界，须在 [-180, 180] 度内。")


# ==========================================
# 波矢采样（式 S4）
# ==========================================

def sample_wavevectors(theta_deg, N, rng):
    """配额制采出 N 个波矢：恰好 round(0.15N) 个全域均匀 + 其余全部锥内。

    SI 式 S4 的原意是最终集合中 85% 限锥、15% 落在球面任意位置。这里按
    固定配额实现（v1 的逐候选 Bernoulli 会使小锥角的锥外占比远超 15%，
    见审查报告问题 1）。两类波矢都用归一化三维高斯生成（球面均匀），
    锥内部分拒绝采样，各自区域内的均匀性不变；相位独立随机，拼接顺序无关。
    """
    cos_thresholds = np.cos(np.radians(theta_deg, dtype=np.float64))
    n_free = int(round(FREE_WAVE_FRACTION * N))
    n_cone = N - n_free

    def sphere_batch(size):
        batch = rng.standard_normal((size, 3))
        batch /= np.linalg.norm(batch, axis=1, keepdims=True)
        return batch

    free_waves = sphere_batch(n_free)

    # 接受率下界 = 最大那只对顶锥的立体角占比 4*pi*(1-cosθ) / 4*pi，
    # 用来估计首批候选数量，避免小锥角下反复补采
    accept_lower_bound = max(1.0 - cos_thresholds.min(), 1e-6)
    batch_size = int(1.2 * n_cone / accept_lower_bound) + 1

    cone_waves = []
    accepted = 0
    tried = 0
    while accepted < n_cone:
        if tried >= MAX_CANDIDATES:
            raise RuntimeError(
                f"锥内采样在 {MAX_CANDIDATES} 个候选内未完成，锥角 {tuple(theta_deg)} 可能过小。"
            )
        candidates = sphere_batch(batch_size)
        in_cone = (
            (np.abs(candidates[:, 0]) > cos_thresholds[0])
            | (np.abs(candidates[:, 1]) > cos_thresholds[1])
            | (np.abs(candidates[:, 2]) > cos_thresholds[2])
        )
        kept = candidates[in_cone]

        take = min(len(kept), n_cone - accepted)
        cone_waves.append(kept[:take])
        accepted += take
        tried += batch_size
        batch_size *= 2
    return np.concatenate([free_waves] + cone_waves)


# ==========================================
# 空间旋转（约定沿用 Spinodal_Professional_Studio.py）
# ==========================================

def rotation_matrix(alpha_deg, beta_deg, gamma_deg):
    """R = Rz(gamma) @ Ry(beta) @ Rx(alpha)，alpha/beta/gamma 分别绕 x/y/z 轴。"""
    a, b, g = np.radians([alpha_deg, beta_deg, gamma_deg])
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(a), -np.sin(a)],
        [0.0, np.sin(a), np.cos(a)],
    ])
    ry = np.array([
        [np.cos(b), 0.0, np.sin(b)],
        [0.0, 1.0, 0.0],
        [-np.sin(b), 0.0, np.cos(b)],
    ])
    rz = np.array([
        [np.cos(g), -np.sin(g), 0.0],
        [np.sin(g), np.cos(g), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return rz @ ry @ rx


def rotated_coordinates(X, Y, Z, L, R):
    """对采样坐标施加逆旋转，等价于把单胞绕域中心正转 R 而外框不动。"""
    center = L / 2.0
    coords = np.stack((X - center, Y - center, Z - center), axis=0)
    rotated = np.tensordot(R.T, coords, axes=([1], [0]))
    return rotated[0] + center, rotated[1] + center, rotated[2] + center


# ==========================================
# 相场与几何提取（式 S2、S3）
# ==========================================

def compute_phase_field(waves, phases, kappa, X, Y, Z):
    """逐波累加 cos(kappa * n . x + mu)，最后统一乘 sqrt(2/N)。"""
    phi = np.zeros(X.shape, dtype=np.float32)
    for (nx, ny, nz), mu in zip(waves, phases):
        phi += np.cos(kappa * (nx * X + ny * Y + nz * Z) + mu)
    phi *= np.sqrt(2.0 / len(waves))
    return phi


def extract_surface_mesh(phi, phi_cut, L, res, rgb_color):
    """阈值化后用 marching cubes 提取固-空界面的闭合三角网格。"""
    import pyvista as pv  # 惰性导入：FEM/体素场路径不加载 VTK

    F = phi - phi_cut
    # 外圈补一层“空相”（+1），让等值面在域边界处闭合，不产生悬空开口
    F_padded = np.pad(F, pad_width=1, mode="constant", constant_values=1.0)
    verts, faces, _, _ = measure.marching_cubes(F_padded, level=0.0)
    if len(verts) == 0:
        raise RuntimeError("marching cubes 未提取到表面，检查 rho 是否过极端。")

    dx = L / (res - 1)
    verts = (verts - 1.0) * dx
    poly_faces = np.hstack(np.c_[np.full(len(faces), 3), faces])

    mesh = pv.PolyData(verts, poly_faces)
    mesh.point_data["RGB"] = np.full((mesh.n_points, 3), rgb_color, dtype=np.uint8)
    return mesh


# ==========================================
# PNG 渲染（样式复刻原脚本）
# ==========================================

def _times_bold_font():
    font_path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "timesbd.ttf")
    return font_path if os.path.exists(font_path) else None


def info_text(theta_deg, rho, m, L, N, alpha_deg, beta_deg, gamma_deg):
    """图片左上角参数信息，共 10 行。"""
    t1, t2, t3 = theta_deg
    return "\n".join([
        f"theta1: {t1:g} deg",
        f"theta2: {t2:g} deg",
        f"theta3: {t3:g} deg",
        f"L: {L:g}",
        f"m: {m:g}",
        f"rho: {rho:g}",
        f"N: {N:g}",
        f"alpha: {alpha_deg:g} deg",
        f"beta: {beta_deg:g} deg",
        f"gamma: {gamma_deg:g} deg",
    ])


def add_info_text(plotter, text):
    """左上角黑字 Times Bold，viewport 归一化坐标，顶端对齐。"""
    kwargs = dict(
        text=text,
        position=(0.03, 0.95),
        font_size=24,
        color="black",
        viewport=True,
        render=False,
    )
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


def render_png(mesh, outline, text, path):
    import pyvista as pv  # 惰性导入：FEM/体素场路径不加载 VTK

    plotter = pv.Plotter(off_screen=True, window_size=[2400, 1600])
    plotter.set_background("white")
    add_info_text(plotter, text)
    plotter.add_mesh(
        mesh,
        rgb=True,
        smooth_shading=True,
        specular=0.8,
        specular_power=40,
        ambient=0.3,
    )
    plotter.add_mesh(outline, color="black", line_width=3)
    plotter.view_isometric()
    plotter.camera.zoom(0.85)
    plotter.enable_eye_dome_lighting()
    plotter.screenshot(path)
    plotter.close()


# ==========================================
# 文件命名
# ==========================================

def _sortable(value):
    """补零到两位；带小数的用 04.1f。两种形式混排时仍保持数值升序。"""
    if float(value) == int(value):
        return f"{int(value):02d}"
    return f"{value:04.1f}"


def build_basename(theta_deg, rho, m, prefix="Spinodal", pad=True):
    """生成不含扩展名的文件名，字段顺序 rho -> m -> theta1/2/3。

    pad=True 时数字补零，保证资源管理器的文本排序等于数值排序，
    固定 rho 和 m 逐张翻图即可看到 theta 的渐变。
    """
    t1, t2, t3 = (float(t) for t in theta_deg)
    if pad:
        return (
            f"{prefix}_rho-{rho:g}_m-{_sortable(m)}"
            f"_theta1-{_sortable(t1)}_theta2-{_sortable(t2)}_theta3-{_sortable(t3)}"
        )
    return (
        f"{prefix}_rho-{rho:g}_m-{m:g}"
        f"_theta1-{t1:g}_theta2-{t2:g}_theta3-{t3:g}"
    )


# ==========================================
# 主入口
# ==========================================

def _phase_field_on_grid(theta_deg, rho, m, L, N, alpha_deg, beta_deg, gamma_deg,
                         seed, res=None):
    """在规则网格上求相场 phi 与阈值 phi_cut（渲染单胞与均匀化体素场共用）。

    res 不指定时取 m * POINTS_PER_WAVELENGTH；给定 res 则在同一随机实现
    （同 seed 的波矢与相位）下按该分辨率重新采样，任意 res 都可复现。
    """
    validate_inputs(theta_deg, rho, m, L, N, alpha_deg, beta_deg, gamma_deg)
    rng = np.random.default_rng(seed)

    wavelength = L / m
    kappa = 2.0 * np.pi / wavelength
    if res is None:
        res = int(m * POINTS_PER_WAVELENGTH)
    phi_cut = np.sqrt(2.0) * special.erfinv(2.0 * rho - 1.0)

    waves = sample_wavevectors(theta_deg, int(N), rng)
    phases = rng.uniform(0.0, 2.0 * np.pi, int(N))

    axis = np.linspace(0.0, L, res)
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing="ij")
    R = rotation_matrix(alpha_deg, beta_deg, gamma_deg)
    Xr, Yr, Zr = rotated_coordinates(X, Y, Z, L, R)
    phi = compute_phase_field(waves, phases, kappa, Xr, Yr, Zr)
    del X, Y, Z, Xr, Yr, Zr  # 及时释放，m 较大时这几份网格各占数百 MB
    return phi, phi_cut, res


def compute_solid_voxels(theta1_deg, theta2_deg, theta3_deg, rho=0.5, m=5.0,
                         L=10.0, N=100, alpha_deg=0.0, beta_deg=0.0,
                         gamma_deg=0.0, seed=None, res=None):
    """返回固体体素场 chi（bool 数组，phi <= phi_cut 处为 True）。

    供均匀化使用：res 指定均匀化网格边长（如 64），与渲染用网格互不影响；
    同一 seed 下与 generate_spinodal_cell 是同一个随机实现。
    """
    theta = (theta1_deg, theta2_deg, theta3_deg)
    phi, phi_cut, _ = _phase_field_on_grid(
        theta, rho, m, L, N, alpha_deg, beta_deg, gamma_deg, seed, res=res
    )
    return phi <= phi_cut



def generate_spinodal_cell(
    theta1_deg, theta2_deg, theta3_deg,
    rho=0.5, m=5.0, L=10.0, N=100,
    alpha_deg=0.0, beta_deg=0.0, gamma_deg=0.0,
    prefix="Spinodal", color="#4E9FE1", seed=None,
    out_dir=".", save_png=True, save_ply=True,
    pad=True, show=False,
):
    """生成一个旋节线单胞，输出 PNG（及可选 PLY），返回输出信息字典。

    theta 单位为度；m 为域内波长个数（网格分辨率 = m * 25）；
    seed 为 None 时每次 realization 随机。
    """
    import pyvista as pv  # 惰性导入：FEM/体素场路径不加载 VTK

    theta = (theta1_deg, theta2_deg, theta3_deg)
    phi, phi_cut, res = _phase_field_on_grid(
        theta, rho, m, L, N, alpha_deg, beta_deg, gamma_deg, seed
    )

    mesh = extract_surface_mesh(phi, phi_cut, L, res, pv.Color(color).int_rgb)
    outline = pv.Box(bounds=(0.0, L, 0.0, L, 0.0, L)).outline()

    os.makedirs(out_dir, exist_ok=True)
    basename = build_basename(theta, rho, m, prefix, pad)
    result = {"basename": basename, "png": None, "ply": None,
              "n_points": int(mesh.n_points), "n_faces": int(mesh.n_cells)}

    if save_png:
        png_path = os.path.join(out_dir, basename + ".png")
        text = info_text(theta, rho, m, L, N, alpha_deg, beta_deg, gamma_deg)
        render_png(mesh, outline, text, png_path)
        result["png"] = png_path

    if save_ply:
        ply_path = os.path.join(out_dir, basename + ".ply")
        mesh.save(ply_path)
        result["ply"] = ply_path

    if show:
        display = pv.Plotter(window_size=[1024, 1024], title=f"Spinodal {theta}")
        display.set_background("white")
        display.add_mesh(mesh, rgb=True, smooth_shading=True, specular=0.8)
        display.add_mesh(outline, color="black", line_width=2)
        display.view_isometric()
        display.show()

    return result
