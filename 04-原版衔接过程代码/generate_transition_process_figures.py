import os

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import scipy.special as special
from skimage import measure


# ============================================================
# 1. Output and visualization settings
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

SHOW_3D_WINDOWS = True
SAVE_FUNCTION_PNG = True


# ============================================================
# 2. Shared geometric and physical parameters
# ============================================================
CELL_X = 10.0
DOMAIN_Y = 10.0
DOMAIN_Z = 10.0
DOUBLE_DOMAIN_X = 20.0
INTERFACE_X = 10.0

RHO_SOLID = 0.50
M_COUNT = 9.0
N_WAVES = 100
POINTS_PER_WAVELENGTH = 25

TRANSITION_WIDTH_RATIO = 0.50
R_PHI = 0.5 * DOUBLE_DOMAIN_X * TRANSITION_WIDTH_RATIO
TRANSITION_EXPONENT = 0.5
WHITE_BLEND_STRENGTH = 0.80


# ============================================================
# 3. Colors: keep consistent with Spinodal_Transition_Studio.py
# ============================================================
CLASS_COLORS = {
    "Isotropic": "#4E9FE1",
    "Cubic": "#FBD556",
    "Lamellar": "#F38B8B",
    "Columnar": "#4DB6AC",
}


def make_cell(class_type, length_x, origin_x, seed):
    return {
        "type": class_type,
        "color": CLASS_COLORS[class_type],
        "length_x": length_x,
        "rho": RHO_SOLID,
        "m": M_COUNT,
        "n_waves": N_WAVES,
        "seed": seed,
        "orientation_deg": (0.0, 0.0, 0.0),
        "origin": (origin_x, 0.0, 0.0),
    }


def rotation_matrix_xyz(angles_deg):
    alpha, beta, gamma = np.radians(np.asarray(angles_deg, dtype=np.float32))

    cx, sx = np.cos(alpha), np.sin(alpha)
    cy, sy = np.cos(beta), np.sin(beta)
    cz, sz = np.cos(gamma), np.sin(gamma)

    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32
    )
    ry = np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32
    )
    rz = np.array(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    return rz @ ry @ rx


def sample_wave_vectors(class_type, count, rng):
    vectors = []
    cone_cos = np.float32(np.cos(np.radians(30.0)))
    plane_sin = np.float32(np.sin(np.radians(30.0)))
    lamellar_random_leakage = 0.15
    columnar_random_leakage = 0.10

    while len(vectors) < count:
        v = rng.normal(size=3).astype(np.float32)
        norm = np.linalg.norm(v)
        if norm == 0.0:
            continue
        v /= norm

        if class_type == "Lamellar":
            accept = (rng.random() < lamellar_random_leakage) or (abs(v[0]) > cone_cos)
        elif class_type == "Columnar":
            accept = (rng.random() < columnar_random_leakage) or (abs(v[0]) < plane_sin)
        elif class_type == "Isotropic":
            accept = True
        elif class_type == "Cubic":
            accept = np.max(np.abs(v)) > cone_cos
        else:
            raise ValueError(f"Unsupported class type: {class_type}")

        if accept:
            vectors.append(v.copy())

    return np.stack(vectors, axis=0)


def build_coordinate_grid(total_x, total_y, total_z, min_wavelength):
    spacing_target = min_wavelength / float(POINTS_PER_WAVELENGTH)

    nx = max(32, int(np.ceil(total_x / spacing_target)) + 1)
    ny = max(32, int(np.ceil(total_y / spacing_target)) + 1)
    nz = max(32, int(np.ceil(total_z / spacing_target)) + 1)

    x = np.linspace(0.0, total_x, nx, dtype=np.float32)[:, None, None]
    y = np.linspace(0.0, total_y, ny, dtype=np.float32)[None, :, None]
    z = np.linspace(0.0, total_z, nz, dtype=np.float32)[None, None, :]
    return x, y, z, (nx, ny, nz)


def get_oriented_wave_vectors(cell):
    rng = np.random.default_rng(cell["seed"])
    vectors = sample_wave_vectors(cell["type"], cell["n_waves"], rng)
    rotation = rotation_matrix_xyz(cell["orientation_deg"])
    vectors = vectors @ rotation.T
    return vectors.astype(np.float32), rng


def build_phase_field(cell, x, y, z):
    vectors, rng = get_oriented_wave_vectors(cell)
    phases = rng.uniform(0.0, 2.0 * np.pi, cell["n_waves"]).astype(np.float32)

    wavelength = np.float32(cell["length_x"] / cell["m"])
    kappa = np.float32(2.0 * np.pi / wavelength)

    origin_x, origin_y, origin_z = [np.float32(v) for v in cell["origin"]]
    local_x = x - origin_x
    local_y = y - origin_y
    local_z = z - origin_z

    phi = np.zeros((x.shape[0], y.shape[1], z.shape[2]), dtype=np.float32)
    for i in range(cell["n_waves"]):
        angle = (
            kappa
            * (
                vectors[i, 0] * local_x
                + vectors[i, 1] * local_y
                + vectors[i, 2] * local_z
            )
            + phases[i]
        )
        phi += np.cos(angle)

    phi *= np.float32(np.sqrt(2.0 / cell["n_waves"]))
    return phi.astype(np.float32)


def phi_cut_value(rho):
    return np.float32(np.sqrt(2.0)) * special.erfinv(2.0 * rho - 1.0)


def extract_mesh(field, grid_shape, total_x, total_y, total_z):
    nx, ny, nz = grid_shape
    dx = total_x / float(nx - 1)
    dy = total_y / float(ny - 1)
    dz = total_z / float(nz - 1)

    padded = np.pad(field, pad_width=1, mode="constant", constant_values=1.0)
    verts, faces, _, _ = measure.marching_cubes(
        padded, level=0.0, spacing=(dx, dy, dz)
    )
    verts -= np.array([dx, dy, dz], dtype=np.float32)

    pv_faces = np.hstack(np.c_[np.full(len(faces), 3), faces])
    return pv.PolyData(verts, pv_faces)


def build_same_type_double_mesh(class_type, seed_left, seed_right):
    cell_left = make_cell(class_type, CELL_X, 0.0, seed_left)
    cell_right = make_cell(class_type, CELL_X, CELL_X, seed_right)

    min_wavelength = min(
        cell_left["length_x"] / cell_left["m"],
        cell_right["length_x"] / cell_right["m"],
    )
    x, y, z, grid_shape = build_coordinate_grid(
        DOUBLE_DOMAIN_X, DOMAIN_Y, DOMAIN_Z, min_wavelength
    )

    phi_left = build_phase_field(cell_left, x, y, z)
    phi_right = build_phase_field(cell_right, x, y, z)
    phi = np.where(x <= INTERFACE_X, phi_left, phi_right).astype(np.float32)
    field = phi - phi_cut_value(RHO_SOLID)
    mesh = extract_mesh(field, grid_shape, DOUBLE_DOMAIN_X, DOMAIN_Y, DOMAIN_Z)
    return mesh


def build_single_type_extension_mesh(class_type, total_x, seed):
    cell = make_cell(class_type, total_x, 0.0, seed)
    min_wavelength = cell["length_x"] / cell["m"]
    x, y, z, grid_shape = build_coordinate_grid(total_x, DOMAIN_Y, DOMAIN_Z, min_wavelength)
    phi = build_phase_field(cell, x, y, z)
    field = phi - phi_cut_value(RHO_SOLID)
    mesh = extract_mesh(field, grid_shape, total_x, DOMAIN_Y, DOMAIN_Z)
    return mesh


def build_transition_weights(x, total_x):
    transition_width = total_x * TRANSITION_WIDTH_RATIO
    pure_1_end = 0.5 * (total_x - transition_width)
    pure_2_start = pure_1_end + transition_width

    d1 = np.maximum(0.0, x - np.float32(pure_1_end))
    d2 = np.maximum(0.0, np.float32(pure_2_start) - x)
    exponent = np.float32(TRANSITION_EXPONENT)
    width = np.float32(transition_width)

    w1 = np.where(
        x <= pure_1_end,
        1.0,
        np.where(
            x >= pure_2_start,
            0.0,
            np.maximum(0.0, 1.0 - d1 / width) ** exponent,
        ),
    ).astype(np.float32)
    w2 = np.where(
        x <= pure_1_end,
        0.0,
        np.where(
            x >= pure_2_start,
            1.0,
            np.maximum(0.0, 1.0 - d2 / width) ** exponent,
        ),
    ).astype(np.float32)

    weight_sum = np.maximum(w1 + w2, np.float32(1e-6))
    w1 /= weight_sum
    w2 /= weight_sum
    return w1, w2, pure_1_end, pure_2_start


def build_transition_mesh():
    cell_1 = make_cell("Lamellar", CELL_X, 0.0, 11)
    cell_2 = make_cell("Columnar", CELL_X, CELL_X, 29)

    min_wavelength = min(
        cell_1["length_x"] / cell_1["m"],
        cell_2["length_x"] / cell_2["m"],
    )
    x, y, z, grid_shape = build_coordinate_grid(
        DOUBLE_DOMAIN_X, DOMAIN_Y, DOMAIN_Z, min_wavelength
    )

    phi_1 = build_phase_field(cell_1, x, y, z)
    phi_2 = build_phase_field(cell_2, x, y, z)
    w1, w2, pure_1_end, pure_2_start = build_transition_weights(x, DOUBLE_DOMAIN_X)

    phi_mix = w1 * phi_1 + w2 * phi_2
    rho_mix = w1 * np.float32(cell_1["rho"]) + w2 * np.float32(cell_2["rho"])
    phi_cut = np.float32(np.sqrt(2.0)) * special.erfinv(2.0 * rho_mix - 1.0)
    field = (phi_mix - phi_cut).astype(np.float32)

    mesh = extract_mesh(field, grid_shape, DOUBLE_DOMAIN_X, DOMAIN_Y, DOMAIN_Z)
    apply_transition_colors(mesh, pure_1_end, pure_2_start)
    return mesh


def apply_transition_colors(mesh, pure_1_end, pure_2_start):
    color_1 = np.array(pv.Color(CLASS_COLORS["Lamellar"]).int_rgb, dtype=np.float32)
    color_2 = np.array(pv.Color(CLASS_COLORS["Columnar"]).int_rgb, dtype=np.float32)
    white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    center_color = (
        (1.0 - np.float32(WHITE_BLEND_STRENGTH)) * 0.5 * (color_1 + color_2)
        + np.float32(WHITE_BLEND_STRENGTH) * white
    )

    x_coord = mesh.points[:, 0].astype(np.float32)
    width = np.float32(pure_2_start - pure_1_end)
    t = np.clip((x_coord - np.float32(pure_1_end)) / width, 0.0, 1.0)

    left_t = np.clip(t / 0.5, 0.0, 1.0)
    right_t = np.clip((t - 0.5) / 0.5, 0.0, 1.0)
    colors = np.empty((mesh.n_points, 3), dtype=np.float32)
    left_mask = t <= 0.5
    colors[left_mask] = (
        (1.0 - left_t[left_mask])[:, None] * color_1[None, :]
        + left_t[left_mask][:, None] * center_color[None, :]
    )
    colors[~left_mask] = (
        (1.0 - right_t[~left_mask])[:, None] * center_color[None, :]
        + right_t[~left_mask][:, None] * color_2[None, :]
    )

    mesh.point_data["RGB"] = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    mesh.set_active_scalars("RGB")


def create_domain_outline(total_x):
    return pv.Box(bounds=(0.0, total_x, 0.0, DOMAIN_Y, 0.0, DOMAIN_Z)).outline()


def create_interface_outline():
    points = np.array(
        [
            [INTERFACE_X, 0.0, 0.0],
            [INTERFACE_X, DOMAIN_Y, 0.0],
            [INTERFACE_X, DOMAIN_Y, DOMAIN_Z],
            [INTERFACE_X, 0.0, DOMAIN_Z],
            [INTERFACE_X, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    return pv.lines_from_points(points, close=False)


def show_interactive_a():
    if not SHOW_3D_WINDOWS:
        return

    plotter = pv.Plotter(window_size=[1400, 950], title="a_two_solid_cells")
    plotter.set_background("white")

    left_box = pv.Box(bounds=(0.0, CELL_X, 0.0, DOMAIN_Y, 0.0, DOMAIN_Z))
    right_box = pv.Box(bounds=(CELL_X, DOUBLE_DOMAIN_X, 0.0, DOMAIN_Y, 0.0, DOMAIN_Z))

    plotter.add_mesh(left_box, color=CLASS_COLORS["Lamellar"], lighting=False)
    plotter.add_mesh(right_box, color=CLASS_COLORS["Columnar"], lighting=False)
    plotter.add_mesh(create_domain_outline(DOUBLE_DOMAIN_X), color="black", line_width=3)
    plotter.add_mesh(create_interface_outline(), color="black", line_width=2)
    plotter.camera_position = [
        (24.0, -26.0, 16.0),
        (10.0, 5.0, 5.0),
        (0.0, 0.0, 1.0),
    ]
    plotter.camera.zoom(0.95)
    plotter.show()


def show_interactive_mesh(mesh, title, total_x, color=None, use_rgb=False, show_interface=False):
    if not SHOW_3D_WINDOWS:
        return

    plotter = pv.Plotter(window_size=[1400, 950], title=title)
    plotter.set_background("white")

    if use_rgb:
        plotter.add_mesh(
            mesh,
            scalars="RGB",
            rgb=True,
            smooth_shading=True,
            specular=0.8,
            specular_power=40,
            ambient=0.3,
        )
    else:
        plotter.add_mesh(
            mesh,
            color=color,
            smooth_shading=True,
            specular=0.8,
            specular_power=40,
            ambient=0.3,
        )

    plotter.add_mesh(create_domain_outline(total_x), color="black", line_width=2)
    if show_interface:
        plotter.add_mesh(create_interface_outline(), color="black", line_width=1.5)

    plotter.view_isometric()
    plotter.show()


def render_weight_curve_top(output_path):
    fig, ax = plt.subplots(figsize=(4.4, 2.7), dpi=240)

    ax.annotate(
        "",
        xy=(2.2, 0.0),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"),
    )
    ax.annotate(
        "",
        xy=(0.0, 1.2),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"),
    )

    x_flat = np.linspace(0.0, 1.0, 120)
    y_flat = np.ones_like(x_flat)
    x_decay = np.linspace(1.0, 1.5, 120)
    y_decay = np.maximum(0.0, 1.0 - (x_decay - 1.0) / 0.5) ** TRANSITION_EXPONENT

    ax.plot(x_flat, y_flat, color=CLASS_COLORS["Lamellar"], linewidth=2.8)
    ax.plot(x_decay, y_decay, color=CLASS_COLORS["Lamellar"], linewidth=2.8)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.2)

    ax.set_xlim(0.0, 2.2)
    ax.set_ylim(0.0, 1.2)
    ax.set_xticks([])
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["0", "1"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(output_path, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def render_weight_curve_bottom(output_path):
    fig, ax = plt.subplots(figsize=(4.4, 2.7), dpi=240)

    ax.annotate(
        "",
        xy=(2.2, 0.0),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"),
    )
    ax.annotate(
        "",
        xy=(0.0, 1.2),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="black"),
    )

    x_rise = np.linspace(0.5, 1.0, 120)
    y_rise = np.maximum(0.0, (x_rise - 0.5) / 0.5) ** TRANSITION_EXPONENT
    x_flat = np.linspace(1.0, 2.0, 120)
    y_flat = np.ones_like(x_flat)

    ax.plot(x_rise, y_rise, color=CLASS_COLORS["Columnar"], linewidth=2.8)
    ax.plot(x_flat, y_flat, color=CLASS_COLORS["Columnar"], linewidth=2.8)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.2)

    ax.set_xlim(0.0, 2.2)
    ax.set_ylim(0.0, 1.2)
    ax.set_xticks([])
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["0", "1"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(output_path, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def generate_function_figures():
    if not SAVE_FUNCTION_PNG:
        return
    render_weight_curve_top(os.path.join(SCRIPT_DIR, "c_top_weight_curve.png"))
    render_weight_curve_bottom(os.path.join(SCRIPT_DIR, "c_bottom_weight_curve.png"))


def shift_mesh_x(mesh, shift_x):
    shifted = mesh.copy(deep=True)
    shifted.translate((shift_x, 0.0, 0.0), inplace=True)
    return shifted


def build_all_meshes():
    return {
        "b_top": build_same_type_double_mesh("Lamellar", 11, 23),
        "b_bottom": build_same_type_double_mesh("Columnar", 17, 29),
        "d_top": build_single_type_extension_mesh("Lamellar", CELL_X + R_PHI, 41),
        "d_bottom": shift_mesh_x(
            build_single_type_extension_mesh("Columnar", CELL_X + R_PHI, 53),
            DOUBLE_DOMAIN_X - (CELL_X + R_PHI),
        ),
        "e": build_transition_mesh(),
    }


def main():
    print("[1/4] Generating function figures...")
    generate_function_figures()

    print("[2/4] Building 3D meshes...")
    meshes = build_all_meshes()

    print("[3/4] Opening interactive windows for a/b/d/e figures...")
    print("      Close each window or press 'q' to continue to the next one.")
    show_interactive_a()
    show_interactive_mesh(
        meshes["b_top"],
        title="b_top_two_lamellar_cells",
        total_x=DOUBLE_DOMAIN_X,
        color=CLASS_COLORS["Lamellar"],
        show_interface=True,
    )
    show_interactive_mesh(
        meshes["b_bottom"],
        title="b_bottom_two_columnar_cells",
        total_x=DOUBLE_DOMAIN_X,
        color=CLASS_COLORS["Columnar"],
        show_interface=True,
    )
    show_interactive_mesh(
        meshes["d_top"],
        title="d_top_lamellar_extension",
        total_x=DOUBLE_DOMAIN_X,
        color=CLASS_COLORS["Lamellar"],
        show_interface=True,
    )
    show_interactive_mesh(
        meshes["d_bottom"],
        title="d_bottom_columnar_extension",
        total_x=DOUBLE_DOMAIN_X,
        color=CLASS_COLORS["Columnar"],
        show_interface=True,
    )
    show_interactive_mesh(
        meshes["e"],
        title="e_lamellar_to_columnar_transition",
        total_x=DOUBLE_DOMAIN_X,
        use_rgb=True,
        show_interface=True,
    )

    print("[4/4] Done.")


if __name__ == "__main__":
    main()
