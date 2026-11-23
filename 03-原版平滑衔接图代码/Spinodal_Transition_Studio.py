import os

import numpy as np
import pyvista as pv
import scipy.special as special
from skimage import measure


# ============================================================
# 1. Global rendering/output settings
# ============================================================
SAVE_MODE = 1  # 1=PNG, 2=PLY, 3=PNG+PLY
SHOW_WINDOW = False
SAVE_FILES = True

RENDER_ALPHA_DEG = 0.0
RENDER_BETA_DEG = 0.0
RENDER_GAMMA_DEG = 0.0

POINTS_PER_WAVELENGTH = 25
TRANSITION_WEIGHT_EXPONENT = 0.5
TRANSITION_WIDTH_RATIO = 0.50  # 50% of the total x-length
TRANSITION_AXIS = "x"
COLOR_MODE = "via_white"  # two_block, blend, via_white
WHITE_BLEND_STRENGTH = 0.8  # 0=no whitening, 1=pure white at the transition center



# ============================================================
# 2. Domain definition: two 10x10x10 cells -> 20x10x10 domain
# ============================================================
DOMAIN_Y = 10.0
DOMAIN_Z = 10.0


# ============================================================
# 3. Class colors: keep consistent with Spinodal_Professional_Studio.py
# ============================================================
CLASS_COLORS = {
    "Isotropic": "#4E9FE1",
    "Cubic": "#FBD556",
    "Lamellar": "#F38B8B",
    "Columnar": "#4DB6AC",
}


# ============================================================
# 4. Cell 1 parameters
#    Default: Lamellar layers lie on yz-planes (normal along x)
# ============================================================
CELL_1 = {
    "type": "Columnar",
    "color": CLASS_COLORS["Columnar"],
    "length_x": 10.0,
    "rho": 0.50,
    "m": 9.0,
    "n_waves": 100,
    "seed": 11,
    "orientation_deg": (0.0, 0.0, 0.0),
    "origin": (0.0, 0.0, 0.0),
}


# ============================================================
# 5. Cell 2 parameters
#    Default: Columnar main stiffness axis aligns with x 
# ============================================================
CELL_2 = {
    "type": "Lamellar",
    "color": CLASS_COLORS["Lamellar"],
    "length_x": 10.0,
    "rho": 0.50,
    "m": 9.0,
    "n_waves": 100,
    "seed": 29,
    "orientation_deg": (0.0, 0.0, 0.0),
    "origin": (10.0, 0.0, 0.0),
}

OUTPUT_TAG = f"{CELL_1['type']}_to_{CELL_2['type']}"

def format_value(value):
    return f"{value:g}"


def validate_angle(name, value):
    if not -180.0 <= value <= 180.0:
        raise ValueError(f"{name} must be between -180 and 180 degrees.")


def validate_cell(name, cell):
    if cell["type"] not in CLASS_COLORS:
        raise ValueError(f"{name} type must be one of: {list(CLASS_COLORS)}")
    if not 0.01 < cell["rho"] < 0.99:
        raise ValueError(f"{name} rho must be between 0.01 and 0.99.")
    if cell["m"] <= 0.0:
        raise ValueError(f"{name} m must be positive.")
    if cell["n_waves"] <= 0:
        raise ValueError(f"{name} n_waves must be positive.")
    if cell["length_x"] <= 0.0:
        raise ValueError(f"{name} length_x must be positive.")


def get_total_domain_lengths():
    total_x = CELL_1["length_x"] + CELL_2["length_x"]
    return total_x, DOMAIN_Y, DOMAIN_Z


def get_transition_definition(total_x):
    if TRANSITION_AXIS.lower() != "x":
        raise ValueError("This version only supports transition along the x-axis.")
    if not 0.0 < TRANSITION_WIDTH_RATIO < 1.0:
        raise ValueError("TRANSITION_WIDTH_RATIO must be in (0, 1).")

    transition_width = total_x * TRANSITION_WIDTH_RATIO
    pure_1_end = 0.5 * (total_x - transition_width)
    pure_2_start = pure_1_end + transition_width
    return {
        "width": transition_width,
        "pure_1_end": pure_1_end,
        "pure_2_start": pure_2_start,
        "center": 0.5 * total_x,
    }


def get_min_wavelength():
    wavelength_1 = CELL_1["length_x"] / CELL_1["m"]
    wavelength_2 = CELL_2["length_x"] / CELL_2["m"]
    return min(wavelength_1, wavelength_2)


def build_coordinate_grid():
    total_x, total_y, total_z = get_total_domain_lengths()
    spacing_target = get_min_wavelength() / float(POINTS_PER_WAVELENGTH)

    nx = max(32, int(np.ceil(total_x / spacing_target)) + 1)
    ny = max(32, int(np.ceil(total_y / spacing_target)) + 1)
    nz = max(32, int(np.ceil(total_z / spacing_target)) + 1)

    x = np.linspace(0.0, total_x, nx, dtype=np.float32)[:, None, None]
    y = np.linspace(0.0, total_y, ny, dtype=np.float32)[None, :, None]
    z = np.linspace(0.0, total_z, nz, dtype=np.float32)[None, None, :]
    return x, y, z, (nx, ny, nz)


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

    # Lamellar keeps most wave vectors close to x, producing yz-like layers.
    lamellar_random_leakage = 0.15
    # Columnar keeps wave vectors close to the yz-plane, so the main axis stays along x.
    columnar_random_leakage = 0.10

    while len(vectors) < count:
        v = rng.normal(size=3).astype(np.float32)
        norm = np.linalg.norm(v)
        if norm == 0.0:
            continue
        v /= norm

        if class_type == "Isotropic":
            accept = True
        elif class_type == "Cubic":
            accept = np.max(np.abs(v)) > cone_cos
        elif class_type == "Lamellar":
            accept = (rng.random() < lamellar_random_leakage) or (abs(v[0]) > cone_cos)
        elif class_type == "Columnar":
            accept = (rng.random() < columnar_random_leakage) or (abs(v[0]) < plane_sin)
        else:
            raise ValueError(f"Unsupported class type: {class_type}")

        if accept:
            vectors.append(v.copy())

    return np.stack(vectors, axis=0)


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
    return phi


def build_transition_weights(x, transition):
    d1 = np.maximum(0.0, x - np.float32(transition["pure_1_end"]))
    d2 = np.maximum(0.0, np.float32(transition["pure_2_start"]) - x)

    width = np.float32(transition["width"])
    exponent = np.float32(TRANSITION_WEIGHT_EXPONENT)

    w1 = np.where(
        x <= transition["pure_1_end"],
        1.0,
        np.where(
            x >= transition["pure_2_start"],
            0.0,
            np.maximum(0.0, 1.0 - d1 / width) ** exponent,
        ),
    ).astype(np.float32)
    w2 = np.where(
        x <= transition["pure_1_end"],
        0.0,
        np.where(
            x >= transition["pure_2_start"],
            1.0,
            np.maximum(0.0, 1.0 - d2 / width) ** exponent,
        ),
    ).astype(np.float32)

    weight_sum = np.maximum(w1 + w2, np.float32(1e-6))
    w1 /= weight_sum
    w2 /= weight_sum
    return w1, w2


def mix_phase_fields(phi_1, phi_2, w1, w2):
    phi_mix = w1 * phi_1 + w2 * phi_2
    rho_mix = w1 * np.float32(CELL_1["rho"]) + w2 * np.float32(CELL_2["rho"])
    phi_cut = np.float32(np.sqrt(2.0)) * special.erfinv(2.0 * rho_mix - 1.0)
    return (phi_mix - phi_cut).astype(np.float32)


def extract_mesh(field, domain_shape, domain_lengths):
    total_x, total_y, total_z = domain_lengths
    nx, ny, nz = domain_shape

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


def compute_vertex_colors(mesh, transition):
    color_1 = np.array(pv.Color(CELL_1["color"]).int_rgb, dtype=np.float32)
    color_2 = np.array(pv.Color(CELL_2["color"]).int_rgb, dtype=np.float32)
    white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    center_color = (
        (1.0 - np.float32(WHITE_BLEND_STRENGTH)) * 0.5 * (color_1 + color_2)
        + np.float32(WHITE_BLEND_STRENGTH) * white
    )

    x_coord = mesh.points[:, 0].astype(np.float32)
    t = np.clip(
        (x_coord - np.float32(transition["pure_1_end"])) / np.float32(transition["width"]),
        0.0,
        1.0,
    )

    if COLOR_MODE == "two_block":
        colors = np.where(
            x_coord[:, None] <= np.float32(transition["center"]),
            color_1[None, :],
            color_2[None, :],
        )
    elif COLOR_MODE == "blend":
        colors = (1.0 - t)[:, None] * color_1[None, :] + t[:, None] * color_2[None, :]
    elif COLOR_MODE == "via_white":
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
    else:
        raise ValueError("COLOR_MODE must be two_block, blend, or via_white.")

    rgb = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    mesh.point_data["RGB"] = rgb
    mesh.set_active_scalars("RGB")


def get_rotated_mesh_for_png(mesh):
    rotated = mesh.copy(deep=True)
    center = rotated.center
    rotated.rotate_x(RENDER_ALPHA_DEG, point=center, inplace=True)
    rotated.rotate_y(RENDER_BETA_DEG, point=center, inplace=True)
    rotated.rotate_z(RENDER_GAMMA_DEG, point=center, inplace=True)
    return rotated


def get_info_text(transition):
    total_x, total_y, total_z = get_total_domain_lengths()
    return "\n".join(
        [
            "Spinodal Transition",
            f"Cell 1: {CELL_1['type']}",
            f"  rho={format_value(CELL_1['rho'])}, m={format_value(CELL_1['m'])}, N={CELL_1['n_waves']}",
            f"Cell 2: {CELL_2['type']}",
            f"  rho={format_value(CELL_2['rho'])}, m={format_value(CELL_2['m'])}, N={CELL_2['n_waves']}",
            f"Domain: {format_value(total_x)} x {format_value(total_y)} x {format_value(total_z)}",
            f"Transition ratio: {format_value(TRANSITION_WIDTH_RATIO * 100.0)}%",
            (
                f"x-ranges: [0, {format_value(transition['pure_1_end'])}] | "
                f"[{format_value(transition['pure_1_end'])}, {format_value(transition['pure_2_start'])}] | "
                f"[{format_value(transition['pure_2_start'])}, {format_value(total_x)}]"
            ),
            (
                f"Render angles: ({format_value(RENDER_ALPHA_DEG)}, "
                f"{format_value(RENDER_BETA_DEG)}, {format_value(RENDER_GAMMA_DEG)}) deg"
            ),
        ]
    )


def add_info_text(plotter, transition):
    plotter.add_text(
        get_info_text(transition),
        position=(0.03, 0.95),
        font_size=16,
        color="black",
        viewport=True,
    )


def save_outputs(mesh, transition):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_name = (
        f"Transition_{OUTPUT_TAG}_rho_{format_value(CELL_1['rho'])}_{format_value(CELL_2['rho'])}"
        f"_m_{format_value(CELL_1['m'])}_{format_value(CELL_2['m'])}"
        f"_ratio_{format_value(TRANSITION_WIDTH_RATIO)}"
    )

    save_png = SAVE_MODE in (1, 3)
    save_ply = SAVE_MODE in (2, 3)
    saved_items = []

    if save_png:
        png_path = os.path.join(
            script_dir,
            (
                f"{base_name}_alpha_{format_value(RENDER_ALPHA_DEG)}deg"
                f"_beta_{format_value(RENDER_BETA_DEG)}deg"
                f"_gamma_{format_value(RENDER_GAMMA_DEG)}deg.png"
            ),
        )
        render_mesh = get_rotated_mesh_for_png(mesh)

        plotter = pv.Plotter(off_screen=True, window_size=[2400, 1600])
        plotter.set_background("white")
        add_info_text(plotter, transition)
        plotter.add_mesh(
            render_mesh,
            scalars="RGB",
            rgb=True,
            smooth_shading=True,
            specular=0.8,
            specular_power=40,
            ambient=0.3,
        )
        plotter.add_mesh(render_mesh.outline(), color="black", line_width=3)
        plotter.view_isometric()
        plotter.camera.zoom(0.82)
        plotter.enable_eye_dome_lighting()
        plotter.screenshot(png_path)
        plotter.close()
        saved_items.append(f"PNG: {png_path}")

    if save_ply:
        ply_path = os.path.join(script_dir, f"{base_name}.ply")
        mesh.save(ply_path)
        saved_items.append(f"PLY: {ply_path}")

    return saved_items


def preview_mesh(mesh):
    if not SHOW_WINDOW:
        return

    plotter = pv.Plotter(window_size=[1280, 900], title="Spinodal Transition")
    plotter.set_background("white")
    plotter.add_mesh(
        mesh,
        scalars="RGB",
        rgb=True,
        smooth_shading=True,
        specular=0.8,
        specular_power=40,
        ambient=0.3,
    )
    plotter.add_mesh(mesh.outline(), color="black", line_width=2)
    plotter.view_isometric()
    plotter.show()


def main():
    validate_cell("CELL_1", CELL_1)
    validate_cell("CELL_2", CELL_2)
    validate_angle("RENDER_ALPHA_DEG", RENDER_ALPHA_DEG)
    validate_angle("RENDER_BETA_DEG", RENDER_BETA_DEG)
    validate_angle("RENDER_GAMMA_DEG", RENDER_GAMMA_DEG)

    total_domain = get_total_domain_lengths()
    transition = get_transition_definition(total_domain[0])

    print("[1/5] Building coordinate grid...")
    x, y, z, grid_shape = build_coordinate_grid()
    print(f"      Grid shape: {grid_shape}")
    print(
        "      x-ranges: "
        f"pure-1 [0, {format_value(transition['pure_1_end'])}], "
        f"transition [{format_value(transition['pure_1_end'])}, {format_value(transition['pure_2_start'])}], "
        f"pure-2 [{format_value(transition['pure_2_start'])}, {format_value(total_domain[0])}]"
    )

    print(f"[2/5] Building phase field for Cell 1 ({CELL_1['type']})...")
    phi_1 = build_phase_field(CELL_1, x, y, z)

    print(f"[3/5] Building phase field for Cell 2 ({CELL_2['type']})...")
    phi_2 = build_phase_field(CELL_2, x, y, z)

    print("[4/5] Blending phase fields and extracting mesh...")
    w1, w2 = build_transition_weights(x, transition)
    field = mix_phase_fields(phi_1, phi_2, w1, w2).astype(np.float32)
    mesh = extract_mesh(field, grid_shape, total_domain)
    compute_vertex_colors(mesh, transition)

    print("[5/5] Rendering/saving outputs...")
    if SAVE_FILES:
        for item in save_outputs(mesh, transition):
            print(f"      Saved {item}")

    preview_mesh(mesh)
    print("Done.")


if __name__ == "__main__":
    main()
