import numpy as np
import scipy.special as special
from skimage import measure
import pyvista as pv
import os

# ==========================================
# 1. 核心物理参数
# ==========================================
L_PHYSICAL = 10.0      
M_COUNT = 9.0          
RHO_SOLID = 0.5
N_WAVES = 100          
GENERATE_MODE = 4      # 1=Isotropic, 2=Cubic, 3=Lamellar, 4=Columnar, 5=All
SAVE_MODE = 1          # 1=PNG, 2=PLY, 3=PNG+PLY
ALPHA_DEG = 0.0        # 结构旋转角度，范围 [-180, 180]
BETA_DEG = 0.0
GAMMA_DEG = 0.0

# ==========================================
# 2. 期刊风格设置 (在此自由调整颜色)
# ==========================================
PPL = 25               

# 复刻图中颜色的 Hex 色码
CLASS_COLORS = {
    'Isotropic': "#4E9FE1",  # 亮蓝色
    'Cubic':     "#FBD556",  # 明黄色
    'Lamellar':  "#F38B8B",  # 珊瑚红
    'Columnar':  '#4DB6AC'   # 湖水绿
}

SHOW_WINDOW = True     # 开启后可手动旋转查看
SAVE_FILES = True      

def get_target_classes():
    class_map = {
        1: ['Isotropic'],
        2: ['Cubic'],
        3: ['Lamellar'],
        4: ['Columnar'],
        5: ['Isotropic', 'Cubic', 'Lamellar', 'Columnar']
    }
    if GENERATE_MODE not in class_map:
        raise ValueError("GENERATE_MODE must be 1, 2, 3, 4, or 5.")
    return class_map[GENERATE_MODE]

def get_save_options():
    if SAVE_MODE not in (1, 2, 3):
        raise ValueError("SAVE_MODE must be 1, 2, or 3.")
    return SAVE_MODE in (1, 3), SAVE_MODE in (2, 3)

def validate_rotation_angles():
    angle_map = {
        'ALPHA_DEG': ALPHA_DEG,
        'BETA_DEG': BETA_DEG,
        'GAMMA_DEG': GAMMA_DEG
    }
    for name, value in angle_map.items():
        if not -180.0 <= value <= 180.0:
            raise ValueError(f"{name} must be between -180 and 180 degrees.")

def get_rotation_matrix():
    alpha = np.radians(ALPHA_DEG)
    beta = np.radians(BETA_DEG)
    gamma = np.radians(GAMMA_DEG)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(alpha), -np.sin(alpha)],
        [0.0, np.sin(alpha),  np.cos(alpha)]
    ])
    ry = np.array([
        [ np.cos(beta), 0.0, np.sin(beta)],
        [ 0.0,          1.0, 0.0],
        [-np.sin(beta), 0.0, np.cos(beta)]
    ])
    rz = np.array([
        [np.cos(gamma), -np.sin(gamma), 0.0],
        [np.sin(gamma),  np.cos(gamma), 0.0],
        [0.0,            0.0,           1.0]
    ])
    return rz @ ry @ rx

def get_rotated_coordinates(X, Y, Z):
    center = L_PHYSICAL / 2.0
    coords = np.stack((X - center, Y - center, Z - center), axis=0)
    inverse_rotation = get_rotation_matrix().T
    rotated = np.tensordot(inverse_rotation, coords, axes=([1], [0]))
    return rotated[0] + center, rotated[1] + center, rotated[2] + center

def get_fixed_cube_outline():
    cube = pv.Box(bounds=(0.0, L_PHYSICAL, 0.0, L_PHYSICAL, 0.0, L_PHYSICAL))
    return cube.outline()

def format_value(value):
    return f"{value:g}"

def get_times_bold_font_file():
    font_path = os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts', 'timesbd.ttf')
    return font_path if os.path.exists(font_path) else None

def get_png_info_text(class_type):
    return "\n".join([
        f"Type: {class_type}",
        f"L: {format_value(L_PHYSICAL)}",
        f"m: {format_value(M_COUNT)}",
        f"rho: {format_value(RHO_SOLID)}",
        f"N: {format_value(N_WAVES)}",
        f"alpha: {format_value(ALPHA_DEG)} deg",
        f"beta: {format_value(BETA_DEG)} deg",
        f"gamma: {format_value(GAMMA_DEG)} deg"
    ])

def add_png_info_text(plotter, class_type):
    text_kwargs = {
        'text': get_png_info_text(class_type),
        'position': (0.03, 0.95),
        'font_size': 24,
        'color': 'black',
        'viewport': True,
        'render': False
    }
    font_file = get_times_bold_font_file()
    if font_file:
        text_kwargs['font_file'] = font_file
    else:
        text_kwargs['font'] = 'times'

    text_actor = plotter.add_text(**text_kwargs)
    if hasattr(text_actor, 'GetTextProperty'):
        text_prop = text_actor.GetTextProperty()
        text_prop.BoldOn()
        text_prop.SetJustificationToLeft()
        text_prop.SetVerticalJustificationToTop()
    elif hasattr(text_actor, 'prop'):
        text_actor.prop.bold = True

def generate_waves(class_type, N=100):
    waves = []
    cos30 = np.cos(np.radians(30))
    while len(waves) < N:
        v = np.random.randn(3)
        v /= np.linalg.norm(v)
        if class_type == 'Isotropic': waves.append(v)
        elif class_type == 'Cubic':
            if np.max(np.abs(v)) > cos30: waves.append(v)
        elif class_type == 'Lamellar':
            if np.random.rand() < 0.15: waves.append(v)
            elif abs(v[0]) > cos30: waves.append(v)
        elif class_type == 'Columnar':
            if abs(v[0]) > cos30 or abs(v[1]) > cos30: waves.append(v)
    return np.array(waves)

def main():
    wavelength = L_PHYSICAL / M_COUNT
    kappa = (2 * np.pi) / wavelength
    res = int(M_COUNT * PPL)
    phi_cut = np.sqrt(2) * special.erfinv(2 * RHO_SOLID - 1)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    classes = get_target_classes()
    save_png, save_ply = get_save_options()
    if save_png:
        validate_rotation_angles()
    lin_space = np.linspace(0, L_PHYSICAL, res)
    X, Y, Z = np.meshgrid(lin_space, lin_space, lin_space, indexing='ij')
    Xr, Yr, Zr = get_rotated_coordinates(X, Y, Z)
    cube_outline = get_fixed_cube_outline()

    for c in classes:
        print(f"[*] 正在建模与着色: {c} ...")
        
        # --- 1. 物理场计算 ---
        waves = generate_waves(c, N_WAVES)
        phases = np.random.uniform(0, 2*np.pi, N_WAVES)
        phi = np.zeros((res, res, res), dtype=np.float32)
        for i in range(N_WAVES):
            angle = kappa * (waves[i,0]*Xr + waves[i,1]*Yr + waves[i,2]*Zr) + phases[i]
            phi += np.cos(angle)
        phi *= np.sqrt(2.0 / N_WAVES)
        
        # --- 2. 几何提取 ---
        F = phi - phi_cut
        F_padded = np.pad(F, pad_width=1, mode='constant', constant_values=1.0)
        verts, faces, _, _ = measure.marching_cubes(F_padded, level=0.0)
        dx = L_PHYSICAL / (res - 1)
        verts = (verts - 1.0) * dx

        # --- 3. 构建模型 ---
        pv_faces = np.hstack(np.c_[np.full(len(faces), 3), faces])
        mesh = pv.PolyData(verts, pv_faces)
        
        # --- 4. 修复颜色赋值 (使用 uint8 RGB 数组) ---
        hex_color = CLASS_COLORS.get(c, '#FFFFFF')
        # 将十六进制转换为 0-255 的 RGB 整数
        rgb_color = pv.Color(hex_color).int_rgb 
        # 创建颜色数组并注入数据
        color_array = np.full((mesh.n_points, 3), rgb_color, dtype=np.uint8)
        mesh.point_data['RGB'] = color_array
        
        # --- 5. 渲染保存 ---
        if SAVE_FILES:
            base_name = f"{c}_rho_{RHO_SOLID}_m_{M_COUNT}"
            saved_items = []

            if save_png:
                img_name = (
                    f"{base_name}_alpha_{format_value(ALPHA_DEG)}deg"
                    f"_beta_{format_value(BETA_DEG)}deg"
                    f"_gamma_{format_value(GAMMA_DEG)}deg.png"
                )
                img_path = os.path.join(script_dir, img_name)

                # 后台静默渲染用于保存高清图，左侧文字，右侧单胞
                plotter = pv.Plotter(off_screen=True, window_size=[2400, 1600])
                plotter.set_background("white")
                add_png_info_text(plotter, c)
                plotter.add_mesh(mesh,
                                 rgb=True,               # 告诉渲染器使用我们刚才定义的 RGB 数组
                                 smooth_shading=True,
                                 specular=0.8,           # 高光
                                 specular_power=40,      # 反光集中度
                                 ambient=0.3)            # 环境光亮度

                # 添加固定立方体黑色外框
                plotter.add_mesh(cube_outline, color="black", line_width=3)
                
                plotter.view_isometric()
                plotter.camera.zoom(0.85)
                plotter.enable_eye_dome_lighting() 
                plotter.screenshot(img_path)
                plotter.close()
                saved_items.append("PNG图片")

            if save_ply:
                ply_path = os.path.join(script_dir, f"{base_name}.ply")
                mesh.save(ply_path)
                saved_items.append("PLY模型")

            if saved_items:
                print(f"    -> [已输出] {'与'.join(saved_items)}")

        # --- 6. 交互展示 ---
        if SHOW_WINDOW:
            print(f"    -> 正在弹出预览窗口，按 'q' 或关闭窗口继续下一个...")
            d_plotter = pv.Plotter(window_size=[1024, 1024], title=f"Spinodal: {c}")
            d_plotter.set_background("white")
            d_plotter.add_mesh(mesh, rgb=True, smooth_shading=True, specular=0.8)
            d_plotter.add_mesh(cube_outline, color="black", line_width=2)
            d_plotter.view_isometric()
            d_plotter.show()

if __name__ == '__main__':
    main()
