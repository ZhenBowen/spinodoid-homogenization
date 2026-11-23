import scipy.io as sio
import numpy as np

# 读取.mat文件
mat_file = 'coefficients_3d.mat'
data = sio.loadmat(mat_file)

# 需要提取的变量名
var_names = ['CH_columnar_xy', 'CH_cubic', 'CH_isotropic', 'CH_lamelar_x', 'data']

# 输出txt文件
output_file = 'coefficients_3d.txt'

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("coefficient3D.mat 文件内容\n")
    f.write("=" * 80 + "\n\n")

    for var_name in var_names:
        if var_name in data:
            arr = data[var_name]
            f.write(f"\n{'=' * 80}\n")
            f.write(f"变量名: {var_name}\n")
            f.write(f"形状: {arr.shape}\n")
            f.write(f"{'=' * 80}\n\n")

            # 对于3D数组 (6*6*5)，逐层输出
            if len(arr.shape) == 3:
                for k in range(arr.shape[2]):
                    f.write(f"--- 第 {k+1} 层 (索引 {k}) ---\n")
                    f.write(f"形状: {arr.shape[0]} x {arr.shape[1]}\n\n")
                    # 格式化输出矩阵
                    np.savetxt(f, arr[:, :, k], fmt='%.10e', delimiter='\t')
                    f.write("\n")
            elif len(arr.shape) == 2:
                # 对于2D数组
                np.savetxt(f, arr, fmt='%.10e', delimiter='\t')
                f.write("\n")
            else:
                # 其他维度
                f.write(str(arr))
                f.write("\n")

            f.write("\n")

print(f"数据已成功提取并保存到: {output_file}")
print("\n.mat文件中的所有变量:")
for key in data.keys():
    if not key.startswith('__'):
        val = data[key]
        if hasattr(val, 'shape'):
            print(f"  - {key}: {val.shape}")
        else:
            print(f"  - {key}: {type(val)}")
