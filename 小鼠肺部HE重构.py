import os
import glob
import numpy as np
import cv2
import roifile
import imageio
import tifffile
from tifffile import TiffFile
from natsort import natsorted
import vtk
from vtk.util import numpy_support


#%% 
# 背景处理
def process_single_slice(input_path, output_path, crop_box=None, bg_threshold=220):
    """
    读取一张图片 -> (可选裁剪) -> 识别白色背景并变黑 -> 保存
    
    参数:
        input_path: 输入图片路径
        output_path: 输出保存路径
        crop_box: 裁剪坐标元组 (y_start, y_end, x_start, x_end) 或 None
        bg_threshold: 背景亮度阈值
    """
    # 1. 读取图片
    if not os.path.exists(input_path):
        # 如果文件不存在，静默跳过或打印提示
        return False
        
    img = cv2.imread(input_path)
    if img is None:
        print(f"警告: 无法读取图片 {input_path}")
        return False

    # 2. 裁剪 (如果提供了坐标)
    if crop_box:
        y1, y2, x1, x2 = crop_box
        h, w = img.shape[:2]
        
        # 使用 max/min 防止坐标越界导致报错
        # 注意：简单的切片可能会导致输出尺寸不完全一致(如果ROI出界)。
        # 如果后续堆叠报错，这里可能需要改为"填充黑边"的逻辑。
        img = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

    # 3. 背景黑化
    # 转灰度图计算亮度
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 生成掩膜: 凡是亮度 > 阈值的，认为是白色背景
    mask_bg = gray > bg_threshold
    
    # 将背景区域设为纯黑 [0, 0, 0]
    img[mask_bg] = [0, 0, 0]

    # 4. 保存
    cv2.imwrite(output_path, img)
    return True


# tif转为vti
def tif_to_vti_fixed(tif_path, out_vti, bg_thresh):

    with TiffFile(tif_path) as tif:
        pages = [page.asarray() for page in tif.pages]

    sample = pages[0]
    processed = []
    for p in pages:
        if p.ndim == 3:
            if p.shape[2] == 3:
                processed.append(p)
            elif p.shape[0] == 3:
                processed.append(np.transpose(p, (1, 2, 0)))


    vol = np.stack(processed, axis=0) 
    Z, H, W, C = vol.shape 

    if vol.dtype != np.uint8:
        vmin, vmax = vol.min(), vol.max()
        if vmax == vmin:
            vol8 = (vol * 0).astype(np.uint8)
        else:
            vol8 = ((vol - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)
    else:
        vol8 = vol

    alpha = (np.any(vol8 > bg_thresh, axis=-1).astype(np.uint8) * 255)  # non-black -> 255
    rgba = np.concatenate([vol8, alpha[..., None]], axis=-1)  # (Z, H, W, 4)

    flat = rgba.ravel(order='C')  # 长度 = Z * H * W * 4

    vtk_arr = numpy_support.numpy_to_vtk(num_array=flat, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_arr.SetNumberOfComponents(4) 

    image = vtk.vtkImageData()
    image.SetDimensions(W, H, Z)
    image.SetSpacing(1.0, 1.0, 1.0)
    image.SetOrigin(0.0, 0.0, 0.0)

    image.GetPointData().SetScalars(vtk_arr)


    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(out_vti)
    try:
        writer.SetInputData(image)
    except AttributeError:
        writer.SetInput(image)
    writer.Write()

#%% 背景替换为黑色
# --- 1. 配置参数 ---
input_folder = r"/public3/Xinyu/3D_tissue/3D_HE/elastic registration"
output_folder = r"/public3/Xinyu/3D_tissue/3D_HE/processed_black_bg"
roi_path = r'/public3/Xinyu/3D_tissue/3D_HE/0863-0826.roi'
    
# 背景阈值 (建议 215-230)
bg_thresh = 200 
    
# 文件名前缀配置
prefix = "lungs"
ext = ".jpg"

# --- 2. 准备工作 ---
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"创建输出目录: {output_folder}")

# --- 3. 解析 ROI (只解析一次) ---
crop_coords = None
if roi_path and os.path.exists(roi_path):
    try:
        roi = roifile.ImagejRoi.fromfile(roi_path)
        # 强制转为整数
        y_s, y_e = int(roi.top), int(roi.bottom)
        x_s, x_e = int(roi.left), int(roi.right)
        crop_coords = (y_s, y_e, x_s, x_e)
        print(f"ROI 已加载: 宽 {x_e - x_s}, 高 {y_e - y_s}")
    except Exception as e:
        print(f"ROI 读取错误: {e}")


# 循环范围: 1 到 299, 步长 2 (即 1, 3, 5 ...)
for i in range(1, 300, 2):
    # 构造文件名
    fname = f"{prefix}_{i:03d}{ext}"
    
    in_path = os.path.join(input_folder, fname)
    out_path = os.path.join(output_folder, fname)
    
    # 调用核心函数
    success = process_single_slice(
        input_path=in_path,
        output_path=out_path,
        crop_box=crop_coords,
        bg_threshold=bg_thresh
    )



#%% 合并为一个merge TIFF
all_imgs = []
prefix = "lungs"
extension = ".jpg"


# range(1, 60, 2) 表示从1开始，到60结束(不含60)，步长为2
for i in range(1, 300, 2):
    # :03d 的意思是：格式化为整数，宽度为3位，不足补0
    filename = f"{prefix}_{i:03d}{extension}"
    print(filename)
    img = imageio.imread(f"{output_folder}/{filename}")
    all_imgs.append(img)

all_imgs = np.stack(all_imgs, axis=0)

tifffile.imwrite('/public3/Xinyu/3D_tissue/3D_HE/Lungs.tif', all_imgs)


#%% 转为vti
bg_thresh = 150 # 黑背景阈值，可根据需要调节

tif_to_vti_fixed('/public3/Xinyu/3D_tissue/3D_HE/Lungs.tif', 
                 '/public3/Xinyu/3D_tissue/3D_HE/Lungs.vti', 
                 bg_thresh)


