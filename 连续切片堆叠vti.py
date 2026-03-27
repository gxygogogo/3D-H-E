import os
import glob
import numpy as np
import cv2
import tifffile
from tifffile import TiffFile
from natsort import natsorted
import vtk
from vtk.util import numpy_support
import imageio
import roifile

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

all_imgs = []
input_folder = r"/public3/Xinyu/3D_tissue/3D_HE/elastic registration" # 存放散图的文件夹
merged_tif_path = r"/public3/Xinyu/3D_tissue/3D_HE/Lung.tif"
output_vti_path = r"/public3/Xinyu/3D_tissue/3D_HE/Lung.vti"
    



#%%
for i in range(150):
    img = imageio.imread(f"{input_folder}/mini_HE{i}.tiff")
    all_imgs.append(img)

all_imgs = np.stack(all_imgs, axis=0)

tifffile.imwrite(merged_tif_path, all_imgs)


bg_thresh = 150 # 黑背景阈值，可根据需要调节

tif_to_vti_fixed(merged_tif_path, output_vti_path, bg_thresh)


