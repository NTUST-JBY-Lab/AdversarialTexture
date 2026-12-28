"""
Run this script with:
  pixi run -e dev check_180.py
"""
import os
import sys
import json
import time
from pathlib import Path

file_dir = str(Path(__file__).resolve().parent)
sys.path.insert(0, file_dir) # for render_scan_util, loader, rasterizer, painter, mvs_scene
from render_scan_util import *
import loader
import rasterizer
import painter
from mvs_scene import load_mvs_scene, transform_mesh_axes, choose_mesh_axis, AXIS_TRANSFORMS
sys.path.remove(file_dir)

import matplotlib.pyplot as plt
import numpy as np

# 載入相機參數與影像
views = load_mvs_scene("G:\\我的雲端硬碟\\NTUST_Lab\\odm_datasets\\蘇澳永榮里\\Scene")
view_180 = [v for v in views if v.name == "00367"][0]

# 載入網格模型
V_file, F, VT, FT, _, _ = loader.LoadOBJ("G:/我的雲端硬碟/NTUST_Lab/odm_datasets/蘇澳永榮里/Mesh/___Model_3_RANSAC_alphashape_voxel.obj")
V, _ = transform_mesh_axes(V_file, None, "yup_to_zup")

# 渲染
handle = SetMesh(V, F)
w, h = view_180.width, view_180.height
SetCamera(w, h, view_180.K)
render(handle, view_180.world2cam)
depth = getDepth(h, w)
_, vweights, findices = getVMap(handle, h, w)
rgb, valid = view_180.load_image()

plt.subplot(2, 2, 1)
plt.title("Depth")
plt.imshow(depth, cmap='gray')
plt.subplot(2, 2, 2)
plt.title("Face Indices")
plt.imshow(findices, cmap='gray')
plt.subplot(2, 2, 3)
plt.title("Vertex Weights")
plt.imshow(vweights.sum(axis=2) > 0, cmap='gray')
plt.subplot(2, 2, 4)
plt.title(f"RGB {view_180.name}")
plt.imshow(rgb)

plt.show()
