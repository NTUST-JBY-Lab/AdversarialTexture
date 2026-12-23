"""
This script is used to preprocess the "sens" data

Pipeline:
1. Load the OBJ model and the cameras (sens file)
2. Precompute camera pose pairs for each view (within 15 degrees)
3. Generate the initial texture map by blending all views' colors
4. For each view, save the mask
   , masked color map, masked depth map
   , masked uv of the seen faces and pose information
"""
import os
import sys
from pathlib import Path
from ctypes import c_float

file_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(file_dir.parent)) # for config
sys.path.insert(0, str(file_dir)) # for render_scan_util, loader, rasterizer, painter
from config import *
from render_scan_util import *
import loader
import rasterizer
import painter
sys.path.remove(str(file_dir))
sys.path.remove(str(file_dir.parent))

import numpy as np
import skimage.io as sio
import cv2
from skimage.restoration import (denoise_tv_chambolle, denoise_bilateral,
                                 denoise_wavelet, estimate_sigma)
import pickle

tex_dim = 1024
sens_file = data_path + '/scan/' + sys.argv[1] + '_video.sens'
obj_file = data_path + '/shape/' + sys.argv[1] + '.obj'

V, F, VT, FT, VN, FN = loader.LoadOBJ(obj_file)

# Load images and camera parameters
colors, depths, cam2worlds, intrinsic = loader.LoadSens(sens_file)

if not os.path.exists(data_path + '/ObjectScan_video'):
	os.mkdir(data_path + '/ObjectScan_video')
if not os.path.exists(data_path + '/ObjectScan_video/%s'%(sys.argv[1])):
	os.mkdir(data_path + '/ObjectScan_video/%s'%(sys.argv[1]))

# Generate pose pairs
# For each camera view, find all other camera views that are within 15 degrees of the viewing direction
fp = open(data_path + '/ObjectScan_video/%s/pose_pair.pkl'%(sys.argv[1]),'wb')
pickle.dump(GeneratePosePairs(cam2worlds), fp)
fp.close()

Render.InitializeCamera(640,480,
	c_float(intrinsic[0,0]), c_float(intrinsic[1,1]), c_float(intrinsic[0,2]), c_float(intrinsic[1,2]))

vweights, findices = rasterizer.RasterizeTexture(VT, FT, tex_dim, tex_dim)

print('generate 3D position of OBJ model\'s UV map textiles')
points, normals, coords = rasterizer.GeneratePoints(V, F, VN, FN, vweights, findices)

print('paint each textile point by blending all views\' color')
point_colors = np.zeros((points.shape[0], 4), dtype='float32')

for i in range(colors.shape[0]):
	painter.ProjectPaint(points, normals, point_colors, colors[i], depths[i], np.linalg.inv(cam2worlds[i]).astype('float32'), intrinsic)

print('generate initial texture map')
original_texture = np.zeros((tex_dim, tex_dim, 3), dtype='uint8')
painter.PaintToTexturemap(original_texture, point_colors, coords)

sio.imsave(data_path + '/ObjectScan_video/%s/texture.png'%(sys.argv[1]), original_texture)
np.savetxt(data_path + '/ObjectScan_video/%s/intrinsic.txt'%(sys.argv[1]), intrinsic)

context = SetMesh(V, F)

for i in range(colors.shape[0]):
	print('view %d of %d...'%(i, colors.shape[0]))
	world2cam = np.linalg.inv(cam2worlds[i]).astype('float32')
	render(context, world2cam)
	depth = getDepth()

	vindices, vweights, findices = getVMap(context)

	uv = np.zeros((findices.shape[0], findices.shape[1], 3), dtype='float32')
	for j in range(2):
		uv[:,:,j] = 0
		for k in range(3):
			vind = FT[findices][:,:,k]
			uv_ind = VT[vind][:,:,j]
			uv[:,:,j] += vweights[:,:,k] * uv_ind

	#mask0 = ((np.abs(depth - depths[i]*1e-3) < 0.05) * (depths[i] > 0)).astype('uint8')

	mask = (findices != -1)# * mask0

	style = cv2.resize(colors[i], (depths[i].shape[1], depths[i].shape[0]), interpolation=cv2.INTER_LINEAR)
	for j in range(3):
		style[:,:,j] *= mask
		uv[:,:,j] *= mask

	depth *= mask

	sio.imsave(data_path + '/ObjectScan_video/%s/%05d_mask.png'%(sys.argv[1], i), (mask*255).astype('uint8'))
	sio.imsave(data_path + '/ObjectScan_video/%s/%05d_color.png'%(sys.argv[1], i), style)
	np.savez_compressed(data_path + '/ObjectScan_video/%s/%05d_depth.npz'%(sys.argv[1], i), depth)
	np.savez_compressed(data_path + '/ObjectScan_video/%s/%05d_uv.npz'%(sys.argv[1], i), uv[:,:,:2])
	np.savetxt(data_path + '/ObjectScan_video/%s/%05d_pose.txt'%(sys.argv[1], i), world2cam)
