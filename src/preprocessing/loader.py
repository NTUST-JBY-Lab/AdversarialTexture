from ctypes import *
import numpy as np
import sys
import os
import trimesh
import xatlas

_libdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Rasterizer')
if sys.platform == 'win32':
	Sens = cdll.LoadLibrary(os.path.join(_libdir, 'libSens.dll'))
else:
	Sens = cdll.LoadLibrary(os.path.join(_libdir, 'libSens.so'))

def LoadSens(filename):
	print(filename)
	Sens.Parse(c_char_p(filename.encode('utf8')))
	depth_width = Sens.DW()
	depth_height = Sens.DH()
	color_width = Sens.CW()
	color_height = Sens.CH()
	frames = Sens.Frames()
	depths = np.zeros((frames, depth_height, depth_width), dtype='float32')
	colors = np.zeros((frames, color_height, color_width, 3), dtype='uint8')
	cam2worlds = np.zeros((frames, 4, 4), dtype='float32')
	intrinsic = np.zeros((4,4), dtype='float32')

	Sens.GetData(c_void_p(depths.ctypes.data), c_void_p(colors.ctypes.data),\
		c_void_p(cam2worlds.ctypes.data), c_void_p(intrinsic.ctypes.data))
	Sens.Clear()
	depths = np.nan_to_num(depths)
	return colors, depths, cam2worlds, intrinsic

def LoadOBJ(filename):
	"""
	:return V, F, VT, FT, VN, FN:
		- V: vertices (N, 3)\n
		- F: faces (M, 3)\n
		- VT: vertex texture coordinates (N, 2)\n
		- FT: face texture coordinates (M, 3) (list of vertex indices)\n
		- VN: vertex normals (N, 3)\n
		- FN: face normals (M, 3) (list of vertex indices)\n
	"""
	trimesh_obj = trimesh.load_mesh(filename, process=False)
	uvs = getattr(trimesh_obj.visual, 'uv', None)

	if uvs is None or len(uvs) == 0:
		print('No UV coordinates found in the mesh. Use xatlas to generate them...')
		vmapping, indices, uvs = xatlas.parametrize(trimesh_obj.vertices, trimesh_obj.faces)

		V  = trimesh_obj.vertices[vmapping].astype(np.float32)
		VT = uvs.astype(np.float32)
		VN = trimesh_obj.vertex_normals[vmapping].astype(np.float32)
		F  = indices.astype(np.int32)
		FT = indices.astype(np.int32)
		FN = indices.astype(np.int32)
	else:
		V  = trimesh_obj.vertices.astype(np.float32)
		VT = uvs.astype(np.float32)
		VN = trimesh_obj.vertex_normals.astype(np.float32)
		F  = trimesh_obj.faces.astype(np.int32)
		FT = trimesh_obj.faces.astype(np.int32)
		FN = trimesh_obj.faces.astype(np.int32)

	return V, F, VT, FT, VN, FN

if __name__ == "__main__":
	import sys
	LoadSens(sys.argv[1])
	V,F,VT,FT,_,_ = LoadOBJ(sys.argv[2])