from ctypes import *
import sys
import numpy as np
from pathlib import Path
file_dir = Path(__file__).parent.resolve()

if sys.platform == 'win32':
  Render = cdll.LoadLibrary(f'{file_dir}/CudaRender/libRender.dll')
else:
  Render = cdll.LoadLibrary(f'{file_dir}/CudaRender/libRender.so')

def SetMesh(V, F):
  V = np.ascontiguousarray(V, dtype='float32')
  F = np.ascontiguousarray(F, dtype='int32')
  handle = Render.SetMesh(c_void_p(V.ctypes.data), c_void_p(F.ctypes.data), V.shape[0], F.shape[0])
  return handle

def SetCamera(width, height, K):
  """設定渲染用的相機：影像大小和內參（K 為 4x4 或 3x3，K[0,0]=fx, K[1,1]=fy, K[0,2]=cx, K[1,2]=cy）。
  大小改變時 CudaRender 會重新配置 GPU 緩衝區，所以每張畫面可以不同。"""
  Render.InitializeCamera(int(width), int(height),
    c_float(K[0][0]), c_float(K[1][1]), c_float(K[0][2]), c_float(K[1][2]))

def render(handle, world2cam):
  world2cam = np.ascontiguousarray(world2cam, dtype='float32')
  Render.SetTransform(handle, c_void_p(world2cam.ctypes.data))
  Render.Render(handle);

def getDepth(height=480, width=640):
  """渲染深度，(height, width) 必須和 SetCamera / InitializeCamera 設定的一致。沒有網格的像素為 0。"""
  depth = np.zeros((height, width), dtype='float32')
  Render.GetDepth(c_void_p(depth.ctypes.data))

  return depth

def getVMap(handle, height=480, width=640):
  """
  Get the vertex index map, vertex weight map and face index map from the renderer.

  :return vindices, vweights, findices: 
	- vindices: 3 vertex indices of the seen face, shape (height, width, 3), int32\n
	- vweights: barycentric coordinate of the seen point, shape (height, width, 3), float32  
	- findices: index of the seen face, shape (height, width), int32 (-1 = no face)
  (height, width) 必須和 SetCamera / InitializeCamera 設定的一致。
  """
  vindices = np.zeros((height, width, 3), dtype='int32')
  vweights = np.zeros((height, width, 3), dtype='float32')
  findices = np.zeros((height, width), dtype='int32')

  Render.GetVMap(handle, c_void_p(vindices.ctypes.data), c_void_p(vweights.ctypes.data), c_void_p(findices.ctypes.data))

  return vindices, vweights, findices

def Project(info, world2cam, point):
	"""
	Project 3D points to 2D image plane using camera intrinsic and extrinsic parameters.
	"""
	points = np.transpose(np.dot(world2cam[0:3,0:3], np.transpose(point)))
	points[:,0] += world2cam[0,3]
	points[:,1] += world2cam[1,3]
	points[:,2] += world2cam[2,3]
	x = points[:,0] / points[:,2] * info[0,0] + info[0,2]
	y = points[:,1] / points[:,2] * info[1,1] + info[1,2]
	return np.array([x,y,points[:,2]])

def GeneratePosePairs(cam2worlds):
    """
    Generate pose pairs for each camera view.
    For each camera view, find all other camera views that are within 15 degrees of the viewing direction.
    """
    t = []
    # min_len = 10000
    for i in range(cam2worlds.shape[0]):
        a = []
        for j in range(cam2worlds.shape[0]):
            # Check if the angle between two camera views is less than 15 degrees
            # cam2worlds[i,:,2] is the camera viewing direction (z axis)
            angle = np.dot(cam2worlds[i,:,2], cam2worlds[j,:,2])
            if angle > np.cos(15.0 / 180.0 * np.pi):
                a.append(j)
        # if len(a) < min_len:
        #     min_len = len(a)
        t.append(a)

    return t

__all__ = [
  'SetMesh', 'SetCamera', 'render', 'getDepth', 'getVMap', 'Project', 'GeneratePosePairs', 'Render'
]
