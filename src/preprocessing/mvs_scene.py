"""
讀取 mvs-texturing（MVE）的 Scene folder：每張影像旁有一個同名的 .cam 檔。

.cam 格式：
    第 1 行：tx ty tz R00 R01 R02 R10 R11 R12 R20 R21 R22   （world -> camera，平移在前）
    第 2 行：f d0 d1 paspect ppx ppy
        f       ：焦距，除以影像較長邊正規化
        d0, d1  ：畸變係數（這裡只支援 0，非 0 時請先輸出去畸變的影像）
        paspect ：像素長寬比 = fy / fx
        ppx, ppy：主點，分別除以影像寬、高正規化

相機座標系：+x 向右、+y 向下、+z 朝前（與 OpenCV、CudaRender 相同）。
內參換算照 MVE 的 CameraInfo::fill_calibration。
"""
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass(frozen=True)
class View:
    name: str              # 檔名（不含副檔名），例如 "00000"
    image_path: Path
    width: int             # 目前使用的影像大小（resized() 之後會改變）
    height: int
    world2cam: np.ndarray  # (4, 4) float32
    f: float               # .cam 第 2 行的正規化內參
    paspect: float
    ppx: float
    ppy: float

    @property
    def K(self) -> np.ndarray:
        """(4, 4) float32 內參矩陣，像素單位，對應目前的 width/height。

        排列方式和 ObjectScan 的 intrinsic.txt 相同：
        K[0,0]=fx, K[1,1]=fy, K[0,2]=cx, K[1,2]=cy。
        """
        w, h = float(self.width), float(self.height)
        if (w / h) * self.paspect < 1.0:
            fx, fy = self.f * h / self.paspect, self.f * h
        else:
            fx, fy = self.f * w, self.f * w * self.paspect
        K = np.eye(4, dtype=np.float32)
        K[0, 0], K[1, 1] = fx, fy
        K[0, 2], K[1, 2] = self.ppx * w, self.ppy * h
        return K

    @property
    def cam2world(self) -> np.ndarray:
        return np.linalg.inv(self.world2cam).astype(np.float32)

    @property
    def center(self) -> np.ndarray:
        """相機中心的世界座標。"""
        return self.cam2world[:3, 3]

    def scaled(self, s: float) -> "View":
        """場景等比例縮放 s 倍（世界座標 x -> s*x）後的相機：旋轉不變，平移乘 s。"""
        w2c = self.world2cam.copy()
        w2c[:3, 3] *= s
        return replace(self, world2cam=w2c)

    def resized(self, max_dim: int) -> "View":
        """把影像較長邊縮放到 max_dim；內參是正規化的，會自動跟著新的大小換算。"""
        s = max_dim / max(self.width, self.height)
        return replace(self, width=max(1, round(self.width * s)),
                       height=max(1, round(self.height * s)))

    def load_image(self):
        """讀取影像並縮放到目前的 width/height。

        回傳 (rgb, valid)：
            rgb   ：(H, W, 3) uint8，RGB 順序
            valid ：(H, W) bool，影像有 alpha 通道時為 alpha > 0，否則全為 True
        """
        import cv2
        # cv2.imread 不支援非 ASCII 路徑，改用 imdecode
        data = np.fromfile(str(self.image_path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"無法讀取影像：{self.image_path}")
        if img.dtype != np.uint8:
            img = (img / (np.iinfo(img.dtype).max / 255.0)).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        size = (self.width, self.height)
        if (img.shape[1], img.shape[0]) != size:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        if img.shape[2] == 4:
            valid = img[:, :, 3] > 0
            rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            valid = np.ones(img.shape[:2], dtype=bool)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb), valid


def read_cam_file(cam_file):
    """回傳 (world2cam (4,4) float32, f, d0, d1, paspect, ppx, ppy)。"""
    with open(cam_file, "r") as fp:
        lines = [l.split() for l in fp.read().splitlines() if l.strip()]
    if len(lines) < 2 or len(lines[0]) != 12 or len(lines[1]) != 6:
        raise ValueError(f".cam 格式錯誤：{cam_file}")
    ext = np.array(lines[0], dtype=np.float64)
    world2cam = np.eye(4, dtype=np.float64)
    world2cam[:3, 3] = ext[0:3]
    world2cam[:3, :3] = ext[3:12].reshape(3, 3)
    f, d0, d1, paspect, ppx, ppy = (float(x) for x in lines[1])
    return world2cam.astype(np.float32), f, d0, d1, paspect, ppx, ppy


def load_mvs_scene(scene_folder, verbose=True) -> list[View]:
    """讀取 Scene folder 裡所有「有對應 .cam」的影像，依檔名排序。

    影像大小只讀檔頭（Pillow），不會把整張影像載入。
    """
    from PIL import Image

    scene_folder = Path(scene_folder)
    views, skipped = [], []
    for img_file in sorted(scene_folder.iterdir()):
        if img_file.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        cam_file = img_file.with_suffix(".cam")
        if not cam_file.exists():
            skipped.append(img_file.name)
            continue
        world2cam, f, d0, d1, paspect, ppx, ppy = read_cam_file(cam_file)
        if d0 != 0 or d1 != 0:
            raise NotImplementedError(
                f"{cam_file.name}：畸變係數不為 0（d0={d0}, d1={d1}），請先輸出去畸變的影像")
        R = world2cam[:3, :3].astype(np.float64)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
            raise ValueError(f"{cam_file.name}：旋轉矩陣不是正交的右手系")
        with Image.open(img_file) as im:
            width, height = im.size
        views.append(View(name=img_file.stem, image_path=img_file, width=width, height=height,
                          world2cam=world2cam, f=f, paspect=paspect, ppx=ppx, ppy=ppy))
    if verbose:
        print(f"讀到 {len(views)} 個相機；{len(skipped)} 張影像沒有 .cam，已略過")
    return views


# ---------------------------------------------------------------------------
# 網格座標軸轉換
# Blender 匯出 OBJ 時預設會從 Z-up 轉成 Y-up：(x, y, z)_obj = (x, z, -y)_原始。
# 相機在原始（Z-up）座標系，所以要轉回去。
# ---------------------------------------------------------------------------
AXIS_TRANSFORMS = {
    "none": np.eye(3, dtype=np.float32),
    # Y-up（Blender OBJ 匯出）-> Z-up：(x, y, z) -> (x, -z, y)
    "yup_to_zup": np.array([[1, 0, 0],
                            [0, 0, -1],
                            [0, 1, 0]], dtype=np.float32),
}


def transform_mesh_axes(V, VN, mode):
    """對頂點和法向量套用座標軸轉換（純旋轉，不改變面的繞向）。"""
    M = AXIS_TRANSFORMS[mode]
    V = np.ascontiguousarray(V @ M.T, dtype=np.float32)
    VN = None if VN is None else np.ascontiguousarray(VN @ M.T, dtype=np.float32)
    return V, VN


def projection_score(V, views, sample=2000):
    """網格頂點投影後落在相機前方、影像範圍內的比例（各相機平均）。"""
    rng = np.random.default_rng(0)
    P = V[rng.choice(len(V), min(sample, len(V)), replace=False)]
    P = np.concatenate([P, np.ones((len(P), 1), np.float32)], axis=1)
    scores = []
    for v in views:
        pc = P @ v.world2cam.T
        z = pc[:, 2]
        K = v.K
        with np.errstate(divide="ignore", invalid="ignore"):
            x = pc[:, 0] / z * K[0, 0] + K[0, 2]
            y = pc[:, 1] / z * K[1, 1] + K[1, 2]
        inside = (z > 0) & (x >= 0) & (x < v.width) & (y >= 0) & (y < v.height)
        scores.append(inside.mean())
    return float(np.mean(scores))


def choose_mesh_axis(V, views, verbose=True):
    """自動判斷網格要套用哪種座標軸轉換：選讓最多頂點投影進相機影像的那一種。"""
    sample_views = views[::max(1, len(views) // 30)]
    scores = {m: projection_score(transform_mesh_axes(V, None, m)[0], sample_views) for m in AXIS_TRANSFORMS}
    axis = max(scores, key=scores.get)
    if verbose:
        for m, s in scores.items():
            print(f"  axis={m:12s} 頂點落在影像內的比例：{s:.1%}")
        print(f"自動選用 axis={axis}")
    return axis
