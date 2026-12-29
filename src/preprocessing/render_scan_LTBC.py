"""
        python render_scan_LTBC.py <scene_folder> <model_file> <output_folder>

This script is used to preprocess the "LTBC" data

Pipeline:
1. Load the OBJ model and the cameras (LTBC scene folder)
2. For each view, save the mask
   , masked color map, masked depth map
   , masked uv of the seen faces and pose information
3. Precompute camera pose pairs for each view (within 15 degrees)
4. Generate the initial texture map by blending all views' colors

Output (one set per view, sizes and intrinsics may differ between views):
    %%05d_color.png / _mask.png / _depth.npz / _uv.npz / _pose.txt / _intrinsic.txt
    texture.png, pose_pair.pkl, views.txt (index -> image name), model.obj/.mtl (mesh with UV),
    preprocess_info.json (axis transform and scene scale)

SCENE_FOLDER:
Within a scene folder a .cam file has to be given for each image.
A .cam file is structured as follows:
    tx ty tz R00 R01 R02 R10 R11 R12 R20 R21 R22
    f d0 d1 paspect ppx ppy
First line: Extrinsics - translation vector and rotation matrix (the transform from world to camera)
Second line: Intrinsics - focal length, distortion coefficients, pixel aspect ratio and principal point
The focal length is the distance between camera center and image plane normalized by dividing with the larger image dimension.
For non-zero distortion coefficients the image will be undistorted prior to the texturing process. If only d0 is non-zero then the radial distortion model of VisualSFM is assumed, otherwise the Bundler distortion model is assumed.
The pixel aspect ratio is usually 1 or close to 1. If your SfM system doesn't output it, but outputs a different focal length in x and y direction, you have to encode this here.
The principal point has to be given in unit dimensions (e.g. 0.5 0.5).

ppx -> normalized by image width
ppy -> normalized by image height
影像左上角為 (0, 0) 、 +y 向下 、 +X 向右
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
if file_dir in sys.path:
    sys.path.remove(file_dir)

import numpy as np
import skimage.io as sio
import pickle


def face_normals(V, F):
    """每個面的單位法向量，以及讓每個 texel 直接使用所在面法向量的 FN。"""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    FN = np.repeat(np.arange(len(F), dtype=np.int32)[:, None], 3, axis=1)
    return np.ascontiguousarray(n, dtype=np.float32), np.ascontiguousarray(FN)


def overlap_ratio(depth_src, K_src, w2c_src, depth_tar, K_tar, w2c_tar, stride=4, tol=0.1):
    """來源 view 的網格像素重投影到目標 view 後，深度一致（未被遮擋、在畫面內）的比例。
    判斷方式和 textureoptim/dataset.py 的 LoadChunk 相同（深度差門檻 tol）。"""
    d = depth_src[::stride, ::stride]
    ys, xs = np.nonzero(d > 0)
    if len(xs) == 0:
        return 0.0
    z = d[ys, xs]
    xs, ys = xs * stride, ys * stride
    P = np.stack([(xs - K_src[0, 2]) / K_src[0, 0] * z, (ys - K_src[1, 2]) / K_src[1, 1] * z, z, np.ones_like(z)])
    Pt = (w2c_tar @ np.linalg.inv(w2c_src)) @ P
    zt = Pt[2]
    ok = zt > 1e-6
    u = np.where(ok, Pt[0] / np.where(ok, zt, 1) * K_tar[0, 0] + K_tar[0, 2], -1)
    v = np.where(ok, Pt[1] / np.where(ok, zt, 1) * K_tar[1, 1] + K_tar[1, 2], -1)
    h, w = depth_tar.shape
    ok &= (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
    dt = np.zeros_like(zt)
    dt[ok] = depth_tar[v[ok].astype(int), u[ok].astype(int)]
    ok &= (dt > 0) & (np.abs(dt - zt) < tol)
    return float(ok.mean())


def generate_pose_pairs_with_overlap(views, depths, max_angle=15.0, min_overlap=0.3):
    """和 GeneratePosePairs 一樣要求相機朝向夾角 < max_angle，另外要求重疊比例 >= min_overlap。
    空拍沿街飛行時，朝向相同的相機可能拍到完全不同的區域，只看角度會配出沒有重疊的 view。"""
    cam_dirs = np.array([v.cam2world[:3, 2] for v in views])
    cos_th = np.cos(np.deg2rad(max_angle))
    pairs = []
    for i, vi in enumerate(views):
        a = [i]
        for j in np.nonzero(cam_dirs @ cam_dirs[i] > cos_th)[0]:
            if j != i and overlap_ratio(depths[i], vi.K, vi.world2cam, depths[j], views[j].K, views[j].world2cam) >= min_overlap:
                a.append(int(j))
        pairs.append(a)
    return pairs


def probe_views(handle, views, probe_size=160):
    """用小解析度渲染每個 view，回傳 (網格覆蓋比例, 網格深度中位數)。"""
    stats = []
    for v in views:
        rv = v.resized(probe_size)
        SetCamera(rv.width, rv.height, rv.K)
        render(handle, rv.world2cam)
        d = getDepth(rv.height, rv.width)
        d = d[d > 0]
        stats.append((d.size / (rv.width * rv.height), float(np.median(d)) if d.size else 0.0))
    return stats


def write_obj(path, V, VT, F, FT, mtl_name, texture_name):
    """輸出帶 UV 的 OBJ 和對應的 MTL（貼圖指向 texture_name）。"""
    path = Path(path)
    with open(path.with_suffix(".mtl"), "w", encoding="utf-8") as fp:
        fp.write(f"newmtl {mtl_name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {texture_name}\n")
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(f"mtllib {path.with_suffix('.mtl').name}\nusemtl {mtl_name}\n")
        np.savetxt(fp, V, fmt="v %.6f %.6f %.6f")
        np.savetxt(fp, VT, fmt="vt %.6f %.6f")
        idx = np.stack([F + 1, FT + 1], axis=2).reshape(len(F), 6)
        np.savetxt(fp, idx, fmt="f %d/%d %d/%d %d/%d")


def render_scan_LTBC(scene_folder: Path, model_file: Path, output_folder: Path, img_resize: int = 640,
                     axis: str = "none", tex_dim: int = 1024, target_depth: float = 10.0,
                     min_coverage: float = 0.02, max_views: int = 0, min_overlap: float = 0.3):
    t0 = time.time()
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. 相機與網格
    # ------------------------------------------------------------------
    views = load_mvs_scene(scene_folder)
    if not views:
        raise RuntimeError("找不到任何相機")

    # V_file / VT / F / FT：網格檔原本的座標（之後輸出 model.obj 用）
    V_file, F, VT, FT, _, _ = loader.LoadOBJ(str(model_file))
    print(f"網格：{len(V_file)} 頂點、{len(F)} 面")
    if axis == "auto":
        axis = choose_mesh_axis(V_file, views)
    V, _ = transform_mesh_axes(V_file, None, axis)

    # ------------------------------------------------------------------
    # 2. 篩選看得到網格的 view，並把場景縮放到典型深度 = target_depth
    #
    #    target_depth 的單位是「縮放後的場景單位」，也就是輸出的 _depth.npz、_pose.txt
    #    所用的單位。原始程式碼是為公尺寫的，下列門檻都以這個單位寫死：
    #      - CudaRender 渲染的近平面 0.02（render.cu Render_gpu）
    #      - CudaRender FetchVMap 的近平面 0.2（render.cu）
    #      - ProjectPaint 判斷可見性的深度容許誤差 0.05（paint.cpp）
    #      - 訓練時 view 間重投影判斷遮擋的深度容許誤差 0.1（dataset.py）
    #    無人機場景原始深度約數十公尺，蘇澳資料為 30；若不縮放，容許誤差相對深度太小，
    #    幾乎每個點都會被判成被遮擋。縮放到 10 時，容許誤差約為深度的 0.5%～1%。
    #    縮放倍率會寫進 preprocess_info.json 的 "scale"，model.obj 仍使用原始座標。
    # ------------------------------------------------------------------
    handle = SetMesh(V, F)
    stats = probe_views(handle, views)
    keep = [i for i, (cov, _) in enumerate(stats) if cov >= min_coverage]
    print(f"{len(keep)} / {len(views)} 個 view 的網格覆蓋率 >= {min_coverage:.0%}")
    if not keep:
        raise RuntimeError("沒有任何 view 看得到網格，請用 check_scene_alignment.py 檢查對齊")
    if max_views > 0 and len(keep) > max_views:
        keep = [keep[i] for i in np.linspace(0, len(keep) - 1, max_views).round().astype(int)]
        print(f"只使用平均挑選的 {len(keep)} 個 view（--max_views）")
    median_depth = float(np.median([stats[i][1] for i in keep]))
    scale = target_depth / median_depth
    print(f"網格深度中位數 {median_depth:.2f} -> 場景縮放 {scale:.5f} 倍")

    V = np.ascontiguousarray(V * scale, dtype=np.float32)
    VN, FN = face_normals(V, F)
    Render.ClearData()
    handle = SetMesh(V, F)
    views = [views[i].scaled(scale).resized(img_resize) for i in keep]

    # ------------------------------------------------------------------
    # 3. 逐 view 渲染並輸出（每個 view 的大小、內參可以不同）
    # ------------------------------------------------------------------
    colors, depths = [], []
    for i, v in enumerate(views):
        h, w = v.height, v.width
        SetCamera(w, h, v.K)
        render(handle, v.world2cam)
        depth = getDepth(h, w)
        _, vweights, findices = getVMap(handle, h, w)
        rgb, valid = v.load_image()

        mask = (findices >= 0) & valid & (vweights.sum(axis=2) > 0)
        fidx = np.where(findices >= 0, findices, 0)
        uv = (VT[FT[fidx]] * vweights[:, :, :, None]).sum(axis=2)   # (h, w, 2)
        uv *= mask[:, :, None]
        depth *= mask

        prefix = str(output_folder / f"{i:05d}")
        sio.imsave(prefix + "_mask.png", (mask * 255).astype(np.uint8), check_contrast=False)
        sio.imsave(prefix + "_color.png", rgb * mask[:, :, None], check_contrast=False)
        np.savez_compressed(prefix + "_depth.npz", depth.astype(np.float32))
        np.savez_compressed(prefix + "_uv.npz", uv.astype(np.float32))
        np.savetxt(prefix + "_pose.txt", v.world2cam)
        np.savetxt(prefix + "_intrinsic.txt", v.K)

        colors.append(rgb)
        depths.append(depth)
        print(f"view {i + 1}/{len(views)} ({v.name}) {w}x{h} 覆蓋 {mask.mean():.1%}", flush=True)

    with open(output_folder / "views.txt", "w", encoding="utf-8") as fp:
        fp.write("# index name width height\n")
        for i, v in enumerate(views):
            fp.write(f"{i:05d} {v.name} {v.width} {v.height}\n")

    pairs = generate_pose_pairs_with_overlap(views, depths, min_overlap=min_overlap)
    n_pairs = np.array([len(p) - 1 for p in pairs])
    print(f"pose pairs：每個 view 平均 {n_pairs.mean():.1f} 個配對，{(n_pairs == 0).sum()} 個 view 沒有配對（只會和自己比較）")
    with open(output_folder / "pose_pair.pkl", "wb") as fp:
        pickle.dump(pairs, fp)

    # ------------------------------------------------------------------
    # 4. 初始貼圖：每個 texel 投影到各 view 取色後平均
    #    照片沒有深度，用網格渲染深度判斷可見性（只處理網格自身的遮擋）
    # ------------------------------------------------------------------
    print("generate textiles")
    tex_vweights, tex_findices = rasterizer.RasterizeTexture(VT, FT, tex_dim, tex_dim)
    points, normals, coords = rasterizer.GeneratePoints(V, F, VN, FN, tex_vweights, tex_findices)

    print("paint colors")
    point_colors = np.zeros((points.shape[0], 4), dtype=np.float32)
    for v, rgb, depth in zip(views, colors, depths):
        painter.ProjectPaint(points, normals, point_colors, rgb,
                             np.ascontiguousarray(depth * 1000.0, dtype=np.float32),   # ProjectPaint 預期毫米
                             np.ascontiguousarray(v.world2cam, dtype=np.float32),
                             np.ascontiguousarray(v.K, dtype=np.float32))
    unseen = point_colors[:, 3] == 0
    point_colors[unseen, 3] = 1   # 沒被任何 view 看到的 texel 設成黑色，避免 0/0
    print(f"{unseen.mean():.1%} 的 texel 沒有被任何 view 看到")

    texture = np.zeros((tex_dim, tex_dim, 3), dtype=np.uint8)
    painter.PaintToTexturemap(texture, point_colors, coords)
    sio.imsave(str(output_folder / "texture.png"), texture, check_contrast=False)

    # 帶 UV 的網格（原始座標），貼圖換成優化後的結果即可直接使用
    write_obj(output_folder / "model.obj", V_file, VT, F, FT, "texture", "texture.png")

    with open(output_folder / "preprocess_info.json", "w", encoding="utf-8") as fp:
        json.dump({"scene_folder": str(scene_folder), "model_file": str(model_file), "axis": axis,
                   "scale": scale, "target_depth": target_depth, "img_resize": img_resize,
                   "tex_dim": tex_dim, "min_coverage": min_coverage, "min_overlap": min_overlap, "num_views": len(views),
                   "note": "pose / depth 是在「座標軸轉換後、再乘上 scale」的座標系"}, fp,
                  ensure_ascii=False, indent=2)
    print(f"完成，用時 {time.time() - t0:.0f} 秒，輸出到 {output_folder}")


def main():
    import argparse
    from rich_argparse import RichHelpFormatter
    parser = argparse.ArgumentParser(formatter_class=RichHelpFormatter)
    parser.usage = __doc__
    parser.add_argument("scene_folder", type=Path)
    parser.add_argument("model_file", type=Path)
    parser.add_argument("output_folder", type=Path)
    parser.add_argument("--img_resize", type=int, default=640, help="Resize the input image's longer dimension to this size (default: 640)")
    parser.add_argument("--axis", default="none", choices=["auto"] + list(AXIS_TRANSFORMS), help="網格座標軸轉換（預設不轉換）")
    parser.add_argument("--tex_dim", type=int, default=1024, help="貼圖大小（預設 1024）")
    parser.add_argument("--target_depth", type=float, default=10.0, help="預處理內部計算時，把網格與相機一起等比例縮放，讓相機到網格的深度中位數等於此值，"
                             "以便做遮擋 / 可見性的深度測試；這只影響內部計算與中間檔（_depth.npz、_pose.txt），"
                             "不會改變最終輸出模型（model.obj）的尺寸與座標。\n"
                             "[red]簡單來說[/]，這個值越小，深度容許誤差越大；這個值越大，深度容許誤差越小。\n"
                             "單位是縮放後的場景單位（相當於原始程式碼假設的公尺），"
                             "程式中寫死的深度門檻（0.02～0.2）就是以這個單位計算（預設 10）")
    parser.add_argument("--min_coverage", type=float, default=0.02, help="網格覆蓋率低於此值的 view 會被略過（預設 0.02）")
    parser.add_argument("--min_overlap", type=float, default=0.3, help="view 配對所需的最小重疊比例（預設 0.3）")
    parser.add_argument("--max_views", type=int, default=0, help="最多使用幾個 view，0 = 全部（測試用）")
    args = parser.parse_args()

    if not args.scene_folder.exists():
        print(f"Scene folder \"{args.scene_folder}\" does not exist.")
        return

    if not args.scene_folder.is_dir():
        print(f"Scene folder \"{args.scene_folder}\" is not a directory.")
        return

    if not args.model_file.exists():
        print(f"Model file \"{args.model_file}\" does not exist.")
        return

    if not args.model_file.is_file():
        print(f"Model file \"{args.model_file}\" is not a file.")
        return

    if args.output_folder.exists() and not args.output_folder.is_dir():
        print(f"Output folder \"{args.output_folder}\" is not a directory.")
        return
    
    if not args.output_folder.exists():
        os.makedirs(args.output_folder)

    render_scan_LTBC(args.scene_folder, args.model_file, args.output_folder, args.img_resize,
                     args.axis, args.tex_dim, args.target_depth, args.min_coverage, args.max_views,
                     args.min_overlap)

if __name__ == "__main__":
    main()
