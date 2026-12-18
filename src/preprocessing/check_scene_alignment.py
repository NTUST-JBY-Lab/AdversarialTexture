"""
檢查 mvs-texturing Scene folder 的相機和網格是否對齊。

    python check_scene_alignment.py <scene_folder> <mesh_file> <output_folder>
        [--axis auto|none|yup_to_zup] [--num_views 8] [--views 00000 00010 ...]
        [--img_resize 1024] [--flip_faces]

做的事：
1. 讀取所有 .cam（內參、外參照 MVE 的定義換算）
2. 自動判斷網格要用哪種座標軸轉換（--axis auto）：把網格頂點投影到各相機，
   看哪一種轉換能讓最多頂點落在相機前方、影像範圍內
3. 用 CudaRender 從選定的相機渲染網格，把深度圖和輪廓疊到照片上，
   輸出 <name>_overlay.jpg 和總覽 summary.jpg

疊圖時：網格覆蓋區域依深度上色（近 = 暖色，遠 = 冷色），網格輪廓和深度不連續處畫成黃線。
若黃線和照片中的建物邊緣吻合，表示相機和網格對齊正確。
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import cv2
import trimesh

from mvs_scene import load_mvs_scene, transform_mesh_axes, choose_mesh_axis, AXIS_TRANSFORMS
from render_scan_util import SetMesh, SetCamera, render, getDepth


def load_mesh(mesh_file):
    mesh = trimesh.load_mesh(str(mesh_file), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    V = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    F = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    return V, F


def make_overlay(rgb, depth, valid):
    """rgb: (H,W,3) RGB uint8；depth: (H,W) float，0 = 沒有網格。回傳 BGR 疊圖。"""
    mask = depth > 0
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = bgr.copy()
    if mask.any():
        d = depth[mask]
        lo, hi = np.percentile(d, 2), np.percentile(d, 98)
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        color = cv2.applyColorMap(((1 - norm) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        out[mask] = (0.55 * bgr[mask] + 0.45 * color[mask]).astype(np.uint8)

        # 輪廓：網格邊界 + 相對深度跳躍超過 3% 的地方
        dz = np.maximum(np.abs(np.diff(depth, axis=0, append=depth[-1:])),
                        np.abs(np.diff(depth, axis=1, append=depth[:, -1:])))
        edge = (dz > 0.03 * np.maximum(depth, 1e-6)) & mask
        edge |= cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                                 np.ones((3, 3), np.uint8)) > 0
        out[edge] = (0, 255, 255)
    if not valid.all():
        out[~valid] = (out[~valid] * 0.3).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene_folder", type=Path)
    parser.add_argument("mesh_file", type=Path)
    parser.add_argument("output_folder", type=Path)
    parser.add_argument("--axis", default="auto", choices=["auto"] + list(AXIS_TRANSFORMS))
    parser.add_argument("--num_views", type=int, default=8, help="平均挑選幾個相機來疊圖")
    parser.add_argument("--views", nargs="*", help="指定相機名稱（例如 00000），會覆蓋 --num_views")
    parser.add_argument("--img_resize", type=int, default=1024, help="疊圖的影像較長邊大小")
    parser.add_argument("--flip_faces", action="store_true", help="反轉面的繞向（渲染器會剔除背面）")
    args = parser.parse_args()

    views = load_mvs_scene(args.scene_folder)
    if not views:
        sys.exit("找不到任何相機")
    V, F = load_mesh(args.mesh_file)
    if args.flip_faces:
        F = np.ascontiguousarray(F[:, ::-1])
    print(f"網格：{len(V)} 頂點、{len(F)} 面")

    if args.views:
        by_name = {v.name: v for v in views}
        missing = [n for n in args.views if n not in by_name]
        if missing:
            sys.exit(f"找不到相機：{missing}")
        selected = [by_name[n] for n in args.views]
    else:
        idx = np.linspace(0, len(views) - 1, min(args.num_views, len(views))).round().astype(int)
        selected = [views[i] for i in idx]

    # --- 座標軸轉換 ---
    axis = choose_mesh_axis(V, views) if args.axis == "auto" else args.axis
    V, _ = transform_mesh_axes(V, None, axis)

    centers = np.array([v.center for v in views])
    print(f"網格範圍：min={np.round(V.min(0), 2)} max={np.round(V.max(0), 2)}")
    print(f"相機中心範圍：min={np.round(centers.min(0), 2)} max={np.round(centers.max(0), 2)}")

    # --- 渲染與疊圖 ---
    args.output_folder.mkdir(parents=True, exist_ok=True)
    handle = SetMesh(V, F)
    tiles = []
    low_coverage = []
    for v in selected:
        rv = v.resized(args.img_resize)
        SetCamera(rv.width, rv.height, rv.K)
        render(handle, rv.world2cam)
        depth = getDepth(rv.height, rv.width)
        rgb, valid = rv.load_image()
        overlay = make_overlay(rgb, depth, valid)
        coverage = (depth > 0).mean()
        d = depth[depth > 0]
        drange = f"{d.min():.1f}~{d.max():.1f}" if d.size else "-"
        print(f"  {v.name}: 原始 {v.width}x{v.height} -> {rv.width}x{rv.height}，"
              f"網格覆蓋 {coverage:.1%}，深度 {drange}")
        if coverage < 0.01:
            low_coverage.append(v.name)
        cv2.putText(overlay, v.name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        out_file = args.output_folder / f"{v.name}_overlay.jpg"
        cv2.imencode(".jpg", overlay)[1].tofile(str(out_file))
        tiles.append(cv2.resize(overlay, (480, round(480 * rv.height / rv.width))))

    # 總覽圖
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    cols = 4
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    cv2.imencode(".jpg", np.vstack(rows))[1].tofile(str(args.output_folder / "summary.jpg"))
    print(f"疊圖已輸出到 {args.output_folder}")

    if low_coverage:
        print(f"警告：{low_coverage} 幾乎沒有渲染出網格。若頂點有投影到影像內，"
              f"可能是面的繞向相反（被當成背面剔除），試試 --flip_faces")


if __name__ == "__main__":
    main()
