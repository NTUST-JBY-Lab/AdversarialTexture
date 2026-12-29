"""
    python pipeline_texturing.py <scene_folder> <mesh> <output_folder> [--axis yup_to_zup] [--tex_dim 2048]

完整流程：
1. render_scan_LTBC 預處理  -> <output_folder>/preprocessed/
2. optimize_texture 優化貼圖 -> <output_folder>/optimized/
3. 輸出 <output_folder>/comparison.jpg（每列：照片 | 初始貼圖 | 優化後貼圖）
   以及 <output_folder>/model_optimized.obj / .mtl（使用優化後的貼圖）
"""
import re
import time
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
from rich_argparse import RichHelpFormatter

from src.preprocessing.render_scan_LTBC import render_scan_LTBC, AXIS_TRANSFORMS
from src.textureoptim.optim import optimize_texture


def imread(path, flags=cv2.IMREAD_COLOR):
    # cv2.imread 不支援非 ASCII 路徑
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)


def make_comparison(preprocessed_dir: Path, optimized_texture: Path, output_file: Path, num_views: int = 3):
    """挑幾個 view，把初始 / 優化後的貼圖依 UV 貼回該 view，和照片並排比較。"""
    tex_init = imread(preprocessed_dir / "texture.png")
    tex_opt = imread(optimized_texture)

    indices = sorted(int(p.name[:5]) for p in preprocessed_dir.glob("*_color.png"))
    picks = [indices[i] for i in np.linspace(0, len(indices) - 1, num_views + 2).round().astype(int)[1:-1]]

    rows = []
    for i in picks:
        color = imread(preprocessed_dir / f"{i:05d}_color.png")
        mask = imread(preprocessed_dir / f"{i:05d}_mask.png", cv2.IMREAD_GRAYSCALE) > 0
        uv = np.load(preprocessed_dir / f"{i:05d}_uv.npz")["arr_0"]

        def sample(tex):
            map_x = (uv[..., 0] * (tex.shape[1] - 1)).astype(np.float32)
            map_y = ((1 - uv[..., 1]) * (tex.shape[0] - 1)).astype(np.float32)
            out = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR)
            out[~mask] = 0
            return out

        rows.append(np.hstack([color, sample(tex_init), sample(tex_opt)]))

    # 各 view 的影像大小可能不同，右側補黑邊對齊
    width = max(r.shape[1] for r in rows)
    image = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows])
    cv2.imencode(".jpg", image)[1].tofile(str(output_file))


def write_optimized_obj(preprocessed_dir: Path, optimized_texture: Path, output_folder: Path):
    """複製 preprocessed/model.obj，改成引用優化後貼圖的 model_optimized.mtl。"""
    obj_text = (preprocessed_dir / "model.obj").read_text(encoding="utf-8")
    obj_text = re.sub(r"^mtllib .*$", "mtllib model_optimized.mtl", obj_text, count=1, flags=re.M)
    (output_folder / "model_optimized.obj").write_text(obj_text, encoding="utf-8")

    mtl_text = (preprocessed_dir / "model.mtl").read_text(encoding="utf-8")
    texture_rel = optimized_texture.relative_to(output_folder).as_posix()
    mtl_text = re.sub(r"^map_Kd .*$", f"map_Kd {texture_rel}", mtl_text, flags=re.M)
    (output_folder / "model_optimized.mtl").write_text(mtl_text, encoding="utf-8")


def main():
    parser = ArgumentParser(usage=__doc__, formatter_class=RichHelpFormatter)
    parser.add_argument("scene_folder", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output_folder", type=Path)
    # 以下參數直接傳給 render_scan_LTBC
    parser.add_argument("--img_resize", type=int, default=640, help="影像長邊縮放到此大小（預設 640）")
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

    if not args.scene_folder.is_dir():
        parser.error(f'Scene folder "{args.scene_folder}" 不存在或不是資料夾')
    if not args.mesh.is_file():
        parser.error(f'Mesh "{args.mesh}" 不存在或不是檔案')
    if args.output_folder.exists() and not args.output_folder.is_dir():
        parser.error(f'Output folder "{args.output_folder}" 不是資料夾')

    output_folder = args.output_folder.resolve()
    preprocessed_dir = output_folder / "preprocessed"
    optimized_dir = output_folder / "optimized"
    output_folder.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== 1/3 預處理 ===", flush=True)
    render_scan_LTBC(args.scene_folder, args.mesh, preprocessed_dir, args.img_resize, args.axis,
                     args.tex_dim, args.target_depth, args.min_coverage, args.max_views, args.min_overlap)

    print("=== 2/3 優化貼圖 ===", flush=True)
    optimize_texture(str(preprocessed_dir), str(optimized_dir))
    # optimize_texture 最後一步會存成 <input_dir 的資料夾名稱>.png
    optimized_texture = optimized_dir / f"{preprocessed_dir.name}.png"

    print("=== 3/3 輸出比較圖與網格 ===", flush=True)
    make_comparison(preprocessed_dir, optimized_texture, output_folder / "comparison.jpg")
    write_optimized_obj(preprocessed_dir, optimized_texture, output_folder)

    print(f"全部完成，用時 {time.time() - t0:.0f} 秒，輸出到 {output_folder}")


if __name__ == "__main__":
    main()
