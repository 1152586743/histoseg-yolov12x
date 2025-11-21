# labelsid_to_yolo_histoseg.py
#
# 把单通道的 label_id mask (0-11) 转成 YOLOv12x-seg 的 polygon txt
# 输入:  data/histoseg_p1024/labels_id/{split}/*.png
# 输出:  data/histoseg_p1024/labels_yolo/{split}/*.txt

from pathlib import Path
import numpy as np
from PIL import Image
from skimage import measure

Image.MAX_IMAGE_PIXELS = None  # 防止大图警告

BASE = Path("/data/yhu10/Tissue/Hist-seg/yolo12x")

SRC_ROOT = BASE / "data/histoseg_p1024/labels_id"
DST_ROOT = BASE / "data/histoseg_p1024/labels_yolo"

# mask 类别 ID -> YOLO 类别 ID 映射 (background=0 不用)
ID_MAP = {mask_id: mask_id - 1 for mask_id in range(1, 12)}  # 1..11 -> 0..10

MIN_POINTS = 30   # 一个 polygon 最少点数，太小的忽略，避免噪声

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def mask_to_yolo_polygons(label_arr: np.ndarray, mask_id: int):
    """给定某个 mask_id，返回多个 polygon，每个 polygon 是 (N,2) 的数组，列为 (x_norm,y_norm)"""
    h, w = label_arr.shape
    binary = (label_arr == mask_id)

    if not binary.any():
        return []

    # skimage.find_contours 期望 float 图，值在 [0,1]
    contours = measure.find_contours(binary.astype(float), level=0.5)

    polys = []
    for c in contours:
        # c: (N,2) -> (row, col)
        if c.shape[0] < MIN_POINTS:
            continue

        # row, col -> y, x 并归一化到 [0,1]
        ys = c[:, 0] / h
        xs = c[:, 1] / w

        poly = np.stack([xs, ys], axis=1)  # (N,2)  [x, y]
        polys.append(poly)

    return polys

def save_yolo_txt(txt_path: Path, polygons_dict):
    """polygons_dict: {yolo_id: [poly1, poly2, ...]}"""
    lines = []
    for yolo_id, polys in polygons_dict.items():
        for poly in polys:
            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
            line = f"{yolo_id} {coords}"
            lines.append(line)

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))

def convert_one_mask(mask_path: Path, out_txt: Path):
    label = np.array(Image.open(mask_path))
    h, w = label.shape

    polygons_dict = {}

    # 对每个前景类 1..11 生成 polygon
    for mask_id, yolo_id in ID_MAP.items():
        polys = mask_to_yolo_polygons(label, mask_id)
        if not polys:
            continue
        polygons_dict[yolo_id] = polys

    if not polygons_dict:
        # 整张图只有背景，写空文件或者直接跳过
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.touch()
        return

    save_yolo_txt(out_txt, polygons_dict)

def main():
    total = 0
    for split in ["train", "val", "test"]:
        src_dir = SRC_ROOT / split
        dst_dir = DST_ROOT / split
        ensure_dir(dst_dir)

        masks = sorted(src_dir.glob("*.png"))
        print(f"\n=== Split: {split} ===")
        print(f"Found {len(masks)} label_id masks")

        for i, m in enumerate(masks, 1):
            txt_name = m.stem + ".txt"
            out_txt = dst_dir / txt_name
            convert_one_mask(m, out_txt)

            if i % 200 == 0:
                print(f"  processed {i} / {len(masks)}")

        print(f"Done split {split}")
        total += len(masks)

    print(f"\nAll splits total label files: {total}")

if __name__ == "__main__":
    main()
