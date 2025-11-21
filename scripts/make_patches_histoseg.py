# make_patches_histoseg.py
#
# 把 Histo-Seg 的长条 WSI + mask 切成 1024x1024 patch
# 输入：data/histoseg/images/{train,val,test}  和 对应 masks
# 输出：data/histoseg_p1024/images/{split}, masks/{split}

from pathlib import Path
from PIL import Image
import numpy as np

# 允许大图（去掉 DecompressionBombWarning 限制）
Image.MAX_IMAGE_PIXELS = None

BASE = Path("/data/yhu10/Tissue/Hist-seg/yolo12x")

SRC_ROOT = BASE / "data/histoseg"
DST_ROOT = BASE / "data/histoseg_p1024"

PATCH_SIZE = 1024   # patch 边长，可之后改成 640 / 896 等
STRIDE     = 1024   # 现在先不重叠，有需要可以改成 < PATCH_SIZE

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def cut_one_image(img_path: Path, mask_path: Path, out_img_dir: Path, out_mask_dir: Path):
    img  = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("RGB")  # 先保留颜色编码，之后再映射成 label

    w, h = img.size
    assert mask.size == (w, h), f"size mismatch: {img_path} vs {mask_path}"

    base_name = img_path.stem

    patch_count = 0

    # y 方向从上到下，x 方向从左到右滑窗
    for top in range(0, h - PATCH_SIZE + 1, STRIDE):
        for left in range(0, w - PATCH_SIZE + 1, STRIDE):
            box = (left, top, left + PATCH_SIZE, top + PATCH_SIZE)

            img_patch  = img.crop(box)
            mask_patch = mask.crop(box)

            # 如果整个 patch 完全是黑色 (0,0,0) 背景，就跳过
            mask_arr = np.array(mask_patch)
            if np.all(mask_arr == 0):
                continue

            patch_name = f"{base_name}_x{left:05d}_y{top:05d}.png"

            img_patch.save(out_img_dir / patch_name)
            mask_patch.save(out_mask_dir / patch_name)

            patch_count += 1

    return patch_count

def main():
    total_patches = 0

    for split in ["train", "val", "test"]:
        src_img_dir  = SRC_ROOT / "images" / split
        src_mask_dir = SRC_ROOT / "masks" / split

        out_img_dir  = DST_ROOT / "images" / split
        out_mask_dir = DST_ROOT / "masks" / split

        ensure_dir(out_img_dir)
        ensure_dir(out_mask_dir)

        img_files = sorted(src_img_dir.glob("*.jpg"))

        print(f"\n=== Split: {split} ===")
        print(f"Found {len(img_files)} WSI images")

        split_patches = 0
        for img_path in img_files:
            mask_path = src_mask_dir / (img_path.stem + ".png")
            if not mask_path.exists():
                print(f"WARNING: mask not found for {img_path.name}, skip")
                continue

            n = cut_one_image(img_path, mask_path, out_img_dir, out_mask_dir)
            print(f"{img_path.name}: {n} patches")
            split_patches += n

        print(f"Total patches in {split}: {split_patches}")
        total_patches += split_patches

    print(f"\nAll splits total patches: {total_patches}")

if __name__ == "__main__":
    main()

