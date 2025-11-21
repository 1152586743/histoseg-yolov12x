#!/usr/bin/env python
"""
make_patches_histoseg_clam1024_from_raw.py

从 Histo-Seg 原始目录:
  /data/imaging_nas/Pathology/BenchmarkData/Tissues/Histo-Seg/Images
  /data/imaging_nas/Pathology/BenchmarkData/Tissues/Histo-Seg/Masks

直接做 3 件事：
1) 读取全部 38 张 WSI，按固定随机种子 26/6/6 划分 train/val/test
2) 对每张 WSI 做 1024x1024、stride=1024 的滑窗
3) 用 “CLAM 风格”的前景比例过滤：
   - 用 mask 的 RGB，非黑像素视为前景
   - 前景比例 < THRESHOLD (默认 5%) 的 patch 丢弃

输出：
  data/histoseg_clam1024/
    images/{train,val,test}/*.png
    masks/{train,val,test}/*.png
"""

from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# 原始数据根目录
RAW_ROOT = Path("/data/imaging_nas/Pathology/BenchmarkData/Tissues/Histo-Seg")
RAW_IMG_DIR = RAW_ROOT / "Images"
RAW_MASK_DIR = RAW_ROOT / "Masks"

# 输出数据根目录（新的 CLAM-style 数据集）
BASE = Path("/data/yhu10/Tissue/Hist-seg/yolo12x")
DST_ROOT = BASE / "data/histoseg_clam1024"

PATCH_SIZE = 1024
STRIDE     = 1024
FG_RATIO_THRESHOLD = 0.05  # 前景比例阈值 (5%)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def get_all_stems():
    """从 RAW_IMG_DIR 读取所有 jpg/png，返回按名字排序的 stem 列表"""
    img_paths = sorted(list(RAW_IMG_DIR.glob("*.jpg")) +
                       list(RAW_IMG_DIR.glob("*.png")) +
                       list(RAW_IMG_DIR.glob("*.jpeg")))
    stems = [p.stem for p in img_paths]
    return stems

def split_stems(stems, seed=42):
    """固定随机种子，把 38 个 WSI 划分成 26 / 6 / 6"""
    stems = np.array(sorted(stems))
    rng = np.random.RandomState(seed)
    rng.shuffle(stems)
    n_train, n_val = 26, 6
    train = stems[:n_train]
    val   = stems[n_train:n_train+n_val]
    test  = stems[n_train+n_val:]
    return {"train": train, "val": val, "test": test}

def cut_one_slide(stem: str, split: str, out_img_dir: Path, out_mask_dir: Path):
    """
    对单张 slide 做 1024x1024 patch 切割 + CLAM 风格前景过滤
    """

    # 原始图像 & mask 路径
    img_path = RAW_IMG_DIR / f"{stem}.jpg"
    if not img_path.exists():
        # 兜底：有可能是 .png/.jpeg
        for ext in (".png", ".jpeg"):
            alt = RAW_IMG_DIR / f"{stem}{ext}"
            if alt.exists():
                img_path = alt
                break
    if not img_path.exists():
        print(f"  [WARN] image not found for stem={stem}, skip.")
        return 0

    mask_path = RAW_MASK_DIR / f"{stem}.png"
    if not mask_path.exists():
        # 兜底：mask 也试一下其他后缀
        for ext in (".jpg", ".jpeg"):
            alt = RAW_MASK_DIR / f"{stem}{ext}"
            if alt.exists():
                mask_path = alt
                break
    if not mask_path.exists():
        print(f"  [WARN] mask not found for stem={stem}, skip.")
        return 0

    print(f"  [{split}] slide {stem}:")
    img  = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("RGB")

    w, h = img.size
    if mask.size != (w, h):
        print(f"    [WARN] size mismatch for {stem}, skip.")
        return 0

    img_arr  = np.array(img)
    mask_arr = np.array(mask)

    patch_count = 0

    # y: top->bottom, x: left->right
    for top in range(0, h - PATCH_SIZE + 1, STRIDE):
        for left in range(0, w - PATCH_SIZE + 1, STRIDE):
            bottom = top + PATCH_SIZE
            right  = left + PATCH_SIZE

            img_patch_arr  = img_arr[top:bottom, left:right]
            mask_patch_arr = mask_arr[top:bottom, left:right]

            # CLAM-style: 用 mask 判断前景比例
            # 定义前景：RGB 不全为 0 的像素
            fg_pixels = np.count_nonzero(mask_patch_arr.sum(axis=-1))
            fg_ratio = fg_pixels / float(PATCH_SIZE * PATCH_SIZE)

            if fg_ratio < FG_RATIO_THRESHOLD:
                # 类似 CLAM：组织太少就丢掉
                continue

            img_patch  = Image.fromarray(img_patch_arr)
            mask_patch = Image.fromarray(mask_patch_arr)

            patch_name = f"{stem}_x{left:05d}_y{top:05d}.png"
            img_patch.save(out_img_dir  / patch_name)
            mask_patch.save(out_mask_dir / patch_name)

            patch_count += 1

    print(f"    kept patches: {patch_count}")
    return patch_count

def main():
    print("RAW_IMG_DIR :", RAW_IMG_DIR)
    print("RAW_MASK_DIR:", RAW_MASK_DIR)
    print("DST_ROOT    :", DST_ROOT)
    print(f"PATCH_SIZE={PATCH_SIZE}, STRIDE={STRIDE}, FG_RATIO_THRESHOLD={FG_RATIO_THRESHOLD}")

    stems = get_all_stems()
    print(f"Found {len(stems)} raw slides:", stems)

    splits = split_stems(stems, seed=42)
    for split, arr in splits.items():
        print(f"{split}: {len(arr)} slides")

    total_patches = 0

    for split in ["train", "val", "test"]:
        split_stems = splits[split]
        out_img_dir  = DST_ROOT / "images" / split
        out_mask_dir = DST_ROOT / "masks"  / split
        ensure_dir(out_img_dir)
        ensure_dir(out_mask_dir)

        print(f"\n=== Split: {split} ===")
        split_patch_count = 0
        for stem in split_stems:
            n = cut_one_slide(stem, split, out_img_dir, out_mask_dir)
            split_patch_count += n

        print(f"Total patches in {split}: {split_patch_count}")
        total_patches += split_patch_count

    print(f"\nAll splits total patches (CLAM-style 1024): {total_patches}")
    print("Done. New dataset at:", DST_ROOT)

if __name__ == "__main__":
    main()
