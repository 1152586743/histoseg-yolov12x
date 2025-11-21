# color_to_labelid_histoseg.py
#
# 把 Histo-Seg 的彩色 mask patch 转成 单通道类别 ID (0-11)
# 输入:  data/histoseg_p1024/masks/{train,val,test}/*.png
# 输出:  data/histoseg_p1024/labels_id/{train,val,test}/*.png

from pathlib import Path
from PIL import Image
import numpy as np

Image.MAX_IMAGE_PIXELS = None  # 保险起见, 避免大图警告

BASE = Path("/data/yhu10/Tissue/Hist-seg/yolo12x")

SRC_ROOT = BASE / "data/histoseg_p1024/masks"
DST_ROOT = BASE / "data/histoseg_p1024/labels_id"

# Table 1 中的颜色映射: (R,G,B) -> class_id
COLOR_TO_ID = {
    (0, 0, 0): 0,          # Background
    (224, 224, 224): 1,    # Keratin
    (112, 48, 160): 2,     # Epidermis
    (0, 156, 255): 3,      # Papillary dermis
    (0, 0, 128): 4,        # Reticular dermis
    (0, 255, 0): 5,        # Hypodermis
    (127, 96, 255): 6,     # Glands
    (96, 96, 96): 7,       # Follicles
    (255, 156, 0): 8,      # Inflammation
    (127, 255, 255): 9,    # BCC
    (255, 0, 255): 10,     # SCC
    (150, 150, 0): 11,     # IEC
}

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def convert_one_mask(mask_path: Path, out_path: Path):
    rgb = Image.open(mask_path).convert("RGB")
    arr = np.array(rgb)
    h, w, _ = arr.shape

    label = np.zeros((h, w), dtype=np.uint8)

    # 为了效率一次性处理
    for (r, g, b), cls_id in COLOR_TO_ID.items():
        mask = (arr[:, :, 0] == r) & (arr[:, :, 1] == g) & (arr[:, :, 2] == b)
        if mask.any():
            label[mask] = cls_id

    # 简单检查有没有未知颜色（可选）
    unique_ids = np.unique(label)
    # 如果你想严一点，也可以在这里报警告

    out_img = Image.fromarray(label, mode="L")
    out_img.save(out_path)

def main():
    total = 0
    for split in ["train", "val", "test"]:
        src_dir = SRC_ROOT / split
        dst_dir = DST_ROOT / split
        ensure_dir(dst_dir)

        files = sorted(src_dir.glob("*.png"))
        print(f"\n=== Split: {split} ===")
        print(f"Found {len(files)} mask patches")

        for i, p in enumerate(files, 1):
            out_path = dst_dir / p.name
            convert_one_mask(p, out_path)
            if i % 200 == 0:
                print(f"  processed {i} / {len(files)}")

        print(f"Done split {split}")
        total += len(files)

    print(f"\nAll splits total masks converted: {total}")

if __name__ == "__main__":
    main()
