from pathlib import Path
import numpy as np
from PIL import Image
from skimage.draw import polygon

Image.MAX_IMAGE_PIXELS = None

BASE = Path("/data/yhu10/Tissue/Hist-seg/yolo12x")

GT_DIR   = BASE / "data/histoseg_p1024/labels_id/val"
PRED_TXT = BASE / "runs/y12x_seg_histoseg_p1024_valpred_from_y12x_seg_histoseg_p1024_1119_2100/labels"

NUM_CLASSES = 12  # mask_id 0..11

def rasterize_yolo(txt_path: Path, h: int, w: int):
    mask = np.zeros((h, w), dtype=np.uint8)
    if not txt_path.exists():
        return mask

    with open(txt_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    for line in lines:
        parts = line.split()
        cls_yolo = int(parts[0])
        cls_id = cls_yolo + 1   # yolo 0..10 -> mask_id 1..11

        coords = np.array(list(map(float, parts[1:])), dtype=np.float32)
        xs = coords[0::2] * w
        ys = coords[1::2] * h

        rr, cc = polygon(ys, xs, (h, w))
        mask[rr, cc] = cls_id

    return mask

def dice_per_class(gt, pred, cid):
    gt_bin = (gt == cid)
    pred_bin = (pred == cid)
    inter = (gt_bin & pred_bin).sum()
    denom = gt_bin.sum() + pred_bin.sum()
    if denom == 0:
        return np.nan
    return 2.0 * inter / denom

def main():
    gt_paths = sorted(GT_DIR.glob("*.png"))

    dices_sum = np.zeros(NUM_CLASSES)
    counts = np.zeros(NUM_CLASSES)

    for gt_path in gt_paths:
        gt = np.array(Image.open(gt_path))
        h, w = gt.shape
        txt = PRED_TXT / (gt_path.stem + ".txt")
        pred = rasterize_yolo(txt, h, w)

        for cid in range(1, NUM_CLASSES):  # 忽略背景 0
            d = dice_per_class(gt, pred, cid)
            if not np.isnan(d):
                dices_sum[cid] += d
                counts[cid] += 1

    print("Per-class Dice (mask_id):")
    for cid in range(1, NUM_CLASSES):
        if counts[cid] > 0:
            print(f"  class {cid:2d}: {dices_sum[cid]/counts[cid]:.4f}")
        else:
            print(f"  class {cid:2d}: NA")

    # Micro Dice（除背景）
    gt_all = []
    pred_all = []
    for gt_path in gt_paths:
        gt = np.array(Image.open(gt_path))
        h, w = gt.shape
        txt = PRED_TXT / (gt_path.stem + ".txt")
        pred = rasterize_yolo(txt, h, w)
        gt_all.append(gt)
        pred_all.append(pred)

    gt_all = np.stack(gt_all)
    pred_all = np.stack(pred_all)

    fg_gt = gt_all > 0
    fg_pred = pred_all > 0
    inter = ((gt_all == pred_all) & fg_gt).sum()
    denom = fg_gt.sum() + fg_pred.sum()
    micro_dice = 2.0 * inter / denom
    print(f"\nMicro Dice (exclude background): {micro_dice:.4f}")

if __name__ == "__main__":
    main()
