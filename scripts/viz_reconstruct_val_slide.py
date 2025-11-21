# viz_reconstruct_val_slide.py
#
# 从 val 的 patch 预测结果 + 原始 WSI / GT mask
# 重新缝回整张 slide，并做 Pred vs GT 的左右对比。
#
# 依赖当前项目结构：
#   BASE = /data/yhu10/Tissue/Hist-seg/yolo12x
#
#   - 原始 val WSI:
#       data/histoseg/images/val/*.jpg
#       data/histoseg/masks/val/*.png
#
#   - 1024 patch（val）:
#       data/histoseg_p1024/images/val/*.png 或 *.jpg
#
#   - val 预测的 YOLO txt：
#       runs/y12x_seg_histoseg_p1024_valpred_from_y12x_seg_histoseg_p1024_1119_2100/labels/*.txt
#
# 运行：
#   conda activate yolo12
#   cd /data/yhu10/Tissue/Hist-seg/yolo12x
#   python scripts/viz_reconstruct_val_slide.py
#
# 输出：
#   runs/viz_val_wsi/
#       <slide>_pred_overlay.png
#       <slide>_gt_overlay.png
#       <slide>_pred_vs_gt.png

from pathlib import Path
import re

import numpy as np
from PIL import Image
from skimage.draw import polygon

# ---------------------------------------------------------
# 基本路径（从脚本所在位置自动推断，不再猜绝对路径）
# ---------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
BASE = THIS_DIR.parent

# val patch 图像位置
PATCH_VAL_IMG_DIR = BASE / "data/histoseg_p1024/images/val"

# 原始 WSI + GT mask（val）
WSI_IMG_VAL_DIR = BASE / "data/histoseg/images/val"
WSI_MASK_VAL_DIR = BASE / "data/histoseg/masks/val"

# 使用的预测 run 名字（如果以后你重新跑 predict 改名了，这里改一下即可）
RUN_VAL_NAME = "y12x_seg_histoseg_p1024_valpred_from_y12x_seg_histoseg_p1024_1119_2100"

# YOLO val 预测的 labels 目录（txt）
PRED_LABEL_DIR = BASE / "runs" / RUN_VAL_NAME / "labels"

# 输出图像保存目录
OUT_DIR = BASE / "runs" / "viz_val_wsi"


# ---------------------------------------------------------
# 颜色映射：mask_id -> RGB（来自论文 Table 1）
# ---------------------------------------------------------
ID2RGB = np.array([
    [0,   0,   0],      # 0 Background
    [224, 224, 224],    # 1 Keratin
    [112, 48,  160],    # 2 Epidermis
    [0,   156, 255],    # 3 Papillary dermis
    [0,   0,   128],    # 4 Reticular dermis
    [0,   255, 0],      # 5 Hypodermis
    [127, 96,  255],    # 6 Glands
    [96,  96,  96],     # 7 Follicles
    [255, 156, 0],      # 8 Inflammation
    [127, 255, 255],    # 9 BCC
    [255, 0,   255],    # 10 SCC
    [150, 150, 0],      # 11 IEC
], dtype=np.uint8)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_val_slides_from_patches():
    """从 val 的 patch 名字解析出有哪些 slide。"""
    if not PATCH_VAL_IMG_DIR.exists():
        raise FileNotFoundError(f"PATCH_VAL_IMG_DIR not found: {PATCH_VAL_IMG_DIR}")

    stems = [p.stem for p in PATCH_VAL_IMG_DIR.glob("*.*")]
    slide_ids = set()
    for s in stems:
        # 例子：MD22-04144(B1-4)_x00000_y02048
        if "_x" in s:
            slide_id, _ = s.rsplit("_x", 1)
            slide_ids.add(slide_id)
    slide_ids = sorted(slide_ids)
    return slide_ids


def parse_patch_xy(stem: str):
    """
    从 patch 文件名解析 x, y
    例：MD22-04144(B1-4)_x00000_y02048 -> (0, 2048)
    """
    if "_x" not in stem:
        raise ValueError(f"Invalid patch stem (no _x): {stem}")
    slide_id, rest = stem.rsplit("_x", 1)
    if "_y" not in rest:
        raise ValueError(f"Invalid patch stem (no _y): {stem}")
    x_str, y_str = rest.split("_y")
    return slide_id, int(x_str), int(y_str)


def rasterize_yolo_txt_to_mask(txt_path: Path, h: int, w: int):
    """
    把 YOLO segmentation txt 转成 2D mask (mask_id, 0–11)
    如果没有 txt（没有预测），返回全 0 背景。
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    if not txt_path.exists():
        return mask

    with txt_path.open("r") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    for line in lines:
        parts = line.split()
        if len(parts) < 6:
            continue
        cls_idx = int(float(parts[0]))
        mask_id = cls_idx + 1  # YOLO 0–10 -> mask_id 1–11

        coords = list(map(float, parts[1:]))
        xy = np.array(coords, dtype=np.float32).reshape(-1, 2)
        xs = xy[:, 0] * w
        ys = xy[:, 1] * h

        rr, cc = polygon(ys, xs, shape=(h, w))
        mask[rr, cc] = mask_id

    return mask


def colorize_mask(mask_id_img: np.ndarray):
    """mask_id (0–11) -> RGB 彩色图。"""
    return ID2RGB[mask_id_img]


def alpha_overlay(rgb_img: np.ndarray, color_mask: np.ndarray, alpha: float = 0.5):
    """把彩色 mask 叠加到 RGB 原图上（只在 mask>0 的区域叠加）。"""
    overlay = rgb_img.astype(np.float32).copy()
    fg = (np.any(color_mask != 0, axis=-1))

    overlay[fg] = (
        (1.0 - alpha) * overlay[fg] +
        alpha * color_mask[fg].astype(np.float32)
    )
    return overlay.astype(np.uint8)


def build_pred_mask_for_slide(slide_id: str, slide_h: int, slide_w: int):
    """根据所有属于该 slide 的 patch + YOLO txt，拼成整张预测 mask。"""
    print(f"  [Pred] building full mask for slide {slide_id} ...")
    full_mask = np.zeros((slide_h, slide_w), dtype=np.uint8)

    patch_files = sorted(PATCH_VAL_IMG_DIR.glob(f"{slide_id}_x*_y*.*"))
    if not patch_files:
        raise RuntimeError(f"No val patches found for slide {slide_id} in {PATCH_VAL_IMG_DIR}")

    # 用第一张 patch 确定 patch 尺寸
    img0 = Image.open(patch_files[0])
    pw, ph = img0.size

    for p in patch_files:
        stem = p.stem
        sid, x, y = parse_patch_xy(stem)
        assert sid == slide_id

        txt_name = stem + ".txt"
        txt_path = PRED_LABEL_DIR / txt_name

        patch_mask = rasterize_yolo_txt_to_mask(txt_path, ph, pw)
        full_mask[y:y+ph, x:x+pw] = patch_mask

    return full_mask


def build_gt_mask_for_slide(slide_id: str, slide_h: int, slide_w: int):
    """把原始 WSI GT mask（RGB）转成 mask_id（0–11）。"""
    mask_path = WSI_MASK_VAL_DIR / f"{slide_id}.png"
    if not mask_path.exists():
        raise FileNotFoundError(f"GT WSI mask not found: {mask_path}")

    print(f"  [GT] loading WSI mask: {mask_path}")
    mask_rgb = np.array(Image.open(mask_path).convert("RGB"))

    # 颜色到 id 的映射表
    color_to_id = {
        (0, 0, 0): 0,
        (224, 224, 224): 1,
        (112, 48, 160): 2,
        (0, 156, 255): 3,
        (0, 0, 128): 4,
        (0, 255, 0): 5,
        (127, 96, 255): 6,
        (96, 96, 96): 7,
        (255, 156, 0): 8,
        (127, 255, 255): 9,
        (255, 0, 255): 10,
        (150, 150, 0): 11,
    }

    gt_mask = np.zeros((slide_h, slide_w), dtype=np.uint8)
    flat = mask_rgb.reshape(-1, 3)

    # 对每种颜色分别赋值（像素数不算太大，可以这么做）
    for rgb, mid in color_to_id.items():
        rgb_arr = np.array(rgb, dtype=np.uint8)
        match = np.all(flat == rgb_arr, axis=1)
        gt_mask.reshape(-1)[match] = mid

    return gt_mask


def main():
    print("PATCH_VAL_IMG_DIR:", PATCH_VAL_IMG_DIR)
    print("PRED_LABEL_DIR   :", PRED_LABEL_DIR)
    print("WSI_IMG_VAL_DIR  :", WSI_IMG_VAL_DIR)
    print("WSI_MASK_VAL_DIR :", WSI_MASK_VAL_DIR)

    if not PRED_LABEL_DIR.exists():
        raise FileNotFoundError(f"PRED_LABEL_DIR not found: {PRED_LABEL_DIR}")

    ensure_dir(OUT_DIR)

    # 找出有哪些 slide（基于 patch 文件名）
    slide_ids = list_val_slides_from_patches()
    if not slide_ids:
        raise RuntimeError(f"No val slides found in {PATCH_VAL_IMG_DIR}")
    print("Val slides:", slide_ids)

    # 目前先用第一个 slide，有需要你可以手动改成其他 id
    slide_id = slide_ids[0]
    print(f"Using val slide: {slide_id}")

    # 载入 WSI 原图，确定尺寸
    wsi_img_path = WSI_IMG_VAL_DIR / f"{slide_id}.jpg"
    if not wsi_img_path.exists():
        raise FileNotFoundError(f"WSI image not found: {wsi_img_path}")

    wsi_img = Image.open(wsi_img_path).convert("RGB")
    wsi_w, wsi_h = wsi_img.size
    print(f"WSI size: {wsi_w}x{wsi_h}")

    # 构建预测 mask 和 GT mask（整张 slide）
    pred_mask = build_pred_mask_for_slide(slide_id, wsi_h, wsi_w)
    gt_mask = build_gt_mask_for_slide(slide_id, wsi_h, wsi_w)

    # 上色
    pred_color = colorize_mask(pred_mask)
    gt_color = colorize_mask(gt_mask)

    # 叠加到原图
    wsi_np = np.array(wsi_img)
    pred_overlay = alpha_overlay(wsi_np, pred_color, alpha=0.5)
    gt_overlay = alpha_overlay(wsi_np, gt_color, alpha=0.5)

    # 拼成左右对比图
    comb = np.concatenate([pred_overlay, gt_overlay], axis=1)

    # 保存
    out_pred = OUT_DIR / f"{slide_id}_pred_overlay.png"
    out_gt = OUT_DIR / f"{slide_id}_gt_overlay.png"
    out_comb = OUT_DIR / f"{slide_id}_pred_vs_gt.png"

    Image.fromarray(pred_overlay).save(out_pred)
    Image.fromarray(gt_overlay).save(out_gt)
    Image.fromarray(comb).save(out_comb)

    print("Saved:")
    print("  Pred overlay:", out_pred)
    print("  GT overlay  :", out_gt)
    print("  Side-by-side:", out_comb)


if __name__ == "__main__":
    main()
