# Histo-Seg — YOLOv12x Tissue Segmentation & Classification Pipeline

Author: Yian 
Date: 2025-11-19  
Project root: `/data/yhu10/Tissue/Hist-seg/yolo12x`

---

## 1. Dataset

**Original WSI dataset (Histo-Seg):**  
- Root: `/data/imaging_nas/Pathology/BenchmarkData/Tissues/Histo-Seg`  
- Subfolders:
  - `Images/` — 38 whole-slide–like JPEGs (e.g. `MD22-04144(B1-1).jpg`)  
  - `Masks/`  — corresponding RGB PNG masks (e.g. `MD22-04144(B1-1).png`)  

**Class definition (Table 1 in paper):** mask RGB colors are mapped to integer `mask_id`:

| mask_id | Class name                 | Abbrev | RGB          |
|--------:|---------------------------|--------|--------------|
| 0       | Background                | BKG    | 0,0,0        |
| 1       | Keratin                   | KER    | 224,224,224  |
| 2       | Epidermis                 | EPI    | 112,48,160   |
| 3       | Papillary dermis          | PAP    | 0,156,255    |
| 4       | Reticular dermis          | RET    | 0,0,128      |
| 5       | Hypodermis                | HYP    | 0,255,0      |
| 6       | Glands                    | GLD    | 127,96,255   |
| 7       | Follicles                 | FOL    | 96,96,96     |
| 8       | Inflammation              | INF    | 255,156,0    |
| 9       | Basal Cell Carcinoma      | BCC    | 127,255,255  |
| 10      | Squamous Cell Carcinoma   | SCC    | 255,0,255    |
| 11      | Intraepidermal Carcinoma  | IEC    | 150,150,0    |

---

## 2. Project layout (YOLOv12x)

Project root on EOS:

```text
/data/yhu10/Tissue/Hist-seg/yolo12x
├── data
│   ├── histoseg              # WSI split + masks (symlinks)
│   └── histoseg_p1024        # 1024×1024 patch dataset
│       ├── images/{train,val,test}
│       ├── masks/{train,val,test}
│       ├── labels_id/{train,val,test}   # integer labels 0–11
│       └── labels_yolo/{train,val,test} # YOLO polygon txt
├── runs                      # YOLO training & prediction outputs
├── scripts                   # all custom scripts
└── data/histoseg_p1024.yaml  # dataset YAML for Ultralytics
```

Environment:
- Conda env: `yolo12`
- Ultralytics: `ultralytics==8.3.223`
- GPU: NVIDIA H100 80GB (CUDA)

Pretrained weights used to initialize model:
- `/data/yhu10/puma_reproduce/4_model_test/yolo12/weights/yolov12x-seg.pt`  
  (PUMA melanoma tissue model, 6-class segmentation).

---

## 3. Step-by-step Pipeline

### Step 0 — Link original WSIs into working dir

No data copy; only symlinks to save space.

```bash
cd /data/yhu10/Tissue/Hist-seg/yolo12x

# Symlink original dataset
ln -s /data/imaging_nas/Pathology/BenchmarkData/Tissues/Histo-Seg data/histoseg_raw
```

(We later created our own split in `data/histoseg` / `data/histoseg_p1024`.)

---

### Step 1 — Train/Val/Test split at WSI level

Script used (inline Python in terminal, then later refactored):  
- **Goal**: 26 train, 6 val, 6 test WSIs, deterministic shuffle with seed=42.  
- Creates symlinks for images and masks:

Output structure:

```text
data/histoseg/
  images/{train,val,test}/*.jpg
  masks/{train,val,test}/*.png
```

Total counts (WSI level):
- Train: 26
- Val: 6
- Test: 6

---

### Step 2 — Make 1024×1024 patches from WSIs

Script: `scripts/make_patches_histoseg.py`  

- For each WSI in `data/histoseg/images/{split}`, slide a 1024×1024 window over the WSI (no overlap or with fixed stride; current version uses stride 1024).  
- Generate matching mask patches.
- Patch filenames encode original WSI and top-left coordinate, e.g.:  
  `MD22-04155(A1-4)_x00000_y01024.png`

Output root: `data/histoseg_p1024/`

```text
data/histoseg_p1024/
  images/{train,val,test}/*.jpg
  masks/{train,val,test}/*.png
```

Patch counts (from script log):
- Train: 1306
- Val: 300
- Test: 282
- All splits total patches: **1888**

Example log snippet:

```text
=== Split: train ===
Found 26 WSI images
...
Total patches in train: 1306
```

---

### Step 3 — Convert RGB color masks → integer label IDs

Script: `scripts/color_to_labelid_histoseg.py`  

- Input: `data/histoseg_p1024/masks/{split}/*.png` (RGB).  
- For each pixel, map RGB to `mask_id` 0–11 using Table 1.  
- Output: single-channel PNG with value ∈ {0,…,11}.

Output directories:

```text
data/histoseg_p1024/labels_id/{train,val,test}/*.png
```

Example check:

```bash
python - << 'PY'
from pathlib import Path
import numpy as np
from PIL import Image

p = sorted(Path("data/histoseg_p1024/labels_id/train").glob("*.png"))[0]
arr = np.array(Image.open(p))
print("shape:", arr.shape, "unique:", np.unique(arr))
PY
```

Script log (summary):

```text
=== Split: train ===
Found 1306 mask patches
...
All splits total masks converted: 1888
```

---

### Step 4 — Convert label_id masks → YOLO polygon txt

Script: `scripts/labelsid_to_yolo_histoseg.py`  

- For each `labels_id` mask:
  1. For each class id 1–11, find connected components.  
  2. Extract polygon contours for each component.  
  3. Normalize coordinates to YOLO format `[class_id x1 y1 x2 y2 ...]` in **relative (0–1)** coordinates.  
  4. Write one line per instance into txt file.

- YOLO class index = `mask_id - 1`  
  - `mask_id 1 (keratin)` → YOLO class 0  
  - …  
  - `mask_id 11 (IEC)` → YOLO class 10

Output directories:

```text
data/histoseg_p1024/labels_yolo/{train,val,test}/*.txt
```

Example txt:

```text
0 0.389160 0.000870 0.389160 0.019553 0.389684 0.024441 ...
```

Script log:

```text
=== Split: train ===
Found 1306 label_id masks
...
All splits total label files: 1888
```

---

### Step 5 — Prepare dataset YAML for Ultralytics

File: `data/histoseg_p1024.yaml`

```yaml
path: /data/yhu10/Tissue/Hist-seg/yolo12x/data/histoseg_p1024

train: images/train
val: images/val
test: images/test

names:
  0: keratin
  1: epidermis
  2: papillary_dermis
  3: reticular_dermis
  4: hypodermis
  5: glands
  6: follicles
  7: inflammation
  8: basal_cell_carcinoma
  9: squamous_cell_carcinoma
  10: intraepidermal_carcinoma
```

Additionally, we created a symlink so Ultralytics can find labels in the expected `labels/` directory:

```bash
cd /data/yhu10/Tissue/Hist-seg/yolo12x/data/histoseg_p1024
ln -s labels_yolo labels
```

---

### Step 6 — Train YOLOv12x-seg on Histo-Seg patches

Script: `scripts/train_y12x_histoseg.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

MODEL_INIT="/data/yhu10/puma_reproduce/4_model_test/yolo12/weights/yolov12x-seg.pt"
DATA_YAML="/data/yhu10/Tissue/Hist-seg/yolo12x/data/histoseg_p1024.yaml"
PROJECT="/data/yhu10/Tissue/Hist-seg/yolo12x/runs"
RUN_NAME="y12x_seg_histoseg_p1024_$(date +%m%d_%H%M)"

yolo train   model="$MODEL_INIT"   data="$DATA_YAML"   epochs=100   imgsz=1024   batch=6   workers=8   device=0   project="$PROJECT"   name="$RUN_NAME"   amp=False   seed=42   patience=20
```

Final successful run used:
- Run dir:  
  `/data/yhu10/Tissue/Hist-seg/yolo12x/runs/y12x_seg_histoseg_p1024_1119_2100`
- Training summary (from Ultralytics log, last epoch):

```text
Epoch 100/100
  box_loss  ≈ 1.60
  seg_loss  ≈ 3.15
  cls_loss  ≈ 1.90
  dfl_loss  ≈ 1.53
  Instances per batch ≈ 161
```

Ultralytics validation on val set (same run, YOLO metrics):

```text
all (300 images, 6972 instances)
  Box(P/R/mAP50/mAP50-95)  ≈ 0.314 / 0.23 / 0.187 / 0.11
  Mask(P/R/mAP50/mAP50-95) ≈ 0.127 / 0.091 / 0.052 / 0.0188

Per-class (mask AP, YOLO style):
  keratin:        decent AP
  other classes:  generally low AP due to data scarcity and imbalance
```

Best weights:
- `runs/y12x_seg_histoseg_p1024_1119_2100/weights/best.pt`  
- `runs/.../weights/last.pt`

---

### Step 7 — Validation prediction (val patches)

Command used:

```bash
RUN=/data/yhu10/Tissue/Hist-seg/yolo12x/runs/y12x_seg_histoseg_p1024_1119_2100

yolo predict   model="$RUN/weights/best.pt"   source=data/histoseg_p1024/images/val   save_txt   save   conf=0.15   iou=0.6   max_det=1000   project=runs   name="y12x_seg_histoseg_p1024_valpred_from_$(basename "$RUN")"
```

Output directory:

```text
runs/y12x_seg_histoseg_p1024_valpred_from_y12x_seg_histoseg_p1024_1119_2100/
  ├── labels/*.txt   # YOLO polygons
  └── predict/*.jpg  # overlay visualization (boxes + masks)
```

Each overlay图：
- 底图 = 原始 1024×1024 patch；  
- 蓝/绿框 + 文本 = YOLO 预测的实例，格式 `class_name score` (例如 `keratin 0.44`)。

---

### Step 8 — Dice evaluation (pixel-level, GT vs prediction)

Script: `scripts/eval_histoseg_y12x.py`

Main idea:

1. For each val patch:
   - Load GT `label_id` mask:  
     `data/histoseg_p1024/labels_id/val/*.png`  
   - Load corresponding YOLO txt from prediction run:  
     `runs/y12x_seg_histoseg_p1024_valpred_from_y12x_seg_histoseg_p1024_1119_2100/labels/*.txt`
2. Rasterize YOLO polygons back to a mask:
   - Use `skimage.draw.polygon` to fill each predicted polygon.
   - YOLO class `c` → `mask_id = c + 1`.
3. Compute per-class Dice:
   \\( Dice_c = \frac{2 |P_c ∩ G_c|}{|P_c| + |G_c|} \\) for mask_id `c`.  
   - Background (0) is ignored.
4. Also compute overall Micro Dice over foreground pixels (exclude background).

Command:

```bash
cd /data/yhu10/Tissue/Hist-seg/yolo12x
python scripts/eval_histoseg_y12x.py
```

Observed per-class Dice (mask_id → class):

```text
mask_id 1 (Keratin):        Dice ≈ 0.3150
mask_id 2 (Epidermis):      Dice ≈ 0.0405
mask_id 3 (Papillary d.):   Dice ≈ 0.1033
mask_id 4 (Reticular d.):   Dice ≈ 0.0326
mask_id 5 (Hypodermis):     Dice ≈ 0.0000
mask_id 6 (Glands):         Dice ≈ 0.0555
mask_id 7 (Follicles):      Dice ≈ 0.0311
mask_id 8 (Inflammation):   Dice ≈ 0.0000
mask_id 9 (BCC):            Dice ≈ 0.0146
mask_id 10 (SCC):           Dice ≈ 0.0178
mask_id 11 (IEC):           Dice ≈ 0.0000
```

(脚本中还会打印一个 Micro Dice（除背景），可在重新运行脚本时记录具体数值.)

Interpretation:
- Keratin has the best Dice (~0.32), followed by papillary dermis (~0.10).  
- Most other classes have low Dice, reflecting severe class imbalance (very few instances for some classes) and the difficulty of fine-grained 11-class segmentation on a small dataset.

---

## 9. Key artifacts to keep

- **Config & scripts**
  - Dataset YAML:  
    - `data/histoseg_p1024.yaml`
  - Patch generation:  
    - `scripts/make_patches_histoseg.py`
  - Color → label_id conversion:  
    - `scripts/color_to_labelid_histoseg.py`
  - label_id → YOLO polygons:  
    - `scripts/labelsid_to_yolo_histoseg.py`
  - Training script:  
    - `scripts/train_y12x_histoseg.sh`
  - Dice evaluation:  
    - `scripts/eval_histoseg_y12x.py`

- **Trained model**
  - Best weights:  
    - `runs/y12x_seg_histoseg_p1024_1119_2100/weights/best.pt`

- **Predictions**
  - Validation polygons & overlay images:  
    - `runs/y12x_seg_histoseg_p1024_valpred_from_y12x_seg_histoseg_p1024_1119_2100/labels/`
    - `runs/.../predict/`

- **Data (patch level)**
  - 1024×1024 images:  
    - `data/histoseg_p1024/images/{train,val,test}`
  - label_id masks 0–11:  
    - `data/histoseg_p1024/labels_id/{train,val,test}`
  - YOLO polygon labels:  
    - `data/histoseg_p1024/labels_yolo/{train,val,test}`

---

## 10. One-sentence summary

> Fine-tuned **YOLOv12x-seg** on 1024×1024 Histo-Seg patches (11-class tissue + carcinoma segmentation) using PUMA weights as initialization, achieved moderate performance on **keratin** and low Dice for other classes under strong class imbalance, with a complete, reproducible pipeline from WSIs → patches → polygons → training → pixel-level Dice evaluation.
