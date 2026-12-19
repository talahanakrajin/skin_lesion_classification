# skin_lesion_classification

Concept explanations vs. pixel explanations for a skin lesion classifier.

A RegNet-Y 3.2GF is fine-tuned on dermoscopic images (HAM10000, 7 classes). TCAV concept activation
vectors are learned for the five ISIC 2018 dermoscopic attributes (pigment network, negative network,
streaks, milia-like cysts, globules) and turned into 14×14 concept maps. These are compared with
pixel-attribution maps (Grad-CAM, Integrated Gradients, Occlusion, KernelSHAP) on:

- **grounding:** do the maps land on the expert attribute masks of ISIC 2018 Task 2?
- **agreement:** do concept maps and pixel maps point at the same parts of the lesion, and is agreement
  higher for correct predictions?

All evaluation is **5-fold cross-validation**, stratified by diagnosis and grouped by `lesion_id`, so
images of one lesion never appear in both training and validation. Every map is computed out-of-fold:
each image is explained by the fold model that never saw it.

---

## 1. Setup

Tested on Windows with Python 3.11 and an NVIDIA GPU (CUDA 12.8). Training also runs on CPU, but very slowly.

```powershell
cd C:\Users\<you>\Projects\skin_lesion
python -m venv ham_env
.\ham_env\Scripts\Activate.ps1

pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install grad-cam==1.5.7 captum==0.9.0 scikit-learn==1.9.1 pandas==3.0.6 numpy==2.4.6 `
            scipy==1.17.1 opencv-python==5.0.0.93 matplotlib==3.11.2 pillow==12.3.0 tqdm==4.70.1
```

Check the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. Data

None of the data is in git (see `.gitignore`). Download it and arrange it like this:

```
data/
├── raw/
│   ├── HAM10000_metadata.csv
│   └── masks/HAM10000_segmentations_lesion_tschandl/   # ISIC_xxxxxxx_segmentation.png
├── processed/
│   └── all_images/                                      # all 10,015 HAM10000 .jpg in one folder
├── ISIC2018_Task1-2_Training_Input/                     # 2,594 ISIC 2018 images
├── ISIC2018_Task1_Training_GroundTruth/                 # lesion masks  (<id>_segmentation.png)
└── ISIC2018_Task2_Training_GroundTruth_v3/              # attribute masks (<id>_attribute_<name>.png)
```

| Data | Used for | Source |
|---|---|---|
| HAM10000 images + `HAM10000_metadata.csv` | Training, agreement | Harvard Dataverse, doi:10.7910/DVN/DBW86T (or Kaggle "Skin Cancer MNIST: HAM10000") |
| HAM10000 lesion segmentations | Restricting agreement to lesion cells | Same Dataverse record |
| ISIC 2018 Task 1 & 2 input, Task 1 and Task 2 ground truth | Training CAVs, grounding | https://challenge.isic-archive.com/data/#2018 |

HAM10000 ships as two image folders (`HAM10000_images_part_1` and `_part_2`). Copy both into
`data/processed/all_images/`.

`data.ipynb` only explores the metadata and makes a single train/val/test split in `data/splits/`.
The cross-validation pipeline below does **not** use those splits.

## 3. Running the research

Run every script **from `src/`**: their default paths are relative to it (`../data/...`, `../outputs/...`).

```powershell
cd src
```

**Step 1: Train RegNet-Y 3.2GF (5 folds, 15 epochs each).**

```powershell
python regnet_train.py --csv ../data/raw/HAM10000_metadata.csv --img_dir ../data/processed/all_images
# quick test: add --only_fold 0 --epochs 1
```

The script writes its outputs to the current folder. Move them where the later scripts expect them:

```powershell
mkdir ../outputs/models, ../outputs/results -Force
move regnet_y_3_2gf_ham10000_fold*.pt ../outputs/models/
move regnet_y_3_2gf_ham10000_cv_results.csv, regnet_y_3_2gf_ham10000_oof_predictions.csv ../outputs/results/
```

**Step 2: TCAV at `trunk_output.block3` (14×14 grid), for every fold, run twice:**

- `--holdout 0`: CAVs trained on all Task 2 images → `..._cell_matched`. These are the TCAV findings
  reported in the paper table.
- default (`--holdout 0.5`): half of Task 2 is never used for CAV training → `..._cell_matched_heldout`.
  These CAVs give the concept maps whose grounding is measured on unseen images.

```powershell
foreach ($f in 0..4) {
    python tcav.py --fold $f --holdout 0
    python tcav.py --fold $f
}
# quick test: python tcav.py --fold 0 --n_runs 10
```

Results go to `outputs/tcav/regnet_y_3_2gf_ham10000_fold<k>_trunk_output.block3_<tag>/`.
Activations are cached in `outputs/tcav/cache/`, so reruns are fast.

**Step 3: Combine TCAV across folds** (folds are treated as 5 replicates; Stouffer + Bonferroni):

```powershell
python tcav_combine.py --pooling cell_matched
python tcav_combine.py                               # cell_matched_heldout (default)
```

→ `outputs/tcav/regnet_y_3_2gf_ham10000_trunk_output.block3_<tag>_combined.csv`

**Step 4: Concept maps (+ Grad-CAM at the same layer)** → `outputs/concept_maps_heldout/` (default):

```powershell
foreach ($f in 0..4) { python concept_maps.py --fold $f }
# full-data CAVs instead: add --pooling cell_matched   (-> outputs/concept_maps/)
```

**Step 5: Pixel-attribution maps** on a fixed, seeded subset (50 held-out HAM10000 images per class,
75 Task 2 images per concept) → `outputs/pixel_maps/`. Methods are merged into the same file, so they
can be run in separate calls.

```powershell
foreach ($f in 0..4) {
    python pixel_maps.py --fold $f                                # gradcam, ig, occlusion
    python pixel_maps.py --fold $f --methods kernelshap --sets ham
}
# quick test: python pixel_maps.py --fold 0 --max_per_class 3 --task2_per_concept 3
```

The perturbation methods (occlusion, KernelSHAP) are the slow part of the whole pipeline.

**Step 6–7: Grounding and agreement** (grounding: matched AUROC on the Task 2 attribute masks;
agreement: Spearman and top-k overlap on HAM10000, correct vs. incorrect predictions):

```powershell
python agreement.py                                  # held-out CAVs -> outputs/agreement_heldout/
python agreement.py --pooling cell_matched           # full-data CAVs -> outputs/agreement/
```

**Extra: grounding split by predicted class** (checks that pixel methods aren't treated unfairly
because they explain the predicted class):

```powershell
python grounding_by_class.py                         # -> outputs/agreement_heldout/grounding_by_class.csv
```

## 4. Outputs

| Folder | Contents |
|---|---|
| `outputs/models/` | Fold checkpoints (`regnet_y_3_2gf_ham10000_fold<k>.pt`) |
| `outputs/results/` | CV metrics and out-of-fold predictions |
| `outputs/tcav/` | CAVs, TCAV scores, push checks, combined tables, Task 2 split |
| `outputs/concept_maps[_heldout]/` | 14×14 concept maps per fold (`.npz`) |
| `outputs/pixel_maps/` | 14×14 pixel-attribution maps per fold (`.npz`) |
| `outputs/agreement[_heldout]/` | Grounding and agreement tables |
| `outputs/figures/concept_maps[_heldout]/`, `outputs/figures/pixel_maps/` | Example figures |
| `paper/` | Overleaf source of the paper |

## 5. Notes

- **Seeds:** training uses `--seed 42`, which fixes the folds. The Task 2 held-out split uses
  `--split_seed 0` and is the same for every fold.
- **Windows:** `regnet_train.py` uses 4 DataLoader workers; the other scripts default to `--workers 0`.
  If workers crash, add `--workers 0`.
- **Layer:** `tcav.py` refuses RegNet's last block. After it there is only pooling and a linear layer,
  so every TCAV score collapses to exactly 0 or 1.
- **Not used:** DeepLIFT / DeepSHAP. RegNet-Y's squeeze-and-excitation blocks multiply two branches,
  which their rules don't handle correctly.
