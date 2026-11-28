"""
Save the U-Net's prediction for every image as a PNG in outputs/figures/U-net/.

Each overlay shows the photo with the expert mask outlined in white and the
U-Net's predicted outline in red, plus the IoU in the corner:
    outputs/figures/U-net/ISIC_xxxxxxx_unet.png
With --save_masks, the raw black/white predicted masks also go to:
    outputs/figures/U-net/masks/ISIC_xxxxxxx_unet_mask.png

By default only the test split is saved (images the U-Net never trained on).
Use --split all to save every image, but the train/val images were seen during
training, so their outlines will look better than the model really is.

Usage (from src/):
    python save_unet_outputs.py --csv ../data/raw/HAM10000_metadata.csv \
        --img_dir ../data/processed/all_images \
        --mask_dir ../data/raw/masks/HAM10000_segmentations_lesion_tschandl
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader

from segment import SegDataset, split, MEAN, STD


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--img_dir", required=True)
    p.add_argument("--mask_dir", required=True)
    p.add_argument("--ckpt", default="../outputs/models/unet_resnet50.pt")
    p.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    p.add_argument("--out_dir", default="../outputs/figures/U-net")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--save_masks", action="store_true", help="also save raw predicted masks")
    p.add_argument("--workers", type=int, default=0)
    return p.parse_args()


def outline(img, mask, color):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, 2)


@torch.no_grad()
def main():
    a = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = pd.read_csv(a.csv)
    tr, va, te = split(df)  # same seed (42) as segment.py -> same split
    eval_df = {"test": te, "val": va, "train": tr, "all": df}[a.split].reset_index(drop=True)
    print(f"Saving {len(eval_df)} images ({a.split}) to {a.out_dir}")

    model = smp.Unet("resnet50", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model = model.to(device).eval()

    os.makedirs(a.out_dir, exist_ok=True)
    if a.save_masks:
        os.makedirs(os.path.join(a.out_dir, "masks"), exist_ok=True)

    dl = DataLoader(SegDataset(eval_df, a.img_dir, a.mask_dir, train=False),
                    batch_size=16, shuffle=False, num_workers=a.workers)
    i = 0
    for x, y in dl:
        pred = (model(x.to(device)).sigmoid() > a.threshold).cpu().numpy()[:, 0]
        imgs = (x * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
        gts = y.numpy()[:, 0] > 0.5
        for k in range(len(x)):
            iid = eval_df.iloc[i]["image_id"]
            p, g = pred[k], gts[k]
            union = (p | g).sum()
            iou = (p & g).sum() / union if union > 0 else 1.0

            img = np.ascontiguousarray((imgs[k] * 255).astype(np.uint8))
            outline(img, g, (255, 255, 255))   # expert mask: white
            outline(img, p, (255, 0, 0))       # U-Net prediction: red
            cv2.putText(img, f"IoU {iou:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, f"IoU {iou:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            Image.fromarray(img).save(os.path.join(a.out_dir, f"{iid}_unet.png"))

            if a.save_masks:
                Image.fromarray((p * 255).astype(np.uint8)).save(
                    os.path.join(a.out_dir, "masks", f"{iid}_unet_mask.png"))
            i += 1
        print(f"  {i}/{len(eval_df)}", end="\r")
    print(f"\nDone: {i} overlays saved in {a.out_dir}")


if __name__ == "__main__":
    main()
