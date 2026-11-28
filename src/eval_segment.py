"""
Re-evaluate the trained U-Net (unet_resnet50.pt) without retraining.

Rebuilds the exact same train/val/test split as segment.py (same CSV, same seed),
scores every test image, and saves:
  - outputs/results/unet_resnet50_seg_<split>.csv   one row per image (IoU, Dice, areas)
  - outputs/figures/seg_examples_<split>.png        best / median / worst predictions

Usage (from src/):
    python eval_segment.py --csv ../data/raw/HAM10000_metadata.csv \
        --img_dir ../data/processed/all_images \
        --mask_dir ../data/raw/masks/HAM10000_segmentations_lesion_tschandl
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from segment import SegDataset, split, MEAN, STD


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--img_dir", required=True)
    p.add_argument("--mask_dir", required=True)
    p.add_argument("--ckpt", default="../outputs/models/unet_resnet50.pt")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--results_dir", default="../outputs/results")
    p.add_argument("--fig_dir", default="../outputs/figures")
    return p.parse_args()


@torch.no_grad()
def score(model, ds, df, device, thr, workers):
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=workers)
    rows, i = [], 0
    for x, y in dl:
        p = (model(x.to(device)).sigmoid() > thr).float().cpu()
        inter = (p * y).sum((1, 2, 3))
        union = ((p + y) > 0).sum((1, 2, 3))
        psum, ysum = p.sum((1, 2, 3)), y.sum((1, 2, 3))
        for k in range(len(x)):
            r = df.iloc[i]
            u, s = union[k].item(), (psum[k] + ysum[k]).item()
            rows.append({
                "image_id": r["image_id"],
                "dx": r["dx"],
                "iou": inter[k].item() / u if u > 0 else 1.0,
                "dice": 2 * inter[k].item() / s if s > 0 else 1.0,
                "gt_area_frac": ysum[k].item() / y[k].numel(),
                "pred_area_frac": psum[k].item() / p[k].numel(),
            })
            i += 1
    return pd.DataFrame(rows)


@torch.no_grad()
def example_grid(model, ds, res, device, thr, out_path):
    """3 best, 3 median, 3 worst images. White = ground-truth mask, red = U-Net prediction."""
    order = res.sort_values("iou").reset_index()
    n = len(order)
    picks = list(order.tail(3).index[::-1]) + list(range(n // 2 - 1, n // 2 + 2)) + list(order.head(3).index)
    labels = ["best"] * 3 + ["median"] * 3 + ["worst"] * 3
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for ax, j, lab in zip(axes.flat, picks, labels):
        row = order.iloc[j]
        x, y = ds[int(row["index"])]
        p = (model(x[None].to(device)).sigmoid() > thr).float().cpu()[0, 0].numpy()
        img = (x * STD + MEAN).permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(img)
        ax.contour(y[0].numpy(), levels=[0.5], colors="white", linewidths=1.5)
        ax.contour(p, levels=[0.5], colors="red", linewidths=1.5)
        ax.set_title(f"{lab}: {row['image_id']} ({row['dx']})\nIoU {row['iou']:.2f}  Dice {row['dice']:.2f}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main():
    a = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = pd.read_csv(a.csv)
    tr, va, te = split(df)  # same seed (42) as segment.py -> same split
    eval_df = (te if a.split == "test" else va).reset_index(drop=True)
    print(f"Split sizes: train {len(tr)}, val {len(va)}, test {len(te)} -> evaluating {a.split}")

    model = smp.Unet("resnet50", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model = model.to(device).eval()

    ds = SegDataset(eval_df, a.img_dir, a.mask_dir, train=False)
    res = score(model, ds, eval_df, device, a.threshold, a.workers)

    os.makedirs(a.results_dir, exist_ok=True)
    os.makedirs(a.fig_dir, exist_ok=True)
    csv_path = os.path.join(a.results_dir, f"unet_resnet50_seg_{a.split}.csv")
    res.to_csv(csv_path, index=False)

    print(f"\n=== U-Net ({a.split} set, {len(res)} images, threshold {a.threshold}) ===")
    for m in ["iou", "dice"]:
        print(f"{m:>5}: mean {res[m].mean():.4f} ± {res[m].std():.4f} | median {res[m].median():.4f}")
    print(f"Images with IoU < 0.5: {(res.iou < 0.5).sum()} ({(res.iou < 0.5).mean():.1%})")

    print("\nBy diagnosis:")
    print(res.groupby("dx")[["iou", "dice"]].agg(["mean", "count"]).round(3))

    fig_path = os.path.join(a.fig_dir, f"seg_examples_{a.split}.png")
    example_grid(model, ds, res, device, a.threshold, fig_path)
    print(f"\nSaved {csv_path}\nSaved {fig_path}")


if __name__ == "__main__":
    main()
