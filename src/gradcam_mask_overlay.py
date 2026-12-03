"""
Draw each Grad-CAM heatmap on top of the expert lesion mask, at the mask's own
600x450 resolution, so you can see whether the model's attention stays inside
the lesion boundary.

Each output image has three panels:
  1. Photo + expert mask outline (white)
  2. Grad-CAM on the photo + expert outline (white) + the heatmap's hottest
     pixels (black outline, always the same number of pixels as the lesion,
     so it is large for large lesions) + the peak (x)
  3. Overlap: green = black-line area inside the lesion,
              red   = black-line area outside the lesion,
              blue  = lesion outside the black line

How the layers are lined up
  - HAM10000 photos and expert masks are both 600x450, so they share one pixel grid.
  - The heatmaps in outputs/cams are 224x224 because gradcam.py squashed each
    photo to 224x224 (no crop, no padding). Stretching a heatmap back to 600x450
    undoes exactly that squash, so heatmap pixel (y, x) lands on photo pixel
    (y * 450/224, x * 600/224).
  - The expert mask is never resized for the drawing, so the white line is the
    expert's original boundary.

The scores in each header are computed the same way as gradcam_metrics.py (at
224x224), so they match resnet50_ham10000_gradcam_alignment.csv and the paper.

Usage (run from src/; all paths have defaults that match this project):
    python gradcam_mask_overlay.py --limit 50
    # melanomas predicted as nevus, worst overlap first
    python gradcam_mask_overlay.py --filter_true mel --filter_pred nv --sort worst
    # specific images
    python gradcam_mask_overlay.py --ids ISIC_0032603 ISIC_0024306
Drawing all 10,015 images takes about 2 GB, so filter or use --limit.
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image

CAM_SIZE = 224  # gradcam.py resizes every photo to 224x224 before the model sees it

# OpenCV colours are BGR
GREEN = (80, 200, 80)
RED = (60, 60, 230)
BLUE = (230, 140, 40)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oof_csv", default="../outputs/results/resnet50_ham10000_oof_predictions.csv")
    p.add_argument("--align_csv", default="../outputs/results/resnet50_ham10000_gradcam_alignment.csv",
                   help="only used by --sort")
    p.add_argument("--cam_dir", default="../outputs/cams")
    p.add_argument("--mask_dir", default="../data/raw/masks/HAM10000_segmentations_lesion_tschandl")
    p.add_argument("--img_dir", default="../data/processed/all_images")
    p.add_argument("--out_dir", default="../outputs/figures/gradcam_vs_mask")
    p.add_argument("--ids", nargs="+", default=None, help="draw only these image ids")
    p.add_argument("--filter_true", default=None, help="e.g. mel")
    p.add_argument("--filter_pred", default=None, help="e.g. nv")
    p.add_argument("--wrong_only", action="store_true", help="only misclassified images")
    p.add_argument("--sort", choices=["none", "worst", "best"], default="none",
                   help="order by Grad-CAM area-matched IoU from --align_csv")
    p.add_argument("--limit", type=int, default=None, help="stop after this many images")
    p.add_argument("--alpha", type=float, default=0.45, help="heatmap opacity in panel 2")
    return p.parse_args()


def norm(c):
    return (c - c.min()) / (c.max() - c.min() + 1e-8)


def top_n(cam, n):
    """The n highest-valued pixels of cam (same rule as gradcam_metrics.py)."""
    flat = cam.ravel()
    top = np.zeros(flat.size, dtype=bool)
    top[np.argpartition(flat, -n)[-n:]] = True
    return top.reshape(cam.shape)


def scores_224(cam, mask_img):
    """Area-matched IoU, pointing game and energy, exactly as gradcam_metrics.py computes them."""
    mask = np.array(mask_img.resize((CAM_SIZE, CAM_SIZE), Image.NEAREST)) > 127
    n = int(mask.sum())
    if n == 0 or n == mask.size:
        return None
    c = norm(cam)
    top = top_n(c, n)
    peak = np.unravel_index(c.argmax(), c.shape)
    return {
        "iou_area_matched": (top & mask).sum() / max((top | mask).sum(), 1),
        "pointing_game": int(mask[peak]),
        "energy_in_mask": c[mask].sum() / (c.sum() + 1e-8),
        "peak_yx_224": peak,
    }


def outline(img, region, color, thickness=2):
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)


def label(img, text, org, color=WHITE, scale=0.6):
    """Text on a darkened box, so it stays readable over any background."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    box = img[max(y - h - 6, 0):y + base + 2, max(x - 5, 0):x + w + 5]
    box[:] = (box * 0.3).astype(np.uint8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_panels(photo, mask, cam, s, alpha):
    H, W = mask.shape
    # Undo gradcam.py's squash: stretch the 224x224 heatmap back onto the photo's own grid
    cam_up = norm(cv2.resize(cam.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR))
    hot = top_n(cam_up, int(mask.sum()))  # hottest pixels, same area as the expert's lesion
    py, px = s["peak_yx_224"]
    peak = (int(round((px + 0.5) * W / CAM_SIZE - 0.5)),
            int(round((py + 0.5) * H / CAM_SIZE - 0.5)))

    p1 = photo.copy()
    outline(p1, mask, WHITE)
    label(p1, "photo + expert mask", (10, 25))

    heat = cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
    p2 = cv2.addWeighted(photo, 1 - alpha, heat, alpha, 0)
    outline(p2, hot, BLACK)
    outline(p2, mask, WHITE)
    cv2.drawMarker(p2, peak, BLACK, cv2.MARKER_TILTED_CROSS, 22, 5, cv2.LINE_AA)
    cv2.drawMarker(p2, peak, WHITE, cv2.MARKER_TILTED_CROSS, 22, 2, cv2.LINE_AA)
    label(p2, "Grad-CAM, x = peak", (10, 25))
    label(p2, "black = hottest pixels, same size as lesion", (10, 52))

    gray = cv2.cvtColor(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    paint = gray.copy()
    paint[hot & mask] = GREEN
    paint[hot & ~mask] = RED
    paint[mask & ~hot] = BLUE
    p3 = cv2.addWeighted(gray, 0.35, paint, 0.65, 0)
    outline(p3, mask, WHITE, 1)
    label(p3, "overlap", (10, 25))
    label(p3, "black-line area, inside lesion", (10, H - 60), GREEN)
    label(p3, "black-line area, outside lesion", (10, H - 35), RED)
    label(p3, "lesion outside black line", (10, H - 10), BLUE)
    return np.hstack([p1, p2, p3])


def header(width, row, s):
    bar = np.zeros((44, width, 3), np.uint8)
    verdict = "correct" if row.true == row.pred else "WRONG"
    text = (f"{row.image_id}   true {row.true} -> pred {row.pred} ({verdict}, fold {row.fold})   "
            f"IoU_am {s['iou_area_matched']:.2f}   peak in lesion: {'yes' if s['pointing_game'] else 'no'}   "
            f"heat inside lesion: {s['energy_in_mask']:.0%}")
    cv2.putText(bar, text, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1, cv2.LINE_AA)
    return bar


def main():
    a = get_args()
    df = pd.read_csv(a.oof_csv)
    if a.ids:
        df = df[df.image_id.isin(a.ids)]
    if a.filter_true:
        df = df[df.true == a.filter_true]
    if a.filter_pred:
        df = df[df.pred == a.filter_pred]
    if a.wrong_only:
        df = df[df.true != df.pred]
    if a.sort != "none":
        al = pd.read_csv(a.align_csv)
        iou = al[al.source == "real"].set_index("image_id")["iou_area_matched"]
        df = df.assign(_iou=df.image_id.map(iou)).dropna(subset=["_iou"])
        df = df.sort_values("_iou", ascending=(a.sort == "worst"))
    if a.limit:
        df = df.head(a.limit)
    if df.empty:
        raise SystemExit("No images match these filters.")

    os.makedirs(a.out_dir, exist_ok=True)
    drawn, skipped = 0, []
    for k, row in enumerate(df.itertuples(index=False), 1):
        cam_path = os.path.join(a.cam_dir, f"{row.image_id}_fold{row.fold}.npy")
        mask_path = os.path.join(a.mask_dir, f"{row.image_id}_segmentation.png")
        img_path = os.path.join(a.img_dir, f"{row.image_id}.jpg")
        missing = [p for p in (cam_path, mask_path, img_path) if not os.path.exists(p)]
        if missing:
            skipped.append((row.image_id, f"missing {missing[0]}"))
            continue

        cam = np.load(cam_path)
        mask_img = Image.open(mask_path).convert("L")
        mask = np.array(mask_img) > 127
        photo = cv2.imread(img_path)
        if photo.shape[:2] != mask.shape:
            skipped.append((row.image_id, f"photo {photo.shape[:2]} vs mask {mask.shape}"))
            continue
        s = scores_224(cam, mask_img)
        if s is None:
            skipped.append((row.image_id, "mask empty or covers the whole image"))
            continue

        panels = draw_panels(photo, mask, cam, s, a.alpha)
        out = np.vstack([header(panels.shape[1], row, s), panels])
        name = f"{row.image_id}_true-{row.true}_pred-{row.pred}.jpg"
        cv2.imwrite(os.path.join(a.out_dir, name), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        drawn += 1
        print(f"  {k}/{len(df)}", end="\r")

    print(f"\nDrew {drawn} overlays in {a.out_dir}")
    for iid, why in skipped:
        print(f"  skipped {iid}: {why}")


if __name__ == "__main__":
    main()
