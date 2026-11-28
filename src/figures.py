"""
Make the three figures used in the paper from the saved outputs.

  Fig. 1  fig_confusion   row-normalised confusion matrix of the pooled out-of-fold predictions
  Fig. 2  fig_offset      area-matched IoU and pointing game for Grad-CAM vs centre prior vs random,
                          split into tertiles of how far the lesion is from the image centre
  Fig. 3  fig_examples    4 example images: photo + expert mask, Grad-CAM, centre prior

Inputs (all made by the earlier scripts):
  - resnet50_ham10000_oof_predictions.csv            (train.py)
  - resnet50_ham10000_gradcam_alignment_offset.csv   (gradcam_metrics.py -> centroid_analysis.py)
  - outputs/cams/*.npy                               (gradcam.py)
  - the HAM10000 images and the expert lesion masks

Each figure is saved as PDF (for LaTeX/Overleaf) and PNG (for Word).

Usage (from src/):
    python figures.py
    python figures.py --examples ISIC_0031409 ISIC_0026882 ISIC_0029705 ISIC_0032603
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import confusion_matrix


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oof_csv", default="../outputs/results/resnet50_ham10000_oof_predictions.csv")
    p.add_argument("--align_csv", default="../outputs/results/resnet50_ham10000_gradcam_alignment_offset.csv")
    p.add_argument("--img_dir", default="../data/processed/all_images")
    p.add_argument("--mask_dir", default="../data/raw/masks/HAM10000_segmentations_lesion_tschandl")
    p.add_argument("--cam_dir", default="../outputs/cams")
    p.add_argument("--out_dir", default="../outputs/figures/paper")
    p.add_argument("--examples", nargs=4, default=None,
                   help="4 image_ids for Fig. 3; by default they are picked automatically (see pick_examples)")
    return p.parse_args()


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
    "xtick.color": "#444444", "ytick.color": "#444444",
    "savefig.dpi": 300, "pdf.fonttype": 42,
})
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
# one colour per map, same in every figure: Grad-CAM blue, centre prior orange, random green
COLORS = {"real": "#257de0", "center": "#f47230", "random": "#00b894"}
NAMES = {"real": "Grad-CAM", "center": "Centre prior", "random": "Random map"}
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TERTILES = ["Centred", "Middle", "Off-centre"]


def save(fig, out_dir, name, png_dpi=300):
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=png_dpi)
    plt.close(fig)
    print("saved", name)


def add_tertiles(df):
    """Split images into 3 equal groups by lesion-centroid offset"""
    df = df.copy()
    df["tertile"] = pd.qcut(df["centroid_offset"], 3, labels=TERTILES)
    return df


# ---------------------------------------------------------------- Fig. 1
def fig_confusion(oof, out_dir):
    classes = sorted(oof["true"].unique())
    cm = confusion_matrix(oof["true"], oof["pred"], labels=classes)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100   # each row = % of that true class

    fig, ax = plt.subplots(figsize=(3.45, 2.85))
    im = ax.imshow(cm_pct, cmap=LinearSegmentedColormap.from_list("blues", BLUES), vmin=0, vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm_pct[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 55 else TEXT)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), [f"{c} ({n})" for c, n in zip(classes, cm.sum(axis=1))])
    ax.set_xlabel("Predicted class")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("% of true class", color=MUTED)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, out_dir, "fig_confusion")


# ---------------------------------------------------------------- Fig. 2
def fig_offset(align, out_dir):
    means = align.groupby(["tertile", "source"], observed=True)[["iou_area_matched", "pointing_game"]].mean()
    x = np.arange(len(TERTILES))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15), sharey=True)
    for ax, (metric, title) in zip(axes, [("iou_area_matched", "Area-matched IoU"),
                                          ("pointing_game", "Pointing-game hit rate")]):
        for k, src in enumerate(["real", "center", "random"]):
            vals = [means.loc[(t, src), metric] for t in TERTILES]
            pos = x + (k - 1) * w
            ax.bar(pos, vals, width=w - 0.03, color=COLORS[src], label=NAMES[src], zorder=3)
            if src != "random":   # label only the two maps we compare, the random map is just a floor
                for xi, v in zip(pos, vals):
                    ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=5.3, color=TEXT, rotation=90)
        ax.set_xticks(x, ["Centred", "Mid", "Off"])
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, handlelength=1.0, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    save(fig, out_dir, "fig_offset")


# ---------------------------------------------------------------- Fig. 3
def pick_examples(align):
    """
    Choose the 4 rows of Fig. 3 by rule, so we don't hand-pick nice-looking images:
      (a, b) off-centre tertile, centroid offset > 0.15, correctly classified, Grad-CAM beats the
             centre prior on area-matched IoU -> the 2 closest to the median Grad-CAM IoU of that group
      (c)    centred tertile, correctly classified, centre prior beats Grad-CAM
             -> the one closest to the median Grad-CAM IoU of the whole centred tertile
      (d)    melanoma predicted as nevus where the Grad-CAM peak misses the lesion
             -> the one closest to the median lesion size of that group
    """
    iou = align.pivot(index="image_id", columns="source", values="iou_area_matched")
    info = align[align.source == "real"].set_index("image_id")[
        ["true", "pred", "correct", "centroid_offset", "lesion_area_frac", "pointing_game", "tertile"]]
    d = info.join(iou)

    def closest(group, col, target, n):
        return list(group.iloc[(group[col] - target).abs().argsort()].index[:n])

    off = d[(d.tertile == "Off-centre") & d.correct & (d.real > d.center) & (d.centroid_offset > 0.15)]
    ab = closest(off, "real", off.real.median(), 2)

    cen = d[(d.tertile == "Centred") & d.correct & (d.center > d.real)]
    c = closest(cen, "real", d[d.tertile == "Centred"].real.median(), 1)

    miss = d[(d.true == "mel") & (d.pred == "nv") & (d.pointing_game == 0)]
    dd = closest(miss, "lesion_area_frac", miss.lesion_area_frac.median(), 1)
    return ab + c + dd


def center_prior(H, W):
    # same Gaussian as make_center_baseline() in gradcam_metrics.py
    yy, xx = np.mgrid[:H, :W]
    return np.exp(-(((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / (2 * (H / 4) ** 2)))


def overlay(rgb, cam):
    """Heatmap on top of the photo, 50/50, with the jet colour map like show_cam_on_image."""
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.5 * heat + 0.5 * rgb, 0, 1)


def fig_examples(align, image_ids, args, out_dir):
    real = align[align.source == "real"].set_index("image_id")
    cen = align[align.source == "center"].set_index("image_id")
    cam_files = os.listdir(args.cam_dir)

    fig, axes = plt.subplots(len(image_ids), 3, figsize=(3.4, 4.75))
    for r, iid in enumerate(image_ids):
        # the model sees 224x224, so show everything at that size
        img = np.asarray(Image.open(os.path.join(args.img_dir, iid + ".jpg"))
                         .convert("RGB").resize((224, 224), Image.BILINEAR)) / 255.0
        mask = np.asarray(Image.open(os.path.join(args.mask_dir, iid + "_segmentation.png"))
                          .convert("L").resize((224, 224), Image.NEAREST)) > 127
        cam_file = [f for f in cam_files if f.startswith(iid + "_fold")][0]   # out-of-fold heatmap
        cam = np.load(os.path.join(args.cam_dir, cam_file))

        panels = [img, overlay(img, cam), overlay(img, center_prior(224, 224))]
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel)
            ax.contour(mask, levels=[0.5], colors="white", linewidths=0.9)   # expert mask outline
            if c == 1:   # mark the hottest pixel (what the pointing game checks)
                yy, xx = np.unravel_index(cam.argmax(), cam.shape)
                ax.plot(xx, yy, marker="x", color="white", markersize=5, mew=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

        row = real.loc[iid]
        axes[r, 0].set_ylabel(f"({'abcd'[r]}) {row['true']}→{row['pred']}", fontsize=7, color=TEXT)
        axes[r, 1].set_xlabel(f"IoU$_{{am}}$ {row['iou_area_matched']:.2f}", fontsize=6.5, color=MUTED, labelpad=1.5)
        axes[r, 2].set_xlabel(f"IoU$_{{am}}$ {cen.loc[iid]['iou_area_matched']:.2f}", fontsize=6.5, color=MUTED, labelpad=1.5)

    for c, title in enumerate(["Image + expert mask", "Grad-CAM (predicted class)", "Centre prior"]):
        axes[0, c].set_title(title, fontsize=7, color=TEXT)
    fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.3)
    save(fig, out_dir, "fig_examples", png_dpi=250)


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)

    oof = pd.read_csv(args.oof_csv)
    align = add_tertiles(pd.read_csv(args.align_csv))

    fig_confusion(oof, args.out_dir)
    fig_offset(align, args.out_dir)

    image_ids = args.examples or pick_examples(align)
    print("Fig. 3 examples:", image_ids)
    fig_examples(align, image_ids, args, args.out_dir)


if __name__ == "__main__":
    main()
