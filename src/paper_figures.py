"""
Figures for the concept-vs-pixel paper (RegNet-Y 3.2GF, block3).

  Fig. 1  fig_examples    one held-out ISIC 2018 Task 2 image per concept: image, expert mask
                          with lesion outline, concept map, Grad-CAM, Integrated Gradients and
                          occlusion, each map labelled with its matched AUROC for that image.
                          Image choice: fold 0, held-out half, >= 3 attribute cells, concept-map
                          AUROC closest to the concept's median.
  Fig. 2  fig_grounding   matched AUROC of every map against the expert attribute masks on the
                          held-out half (mean +- SD over 5 folds), with the lesion and centre priors.

Reads (no model needed):
  ../outputs/agreement_heldout/grounding_summary.csv, grounding_per_image.csv
  ../outputs/concept_maps_heldout/<run>/task2_maps.npz
  ../outputs/pixel_maps/<run>/task2_pixel_maps.npz
  ../data/ISIC2018_Task1-2_Training_Input, ISIC2018_Task1_Training_GroundTruth,
  ../data/ISIC2018_Task2_Training_GroundTruth_v3

Writes ../outputs/figures/concept_vs_pixel/fig_examples.{pdf,png} and fig_grounding.{pdf,png}.

Usage (from src/):
    python paper_figures.py
    python paper_figures.py --only grounding
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

CONCEPTS = ["pigment_network", "negative_network", "streaks", "globules"]
NICE = {"pigment_network": "Pigment network", "negative_network": "Negative network",
        "streaks": "Streaks", "globules": "Globules"}
MAPS = [("concept_map", "Concept map"), ("gradcam", "Grad-CAM"), ("ig", "IG"),
        ("occlusion", "Occlusion"), ("lesion_prior", "Lesion prior"), ("center_prior", "Centre prior")]
COLORS = {"concept_map": "#1f6fb4", "gradcam": "#e07b39", "ig": "#2a9d8f",
          "occlusion": "#e9c46a", "lesion_prior": "#9a9a9a", "center_prior": "#cfcfcf"}
SIGNED = {"ig", "occlusion"}   # positive part = evidence for the predicted class, as in agreement.py
S = 224                        # model input size


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="regnet_y_3_2gf_ham10000")
    p.add_argument("--layer", default="trunk_output.block3")
    p.add_argument("--fold", type=int, default=0, help="fold shown in Fig. 1")
    p.add_argument("--min_cells", type=int, default=3, help="attribute cells needed to be picked")
    p.add_argument("--agree_dir", default="../outputs/agreement_heldout")
    p.add_argument("--concept_dir", default="../outputs/concept_maps_heldout")
    p.add_argument("--pixel_dir", default="../outputs/pixel_maps")
    p.add_argument("--task2_img", default="../data/ISIC2018_Task1-2_Training_Input")
    p.add_argument("--task1_mask", default="../data/ISIC2018_Task1_Training_GroundTruth")
    p.add_argument("--task2_mask", default="../data/ISIC2018_Task2_Training_GroundTruth_v3")
    p.add_argument("--out_dir", default="../outputs/figures/concept_vs_pixel")
    p.add_argument("--only", choices=["examples", "grounding"], default=None)
    p.add_argument("--grounding_height", type=float, default=4.1, help="Fig. 2 height in inches (width 7.0)")
    return p.parse_args()


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "savefig.dpi": 300, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.join(out_dir, name + ".{pdf,png}"))


# ------------------------------------------------------------------ Fig. 2
def fig_grounding(args):
    s = pd.read_csv(os.path.join(args.agree_dir, "grounding_summary.csv"))
    fig, ax = plt.subplots(figsize=(7.0, args.grounding_height))
    n = len(MAPS)
    w = 0.8 / n
    x = np.arange(len(CONCEPTS))
    for j, (m, label) in enumerate(MAPS):
        r = s[s["map"] == m].set_index("concept").reindex(CONCEPTS)
        prior = m.endswith("prior")
        ax.bar(x + (j - (n - 1) / 2) * w, r["mean"], w * 0.92, color=COLORS[m], label=label,
               hatch="///" if prior else None, edgecolor="white" if prior else COLORS[m], linewidth=0.4,
               yerr=None if prior else r["sd"], error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": "#333333"})
    ax.axhline(0.5, color="#444444", lw=0.8, ls="--", zorder=0)
    ax.text(x[0] - 0.47, 0.508, "chance", fontsize=7, color="#444444", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[c] for c in CONCEPTS])
    ax.set_ylim(0.3, 0.9)
    ax.set_ylabel("Matched AUROC (held-out)")
    ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), handlelength=1.2,
              columnspacing=1.0)
    save(fig, args.out_dir, "fig_grounding")


# ------------------------------------------------------------------ Fig. 1
def pick_examples(args):
    g = pd.read_csv(os.path.join(args.agree_dir, "grounding_per_image.csv"))
    g = g[(g["fold"] == args.fold) & (g["map"] == "concept_map") & (g["n_attr_cells"] >= args.min_cells)]
    picks = {}
    for c in CONCEPTS:
        gc = g[g["concept"] == c].dropna(subset=["auroc_matched"])
        med = gc["auroc_matched"].median()
        gc = gc.assign(d=(gc["auroc_matched"] - med).abs()).sort_values(["d", "image_id"])
        picks[c] = gc.iloc[0]["image_id"]
        print(f"  {c:17s} {picks[c]}  (concept-map AUROC {gc.iloc[0]['auroc_matched']:.2f}, median {med:.2f})")
    return picks


def gray(path, size=S):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), np.float32) / 255.0


def up(m14):
    """14x14 map -> 224x224, bicubic, scaled to 0..1 for display."""
    m = np.asarray(m14, np.float32)
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return np.clip(np.asarray(Image.fromarray(m, "F").resize((S, S), Image.BICUBIC)), 0, 1)


def fig_examples(args):
    run = f"{args.prefix}_fold{args.fold}_{args.layer}"
    z = np.load(os.path.join(args.concept_dir, run, "task2_maps.npz"), allow_pickle=True)
    p = np.load(os.path.join(args.pixel_dir, run, "task2_pixel_maps.npz"), allow_pickle=True)
    zi = {str(i): n for n, i in enumerate(z["image_id"])}
    pi = {str(i): n for n, i in enumerate(p["image_id"])}
    zc = [str(c) for c in z["concepts"]]
    g = pd.read_csv(os.path.join(args.agree_dir, "grounding_per_image.csv"))
    g = g[g["fold"] == args.fold].set_index(["image_id", "concept", "map"])["auroc_matched"]

    picks = pick_examples(args)
    cols = ["Image", "Expert mask", "Concept map", "Grad-CAM", "IG", "Occlusion"]
    fig, axes = plt.subplots(len(CONCEPTS), len(cols), figsize=(7.0, 4.75),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.05})
    for r, c in enumerate(CONCEPTS):
        iid = picks[c]
        img = np.asarray(Image.open(os.path.join(args.task2_img, iid + ".jpg")).convert("RGB")
                         .resize((S, S), Image.BILINEAR), np.float32) / 255.0
        attr = gray(os.path.join(args.task2_mask, f"{iid}_attribute_{c}.png")) > 0.5
        les = gray(os.path.join(args.task1_mask, f"{iid}_segmentation.png"))
        pred = str(p["pred"][pi[iid]])
        maps = {"Concept map": z["concept_map"][zi[iid], zc.index(c)].astype(np.float32)}
        for m, name in (("gradcam", "Grad-CAM"), ("ig", "IG"), ("occlusion", "Occlusion")):
            v = p[m][pi[iid]].astype(np.float32)
            maps[name] = np.clip(v, 0, None) if m in SIGNED else v
        key = {"Concept map": "concept_map", "Grad-CAM": "gradcam", "IG": "ig", "Occlusion": "occlusion"}
        for k, col in enumerate(cols):
            ax = axes[r, k]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if col == "Image":
                ax.imshow(img)
                ax.text(4, 4, iid, fontsize=5.5, color="white", va="top",
                        bbox={"facecolor": "black", "alpha": 0.55, "pad": 1, "lw": 0})
            elif col == "Expert mask":
                over = img.copy()
                over[attr] = 0.45 * over[attr] + 0.55 * np.array([0.9, 0.1, 0.1])
                ax.imshow(over)
                ax.contour(les, levels=[0.5], colors="white", linewidths=0.8, linestyles="--")
            else:
                ax.imshow(img * 0.55)
                ax.imshow(up(maps[col]), cmap="inferno", alpha=0.65, vmin=0, vmax=1)
                a = g.get((iid, c, key[col]), np.nan)
                ax.text(4, S - 5, f"AUROC {a:.2f}", fontsize=5.5, color="white", va="bottom",
                        bbox={"facecolor": "black", "alpha": 0.55, "pad": 1, "lw": 0})
            if r == 0:
                ax.set_title(col, fontsize=7.5, pad=3)
            if k == 0:
                ax.set_ylabel(f"{NICE[c]}\n(pred. {pred})", fontsize=7)
    save(fig, args.out_dir, "fig_examples")


def main():
    args = get_args()
    style()
    if args.only in (None, "grounding"):
        fig_grounding(args)
    if args.only in (None, "examples"):
        fig_examples(args)


if __name__ == "__main__":
    main()
