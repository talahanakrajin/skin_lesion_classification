"""
Steps 6-7: grounding and agreement of concept maps vs. pixel-attribution maps (RegNet, block3).

All maps live on the same 14x14 grid. Pixel maps are used as POSITIVE evidence for the predicted
class (IG / KernelSHAP / Occlusion / LIME clipped at 0; Grad-CAM is already >= 0). Concept maps
are used as they are. Every metric is rank-based, so no thresholds or rescaling are needed.

STEP 6 - grounding on ISIC 2018 Task 2 (expert attribute masks), per image and concept present:
  auroc_lesion   P(map value of an attribute cell > a lesion cell without the attribute)
  auroc_matched  same, but each comparison is between cells with the same lesion coverage
                 (0-0.25, 0.25-0.5, 0.5-0.75, 0.75-1), so "border vs interior" can't drive it.
                 This is the main grounding score. 0.5 = chance.
  Baselines scored the same way: lesion_prior (the lesion mask itself), center_prior (closeness
  to the image centre).

STEP 7 - agreement on held-out HAM10000 images (true labels), per image:
  map_a vs map_b for
    concepts(pred)  sum of z-scored concept maps of the concepts that TCAV found push TOWARD the
                    predicted class (weights = mean TCAV effect; "finding" rows of the combined csv)
    each concept    its own concept map
  against each pixel method (concept-pixel), and the pixel methods against each other
  (pixel-pixel, the reference level of agreement).
  rho_lesion  Spearman correlation over cells inside the lesion (HAM10000 lesion masks)
  rho_all     Spearman over all 196 cells (inflated: every map separates lesion from skin)
  topk        Jaccard overlap of the top 20% lesion cells of the two maps
  Correct vs incorrect: difference of means, also within true class (removes class mix), and
  auc_correct = P(agreement of a correct prediction > that of an incorrect one).

Folds are replicates: per-fold means, then mean +- SD across folds and a t-test on the fold values.

Usage (from src/):
    python agreement.py                    # every fold that has both concept and pixel maps
    python agreement.py --folds 0 1 2
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ALL_CONCEPTS = ["pigment_network", "negative_network", "streaks", "milia_like_cyst", "globules"]
PIXEL = ["gradcam", "gradcampp", "scorecam", "ig", "smoothgrad", "occlusion", "lime", "kernelshap"]
SIGNED = {"ig", "occlusion", "lime", "kernelshap"}
G = 14


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="regnet_y_3_2gf_ham10000")
    p.add_argument("--layer", default="trunk_output.block3")
    p.add_argument("--pooling", default="cell_matched_heldout")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--concept_dir", default=None, help="default: ../outputs/concept_maps[_heldout]")
    p.add_argument("--pixel_dir", default="../outputs/pixel_maps")
    p.add_argument("--tcav_dir", default="../outputs/tcav")
    p.add_argument("--ham_mask_dir", default="../data/raw/masks/HAM10000_segmentations_lesion_tschandl")
    p.add_argument("--out_dir", default=None, help="default: ../outputs/agreement[_heldout]")
    p.add_argument("--ham_lesion_cache", default="../outputs/agreement/ham_lesion_14x14.npz")
    p.add_argument("--grounding_images", default=None, choices=["eval", "all"],
                   help="Task 2 images used for grounding; default eval (held out from CAV training) "
                        "for a _heldout run, else all")
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--holdout", type=float, default=0.5)
    p.add_argument("--cell_thr", type=float, default=0.5)
    p.add_argument("--topk", type=float, default=0.2)
    p.add_argument("--min_lesion_cells", type=int, default=8)
    p.add_argument("--methods", nargs="+", default=["gradcam", "ig", "occlusion"], choices=PIXEL,
                   help="pixel methods to analyse (others saved in the files are ignored)")
    a = p.parse_args()
    held = a.pooling.endswith("_heldout")
    a.concept_dir = a.concept_dir or ("../outputs/concept_maps_heldout" if held else "../outputs/concept_maps")
    a.out_dir = a.out_dir or ("../outputs/agreement_heldout" if held else "../outputs/agreement")
    a.grounding_images = a.grounding_images or ("eval" if held else "all")
    return a


# ---------------------------------------------------------------- small helpers
def evidence(m, name):
    return np.clip(m, 0, None) if name in SIGNED else m


def zs(m):
    m = np.asarray(m, float)
    return (m - m.mean()) / (m.std() + 1e-8)


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted as 0.5; returns (auroc, number of pairs)."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, 0
    r = stats.rankdata(np.r_[pos, neg])
    u = r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg)), len(pos) * len(neg)


def matched_auroc(v, posm, negm, L):
    b = np.digitize(L, [0.25, 0.5, 0.75])
    tot, pairs = 0.0, 0
    for k in range(4):
        a, n = auroc(v[posm & (b == k)], v[negm & (b == k)])
        if n:
            tot += a * n
            pairs += n
    return tot / pairs if pairs else np.nan


def spear(a, b):
    a, b = np.ravel(a), np.ravel(b)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b)[0])


def topk_jaccard(a, b, mask, frac):
    a, b = a[mask], b[mask]
    k = max(2, int(round(frac * mask.sum())))
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(ta & tb) / len(ta | tb)


def coverage(path):
    m = Image.open(path).convert("L").resize((224, 224), Image.BILINEAR)
    a = np.asarray(m, np.float32) / 255.0
    return a.reshape(G, 224 // G, G, 224 // G).mean(axis=(1, 3))


def across_folds(df, keys, col, ref=0.0):
    """Per-fold mean of col, then mean/SD/t-test across folds against ref."""
    per = df.groupby(keys + ["fold"])[col].mean().reset_index()
    out = []
    for k, g in per.groupby(keys):
        v = g[col].dropna().to_numpy()
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        r.update({"n_folds": len(v), "mean": v.mean() if len(v) else np.nan,
                  "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                  "p": float(stats.ttest_1samp(v, ref).pvalue) if len(v) >= 3 else np.nan})
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- step 6
def grounding(args, fold, cov_attr, cov_les, keep=None):
    tag = f"{args.prefix}_fold{fold}_{args.layer}"
    z = np.load(os.path.join(args.concept_dir, tag, "task2_maps.npz"), allow_pickle=True)
    p = np.load(os.path.join(args.pixel_dir, tag, "task2_pixel_maps.npz"), allow_pickle=True)
    id2n = {i: n for n, i in enumerate(z["image_id"])}
    concepts = [str(c) for c in z["concepts"]]
    methods = [m for m in PIXEL if m in p.files and m in args.methods]
    yy, xx = np.mgrid[0:G, 0:G]
    center = -np.hypot(yy - (G - 1) / 2, xx - (G - 1) / 2)
    rows = []
    for j, iid in enumerate(p["image_id"]):
        if keep is not None and iid not in keep:
            continue
        n = id2n[iid]
        L = cov_les[n].astype(float)
        maps = {m: evidence(p[m][j], m) for m in methods}
        maps.update({"lesion_prior": L, "center_prior": center})
        for k, c in enumerate(concepts):
            if not z["present"][n, k]:
                continue
            a = cov_attr[n, ALL_CONCEPTS.index(c)].astype(float)
            posm = a >= args.cell_thr
            if not posm.any():
                if a.max() < 0.1:
                    continue
                posm = a == a.max()
            negl, nega = (a == 0) & (L >= args.cell_thr), a == 0
            for name, v in dict(maps, concept_map=z["concept_map"][n, k]).items():
                v = np.asarray(v, float)
                rows.append({"fold": fold, "image_id": iid, "concept": c, "map": name,
                             "n_attr_cells": int(posm.sum()),
                             "auroc_lesion": auroc(v[posm], v[negl])[0],
                             "auroc_matched": matched_auroc(v, posm, nega, L)})
    return pd.DataFrame(rows), methods


# ---------------------------------------------------------------- step 7
def ham_lesion(args, ids):
    path = args.ham_lesion_cache
    have = dict(np.load(path)) if os.path.exists(path) else {}
    todo = [i for i in ids if i not in have]
    for i in todo:
        have[i] = coverage(os.path.join(args.ham_mask_dir, f"{i}_segmentation.png"))
    if todo:
        np.savez_compressed(path, **have)
    return have


def concept_weights(args):
    f = os.path.join(args.tcav_dir, f"{args.prefix}_{args.layer}_{args.pooling}_combined.csv")
    c = pd.read_csv(f)
    c = c[(c["subset"] == "all") & c["finding"].astype(bool) & (c["direction"] == "toward")]
    W = {}
    for _, r in c.iterrows():
        W.setdefault(r["class"], {})[r["concept"]] = float(r["effect_mean"])
    return W


def agreement(args, fold, W):
    tag = f"{args.prefix}_fold{fold}_{args.layer}"
    z = np.load(os.path.join(args.concept_dir, tag, "ham_maps.npz"), allow_pickle=True)
    p = np.load(os.path.join(args.pixel_dir, tag, "ham_pixel_maps.npz"), allow_pickle=True)
    id2n = {i: n for n, i in enumerate(z["image_id"])}
    concepts = [str(c) for c in z["concepts"]]
    methods = [m for m in PIXEL if m in p.files and m in args.methods]
    les = ham_lesion(args, list(p["image_id"]))
    rows, skipped = [], 0
    for j, iid in enumerate(p["image_id"]):
        n = id2n[iid]
        lm = les[iid] >= args.cell_thr
        if lm.sum() < args.min_lesion_cells:
            skipped += 1
            continue
        pred, true = str(z["pred"][n]), str(z["true"][n])
        pm = {m: evidence(p[m][j], m) for m in methods}
        cm = {c: z["concept_map"][n, k] for k, c in enumerate(concepts)}
        w = {c: v for c, v in W.get(pred, {}).items() if c in cm}
        if w:
            cm = {"concepts(pred)": sum(v * zs(cm[c]) for c, v in w.items()), **cm}
        pairs = [(a, b, "concept-pixel") for a in cm for b in pm] + \
                [(a, b, "pixel-pixel") for a, b in itertools.combinations(methods, 2)]
        for a, b, kind in pairs:
            A = np.asarray(cm[a] if a in cm else pm[a], float)
            B = np.asarray(pm[b], float)
            rows.append({"fold": fold, "image_id": iid, "true": true, "pred": pred,
                         "correct": pred == true, "kind": kind, "map_a": a, "map_b": b,
                         "rho_lesion": spear(A[lm], B[lm]), "rho_all": spear(A, B),
                         "topk": topk_jaccard(A, B, lm, args.topk)})
    if skipped:
        print(f"  fold {fold}: {skipped} HAM images skipped (lesion covers < {args.min_lesion_cells} cells)")
    return pd.DataFrame(rows)


def correctness(df, col):
    """Per fold and pair: correct-minus-incorrect difference (raw and within true class), auc."""
    out = []
    for (fold, a, b, kind), g in df.groupby(["fold", "map_a", "map_b", "kind"]):
        c, i = g[g["correct"]][col].dropna(), g[~g["correct"]][col].dropna()
        num = den = 0.0
        for _, gc in g.groupby("true"):
            cc, ii = gc[gc["correct"]][col].dropna(), gc[~gc["correct"]][col].dropna()
            if len(cc) >= 3 and len(ii) >= 3:
                num += len(gc) * (cc.mean() - ii.mean())
                den += len(gc)
        out.append({"fold": fold, "map_a": a, "map_b": b, "kind": kind,
                    "mean_correct": c.mean(), "mean_incorrect": i.mean(),
                    "diff": c.mean() - i.mean(), "diff_within_class": num / den if den else np.nan,
                    "auc_correct": auroc(c.to_numpy(), i.to_numpy())[0], "n_incorrect": len(i)})
    return pd.DataFrame(out)


def fmt(m, s):
    return "-" if pd.isna(m) else f"{m:.2f}±{s:.2f}" if not pd.isna(s) else f"{m:.2f}"


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.ham_lesion_cache), exist_ok=True)
    pd.set_option("display.width", 200)
    folds = [f for f in args.folds if all(os.path.exists(os.path.join(d, f"{args.prefix}_fold{f}_{args.layer}", n))
                                          for d, n in [(args.concept_dir, "task2_maps.npz"),
                                                       (args.pixel_dir, "task2_pixel_maps.npz"),
                                                       (args.concept_dir, "ham_maps.npz"),
                                                       (args.pixel_dir, "ham_pixel_maps.npz")])]
    if not folds:
        raise SystemExit("no fold has both concept maps and pixel maps")
    print(f"Folds with concept + pixel maps: {folds}\n")

    # ---- step 6
    cov = np.load(os.path.join(args.tcav_dir, "task2_coverage_14x14.npz"))
    keep = None
    if args.grounding_images == "eval":
        sp = os.path.join(args.tcav_dir, f"task2_split_seed{args.split_seed}_holdout{args.holdout:g}.csv")
        s = pd.read_csv(sp)
        keep = set(s.loc[s["role"] == "eval", "image_id"])
        print(f"Grounding on the {len(keep)} Task 2 images held out from CAV training ({os.path.basename(sp)})\n")
    g, methods = [], None
    for f in folds:
        d, methods = grounding(args, f, cov["attr"], cov["lesion"], keep)
        g.append(d)
    g = pd.concat(g)
    g.to_csv(os.path.join(args.out_dir, "grounding_per_image.csv"), index=False)
    gs = across_folds(g, ["concept", "map"], "auroc_matched", 0.5)
    gl = across_folds(g, ["concept", "map"], "auroc_lesion", 0.5)
    gs = gs.merge(gl[["concept", "map", "mean", "sd"]].rename(columns={"mean": "lesion_mean", "sd": "lesion_sd"}),
                  on=["concept", "map"])
    gs.to_csv(os.path.join(args.out_dir, "grounding_summary.csv"), index=False)
    order = ["concept_map"] + methods + ["lesion_prior", "center_prior"]
    print("STEP 6  Grounding on Task 2: AUROC attribute cells vs. same-position cells without it "
          "(0.5 = chance; mean±SD over folds)")
    t = gs.assign(cell=[fmt(m, s) for m, s in zip(gs["mean"], gs["sd"])])
    print(t.pivot(index="concept", columns="map", values="cell")[order].to_string())
    n_img = g[g["map"] == "concept_map"].groupby("concept")["image_id"].count()
    print("images per concept (all folds):", n_img.to_dict())

    pair = g.pivot_table(index=["fold", "image_id", "concept"], columns="map", values="auroc_matched").reset_index()
    rows = []
    for m in methods:
        pair["d"] = pair["concept_map"] - pair[m]
        for c, gc in pair.groupby("concept"):
            v = gc.groupby("fold")["d"].mean().dropna().to_numpy()
            rows.append({"concept": c, "pixel": m, "concept_minus_pixel": v.mean(),
                         "folds_concept_better": int((v > 0).sum()), "n_folds": len(v),
                         "p": float(stats.ttest_1samp(v, 0).pvalue) if len(v) >= 3 else np.nan})
    cp = pd.DataFrame(rows)
    cp.to_csv(os.path.join(args.out_dir, "grounding_concept_vs_pixel.csv"), index=False)
    print("\nConcept map minus pixel method (matched AUROC; > 0 = concept map grounds better):")
    print(cp.round(3).to_string(index=False))

    # ---- step 7
    W = concept_weights(args)
    print("\nSTEP 7  Concepts used for concepts(pred), by predicted class (TCAV findings, toward):")
    for k in sorted(W):
        print(f"  {k}: " + ", ".join(f"{c} {v:+.2f}" for c, v in W[k].items()))
    a = pd.concat([agreement(args, f, W) for f in folds])
    a.to_csv(os.path.join(args.out_dir, "agreement_per_image.csv"), index=False)
    s = []
    for col in ["rho_lesion", "topk", "rho_all"]:
        t = across_folds(a, ["kind", "map_a", "map_b"], col, 0.0)
        t["metric"] = col
        s.append(t)
    s = pd.concat(s)
    s.to_csv(os.path.join(args.out_dir, "agreement_summary.csv"), index=False)
    print("\nAgreement inside the lesion (Spearman rho, mean±SD over folds; p = t-test vs 0):")
    r = s[s["metric"] == "rho_lesion"].copy()
    r["rho"] = [fmt(m, sd) for m, sd in zip(r["mean"], r["sd"])]
    print(r[["kind", "map_a", "map_b", "rho", "p"]].round(4).to_string(index=False))

    c = correctness(a, "rho_lesion")
    c.to_csv(os.path.join(args.out_dir, "agreement_correctness_per_fold.csv"), index=False)
    rows = []
    for (ma, mb, kind), gc in c.groupby(["map_a", "map_b", "kind"]):
        v = gc["diff_within_class"].dropna().to_numpy()
        rows.append({"kind": kind, "map_a": ma, "map_b": mb,
                     "rho_correct": gc["mean_correct"].mean(), "rho_incorrect": gc["mean_incorrect"].mean(),
                     "diff_within_class": v.mean() if len(v) else np.nan,
                     "folds_positive": int((v > 0).sum()), "n_folds": len(v),
                     "p": float(stats.ttest_1samp(v, 0).pvalue) if len(v) >= 3 else np.nan,
                     "auc_correct": gc["auc_correct"].mean()})
    cs = pd.DataFrame(rows).sort_values(["kind", "map_a", "map_b"])
    cs.to_csv(os.path.join(args.out_dir, "agreement_correctness.csv"), index=False)
    print("\nCorrect vs. incorrect predictions (rho_lesion; diff_within_class > 0 = more agreement "
          "when correct; auc_correct 0.5 = no relation):")
    print(cs.round(3).to_string(index=False))
    print(f"\nSaved in {args.out_dir}")


if __name__ == "__main__":
    main()
