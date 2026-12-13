"""
Extra test: grounding split by predicted class.

Objection it answers: pixel methods explain the PREDICTED class, so for an image RegNet calls
nevus, a pixel map has no reason to land on streaks. Grounding over all images could then be
unfair to the pixel methods.

For each concept, the held-out Task 2 images that contain it are split into
  relevant : predicted class is one that TCAV found the concept pushes TOWARD
             (finding rows of the combined TCAV csv, default the full-data CAV run = paper table)
  other    : every other predicted class
and the matched-AUROC grounding from agreement.py is averaged per group (per fold, then mean +- SD
over folds). If pixel methods stay near 0.5 in the relevant group, the objection fails. Concept
maps do not depend on the predicted class, so they act as the control.

Reads only existing files (no recomputation):
  <agreement_dir>/grounding_per_image.csv, the Task 2 pixel-map files (predicted class), the
  combined TCAV csv. Writes <agreement_dir>/grounding_by_class.csv.

Usage (from src/):
    python grounding_by_class.py
    python grounding_by_class.py --tcav_pooling cell_matched_heldout   # relevance from held-out CAVs
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="regnet_y_3_2gf_ham10000")
    p.add_argument("--layer", default="trunk_output.block3")
    p.add_argument("--agreement_dir", default="../outputs/agreement_heldout")
    p.add_argument("--pixel_dir", default="../outputs/pixel_maps")
    p.add_argument("--tcav_dir", default="../outputs/tcav")
    p.add_argument("--tcav_pooling", default="cell_matched",
                   help="which TCAV findings define 'relevant' (cell_matched = full-data CAVs, paper table)")
    p.add_argument("--maps", nargs="+", default=["concept_map", "gradcam", "ig", "occlusion",
                                                   "lesion_prior", "center_prior"])
    return p.parse_args()


def main():
    args = get_args()
    pd.set_option("display.width", 200)
    g = pd.read_csv(os.path.join(args.agreement_dir, "grounding_per_image.csv"))
    g = g[g["map"].isin(args.maps)]

    # predicted class of every Task 2 image, per fold (same prediction the pixel maps explain)
    preds = []
    for f in sorted(g["fold"].unique()):
        z = np.load(os.path.join(args.pixel_dir, f"{args.prefix}_fold{f}_{args.layer}", "task2_pixel_maps.npz"),
                    allow_pickle=True)
        preds.append(pd.DataFrame({"fold": f, "image_id": z["image_id"], "pred": z["pred"].astype(str)}))
    g = g.merge(pd.concat(preds), on=["fold", "image_id"], how="left")

    # relevance from the TCAV findings (toward only)
    t = pd.read_csv(os.path.join(args.tcav_dir, f"{args.prefix}_{args.layer}_{args.tcav_pooling}_combined.csv"))
    t = t[(t["subset"] == "all") & t["finding"].astype(bool) & (t["direction"] == "toward")]
    rel = {c: set(d["class"]) for c, d in t.groupby("concept")}
    print(f"'Relevant' predicted classes per concept (TCAV findings, {args.tcav_pooling}):")
    for c in sorted(g["concept"].unique()):
        print(f"  {c}: {sorted(rel.get(c, set())) or 'none'}")
    g["group"] = ["relevant" if p in rel.get(c, set()) else "other" for c, p in zip(g["concept"], g["pred"])]

    n = g[g["map"] == "concept_map"].groupby(["concept", "group"])["image_id"].count().unstack().fillna(0).astype(int)
    print("\nImage instances per group (all folds):")
    print(n.to_string())

    # per fold means, then across folds
    per = g.groupby(["concept", "map", "group", "fold"])["auroc_matched"].mean().reset_index()
    rows = []
    for (c, m), d in per.groupby(["concept", "map"]):
        r = {"concept": c, "map": m}
        for grp in ["relevant", "other"]:
            v = d[d["group"] == grp]["auroc_matched"].dropna().to_numpy()
            r[f"{grp}_mean"] = v.mean() if len(v) else np.nan
            r[f"{grp}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            r[f"{grp}_p_vs_0.5"] = float(stats.ttest_1samp(v, 0.5).pvalue) if len(v) >= 3 else np.nan
        w = d.pivot(index="fold", columns="group", values="auroc_matched").dropna()
        if {"relevant", "other"} <= set(w.columns) and len(w) >= 3:
            diff = (w["relevant"] - w["other"]).to_numpy()
            r["relevant_minus_other"] = diff.mean()
            r["p_diff"] = float(stats.ttest_1samp(diff, 0).pvalue)
        rows.append(r)
    res = pd.DataFrame(rows)
    out = os.path.join(args.agreement_dir, "grounding_by_class.csv")
    res.to_csv(out, index=False)

    def cell(m, s):
        return "-" if pd.isna(m) else f"{m:.2f}±{s:.2f}" if not pd.isna(s) else f"{m:.2f}"
    order = [m for m in args.maps if m in res["map"].unique()]
    for grp in ["relevant", "other"]:
        res[grp] = [cell(m, s) for m, s in zip(res[f"{grp}_mean"], res[f"{grp}_sd"])]
        print(f"\nGrounding (matched AUROC) - {grp.upper()} predicted classes:")
        print(res.pivot(index="concept", columns="map", values=grp)[order].to_string())
    print("\nRelevant minus other (per-fold paired; p = t-test over folds):")
    print(res[["concept", "map", "relevant_minus_other", "p_diff", "relevant_p_vs_0.5"]]
          .round(3).sort_values(["concept", "map"]).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
