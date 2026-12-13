"""
Combine tcav.py results across CV folds into one table.

Each fold is a separately trained RegNet, so the 5 folds are treated as 5 replicates.
For every (concept, class, subset):
  per fold : effect = mean TCAV of valid concept CAVs - mean TCAV of random CAVs.
             A fold is used only if it has >= --min_valid_cavs valid concept CAVs.
  across folds:
    sign_consistent  = folds whose effect has the majority sign
    push_agree       = folds whose push (logit change at --push_frac) has that same sign
    p_folds          = one-sample t-test of the fold effects against 0 (model-level, conservative)
    p_stouffer       = per-fold Welch p-values combined with Stouffer's method, signed by
                       each fold's effect direction (uses the within-fold CAV evidence)
    Bonferroni is applied to both, over the (concept, class) pairs that could be tested.
  finding = p_stouffer_bonf < 0.05, and sign_consistent and push_agree >= --min_consistent.

Usage (from src/):
    python tcav_combine.py                          # folds 0-4, RegNet, block3, cell pooling
    python tcav_combine.py --folds 0 1              # only the folds finished so far
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../outputs/tcav")
    p.add_argument("--prefix", default="regnet_y_3_2gf_ham10000")
    p.add_argument("--layer", default="trunk_output.block3")
    p.add_argument("--pooling", default="cell_matched_heldout",
                   help="run tag of the tcav.py folders, e.g. cell_matched_heldout or cell_matched")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--min_valid_cavs", type=int, default=10)
    p.add_argument("--min_consistent", type=int, default=4,
                   help="folds that must agree in sign (and in push sign); capped at folds used")
    p.add_argument("--push_frac", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.05)
    return p.parse_args()


def load(args):
    summ, push, cav = [], [], []
    for f in args.folds:
        d = os.path.join(args.out_dir, f"{args.prefix}_fold{f}_{args.layer}_{args.pooling}")
        if not os.path.exists(os.path.join(d, "tcav_summary.csv")):
            print(f"fold {f}: no results in {d}, skipped")
            continue
        s = pd.read_csv(os.path.join(d, "tcav_summary.csv")); s["fold"] = f; summ.append(s)
        c = pd.read_csv(os.path.join(d, "cav_accuracy.csv")); c["fold"] = f; cav.append(c)
        pp = os.path.join(d, "push_check.csv")
        if os.path.exists(pp) and os.path.getsize(pp) > 5:
            q = pd.read_csv(pp)
            q = q[np.isclose(q["push_frac"], args.push_frac)]
            q["fold"] = f
            push.append(q)
    if not summ:
        raise SystemExit("no fold results found")
    push = pd.concat(push) if push else pd.DataFrame(columns=["concept", "class", "fold", "mean_logit_change"])
    return pd.concat(summ), push, pd.concat(cav)


def stouffer(ps, signs):
    """Combine two-sided p-values from folds into one two-sided p, keeping direction."""
    ps = np.clip(np.asarray(ps, float), 1e-300, 1.0)
    z = np.asarray(signs, float) * stats.norm.isf(ps / 2)
    Z = z.sum() / np.sqrt(len(z))
    return float(2 * stats.norm.sf(abs(Z))), float(Z)


def main():
    args = get_args()
    summ, push, cav = load(args)
    folds = sorted(int(f) for f in summ["fold"].unique())
    print(f"Folds found: {folds}\n")

    # ---- concept validity per fold
    v = cav[cav["concept"] != "random"].groupby(["concept", "fold"]).agg(
        valid=("cav_acc", lambda x: int((x >= 0.7).sum())), acc=("cav_acc", "mean")).reset_index()
    print("Valid CAVs per fold (mean probe accuracy):")
    print(v.assign(cell=v["valid"].astype(str) + " (" + v["acc"].round(2).astype(str) + ")")
          .pivot(index="concept", columns="fold", values="cell").to_string(), "\n")

    summ = summ.copy()
    summ["effect"] = summ["tcav_mean"] - summ["random_mean"]
    summ["usable"] = summ["n_valid_cavs"] >= args.min_valid_cavs
    pushi = push.set_index(["concept", "class", "fold"])["mean_logit_change"] if len(push) else None

    rows = []
    for (concept, cls, subset), g in summ.groupby(["concept", "class", "subset"]):
        g = g[g["usable"] & g["effect"].notna()]
        r = {"concept": concept, "class": cls, "subset": subset, "n_folds": len(g)}
        for f in folds:
            gf = g[g["fold"] == f]
            r[f"tcav_f{f}"] = float(gf["tcav_mean"].iloc[0]) if len(gf) else np.nan
        if len(g) == 0:
            rows.append(r)
            continue
        eff = g["effect"].to_numpy()
        sign = 1.0 if np.sum(np.sign(eff)) >= 0 else -1.0
        r.update({"tcav_mean": float(g["tcav_mean"].mean()), "random_mean": float(g["random_mean"].mean()),
                  "effect_mean": float(eff.mean()), "direction": "toward" if sign > 0 else "away",
                  "sign_consistent": int((np.sign(eff) == sign).sum())})
        if pushi is not None and subset == "all":
            pv = [pushi.get((concept, cls, f), np.nan) for f in g["fold"]]
            r["push_mean"] = float(np.nanmean(pv)) if not np.all(np.isnan(pv)) else np.nan
            r["push_agree"] = int(np.nansum(np.sign(pv) == sign))
        if len(g) >= 3:
            r["p_folds"] = float(stats.ttest_1samp(eff, 0.0).pvalue)
        if g["p"].notna().all():
            r["p_stouffer"], r["z_stouffer"] = stouffer(g["p"].to_numpy(), np.sign(eff))
        rows.append(r)
    res = pd.DataFrame(rows)

    # ---- Bonferroni over testable pairs, separately per subset
    for subset in res["subset"].unique():
        m = res["subset"] == subset
        for col in ["p_folds", "p_stouffer"]:
            if col in res:
                k = int(res.loc[m, col].notna().sum())
                res.loc[m, col + "_bonf"] = (res.loc[m, col] * k).clip(upper=1.0)
    need = min(args.min_consistent, len(folds))
    res["finding"] = ((res.get("p_stouffer_bonf", 1.0) < args.alpha)
                      & (res["sign_consistent"] >= need)
                      & ((res.get("push_agree", need) >= need) | (res["subset"] != "all")))

    # a correct/incorrect row only counts if the same pair is a finding on all images
    # (those rows have no push check of their own)
    ok_all = set(map(tuple, res[(res["subset"] == "all") & res["finding"]][["concept", "class"]].values))
    sub = res["subset"] != "all"
    res.loc[sub, "finding"] = res.loc[sub, "finding"].to_numpy() & np.array([
        (c, k) in ok_all for c, k in zip(res.loc[sub, "concept"], res.loc[sub, "class"])])

    out = os.path.join(args.out_dir, f"{args.prefix}_{args.layer}_{args.pooling}_combined.csv")
    res.to_csv(out, index=False)

    a = res[res["subset"] == "all"].copy()
    a["cell"] = a["tcav_mean"].round(2).astype(str) + np.where(a["finding"], "*", "")
    a.loc[a["n_folds"] == 0, "cell"] = "-"
    print(f"Mean TCAV across folds (* = finding: Stouffer Bonferroni p < {args.alpha}, "
          f"same sign in >= {need}/{len(folds)} folds, push agrees in >= {need}; '-' = too few valid CAVs):")
    print(a.pivot(index="concept", columns="class", values="cell").to_string(), "\n")

    cols = ["concept", "class", "direction", "n_folds", "tcav_mean", "effect_mean", "sign_consistent",
            "push_agree", "push_mean", "p_stouffer_bonf", "p_folds_bonf"] + [f"tcav_f{f}" for f in folds]
    cols = [c for c in cols if c in a]
    print("Findings:")
    print(a[a["finding"]][cols].sort_values(["class", "concept"]).round(3).to_string(index=False) or "  none")

    # ---- correct vs incorrect, for the findings only (descriptive)
    ci = res[res["subset"].isin(["correct", "incorrect"])]
    f_pairs = set(map(tuple, a[a["finding"]][["concept", "class"]].values))
    ci = ci[[(c, k) in f_pairs for c, k in zip(ci["concept"], ci["class"])]]
    if len(ci):
        print("\nFindings split by prediction correctness (mean TCAV across folds):")
        print(ci.pivot_table(index=["concept", "class"], columns="subset", values="tcav_mean").round(3).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
