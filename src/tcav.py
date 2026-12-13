"""
TCAV (Testing with Concept Activation Vectors) for the HAM10000 classifiers, using the
ISIC 2018 Task 2 dermoscopic attribute masks as concept labels.

The classifier is NOT retrained. For one fold checkpoint and one layer, this script:
  1. Indexes Task 2: which of the 5 attributes each image contains (cached CSV).
  2. Caches the frozen model's pooled activations for every Task 2 image at the layer.
  3. Trains n_runs linear CAVs per concept (attribute-present images vs. random
     attribute-absent images), plus n_runs random-vs-random CAVs as the null.
  4. On the fold's held-out HAM10000 images, takes the gradient of the true-class logit
     with respect to the layer's feature map, summed over space. That is one backward
     pass per image; every CAV's directional derivative is then a dot product.
  5. TCAV score = fraction of a class's images whose directional derivative is > 0.
     Welch t-test of concept-CAV scores vs. random-CAV scores, Bonferroni-corrected
     over concepts x classes. Scores are also split into correct / incorrect predictions.
  6. Sanity check ("push"): add alpha * mean CAV to the activations, rerun the rest of
     the network, and record the change in the true-class logit.

Why not layer4: after ResNet50's layer4 (or RegNet's last block) there is only global
average pooling and one linear layer, so the gradient is the same for every image and
every TCAV score collapses to exactly 0 or 1. The script refuses those layers.

Concept examples (--pooling cell, default): RegNet's block3 map is 14x14, so each position
covers a 16x16 patch of the 224x224 input. A positive example is the activation vector at one
position covered by the attribute mask; a negative is one position inside the lesion (Task 1
mask) of an image without that attribute. This keeps small attributes (globules, milia-like
cysts) from being diluted by averaging over the whole image, and the CAV can later be applied
at every position to give a 14x14 concept map.

Held-out split (--holdout 0.5, default): half of the Task 2 images, split by image and
stratified by their rarest attribute, are never used to train CAVs, so concept-map grounding
can be measured on unseen images. Results go to folders ending in _<pooling>_heldout; the
split is saved as task2_split_seed<seed>_holdout<h>.csv and is the same for every fold.

Usage (from src/):
    python tcav.py --fold 0                                    # RegNet-Y 3.2GF (default)
    python tcav.py --arch regnet_y_3_2gf --fold 0
    python tcav.py --arch resnet50 --fold 0 --layer layer4.1      # another layer
    python tcav.py --arch resnet50 --fold 0 --n_runs 10           # quick test
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CONCEPTS = ["pigment_network", "negative_network", "streaks", "milia_like_cyst", "globules"]
DEFAULT_LAYER = {"resnet50": "layer3", "regnet_y_3_2gf": "trunk_output.block3"}
# Layers followed only by global pooling + linear head -> constant gradient -> degenerate TCAV
DEGENERATE = {"layer4", "layer4.2", "avgpool", "fc",
              "trunk_output", "trunk_output.block4", "trunk_output.block4.block4-0"}
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="regnet_y_3_2gf", choices=sorted(DEFAULT_LAYER))
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--layer", default=None, help="module name; default layer3 / trunk_output.block3")
    p.add_argument("--ckpt_dir", default=None, help="default: tries ../outputs/models then .")
    p.add_argument("--oof_csv", default=None,
                   help="default: ../outputs/results/<arch>_ham10000_oof_predictions.csv")
    p.add_argument("--ham_img", default="../data/processed/all_images")
    p.add_argument("--task2_img", default="../data/ISIC2018_Task1-2_Training_Input")
    p.add_argument("--task2_mask", default="../data/ISIC2018_Task2_Training_GroundTruth_v3")
    p.add_argument("--task1_mask", default="../data/ISIC2018_Task1_Training_GroundTruth",
                   help="lesion masks (<id>_segmentation.png); used by --pooling cell")
    p.add_argument("--pooling", default="cell_matched", choices=["cell_matched", "cell", "global"],
                   help="cell_matched (default): single feature-map cells inside the attribute mask vs. "
                        "cells of attribute-absent images with the SAME lesion coverage (border cells "
                        "vs. border cells, interior vs. interior). cell: negatives are interior lesion "
                        "cells only (confounds streaks with 'lesion border'). global: whole-image pooling")
    p.add_argument("--cell_thr", type=float, default=0.5,
                   help="min fraction of a feature-map cell covered by a mask to count as inside it")
    p.add_argument("--out_dir", default="../outputs/tcav")
    p.add_argument("--n_runs", type=int, default=50, help="CAVs per concept (and random CAVs)")
    p.add_argument("--max_concept_imgs", type=int, default=150, help="positives per CAV (cap)")
    p.add_argument("--max_target_per_class", type=int, default=300,
                   help="held-out HAM10000 images per class used for scoring (cap)")
    p.add_argument("--min_cav_acc", type=float, default=0.7, help="CAVs below this are dropped")
    p.add_argument("--holdout", type=float, default=0.5,
                   help="fraction of Task 2 images never used to train CAVs, kept for grounding "
                        "(split by image, stratified by the rarest attribute present; 0 = use all)")
    p.add_argument("--split_seed", type=int, default=0, help="seed of the Task 2 split (same for every fold)")
    p.add_argument("--C", type=float, default=0.1, help="inverse L2 strength of the linear probe")
    p.add_argument("--push_per_class", type=int, default=50, help="images per class for push check (0=skip)")
    p.add_argument("--push_fracs", default="0.05,0.1,0.2",
                   help="push sizes as fractions of the mean pooled-activation norm")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.layer = a.layer or DEFAULT_LAYER[a.arch]
    a.prefix = f"{a.arch}_ham10000"
    a.oof_csv = a.oof_csv or f"../outputs/results/{a.prefix}_oof_predictions.csv"
    a.run_tag = a.pooling + ("_heldout" if a.holdout > 0 else "")
    return a


# ---------------------------------------------------------------- model + layer tap
def load_model(args, device):
    dirs = [args.ckpt_dir] if args.ckpt_dir else ["../outputs/models", "."]
    name = f"{args.prefix}_fold{args.fold}.pt"
    path = next((os.path.join(d, name) for d in dirs if os.path.exists(os.path.join(d, name))), None)
    if path is None:
        raise FileNotFoundError(f"{name} not found in {dirs}")
    ckpt = torch.load(path, map_location="cpu")
    classes = ckpt["classes"]
    model = models.resnet50(weights=None) if args.arch == "resnet50" else getattr(models, args.arch)(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()             # eval(): fixed BatchNorm statistics, no dropout
    for prm in model.parameters():
        prm.requires_grad_(False)               # frozen: weights never change
    print(f"Loaded {path}  classes={classes}")
    return model, classes


class LayerTap:
    """Forward hook on one layer. mode 'store': keep activations. 'grad': make the layer
    output a leaf that receives gradients. 'shift': add a vector to every spatial position."""

    def __init__(self, module):
        self.mode, self.act, self.shift = "store", None, None
        module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if self.mode == "grad":
            out = out.detach().requires_grad_(True)
            self.act = out
            return out
        if self.mode == "shift":
            return out + self.shift.view(1, -1, 1, 1)
        self.act = out.detach()
        return None


# ---------------------------------------------------------------- data
class Images(Dataset):
    def __init__(self, paths, draft=False):
        self.paths, self.draft = list(paths), draft

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i])
        if self.draft:                          # Task 2 JPEGs can be ~6000 px: decode smaller
            im.draft("RGB", (448, 448))
        return EVAL_TF(im.convert("RGB")), i


RARITY = ["streaks", "negative_network", "globules", "milia_like_cyst", "pigment_network"]


def split_path(out_dir, seed, holdout):
    return os.path.join(out_dir, f"task2_split_seed{seed}_holdout{holdout:g}.csv")


def task2_split(args, idx_df):
    """Boolean array over idx_df rows: True = may be used to train CAVs, False = held out.
    Stratified by the rarest attribute an image has, so rare concepts split evenly."""
    path = split_path(args.out_dir, args.split_seed, args.holdout)
    if os.path.exists(path):
        s = pd.read_csv(path).set_index("image_id")
        return (s.loc[idx_df["image_id"], "role"] == "cav").to_numpy()
    rng = np.random.default_rng(args.split_seed)
    key = np.full(len(idx_df), "none", dtype=object)
    for c in reversed(RARITY):                       # rarest concept present wins
        key[idx_df[c].values == 1] = c
    role = np.full(len(idx_df), "cav", dtype=object)
    for k in np.unique(key):
        rows = rng.permutation(np.flatnonzero(key == k))
        role[rows[:int(round(args.holdout * len(rows)))]] = "eval"
    pd.DataFrame({"image_id": idx_df["image_id"], "stratum": key, "role": role}).to_csv(path, index=False)
    return role == "cav"


def concept_index(args):
    cache = os.path.join(args.out_dir, "task2_concept_index.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    ids = sorted(f[:-4] for f in os.listdir(args.task2_img) if f.endswith(".jpg"))
    print(f"Indexing {len(ids)} Task 2 images x {len(CONCEPTS)} masks (one-off, cached)...")
    rows = []
    for k, i in enumerate(ids):
        r = {"image_id": i}
        for c in CONCEPTS:
            m = Image.open(os.path.join(args.task2_mask, f"{i}_attribute_{c}.png"))
            r[c] = int(m.getbbox() is not None)  # any non-zero pixel = attribute present
        rows.append(r)
        if (k + 1) % 250 == 0:
            print(f"  {k + 1}/{len(ids)}")
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


@torch.no_grad()
def pooled_task2_acts(model, tap, idx_df, args, device):
    cache = os.path.join(args.out_dir, "cache", f"{args.prefix}_fold{args.fold}_{args.layer}_task2.npy")
    if os.path.exists(cache):
        return np.load(cache)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    paths = [os.path.join(args.task2_img, f"{i}.jpg") for i in idx_df["image_id"]]
    dl = DataLoader(Images(paths, draft=True), batch_size=args.batch_size, num_workers=args.workers)
    tap.mode, out = "store", []
    print(f"Caching {args.layer} activations for {len(paths)} Task 2 images...")
    for b, (x, _) in enumerate(dl):
        model(x.to(device))
        out.append(tap.act.float().mean(dim=(2, 3)).cpu())  # global-average-pool -> (B, C)
        if (b + 1) % 20 == 0:
            print(f"  {(b + 1) * args.batch_size}/{len(paths)}")
    acts = torch.cat(out).numpy()
    np.save(cache, acts)
    return acts


@torch.no_grad()
def task2_maps(model, tap, idx_df, args, device):
    """Full (H, W, C) activation maps of every Task 2 image, cached as a float16 .npy."""
    path = os.path.join(args.out_dir, "cache", f"{args.prefix}_fold{args.fold}_{args.layer}_task2_maps.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + "_partial.npy"
    paths = [os.path.join(args.task2_img, f"{i}.jpg") for i in idx_df["image_id"]]
    dl = DataLoader(Images(paths, draft=True), batch_size=args.batch_size, num_workers=args.workers)
    tap.mode, out, s = "store", None, 0
    print(f"Caching {args.layer} activation maps for {len(paths)} Task 2 images...")
    for b, (x, _) in enumerate(dl):
        model(x.to(device))
        a = tap.act.float().permute(0, 2, 3, 1).cpu().numpy().astype(np.float16)  # (B, H, W, C)
        if out is None:
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                            shape=(len(paths),) + a.shape[1:])
        out[s:s + len(a)] = a
        s += len(a)
        if (b + 1) % 20 == 0:
            print(f"  {s}/{len(paths)}")
    out.flush()
    del out
    os.replace(tmp, path)
    return np.load(path, mmap_mode="r")


def mask_coverage(args, idx_df, H, W):
    """Fraction of each feature-map cell covered by the lesion mask and by each attribute mask.
    Masks get the same Resize((224, 224)) as the images, then are averaged per cell."""
    path = os.path.join(args.out_dir, f"task2_coverage_{H}x{W}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["attr"], d["lesion"]
    assert 224 % H == 0 and 224 % W == 0, (H, W)

    def cov(p):
        m = Image.open(p).convert("L").resize((224, 224), Image.BILINEAR)
        a = np.asarray(m, dtype=np.float32) / 255.0
        return a.reshape(H, 224 // H, W, 224 // W).mean(axis=(1, 3))

    n_img = len(idx_df)
    attr = np.zeros((n_img, len(CONCEPTS), H, W), np.float16)
    les = np.zeros((n_img, H, W), np.float16)
    print(f"Computing mask coverage per {H}x{W} cell (one-off, cached)...")
    for n, i in enumerate(idx_df["image_id"]):
        les[n] = cov(os.path.join(args.task1_mask, f"{i}_segmentation.png"))
        for k, c in enumerate(CONCEPTS):
            if idx_df[c].iat[n]:                     # absent masks are all zero: skip reading them
                attr[n, k] = cov(os.path.join(args.task2_mask, f"{i}_attribute_{c}.png"))
        if (n + 1) % 250 == 0:
            print(f"  {n + 1}/{n_img}")
    np.savez_compressed(path, attr=attr, lesion=les)
    return attr, les


def train_cell_cavs(maps, attr, les, idx_df, args, rng, matched=False, use=None):
    """CAVs from single feature-map positions. Positives come from different images; with
    matched=True each negative cell has the same lesion-coverage bin as a positive cell
    (bins 0-0.25, 0.25-0.5, 0.5-0.75, 0.75-1), so the probe cannot separate the sets by
    'lesion border vs. lesion interior' alone."""
    use = np.ones(len(les), bool) if use is None else use
    lesf = les.astype(np.float32)
    lesion_cells = [np.argwhere(lesf[n] >= args.cell_thr) for n in range(len(les))]
    edges = np.array([0.25, 0.5, 0.75])
    bin_cells = [[np.argwhere(np.digitize(lesf[n], edges) == b) for b in range(4)] for n in range(len(les))]

    def cell(n, cells):
        h, w = cells[rng.integers(len(cells))]
        return np.asarray(maps[n, h, w], dtype=np.float32)

    cavs, rows = [], []
    for k, c in enumerate(CONCEPTS):
        pos_cells = {}
        for n in np.flatnonzero((idx_df[c].values == 1) & use):
            a = attr[n, k].astype(np.float32)
            cells = np.argwhere(a >= args.cell_thr)
            if len(cells) == 0 and a.max() >= 0.1:  # very small attribute: use its best-covered cell
                cells = np.argwhere(a == a.max())
            if len(cells):
                pos_cells[n] = cells
        pos_imgs = np.array(sorted(pos_cells))
        absent = np.flatnonzero((idx_df[c].values == 0) & use)
        neg_imgs = np.array([n for n in absent if len(lesion_cells[n])])
        neg_by_bin = [np.array([n for n in absent if len(bin_cells[n][b])]) for b in range(4)]
        n_set = min(len(pos_imgs), args.max_concept_imgs)
        print(f"  {c:17s}: {len(pos_imgs)} images with usable attribute cells, {n_set} per CAV")
        for r in range(args.n_runs):
            pimgs = rng.choice(pos_imgs, n_set, replace=False)
            pc = [pos_cells[i][rng.integers(len(pos_cells[i]))] for i in pimgs]
            P = np.stack([np.asarray(maps[i, h, w], dtype=np.float32) for i, (h, w) in zip(pimgs, pc)])
            pcov = np.array([lesf[i, h, w] for i, (h, w) in zip(pimgs, pc)])
            if matched:
                pbin = np.digitize(pcov, edges)
                Q, ncov = [], []
                for b in range(4):
                    m = int((pbin == b).sum())
                    if m == 0:
                        continue
                    pool = neg_by_bin[b]
                    for i in rng.choice(pool, m, replace=len(pool) < m):
                        h, w = bin_cells[i][b][rng.integers(len(bin_cells[i][b]))]
                        Q.append(np.asarray(maps[i, h, w], dtype=np.float32))
                        ncov.append(lesf[i, h, w])
                Q, ncov = np.stack(Q), np.array(ncov)
            else:
                nimgs = rng.choice(neg_imgs, n_set, replace=False)
                nc = [lesion_cells[i][rng.integers(len(lesion_cells[i]))] for i in nimgs]
                Q = np.stack([np.asarray(maps[i, h, w], dtype=np.float32) for i, (h, w) in zip(nimgs, nc)])
                ncov = np.array([lesf[i, h, w] for i, (h, w) in zip(nimgs, nc)])
            v, acc = train_cav(P, Q, args.C, int(rng.integers(1e9)))
            cavs.append(v)
            rows.append({"concept": c, "run": r, "n_per_set": n_set, "cav_acc": acc,
                         "pos_lesion_cov": float(pcov.mean()), "neg_lesion_cov": float(ncov.mean())})
    any_imgs = np.array([n for n in np.flatnonzero(use) if len(lesion_cells[n])])
    n_set = args.max_concept_imgs
    for r in range(args.n_runs):                 # random lesion cells vs. random lesion cells
        perm = rng.permutation(any_imgs)
        A = np.stack([cell(i, lesion_cells[i]) for i in perm[:n_set]])
        B = np.stack([cell(i, lesion_cells[i]) for i in perm[n_set:2 * n_set]])
        v, acc = train_cav(A, B, args.C, int(rng.integers(1e9)))
        cavs.append(v)
        rows.append({"concept": "random", "run": r, "n_per_set": n_set, "cav_acc": acc})
    return np.stack(cavs), pd.DataFrame(rows)


# ---------------------------------------------------------------- CAVs
def train_cav(pos, neg, C, seed):
    X = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xtr), ytr)
    acc = clf.score(sc.transform(Xte), yte)
    w = clf.coef_[0] / sc.scale_                # direction back in raw activation space
    return w / np.linalg.norm(w), acc


def train_all_cavs(acts, idx_df, args, rng, use=None):
    use = np.ones(len(acts), bool) if use is None else use
    cavs, rows = [], []
    for c in CONCEPTS:
        pos = np.flatnonzero((idx_df[c].values == 1) & use)
        neg = np.flatnonzero((idx_df[c].values == 0) & use)
        n = min(len(pos), args.max_concept_imgs)
        print(f"  {c:17s}: {len(pos)} positive images, {n} per CAV")
        for r in range(args.n_runs):
            p = rng.choice(pos, n, replace=False)
            q = rng.choice(neg, n, replace=False)
            v, acc = train_cav(acts[p], acts[q], args.C, int(rng.integers(1e9)))
            cavs.append(v)
            rows.append({"concept": c, "run": r, "n_per_set": n, "cav_acc": acc})
    n = args.max_concept_imgs
    for r in range(args.n_runs):                 # random vs. random: the null distribution
        perm = rng.permutation(np.flatnonzero(use))
        v, acc = train_cav(acts[perm[:n]], acts[perm[n:2 * n]], args.C, int(rng.integers(1e9)))
        cavs.append(v)
        rows.append({"concept": "random", "run": r, "n_per_set": n, "cav_acc": acc})
    return np.stack(cavs), pd.DataFrame(rows)


# ---------------------------------------------------------------- targets + gradients
def pick_targets(args, classes, rng):
    oof = pd.read_csv(args.oof_csv)
    t = oof[oof["fold"] == args.fold].copy()     # held out for THIS checkpoint
    parts = []
    for c in classes:
        sub = t[t["true"] == c]
        if len(sub) > args.max_target_per_class:
            sub = sub.sample(args.max_target_per_class, random_state=int(rng.integers(1e9)))
        parts.append(sub)
    t = pd.concat(parts).reset_index(drop=True)
    t["correct"] = (t["true"] == t["pred"]).astype(int)
    t["cls_idx"] = [classes.index(c) for c in t["true"]]
    return t


def target_grads(model, tap, tgt, args, device):
    paths = [os.path.join(args.ham_img, f"{i}.jpg") for i in tgt["image_id"]]
    dl = DataLoader(Images(paths), batch_size=args.batch_size, num_workers=args.workers)
    cls = torch.tensor(tgt["cls_idx"].values)
    grads, preds, norms = [], [], []
    tap.mode = "grad"
    for x, i in dl:
        logits = model(x.to(device))
        # Samples are independent in eval mode, so one backward gives per-image gradients.
        logits[torch.arange(len(i)), cls[i].to(device)].sum().backward()
        grads.append(tap.act.grad.float().sum(dim=(2, 3)).cpu())       # (B, C)
        norms.append(tap.act.detach().float().mean(dim=(2, 3)).norm(dim=1).cpu())
        preds.append(logits.argmax(1).cpu())
    tap.mode = "store"
    return torch.cat(grads).numpy(), torch.cat(preds).numpy(), torch.cat(norms).numpy()


@torch.no_grad()
def push_check(model, tap, tgt, mean_cavs, act_norm, args, device, rng):
    if args.push_per_class <= 0:
        return pd.DataFrame()
    sub = pd.concat([d.sample(min(len(d), args.push_per_class), random_state=int(rng.integers(1e9)))
                     for _, d in tgt.groupby("true")])
    x_all = torch.stack([EVAL_TF(Image.open(os.path.join(args.ham_img, f"{i}.jpg")).convert("RGB"))
                         for i in sub["image_id"]])
    cls = torch.tensor(sub["cls_idx"].values)

    def true_logits():
        out = []
        for s in range(0, len(x_all), args.batch_size):
            lg = model(x_all[s:s + args.batch_size].to(device)).float().cpu()
            out.append(lg[torch.arange(len(lg)), cls[s:s + args.batch_size]])
        return torch.cat(out)

    tap.mode = "store"
    base = true_logits()
    rows = []
    for c, v in mean_cavs.items():
        for f in [float(s) for s in args.push_fracs.split(",")]:
            tap.mode, tap.shift = "shift", torch.tensor(v * f * act_norm, dtype=torch.float32, device=device)
            delta = (true_logits() - base).numpy()
            for k in sorted(sub["true"].unique()):
                m = (sub["true"] == k).values
                rows.append({"concept": c, "class": k, "push_frac": f,
                             "mean_logit_change": float(delta[m].mean()),
                             "frac_increased": float((delta[m] > 0).mean()), "n": int(m.sum())})
    tap.mode, tap.shift = "store", None
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    args = get_args()
    if args.layer in DEGENERATE:
        raise SystemExit(f"--layer {args.layer} is followed only by pooling + a linear head, so TCAV "
                         f"would be constant (0 or 1). Use an earlier layer, e.g. {DEFAULT_LAYER[args.arch]}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed + args.fold)
    torch.manual_seed(args.seed)
    run_dir = os.path.join(args.out_dir, f"{args.prefix}_fold{args.fold}_{args.layer}_{args.run_tag}")
    os.makedirs(run_dir, exist_ok=True)

    model, classes = load_model(args, device)
    tap = LayerTap(dict(model.named_modules())[args.layer])

    idx_df = concept_index(args)
    print("Images per concept:", {c: int(idx_df[c].sum()) for c in CONCEPTS})
    use = task2_split(args, idx_df) if args.holdout > 0 else np.ones(len(idx_df), bool)
    if args.holdout > 0:
        print(f"Held-out split: {int(use.sum())} images for CAV training, {int((~use).sum())} kept for grounding")
        print("  CAV-training images per concept:", {c: int(idx_df[c].values[use].sum()) for c in CONCEPTS})

    if args.pooling == "global":
        acts = pooled_task2_acts(model, tap, idx_df, args, device)
        print(f"Training CAVs at {args.layer} ({acts.shape[1]}-d, whole-image pooling)...")
        cavs, cav_df = train_all_cavs(acts, idx_df, args, rng, use)
    else:
        maps = task2_maps(model, tap, idx_df, args, device)
        H, W, C = maps.shape[1:]
        attr, les = mask_coverage(args, idx_df, H, W)
        print(f"Training CAVs at {args.layer} ({C}-d, single {H}x{W} cells)...")
        cavs, cav_df = train_cell_cavs(maps, attr, les, idx_df, args, rng,
                                       matched=args.pooling == "cell_matched", use=use)
    cav_df["valid"] = (cav_df["cav_acc"] >= args.min_cav_acc) | (cav_df["concept"] == "random")
    np.savez(os.path.join(run_dir, "cavs.npz"), cavs=cavs, concept=cav_df["concept"].values,
             cav_acc=cav_df["cav_acc"].values)

    tgt = pick_targets(args, classes, rng)
    print(f"Scoring on {len(tgt)} held-out HAM10000 images of fold {args.fold}...")
    G, preds, norms = target_grads(model, tap, tgt, args, device)
    agree = (np.array(classes)[preds] == tgt["pred"].values).mean()
    print(f"  recomputed predictions match the OOF csv for {agree:.1%} of images")

    D = G @ cavs.T                                # directional derivatives (images x CAVs)
    runs, summ, per_img = [], [], []
    n_tests = len(CONCEPTS) * len(classes)
    for k in classes:
        for subset in ["all", "correct", "incorrect"]:
            m = (tgt["true"] == k).to_numpy(copy=True)
            if subset != "all":
                m = m & (tgt["correct"].to_numpy() == (1 if subset == "correct" else 0))
            if m.sum() < 10:
                continue
            scores = (D[m] > 0).mean(axis=0)
            rnd = scores[(cav_df["concept"] == "random").values]
            for c in CONCEPTS:
                sel = ((cav_df["concept"] == c) & cav_df["valid"]).values
                s = scores[sel]
                for r, val in zip(cav_df.loc[sel, "run"], s):
                    runs.append({"class": k, "subset": subset, "concept": c, "run": r, "tcav": val})
                t, pv = stats.ttest_ind(s, rnd, equal_var=False) if len(s) > 1 else (np.nan, np.nan)
                summ.append({"class": k, "subset": subset, "concept": c, "n_images": int(m.sum()),
                             "n_valid_cavs": int(sel.sum()),
                             "mean_cav_acc": float(cav_df.loc[sel, "cav_acc"].mean()) if sel.any() else np.nan,
                             "tcav_mean": float(s.mean()) if len(s) else np.nan,
                             "tcav_std": float(s.std(ddof=1)) if len(s) > 1 else np.nan,
                             "random_mean": float(rnd.mean()), "random_std": float(rnd.std(ddof=1)),
                             "t": float(t), "p": float(pv), "p_bonf": float(min(1.0, pv * n_tests)),
                             "significant": bool(pv * n_tests < 0.05)})
    for c in CONCEPTS:                            # per-image view, for the Grad-CAM bridge later
        sel = ((cav_df["concept"] == c) & cav_df["valid"]).values
        if not sel.any():
            continue
        d = D[:, sel]
        per_img.append(pd.DataFrame({"image_id": tgt["image_id"], "true": tgt["true"], "pred": tgt["pred"],
                                     "correct": tgt["correct"], "concept": c,
                                     "mean_dir_deriv": d.mean(1), "frac_cavs_positive": (d > 0).mean(1)}))

    mean_cavs = {}
    for c in CONCEPTS:
        sel = ((cav_df["concept"] == c) & cav_df["valid"]).values
        if sel.any():
            v = cavs[sel].mean(0)
            mean_cavs[c] = v / np.linalg.norm(v)
    push = push_check(model, tap, tgt, mean_cavs, float(norms.mean()), args, device, rng)

    summ = pd.DataFrame(summ)
    cav_df.to_csv(os.path.join(run_dir, "cav_accuracy.csv"), index=False)
    pd.DataFrame(runs).to_csv(os.path.join(run_dir, "tcav_runs.csv"), index=False)
    summ.to_csv(os.path.join(run_dir, "tcav_summary.csv"), index=False)
    if per_img:
        pd.concat(per_img).to_csv(os.path.join(run_dir, "tcav_per_image.csv"), index=False)
    push.to_csv(os.path.join(run_dir, "push_check.csv"), index=False)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("\nCAV held-out accuracy (mean over runs):")
    print(cav_df.groupby("concept")["cav_acc"].agg(["mean", "min"]).round(3).to_string())
    if "pos_lesion_cov" in cav_df:
        print("\nMean lesion coverage of CAV examples (positives vs. negatives):")
        print(cav_df.groupby("concept")[["pos_lesion_cov", "neg_lesion_cov"]].mean().round(2).to_string())
    print("\nTCAV, all held-out images (* = significant after Bonferroni):")
    a = summ[summ["subset"] == "all"].copy()
    a["cell"] = a["tcav_mean"].round(2).astype(str) + np.where(a["significant"], "*", "")
    print(a.pivot(index="concept", columns="class", values="cell").to_string())
    print(f"\nRandom-CAV mean TCAV: {a['random_mean'].mean():.2f}.  Results in {run_dir}")


if __name__ == "__main__":  # required on Windows for DataLoader workers
    main()
