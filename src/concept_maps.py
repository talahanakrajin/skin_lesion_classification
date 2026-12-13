"""
Step 4 (+ Grad-CAM half of step 5): concept maps and Grad-CAM for RegNet at the TCAV layer.

For one fold checkpoint, every image gets, at trunk_output.block3 (14x14 grid):
  concept_map[k]  = CAV_k . activation at each cell     -> where RegNet represents concept k
  sens_map[k]     = CAV_k . gradient at each cell       -> where concept k pushes the explained
                                                           class (its cells sum to the per-image
                                                           TCAV directional derivative)
  cam             = Grad-CAM at the same layer          -> pixel-attribution baseline
Grad-CAM and sens_map explain the PREDICTED class. CAV_k is the normalised mean of the fold's
valid CAVs (probe accuracy >= 0.70) from tcav.py; concepts with fewer than --min_valid_cavs
valid CAVs are skipped (milia-like cysts).

Image sets:
  ham   : the fold's held-out HAM10000 images (true labels, so correct vs incorrect)
  task2 : all ISIC 2018 Task 2 images (attribute masks, so grounding)

Outputs (../outputs/concept_maps/<prefix>_fold<k>_<layer>/): ham_maps.npz, task2_maps.npz,
and example figures in ../outputs/figures/concept_maps/.

Usage (from src/):
    python concept_maps.py --fold 0                  # both sets + figures
    python concept_maps.py --fold 0 --sets ham       # only HAM10000 (fast)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

import tcav as T


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="regnet_y_3_2gf", choices=sorted(T.DEFAULT_LAYER))
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--layer", default=None)
    p.add_argument("--pooling", default="cell_matched_heldout",
                   help="run tag of the tcav.py folder to take CAVs from")
    p.add_argument("--sets", nargs="+", default=["ham", "task2"], choices=["ham", "task2"])
    p.add_argument("--ckpt_dir", default=None)
    p.add_argument("--oof_csv", default=None)
    p.add_argument("--ham_img", default="../data/processed/all_images")
    p.add_argument("--task2_img", default="../data/ISIC2018_Task1-2_Training_Input")
    p.add_argument("--task2_mask", default="../data/ISIC2018_Task2_Training_GroundTruth_v3")
    p.add_argument("--tcav_dir", default="../outputs/tcav")
    p.add_argument("--out_dir", default=None, help="default: ../outputs/concept_maps[_heldout]")
    p.add_argument("--fig_dir", default=None, help="default: ../outputs/figures/concept_maps[_heldout]")
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--holdout", type=float, default=0.5)
    p.add_argument("--n_figures", type=int, default=6, help="example rows per concept (0 = none)")
    p.add_argument("--min_valid_cavs", type=int, default=10)
    p.add_argument("--min_cav_acc", type=float, default=0.7)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args()
    a.layer = a.layer or T.DEFAULT_LAYER[a.arch]
    a.prefix = f"{a.arch}_ham10000"
    suffix = "_heldout" if a.pooling.endswith("_heldout") else ""
    a.out_dir = a.out_dir or f"../outputs/concept_maps{suffix}"
    a.fig_dir = a.fig_dir or f"../outputs/figures/concept_maps{suffix}"
    a.oof_csv = a.oof_csv or f"../outputs/results/{a.prefix}_oof_predictions.csv"
    return a


def load_cavs(args):
    d = os.path.join(args.tcav_dir, f"{args.prefix}_fold{args.fold}_{args.layer}_{args.pooling}")
    z = np.load(os.path.join(d, "cavs.npz"), allow_pickle=True)
    cavs, concept, acc = z["cavs"], z["concept"].astype(str), z["cav_acc"]
    names, vecs = [], []
    for c in T.CONCEPTS:
        sel = (concept == c) & (acc >= args.min_cav_acc)
        if sel.sum() < args.min_valid_cavs:
            print(f"  {c}: {sel.sum()} valid CAVs -> skipped")
            continue
        v = cavs[sel].mean(0)
        names.append(c)
        vecs.append(v / np.linalg.norm(v))
        print(f"  {c}: mean of {sel.sum()} valid CAVs")
    return names, np.stack(vecs)


def run(model, tap, paths, draft, V, device, args, label):
    dl = DataLoader(T.Images(paths, draft=draft), batch_size=args.batch_size, num_workers=args.workers)
    Vt = torch.tensor(V, dtype=torch.float32, device=device)
    out = {"cam": [], "concept_map": [], "sens_map": [], "logits": []}
    tap.mode = "grad"
    print(f"{label}: {len(paths)} images")
    for b, (x, _) in enumerate(dl):
        logits = model(x.to(device))
        pred = logits.argmax(1)
        logits.gather(1, pred[:, None]).sum().backward()   # explain the predicted class
        A = tap.act.detach().float()                       # (B, C, H, W)
        G = tap.act.grad.float()
        cam = F.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1))         # Grad-CAM, (B, H, W)
        out["cam"].append(cam.cpu().half())
        out["concept_map"].append(torch.einsum("bchw,kc->bkhw", A, Vt).cpu().half())
        out["sens_map"].append(torch.einsum("bchw,kc->bkhw", G, Vt).cpu().half())
        out["logits"].append(logits.detach().float().cpu())
        if (b + 1) % 20 == 0:
            print(f"  {(b + 1) * args.batch_size}/{len(paths)}")
    tap.mode = "store"
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def upsample(m, size=224):
    t = torch.tensor(np.asarray(m, np.float32))[None, None]
    u = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    return (u - u.min()) / (u.max() - u.min() + 1e-8)


def figures(args, idx, names, res, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(args.fig_dir, exist_ok=True)
    rng = np.random.default_rng(args.fold)
    pred = res["logits"].argmax(1)
    for k, c in enumerate(names):
        pos = np.flatnonzero(idx[c].values == 1)
        sp = T.split_path(args.tcav_dir, args.split_seed, args.holdout)
        if args.pooling.endswith("_heldout") and os.path.exists(sp):
            role = pd.read_csv(sp).set_index("image_id").loc[idx["image_id"], "role"].to_numpy()
            pos = pos[role[pos] == "eval"]          # show only images the CAVs never saw
        pick = rng.choice(pos, min(args.n_figures, len(pos)), replace=False)
        fig, ax = plt.subplots(len(pick), 4, figsize=(10, 2.6 * len(pick)), squeeze=False)
        for r, n in enumerate(pick):
            iid = idx["image_id"].iat[n]
            im = Image.open(os.path.join(args.task2_img, f"{iid}.jpg"))
            im.draft("RGB", (448, 448))
            im = np.asarray(im.convert("RGB").resize((224, 224)))
            m = np.asarray(Image.open(os.path.join(args.task2_mask, f"{iid}_attribute_{c}.png"))
                           .convert("L").resize((224, 224)))
            panels = [(None, iid), (np.ma.masked_where(m < 128, m), f"{c} (expert mask)"),
                      (upsample(res["concept_map"][n, k]), "concept map"),
                      (upsample(res["cam"][n]), f"Grad-CAM ({classes[pred[n]]})")]
            for j, (ov, title) in enumerate(panels):
                ax[r, j].imshow(im)
                if ov is not None:
                    ax[r, j].imshow(ov, alpha=0.5, cmap="Reds" if j == 1 else "jet")
                ax[r, j].set_title(title, fontsize=8)
                ax[r, j].axis("off")
        fig.tight_layout()
        path = os.path.join(args.fig_dir, f"{args.prefix}_fold{args.fold}_{c}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"  saved {path}")


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.out_dir, f"{args.prefix}_fold{args.fold}_{args.layer}")
    os.makedirs(run_dir, exist_ok=True)

    model, classes = T.load_model(args, device)
    tap = T.LayerTap(dict(model.named_modules())[args.layer])
    print("Concepts:")
    names, V = load_cavs(args)

    if "ham" in args.sets:
        oof = pd.read_csv(args.oof_csv)
        t = oof[oof["fold"] == args.fold].reset_index(drop=True)
        res = run(model, tap, [os.path.join(args.ham_img, f"{i}.jpg") for i in t["image_id"]],
                  False, V, device, args, f"HAM10000 fold {args.fold} held-out")
        pred = np.array(classes)[res["logits"].argmax(1)]
        print(f"  predictions match the OOF csv for {(pred == t['pred'].values).mean():.1%} of images")
        np.savez_compressed(os.path.join(run_dir, "ham_maps.npz"), image_id=t["image_id"].values,
                            true=t["true"].values, pred=pred, correct=(pred == t["true"].values),
                            concepts=np.array(names), classes=np.array(classes), **res)

    if "task2" in args.sets:
        idx = T.concept_index(argparse.Namespace(out_dir=args.tcav_dir, task2_img=args.task2_img,
                                                 task2_mask=args.task2_mask))
        res = run(model, tap, [os.path.join(args.task2_img, f"{i}.jpg") for i in idx["image_id"]],
                  True, V, device, args, "ISIC 2018 Task 2")
        np.savez_compressed(os.path.join(run_dir, "task2_maps.npz"), image_id=idx["image_id"].values,
                            present=idx[names].values, pred=np.array(classes)[res["logits"].argmax(1)],
                            concepts=np.array(names), classes=np.array(classes), **res)
        if args.n_figures > 0:
            figures(args, idx, names, res, classes)

    print(f"Saved maps in {run_dir}")


if __name__ == "__main__":
    main()
