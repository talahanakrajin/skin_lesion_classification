"""
Step 5: pixel-attribution maps for RegNet, on the same 14x14 grid as the concept maps.

Methods (all explain the PREDICTED class, same as concept_maps.py):
  gradcam     Grad-CAM at trunk_output.block3                     (pytorch-grad-cam)
  gradcampp   Grad-CAM++ at trunk_output.block3                   (pytorch-grad-cam)
  scorecam    Score-CAM at trunk_output.block3 (gradient-free), implemented here following
              Wang et al. 2020: each channel's upsampled, [0,1]-normalised activation masks the
              input; its weight is the rise in predicted-class probability over a gray image
  ig          Integrated Gradients, baseline = 0 (ImageNet-mean gray after normalisation)  (Captum)
  smoothgrad  SmoothGrad: mean |gradient| over noisy copies       (Captum NoiseTunnel + Saliency)
  occlusion   drop in the class score when one 16x16 cell is grayed out   (Captum Occlusion)
  lime        LIME over a --perturb_grid x --perturb_grid patch grid, ridge surrogate   (Captum Lime)
  kernelshap  KernelSHAP over the same patch grid                 (Captum KernelShap)
              Default grid 7x7 = 49 patches of 32x32 px (each = 2x2 cells of the 14x14 grid): with
              500 samples, 196 players (14x14) gave mostly sampling noise; 49 players are stable.
DeepSHAP / DeepLIFT are NOT used: RegNet-Y's squeeze-and-excitation blocks multiply two branches,
which DeepLIFT's rules do not handle correctly.

Every map is reduced to 14x14 cells (16x16 input pixels each): signed methods (ig, occlusion,
lime, kernelshap) keep their sign (cell sum or cell value); smoothgrad is a magnitude (cell mean);
CAM methods are cell means of their 224x224 maps.

The perturbation methods are slow, so they run on a fixed, seeded subset:
  ham   : up to --max_per_class held-out images per true class of the fold
  task2 : up to --task2_per_concept images per usable concept (attribute present)
Results are merged into the output file, so methods can be run in separate calls.

Default: --methods gradcam ig occlusion (one per family, see DEFAULT_METHODS).

Usage (from src/, after `pip install captum`):
    python pixel_maps.py --fold 0 --max_per_class 3 --task2_per_concept 3     # quick test
    python pixel_maps.py --fold 0                                             # all methods
    python pixel_maps.py --fold 0 --methods lime kernelshap                   # only some
"""
import argparse
import faulthandler
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

import tcav as T

faulthandler.enable()   # print the failing line if the process crashes hard

ALL_METHODS = ["gradcam", "gradcampp", "scorecam", "ig", "smoothgrad", "occlusion", "lime", "kernelshap"]
# Methods used in the paper: one per family. Activation-based at the TCAV layer (Grad-CAM),
# gradient-based at pixel level (Integrated Gradients), perturbation-based / model-agnostic
# (Occlusion: deterministic, ~196 forward passes per image; KernelSHAP was too slow on the
# project GPU at 7-8 s/image). The others stay available via --methods.
DEFAULT_METHODS = ["gradcam", "ig", "occlusion"]
CAM_METHODS = {"gradcam", "gradcampp", "scorecam"}
G = 14          # grid cells per side
P = 224 // G    # pixels per cell


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="regnet_y_3_2gf", choices=sorted(T.DEFAULT_LAYER))
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--layer", default=None)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS)
    p.add_argument("--sets", nargs="+", default=["ham", "task2"], choices=["ham", "task2"])
    p.add_argument("--max_per_class", type=int, default=50)
    p.add_argument("--task2_per_concept", type=int, default=75)
    p.add_argument("--concepts", nargs="+",
                   default=["pigment_network", "negative_network", "streaks", "globules"])
    p.add_argument("--ckpt_dir", default=None)
    p.add_argument("--oof_csv", default=None)
    p.add_argument("--ham_img", default="../data/processed/all_images")
    p.add_argument("--task2_img", default="../data/ISIC2018_Task1-2_Training_Input")
    p.add_argument("--task2_mask", default="../data/ISIC2018_Task2_Training_GroundTruth_v3")
    p.add_argument("--tcav_dir", default="../outputs/tcav")
    p.add_argument("--out_dir", default="../outputs/pixel_maps")
    p.add_argument("--fig_dir", default="../outputs/figures/pixel_maps")
    p.add_argument("--n_figures", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--ig_steps", type=int, default=32)
    p.add_argument("--sg_samples", type=int, default=25)
    p.add_argument("--sg_noise", type=float, default=0.15, help="noise sd as a fraction of the input range")
    p.add_argument("--lime_samples", type=int, default=500)
    p.add_argument("--shap_samples", type=int, default=500)
    p.add_argument("--perturb_batch", type=int, default=50, help="perturbed copies per forward pass")
    p.add_argument("--perturb_grid", type=int, default=7, choices=[7, 14],
                   help="patch grid for LIME / KernelSHAP (7 = 32x32 px patches, 14 = 16x16 px)")
    p.add_argument("--scorecam_batch", type=int, default=64)
    p.add_argument("--overwrite", action="store_true", help="recompute methods already saved")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.layer = a.layer or T.DEFAULT_LAYER[a.arch]
    a.prefix = f"{a.arch}_ham10000"
    a.oof_csv = a.oof_csv or f"../outputs/results/{a.prefix}_oof_predictions.csv"
    return a


# ---------------------------------------------------------------- image subsets
def pick_ham(args):
    oof = pd.read_csv(args.oof_csv)
    t = oof[oof["fold"] == args.fold]
    parts = [g.sample(min(len(g), args.max_per_class), random_state=args.seed + args.fold)
             for _, g in t.groupby("true")]
    t = pd.concat(parts).sort_values("image_id").reset_index(drop=True)
    return t["image_id"].tolist(), [os.path.join(args.ham_img, f"{i}.jpg") for i in t["image_id"]]


def pick_task2(args):
    idx = T.concept_index(argparse.Namespace(out_dir=args.tcav_dir, task2_img=args.task2_img,
                                             task2_mask=args.task2_mask))
    chosen = set()
    for c in args.concepts:
        pos = idx[idx[c] == 1]["image_id"]
        chosen |= set(pos.sample(min(len(pos), args.task2_per_concept), random_state=args.seed).tolist())
    ids = sorted(chosen)
    return ids, [os.path.join(args.task2_img, f"{i}.jpg") for i in ids]


def load_images(paths, draft):
    out = []
    for p in paths:
        im = Image.open(p)
        if draft:
            im.draft("RGB", (448, 448))
        out.append(T.EVAL_TF(im.convert("RGB")))
    return torch.stack(out)


# ---------------------------------------------------------------- reduction to the 14x14 grid
def cells(a, how):
    """a: (B, H=224, W=224) numpy -> (B, 14, 14)."""
    a = a.reshape(a.shape[0], G, P, G, P)
    return a.sum(axis=(2, 4)) if how == "sum" else a.mean(axis=(2, 4))


def grid_mask(device, n=G):
    r = torch.arange(224, device=device) // (224 // n)
    return (r[:, None] * n + r[None, :]).expand(1, 3, 224, 224).contiguous()


# ---------------------------------------------------------------- methods
class Explainers:
    def __init__(self, model, layer_module, args, device):
        from captum.attr import IntegratedGradients, KernelShap, Lime, NoiseTunnel, Occlusion, Saliency
        from captum._utils.models.linear_model import SkLearnRidge
        self.model, self.args, self.device = model, args, device
        self.layer = layer_module
        self.ig = IntegratedGradients(model)
        self.sg = NoiseTunnel(Saliency(model))
        self.occ = Occlusion(model)
        self.lime = Lime(model, interpretable_model=SkLearnRidge(alpha=1.0))
        self.kshap = KernelShap(model)
        self.mask = grid_mask(device, args.perturb_grid)

    @torch.no_grad()
    def scorecam(self, x, targets):
        store = {}
        h = self.layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o.detach()))
        try:
            base = torch.softmax(self.model(torch.zeros_like(x[:1])), 1)[0]
            self.model(x)
            A = store["a"].float()                                   # (B, C, 14, 14)
            out = []
            for i in range(len(x)):
                a, t = A[i], int(targets[i])
                up = torch.nn.functional.interpolate(a[None], size=x.shape[-2:], mode="bilinear",
                                                     align_corners=False)[0]          # (C, 224, 224)
                lo = up.flatten(1).min(1)[0][:, None, None]
                hi = up.flatten(1).max(1)[0][:, None, None]
                M = (up - lo) / (hi - lo + 1e-8)
                sc = []
                for s in range(0, len(M), self.args.scorecam_batch):
                    xm = x[i:i + 1] * M[s:s + self.args.scorecam_batch, None]
                    sc.append(torch.softmax(self.model(xm), 1)[:, t])
                w = torch.cat(sc) - base[t]
                out.append(torch.relu((w[:, None, None] * a).sum(0)).cpu().numpy())
                del up, M
            return np.stack(out).astype(np.float32)
        finally:
            h.remove()

    def __call__(self, name, x, targets):
        a = self.args
        if name == "scorecam":
            return self.scorecam(x, targets)
        if name in CAM_METHODS:
            from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
            cls = GradCAM if name == "gradcam" else GradCAMPlusPlus
            # created per batch and closed at once, so its hooks never collect activations from
            # the other methods' forward passes; the weights are frozen, so the input carries grads
            with cls(model=self.model, target_layers=[self.layer]) as c:
                m = c(input_tensor=x.clone().requires_grad_(True),
                      targets=[ClassifierOutputTarget(int(t)) for t in targets])
            return cells(np.asarray(m, np.float32), "mean")
        tgt = torch.as_tensor(targets, device=self.device)
        if name == "ig":
            r = self.ig.attribute(x, baselines=torch.zeros_like(x), target=tgt,
                                  n_steps=a.ig_steps, internal_batch_size=a.ig_steps)
            return cells(r.sum(1).detach().cpu().numpy(), "sum")
        if name == "smoothgrad":
            sd = float(a.sg_noise * (x.max() - x.min()))
            r = self.sg.attribute(x, nt_type="smoothgrad", nt_samples=a.sg_samples,
                                  nt_samples_batch_size=max(1, 32 // len(x)), stdevs=sd, target=tgt, abs=True)
            return cells(r.mean(1).detach().cpu().numpy(), "mean")
        with torch.no_grad():
            if name == "occlusion":
                # Captum sends len(x) * perturbations_per_eval images per pass: keep that near perturb_batch
                r = self.occ.attribute(x, sliding_window_shapes=(3, P, P), strides=(3, P, P), baselines=0.0,
                                       target=tgt, perturbations_per_eval=max(1, a.perturb_batch // len(x)))
                return cells(r[:, 0].cpu().numpy(), "mean")
            out = []
            for i in range(len(x)):           # LIME / KernelSHAP: one image at a time
                xi, ti = x[i:i + 1], int(targets[i])
                if name == "lime":
                    r = self.lime.attribute(xi, target=ti, feature_mask=self.mask, baselines=0.0,
                                            n_samples=a.lime_samples, perturbations_per_eval=a.perturb_batch)
                else:
                    r = self.kshap.attribute(xi, target=ti, feature_mask=self.mask, baselines=0.0,
                                             n_samples=a.shap_samples, perturbations_per_eval=a.perturb_batch)
                out.append(cells(r[:, 0].cpu().numpy(), "mean"))
            return np.concatenate(out)


# ---------------------------------------------------------------- run one image set
def run_set(label, ids, paths, draft, model, explain, classes, args, device, out_path):
    saved = dict(np.load(out_path, allow_pickle=True)) if os.path.exists(out_path) else {}
    if saved and list(saved["image_id"]) != list(ids):
        print(f"  {out_path} holds a different image subset; it will be replaced")
        saved = {}
    todo = [m for m in args.methods if args.overwrite or m not in saved]
    print(f"{label}: {len(ids)} images; computing {todo or 'nothing (all saved)'}")
    if not todo:
        return saved
    preds = []
    maps = {m: [] for m in todo}
    secs = {m: 0.0 for m in todo}
    for s in range(0, len(paths), args.batch_size):
        x = load_images(paths[s:s + args.batch_size], draft).to(device)
        with torch.no_grad():
            tgt = model(x).argmax(1).cpu().numpy()
        preds.append(tgt)
        for m in todo:
            t0 = time.time()
            maps[m].append(explain(m, x, tgt))
            if device.type == "cuda":
                torch.cuda.empty_cache()   # free IG's cached memory before the next method
            secs[m] += time.time() - t0
        done = min(s + args.batch_size, len(paths))
        if done % (args.batch_size * 10) == 0 or done == len(paths):
            print(f"  {done}/{len(paths)}  " + "  ".join(f"{m} {secs[m] / done:.2f}s/img" for m in todo))
    out = dict(saved)
    out.update({m: np.concatenate(v).astype(np.float32) for m, v in maps.items()})
    out.update({"image_id": np.array(ids), "pred": np.array(classes)[np.concatenate(preds)],
                "classes": np.array(classes)})
    out.update({f"sec_per_img_{m}": np.float32(secs[m] / len(ids)) for m in todo})
    np.savez_compressed(out_path, **out)
    return out


def figure(args, ids, res, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch.nn.functional as F
    methods = [m for m in ALL_METHODS if m in res]
    n = min(args.n_figures, len(ids))
    fig, ax = plt.subplots(n, 1 + len(methods), figsize=(1.9 * (1 + len(methods)), 2.0 * n), squeeze=False)
    folder = args.task2_img if label == "task2" else args.ham_img
    for r in range(n):
        im = Image.open(os.path.join(folder, f"{ids[r]}.jpg"))
        im.draft("RGB", (448, 448))
        im = np.asarray(im.convert("RGB").resize((224, 224)))
        ax[r, 0].imshow(im)
        ax[r, 0].set_title(f"{ids[r]} ({res['pred'][r]})", fontsize=7)
        for j, m in enumerate(methods, 1):
            v = torch.tensor(res[m][r], dtype=torch.float32)[None, None]
            v = F.interpolate(v, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
            v = np.clip(v, 0, None) if m in ("ig", "occlusion", "lime", "kernelshap") else v  # positive evidence
            v = (v - v.min()) / (v.max() - v.min() + 1e-8)
            ax[r, j].imshow(im)
            ax[r, j].imshow(v, alpha=0.5, cmap="jet")
            ax[r, j].set_title(m, fontsize=7)
        for a in ax[r]:
            a.axis("off")
    fig.tight_layout()
    os.makedirs(args.fig_dir, exist_ok=True)
    path = os.path.join(args.fig_dir, f"{args.prefix}_fold{args.fold}_{label}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  saved {path}")


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    run_dir = os.path.join(args.out_dir, f"{args.prefix}_fold{args.fold}_{args.layer}")
    os.makedirs(run_dir, exist_ok=True)
    model, classes = T.load_model(args, device)
    explain = Explainers(model, dict(model.named_modules())[args.layer], args, device)

    if "ham" in args.sets:
        ids, paths = pick_ham(args)
        res = run_set("HAM10000 held-out", ids, paths, False, model, explain, classes, args, device,
                      os.path.join(run_dir, "ham_pixel_maps.npz"))
        if args.n_figures:
            figure(args, ids, res, "ham")
    if "task2" in args.sets:
        ids, paths = pick_task2(args)
        res = run_set("ISIC 2018 Task 2", ids, paths, True, model, explain, classes, args, device,
                      os.path.join(run_dir, "task2_pixel_maps.npz"))
        if args.n_figures:
            figure(args, ids, res, "task2")
    print(f"Saved in {run_dir}")


if __name__ == "__main__":
    main()
