"""Train one fold of the reference U-Net recipe with a swappable ImageNet encoder.

Same recipe as train_ref.py (384x576, AdamW 3e-4, wd 1e-4, OneCycle pct_start 0.1,
BCE + soft Dice, the same augmentation, per-image validation Dice).  The
differences: the encoder is a CLI argument, ImageNet weights come from smp's own
download (the server reaches them through HF_ENDPOINT), and the checkpoint
records the encoder name so seg.py can rebuild the right model.

Two optional FASC experiments, both off by default so the baseline stays byte-
identical to what produced the enc_b3 run:

  --cldice-w 0.5   add the centreline-Dice loss (Shit et al., CVPR 2021) on top
                   of BCE + soft Dice.  Targets the broken/merged-line tail
                   directly instead of adding capacity.  Weight was fixed at
                   0.5 before the run, per the pre-registration in
                   analysis/data_alignment_audit/fasc_diagnosis.md.
  --dist-aux       train a second head on a normalised distance-to-label
                   response (1 on the line, 0 at --aux-d pixels away).  Only
                   channel 0 is used at inference.

    python train_ref_enc.py --task fasc --fold 0 --encoder resnet34 \
        --epochs 15 --prep artifacts/prep/refprep05_384 --out artifacts/models/cldice_w05 \
        --save-final --cldice-w 0.5
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "artifacts/prep/refprep05_384"
OUT = ROOT / "artifacts/models/fasc_tversky"


def folds_by_group(group, k=5, seed=0):
    rng = np.random.default_rng(seed)
    ug = rng.permutation(np.unique(group))
    fold_of = {g: i % k for i, g in enumerate(ug)}
    return np.array([fold_of[g] for g in group])


def augment(x, y, rng, out_hw):
    H, W = x.shape
    oh, ow = out_hw
    ch, cw = int(H * rng.uniform(0.6, 1.0)), int(W * rng.uniform(0.6, 1.0))
    y0, x0 = rng.integers(0, H - ch + 1), rng.integers(0, W - cw + 1)
    x = x[y0:y0 + ch, x0:x0 + cw]
    y = y[y0:y0 + ch, x0:x0 + cw]
    if rng.random() < 0.3:
        a = rng.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), a, 1.0)
        x = cv2.warpAffine(x, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        y = cv2.warpAffine(y, M, (cw, ch), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    x = cv2.resize(x, (ow, oh), interpolation=cv2.INTER_AREA)
    y = cv2.resize(y.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA) > 0.25
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    x = x.astype(np.float32) / 255
    x = np.clip((x ** rng.uniform(0.6, 1.6)) * rng.uniform(0.7, 1.3) + rng.uniform(-0.1, 0.1), 0, 1)
    if rng.random() < 0.3:
        x = np.clip(x * rng.normal(1, 0.1, x.shape), 0, 1)
    return x.astype(np.float32), y.astype(np.float32)


def prep_eval(x, y, out_hw):
    oh, ow = out_hw
    xx = cv2.resize(x, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    yy = (cv2.resize(y.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA) > 0.25).astype(np.float32)
    return xx, yy


def dist_target(y, reach):
    """1 on the annotated line, falling linearly to 0 at `reach` pixels away."""
    m = (y > 0.5).astype(np.uint8)
    if m.sum() == 0:
        return np.zeros(y.shape, dtype=np.float32)
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    return np.clip(1.0 - d / float(reach), 0.0, 1.0).astype(np.float32)


class TrainDS(Dataset):
    def __init__(self, X, Y, idx, out_hw, aux=False, reach=12.0):
        self.X, self.Y, self.idx, self.out_hw = X, Y, idx, out_hw
        self.aux, self.reach = aux, reach

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        rng = np.random.default_rng((torch.initial_seed() + i) % (2 ** 32))
        x, y = augment(self.X[j], self.Y[j], rng, self.out_hw)
        if self.aux:
            return torch.from_numpy(x)[None], torch.from_numpy(y)[None], torch.from_numpy(dist_target(y, self.reach))[None]
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None]


class EvalDS(Dataset):
    def __init__(self, X, Y, idx, out_hw, aux=False, reach=12.0):
        self.X, self.Y, self.idx, self.out_hw = X, Y, idx, out_hw
        self.aux, self.reach = aux, reach

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        x, y = prep_eval(self.X[j], self.Y[j], self.out_hw)
        if self.aux:
            return torch.from_numpy(x)[None], torch.from_numpy(y)[None], torch.from_numpy(dist_target(y, self.reach))[None]
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None]


def dice_loss(logit, y, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def tversky_loss(logit, y, alpha=0.3, beta=0.7, eps=1.0):
    """Tversky index as a loss; beta > alpha penalises false negatives harder.

    The fascicle target is a 1-pixel line and the dominant measurement error is
    a broken (missed) segment, so alpha=0.3 / beta=0.7 shifts the loss toward
    recall.  Same smoothing as dice_loss so the two are directly comparable.
    """
    p = torch.sigmoid(logit)
    dims = (1, 2, 3)
    tp = (p * y).sum(dims)
    fp = (p * (1 - y)).sum(dims)
    fn = ((1 - p) * y).sum(dims)
    return (1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()


# ---- clDice (Shit et al., "clDice - a Novel Topology-Preserving Loss") -------
# Soft skeletonisation by iterative morphological opening; the loss compares
# predicted and true skeletons through topology precision / sensitivity.

def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iters):
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(logit, target, iters=10, smooth=1.0):
    p = torch.sigmoid(logit)
    skel_p = soft_skel(p, iters)
    skel_t = soft_skel(target, iters)
    dims = (1, 2, 3)
    tprec = (skel_p * target).sum(dims) + smooth
    tprec = tprec / (skel_p.sum(dims) + smooth)
    tsens = (skel_t * p).sum(dims) + smooth
    tsens = tsens / (skel_t.sum(dims) + smooth)
    cl = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
    return (1.0 - cl).mean()


def build(encoder, classes=1):
    return smp.Unet(encoder, encoder_weights="imagenet", in_channels=1, classes=classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["apo", "fasc"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--encoder", default="efficientnet-b3")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-enc", type=float, default=None,
                    help="encoder lr; omit to keep one lr for the whole model")
    ap.add_argument("--decoupled-wd", action="store_true",
                    help="apply weight decay only to >=2-D params (not BN/bias)")
    ap.add_argument("--loss", default="dice", choices=["dice", "tversky"])
    ap.add_argument("--tversky-alpha", type=float, default=0.3)
    ap.add_argument("--tversky-beta", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--prep", default=str(PREP))
    ap.add_argument("--cldice-w", type=float, default=0.0)
    ap.add_argument("--dist-aux", action="store_true")
    ap.add_argument("--aux-w", type=float, default=0.3)
    ap.add_argument("--aux-d", type=float, default=12.0)
    ap.add_argument("--save-final", action="store_true",
                    help="save every epoch like the public ensemble (no val selection)")
    ap.add_argument("--save-best", action="store_true",
                    help="also keep the best-by-Dice checkpoint (survives --save-final)")
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seed = (0 if args.task == "apo" else 500) + args.fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = np.load(Path(args.prep) / f"{args.task}.npz")
    X, Y, group = d["X"], d["Y"], d["group"]
    fold = folds_by_group(group, seed=0)
    tr, va = np.nonzero(fold != args.fold)[0], np.nonzero(fold == args.fold)[0]
    print(f"{args.task} f{args.fold} enc={args.encoder} cldice={args.cldice_w} aux={args.dist_aux}: "
          f"train {len(tr)} val {len(va)} seed {seed}", flush=True)

    if not torch.cuda.is_available():
        raise SystemExit("train_ref_enc.py requires CUDA; use train_native.py on CPU/MPS")
    dev = torch.device("cuda")
    model = build(args.encoder, classes=2 if args.dist_aux else 1).to(dev)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params {n_par:.1f}M", flush=True)
    steps = (len(tr) + args.bs - 1) // args.bs
    lr_enc = args.lr if args.lr_enc is None else args.lr_enc
    if args.lr_enc is None and not args.decoupled_wd:
        # unchanged single-group path, so the reference run stays identical
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, args.lr, total_steps=args.epochs * steps, pct_start=0.1)
    else:
        groups = []
        for is_enc, lr in ((True, lr_enc), (False, args.lr)):
            named = [p for n, p in model.named_parameters()
                     if n.startswith("encoder.") == is_enc]
            if args.decoupled_wd:
                groups.append({"params": [p for p in named if p.ndim > 1],
                               "lr": lr, "weight_decay": 1e-4})
                groups.append({"params": [p for p in named if p.ndim <= 1],
                               "lr": lr, "weight_decay": 0.0})
            else:
                groups.append({"params": named, "lr": lr, "weight_decay": 1e-4})
        opt = torch.optim.AdamW(groups)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, [g["lr"] for g in groups], total_steps=args.epochs * steps, pct_start=0.1)
    train_loader = DataLoader(TrainDS(X, Y, tr, (384, 576), args.dist_aux, args.aux_d),
                              batch_size=args.bs, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=False, persistent_workers=True)
    val_loader = DataLoader(EvalDS(X, Y, va, (384, 576), args.dist_aux, args.aux_d),
                            batch_size=16, shuffle=False, num_workers=args.workers,
                            pin_memory=True, persistent_workers=True)

    best, step = -1.0, 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        total = 0.0
        for batch in train_loader:
            if args.dist_aux:
                xb, yb, ab = batch
                ab = ab.to(dev, non_blocking=True)
            else:
                xb, yb = batch
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_ = model(xb)
            logit = out_[:, 0:1].float()
            if args.loss == "tversky":
                seg_loss = tversky_loss(logit, yb, args.tversky_alpha, args.tversky_beta)
            else:
                seg_loss = dice_loss(logit, yb)
            loss = F.binary_cross_entropy_with_logits(logit, yb) + seg_loss
            if args.cldice_w > 0:
                loss = loss + args.cldice_w * cldice_loss(logit, yb)
            if args.dist_aux:
                loss = loss + args.aux_w * F.binary_cross_entropy_with_logits(out_[:, 1:2].float(), ab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
            step += 1
            if args.smoke_steps and step >= args.smoke_steps:
                peak = torch.cuda.max_memory_allocated() / 1024 ** 3
                print(f"smoke {step} steps {(time.time()-t0)/step:.2f}s/step peak {peak:.2f}GiB",
                      flush=True)
                return
        model.eval()
        dices = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in val_loader:
                xb, yb = batch[0], batch[1]
                p = (model(xb.to(dev, non_blocking=True))[:, 0:1].sigmoid().float().cpu() > 0.5)
                y = yb > 0.5
                inter = (p & y).sum((1, 2, 3)).float()
                dices += ((2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).tolist()
        vd = float(np.mean(dices))
        if vd > best:
            best = vd
        ck = {"state": model.state_dict(), "encoder": args.encoder, "size": (384, 576),
              "classes": 2 if args.dist_aux else 1,
              "task": args.task, "fold": args.fold, "epoch": ep + 1, "val_dice": vd,
              "loss": args.loss, "lr_enc": lr_enc, "decoupled_wd": args.decoupled_wd}
        if args.save_final or vd >= best:
            torch.save(ck, out / f"{args.task}_f{args.fold}.pt")
        if args.save_best and vd >= best:
            torch.save(ck, out / f"{args.task}_f{args.fold}_best.pt")
        print(f"ep {ep+1:02d} loss {total/steps:.4f} val_dice {vd:.5f} best {best:.5f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"done {args.task} f{args.fold} best {best:.5f}", flush=True)


if __name__ == "__main__":
    main()
