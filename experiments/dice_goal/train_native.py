"""Native-scale training on the leak-audited similarity090 v2 split.

Why this differs from train_ref_enc.py
--------------------------------------
The old recipe resized every image to 384x576 before training, so a 1-pixel
fascicle label shrank to 0.75 px and the best epoch was early.  Here the
512x768 grid is kept at 1:1 and the model trains on random 448x672 crops at
native pixel scale; validation is the full 512x768 image.  Encoder, schedule
and budget are otherwise the same family as the B3 v2 runs.

    python train_native.py --task fasc --encoder efficientnet-b3 --epochs 40 \
        --out artifacts/models/dice_goal/fasc_native_e40

Validation Dice is the per-image mean at 512x768, prob > 0.5, +1 smoothing,
no TTA.  The checkpoint is selected by that Dice; final.pt is always kept.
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
PREP = ROOT / "artifacts/prep/clean_split"
GRID = (512, 768)
PATCH = (448, 672)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def maybe_clahe(img, on):
    return _CLAHE.apply(img) if on else img


def elastic(x, y, rng, alpha=6.0, sigma=24.0):
    h, w = x.shape
    dx = cv2.GaussianBlur((rng.random((h, w), dtype=np.float32) * 2 - 1), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((rng.random((h, w), dtype=np.float32) * 2 - 1), (0, 0), sigma) * alpha
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mapx, mapy = gx + dx, gy + dy
    x = cv2.remap(x, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    y = cv2.remap(y.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT_101) > 0.5
    return x, y


def aug(x, y, rng, patch=PATCH, rotate=8.0, scale=(0.9, 1.12), strong=False):
    H, W = x.shape
    ph, pw = patch
    s = rng.uniform(*scale)
    ch, cw = min(H, int(round(ph * s))), min(W, int(round(pw * s)))
    y0 = int(rng.integers(0, H - ch + 1))
    x0 = int(rng.integers(0, W - cw + 1))
    x = x[y0:y0 + ch, x0:x0 + cw]
    y = y[y0:y0 + ch, x0:x0 + cw]
    if rotate > 0:
        a = rng.uniform(-rotate, rotate)
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), a, 1.0)
        x = cv2.warpAffine(x, M, (cw, ch), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
        y = cv2.warpAffine(y.astype(np.float32), M, (cw, ch), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101) > 0.5
    if (ch, cw) != patch:
        x = cv2.resize(x, (pw, ph), interpolation=cv2.INTER_AREA)
        y = cv2.resize(y.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA) > 0.5
    if strong and rng.random() < 0.4:
        x, y = elastic(x, y, rng)
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    x = x.astype(np.float32) / 255
    lo, hi = (0.45, 2.0) if strong else (0.6, 1.6)
    x = np.clip((x ** rng.uniform(lo, hi)) * rng.uniform(0.7, 1.3)
                + rng.uniform(-0.12, 0.12), 0, 1)
    p_noise = 0.5 if strong else 0.3
    if rng.random() < p_noise:
        x = np.clip(x * rng.normal(1, 0.12 if strong else 0.08, x.shape).astype(np.float32), 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32), y.astype(np.float32)


def dist_weight(y, sigma, wmax):
    """1 on the label line, falling to 1 + wmax*exp(-d^2/2sigma^2) nearby.

    Thin-line targets give the positive class almost no BCE mass; this pulls
    the gradient onto the line and its immediate neighbourhood, which is also
    where vertical localisation is decided.
    """
    w = np.ones(y.shape, dtype=np.float32)
    m = (y > 0.5).astype(np.uint8)
    if m.any():
        d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
        w += wmax * np.exp(-(d ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    return w


def boundary_map(y, clip=20.0):
    """Signed distance to the label boundary, positive outside, negative inside."""
    m = (y > 0.5).astype(np.uint8)
    if m.sum() == 0 or m.all():
        return np.zeros(y.shape, dtype=np.float32)
    din = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    return np.clip(dout - din, -clip, clip).astype(np.float32)


class TrainDS(Dataset):
    def __init__(self, X, Y, idx, patch, rotate, dw=0.0, dw_sigma=1.5, boundary=False,
                 strong=False, clahe=False):
        self.X, self.Y, self.idx = X, Y, idx
        self.patch, self.rotate = patch, rotate
        self.dw, self.dw_sigma = dw, dw_sigma
        self.boundary = boundary
        self.strong = strong
        self.clahe = clahe

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        rng = np.random.default_rng((torch.initial_seed() + i * 7919) % (2 ** 32))
        img = maybe_clahe(self.X[j], self.clahe)
        x, y = aug(img, self.Y[j], rng, self.patch, self.rotate, strong=self.strong)
        out = [torch.from_numpy(x)[None], torch.from_numpy(y)[None]]
        if self.dw > 0:
            out.append(torch.from_numpy(dist_weight(y, self.dw_sigma, self.dw))[None])
        if self.boundary:
            out.append(torch.from_numpy(boundary_map(y))[None])
        return out[0] if len(out) == 1 else tuple(out)


class EvalDS(Dataset):
    def __init__(self, X, Y, Y512, idx, clahe=False):
        self.X, self.Y, self.Y512, self.idx = X, Y, Y512, idx
        self.clahe = clahe

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        x = maybe_clahe(self.X[j], self.clahe).astype(np.float32) / 255
        return (torch.from_numpy(x)[None], torch.from_numpy(self.Y[j].astype(np.float32))[None],
                torch.from_numpy(self.Y512[j].astype(np.float32))[None])


def dice_loss(logit, y, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def tversky_loss(logit, y, alpha=0.3, beta=0.7, eps=1.0):
    p = torch.sigmoid(logit)
    dims = (1, 2, 3)
    tp = (p * y).sum(dims)
    fp = (p * (1 - y)).sum(dims)
    fn = ((1 - p) * y).sum(dims)
    return (1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["apo", "fasc"])
    ap.add_argument("--encoder", default="efficientnet-b3")
    ap.add_argument("--arch", default="unet", choices=["unet", "unetplusplus", "deeplabv3plus"])
    ap.add_argument("--decoder-attention", default="none", choices=["none", "scse"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--loss", default="dice", choices=["dice", "tversky"])
    ap.add_argument("--tversky-alpha", type=float, default=0.3)
    ap.add_argument("--tversky-beta", type=float, default=0.7)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--dist-weight", type=float, default=0.0,
                    help="extra BCE weight on the label line and its neighbourhood")
    ap.add_argument("--dist-sigma", type=float, default=1.5)
    ap.add_argument("--boundary-w", type=float, default=0.0,
                    help="weight for the signed-distance boundary loss (pixels, clip 20)")
    ap.add_argument("--patch-h", type=int, default=PATCH[0])
    ap.add_argument("--patch-w", type=int, default=PATCH[1])
    ap.add_argument("--grid-h", type=int, default=GRID[0])
    ap.add_argument("--grid-w", type=int, default=GRID[1])
    ap.add_argument("--rotate", type=float, default=8.0)
    ap.add_argument("--aug", default="base", choices=["base", "strong"],
                    help="strong adds elastic distortion and wider photometric ranges")
    ap.add_argument("--clahe", action="store_true", help="per-image CLAHE before augmentation/eval")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--select", default="canonical", choices=["canonical", "grid"],
                    help="checkpoint selection metric (canonical = 512x512 V4/V5 Dice)")
    ap.add_argument("--swa", type=int, default=0,
                    help="average weights over the last N epochs and evaluate the average")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", default=str(PREP))
    ap.add_argument("--init", default=None, help="checkpoint to initialise from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--oversample-large", type=int, default=0,
                    help="repeat training images whose GT fraction is >= threshold this many extra times")
    ap.add_argument("--oversample-large-thr", type=float, default=0.045)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(Path(args.prep) / f"{args.task}.npz")
    X, Y, split = d["X"], d["Y"], d["split"]
    Y512 = d["Y512"] if "Y512" in d else np.zeros((len(X), 512, 512), np.uint8)
    tr = np.nonzero(split == "train")[0]
    if args.oversample_large > 0:
        fr = Y[tr].reshape(len(tr), -1).mean(1)
        big = tr[fr >= args.oversample_large_thr]
        tr = np.concatenate([tr] + [big] * args.oversample_large)
        print(f"oversample {len(big)} images x{args.oversample_large + 1} -> {len(tr)} samples",
              flush=True)
    va = np.nonzero(split == "validation")[0]
    patch = (args.patch_h, args.patch_w)
    print(f"{args.task}: train {len(tr)} val {len(va)} grid {GRID} patch {patch} "
          f"loss={args.loss} pw={args.pos_weight} seed={args.seed}", flush=True)

    dev = torch.device("cuda")
    attn = None if args.decoder_attention == "none" else args.decoder_attention

    def build(weights):
        kw = dict(encoder_weights=weights, in_channels=1, classes=1)
        if args.arch == "unet":
            return smp.Unet(args.encoder, decoder_attention_type=attn, **kw)
        if args.arch == "unetplusplus":
            return smp.UnetPlusPlus(args.encoder, decoder_attention_type=attn, **kw)
        return smp.DeepLabV3Plus(args.encoder, **kw)

    model = build("imagenet").to(dev)
    if args.init:
        ck0 = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in ck0["state"].items()})
        print(f"init from {args.init} (epoch {ck0.get('epoch')})", flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)

    steps = (len(tr) + args.bs - 1) // args.bs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * steps, pct_start=0.1)
    train_loader = DataLoader(TrainDS(X, Y, tr, patch, args.rotate, args.dist_weight,
                                      args.dist_sigma, args.boundary_w > 0,
                                      args.aug == "strong", args.clahe), batch_size=args.bs,
                              shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=False, persistent_workers=args.workers > 0)
    val_loader = DataLoader(EvalDS(X, Y, Y512, va, args.clahe), batch_size=4, shuffle=False,
                            num_workers=max(2, args.workers // 2), pin_memory=True,
                            persistent_workers=True)

    pw = torch.tensor([args.pos_weight], device=dev)
    best = -1.0
    step = 0
    swa, swa_n = None, 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        total = 0.0
        for batch in train_loader:
            wb = bphi = None
            if args.dist_weight > 0:
                xb, yb, wb = batch
                wb = wb.to(dev, non_blocking=True)
            elif args.boundary_w > 0:
                xb, yb, bphi = batch
                bphi = bphi.to(dev, non_blocking=True)
            else:
                xb, yb = batch
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(xb).float()
            bce = F.binary_cross_entropy_with_logits(logit, yb, weight=wb, pos_weight=pw)
            seg = (tversky_loss(logit, yb, args.tversky_alpha, args.tversky_beta)
                   if args.loss == "tversky" else dice_loss(logit, yb))
            loss = bce + seg
            if args.boundary_w > 0:
                loss = loss + args.boundary_w * (torch.sigmoid(logit) * bphi).mean()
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
        train_s = time.time() - t0
        if args.swa > 0 and ep >= args.epochs - args.swa:
            sd = model.state_dict()
            if swa is None:
                swa = {k: v.detach().clone().float() for k, v in sd.items()}
                swa_n = 1
            else:
                with torch.no_grad():
                    for k in swa:
                        if swa[k].is_floating_point():
                            swa[k].mul_(swa_n / (swa_n + 1)).add_(sd[k].float() / (swa_n + 1))
                        else:
                            swa[k] = sd[k].detach().clone()
                swa_n += 1

        if (ep + 1) % args.val_every and ep + 1 != args.epochs:
            print(f"ep {ep+1:02d} loss {total/steps:.4f} ({train_s:.0f}s)", flush=True)
            continue
        model.eval()
        t1 = time.time()
        dice, dice_c, prec, rec = [], [], [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xb, yb, yc in val_loader:
                p = model(xb.to(dev, non_blocking=True)).sigmoid().float()
                q = p > 0.5
                y = yb.to(dev, non_blocking=True) > 0.5
                inter = (q & y).sum((1, 2, 3)).float()
                qs = q.sum((1, 2, 3)).float()
                ys = y.sum((1, 2, 3)).float()
                dice += ((2 * inter + 1) / (qs + ys + 1)).tolist()
                prec += ((inter + 1e-6) / (qs + 1e-6)).tolist()
                rec += ((inter + 1e-6) / (ys + 1e-6)).tolist()
                pc = F.interpolate(p, size=(512, 512), mode="bilinear", align_corners=False)
                qc = pc > 0.5
                ycc = yc.to(dev, non_blocking=True) > 0.5
                ic = (qc & ycc).sum((1, 2, 3)).float()
                dice_c += ((2 * ic + 1) / (qc.sum((1, 2, 3)) + ycc.sum((1, 2, 3)) + 1)).tolist()
        vd = float(np.mean(dice))
        vc = float(np.mean(dice_c))
        sel = vc if args.select == "canonical" else vd
        ck = {"state": model.state_dict(), "encoder": args.encoder, "arch": args.arch,
              "size": (args.grid_h, args.grid_w), "task": args.task, "epoch": ep + 1,
              "val_dice": sel,
              "val_dice_grid": vd, "val_dice_canonical": vc,
              "loss": args.loss, "patch": patch, "seed": args.seed, "clahe": args.clahe,
              "attn": attn}
        torch.save(ck, out / f"{args.task}_final.pt")
        if sel > best:
            best = sel
            torch.save(ck, out / f"{args.task}_best.pt")
        print(f"ep {ep+1:02d} loss {total/steps:.4f} grid {vd:.5f} canon {vc:.5f} "
              f"best {best:.5f} prec {np.mean(prec):.3f} rec {np.mean(rec):.3f} "
              f"[train {train_s:.0f}s val {time.time()-t1:.0f}s]", flush=True)
    if swa is not None:
        m2 = build(None).to(dev)
        m2.load_state_dict(swa)
        m2.eval()
        dice, dice_c = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xb, yb, yc in val_loader:
                p = m2(xb.to(dev, non_blocking=True)).sigmoid().float()
                q = p > 0.5
                y = yb.to(dev, non_blocking=True) > 0.5
                inter = (q & y).sum((1, 2, 3)).float()
                dice += ((2 * inter + 1) / (q.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).tolist()
                pc = F.interpolate(p, size=(512, 512), mode="bilinear", align_corners=False)
                qc = pc > 0.5
                ycc = yc.to(dev, non_blocking=True) > 0.5
                ic = (qc & ycc).sum((1, 2, 3)).float()
                dice_c += ((2 * ic + 1) / (qc.sum((1, 2, 3)) + ycc.sum((1, 2, 3)) + 1)).tolist()
        vd, vc = float(np.mean(dice)), float(np.mean(dice_c))
        sel = vc if args.select == "canonical" else vd
        ck = {"state": {k: v for k, v in swa.items()}, "encoder": args.encoder,
              "arch": args.arch, "size": (args.grid_h, args.grid_w), "task": args.task,
              "epoch": args.epochs, "val_dice": sel, "val_dice_grid": vd,
              "val_dice_canonical": vc, "loss": args.loss, "patch": patch,
              "seed": args.seed, "swa": swa_n, "attn": attn}
        torch.save(ck, out / f"{args.task}_swa.pt")
        print(f"swa over {swa_n} epochs: grid {vd:.5f} canon {vc:.5f} sel {sel:.5f}", flush=True)
        if sel > best:
            best = sel
            torch.save(ck, out / f"{args.task}_best.pt")
    print(f"done {args.task} best {best:.5f}", flush=True)


if __name__ == "__main__":
    main()
