"""Full fine-tune of USFM (BEiT + FPN) on APO at 384x576.

The frozen probe showed USFM >> random BEiT, but USFM at 224 was below B4.
This run unfreezes the encoder and uses the native 3:2 aspect at 384x576,
then evaluates canonical 512 Dice and MT MAE against the same 210 val images.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe_apo import APOData, ViTFPN, dice_loss, evaluate, load_usfm, seed_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--size", nargs=2, type=int, default=[384, 576])
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--lr-dec", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--out", default="usfm_ft")
    ap.add_argument("--freeze-enc", action="store_true")
    ap.add_argument("--freeze-first", type=int, default=0,
                    help="freeze patch embed + first N transformer blocks")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()
    seed_all()

    size = tuple(args.size)
    model, _, rgb = load_usfm(False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    data = APOData(size, args.limit)
    print(f"USFM fine-tune: {len(data.train['id'])} train, {len(data.val['id'])} val, "
          f"size {size}, batch {args.batch} x accum {args.accum}, device {device}", flush=True)

    if args.freeze_first > 0:
        for name, p in model.backbone.named_parameters():
            if name.startswith(("patch_embed.", "cls_token", "pos_embed")):
                p.requires_grad = False
            elif name.startswith("blocks."):
                try:
                    bi = int(name.split(".")[1])
                except Exception:
                    bi = 0
                if bi < args.freeze_first:
                    p.requires_grad = False
    enc_params = [p for p in model.backbone.parameters() if p.requires_grad]
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    if args.freeze_enc:
        for p in enc_params:
            p.requires_grad = False
        groups = [dict(params=dec_params, lr=args.lr_dec, weight_decay=1e-4)]
    else:
        groups = [dict(params=enc_params, lr=args.lr_enc, weight_decay=0.05),
                  dict(params=dec_params, lr=args.lr_dec, weight_decay=1e-4)]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))

    n = len(data.train["id"])
    steps_per_epoch = math.ceil(n / (args.batch * args.accum))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    sched = LambdaLR(opt, lr_lambda)

    best = None
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n).numpy()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        nstep = 0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            x, y = APOData.batch(data.train, idx, True, size, rgb)
            x, y = x.to(device), y.to(device)
            if args.amp:
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    logits = model(x)
                    loss = (F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)) / args.accum
            else:
                logits = model(x)
                loss = (F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)) / args.accum
            loss.backward()
            running += float(loss.detach()) * args.accum
            nstep += 1
            if nstep % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if (nstep // args.accum) % 50 == 0:
                    print(f"  ep{ep} {nstep}/{n} loss {running/max(nstep,1):.4f} "
                          f"lr {sched.get_last_lr()[-1]:.2e} {time.time()-t0:.0f}s", flush=True)
        # flush leftover gradients
        if nstep % args.accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        ev = evaluate(model, data.val, size, rgb, device)
        rec = dict(epoch=ep, loss=running / max(nstep, 1), time_s=round(time.time() - t0, 1), **ev)
        hist.append(rec)
        print(f"epoch {ep}: loss {rec['loss']:.4f}  val_dice {ev['dice']:.4f}  "
              f"mt_mae {ev['mt_mae']:.3f}  ({rec['time_s']}s)", flush=True)
        if best is None or ev["dice"] > best["dice"]:
            best = dict(rec)
            torch.save({"state": {k: v.float().cpu() for k, v in model.state_dict().items()},
                        "epoch": ep, "size": size, "dice": ev["dice"], "mt_mae": ev["mt_mae"]},
                       HERE / f"{args.out}_best.pt")
        json.dump(dict(history=hist, best=best), open(HERE / f"{args.out}_history.json", "w"), indent=1)

    print("best", best, flush=True)


if __name__ == "__main__":
    main()
