"""Controlled APO segmentation probe for USFM / RadImageNet encoders.

Each pair freezes the encoder and trains only a decoder, so the comparison is
about the pretrained representation, not about fine-tuning luck:
  r50_imagenet   vs r50_radimagenet   (same SMP U-Net decoder)
  usfm           vs usfm_random       (same BEiT + FPN decoder)

Metrics: canonical 512x512 Dice (per-image mean) and MT MAE (mm) from the
predicted mask through the same geometry used by the submission.
"""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/two_model_geometry"))
from umud import geometry as G

MM = 0.09


def seed_all(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def mask512(path):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > 512 or im.height > 512 else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize((512, 512), mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


def mt_of(prob512):
    m = G.measure(prob512, np.zeros_like(prob512), MM, MM)
    return m.get("mt_mm", np.nan)


class APOData:
    def __init__(self, size, limit=0):
        self.size = size  # (H, W)
        rows = [r for r in csv.DictReader(open(MANIFEST))
                if r["task"] == "apo" and r["kept"] == "1"]
        self.train = self._load([r for r in rows if r["split"] == "train"], limit)
        self.val = self._load([r for r in rows if r["split"] == "validation"], limit)
        self.val["gtmt"] = np.array([mt_of(g) for g in self.val["gt"]])

    def _load(self, rows, limit):
        if limit:
            rows = rows[:limit]
        H, W = self.size
        imgs, msks, gts, ids = [], [], [], []
        for r in rows:
            g = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
            m = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if g is None or m is None:
                continue
            imgs.append(cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA))
            msks.append((cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 127).astype(np.float32))
            gts.append(mask512(ROOT / r["mask_path"]))
            ids.append(r["image_id"])
        return dict(img=np.stack(imgs), msk=np.stack(msks), gt=np.stack(gts), id=ids)

    @staticmethod
    def batch(d, idx, train, size, rgb=False):
        H, W = size
        x = d["img"][idx].astype(np.float32) / 255.0
        y = d["msk"][idx]
        if train:
            for i in range(len(idx)):
                if random.random() < 0.5:
                    x[i] = x[i, :, ::-1]
                    y[i] = y[i, :, ::-1]
                if random.random() < 0.5:
                    f = random.uniform(0.9, 1.1)
                    x[i] = np.clip(x[i] * f, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(x)).float()
        if rgb:
            x = x[:, None].repeat(1, 3, 1, 1)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x = (x - mean) / std
        else:
            x = x[:, None]
        return x, torch.from_numpy(y).float().unsqueeze(1)


def dice_loss(logits, target):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum((1, 2, 3)) + 1
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1
    return 1 - (num / den).mean()


def load_r50(radimagenet):
    import segmentation_models_pytorch as smp
    m = smp.Unet("resnet50", encoder_weights=None, in_channels=1, classes=1)
    root = ROOT / "experiments/usfm_radimagenet/weights/radimagenet"
    if radimagenet:
        sd = torch.load(root / "ResNet50_lab.pt", map_location="cpu", weights_only=True)
        mapping = {"backbone.0": "conv1", "backbone.1": "bn1", "backbone.4": "layer1",
                   "backbone.5": "layer2", "backbone.6": "layer3", "backbone.7": "layer4"}
        new = {}
        for k, v in sd.items():
            parts = k.split(".")
            key = parts[0] + "." + parts[1]
            if key in mapping:
                rest = ".".join(parts[2:])
                nk = "encoder." + mapping[key] + ("." + rest if rest else "")
                new[nk] = v
        name = "radimagenet"
    else:
        sd = torch.load(root / "resnet50_imagenet.pth", map_location="cpu", weights_only=True)
        keep = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}
        new = {"encoder." + k: v for k, v in sd.items() if k.split(".")[0] in keep}
        name = "imagenet"
    new["encoder.conv1.weight"] = new["encoder.conv1.weight"].sum(1, keepdim=True)
    info = m.load_state_dict(new, strict=False)
    print(f"{name} load: missing {len(info.missing_keys)} unexpected {len(info.unexpected_keys)}", flush=True)
    return m, (384, 576), False


class ViTFPN(nn.Module):
    """Multi-scale FPN decoder, matching the USFM/TinyUSFM segmentation recipe."""
    def __init__(self, backbone, layers=(3, 6, 9, 12), ch=128):
        super().__init__()
        self.backbone = backbone
        self.layers = layers
        h = backbone.config.hidden_size
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(h, ch, 1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
            for _ in layers])
        self.fuse = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        blocks = []
        cin = ch
        for cout in (96, 64, 32, 16):
            blocks += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            cin = cout
        self.dec = nn.Sequential(*blocks, nn.Conv2d(16, 1, 1))

    def forward(self, x):
        out = self.backbone(x, output_hidden_states=True, interpolate_pos_encoding=True)
        hs = out.hidden_states
        feats = []
        for idx, proj in zip(self.layers, self.proj):
            t = hs[idx][:, 1:]
            b, n, c = t.shape
            ps = getattr(self.backbone.config, "patch_size", 16)
            ht, wt = x.shape[2] // ps, x.shape[3] // ps
            assert ht * wt == n, (ht, wt, n)
            feats.append(proj(t.transpose(1, 2).reshape(b, c, ht, wt)))
        for i in range(len(feats) - 1, 0, -1):
            feats[i - 1] = feats[i - 1] + F.interpolate(feats[i], size=feats[i - 1].shape[2:],
                                                        mode="bilinear", align_corners=False)
        fused = sum(F.interpolate(f, size=feats[0].shape[2:], mode="bilinear", align_corners=False)
                    for f in feats)
        return self.dec(self.fuse(fused))


def load_usfm(random_init):
    from transformers import BeitConfig, BeitModel
    cfg_path = ROOT / "experiments/usfm_radimagenet/weights/usfm/config.json"
    cfg = json.load(open(cfg_path))
    for k in ("architectures", "transformers_version", "dtype"):
        cfg.pop(k, None)
    config = BeitConfig(**cfg)
    if random_init:
        backbone = BeitModel(config)
    else:
        backbone = BeitModel.from_pretrained(ROOT / "experiments/usfm_radimagenet/weights/usfm",
                                             local_files_only=True)
    return ViTFPN(backbone), (224, 224), True


def evaluate(model, data, size, rgb, device, limit=0):
    model.eval()
    idxs = range(len(data["id"]) if not limit else min(limit, len(data["id"])))
    dices, mts, gts = [], [], []
    with torch.no_grad():
        for i in idxs:
            x, _ = APOData.batch(data, [i], False, size, rgb)
            logits = model(x.to(device))
            p = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
            p512 = np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                              .resize((512, 512), Image.Resampling.BILINEAR))
            gt = data["gt"][i]
            pred = p512 > 0.5
            dices.append((2 * (pred & gt.astype(bool)).sum() + 1) /
                         (pred.sum() + gt.sum() + 1))
            mts.append(mt_of(p512))
            gts.append(data["gtmt"][i] if "gtmt" in data else mt_of(gt))
    d = np.array(dices)
    m = np.array(mts)
    g = np.array(gts)
    ok = np.isfinite(m) & np.isfinite(g)
    return dict(dice=float(d.mean()), mt_mae=float(np.abs(m[ok] - g[ok]).mean()) if ok.any() else float("nan"),
                n=int(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["r50_imagenet", "r50_radimagenet", "usfm", "usfm_random"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seed_all()

    if args.model.startswith("r50"):
        model, size, rgb = load_r50(args.model == "r50_radimagenet")
        batch = args.batch or 4
    else:
        model, size, rgb = load_usfm(args.model == "usfm_random")
        batch = args.batch or 16

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    data = APOData(size, args.limit)
    print(f"{args.model}: {len(data.train['id'])} train, {len(data.val['id'])} val, size {size}, batch {batch}",
          flush=True)

    # freeze the encoder, train only the decoder
    if hasattr(model, "encoder"):
        for p in model.encoder.parameters():
            p.requires_grad = False
    else:
        for p in model.backbone.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    n = len(data.train["id"])
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        if hasattr(model, "encoder"):
            model.encoder.eval()
        else:
            model.backbone.eval()
        perm = np.random.permutation(n)
        tot = 0.0
        steps = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            x, y = APOData.batch(data.train, idx, True, size, rgb)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            steps += 1
            if steps % 50 == 0:
                print(f"  ep{ep} {steps}/{int(np.ceil(n/batch))} loss {tot/steps:.4f}", flush=True)
        ev = evaluate(model, data.val, size, rgb, device, args.limit)
        hist.append(dict(epoch=ep, loss=tot / max(steps, 1), **ev))
        print(f"epoch {ep}: train_loss {tot/max(steps,1):.4f}  val_dice {ev['dice']:.4f}  "
              f"mt_mae {ev['mt_mae']:.3f}", flush=True)

    out = args.out or f"probe_{args.model}.json"
    json.dump(dict(model=args.model, epochs=args.epochs, size=size, history=hist),
              open(out, "w"), indent=1)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
