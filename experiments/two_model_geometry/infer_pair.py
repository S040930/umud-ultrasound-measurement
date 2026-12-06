"""Run one APO model and one FASC model over the 309 test images on MPS/CPU.

Usage:
  python infer_pair.py --apo CKPT --fasc CKPT --tag NAME [--limit N]

Saves cache/<tag>/<image>.npz with keys apo, fasc, shape, matching seg.cached_maps.
No averaging: each probability map comes from exactly one model.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from umud.paths import CACHE, TEST_DIR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST = TEST_DIR


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch") or "unet"
    fn = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus,
          "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = fn(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return m, tuple(ck["size"]), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apo", required=True)
    ap.add_argument("--fasc", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from umud.infer import pick_device
    dev = pick_device(args.device)
    apo, asz, ack = load_ckpt(args.apo)
    fasc, fsz, fck = load_ckpt(args.fasc)
    apo = apo.to(dev).eval()
    fasc = fasc.to(dev).eval()
    print(f"device={dev} apo={ack.get('encoder')}/{asz} fasc={fck.get('encoder')}/{fsz}", flush=True)

    out = CACHE / args.tag
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in TEST.iterdir() if p.suffix.lower() in (".tif", ".png"))
    if args.limit:
        files = files[: args.limit]

    @torch.inference_mode()
    def predict(model, size, gray):
        oh, ow = size
        x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t = torch.from_numpy(x)[None, None].to(dev)
        p = torch.sigmoid(model(t)).float()
        return p[0, 0].cpu().numpy()

    for i, f in enumerate(files, 1):
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f)
        pa = predict(apo, asz, gray)
        pf = predict(fasc, fsz, gray)
        if pf.shape != pa.shape:
            pf = cv2.resize(pf, (pa.shape[1], pa.shape[0]), interpolation=cv2.INTER_LINEAR)
        np.savez_compressed(out / (f.name + ".npz"),
                            apo=pa.astype(np.float16), fasc=pf.astype(np.float16),
                            shape=np.array(gray.shape))
        if i % 20 == 0 or i == len(files):
            print(f"{i}/{len(files)}", flush=True)
    print("done ->", out, flush=True)


if __name__ == "__main__":
    main()
