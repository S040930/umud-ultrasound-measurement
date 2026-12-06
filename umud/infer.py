"""Run one APO model and one FASC model over a directory of test images.

Probability maps are cached as float16 ``.npz`` files so the geometry can be
re-run in seconds without touching the networks again.  Each map comes from
exactly one model; nothing is averaged.

    python -m umud.infer --apo checkpoints/apo_b4.pt --fasc checkpoints/fasc_b3.pt \
        --tag ours --device auto

Checkpoint format: a dict with ``encoder`` (SMP encoder name), ``state``
(state dict), ``size`` (H, W) and optional ``arch`` / ``attn``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from umud.paths import CACHE, TEST_DIR

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:  # pragma: no cover - import-time hint
    raise SystemExit("segmentation-models-pytorch is required: pip install -r requirements.txt") from exc


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: str | Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch") or "unet"
    fn = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus,
          "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    model = fn(ck["encoder"], **kw)
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return model.to(device).eval(), tuple(int(v) for v in ck["size"]), ck


@torch.no_grad()
def predict(model, size: tuple[int, int], gray: np.ndarray, device: torch.device) -> np.ndarray:
    oh, ow = size
    x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    t = torch.from_numpy(x)[None, None].to(device)
    p = torch.sigmoid(model(t))
    return p[0, 0].float().cpu().numpy()


def run(apo_ckpt: str, fasc_ckpt: str, tag: str, device_name: str = "auto",
        image_dir: str | Path | None = None, limit: int = 0) -> Path:
    device = pick_device(device_name)
    apo, asz, ack = load_checkpoint(apo_ckpt, device)
    fasc, fsz, fck = load_checkpoint(fasc_ckpt, device)
    print(f"device={device} apo={ack.get('encoder')}/{asz} fasc={fck.get('encoder')}/{fsz}", flush=True)
    files = sorted(Path(image_dir or TEST_DIR).glob("IMG_*"))
    if limit:
        files = files[:limit]
    out = CACHE / tag
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files, 1):
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f)
        pa = predict(apo, asz, gray, device)
        pf = predict(fasc, fsz, gray, device)
        if pf.shape != pa.shape:
            pf = cv2.resize(pf, (pa.shape[1], pa.shape[0]), interpolation=cv2.INTER_LINEAR)
        np.savez_compressed(out / (f.name + ".npz"),
                            apo=pa.astype(np.float16), fasc=pf.astype(np.float16),
                            shape=np.array(gray.shape))
        if i % 50 == 0:
            print(f"{i}/{len(files)}", flush=True)
    print("wrote", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apo", required=True)
    ap.add_argument("--fasc", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default=os.environ.get("UMUD_DEVICE", "auto"))
    ap.add_argument("--images", default=None, help="directory of IMG_* images (default: UMUD_TEST_DIR)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run(args.apo, args.fasc, args.tag, args.device, args.images, args.limit)


if __name__ == "__main__":
    main()
