"""U-Net segmentation of aponeuroses and fascicles, with an on-disk cache of probability maps.

Two model sets:
* tag "test" / "osf": single ResNet-34 U-Nets from checkpoints/ (dataset watehell/umud-r34-unet-weights),
  input read with cv2 grayscale.
* tag "test_ens": our own 5-fold ResNet-34 U-Net ensemble from checkpoints_ens/ (output of the Kaggle
  notebook umud-seg-ensemble-r34), input read with PIL grayscale and maps quantised to uint8 exactly
  as in that notebook.

Checkpoints are dicts {"encoder", "state", "size"} for smp.Unet(in_channels=1, classes=1).
Inference uses a horizontal-flip TTA. Maps are cached as float16 so geometry experiments can be
re-run in seconds without touching the networks again.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("UMUD_CHECKPOINTS", ROOT / "checkpoints"))
CKPT_ENS = ROOT / "checkpoints_ens"
CKPT_ENC = ROOT / "checkpoints_enc_b3"   # swappable-encoder U-Net, {kind}_f{fold}.pt
CACHE = Path(os.environ.get("UMUD_CACHE", ROOT / "cache"))
TEST_DIR = Path(os.environ.get("UMUD_TEST_DIR", ROOT / "umud-dataset/test_images_v2/test_set_v2"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENS_FOLDS = 5


def read_gray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g


def load_model(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1,
                 classes=int(c.get("classes", 1)))
    m.load_state_dict({k: v.float() for k, v in c["state"].items()})
    return m.to(DEV).eval(), tuple(c["size"])


@torch.no_grad()
def predict(models, size, gray):
    """Mean of sigmoid(model(x)) and its h-flip over all models."""
    oh, ow = size
    x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = torch.from_numpy(x)[None, None].to(DEV)
    acc = 0
    for m in models:
        acc = acc + torch.sigmoid(m(x)) + torch.sigmoid(m(x.flip(-1))).flip(-1)
    return (acc / (2 * len(models)))[0, 0].cpu().numpy()


def _model_sets(tag):
    if tag == "test_ens":
        sets = []
        for kind in ("apo", "fasc"):
            loaded = [load_model(CKPT_ENS / f"{kind}_r34_f{f}.pt") for f in range(ENS_FOLDS)]
            sets.append(([m for m, _ in loaded], loaded[0][1]))
        return sets
    if tag.startswith("enc_"):
        # any number of folds present in the directory is averaged
        sets = []
        for kind in ("apo", "fasc"):
            files = sorted(CKPT_ENC.glob(f"{kind}_f*.pt"))
            if not files:
                raise FileNotFoundError(f"no {kind} checkpoints in {CKPT_ENC}")
            loaded = [load_model(f) for f in files]
            sets.append(([m for m, _ in loaded], loaded[0][1]))
        return sets
    return [([m], s) for m, s in (load_model(CKPT / "apo_resnet34_384x576_f0.pt"),
                                  load_model(CKPT / "fasc_resnet34_384x576_f0.pt"))]


def _infer(sets, tag, path):
    if tag == "test_ens":
        g = np.asarray(Image.open(path).convert("L"))
        pa, pf = (np.round(predict(ms, size, g) * 255) / 255 for ms, size in sets)
    else:
        g = read_gray(path)
        pa, pf = (predict(ms, size, g) for ms, size in sets)
    return pa, pf, g.shape


def cached_maps(files, tag):
    """Return {name: (p_apo, p_fasc, (H0, W0))}, computing and caching missing entries."""
    out_dir = CACHE / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = None
    res = {}
    for i, f in enumerate(files):
        f = Path(f)
        npz = out_dir / (f.name + ".npz")
        if not npz.exists():
            if sets is None:
                if DEV.type == "cpu":
                    torch.set_num_threads(4)
                sets = _model_sets(tag)
            pa, pf, shape = _infer(sets, tag, f)
            np.savez_compressed(npz, apo=pa.astype(np.float16), fasc=pf.astype(np.float16), shape=np.array(shape))
            if (i + 1) % 50 == 0:
                print(f"{tag}: {i + 1}/{len(files)}", flush=True)
        z = np.load(npz)
        res[f.name] = (z["apo"].astype(np.float32), z["fasc"].astype(np.float32), tuple(z["shape"]))
    return res


if __name__ == "__main__":
    import sys
    import time

    t = time.time()
    test = sorted(TEST_DIR.glob("IMG_*"))
    osf_dir = Path(os.environ.get("UMUD_OSF_DIR", ROOT / "umud-dataset/external/osf_arch/benchmark_dataset_architecture_v0.1.0"))
    osf = sorted(osf_dir.glob("im_*.tif"))
    which = sys.argv[1:] or ["osf", "test"]
    if "osf" in which:
        cached_maps(osf, "osf")
    for tag in ("test", "test_ens"):
        if tag in which:
            cached_maps(test, tag)
    print(f"done in {time.time() - t:.0f}s")