"""Compare USFM-finetuned APO vs deployed B4 APO on the 418 FASC validation images.

Same Tversky fascicle maps, same GT masks, same geometry; only the APO map
changes.  This measures whether the APO swap helps or hurts PA/FL.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/two_model_geometry"))
sys.path.insert(0, str(HERE))
from umud import geometry as G
from probe_apo import load_usfm, ViTFPN

MM = 0.09
USFM_CK = HERE / "usfm_ft224_best.pt"
B4_CK = ROOT / "server_export/checkpoints/apo_b4_fullw_e40_apo_best.pt"
FASC_PROB = ROOT / "experiments/two_model_geometry/valmaps/tversky"


def mask512(path):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > 512 or im.height > 512 else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize((512, 512), mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


def resize512(p):
    return np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                      .resize((512, 512), Image.Resampling.BILINEAR))


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # USFM
    usfm, _, rgb = load_usfm(False)
    ck = torch.load(USFM_CK, map_location="cpu", weights_only=False)
    usfm.load_state_dict(ck["state"])
    usfm = usfm.to(dev).eval()
    # B4
    c = torch.load(B4_CK, map_location="cpu", weights_only=False)
    b4 = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1, classes=1)
    b4.load_state_dict({k: v.float() for k, v in c["state"].items()})
    b4 = b4.to(dev).eval()
    asz = tuple(c["size"])

    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    recs = []
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            stem = Path(r["image_id"]).stem
            g = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
            # USFM 224
            x = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            t = torch.from_numpy(x)[None, None].repeat(1, 3, 1, 1).to(dev)
            mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
            pu = torch.sigmoid(usfm((t - mean) / std)).float()[0, 0].cpu().numpy()
            pu = resize512(pu)
            # B4 512x768
            xb = cv2.resize(g, (asz[1], asz[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            pb = torch.sigmoid(b4(torch.from_numpy(xb)[None, None].to(dev))).float()[0, 0].cpu().numpy()
            pb = resize512(pb)
            fp = FASC_PROB / (stem + ".npy")
            if not fp.exists():
                fp = FASC_PROB / (r["image_id"] + ".npy")
            pf = np.load(fp).astype(np.float32)
            gt = mask512(ROOT / r["mask_path"])
            rec = dict(image_id=r["image_id"])
            for name, apo in (("usfm", pu), ("b4", pb)):
                pred = G.measure(apo, pf, MM, MM)
                gtm = G.measure(apo, gt, MM, MM)
                rec[f"{name}_ok"] = bool(pred["ok"] and gtm["ok"])
                rec[f"{name}_pa"] = pred.get("pa_deg", np.nan)
                rec[f"{name}_fl"] = pred.get("fl_mm", np.nan)
                rec[f"{name}_gtpa"] = gtm.get("pa_deg", np.nan)
                rec[f"{name}_gtfl"] = gtm.get("fl_mm", np.nan)
                rec[f"{name}_mt"] = pred.get("mt_mm", np.nan)
            recs.append(rec)
            if i % 50 == 0:
                print(i, flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(HERE / "downstream_apo.csv", index=False)
    for name in ("usfm", "b4"):
        ok = df[df[f"{name}_ok"]]
        pa = (ok[f"{name}_pa"] - ok[f"{name}_gtpa"]).abs()
        fl = (ok[f"{name}_fl"] - ok[f"{name}_gtfl"]).abs()
        print(f"{name}: n={len(ok)} PA MAE {pa.mean():.3f} (med {pa.median():.3f})  "
              f"FL MAE {fl.mean():.2f} (med {fl.median():.2f})  MT mean {ok[f'{name}_mt'].mean():.2f}")
    both = df[df.usfm_ok & df.b4_ok]
    dpa = (both.usfm_pa - both.usfm_gtpa).abs() - (both.b4_pa - both.b4_gtpa).abs()
    dfl = (both.usfm_fl - both.usfm_gtfl).abs() - (both.b4_fl - both.b4_gtfl).abs()
    print(f"paired usfm-b4: dPA {dpa.mean():+.3f} (med {dpa.median():+.3f})  "
          f"dFL {dfl.mean():+.3f} (med {dfl.median():+.3f})  n={len(both)}")
    print(f"MT correlation usfm vs b4: {np.corrcoef(both.usfm_mt, both.b4_mt)[0,1]:.4f}, "
          f"mean diff {(both.usfm_mt - both.b4_mt).mean():+.3f}")


if __name__ == "__main__":
    main()
