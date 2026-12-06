"""Summarize the APO encoder probes."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = [
    ("r50_imagenet", "r50_radimagenet", "RadImageNet vs ImageNet (ResNet-50 U-Net)"),
    ("usfm_random", "usfm", "USFM vs random BEiT (BEiT + FPN)"),
]

rows = []
for f in sorted(HERE.glob("probe_*.json")):
    if f.name.startswith("probe_smoke"):
        continue
    d = json.load(open(f))
    h = d["history"]
    best = max(h, key=lambda x: x["dice"])
    last = h[-1]
    rows.append((d["model"], best["epoch"], best["dice"], best["mt_mae"], last["dice"], last["mt_mae"]))

print(f"{'model':18s} {'best_ep':>7s} {'best_dice':>9s} {'best_mt':>8s} {'last_dice':>9s} {'last_mt':>8s}")
for r in rows:
    print(f"{r[0]:18s} {r[1]:7d} {r[2]:9.4f} {r[3]:8.3f} {r[4]:9.4f} {r[5]:8.3f}")

print()
for a, b, label in PAIRS:
    da = next((r for r in rows if r[0] == a), None)
    db = next((r for r in rows if r[0] == b), None)
    if not da or not db:
        print(label, ": missing", a, b)
        continue
    print(f"{label}:")
    print(f"  {a:18s} best dice {da[2]:.4f}  mt {da[3]:.3f}")
    print(f"  {b:18s} best dice {db[2]:.4f}  mt {db[3]:.3f}")
    print(f"  delta (b-a) dice {db[2]-da[2]:+.4f}  mt {db[3]-da[3]:+.3f}")
