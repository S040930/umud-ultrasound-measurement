"""Put the repository root, this folder and the shared geometry scripts on sys.path.

Importing this module is enough; it is used by the standalone experiment
entry points so they run from any working directory.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parent / "two_model_geometry", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
