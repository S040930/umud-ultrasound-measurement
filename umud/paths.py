"""Repository-relative paths, each overridable with an environment variable.

The dataset keeps the layout of the public Kaggle release::

    umud-dataset/
        apo_imgs_v1/apo_images_new_model_v1/*.tif
        apo_masks_v1/apo_masks_new_model_v1/*.tif
        fasc_imgs_v1/...
        fasc_masks_v1/...
        test_images_v2/test_set_v2/*.tif

Nothing here is downloaded automatically; see ``docs/reproduction.md``.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("UMUD_ROOT", Path(__file__).resolve().parents[1])).resolve()
DATA = Path(os.environ.get("UMUD_DATA", ROOT / "umud-dataset")).resolve()
TEST_DIR = Path(os.environ.get("UMUD_TEST_DIR", DATA / "test_images_v2" / "test_set_v2")).resolve()
CACHE = Path(os.environ.get("UMUD_CACHE", ROOT / "cache")).resolve()
CHECKPOINTS = Path(os.environ.get("UMUD_CHECKPOINTS", ROOT / "checkpoints")).resolve()
ARTIFACTS = Path(os.environ.get("UMUD_ARTIFACTS", ROOT / "artifacts")).resolve()

# Leak-audited, group-disjoint split used by every controlled experiment.
SPLIT_MANIFEST = ROOT / "analysis" / "data_alignment_audit" / "proposed_similarity_split_090_v2.csv"

__all__ = ["ROOT", "DATA", "TEST_DIR", "CACHE", "CHECKPOINTS", "ARTIFACTS", "SPLIT_MANIFEST"]
