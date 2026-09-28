"""Shared helpers for the full-dataset reproduction package.

Path policy
-----------
- DATA_ROOT env var points to the directory holding raw data + caches.
  Default "/data/sjm" (A6000 box). On the 4090 box set DATA_ROOT=/data1/sjm.
- CUSTOM_DLRM_DIR env var points to the custom_dlrm checkout (for importing
  dlrm_models / dlrm_utils). Default: three levels up from this file
  (works when this package lives at custom_dlrm/rebuttal_fulldata_repro/scripts/).

This package reproduces the ALL-USERS, REAL-BAG, NO-CAP protocol (bag ~3.6/2.2/154),
which is DIFFERENT from the sibling rebuttal_full_latency/ package (active users
MINBAG>=10, MAX_BAG=256, bag 25/17/105). Use this one to match A6000 Tab.R5/R3b/Fig.R3.
"""
import os
import sys

DATA_ROOT = os.environ.get("DATA_ROOT", "/data/sjm")

_here = os.path.dirname(os.path.abspath(__file__))
# repo layout: <repo>/rebuttal/fulldata_repro/scripts/_common.py -> <repo> is three levels up
CUSTOM_DLRM_DIR = os.environ.get(
    "CUSTOM_DLRM_DIR", os.path.dirname(os.path.dirname(os.path.dirname(_here))))
if CUSTOM_DLRM_DIR not in sys.path:
    sys.path.insert(0, CUSTOM_DLRM_DIR)

# Raw data and cache locations (relative to DATA_ROOT)
RAW = {
    "movielens": os.path.join(DATA_ROOT, "ml-25m", "ratings.csv"),
    "cds": os.path.join(DATA_ROOT, "amazon_cds.jsonl"),
    "vg": os.path.join(DATA_ROOT, "amazon_vg.jsonl"),
}
CACHE = {
    "movielens": os.path.join(DATA_ROOT, "ml25m_full_users.npz"),
    "cds": os.path.join(DATA_ROOT, "amazon_cds_full_users.npz"),
    "vg": os.path.join(DATA_ROOT, "amazon_vg_full_users.npz"),
}


def is_int32_type(etype):
    """flowtt / fbttrec take int32 indices; ecorec / elrec take long."""
    return etype.startswith("flowtt") or etype == "fbttrec"
