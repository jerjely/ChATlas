"""Caches that make Synapse partners fast the second time.

* supervoxel under each line end: a supervoxel never changes, so it is looked up in the EM segmentation only
  once (the slow part); the current root ID is always asked fresh (one quick batch call), so proofreading
  since then is taken into account;
* the fitted ChAT surfaces, keyed by the starburst cells used and the fit settings;
* the finished analysis of a set of lines, so reopening an unchanged session shows its results at once.
"""
import hashlib
import json
import os
import pickle
import time
from dataclasses import asdict

import numpy as np

from .config import DATA_DIR

CACHE_DIR = os.path.join(DATA_DIR, "partner_cache")
FIT_KEYS = ("voxel_nm", "samples_per_um2_sac", "max_samples_sac", "grid_um", "min_pts_per_bin", "poly_deg",
            "band_half_um", "smooth_um")
# settings that do not change an analysis
IGNORE = {"mesh_cache", "output_dir", "threads", "cache_max_gb", "faces_per_cell", "faces_target", "extra"}
VERSION = 1


def _h(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


# ------------------------------------------------------------------ supervoxels at points
_SV_PATH = os.path.join(CACHE_DIR, "supervoxels.pkl")
_sv = None


def _sv_table():
    global _sv
    if _sv is None:
        _sv = _load(_SV_PATH) or {}
    return _sv


def supervoxels(cave, xyz_nm, log=None):
    """Supervoxel IDs at points (nm), from the cache where known; only new points go to the segmentation."""
    res = np.asarray(cave.cv.resolution, float)
    vox = np.floor(np.asarray(xyz_nm, float) / res).astype(np.int64)
    keys = [tuple(int(c) for c in v) for v in vox]
    tab = _sv_table()
    out = np.array([tab.get(k, 0) for k in keys], dtype=np.uint64)
    todo = np.array([k not in tab for k in keys])
    if log:
        log(f"line ends: {int((~todo).sum())} known from earlier analyses, {int(todo.sum())} to look up in the segmentation")
    if todo.any():
        sv = cave.supervoxels_at_nm(np.asarray(xyz_nm, float)[todo])
        out[todo] = sv
        for k, s in zip([k for k, t in zip(keys, todo) if t], sv):
            if int(s) != 0:                      # empty spots may be filled by a later, better click
                tab[k] = int(s)
        try:
            _save(_SV_PATH, tab)
        except OSError:
            pass
    return out


# ------------------------------------------------------------------ ChAT frame
def frame_key(on_ids, off_ids, s):
    return _h(dict(v=VERSION, on=sorted(int(x) for x in on_ids), off=sorted(int(x) for x in off_ids),
                   fit={k: getattr(s, k) for k in FIT_KEYS}))


def load_frame(key):
    return _load(os.path.join(CACHE_DIR, "frames", key + ".pkl"))


def save_frame(key, frame):
    try:
        _save(os.path.join(CACHE_DIR, "frames", key + ".pkl"), frame)
    except Exception:
        pass


# ------------------------------------------------------------------ whole analyses
def result_key(parsed, s):
    L = parsed["lines"]
    rows = [[str(r.annotation_id), str(r.direction), round(r.Ax, 2), round(r.Ay, 2), round(r.Az, 2),
             round(r.Bx, 2), round(r.By, 2), round(r.Bz, 2)] for r in L.itertuples()]
    rows.sort()
    cfg = {k: v for k, v in asdict(s).items() if k not in IGNORE}
    return _h(dict(v=VERSION, lines=rows, res=[float(x) for x in parsed["res_nm"]], cfg=cfg))


def load_result(key):
    d = _load(os.path.join(CACHE_DIR, "results", key + ".pkl"))
    if not d or d.get("version") != VERSION:
        return None, None
    return d["R"], d.get("saved")


def save_result(key, R):
    try:
        _save(os.path.join(CACHE_DIR, "results", key + ".pkl"),
              dict(version=VERSION, R=R, saved=time.strftime("%Y-%m-%d %H:%M")))
    except Exception:
        pass


def analyse(parsed, cave, meshes, s, log=print, progress=None, cancelled=lambda: False, reuse=True):
    """Synapse partners for these lines: the saved result if the same lines were analysed with the same
    settings (and reuse is on), otherwise a fresh analysis, which is then saved. Returns (R, saved_when)."""
    from .partners import run_partner_pipeline
    key = result_key(parsed, s)
    if reuse:
        R, when = load_result(key)
        if R is not None:
            log(f"same lines as an analysis from {when}: loaded it (Analyse again to redo it with the current tables)")
            return R, when
    R = run_partner_pipeline(parsed, cave, meshes, s, log=log, progress=progress, cancelled=cancelled)
    if not cancelled():
        save_result(key, R)
    return R, None
