"""Where the EM volume ends, and how much of a cell's dendritic field lies outside it.

A cell near the edge of the volume is cut off: the part of its arbor outside the volume, and every synapse
there, is missing. Seen in the retinal plane that looks like 'no partners on that side'. This module finds the
volume's edge in each cell's own retinal frame and measures how much of the field falls outside.
"""
import json
import os

import numpy as np

CACHE = os.path.join(os.path.expanduser("~"), "ChATlas", "volume_bounds.json")
NEAR_UM = 5.0            # arbor within this distance of the edge counts as touching it
MIN_TOUCH = 10           # arbor sample points that must touch the edge to call the cell cut


# ---------------------------------------------------------------------------------------------
# the volume's bounding box (µm), read once from the segmentation's info and kept
# ---------------------------------------------------------------------------------------------
def _cache():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except Exception:
        return {}


def cached_bounds(src):
    b = _cache().get(src)
    return (np.array(b["lo"], float), np.array(b["hi"], float)) if b else None


def fetch_bounds(cave, log=print):
    """(lo, hi) of the segmentation volume in µm, from its info file (small download, cached)."""
    src = cave.client.info.segmentation_source().replace("middleauth+", "")
    have = cached_bounds(src)
    if have is not None:
        return have
    from cloudvolume import CloudVolume
    cv = CloudVolume(src, use_https=True, secrets=cave.client.auth.token, progress=False)
    b, res = cv.meta.bounds(0), np.asarray(cv.meta.resolution(0), float)
    lo, hi = np.asarray(b.minpt, float) * res / 1000, np.asarray(b.maxpt, float) * res / 1000
    c = _cache()
    c[src] = dict(lo=lo.tolist(), hi=hi.tolist())
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(c, f, indent=1)
    log(f"EM volume: {lo.round(1).tolist()} – {hi.round(1).tolist()} µm")
    return lo, hi


# ---------------------------------------------------------------------------------------------
# the volume's outline in a cell's retinal plane
# ---------------------------------------------------------------------------------------------
def footprint(lo, hi, frame=None):
    """Convex polygon (n x 2, u/v in µm, counter-clockwise) where the plane at the arbor's depth cuts the box.
    frame: dict(R, origin, offset, w) saved with the cell; without it the retina is taken as lying flat in x/y."""
    if frame is None:
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], float)
    R, origin, offset = np.asarray(frame["R"], float), np.asarray(frame["origin"], float), np.asarray(frame["offset"], float)
    e3, c = R[2], float(frame["w"]) + float(np.asarray(origin) @ R[2])
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    pts = []
    for i in range(8):
        for j in range(i + 1, 8):
            a, b = corners[i], corners[j]
            if np.count_nonzero(a != b) != 1:
                continue                                    # not an edge of the box
            fa, fb = a @ e3 - c, b @ e3 - c
            if abs(fa) < 1e-9:
                pts.append(a)
            elif fa * fb < 0:
                pts.append(a + fa / (fa - fb) * (b - a))
    if len(pts) < 3:
        return None
    uv = ((np.array(pts) - origin) @ R.T + offset)[:, :2]
    cen = uv.mean(0)
    uv = uv[np.argsort(np.arctan2(uv[:, 1] - cen[1], uv[:, 0] - cen[0]))]
    keep = [0] + [k for k in range(1, len(uv)) if np.hypot(*(uv[k] - uv[k - 1])) > 1e-6]
    return uv[keep]


def inside_distance(poly, P):
    """Distance (µm) of points to the polygon's edge: positive inside, negative outside (convex polygon)."""
    P = np.atleast_2d(np.asarray(P, float))
    d = np.full(len(P), np.inf)
    n = len(poly)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        t = b - a
        nrm = np.array([-t[1], t[0]]) / np.hypot(*t)      # inward normal for a counter-clockwise polygon
        d = np.minimum(d, (P - a) @ nrm)
    return d


# ---------------------------------------------------------------------------------------------
# how much of one cell is cut off
# ---------------------------------------------------------------------------------------------
def edge_info(rec, bounds, n_sectors=12):
    """For a saved cell record: does its arbor run into the volume's edge, and roughly how much of its field
    lies outside? Returns None when the record has no arbor or soma position."""
    A, o = rec.get("arbor_uv"), rec.get("soma_uv")
    if bounds is None or A is None or o is None or not len(A):
        return None
    frame = rec.get("frame")
    poly = footprint(bounds[0], bounds[1], frame)
    if poly is None:
        return None
    o = np.asarray(o, float)
    d_arb = inside_distance(poly, A)
    touch = int((d_arb < NEAR_UM).sum())
    r = np.hypot(A[:, 0] - o[0], A[:, 1] - o[1])
    th = np.arctan2(A[:, 1] - o[1], A[:, 0] - o[0])
    # field radius from the side that is not cut (a cut side would make the field look smaller than it is)
    edges = np.linspace(-np.pi, np.pi, n_sectors + 1)
    sec = np.clip(np.digitize(th, edges) - 1, 0, n_sectors - 1)
    mid = (edges[:-1] + edges[1:]) / 2
    rf_all = float(np.percentile(r, 95))
    probe = o + np.c_[np.cos(mid), np.sin(mid)] * rf_all
    whole = inside_distance(poly, probe) > NEAR_UM          # sectors whose full radius is inside the volume
    ok = np.isin(sec, np.where(whole)[0])
    rf = float(np.percentile(r[ok], 95)) if ok.sum() > 50 else rf_all
    # sample the disk of that radius and see how much is outside the volume
    rng = np.random.default_rng(0)
    m = 6000
    rr, tt = rf * np.sqrt(rng.random(m)), rng.uniform(-np.pi, np.pi, m)
    D = o + np.c_[rr * np.cos(tt), rr * np.sin(tt)]
    out = inside_distance(poly, D) < 0
    s_idx = np.clip(np.digitize(tt, edges) - 1, 0, n_sectors - 1)
    by_sector = [float(out[s_idx == k].mean()) if (s_idx == k).any() else 0.0 for k in range(n_sectors)]
    return dict(cut=touch >= MIN_TOUCH, touching=touch, outside=float(out.mean()), field_radius=rf,
                outside_by_sector=by_sector, sector_deg=float(360 / n_sectors), approx=frame is None,
                soma_inside=bool(inside_distance(poly, o)[0] > 0), footprint=poly)


def describe(e):
    """Short text for the cell list."""
    if e is None:
        return "–"
    if not e["cut"]:
        return "inside"
    s = f"cut · ~{e['outside']:.0%} of field outside"
    return ("≈ " if e["approx"] else "") + s
