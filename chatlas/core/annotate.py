"""Synapse annotation sessions on one target cell, done in a local Neuroglancer that ChATlas reads live.

* Progress: as you move through the EM in Neuroglancer's xy view, the parts of the target cell's surface within
  `radius_um` of the view centre (in the section plane) and within `depth_sections` sections of the current
  section are marked as checked. The fraction checked is weighted by membrane area.
* Synapses: line annotations in the 'synapses' layer. Each line is classified by which end touches the target
  (nearest mesh vertex within `touch_um`); the direction (input to / output from the target) is the mode that was
  active when the line first appeared, so both kinds can be annotated in one session.
* Saving: a Neuroglancer JSON state (so 'Load Neuroglancer state…' in Synapse partners reads it directly) with
  the direction in each annotation's description, plus a 'chatlasSession' entry holding the progress.
"""
import base64
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from .config import DATA_DIR

SESSION_DIR = os.path.join(DATA_DIR, "annotation_sessions")
DIRECTIONS = {"inputs": "input", "outputs": "output"}


def _vertex_area(verts, faces):
    """Membrane area belonging to each vertex (a third of each adjacent triangle)."""
    v = np.asarray(verts, float)
    f = np.asarray(faces, int)
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    out = np.zeros(len(v))
    for k in range(3):
        np.add.at(out, f[:, k], a / 3)
    return out


def _densify(verts, faces, spacing_um=0.2, max_n=1_500_000):
    """Points spread over a triangle mesh about every spacing_um (random, area-weighted)."""
    v, f = np.asarray(verts, float), np.asarray(faces, int)
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    n = int(min(max(a.sum() / spacing_um ** 2, len(v)), max_n))
    rng = np.random.default_rng(0)
    tri = rng.choice(len(f), n, p=a / a.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    p = (1 - r1)[:, None] * v[f[tri, 0]] + (r1 * (1 - r2))[:, None] * v[f[tri, 1]] + (r1 * r2)[:, None] * v[f[tri, 2]]
    return np.vstack([v, p])


class AnnotationSession:
    def __init__(self, target, verts_um, faces, vox_nm=(16, 16, 40), soma_um=None, radius_um=4.0, depth_sections=2,
                 touch_um=0.4, surface_pts=None):
        self.target = int(target)
        self.verts = np.asarray(verts_um, float)
        self.faces = np.asarray(faces, int)
        self.vox_nm = np.asarray(vox_nm, float)
        self.soma_um = None if soma_um is None else np.asarray(soma_um, float)
        self.radius_um = float(radius_um)
        self.depth_sections = int(depth_sections)
        self.touch_um = float(touch_um)
        self.area = _vertex_area(self.verts, self.faces)
        self.checked = np.zeros(len(self.verts), bool)
        self.tree = cKDTree(self.verts)
        # 'does this end touch the target': against points densely sampled over the full-resolution surface
        # (vertices of the simplified display mesh can be micrometres apart along thin dendrites)
        if surface_pts is None or not len(surface_pts):
            surface_pts = _densify(self.verts, self.faces, spacing_um=0.2)
        self.touch_tree = cKDTree(np.asarray(surface_pts, float))
        self.mode = "inputs"
        self.directions = {}              # annotation id -> "input" / "output" (mode when first seen)
        self.synapses = []                # list of dicts, see classify()
        self.last_pos_um = None
        self.started = time.time()

    # ------------------------------------------------------------------ geometry
    def vox_to_um(self, p):
        return np.asarray(p, float)[:3] * self.vox_nm / 1000.0

    def um_to_vox(self, p):
        return np.asarray(p, float)[:3] * 1000.0 / self.vox_nm

    # ------------------------------------------------------------------ progress
    def update_view(self, position_vox):
        """Mark the surface around the current Neuroglancer position as checked. Returns the number newly marked."""
        c = self.vox_to_um(position_vox)
        self.last_pos_um = c
        dz = self.depth_sections * self.vox_nm[2] / 1000.0 + 1e-6
        near = np.abs(self.verts[:, 2] - c[2]) <= dz
        if not near.any():
            return 0
        idx = np.flatnonzero(near & ~self.checked)
        if not len(idx):
            return 0
        d2 = ((self.verts[idx, :2] - c[:2]) ** 2).sum(1)
        new = idx[d2 <= self.radius_um ** 2]
        self.checked[new] = True
        return len(new)

    def update_path(self, positions_vox):
        """Mark the views along a series of positions, filling in between consecutive ones that are close
        (scrolling quickly through sections, or panning along a dendrite). Returns the number newly marked."""
        n = 0
        prev = self.last_pos_um
        sec = self.vox_nm[2] / 1000.0
        for p in positions_vox:
            c = self.vox_to_um(p)
            if prev is not None:
                d_xy = float(np.linalg.norm(c[:2] - prev[:2]))
                d_z = abs(float(c[2] - prev[2]))
                if d_xy <= 4 * self.radius_um and d_z <= 60 * sec and (d_xy > 0 or d_z > 0):
                    steps = int(max(np.ceil(d_z / sec), np.ceil(d_xy / max(self.radius_um / 2, 1e-3))))
                    for t in np.linspace(0, 1, steps + 1)[1:-1]:
                        n += self.update_view(self.um_to_vox(prev + t * (c - prev)))
            n += self.update_view(p)
            prev = c
        return n

    def fraction_checked(self):
        return float(self.area[self.checked].sum() / max(self.area.sum(), 1e-12))

    def reset_progress(self):
        self.checked[:] = False

    def next_unchecked(self, from_um=None):
        """Nearest unchecked part of the cell (µm), measured from the current position (or the soma)."""
        todo = np.flatnonzero(~self.checked)
        if not len(todo):
            return None
        p = from_um if from_um is not None else (self.last_pos_um if self.last_pos_um is not None else self.soma_um)
        if p is None:
            p = self.verts[todo].mean(0)
        d = ((self.verts[todo] - p) ** 2).sum(1)
        return self.verts[todo[int(np.argmin(d))]]

    # ------------------------------------------------------------------ synapses
    def classify(self, lines):
        """lines: iterable of (id, pointA_vox, pointB_vox). Updates self.synapses; returns it."""
        out = []
        for aid, a, b in lines:
            aid = str(aid)
            if aid not in self.directions:
                self.directions[aid] = DIRECTIONS[self.mode]
            A, B = self.vox_to_um(a), self.vox_to_um(b)
            da, _ = self.touch_tree.query(A)
            db, _ = self.touch_tree.query(B)
            on_a, on_b = da <= self.touch_um, db <= self.touch_um
            if on_a and not on_b:
                end, site, partner = "A", A, B
            elif on_b and not on_a:
                end, site, partner = "B", B, A
            elif on_a and on_b:
                end, site, partner = ("A", A, B) if da <= db else ("B", B, A)
                end = "both"
            else:
                end, site, partner = "none", (A if da <= db else B), (B if da <= db else A)
            out.append(dict(id=aid, direction=self.directions[aid], target_end=end,
                            site_um=site, partner_um=partner,
                            dist_soma_um=float(np.linalg.norm(site - self.soma_um)) if self.soma_um is not None else np.nan,
                            gap_um=float(min(da, db)), a_vox=np.asarray(a, float)[:3], b_vox=np.asarray(b, float)[:3]))
        known = {s["id"] for s in out}
        self.directions = {k: v for k, v in self.directions.items() if k in known}
        self.synapses = out
        return out

    def counts(self):
        n_in = sum(1 for s in self.synapses if s["direction"] == "input")
        return n_in, len(self.synapses) - n_in, sum(1 for s in self.synapses if s["target_end"] in ("none", "both"))

    # ------------------------------------------------------------------ saving
    def session_json(self):
        packed = base64.b64encode(np.packbits(self.checked).tobytes()).decode("ascii")
        return {"version": 1, "target": str(self.target), "mode": self.mode, "radius_um": self.radius_um,
                "depth_sections": self.depth_sections, "touch_um": self.touch_um, "n_vertices": int(len(self.verts)),
                "checked": packed, "directions": self.directions, "fraction_checked": self.fraction_checked(),
                "saved": time.strftime("%Y-%m-%d %H:%M:%S")}

    def apply_session_json(self, d):
        """Restore progress and directions from a saved session (progress only if the mesh matches)."""
        self.mode = d.get("mode", self.mode)
        self.radius_um = float(d.get("radius_um", self.radius_um))
        self.depth_sections = int(d.get("depth_sections", self.depth_sections))
        self.directions = {str(k): v for k, v in d.get("directions", {}).items()}
        if int(d.get("n_vertices", -1)) == len(self.verts) and d.get("checked"):
            bits = np.unpackbits(np.frombuffer(base64.b64decode(d["checked"]), np.uint8))[:len(self.verts)]
            self.checked = bits.astype(bool)
            return True
        return False

    def save(self, path, ng_state):
        """Write the Neuroglancer state (with directions in the annotation descriptions) plus the session."""
        st = json.loads(json.dumps(ng_state, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        for layer in st.get("layers", []):
            if layer.get("type") == "annotation":
                for a in layer.get("annotations", []):
                    d = self.directions.get(str(a.get("id")))
                    if d:
                        a["description"] = d
        st["chatlasSession"] = self.session_json()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f)
        os.replace(tmp, path)
        return path


def default_session_path(target):
    return os.path.join(SESSION_DIR, f"target_{int(target)}.json")


def load_session_file(path):
    """Returns (neuroglancer_state_without_session_entry, session_dict_or_None)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    st = json.loads(text[text.index("{"):])
    sess = st.pop("chatlasSession", None)
    return st, sess


def lines_from_state(state_json, layer_name="synapses"):
    """(id, pointA, pointB) of the line annotations in one layer of a Neuroglancer state dict."""
    for layer in state_json.get("layers", []):
        if layer.get("name") == layer_name and layer.get("type") == "annotation":
            return [(a.get("id"), a["pointA"], a["pointB"]) for a in layer.get("annotations", []) if a.get("type") == "line"]
    return []


class MeshSlicer:
    """Outline of a mesh in one section plane (z = const), fast enough to redo on every section step:
    faces are sorted by their lowest z, so only the faces spanning the plane are examined."""

    def __init__(self, verts_um, faces):
        self.v = np.asarray(verts_um, np.float32)
        f = np.asarray(faces, np.int64)
        z = self.v[f][:, :, 2]
        zmin, zmax = z.min(1), z.max(1)
        order = np.argsort(zmin, kind="stable")
        self.f = f[order]
        self.zmin, self.zmax = zmin[order], zmax[order]
        self.max_extent = float((zmax - zmin).max()) if len(f) else 0.0

    def section(self, z_um, center_xy=None, radius_um=None, max_segments=6000):
        """Line segments (M, 2, 3) in µm where the plane z = z_um cuts the mesh (optionally only near center_xy)."""
        z0 = float(z_um) + 1e-4                          # 0.1 nm: avoid vertices exactly on the plane
        lo = np.searchsorted(self.zmin, z0 - self.max_extent, side="left")
        hi = np.searchsorted(self.zmin, z0, side="right")
        idx = np.arange(lo, hi)
        idx = idx[self.zmax[idx] >= z0]
        if not len(idx):
            return np.zeros((0, 2, 3), np.float32)
        tri = self.v[self.f[idx]]                        # (n, 3, 3)
        if center_xy is not None and radius_um is not None:
            c = tri[:, :, :2].mean(1)
            near = ((c - np.asarray(center_xy, np.float32)) ** 2).sum(1) <= radius_um ** 2
            tri = tri[near]
        if not len(tri):
            return np.zeros((0, 2, 3), np.float32)
        tri = tri.astype(np.float64)
        d = tri[:, :, 2] - z0                            # signed distance of each vertex to the plane
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):            # each edge that crosses the plane gives one point
            cross = (d[:, a] * d[:, b]) < 0
            t = np.where(cross, d[:, a] / np.where(cross, d[:, a] - d[:, b], 1), 0)
            p = tri[:, a] + t[:, None] * (tri[:, b] - tri[:, a])
            pts.append((cross, p))
        segs = []
        for (ca, pa), (cb, pb) in ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])):
            m = ca & cb
            segs.append(np.stack([pa[m], pb[m]], 1))
        out = np.concatenate(segs, 0) if segs else np.zeros((0, 2, 3), np.float32)
        out[:, :, 2] = z_um
        if len(out) > max_segments:                      # keep the nearest ones
            c = out[:, :, :2].mean(1)
            ref = np.asarray(center_xy, np.float32) if center_xy is not None else c.mean(0)
            out = out[np.argsort(((c - ref) ** 2).sum(1))[:max_segments]]
        return out
