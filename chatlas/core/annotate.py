"""Synapse annotation sessions on one target cell, done in a local Neuroglancer that ChATlas reads live.

* Progress: as you move through the EM in Neuroglancer's xy view, the parts of the target cell's surface within
  `radius_um` of the view centre (in the section plane) and within `depth_sections` sections of the current
  section are marked as checked. The fraction checked is weighted by membrane area.
  Inputs and outputs have separate progress: the 'checking for' mode (inputs / outputs / both) decides which
  of the two is advanced while you move.
* Synapses: line annotations in the 'synapses' layer, drawn from the presynaptic to the postsynaptic side.
  The direction comes from the line itself: starting on another cell and ending on the target = input;
  starting on the target = output. Lines with both or neither end on the target are flagged ('?').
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
KINDS = ("input", "output")
MODE_KINDS = {"inputs": ("input",), "outputs": ("output",), "both": ("input", "output")}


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


def _face_frame(verts, faces):
    """Face centres and outward unit normals (oriented so the mesh volume is positive)."""
    v, f = np.asarray(verts, float), np.asarray(faces, np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    if (a * n).sum() < 0:                 # 6 x signed volume < 0: faces wound inwards
        n = -n
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return (a + b + c) / 3, n


class AnnotationSession:
    def __init__(self, target, verts_um, faces, vox_nm=(16, 16, 40), soma_um=None, radius_um=4.0, depth_sections=2,
                 touch_um=0.4, surface_pts=None, face_centers=None, face_normals=None):
        self.target = int(target)
        self.verts = np.asarray(verts_um, float)
        self.faces = np.asarray(faces, int)
        self.vox_nm = np.asarray(vox_nm, float)
        self.soma_um = None if soma_um is None else np.asarray(soma_um, float)
        self.radius_um = float(radius_um)
        self.depth_sections = int(depth_sections)
        self.touch_um = float(touch_um)
        self.area = _vertex_area(self.verts, self.faces)
        self.checked = {k: np.zeros(len(self.verts), bool) for k in KINDS}
        # checked by reviewing the synapse learner's proposals: scanned by the model, and every proposal there
        # accepted or rejected. Counts as checked for progress, but is not used as 'no synapse here' in training
        # (the model would only learn to agree with itself)
        self.reviewed = {k: np.zeros(len(self.verts), bool) for k in KINDS}
        self.tree = cKDTree(self.verts)
        # 'does this end touch the target': against points densely sampled over the full-resolution surface
        # (vertices of the simplified display mesh can be micrometres apart along thin dendrites)
        if surface_pts is None or not len(surface_pts):
            surface_pts = _densify(self.verts, self.faces, spacing_um=0.2)
        self.touch_tree = cKDTree(np.asarray(surface_pts, float))
        # inside / outside the target, for lines whose two ends are both close to its membrane: the end clicked on
        # the target lies inside its mesh. Face centres + outward normals of the full-resolution mesh if given.
        if face_centers is None or face_normals is None:
            face_centers, face_normals = _face_frame(self.verts, self.faces)
        self.face_centers = np.asarray(face_centers, np.float32)
        self.face_normals = np.asarray(face_normals, np.float32)
        self.face_tree = cKDTree(self.face_centers)
        self.legacy_directions = {}       # directions saved by ChATlas <= 1.8.3 (set by mode, lines partner -> target)
        self.mode = "inputs"              # which progress moving advances: inputs / outputs / both
        self.rejected = []                # proposed synapses the user rejected: [(position µm, kind)]
        self.checked_lines = set()        # ids of lines confirmed in 'Check my lines one by one' 
        self.synapses = []                # list of dicts, see classify()
        self.last_pos_um = None
        self.started = time.time()

    # ------------------------------------------------------------------ geometry
    def vox_to_um(self, p):
        return np.asarray(p, float)[..., :3] * self.vox_nm / 1000.0

    def um_to_vox(self, p):
        return np.asarray(p, float)[..., :3] * 1000.0 / self.vox_nm

    # ------------------------------------------------------------------ progress
    def update_view(self, position_vox):
        """Mark the surface around the current Neuroglancer position as checked. Returns the number newly marked."""
        c = self.vox_to_um(position_vox)
        self.last_pos_um = c
        dz = self.depth_sections * self.vox_nm[2] / 1000.0 + 1e-6
        kinds = MODE_KINDS.get(self.mode, ("input",))
        near = np.abs(self.verts[:, 2] - c[2]) <= dz
        if not near.any():
            return 0
        todo = np.zeros(len(self.verts), bool)
        for k in kinds:
            todo |= ~self.checked[k]
        idx = np.flatnonzero(near & todo)
        if not len(idx):
            return 0
        d2 = ((self.verts[idx, :2] - c[:2]) ** 2).sum(1)
        hit = idx[d2 <= self.radius_um ** 2]
        n = 0
        for k in kinds:
            n += int((~self.checked[k][hit]).sum())
            self.checked[k][hit] = True
        return n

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

    def fraction_checked(self, kind="input"):
        """Area fraction checked for 'input', 'output', or 'both' (checked for both kinds)."""
        m = (self.checked["input"] & self.checked["output"]) if kind == "both" else self.checked[kind]
        return float(self.area[m].sum() / max(self.area.sum(), 1e-12))

    def covered(self, kind):
        """Checked by eye or by reviewing proposals."""
        return self.checked[kind] | self.reviewed[kind]

    def fraction_covered(self, kind="input"):
        m = self.covered(kind)
        return float(self.area[m].sum() / max(self.area.sum(), 1e-12))

    def fraction_reviewed_only(self, kind="input"):
        m = self.reviewed[kind] & ~self.checked[kind]
        return float(self.area[m].sum() / max(self.area.sum(), 1e-12))

    def vertices_near(self, pts_um, reach_um):
        """Vertices within reach of any of the points."""
        pts = np.asarray(pts_um, float).reshape(-1, 3)
        if not len(pts):
            return np.zeros(len(self.verts), bool)
        d, _ = cKDTree(pts).query(self.verts, distance_upper_bound=reach_um)
        return np.isfinite(d)

    def mark_reviewed(self, scanned, pending_um, kinds, reach_um=2.0):
        """Scanned vertices with no proposal left to review within reach count as checked (by proposals).
        Returns the number newly marked."""
        done = scanned & ~self.vertices_near(pending_um, reach_um)
        n = 0
        for k in kinds:
            n += int((done & ~self.reviewed[k]).sum())
            self.reviewed[k] |= done
        return n

    def reset_progress(self, kinds=None):
        for k in (kinds or MODE_KINDS.get(self.mode, KINDS)):
            self.checked[k][:] = False
            self.reviewed[k][:] = False

    def next_unchecked(self, from_um=None):
        """Nearest part of the cell not yet checked for the active mode (µm), from the current position (or soma)."""
        m = np.zeros(len(self.verts), bool)
        for k in MODE_KINDS.get(self.mode, KINDS):
            m |= ~self.covered(k)
        todo = np.flatnonzero(m)
        if not len(todo):
            return None
        p = from_um if from_um is not None else (self.last_pos_um if self.last_pos_um is not None else self.soma_um)
        if p is None:
            p = self.verts[todo].mean(0)
        d = ((self.verts[todo] - p) ** 2).sum(1)
        return self.verts[todo[int(np.argmin(d))]]

    # ------------------------------------------------------------------ synapses
    def signed_distance(self, p_um, k=8):
        """Approximate signed distance (µm) of a point to the target's membrane: negative inside the cell."""
        d, i = self.face_tree.query(np.asarray(p_um, float), k=min(k, len(self.face_centers)))
        d, i = np.atleast_1d(d), np.atleast_1d(i)
        w = 1.0 / np.maximum(d, 1e-3)
        s = ((np.asarray(p_um, float) - self.face_centers[i]) * self.face_normals[i]).sum(1)
        return float((w * s).sum() / w.sum())

    def classify(self, lines):
        """lines: iterable of (id, pointA_vox, pointB_vox). Updates self.synapses; returns it."""
        out = []
        for aid, a, b in lines:
            aid = str(aid)
            A, B = self.vox_to_um(a), self.vox_to_um(b)
            da, _ = self.touch_tree.query(A)
            db, _ = self.touch_tree.query(B)
            on_a, on_b = da <= self.touch_um, db <= self.touch_um
            # lines go presynaptic (A, first click) -> postsynaptic (B)
            if on_a and not on_b:
                end, site, partner, direction = "A", A, B, "output"
            elif on_b and not on_a:
                end, site, partner, direction = "B", B, A, "input"
            elif on_a and on_b:
                # both ends near the membrane (short line across the cleft): the end inside the target is its end
                sa, sb = self.signed_distance(A), self.signed_distance(B)
                if (sa < 0) != (sb < 0) or abs(sa - sb) >= 0.03:
                    if sa <= sb:
                        end, site, partner, direction = "A", A, B, "output"
                    else:
                        end, site, partner, direction = "B", B, A, "input"
                else:
                    end, site, partner = ("A", A, B) if da <= db else ("B", B, A)
                    end, direction = "both", "?"
            else:
                end, site, partner = "none", (A if da <= db else B), (B if da <= db else A)
                direction = "?"
            if aid in self.legacy_directions:      # drawn with an older ChATlas: keep the direction chosen then
                direction = self.legacy_directions[aid]
            out.append(dict(id=aid, direction=direction, target_end=end,
                            site_um=site, partner_um=partner,
                            dist_soma_um=float(np.linalg.norm(site - self.soma_um)) if self.soma_um is not None else np.nan,
                            gap_um=float(min(da, db)), a_vox=np.asarray(a, float)[:3], b_vox=np.asarray(b, float)[:3]))
        self.synapses = out
        return out

    def counts(self):
        n_in = sum(1 for s in self.synapses if s["direction"] == "input")
        n_out = sum(1 for s in self.synapses if s["direction"] == "output")
        return n_in, n_out, len(self.synapses) - n_in - n_out

    @property
    def directions(self):
        return {s["id"]: s["direction"] for s in self.synapses if s["direction"] in KINDS}

    # ------------------------------------------------------------------ saving
    def session_json(self):
        pack = lambda m: base64.b64encode(np.packbits(m).tobytes()).decode("ascii")
        return {"version": 2, "target": str(self.target), "mode": self.mode, "radius_um": self.radius_um,
                "depth_sections": self.depth_sections, "touch_um": self.touch_um, "n_vertices": int(len(self.verts)),
                "checked_input": pack(self.checked["input"]), "checked_output": pack(self.checked["output"]),
                "reviewed_input": pack(self.reviewed["input"]), "reviewed_output": pack(self.reviewed["output"]),
                "covered_input": self.fraction_covered("input"), "covered_output": self.fraction_covered("output"),
                "directions": self.directions, "legacy_directions": self.legacy_directions,
                "rejected": [[float(x) for x in p] + [k] for p, k in self.rejected],
                "checked_lines": sorted(self.checked_lines),
                "checked_reliable": True,
                "vertices_q": self._pack_vertices(),   # so progress can be carried over if the mesh is rebuilt     # since 1.14.4 'checked' is only what was looked at (or marked by hand)
                "fraction_input": self.fraction_checked("input"), "fraction_output": self.fraction_checked("output"),
                "saved": time.strftime("%Y-%m-%d %H:%M:%S")}

    def apply_session_json(self, d):
        """Restore progress from a saved session (only if the mesh matches). Older sessions with one progress
        mask are restored into the kind(s) of the mode they were saved in."""
        if int(d.get("version", 1)) < 2:
            # older sessions: lines were always drawn partner -> target and the direction came from the mode
            self.legacy_directions = {str(k): v for k, v in d.get("directions", {}).items() if v in KINDS}
        else:
            self.legacy_directions = {str(k): v for k, v in d.get("legacy_directions", {}).items() if v in KINDS}
        self.rejected[:] = [(np.asarray(r[:3], float), r[3]) for r in d.get("rejected", []) if len(r) == 4]
        self.checked_lines = set(map(str, d.get("checked_lines", [])))
        mode = d.get("mode", self.mode)
        self.mode = mode if mode in MODE_KINDS else "inputs"
        self.radius_um = float(d.get("radius_um", self.radius_um))
        self.depth_sections = int(d.get("depth_sections", self.depth_sections))
        if int(d.get("n_vertices", -1)) != len(self.verts):
            return self._carry_over(d)

        unpack = lambda t: np.unpackbits(np.frombuffer(base64.b64decode(t), np.uint8))[:len(self.verts)].astype(bool)
        ok = False
        for k in KINDS:
            if d.get("checked_" + k):
                self.checked[k] = unpack(d["checked_" + k])
                ok = True
            if d.get("reviewed_" + k):
                self.reviewed[k] = unpack(d["reviewed_" + k])
                ok = True
        if not ok and d.get("checked"):
            m = unpack(d["checked"])
            for k in MODE_KINDS[self.mode]:
                self.checked[k] = m.copy()
            ok = True
        return ok

    # ------------------------------------------------------------------ progress across mesh rebuilds
    _Q = 0.05                                     # µm per step of the stored vertex positions

    def _pack_vertices(self):
        import zlib
        V = np.asarray(self.verts, float)
        lo = V.min(0)
        q = np.clip(np.round((V - lo) / self._Q), 0, 65535).astype("<u2")
        return dict(lo=[float(x) for x in lo], step=self._Q,
                    data=base64.b64encode(zlib.compress(q.tobytes(), 6)).decode("ascii"))

    def _carry_over(self, d, reach_um=0.6):
        """The mesh was rebuilt (a few vertices differ): carry the checked / reviewed parts over by position.
        Sessions saved before positions were stored: a part marked on (nearly) the whole cell is carried over
        as the whole cell; anything else starts again. Returns True if something was carried over."""
        import zlib
        n_old = int(d.get("n_vertices", 0))
        unpack = lambda t: np.unpackbits(np.frombuffer(base64.b64decode(t), np.uint8))[:n_old].astype(bool)
        old_pos = None
        vq = d.get("vertices_q")
        if vq:
            try:
                q = np.frombuffer(zlib.decompress(base64.b64decode(vq["data"])), "<u2").reshape(-1, 3)
                old_pos = q.astype(float) * float(vq["step"]) + np.asarray(vq["lo"], float)
            except Exception:
                old_pos = None
        if old_pos is not None and len(old_pos) == n_old:
            dist, idx = cKDTree(old_pos).query(np.asarray(self.verts, float))
            near = dist <= reach_um
        ok = False
        self.carried_over = []
        for name, store in (("checked", self.checked), ("reviewed", self.reviewed)):
            for k in KINDS:
                t = d.get(f"{name}_{k}")
                if not t:
                    continue
                m = unpack(t)
                if not m.any():
                    continue
                if old_pos is not None and len(old_pos) == n_old:
                    store[k] = near & m[idx]
                elif m.mean() >= 0.995:                   # the whole cell: true on any mesh
                    store[k][:] = True
                else:
                    self.carried_over.append(f"{name} {k}s lost ({m.mean():.0%} of the old mesh)")
                    continue
                ok = True
                self.carried_over.append(f"{name} {k}s {store[k].mean():.0%}")
        return ok

    def save(self, path, ng_state):
        """Write the Neuroglancer state (with the line-derived direction in each annotation's description) plus
        the session. Flagged lines are left without a direction."""
        st = json.loads(json.dumps(ng_state, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        dirs = self.directions
        # the outline is redrawn from the mesh: leave it out (it would only be mistaken for synapses)
        st["layers"] = [l for l in st.get("layers", []) if l.get("name") != "outline"]
        for layer in st.get("layers", []):
            if layer.get("type") == "annotation" and layer.get("name", "synapses") == "synapses":
                for a in layer.get("annotations", []):
                    d = dirs.get(str(a.get("id")))
                    if d:
                        a["description"] = d
                    elif a.get("description") in KINDS:
                        a.pop("description")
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

    def section(self, z_um, center_xy=None, radius_um=None, max_segments=6000, return_faces=False):
        """Line segments (M, 2, 3) in µm where the plane z = z_um cuts the mesh (optionally only near center_xy).
        return_faces: also the index (into self.f) of the face each segment comes from."""
        z0 = float(z_um) + 1e-4                          # 0.1 nm: avoid vertices exactly on the plane
        lo = np.searchsorted(self.zmin, z0 - self.max_extent, side="left")
        hi = np.searchsorted(self.zmin, z0, side="right")
        idx = np.arange(lo, hi)
        idx = idx[self.zmax[idx] >= z0]
        empty = (np.zeros((0, 2, 3), np.float32), np.zeros(0, np.int64)) if return_faces else np.zeros((0, 2, 3), np.float32)
        if not len(idx):
            return empty
        tri = self.v[self.f[idx]]                        # (n, 3, 3)
        if center_xy is not None and radius_um is not None:
            c = tri[:, :, :2].mean(1)
            near = ((c - np.asarray(center_xy, np.float32)) ** 2).sum(1) <= radius_um ** 2
            tri, idx = tri[near], idx[near]
        if not len(tri):
            return empty
        tri = tri.astype(np.float64)
        d = tri[:, :, 2] - z0                            # signed distance of each vertex to the plane
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):            # each edge that crosses the plane gives one point
            cross = (d[:, a] * d[:, b]) < 0
            t = np.where(cross, d[:, a] / np.where(cross, d[:, a] - d[:, b], 1), 0)
            p = tri[:, a] + t[:, None] * (tri[:, b] - tri[:, a])
            pts.append((cross, p))
        segs, fids = [], []
        for (ca, pa), (cb, pb) in ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])):
            m = ca & cb
            segs.append(np.stack([pa[m], pb[m]], 1))
            fids.append(idx[m])
        out = np.concatenate(segs, 0) if segs else np.zeros((0, 2, 3), np.float32)
        fid = np.concatenate(fids) if fids else np.zeros(0, np.int64)
        out[:, :, 2] = z_um
        if len(out) > max_segments:                      # keep the nearest ones
            c = out[:, :, :2].mean(1)
            ref = np.asarray(center_xy, np.float32) if center_xy is not None else c.mean(0)
            keep = np.argsort(((c - ref) ** 2).sum(1))[:max_segments]
            out, fid = out[keep], fid[keep]
        return (out, fid) if return_faces else out
