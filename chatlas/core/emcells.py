"""The EM around one cell, with everything except the cell and a thin band around its membrane blanked.

The volume is handled in blocks (default 256 x 256 x 32 voxels). Only blocks that touch the cell's surface exist;
each is downloaded once (EM + segmentation, with a margin so the band is right at block edges), masked and cached
on disk as a compressed .npz. The same blocks feed the Neuroglancer layer ("cell-only EM") and the synapse learner.

Coordinates are voxels of the viewer's resolution (vox_nm), axis order x, y, z, as everywhere in ChATlas.
"""
import os
import threading
from collections import OrderedDict

import numpy as np

from .config import DATA_DIR

EM_CACHE_DIR = os.path.join(DATA_DIR, "em_cache")


# ---------------------------------------------------------------------------------------------- sources
class CloudCellSource:
    """EM and the target's mask from the dataset (CloudVolume): image at the viewer's resolution; the mask from the
    supervoxel segmentation (possibly a coarser level, upsampled) compared with the cell's supervoxels."""

    def __init__(self, cave, root, img_source, vox_nm, log=print):
        from cloudvolume import CloudVolume
        tok = cave.client.auth.token
        src = str(img_source)
        # the CAVE token only for sources behind CAVE's login (a public bucket would read it as Google credentials)
        auth = {"secrets": tok} if ("middleauth" in src or src.startswith("graphene")) else {}
        src = src.replace("middleauth+", "")
        # bounded=False: blocks at the edge of the volume get zeros instead of an error
        self.img = CloudVolume(src, use_https=True, progress=False, fill_missing=True, bounded=False, parallel=1, **auth)
        vox = np.asarray(vox_nm, float)
        self.img_mip = _mip_with_resolution(self.img, vox)
        if self.img_mip is None:
            levels = [list(map(float, self.img.mip_resolution(m))) for m in range(len(self.img.available_mips))]
            raise RuntimeError(f"the EM has no level at {vox.tolist()} nm (levels: {levels})")
        self.img.mip = self.img_mip
        seg_src = cave.client.info.segmentation_source().replace("middleauth+", "")
        self.seg = CloudVolume(seg_src, use_https=True, secrets=tok, progress=False, agglomerate=False,
                               fill_missing=True, bounded=False)
        # coarsest segmentation level with the same z and at most 2x the xy voxel size, integer factor
        best, self.seg_factor = 0, np.array([1, 1, 1])
        for m in range(len(self.seg.available_mips)):
            r = np.asarray(self.seg.mip_resolution(m), float)
            f = r / vox
            if np.allclose(f, np.round(f)) and f[2] == 1 and f[0] <= 2 and f[1] <= 2 and np.all(f >= 1):
                if np.prod(f) >= np.prod(self.seg_factor):
                    best, self.seg_factor = m, np.round(f).astype(int)
        self.seg_mip = best
        log(f"cell-only EM: image level {self.img_mip}, segmentation level {self.seg_mip} "
            f"(x{self.seg_factor.tolist()}); getting the cell's supervoxels")
        self.cave = cave
        if root is None:                                 # a viewer of crops: no cell mask needed
            self.leaves = np.zeros(0, np.uint64)
            return
        self.leaves = np.unique(np.asarray(cave.client.chunkedgraph.get_leaves(int(root)), dtype=np.uint64))
        log(f"cell-only EM: {len(self.leaves):,} supervoxels")

    def image(self, lo, hi):
        a = np.asarray(self.img[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        a = a[..., 0] if a.ndim == 4 else a
        if a.dtype != np.uint8:
            a = a.astype(float)
            a = np.clip((a - a.min()) / max(np.ptp(a), 1e-9) * 255, 0, 255).astype(np.uint8)
        return a

    def cells(self, lo, hi):
        """Cell (root) IDs at the viewer's resolution for a small box (for placing a line's partner end)."""
        f = self.seg_factor
        slo, shi = np.floor_divide(lo, f), -np.floor_divide(-np.asarray(hi), f)
        s = np.asarray(self.seg.download(_bbox(slo, shi), mip=self.seg_mip, agglomerate=False))
        s = s[..., 0] if s.ndim == 4 else s
        ids = np.unique(s[s > 0])
        roots = np.asarray(self.cave.client.chunkedgraph.get_roots(ids), dtype=np.uint64) if len(ids) else ids
        lut = dict(zip(ids.tolist(), roots.tolist()))
        r = np.vectorize(lambda v: lut.get(int(v), 0), otypes=[np.uint64])(s) if len(ids) else s.astype(np.uint64)
        if np.any(f > 1):
            r = r.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)
        o = np.asarray(lo) - slo * f
        return r[o[0]:o[0] + hi[0] - lo[0], o[1]:o[1] + hi[1] - lo[1], o[2]:o[2] + hi[2] - lo[2]]

    def mask(self, lo, hi):
        f = self.seg_factor
        slo, shi = np.floor_divide(lo, f), -np.floor_divide(-np.asarray(hi), f)
        self.seg.mip = self.seg_mip
        s = np.asarray(self.seg[slo[0]:shi[0], slo[1]:shi[1], slo[2]:shi[2]])
        s = s[..., 0] if s.ndim == 4 else s
        m = np.isin(s, self.leaves)
        if np.any(f > 1):
            m = m.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)
        o = np.asarray(lo) - slo * f
        return m[o[0]:o[0] + hi[0] - lo[0], o[1]:o[1] + hi[1] - lo[1], o[2]:o[2] + hi[2] - lo[2]]


class MeshCellSource:
    """EM from the image server and the target's mask from its own mesh (cut into sections and filled), so blocks
    need no request to the segmentation server. The partner lookup (cells) still uses the segmentation, if it can."""

    def __init__(self, img_source, vox_nm, slicer, cave=None, root=None, log=print):
        from cloudvolume import CloudVolume
        src = str(img_source)
        auth = {"secrets": cave.client.auth.token} if (cave is not None and ("middleauth" in src or src.startswith("graphene"))) else {}
        src = src.replace("middleauth+", "")
        self.img = CloudVolume(src, use_https=True, progress=False, fill_missing=True, bounded=False, parallel=1, **auth)
        vox = np.asarray(vox_nm, float)
        self.img_mip = _mip_with_resolution(self.img, vox)
        if self.img_mip is None:
            raise RuntimeError(f"the EM has no level at {vox.tolist()} nm")
        self.img.mip = self.img_mip
        self.vox, self.slicer, self.cave, self.root = vox, slicer, cave, root
        self._seg = None
        log(f"cell-only EM: outline from the cell's mesh (no segmentation download), image level {self.img_mip}")

    image = CloudCellSource.image

    def mask(self, lo, hi, near_um=1.0):
        """Target mask from the mesh, section by section. Within near_um of the membrane each pixel is inside or
        outside according to the nearest piece of outline and its face's outward normal (the band and the learner
        only look there); further away, small closed outlines are filled, everything else counts as outside."""
        from scipy.ndimage import binary_fill_holes, distance_transform_edt
        from scipy.spatial import cKDTree
        if not hasattr(self, "_normals"):
            from .annotate import _face_frame
            self._normals = _face_frame(self.slicer.v, self.slicer.f)[1]
        lo, hi = np.asarray(lo), np.asarray(hi)
        shape = tuple(int(v) for v in hi - lo)
        out = np.zeros(shape, bool)
        um = self.vox / 1000.0
        centre = (lo[:2] + hi[:2]) / 2 * um[:2]
        radius = float(np.linalg.norm((hi[:2] - lo[:2]) * um[:2])) / 2 + near_um + 0.5
        t = np.linspace(0, 1, 16)[None, :, None]
        gy, gx = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))       # gx: x index, gy: y index
        for k in range(shape[2]):
            z_um = (lo[2] + k + 0.5) * um[2]
            seg, fid = self.slicer.section(z_um, center_xy=centre, radius_um=radius, max_segments=10 ** 8,
                                           return_faces=True)
            if not len(seg):
                continue
            a, b = seg[:, 0, :2] / um[:2] - lo[:2], seg[:, 1, :2] / um[:2] - lo[:2]
            p = np.floor(a[:, None, :] + t * (b - a)[:, None, :]).reshape(-1, 2).astype(np.int64)
            ok = (p[:, 0] >= 0) & (p[:, 0] < shape[0]) & (p[:, 1] >= 0) & (p[:, 1] < shape[1])
            edge = np.zeros(shape[:2], bool)
            edge[p[ok, 0], p[ok, 1]] = True
            if not edge.any():
                continue
            near = distance_transform_edt(~edge, sampling=um[:2]) <= near_um
            # side of each near pixel: nearest outline piece and the outward normal of its face
            mid = (a + b) / 2                                                   # in voxels (x, y)
            nrm = self._normals[fid][:, :2]
            q = np.stack([gx[near], gy[near]], 1).astype(float) + 0.5
            _, j = cKDTree(mid).query(q)
            inside = ((q - mid[j]) * nrm[j]).sum(1) < 0
            sl = np.zeros(shape[:2], bool)
            sl[near] = inside
            sl |= edge
            sl |= binary_fill_holes(edge) & ~near                               # interiors of small closed outlines
            out[:, :, k] = sl
        return out

    def cells(self, lo, hi):
        """Cell IDs around a site (for placing a line's partner end): needs the segmentation server."""
        if self._seg is None:
            if self.cave is None:
                raise RuntimeError("no segmentation")
            self._seg = CloudCellSource.__new__(CloudCellSource)
            from cloudvolume import CloudVolume
            tok = self.cave.client.auth.token
            seg_src = self.cave.client.info.segmentation_source().replace("middleauth+", "")
            self._seg.seg = CloudVolume(seg_src, use_https=True, secrets=tok, progress=False, agglomerate=False,
                                        fill_missing=True, bounded=False)
            best, f = 0, np.array([1, 1, 1])
            for m in range(len(self._seg.seg.available_mips)):
                r = np.asarray(self._seg.seg.mip_resolution(m), float) / self.vox
                if np.allclose(r, np.round(r)) and r[2] == 1 and r[0] <= 2 and r[1] <= 2 and np.all(r >= 1) \
                        and np.prod(r) >= np.prod(f):
                    best, f = m, np.round(r).astype(int)
            self._seg.seg_mip, self._seg.seg_factor, self._seg.cave = best, f, self.cave
        return CloudCellSource.cells(self._seg, lo, hi)


def _bbox(lo, hi):
    from cloudvolume import Bbox
    return Bbox(list(map(int, lo)), list(map(int, hi)))


def _mip_with_resolution(cv, vox):
    for m in range(len(cv.available_mips)):
        if np.allclose(np.asarray(cv.mip_resolution(m), float), vox, rtol=0.01):
            return m
    return None


# ---------------------------------------------------------------------------------------------- block store
class CellEMStore:
    """Masked EM blocks around one cell. Thread-safe; blocks are fetched on demand (or ahead with prefetch)."""

    def __init__(self, root, source, surface_um, vox_nm, band_um=0.5, block=(256, 256, 32), cache_dir=None,
                 memory_blocks=160):
        self.root, self.source = int(root), source
        self.vox = np.asarray(vox_nm, float)
        self.band_um = float(band_um)
        self.B = np.asarray(block, int)
        self.pad = np.ceil(self.band_um * 1000 / self.vox).astype(int) + 1
        tag = f"{self.root}_{'x'.join(str(int(v)) for v in self.vox)}_band{self.band_um:g}_b{'x'.join(map(str, self.B))}"
        self.cache_dir = cache_dir or os.path.join(EM_CACHE_DIR, tag)
        os.makedirs(self.cache_dir, exist_ok=True)
        # blocks near the surface: every surface point, moved by +-band in each axis
        sv = np.asarray(surface_um, float) * 1000 / self.vox
        sv = np.unique(np.floor(sv / 2).astype(np.int64), axis=0) * 2 + 1          # thin out to 2-voxel grid
        keys = set()
        for d in np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T:
            b = np.floor_divide(np.floor(sv + d * self.pad).astype(np.int64), self.B)
            keys.update(map(tuple, np.unique(b, axis=0).tolist()))
        self.blocks = keys
        arr = np.array(sorted(keys))
        self.lo = arr.min(0) * self.B                 # voxel bounds of all blocks
        self.hi = (arr.max(0) + 1) * self.B
        self._mem = OrderedDict()
        self._mem_max = int(memory_blocks)
        self._lock = threading.Lock()
        self._block_locks = {}
        self.n_fetched = 0

    # -- blocks
    def _path(self, b):
        return os.path.join(self.cache_dir, f"b_{b[0]}_{b[1]}_{b[2]}.npz")

    def is_cached(self, b):
        return tuple(b) in self._mem or os.path.exists(self._path(b))

    def n_cached(self):
        return sum(1 for b in self.blocks if os.path.exists(self._path(b)))

    def block(self, b, fetch=True):
        """(em uint8 with 0 outside the band, mask bool) for block b, or None if not available."""
        b = tuple(int(x) for x in b)
        if b not in self.blocks:
            return None
        with self._lock:
            if b in self._mem:
                self._mem.move_to_end(b)
                return self._mem[b]
            lk = self._block_locks.setdefault(b, threading.Lock())
        # one download per block, others wait for it; never wait forever on one that hangs (or at all without fetch)
        if not lk.acquire(timeout=STALL_S if fetch else 0.5):
            return None
        try:
            with self._lock:
                if b in self._mem:
                    return self._mem[b]
            p = self._path(b)
            out = None
            if os.path.exists(p):
                try:
                    with np.load(p) as z:
                        em = z["em"]
                        mask = np.unpackbits(z["mask"])[:em.size].reshape(em.shape).astype(bool)
                    out = (em, mask)
                except Exception:
                    out = None
            if out is None:
                if not fetch or self.source is None:      # offline: only blocks already on disk
                    return None
                out = self._build(b)
                tmp = p + ".tmp.npz"
                np.savez_compressed(tmp, em=out[0], mask=np.packbits(out[1]))
                os.replace(tmp, p)
                self.n_fetched += 1
            with self._lock:
                self._mem[b] = out
                while len(self._mem) > self._mem_max:
                    self._mem.popitem(last=False)
            return out
        finally:
            lk.release()

    def _build(self, b):
        from scipy.ndimage import distance_transform_edt
        core_lo = np.asarray(b) * self.B
        lo, hi = core_lo - self.pad, core_lo + self.B + self.pad
        em = self.source.image(lo, hi)
        m = self.source.mask(lo, hi)
        if m.any():
            keep = distance_transform_edt(~m, sampling=self.vox) <= self.band_um * 1000
        else:
            keep = np.zeros(m.shape, bool)
        em = np.where(keep, np.maximum(em, 1), 0).astype(np.uint8)    # 0 = blanked; the EM itself starts at 1
        c = tuple(slice(self.pad[i], self.pad[i] + self.B[i]) for i in range(3))
        return np.ascontiguousarray(em[c]), np.ascontiguousarray(m[c])

    def blocks_for(self, points_vox, margin_vox=(0, 0, 0)):
        """Block keys covering points (+- margin), only those near the cell."""
        p = np.asarray(points_vox, float).reshape(-1, 3)
        keys = set()
        m = np.asarray(margin_vox, float)
        for d in np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T:
            keys.update(map(tuple, np.unique(np.floor_divide(np.floor(p + d * m).astype(np.int64), self.B), axis=0).tolist()))
        return sorted(k for k in keys if k in self.blocks)

    def prefetch(self, keys, progress=None, cancelled=lambda: False, workers=6):
        """Download blocks (in parallel); returns the number that failed."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        todo = [k for k in keys if not os.path.exists(self._path(k))]
        failed = 0
        self.last_error = None
        if self.source is None:                           # offline: nothing to download
            return 0
        if not todo:
            return 0
        ex = ThreadPoolExecutor(workers)
        try:
            futs = {ex.submit(self.block, k): k for k in todo}
            for i, f in enumerate(_as_completed_or_stall(futs, cancelled)):
                if f is None:                            # no block arrived for STALL_S: the server stopped answering
                    left = [k for g, k in futs.items() if not g.done()]
                    failed += len(left)
                    self.last_error = (f"the EM server stopped answering ({len(left)} block(s) did not arrive within "
                                       f"{STALL_S:.0f} s)")
                    for g in futs:
                        g.cancel()
                    break
                try:
                    f.result()
                except Exception as e:
                    failed += 1
                    if self.last_error is None:
                        import traceback
                        self.last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
                    if failed >= 3 and failed == i + 1:          # nothing works: stop and say why
                        for g in futs:
                            g.cancel()
                        raise RuntimeError(f"could not download the EM: {self.last_error}")
                if progress:
                    progress(i + 1, len(todo), f"downloading the EM around the cell: block {i + 1}/{len(todo)}")
                if cancelled():
                    for g in futs:
                        g.cancel()
                    break
        finally:
            ex.shutdown(wait=False, cancel_futures=True)   # never wait for a download that hangs
        return failed

    # -- regions
    def region(self, lo, hi, fetch=True, max_fetch=None):
        """(em, mask) for the voxel box [lo, hi); blanked where blocks are missing (or not fetched)."""
        lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
        em = np.zeros(tuple(hi - lo), np.uint8)
        mask = np.zeros(tuple(hi - lo), bool)
        b0, b1 = np.floor_divide(lo, self.B), np.floor_divide(hi - 1, self.B)
        keys = [(x, y, z) for x in range(b0[0], b1[0] + 1) for y in range(b0[1], b1[1] + 1)
                for z in range(b0[2], b1[2] + 1) if (x, y, z) in self.blocks]
        allow = fetch and (max_fetch is None or sum(1 for k in keys if not self.is_cached(k)) <= max_fetch)
        for k in keys:
            blk = self.block(k, fetch=allow)
            if blk is None:
                continue
            klo = np.asarray(k) * self.B
            a, z = np.maximum(lo, klo), np.minimum(hi, klo + self.B)
            src = tuple(slice(a[i] - klo[i], z[i] - klo[i]) for i in range(3))
            dst = tuple(slice(a[i] - lo[i], z[i] - lo[i]) for i in range(3))
            em[dst] = blk[0][src]
            mask[dst] = blk[1][src]
        return em, mask


STALL_S = 120.0            # a download that sends nothing for this long is given up (the server sometimes hangs)


def _as_completed_or_stall(futs, cancelled=lambda: False, stall_s=None, poll_s=1.0):
    """Like as_completed, but yields None (once, then stops) when nothing completes for `stall_s` seconds, and
    stops when `cancelled()` (checked every `poll_s`), so a hung HTTP request never freezes the caller."""
    import time
    from concurrent.futures import FIRST_COMPLETED, wait
    stall_s = STALL_S if stall_s is None else stall_s
    pending = set(futs)
    last = time.monotonic()
    while pending:
        done, pending = wait(pending, timeout=poll_s, return_when=FIRST_COMPLETED)
        for f in done:
            yield f
        if done:
            last = time.monotonic()
        elif cancelled():
            return
        elif time.monotonic() - last > stall_s:
            yield None
            return


class _NGArray:
    """Array-like view of the store for neuroglancer.LocalVolume (index = voxel - store.lo)."""

    def __init__(self, store, max_fetch=6):
        self.store, self.max_fetch = store, max_fetch
        self.shape = tuple(int(v) for v in store.hi - store.lo)
        self.dtype = np.dtype(np.uint8)
        self.ndim = 3

    def __getitem__(self, item):
        lo = np.array([s.start or 0 for s in item], np.int64)
        hi = np.array([s.stop if s.stop is not None else n for s, n in zip(item, self.shape)], np.int64)
        # zoomed out (large requests): show what is cached, download only small requests near the view
        em, _ = self.store.region(lo + self.store.lo, hi + self.store.lo, fetch=True, max_fetch=self.max_fetch)
        return em


def neuroglancer_volume(store, ng):
    """A neuroglancer LocalVolume serving the store's masked EM at the viewer's resolution."""
    dims = ng.CoordinateSpace(names=["x", "y", "z"], units="nm", scales=list(map(float, store.vox)))
    return ng.LocalVolume(data=_NGArray(store), dimensions=dims, voxel_offset=list(map(int, store.lo)),
                          volume_type="image", max_downsampling=64)


CELL_EM_SHADER = """#uicontrol float dim slider(min=0, max=1, default=0.8)
#uicontrol bool only_cell checkbox(default=false)
void main() {
  float v = toNormalized(getDataValue());
  if (v == 0.0) {
    emitRGBA(vec4(0.0, 0.0, 0.0, only_cell ? 1.0 : dim));
  } else {
    emitGrayscale(v);
  }
}
"""
