"""Learn the synapses of a cell from its annotation session and propose new ones.

Training examples, all centred on a cell's membrane (the target, plus optional reference cells):
* positives: the annotated lines (their midpoints); label input or output from the line's direction, or just
  "a synapse" for reference cells whose lines carry no direction;
* negatives: membrane points in parts already checked (for inputs and/or outputs) without a synapse nearby,
  plus candidates the user rejected.
A label is only used for the kind (input / output) that was checked at that place: elsewhere it is unknown.

Input: a small 3D patch of the masked EM (cell + band around its membrane) and the target's mask, so the network
sees which side is the target and can tell inputs (vesicles / ribbon outside) from outputs (inside).

Needs PyTorch (installed on request from the app).
"""
import os

import numpy as np

# Apple GPU (MPS): run any operation it lacks on the CPU instead of failing (must be set before torch loads)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# pip's PyTorch brings its own OpenMP next to conda's; without this macOS can abort when both load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PATCH = np.array([48, 48, 12])          # x, y, z voxels (0.77 x 0.77 x 0.48 µm at 16 x 16 x 40 nm)
# 'no synapse' examples keep this far from every line end: beyond half a patch diagonal, so no annotated
# synapse sits at a counterexample's centre, but close enough that densely innervated cells keep membrane to learn from
NEG_CLEAR_UM = 0.6
MIN_KIND = 10              # fewest examples of a kind (input / output) for the network to learn it
JITTER = np.array([4, 4, 1])            # random shifts during training
KINDS = ("input", "output")


TORCH_ERROR = ""          # why the last import failed: "" (works), "missing" or the error text
_PREPARED = False


def prepare_torch():
    """Run before PyTorch is first imported.
    * Windows: PyTorch looks for its OpenMP library (libiomp5md.dll) also in the environment's Library\\bin, where the
      scientific stack keeps LLVM's library of the same name, which lacks functions PyTorch needs ('The specified
      procedure could not be found'). Loading PyTorch's own copy first binds that name to the right one.
    * Windows: ChATlas keeps math libraries single-threaded (OMP_NUM_THREADS=1, for VTK/Qt); PyTorch's own work on
      the processor gets all cores but one instead. macOS/Linux keep one thread (two OpenMP libraries there)."""
    global _PREPARED
    if _PREPARED:
        return
    import importlib.util
    import sys
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        spec = None
    if spec is None or not spec.submodule_search_locations:
        return                                   # not installed (yet): try again next time
    _PREPARED = True
    if sys.platform == "win32":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import ctypes
        lib = os.path.join(list(spec.submodule_search_locations)[0], "lib")
        for name in ("libiomp5md.dll",):
            p = os.path.join(lib, name)
            if os.path.exists(p):
                try:
                    ctypes.WinDLL(p)
                except OSError:
                    pass
    if sys.platform == "win32":
        # Windows has no GPU path here: give PyTorch's own work the processor's cores. (Not on macOS/Linux: there
        # a second OpenMP library is loaded beside PyTorch's, and running both multi-threaded crashes the app.)
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            import torch
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        except Exception:
            pass


def torch_available():
    global TORCH_ERROR
    try:
        prepare_torch()
        import torch  # noqa: F401
        TORCH_ERROR = ""
        return True
    except ModuleNotFoundError as e:
        TORCH_ERROR = "missing" if getattr(e, "name", "") in ("torch", None) else f"{type(e).__name__}: {e}"
        return False
    except Exception as e:                       # installed but cannot start (e.g. a DLL that Windows lacks)
        TORCH_ERROR = f"{type(e).__name__}: {e}"
        return False


def torch_hint(err):
    e = err.lower()
    if "procedure could not be found" in e or "winerror 127" in e:
        return ("Windows found PyTorch's libraries but loaded an older library of the same name from elsewhere "
                "(a version clash). Restart ChATlas; if it stays, use 'Reinstall PyTorch'.")
    if "dll" in e or "winerror 126" in e or "winerror 193" in e:
        return ("This usually means Windows lacks Microsoft's Visual C++ runtime, which PyTorch needs: install the "
                "<b>Microsoft Visual C++ Redistributable (x64)</b>, then restart ChATlas.")
    return ""


def torch_problem_text(err):
    """What to tell the person when PyTorch is there but does not start."""
    hint = torch_hint(err)
    return ("PyTorch is installed but does not start:<br><small><code>" + err[:400].replace("<", "&lt;") +
            "</code></small>" + ("<br>" + hint if hint else ""))


def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_net():
    import torch.nn as nn

    class GlobalMax(nn.Module):              # = AdaptiveMaxPool3d(1) + Flatten, but available on every device
        def forward(self, x):
            return x.amax(dim=(2, 3, 4))

    class SectionConv(nn.Conv3d):
        """A Conv3d that, on Apple GPUs, is computed from 2D convolutions: one per neighbouring section, summed.
        PyTorch's own Conv3d gives wrong results there for some layer sizes (checked with PyTorch 2.15), while
        Conv2d is right. Same weights as a Conv3d, so models stay compatible; on CPU/CUDA the normal Conv3d runs."""
        def forward(self, x):
            if x.device.type != "mps":
                return super().forward(x)
            return self.forward_2d(x)

        def forward_2d(self, x):
            import torch.nn.functional as F
            b, c, z, y, xx = x.shape
            kz, pz = self.kernel_size[0], self.padding[0]
            if pz:
                x = F.pad(x, (0, 0, 0, 0, pz, pz))
            out = None
            for dz in range(kz):
                sl = x[:, :, dz:dz + z].permute(0, 2, 1, 3, 4).reshape(b * z, c, y, xx)
                o = F.conv2d(sl, self.weight[:, :, dz], None, padding=self.padding[1:])
                out = o if out is None else out + o
            out = out + self.bias.view(1, -1, 1, 1)
            return out.reshape(b, z, -1, y, xx).permute(0, 2, 1, 3, 4).contiguous()

    def block(i, o, k):
        p = tuple(x // 2 for x in k)
        return [SectionConv(i, o, k, padding=p), nn.GroupNorm(8, o), nn.ReLU(inplace=True)]
        # GroupNorm, not BatchNorm: no running statistics, so training and use behave the same on every device
        # (BatchNorm's running statistics broke on Apple GPUs: every spot got the same score)
        return [nn.Conv3d(i, o, k, padding=p), nn.GroupNorm(8, o), nn.ReLU(inplace=True)]

    # tensors are (batch, channel, z, y, x); z has 4x fewer voxels, so the first layers are flat
    return nn.Sequential(
        *block(2, 16, (1, 3, 3)), *block(16, 16, (1, 3, 3)), nn.MaxPool3d((1, 2, 2)),       # 12 x 24 x 24
        *block(16, 32, (3, 3, 3)), *block(32, 32, (3, 3, 3)), nn.MaxPool3d((2, 2, 2)),      # 6 x 12 x 12
        *block(32, 64, (3, 3, 3)), *block(64, 64, (3, 3, 3)), nn.MaxPool3d((2, 2, 2)),      # 3 x 6 x 6
        *block(64, 64, (3, 3, 3)), GlobalMax(),
        nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(32, 2))


class CellData:
    """One cell's annotations as training material.
    direction_known: lines are drawn presynaptic -> postsynaptic (the session's directions are right);
                     otherwise every line only says "synapse here".
    assume_checked:  treat the whole cell as checked (a cell with (nearly) all synapses labelled)."""

    def __init__(self, sess, store, direction_known=True, assume_checked=False, name="target", fixed_kind=None):
        """fixed_kind: 'input' or 'output' when every line of this cell is that kind (whichever way it was drawn);
        then only that kind is annotated, so 'no synapse' elsewhere is only known for that kind."""
        self.sess, self.store = sess, store
        self.fixed_kind = fixed_kind
        self.direction_known, self.assume_checked, self.name = direction_known, assume_checked, name
        if not hasattr(sess, "rejected"):
            sess.rejected = []
        self.rejected = sess.rejected      # [(position µm, kind)] candidates the user rejected (kept in the session)

    def checked_at(self, pts_um):
        if self.assume_checked:
            out = np.ones((len(pts_um), 2), bool)
            if self.fixed_kind in KINDS:                 # only that kind was annotated
                out[:, 1 - KINDS.index(self.fixed_kind)] = False
            return out
        _, vi = self.sess.tree.query(np.asarray(pts_um, float))
        return np.stack([self.sess.checked[k][vi] for k in KINDS], 1)

    def examples(self, max_neg=None, rng=None):
        """centres (vox), labels (N, 2), known (N, 2), is_pos (N,), any (N,): positive of unknown direction."""
        rng = rng or np.random.default_rng(0)
        S = self.sess
        if self.fixed_kind in KINDS:
            syn = [s for s in S.synapses if s["target_end"] != "none"]
        elif self.direction_known:
            syn = [s for s in S.synapses if s["direction"] in KINDS]
        else:
            syn = [s for s in S.synapses if s["target_end"] != "none"]
        mids_um = np.array([(S.vox_to_um(s["a_vox"]) + S.vox_to_um(s["b_vox"])) / 2 for s in syn]).reshape(-1, 3)
        all_ends = [S.vox_to_um(s["a_vox"]) for s in S.synapses] + [S.vox_to_um(s["b_vox"]) for s in S.synapses]
        if self.fixed_kind in KINDS:
            j = KINDS.index(self.fixed_kind)
            P_lab = np.zeros((len(syn), 2)); P_lab[:, j] = 1
            P_known = np.zeros((len(syn), 2), bool); P_known[:, j] = True
            P_any = np.zeros(len(syn), bool)
        elif self.direction_known:
            P_lab = np.array([[s["direction"] == k for k in KINDS] for s in syn], float).reshape(-1, 2)
            P_known = self.checked_at(mids_um) if len(mids_um) else np.zeros((0, 2), bool)
            P_known[P_lab > 0] = True                               # an annotated kind is always known
            P_any = np.zeros(len(syn), bool)
        else:
            P_lab = np.zeros((len(syn), 2))
            P_known = np.zeros((len(syn), 2), bool)
            P_any = np.ones(len(syn), bool)
        # negatives: membrane points in checked parts, away from every annotation (and earlier proposals)
        surf = S.touch_tree.data
        known = self.checked_at(surf)
        ok = known.any(1)
        n_checked = int(ok.sum())
        if all_ends:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(np.asarray(all_ends)).query(surf)
            ok &= d > NEG_CLEAR_UM
        n_near = n_checked - int(ok.sum())
        idx = np.flatnonzero(ok)
        max_neg = max_neg or max(1500, 12 * max(len(syn), 1))
        if len(idx) > max_neg:
            # spread over the checked membrane: one point per 0.5 µm grid cell first, then sample; on thin
            # dendrites the grid keeps few points, so top up from the rest (other positions around the membrane)
            g = np.floor(surf[idx] / 0.5).astype(np.int64)
            _, first = np.unique(g, axis=0, return_index=True)
            spread = idx[first]
            if len(spread) > max_neg:
                idx = rng.choice(spread, max_neg, replace=False)
            else:
                rest = np.setdiff1d(idx, spread, assume_unique=True)
                idx = np.r_[spread, rng.choice(rest, min(len(rest), max_neg - len(spread)), replace=False)]
        N_um, N_known = surf[idx], known[idx]
        R_um = np.array([p for p, _ in self.rejected]).reshape(-1, 3)
        R_known = np.array([[k == kk for kk in KINDS] for _, k in self.rejected], bool).reshape(-1, 2)
        if len(R_um) and all_ends:
            # a rejection right next to a line is a misplaced proposal of a real synapse, not "no synapse": skip it
            from scipy.spatial import cKDTree
            d, _ = cKDTree(np.asarray(all_ends)).query(R_um)
            R_um, R_known = R_um[d > NEG_CLEAR_UM], R_known[d > NEG_CLEAR_UM]
        # where the 'no synapse' examples come from (membrane points on the 0.5 µm grid of the surface sample)
        self.neg_stats = dict(synapses=len(mids_um), checked=n_checked, near_lines=n_near, membrane=len(N_um),
                              rejected=len(R_um))
        centres_um = np.concatenate([mids_um, N_um, R_um])
        labels = np.concatenate([P_lab, np.zeros((len(N_um) + len(R_um), 2))])
        knowns = np.concatenate([P_known, N_known, R_known]).astype(bool)
        is_pos = np.r_[np.ones(len(mids_um), bool), np.zeros(len(N_um) + len(R_um), bool)]
        anys = np.r_[P_any, np.zeros(len(N_um) + len(R_um), bool)]
        return S.um_to_vox(centres_um), labels, knowns, is_pos, anys

    def patches(self, centres_vox, extra=(0, 0, 0), progress=None, cancelled=lambda: False, fetch=True):
        """(N, 2, z, y, x) uint8 patches (EM, mask*255), sized PATCH + 2*extra, from the cached/fetched blocks.
        fetch=False: only blocks already downloaded (the rest stay blank)."""
        size = PATCH + 2 * np.asarray(extra)
        c = np.round(np.asarray(centres_vox, float)).astype(np.int64).reshape(-1, 3)
        out = np.zeros((len(c), 2, size[2], size[1], size[0]), np.uint8)
        # fetch blocks first (in parallel), then cut
        if fetch:
            keys = self.store.blocks_for(c, margin_vox=size // 2 + 1)
            self.store.prefetch(keys, progress=progress, cancelled=cancelled)
        order = np.lexsort((c[:, 0] // self.store.B[0], c[:, 1] // self.store.B[1], c[:, 2] // self.store.B[2]))
        for n, i in enumerate(order):
            lo = c[i] - size // 2
            em, m = self.store.region(lo, lo + size, fetch=fetch)
            out[i, 0] = em.transpose(2, 1, 0)
            out[i, 1] = m.transpose(2, 1, 0) * np.uint8(255)
            if progress and n % 500 == 0:
                progress(n, len(c), f"cutting patches {n}/{len(c)}")
            if cancelled():
                break
        return out


class SynapseLearner:
    """Trains on the target cell (and optional reference cells) and proposes synapses on the target."""

    def __init__(self, sess, store, device=None):
        self.target = CellData(sess, store, direction_known=True, assume_checked=False, name="target")
        self.references = []
        self.device = device
        self.net = None
        self.metrics = None
        self.n_train = None

    # the target's session/store/rejections, for the app
    sess = property(lambda self: self.target.sess)
    store = property(lambda self: self.target.store)
    rejected = property(lambda self: self.target.rejected)

    def add_reference(self, sess, store, direction_known=False, assume_checked=True, name="reference", fixed_kind=None):
        self.references.append(CellData(sess, store, direction_known, assume_checked, name, fixed_kind))

    def _checked_at(self, pts_um):
        return self.target.checked_at(pts_um)

    def patches(self, centres_vox, extra=(0, 0, 0), progress=None, cancelled=lambda: False, fetch=True):
        return self.target.patches(centres_vox, extra, progress, cancelled, fetch=fetch)

    # ------------------------------------------------------------------ training
    @staticmethod
    def _augment(batch, rng):
        """Random crop from the padded patches, flips, xy rotation, contrast; returns float32 (B, 2, z, y, x)."""
        B = len(batch)
        ex = (np.array(batch.shape[2:][::-1]) - PATCH) // 2              # extra per side, x y z
        out = np.empty((B, 2, PATCH[2], PATCH[1], PATCH[0]), np.float32)
        for i in range(B):
            o = ex + rng.integers(-np.minimum(ex, JITTER), np.minimum(ex, JITTER) + 1)
            p = batch[i, :, o[2]:o[2] + PATCH[2], o[1]:o[1] + PATCH[1], o[0]:o[0] + PATCH[0]].astype(np.float32) / 255
            if rng.random() < 0.5:
                p = p[:, :, :, ::-1]
            if rng.random() < 0.5:
                p = p[:, :, ::-1, :]
            if rng.random() < 0.5:
                p = p[:, ::-1, :, :]
            p = np.rot90(p, rng.integers(4), axes=(2, 3))
            em = p[0]
            inside = em > 0
            em = np.where(inside, np.clip((em - 0.5) * rng.uniform(0.8, 1.25) + 0.5 + rng.normal(0, 0.05), 0.004, 1), 0)
            out[i, 0], out[i, 1] = em, p[1]
        return out

    @staticmethod
    def _center(patches):
        ex = (np.array(patches.shape[2:][::-1]) - PATCH) // 2
        return patches[:, :, ex[2]:ex[2] + PATCH[2], ex[1]:ex[1] + PATCH[1], ex[0]:ex[0] + PATCH[0]].astype(np.float32) / 255

    def _fit(self, X, Y, K, P, A, epochs, log, progress, cancelled, rng, start=0, total=None, net=None, lr=1e-3):
        import torch
        dev = self.device or best_device()
        net = net or make_net()
        net.to(dev).train()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        pos, neg = np.flatnonzero(P), np.flatnonzero(~P)
        bs = 32
        total = total or epochs
        for ep in range(epochs):
            # balanced epoch: every positive 3x (augmented), as many negatives
            n_pos = int(np.clip(max(len(pos), 1) * 3, 320, 900))  # 640-1800 patches per epoch
            sel = np.r_[np.resize(rng.permutation(pos), n_pos) if len(pos) else [],  # repeats if few positives
                        rng.choice(neg, min(len(neg), n_pos), replace=len(neg) < n_pos)].astype(int)
            rng.shuffle(sel)
            tot = 0.0
            for a in range(0, len(sel), bs):
                ii = sel[a:a + bs]
                xb = torch.from_numpy(self._augment(X[ii], rng)).to(dev)
                yb = torch.from_numpy(Y[ii].astype(np.float32)).to(dev)
                kb = torch.from_numpy(K[ii].astype(np.float32)).to(dev)
                ab = torch.from_numpy(A[ii].astype(np.float32)).to(dev)
                logit = net(xb)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yb, reduction="none")
                loss = (loss * kb).sum()
                # positives of unknown direction: "input or output" -> -log(1 - (1-p_in)(1-p_out))
                log_none = -torch.nn.functional.softplus(logit).sum(1)          # log((1-p_in)(1-p_out))
                l_any = -torch.log(-torch.expm1(log_none).clamp(max=-1e-6))
                loss = (loss + (l_any * ab).sum()) / (kb.sum() + ab.sum()).clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(ii)
            sched.step()
            if progress:
                progress(start + ep + 1, total, f"training: epoch {start + ep + 1}/{total}, loss {tot / max(len(sel), 1):.3f}")
            if cancelled():
                break
        return net

    def predict(self, X, bs=128):
        import torch
        dev = self.device or best_device()
        self.net.to(dev).eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(X), bs):
                xb = torch.from_numpy(np.ascontiguousarray(self._center(X[a:a + bs]))).to(dev)
                out.append(torch.sigmoid(self.net(xb)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2))

    def train(self, epochs=40, log=print, progress=None, cancelled=lambda: False, seed=0, finetune=False):
        """Train with a spatial hold-out (the last 20 % of the synapses along the cell's longest axis) to measure
        how well it finds synapses it has not seen, then go on training on everything. Returns the metrics.
        finetune: start from the model loaded now (e.g. a shared one) instead of from scratch, at a lower learning
        rate, so it keeps what it learnt and adapts to these annotations."""
        import torch
        from .model_library import tuned_name
        torch.manual_seed(seed)
        base = None
        if finetune and self.net is not None:
            base = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            log("synapse learner: starting from the loaded model (fine-tuning)")
        prev_name, prev_shared, own_name = getattr(self, "name", None), getattr(self, "shared_from", None), None
        if base is None:
            # trained from scratch: keeps the name this cell's own network already had, if it was renamed
            own_name = getattr(self, "own_name", None)

        def fresh():
            net = make_net()
            if base is not None:
                net.load_state_dict(base)
            return net
        lr = 3e-4 if base is not None else 1e-3
        rng = np.random.default_rng(seed)
        parts = []
        for d in [self.target] + self.references:
            C, Y, K, P, A = d.examples(rng=rng)
            if not len(C):
                continue
            log(f"synapse learner, {d.name}: {int(P.sum())} synapses"
                + (f" (all {d.fixed_kind}s)" if d.fixed_kind else ("" if d.direction_known else " (direction unknown)"))
                + f", {int((~P).sum())} non-synapse examples")
            ns = getattr(d, "neg_stats", None)
            if ns:
                log(f"   'no synapse' examples: {ns['membrane']} from checked membrane ({ns['checked']} checked surface points, "
                    f"{ns['near_lines']} of them within {NEG_CLEAR_UM:g} µm of a line), {ns['rejected']} from your rejections")
                if int((~P).sum()) < 2 * int(P.sum()):
                    log("   WARNING: fewer than two 'no synapse' examples per synapse: the network will learn to say "
                        "'synapse' almost everywhere. Mark finished parts as checked, or review candidates and reject the wrong ones.")
            X = d.patches(C, extra=JITTER, progress=progress, cancelled=cancelled)
            if cancelled():
                raise RuntimeError("cancelled")
            # spatial hold-out per cell: the last 20 % of its synapses along its longest axis
            um = d.sess.vox_to_um(C)
            hold = np.zeros(len(C), bool)
            if P.sum() >= 15:
                ax = int(np.argmax(np.ptp(um[P], 0)))
                hold = um[:, ax] > np.quantile(um[P, ax], 0.8)
            parts.append((X, Y, K, P, A, hold))
        if not parts or sum(int(p[3].sum()) for p in parts) < 10:
            raise ValueError("fewer than 10 synapses to learn from: annotate more (50+ is better) or add a reference cell")
        X, Y, K, P, A, H = (np.concatenate([p[i] for p in parts]) for i in range(6))
        # kinds the model can tell: those with labelled synapses (a kind never shown stays at chance: ignore it)
        # (at least MIN_KIND examples of each: one stray line drawn the wrong way must not make a second, untrained
        # detector that then claims every spot, so a scan for the real kind finds nothing)
        n_pos_k = [int((K[:, j] & (Y[:, j] > 0)).sum()) for j in range(len(KINDS))]
        n_neg_k = [int((K[:, j] & (Y[:, j] == 0)).sum()) for j in range(len(KINDS))]
        self.kinds_learnt = [k for j, k in enumerate(KINDS) if n_pos_k[j] >= MIN_KIND and n_neg_k[j] >= MIN_KIND] or \
            [KINDS[int(np.argmax(n_pos_k))]]
        for j, k in enumerate(KINDS):
            if 0 < n_pos_k[j] and k not in self.kinds_learnt:
                log(f"synapse learner: only {n_pos_k[j]} {k} line(s) (or no 'no synapse' ground for {k}s): "
                    f"{k}s are not learnt — check them with 'Check my lines one by one'")
        log("synapse learner learns: " + " and ".join(self.kinds_learnt) + (" (and 'synapse here')" if A.any() else ""))
        metrics = {}
        total = epochs + epochs // 2
        if (H & P).sum() >= 3 and (~H & P).sum() >= 8:
            net = self._fit(X[~H], Y[~H], K[~H], P[~H], A[~H], epochs, log, progress, cancelled, rng, total=total,
                            net=fresh(), lr=lr)
            self.net = net
            ph = self.predict(X[H])
            if not np.all(np.isfinite(ph)) or np.ptp(ph) < 1e-4:
                raise RuntimeError("the model did not learn (it gives every spot the same score). "
                                   "Untick 'use the GPU' and train again.")
            metrics = _metrics(ph, Y[H], K[H], P[H], A[H])
            metrics["n_holdout_synapses"] = int((H & P).sum())
            log("synapse learner, on synapses it did not train on: " + _describe(metrics))
            self.net = self._fit(X, Y, K, P, A, epochs // 2, log, progress, cancelled, rng, start=epochs, total=total, net=net,
                                 lr=lr)
        else:
            log("synapse learner: too few synapses for a hold-out test; training on all of them")
            self.net = self._fit(X, Y, K, P, A, epochs, log, progress, cancelled, rng, net=fresh(), lr=lr)
        self.metrics = metrics
        # The result is the person's own network, never the published one: it gets a name of its own.
        target = self.sess.target
        same_cell = (prev_shared is None and getattr(self, "loaded_target", None) == str(target))
        if base is not None and same_cell:
            pass                                    # more training of this cell's own network: same name, same origin
        elif base is not None:
            self.based_on = dict(name=prev_shared.get("name") if prev_shared else prev_name,
                                 version=prev_shared.get("version") if prev_shared else None,
                                 shared=bool(prev_shared))
            self.name = tuned_name(self.based_on["name"] or f"cell {target}", target)
        else:
            self.based_on = None
            self.name = own_name or f"cell {target}"
        self.shared_from = None
        self.loaded_target = str(target)
        self.n_train = (int(P.sum()), int((~P).sum()))
        return metrics

    # ------------------------------------------------------------------ proposing
    def scan(self, kinds=("input", "output"), where="unchecked", threshold=None, spacing_um=0.25, nms_um=0.5,
             progress=None, cancelled=lambda: False, log=print):
        """Score membrane points and return candidates [dict(pos_um, kind, prob, a_vox, b_vox)], best first."""
        if self.net is None:
            raise ValueError("train (or load) a model first")
        if threshold is None:
            threshold = self.suggested_threshold()
        S = self.sess
        surf = S.touch_tree.data
        g = np.floor(surf / spacing_um).astype(np.int64)
        _, first = np.unique(g, axis=0, return_index=True)
        pts = surf[np.sort(first)]
        if where == "unchecked":
            # skip what was checked by eye or by reviewing earlier proposals
            _, vi = S.tree.query(pts)
            ch = np.stack([S.covered(k)[vi] for k in KINDS], 1)
            sel = np.zeros(len(pts), bool)
            for k in kinds:
                sel |= ~ch[:, KINDS.index(k)]
            pts = pts[sel]
        # skip places already annotated or rejected
        avoid = [S.vox_to_um(s["a_vox"]) for s in S.synapses] + [S.vox_to_um(s["b_vox"]) for s in S.synapses] + \
                [p for p, _ in self.rejected]
        skipped = pts[:0]                       # next to a line or a rejection: reviewed already
        if avoid and len(pts):
            from scipy.spatial import cKDTree
            d, _ = cKDTree(np.asarray(avoid)).query(pts)
            # an existing line (or rejection) covers its synapse: stay 1 µm clear of it, the reach within which
            # proposals count as parts of one synapse, so already annotated synapses are not proposed again
            near = d <= max(nms_um, 1.0)
            skipped = pts[near]
            pts = pts[~near]
        log(f"synapse learner: scoring {len(pts):,} membrane points")
        probs = np.zeros((len(pts), 2))
        scored = np.zeros(len(pts), bool)
        chunk = 4000
        # go block by block so the downloads stay local
        vox = S.um_to_vox(pts)
        order = np.lexsort((vox[:, 0] // self.store.B[0], vox[:, 1] // self.store.B[1], vox[:, 2] // self.store.B[2]))
        from concurrent.futures import ThreadPoolExecutor
        size = PATCH
        ahead = ThreadPoolExecutor(1)
        fut = None

        def fetch(jj):        # download the blocks of a chunk (in the background while the previous one is scored)
            c = np.round(vox[jj]).astype(np.int64)
            self.store.prefetch(self.store.blocks_for(c, margin_vox=size // 2 + 1), cancelled=cancelled)

        starts = list(range(0, len(order), chunk))
        if starts:
            fut = ahead.submit(fetch, order[starts[0]:starts[0] + chunk])
        for n, a in enumerate(starts):
            ii = order[a:a + chunk]
            if progress:
                progress(a, len(order), f"scanning the membrane: {a:,}/{len(order):,} points")
            if fut is not None:
                fut.result()
            fut = ahead.submit(fetch, order[starts[n + 1]:starts[n + 1] + chunk]) if n + 1 < len(starts) else None
            X = self.patches(vox[ii], progress=None, cancelled=cancelled, fetch=False)   # the blocks fetched above
            if cancelled():
                break
            have = X[:, 0].reshape(len(X), -1).any(1)        # no EM there: a download that failed or hung
            probs[ii[have]] = self.predict(X[have]) if have.any() else probs[ii[have]]
            scored[ii[have]] = True
        ahead.shutdown(wait=False, cancel_futures=True)
        n_missing = int((~scored).sum()) if not cancelled() else 0
        if n_missing:
            err = getattr(self.store, "last_error", None)
            log(f"synapse learner: {n_missing:,} membrane points not scanned, their EM did not download"
                + (f" ({err})" if err else "") + "; they stay 'not checked': Find synapses again later picks them up")
        # what the model looked at (all of it unless cancelled): becomes 'checked' once its proposals are reviewed
        self.last_scan = dict(pts=np.vstack([skipped, pts[scored]]), kinds=tuple(kinds), threshold=float(threshold))
        # presence = input or output (only the kinds the model learnt); direction = the likelier of those
        names = list(getattr(self, "kinds_learnt", None) or KINDS)
        m = self.metrics or {}
        if len(names) > 1 and any(isinstance(m.get(k), dict) for k in names):
            # a kind the hold-out test never saw (no held-out examples) was learnt from almost nothing: ignore it
            tested = [k for k in names if isinstance(m.get(k), dict)]
            if tested != names:
                log("synapse learner: " + ", ".join(k + "s" for k in names if k not in tested)
                    + " left out of this scan (too few examples to learn them)")
            names = tested
        learnt = [KINDS.index(k) for k in names]
        pl = probs.copy()
        for j in range(2):
            if j not in learnt:
                pl[:, j] = 0.0
        p_any = 1 - (1 - pl[:, 0]) * (1 - pl[:, 1])
        kind = np.where(pl[:, 0] >= pl[:, 1], 0, 1)
        cand = np.flatnonzero((p_any >= threshold) & np.isin(kind, [KINDS.index(k) for k in kinds]))
        cand = cand[np.argsort(-p_any[cand])]
        kept = []
        if len(cand):
            from scipy.spatial import cKDTree
            tree = cKDTree(pts[cand])
            taken = np.zeros(len(cand), bool)
            for n, c in enumerate(cand):                        # non-maximum suppression
                if taken[n]:
                    continue
                kept.append(c)
                taken[tree.query_ball_point(pts[c], nms_um)] = True
        kept = _merge_same_synapse(pts, p_any, kept, threshold, log=log)
        out = []
        for c in kept:
            k = KINDS[kind[c]]
            a_vox, b_vox = self.line_for(pts[c], k)
            pk = pl[c, kind[c]]
            out.append(dict(pos_um=pts[c], kind=k, prob=float(p_any[c]),
                            direction_sure=float(pk / max(pl[c].sum(), 1e-9)), a_vox=a_vox, b_vox=b_vox))
        return out

    def suggested_threshold(self, default=0.5):
        """Certainty at which the model found 90 % of the held-out synapses (or 0.5 without a hold-out test)."""
        m = self.metrics or {}
        if "threshold_90" in m.get("synapse", {}):
            return float(m["synapse"]["threshold_90"])
        ts = [m[k]["threshold_90"] for k in getattr(self, "kinds_learnt", KINDS) if "threshold_90" in m.get(k, {})]
        return float(min(ts)) if ts else float(default)

    def line_for(self, p_um, kind, out_um=0.25, in_um=0.12):
        """A line across the membrane at p, presynaptic side first (so the session reads its direction right)."""
        S = self.sess
        d, i = S.face_tree.query(np.asarray(p_um, float), k=8)
        w = 1 / np.maximum(d, 1e-3)
        n = (S.face_normals[i] * w[:, None]).sum(0)
        n /= max(np.linalg.norm(n), 1e-9)
        outside, inside = p_um + n * out_um, p_um - n * in_um
        a, b = (outside, inside) if kind == "input" else (inside, outside)
        return S.um_to_vox(a), S.um_to_vox(b)

    def refine_line(self, cand, reach_um=0.5):
        """Put the partner end of a proposed line inside the neighbouring cell across the membrane. Returns
        (a_vox, b_vox, partner id), or the simple line (partner None) if the segmentation cannot be read. The other
        likely partners are kept in cand["options"] (P in the review switches to the next one)."""
        src = getattr(self.store, "source", None)
        if src is None or not hasattr(src, "cells"):
            return cand["a_vox"], cand["b_vox"], None
        opts = partner_options(self.sess, src, cand["pos_um"], cand["kind"], reach_um=reach_um)
        cand["options"] = opts
        if not opts:
            return cand["a_vox"], cand["b_vox"], None
        o = opts[0]
        return o["a_vox"], o["b_vox"], o["partner"]

    def check_partners(self, n_per_cell=40, log=print, progress=None, cancelled=lambda: False, seed=0):
        """How often the partner end lands in the right cell, tested on lines already drawn (reference cells and the
        target's own): the new contact-based choice (best guess, and among the first 3) vs the old one."""
        rng = np.random.default_rng(seed)
        jobs = []
        for d in [self.target] + self.references:
            src = getattr(d.store, "source", None)
            if src is None or not hasattr(src, "cells"):
                continue
            syn = [x for x in d.sess.synapses if x["target_end"] in ("A", "B")
                   and np.linalg.norm(x["partner_um"] - x["site_um"]) < 1.5]
            for x in (rng.choice(len(syn), min(n_per_cell, len(syn)), replace=False) if syn else []):
                jobs.append((d, src, syn[int(x)]))
        res = {}
        for n, (d, src, x) in enumerate(jobs):
            if cancelled():
                raise RuntimeError("cancelled")
            if progress:
                progress(n, len(jobs), f"checking the partner ends: {n}/{len(jobs)}")
            S = d.sess
            kind = d.fixed_kind or (x["direction"] if x["direction"] in KINDS else "output")
            _, fi = S.face_tree.query(x["site_um"])
            p = S.face_centers[fi]                              # the line's target end, on the membrane
            vox = np.asarray(S.vox_nm, float)
            half = np.ceil(0.65 * 1000 / vox).astype(int)
            c = np.round(S.um_to_vox(p)).astype(int)
            e = np.round(S.um_to_vox(x["partner_um"])).astype(int)
            lo, hi = np.minimum(c - half, e - 1), np.maximum(c + half + 1, e + 2)
            try:
                roots = src.cells(lo, hi)
            except Exception as ex:
                log(f"partner check: segmentation not readable ({ex})")
                break
            truth = int(roots[tuple(e - lo)])
            if truth == 0 or truth == int(S.target):
                continue
            r = res.setdefault(d.name, dict(n=0, top1=0, top3=0, old=0))
            r["n"] += 1
            opts = partner_options(S, src, p, kind, roots=roots, lo=lo)
            ids = [o["partner"] for o in opts]
            r["top1"] += bool(ids) and ids[0] == truth
            r["top3"] += truth in ids[:3]
            r["old"] += _partner_by_cone(S, roots, lo, p) == truth
        for name, r in res.items():
            k = max(r["n"], 1)
            log(f"partner ends, {name} ({r['n']} lines): right cell {100 * r['top1'] / k:.0f}% "
                f"(among the first 3: {100 * r['top3'] / k:.0f}%) · old way {100 * r['old'] / k:.0f}%")
        return res

    # ------------------------------------------------------------------ files
    def save(self, path):
        import torch
        torch.save({"state": self.net.state_dict(), "patch": PATCH.tolist(), "vox_nm": list(map(float, self.sess.vox_nm)),
                    "band_um": self.store.band_um, "metrics": self.metrics, "n_train": self.n_train,
                    "kinds_learnt": getattr(self, "kinds_learnt", list(KINDS)),
                    "target": str(self.sess.target),
                    "cells": [str(self.sess.target)] + [str(r.sess.target) for r in self.references],
                    "shared": getattr(self, "shared_from", None),
                    "name": getattr(self, "name", None) or f"cell {self.sess.target}",
                    "based_on": getattr(self, "based_on", None)}, path)

    def load(self, path):
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        if list(d.get("patch", PATCH.tolist())) != PATCH.tolist():
            raise ValueError("this model was made for a different patch size")
        net = make_net()
        net.load_state_dict(d["state"])
        self.net = net
        self.metrics = d.get("metrics")
        self.n_train = d.get("n_train")
        self.kinds_learnt = d.get("kinds_learnt", list(KINDS))
        self.shared_from = d.get("shared")          # set only on a network exactly as it was published
        from .model_library import network_name
        self.name = network_name(d)
        self.based_on = d.get("based_on")           # the network it was retrained from, if any
        self.loaded_target = str(d.get("target", ""))   # the cell it was trained on
        return d


def _metrics(pr, Y, K, P, A):
    from sklearn.metrics import average_precision_score, roc_auc_score
    m = {}
    # presence (any direction): positives vs negatives checked for both kinds
    p_any = 1 - (1 - pr[:, 0]) * (1 - pr[:, 1])
    sel = P | K.all(1)
    y, p = P[sel].astype(float), p_any[sel]
    if y.sum() >= 1 and (1 - y).sum() >= 1:
        t90 = float(np.clip(np.quantile(p[y > 0], 0.1), 0.02, 0.98))      # finds 90 % of the held-out synapses
        m["synapse"] = dict(n_syn=int(y.sum()), n_non=int((1 - y).sum()), auc=float(roc_auc_score(y, p)),
                            ap=float(average_precision_score(y, p)), threshold_90=t90,
                            recall_at_t=float((p[y > 0] >= t90).mean()), false_pos_at_t=float((p[y == 0] >= t90).mean()),
                            recall_at_0_5=float((p[y > 0] >= 0.5).mean()), false_pos_at_0_5=float((p[y == 0] >= 0.5).mean()))
    # direction, on held-out synapses of known direction
    dk = P & ~A & K.all(1)          # direction only where both kinds are known
    if dk.sum():
        m["direction_right"] = float((np.argmax(pr[dk], 1) == np.argmax(Y[dk], 1)).mean())
        m["n_direction"] = int(dk.sum())
    for j, k in enumerate(KINDS):
        sel = K[:, j]
        y, p = Y[sel, j], pr[sel, j]
        if y.sum() >= 1 and (1 - y).sum() >= 1:
            tk = float(np.clip(np.quantile(p[y > 0], 0.1), 0.02, 0.98))
            m[k] = dict(n_syn=int(y.sum()), n_non=int((1 - y).sum()), auc=float(roc_auc_score(y, p)),
                        recall_at_t=float((p[y > 0] >= tk).mean()), false_pos_at_t=float((p[y == 0] >= tk).mean()),
                        ap=float(average_precision_score(y, p)),
                        threshold_90=float(np.clip(np.quantile(p[y > 0], 0.1), 0.02, 0.98)),
                        recall_at_0_5=float((p[y > 0] >= 0.5).mean()), false_pos_at_0_5=float((p[y == 0] >= 0.5).mean()))
    return m


def _describe(m):
    parts = []
    if "synapse" in m:
        d = m["synapse"]
        parts.append(f"at certainty ≥ {d['threshold_90']:.2f} it finds {d['recall_at_t']:.0%} of {d['n_syn']} synapses "
                     f"with false alarms on {d['false_pos_at_t']:.1%} of {d['n_non']} non-synapse spots (AUC {d['auc']:.2f})")
    if "direction_right" in m:
        parts.append(f"direction right for {m['direction_right']:.0%} of {m['n_direction']}")
    for k in KINDS:
        if k in m and isinstance(m[k], dict):
            d = m[k]
            parts.append(f"{k}s: found {d['recall_at_0_5']:.0%} of {d['n_syn']}, false alarms on "
                         f"{d['false_pos_at_0_5']:.1%} of {d['n_non']} non-synapse spots (AUC {d['auc']:.2f})")
    return "; ".join(parts) or "not enough held-out examples"


# ---------------------------------------------------------------------------------------------- partner end
def _site_normal(S, p_um):
    d, i = S.face_tree.query(np.asarray(p_um, float), k=8)
    w = 1 / np.maximum(d, 1e-3)
    n = (S.face_normals[i] * w[:, None]).sum(0)
    return n / max(np.linalg.norm(n), 1e-9)


def partner_options(S, src, p_um, kind, reach_um=0.5, max_n=3, roots=None, lo=None):
    """The cells most likely across the membrane at a synapse site, best first, each with a line
    (presynaptic end first). A cell scores by how much of it touches the target close to the site (a Gaussian of
    0.15 µm around it), mostly on the outer side of the membrane; a cell that only appears further out along the
    normal no longer wins over a thin process right at the site."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    vox = np.asarray(S.vox_nm, float)
    p_um = np.asarray(p_um, float)
    n = _site_normal(S, p_um)
    if roots is None:
        half = np.ceil((reach_um + 0.15) * 1000 / vox).astype(int)
        c = np.round(S.um_to_vox(p_um)).astype(int)
        lo, hi = c - half, c + half + 1
        roots = src.cells(lo, hi)
    lo = np.asarray(lo)
    target = np.uint64(int(S.target))
    tids = {target}
    if not (roots == target).any():          # the target was edited since (new root ID): take the cell just inside
        inner = []
        for t in (0.05, 0.1, 0.15):
            j = np.round(S.um_to_vox(p_um - n * t)).astype(int) - lo
            if np.all(j >= 0) and np.all(j < roots.shape) and roots[tuple(j)]:
                inner.append(int(roots[tuple(j)]))
        if inner:
            tids.add(np.uint64(max(set(inner), key=inner.count)))
    T = np.isin(roots, np.array(list(tids), dtype=np.uint64))
    if not T.any():
        return []
    # cells touching the target: within ~45 nm of it
    r = np.ceil(45.0 / vox).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in r], indexing="ij"), -1)
    struct = ((g * vox) ** 2).sum(-1) <= 45.0 ** 2
    shell = binary_dilation(T, structure=struct) & ~T & (roots > 0)
    q = np.argwhere(shell)
    if not len(q):
        return []
    q_um = (q + lo) * vox / 1000.0
    dist = np.linalg.norm(q_um - p_um, axis=1)
    side = (q_um - p_um) @ n
    w = np.exp(-dist ** 2 / (2 * 0.15 ** 2)) * np.where(side > -0.05, 1.0, 0.25) * (dist <= reach_um)
    ids = roots[tuple(q.T)]
    uniq, inv = np.unique(ids, return_inverse=True)
    score = np.bincount(inv, weights=w, minlength=len(uniq))
    order = np.argsort(-score)
    if not len(order) or score[order[0]] <= 0:
        return []
    G = np.stack(np.meshgrid(*[np.arange(lo[k], lo[k] + roots.shape[k]) for k in range(3)], indexing="ij"), -1)
    G_um = G * vox / 1000.0
    D = np.linalg.norm(G_um - p_um, axis=-1)
    target_vox = S.um_to_vox(p_um - n * 0.12)
    out = []
    for k in order[:max_n]:
        if score[k] < 0.15 * score[order[0]]:
            break
        m = roots == uniq[k]
        depth = np.minimum(distance_transform_edt(m, sampling=vox) / 1000.0, 0.15)
        ok = m & (D <= reach_um)
        if not ok.any():
            continue
        best = np.unravel_index(np.argmax(np.where(ok, depth - 0.5 * D, -np.inf)), m.shape)   # ~0.15 µm in, near the site
        pv = G[best].astype(float)
        a, b = (pv, target_vox) if kind == "input" else (target_vox, pv)
        out.append(dict(partner=int(uniq[k]), a_vox=a, b_vox=b, score=float(score[k] / score[order[0]])))
    return out


def _partner_by_cone(S, roots, lo, p_um, reach_um=0.5):
    """The old choice (for comparison): the cell met most often along the membrane's normal up to 0.5 µm."""
    n = _site_normal(S, p_um)
    target = int(S.target)
    votes = {}
    for t in np.linspace(0.06, reach_um, 10):
        for off in ((0, 0, 0), (0.06, 0, 0), (-0.06, 0, 0), (0, 0.06, 0), (0, -0.06, 0)):
            j = np.round(S.um_to_vox(p_um + n * t + np.asarray(off))).astype(int) - lo
            if np.all(j >= 0) and np.all(j < roots.shape):
                r = int(roots[tuple(j)])
                if r and r != target:
                    votes[r] = votes.get(r, 0) + 1
    return max(votes, key=votes.get) if votes else None


def _merge_same_synapse(pts, score, kept, threshold, reach_um=1.0, log=print):
    """One synapse lights up a patch of membrane larger than the 0.5 µm suppression radius (the model sees
    0.77 x 0.77 x 0.48 µm around each point, so the high scores spread over several sections), which gives it
    2-3 candidates. Two candidates closer than reach_um are merged when the scores stay high on the membrane
    between them (no dip); real neighbouring synapses (25 % are within 0.6 µm of another) have a dip between them."""
    if len(kept) < 2:
        return kept
    from scipy.spatial import cKDTree
    kept = sorted(kept, key=lambda c: -score[c])          # best first
    all_tree = cKDTree(pts)
    kp = pts[kept]
    tree = cKDTree(kp)
    gone = np.zeros(len(kept), bool)
    for i in range(len(kept)):
        if gone[i]:
            continue
        for j in tree.query_ball_point(kp[i], reach_um):
            if j <= i or gone[j]:
                continue
            low = min(score[kept[i]], score[kept[j]])
            ok = True
            for t in np.linspace(0.2, 0.8, 4):            # along the way from one to the other
                q = kp[i] + t * (kp[j] - kp[i])
                near = all_tree.query_ball_point(q, 0.2)
                if not near or max(score[near]) < max(0.8 * threshold, 0.6 * low):
                    ok = False                             # a gap or a dip: two synapses
                    break
            if ok:
                gone[j] = True
    if gone.any():
        log(f"synapse learner: {int(gone.sum())} candidates were parts of a synapse already proposed (merged)")
    return [c for c, g in zip(kept, gone) if not g]
