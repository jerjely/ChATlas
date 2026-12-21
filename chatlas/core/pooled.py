"""Several annotated cells together: do they share one partner pattern, or fall into groups?

Each analysed cell is kept as a small record (partner table + synapse table + arbor outline) under
~/ChATlas/partner_results, written whenever Synapse partners analyses a cell.

Statistics work on partner cells, not synapses: all synapses of one partner move together when labels are
shuffled, because the synapses between the same two cells are not independent of each other.
"""
import glob
import os
import pickle
import time

import numpy as np
import pandas as pd

from .config import DATA_DIR

RESULTS_DIR = os.path.join(DATA_DIR, "partner_results")
SKIP_TYPES = ("no partner",)
RARE = "other (rare)"


# ---------------------------------------------------------------------------------------------
# per-cell records
# ---------------------------------------------------------------------------------------------
def slim_result(R, s, source=None, coverage=None):
    """The parts of a Synapse partners result needed to compare cells."""
    vox_nm = np.asarray(s.voxel_nm, float)
    ann_cols = [c for c in ["partner", "direction", "best_type", "class", "syn_depth", "syn_covered", "su", "sv", "sw"] if c in R.ann]
    par_cols = [c for c in ["root_id", "best_type", "class", "source", "n_annotations", "inputs", "outputs", "x", "y", "z"] if c in R.partners]
    lab = R.labels[R.labels.root_id == R.target]
    soma_uv, label = None, ""
    if len(lab):
        r = lab.iloc[0]
        label = next((str(r[c]) for c in ("label", "manual_type", "auto_type") if c in r and pd.notna(r[c])), "")
        if all(c in r and pd.notna(r[c]) for c in ("x", "y", "z")):
            soma_uv = R.frame.to_uvw((np.array([r.x, r.y, r.z], float) * vox_nm / 1000)[None, :])[0][:2]
    tuv = getattr(R, "target_uvw", None)
    arbor = np.empty((0, 2))
    if tuv is not None and len(tuv) and getattr(R, "frame", None) is not None:
        from .spatial import dendrite_points
        tuv = dendrite_points(tuv, R.frame, s)   # field and edge from the arbor, not the axon
    if tuv is not None and len(tuv):
        rng = np.random.default_rng(0)
        arbor = tuv[rng.choice(len(tuv), min(len(tuv), 20000), replace=False), :2]
    mtime = os.path.getmtime(source) if source and os.path.exists(source) else None
    frame = None
    F = getattr(R, "frame", None)
    if F is not None and tuv is not None and len(tuv):
        # the retinal frame, so the volume's edge can later be placed exactly in this cell's plane
        frame = dict(R=np.asarray(F.R, float), origin=np.asarray(F.origin, float), offset=np.asarray(F.offset, float),
                     w=float(np.median(tuv[:, 2])))
    return dict(target=int(R.target), label=label, ann=R.ann[ann_cols].copy(), partners=R.partners[par_cols].copy(),
                soma_uv=soma_uv, arbor_uv=arbor, frame=frame, source=source, source_mtime=mtime, coverage=coverage or {},
                analysed=time.strftime("%Y-%m-%d %H:%M"))


def session_coverage(path):
    """Checked fractions saved in a ChATlas session file ({} if it has none)."""
    import json
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        d = json.JSONDecoder().raw_decode(text[text.index("{"):])[0].get("chatlasSession", {})
    except Exception:
        return {}
    out = {}
    for k in ("input", "output"):
        if f"covered_{k}" in d:
            out[k] = float(d[f"covered_{k}"])
        elif f"fraction_{k}" in d:
            out[k] = float(d[f"fraction_{k}"])
    return out


def result_path(target):
    return os.path.join(RESULTS_DIR, f"target_{int(target)}.pkl")


def save_result(d):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tmp = result_path(d["target"]) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(d, f)
    os.replace(tmp, result_path(d["target"]))
    return result_path(d["target"])


def load_results():
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "target_*.pkl"))):
        try:
            with open(p, "rb") as f:
                out.append(pickle.load(f))
        except Exception:
            pass
    return out


def is_stale(d):
    src = d.get("source")
    return bool(src and os.path.exists(src) and d.get("source_mtime") and os.path.getmtime(src) > d["source_mtime"] + 1)


# ---------------------------------------------------------------------------------------------
# partner-level table
# ---------------------------------------------------------------------------------------------
def partner_rows(cells, direction="output", level="best_type", drop_unknown=True):
    """One row per (cell, partner): its type, number of synapses in the chosen direction, contact position."""
    rows = []
    for d in cells:
        a = d["ann"]
        a = a[a.partner != 0]
        if direction in ("input", "output") and "direction" in a:
            a = a[a.direction == direction]
        if not len(a):
            continue
        col = level if level in a else "best_type"
        agg = dict(n_syn=("partner", "size"), u=("su", "mean"), v=("sv", "mean"),
                   depth=("syn_depth", "median"), kind=(col, "first"))
        if "class" in a:
            agg["cls"] = ("class", "first")
        g = a.groupby("partner").agg(**agg).reset_index()
        if "cls" not in g:
            g["cls"] = ""
        g.insert(0, "cell", d["target"])
        rows.append(g)
    if not rows:
        return pd.DataFrame(columns=["cell", "partner", "n_syn", "u", "v", "depth", "kind", "cls"])
    P = pd.concat(rows, ignore_index=True)
    P["kind"] = P["kind"].fillna("unknown").astype(str)
    P = P[~P.kind.isin(SKIP_TYPES)]
    if drop_unknown:
        P = P[~P.kind.isin(["unknown", "not in tables"])]
    return P.reset_index(drop=True)


def merge_rare(P, unit="synapses", min_total=5):
    """Types with fewer than min_total (synapses or partners, over all cells) are lumped together."""
    w = P.n_syn if unit == "synapses" else pd.Series(1, index=P.index)
    tot = w.groupby(P.kind).sum()
    rare = set(tot[tot < min_total].index)
    P = P.copy()
    P["type"] = np.where(P.kind.isin(rare), RARE, P.kind)
    return P, sorted(rare)


def _codes(P):
    cells = list(pd.unique(P.cell))
    types = list(P.groupby("type").n_syn.sum().sort_values(ascending=False).index)
    ci = P.cell.map({c: i for i, c in enumerate(cells)}).to_numpy()
    ti = P.type.map({t: i for i, t in enumerate(types)}).to_numpy()
    return cells, types, ci, ti


def count_table(P, unit="synapses"):
    cells, types, ci, ti = _codes(P)
    w = P.n_syn.to_numpy(float) if unit == "synapses" else np.ones(len(P))
    M = np.zeros((len(cells), len(types)))
    np.add.at(M, (ci, ti), w)
    return pd.DataFrame(M, index=cells, columns=types)


# ---------------------------------------------------------------------------------------------
# one pattern or several?
# ---------------------------------------------------------------------------------------------
def _table(ci, ti, w, nc, nt):
    M = np.zeros((nc, nt))
    np.add.at(M, (ci, ti), w)
    return M


def _chi_parts(M):
    """Per-column chi-square contributions of a cells x types table."""
    E = M.sum(1, keepdims=True) * M.sum(0, keepdims=True) / max(M.sum(), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(E > 0, (M - E) ** 2 / E, 0.0)
    return Z.sum(0), E


def _hellinger(p, q):
    return float(np.sqrt(0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()))


def _frac(M):
    return M / np.maximum(M.sum(1, keepdims=True), 1e-12)


def heterogeneity(P, unit="synapses", n_perm=1999, seed=0):
    """Do the cells differ in partner composition more than expected if partners were dealt out at random?

    Null: every partner cell (with all its synapses) is assigned to a random target cell, keeping how many
    partners each target has. Statistic: chi-square of the cells x types table (overall and per type)."""
    rng = np.random.default_rng(seed)
    cells, types, ci, ti = _codes(P)
    w = P.n_syn.to_numpy(float) if unit == "synapses" else np.ones(len(P))
    nc, nt = len(cells), len(types)
    M = _table(ci, ti, w, nc, nt)
    parts, E = _chi_parts(M)
    obs, obs_t = parts.sum(), parts
    null, null_t = np.empty(n_perm), np.empty((n_perm, nt))
    for k in range(n_perm):
        pc = rng.permutation(ci)
        q, _ = _chi_parts(_table(pc, ti, w, nc, nt))
        null[k], null_t[k] = q.sum(), q
    p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    p_t = (np.sum(null_t >= obs_t, 0) + 1) / (n_perm + 1)
    F = _frac(M)
    pooled = M.sum(0) / max(M.sum(), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(E > 0, (M - E) / np.sqrt(E), 0.0)
    rows = []
    for j, t in enumerate(types):
        f = F[:, j]
        hi, lo = int(np.argmax(resid[:, j])), int(np.argmin(resid[:, j]))
        rows.append(dict(type=t, pooled_fraction=pooled[j], mean_fraction=f.mean(), min_fraction=f.min(), max_fraction=f.max(),
                         cells_with_type=int((M[:, j] > 0).sum()), of_cells=nc, total=M[:, j].sum(),
                         p_differs=p_t[j], p_differs_bonf=min(1.0, p_t[j] * nt),
                         most_above=cells[hi], most_below=cells[lo]))
    T = pd.DataFrame(rows)
    T["pattern"] = np.where(T.p_differs_bonf < 0.05, "differs between cells",
                   np.where(T.cells_with_type == nc, "shared by all cells", "consistent (not in every cell)"))
    effect = float(np.sqrt(obs / max(M.sum(), 1e-12) / max(min(nc, nt) - 1, 1)))      # Cramér's V (descriptive)
    return dict(cells=cells, types=types, M=M, fractions=F, pooled=pooled, residuals=resid, chi2=obs,
                chi2_null=float(null.mean()), p=p, cramers_v=effect, per_type=T, unit=unit, n_perm=n_perm)


def pairwise(P, unit="synapses", n_perm=999, n_boot=200, seed=0):
    """Distance between every two cells' profiles (Hellinger, 0 = same, 1 = no overlap), tested by shuffling
    partners between the two; plus bootstrap profiles (partners resampled) to show each cell's own noise."""
    rng = np.random.default_rng(seed)
    cells, types, ci, ti = _codes(P)
    w = P.n_syn.to_numpy(float) if unit == "synapses" else np.ones(len(P))
    nc, nt = len(cells), len(types)
    F = _frac(_table(ci, ti, w, nc, nt))
    D = np.zeros((nc, nc))
    Pv = np.ones((nc, nc))
    D0 = np.zeros((nc, nc))
    for a in range(nc):
        for b in range(a + 1, nc):
            m = (ci == a) | (ci == b)
            cc, tt, ww = (ci[m] == b).astype(int), ti[m], w[m]
            obs = _hellinger(F[a], F[b])
            null = np.empty(n_perm)
            for k in range(n_perm):
                pc = rng.permutation(cc)
                G = _frac(_table(pc, tt, ww, 2, nt))
                null[k] = _hellinger(G[0], G[1])
            D[a, b] = D[b, a] = obs
            D0[a, b] = D0[b, a] = null.mean()
            Pv[a, b] = Pv[b, a] = (np.sum(null >= obs) + 1) / (n_perm + 1)
    # Holm correction over the pairs
    iu = np.triu_indices(nc, 1)
    p = Pv[iu]
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (len(p) - r)))
        adj[i] = run
    Ph = np.ones((nc, nc))
    Ph[iu] = adj
    Ph[(iu[1], iu[0])] = adj
    # bootstrap: resample each cell's partners
    boots = []
    for a in range(nc):
        idx = np.flatnonzero(ci == a)
        for _ in range(n_boot):
            j = rng.choice(idx, len(idx), replace=True)
            boots.append((a, _frac(_table(np.zeros(len(j), int), ti[j], w[j], 1, nt))[0]))
    return dict(cells=cells, types=types, F=F, D=D, D_null=D0, p=Pv, p_holm=Ph, boots=boots)


def groups_from_pairs(pw, alpha=0.05):
    """Cells linked when their profiles are NOT distinguishable; the linked sets are candidate subtypes."""
    from scipy.sparse.csgraph import connected_components
    nc = len(pw["cells"])
    link = (pw["p_holm"] >= alpha).astype(int)
    np.fill_diagonal(link, 1)
    n, lab = connected_components(link, directed=False)
    groups = [[pw["cells"][i] for i in np.flatnonzero(lab == g)] for g in range(n)]
    # a group is only clean if no pair inside it differs (linking can chain A~B~C with A≠C)
    clean = [all(pw["p_holm"][pw["cells"].index(x), pw["cells"].index(y)] >= alpha for x in g for y in g if x != y) for g in groups]
    return groups, clean, lab


def embedding(pw):
    """2D PCA of sqrt-profiles (Euclidean distance there = Hellinger x sqrt 2) for cells and bootstrap clouds."""
    X = np.sqrt(np.vstack([pw["F"], np.array([b for _, b in pw["boots"]])]))
    mu = X[:len(pw["F"])].mean(0) if len(pw["F"]) > 1 else X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    Y = (X - mu) @ Vt[:2].T
    if Y.shape[1] < 2:
        Y = np.hstack([Y, np.zeros((len(Y), 2 - Y.shape[1]))])
    var = (S ** 2) / max((S ** 2).sum(), 1e-12)
    return Y[:len(pw["F"])], Y[len(pw["F"]):], np.array([b for b, _ in pw["boots"]]), var[:2], Vt[:2]


# ---------------------------------------------------------------------------------------------
# pooled position on the arbor
# ---------------------------------------------------------------------------------------------
def _circ(theta):
    """Mean direction: strength (0–1) and angle (degrees)."""
    m = np.exp(1j * theta).mean() if len(theta) else 0
    return float(abs(m)), float(np.degrees(np.angle(m)) % 360)


def _axial(theta):
    """Preferred axis (both directions along one line): strength (0–1) and angle (0–180°)."""
    m = np.exp(2j * theta).mean() if len(theta) else 0
    return float(abs(m)), float(np.degrees(np.angle(m)) / 2 % 180)


def pooled_radial(cells, P, n_perm=1999, min_n=4, seed=0, report=None):
    """Per type, pooled over cells: where on the dendritic field are its partners (distance from the soma as a
    fraction of each cell's field radius), and do they sit on one side? Shuffles type labels among the
    partners of each cell separately, so differences between cells do not create a pattern."""
    from scipy.stats import ks_2samp
    rng = np.random.default_rng(seed)
    by = {d["target"]: d for d in cells}
    rows, arb = [], []
    Q = []
    for c, sub in P.groupby("cell"):
        d = by[c]
        o, A = d.get("soma_uv"), d.get("arbor_uv")
        if o is None or A is None or not len(A):
            continue
        r_arb = np.hypot(A[:, 0] - o[0], A[:, 1] - o[1])
        rf = float(np.percentile(r_arb, 95))
        q = sub.copy()
        q["r_rel"] = np.hypot(q.u - o[0], q.v - o[1]) / rf
        q["theta"] = np.arctan2(q.v - o[1], q.u - o[0])
        q["r_field_um"] = rf
        Q.append(q)
        th_arb = np.arctan2(A[:, 1] - o[1], A[:, 0] - o[0])
        k = rng.choice(len(r_arb), min(len(r_arb), 5000), replace=False)
        arb.append(np.c_[r_arb[k] / rf, th_arb[k]])
    if not Q:
        return pd.DataFrame(), pd.DataFrame(), np.empty((0, 2))
    Q = pd.concat(Q, ignore_index=True)
    arb = np.concatenate(arb)                    # columns: distance / field radius, angle (radians)
    groups = [np.flatnonzero(Q.cell.to_numpy() == c) for c in pd.unique(Q.cell)]
    types = Q.type.to_numpy()
    r, th = Q.r_rel.to_numpy(), Q.theta.to_numpy()
    perms = []
    for _ in range(n_perm):
        lab = types.copy()
        for g in groups:
            lab[g] = types[rng.permutation(g)]
        perms.append(lab)
    for t in pd.unique(Q.type):
        m = types == t
        n = int(m.sum())
        if t == RARE or n == 0 or (report is not None and t not in report):
            continue                        # shuffles still use every partner; only the chosen types are reported
        med = float(np.median(r[m]))
        R1, ang = _circ(th[m])
        R2, ax = _axial(th[m])
        row = dict(type=t, partners=n, cells=int(Q[m].cell.nunique()), median_r_rel=med)
        if n >= min_n:
            nm = np.array([np.median(r[lab == t]) for lab in perms])
            nr = np.array([_circ(th[lab == t])[0] for lab in perms])
            na = np.array([_axial(th[lab == t])[0] for lab in perms])
            row.update(p_central=(np.sum(nm <= med) + 1) / (n_perm + 1), p_peripheral=(np.sum(nm >= med) + 1) / (n_perm + 1),
                       p_ks_vs_arbor=float(ks_2samp(r[m], arb[:, 0]).pvalue), direction_deg=ang, direction_strength=R1,
                       p_one_side=(np.sum(nr >= R1) + 1) / (n_perm + 1),
                       axis_deg=ax, axis_strength=R2, p_axis=(np.sum(na >= R2) + 1) / (n_perm + 1))
        rows.append(row)
    S = pd.DataFrame(rows)
    if len(S):
        k = max(1, int(S.get("p_central", pd.Series(dtype=float)).notna().sum()))
        for c in ("p_central", "p_peripheral", "p_ks_vs_arbor", "p_one_side", "p_axis"):
            if c in S:
                S[c + "_bonf"] = (S[c] * k).clip(upper=1)

        def verdict(x):
            out = []
            if x.get("p_central_bonf", 1) < 0.05:
                out.append("more central than other partners")
            elif x.get("p_peripheral_bonf", 1) < 0.05:
                out.append("more peripheral than other partners")
            if x.get("p_one_side_bonf", 1) < 0.05:
                out.append(f"one side ({x.direction_deg:.0f}°)")
            elif x.get("p_axis_bonf", 1) < 0.05:
                out.append(f"along one axis ({x.axis_deg:.0f}°–{(x.axis_deg + 180) % 360:.0f}°)")
            return ", ".join(out) or ("no pooled pattern" if pd.notna(x.get("p_central", np.nan)) else "too few")
        S["verdict"] = S.apply(verdict, axis=1)
        S = S.sort_values("partners", ascending=False).reset_index(drop=True)
    return S, Q, arb


# ---------------------------------------------------------------------------------------------
# shared partners
# ---------------------------------------------------------------------------------------------
def _field(d):
    """Dendritic field outline (convex hull of the arbor in the retinal plane, µm) as a matplotlib Path."""
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    A = d.get("arbor_uv")
    if A is None or len(A) < 3:
        return None
    h = ConvexHull(A)
    return Path(A[h.vertices])


def shared_partners(cells, P, labels=None, voxel_nm=(16, 16, 40), n_sim=20000, seed=0):
    """How many partner cells are contacted by more than one annotated cell?

    Per pair of cells: partners in common, and the fraction of each cell's partners inside the other's dendritic
    field (convex hull) that the other cell contacts too. Chance: for each partner type, the cells of that type
    available in the overlap of the two fields (typed cells from the cell-type tables with their soma there, at
    least as many as were found contacted); each cell contacts its partners of that type at random among them
    (hypergeometric), summed over types and simulated.
    Positions: contacts in each cell's retinal frame (≈ dataset x, y in µm); somata from the tables."""
    rng = np.random.default_rng(seed)
    by = {d["target"]: d for d in cells}
    ids = list(pd.unique(P.cell))
    fields = {c: _field(by[c]) for c in ids}
    pool_xy, pool_t = None, None
    if labels is not None and len(labels):
        L = labels.dropna(subset=["x", "y"])
        typ = L["any_type"] if "any_type" in L else L.get("label")
        pool_xy = np.c_[L.x.to_numpy(float) * voxel_nm[0] / 1000, L.y.to_numpy(float) * voxel_nm[1] / 1000]
        pool_t = typ.astype(str).to_numpy()
        pool_id = L.root_id.astype("int64").to_numpy()
    # convergence over all ticked cells
    conv = P.groupby("partner").agg(type=("type", "first"), n_cells=("cell", "nunique"), syn=("n_syn", "sum")).reset_index()
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            Fa, Fb = fields[a], fields[b]
            Pa, Pb = P[P.cell == a], P[P.cell == b]
            shared = set(Pa.partner) & set(Pb.partner)
            row = dict(cell_a=a, cell_b=b, partners_a=len(Pa), partners_b=len(Pb), shared=len(shared),
                       syn_a_on_shared=int(Pa[Pa.partner.isin(shared)].n_syn.sum()),
                       syn_b_on_shared=int(Pb[Pb.partner.isin(shared)].n_syn.sum()))
            if Fa is not None and Fb is not None:
                ina = Pa[Fb.contains_points(Pa[["u", "v"]].to_numpy())]          # a's partners inside b's field
                inb = Pb[Fa.contains_points(Pb[["u", "v"]].to_numpy())]
                row.update(a_in_overlap=len(ina), b_in_overlap=len(inb),
                           frac_a_shared=len(shared & set(ina.partner)) / max(len(ina), 1),
                           frac_b_shared=len(shared & set(inb.partner)) / max(len(inb), 1))
                # chance, per type
                sims = np.zeros(n_sim)
                exp = 0.0
                obs_in = 0
                for t in sorted(set(ina.type) | set(inb.type)):
                    if t == RARE:
                        continue
                    sa, sb = set(ina[ina.type == t].partner), set(inb[inb.type == t].partner)
                    na, nb = len(sa), len(sb)
                    obs_in += len(sa & sb)
                    pool = len(sa | sb)
                    if pool_xy is not None:
                        m = (pool_t == t) & Fa.contains_points(pool_xy) & Fb.contains_points(pool_xy)
                        pool = max(pool, len(set(pool_id[m]) | sa | sb))
                    if na and nb and pool:
                        sims += rng.hypergeometric(nb, max(pool - nb, 0), min(na, pool), size=n_sim)
                        exp += na * nb / pool
                row.update(shared_in_overlap=obs_in, expected=exp,
                           p_more=(np.sum(sims >= obs_in) + 1) / (n_sim + 1),
                           p_less=(np.sum(sims <= obs_in) + 1) / (n_sim + 1))
            pairs.append(row)
    pairs = pd.DataFrame(pairs)
    # per type: of the partners in an overlap of two or more fields, how many are shared?
    first = P.drop_duplicates("partner").set_index("partner")
    xy = first.loc[conv.partner, ["u", "v"]].to_numpy()
    conv["fields_here"] = sum(fields[c].contains_points(xy).astype(int) for c in ids if fields[c] is not None) \
        if any(f is not None for f in fields.values()) else 0
    rows = []
    for t, g in conv.groupby("type"):
        ov = g[g.fields_here >= 2]
        rows.append(dict(type=t, partners=len(g), shared_by_2plus=int((g.n_cells >= 2).sum()),
                         frac_shared=float((g.n_cells >= 2).mean()), partners_in_overlap=len(ov),
                         frac_shared_in_overlap=float((ov.n_cells >= 2).mean()) if len(ov) else np.nan,
                         max_cells=int(g.n_cells.max())))
    by_type = pd.DataFrame(rows).sort_values("partners", ascending=False).reset_index(drop=True)
    return dict(pairs=pairs, by_type=by_type, convergence=conv, cells=ids)
