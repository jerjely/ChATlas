"""Spatial pattern of synaptic partners in the retinal plane (ChAT frame u, v in µm).

For each partner type two questions are tested, each against a null model that keeps the
geometry of the target cell, so the answer is not driven by where the dendrites happen to run:

1. Contacts on the target: one point per partner cell (the centroid of its synapses on the
   target). Are the contacts of type T closer together (clustered) or further apart (more even)
   than contacts of randomly chosen partners? Null = random labelling: the type labels are
   shuffled among all partners, so the contact positions themselves never move.
   One point per partner is used because one partner cell usually makes several synapses at
   the same spot, which would look like clustering on its own.

2. Partner somata within the mosaic: does the cell contact an evenly spread subset of the
   type-T mosaic under its arbor, or a clump of it? Null = the same number of cells drawn from
   all type-T cells in the field, with probability proportional to how much target arbor
   passes within `weight_radius_um` of each cell (a uniform draw is reported too).

Statistic for both: mean nearest-neighbour distance (NN). The p-values are one-sided Monte Carlo
p-values for "clustered" (NN smaller than the null) and "more even" (NN larger).
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def dendrite_points(target_uvw, frame, s=None, min_keep=200, reach_um=10.0):
    """The target's arbor without its axon (and soma).

    A ganglion cell's axon makes no synapses; counting it would stretch the 'field' along the axon and add every
    mosaic cell under it as 'not contacted'. The core of the arbor is every point inside the IPL proper
    (`arbor_range`) where the ChAT surfaces are fitted; points outside the fitted area are kept only within
    `reach_um` (in the retinal plane) of that core. Outside the fit the depth is extrapolated and unreliable,
    and the axon runs far out there (it would pass a depth test by chance). Falls back to the depth alone, then
    to all points, if too little remains."""
    P = np.asarray(target_uvw, float)
    if frame is None or len(P) == 0:
        return P
    try:
        d, cov = frame.depth(P)
    except Exception:
        return P
    lo, hi = getattr(s, "arbor_range", (-0.95, 1.95)) if s is not None else (-0.95, 1.95)
    inside = np.isfinite(d) & (d >= lo) & (d <= hi)
    core = inside & np.asarray(cov, bool)
    if core.sum() >= min_keep:
        dist, _ = cKDTree(P[core, :2]).query(P[:, :2], distance_upper_bound=reach_um)
        keep = core | (~np.asarray(cov, bool) & np.isfinite(dist))
        return P[keep]
    return P[inside] if inside.sum() >= min_keep else P


def _mean_nn(uv):
    if len(uv) < 2:
        return np.nan
    d, _ = cKDTree(uv).query(uv, k=2)
    return float(d[:, 1].mean())


def _nnri(uv):
    if len(uv) < 3:
        return np.nan
    d, _ = cKDTree(uv).query(uv, k=2)
    nn = d[:, 1]
    return float(nn.mean() / nn.std()) if nn.std() > 0 else np.nan


def _verdict(p_clu, p_even, alpha=0.05):
    if np.isnan(p_clu):
        return "too few cells"
    if p_clu < alpha:
        return "clustered"
    if p_even < alpha:
        return "more even than random"
    return "consistent with random"


def _mc(obs, null):
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    if np.isnan(obs) or len(null) == 0:
        return np.nan, np.nan, np.nan
    n = len(null)
    return float(null.mean()), (np.sum(null <= obs) + 1) / (n + 1), (np.sum(null >= obs) + 1) / (n + 1)


def l_function(uv, radii, area):
    """Besag's L(r) - r without edge correction (fine for random-labelling comparisons on fixed points)."""
    n = len(uv)
    if n < 2:
        return np.full(len(radii), np.nan)
    d = np.sqrt(((uv[:, None, :] - uv[None, :, :]) ** 2).sum(-1))[np.triu_indices(n, 1)]
    cnt = np.searchsorted(np.sort(d), radii, side="right") * 2
    K = area * cnt / (n * (n - 1))
    return np.sqrt(K / np.pi) - radii


def _hull_area(uv):
    from scipy.spatial import ConvexHull
    try:
        return float(ConvexHull(uv).volume)
    except Exception:
        return float(np.ptp(uv[:, 0]) * np.ptp(uv[:, 1]) or 1.0)


def partner_contacts(R, vox_nm):
    """One row per partner: contact on the target (centroid of its synapses, ChAT-frame µm), type, soma u/v."""
    vox_nm = np.asarray(vox_nm, float)
    a = R.ann[R.ann.partner != 0]
    contacts = (a.groupby("partner").agg(u=("su", "mean"), v=("sv", "mean"), n_syn=("su", "size"))
                .reset_index().rename(columns={"partner": "root_id"}))
    P = R.partners[["root_id", "best_type", "x", "y", "z"]]
    contacts = contacts.merge(P, on="root_id", how="left")
    contacts["best_type"] = contacts["best_type"].fillna("unknown")
    has = contacts.x.notna()
    contacts["soma_u"], contacts["soma_v"] = np.nan, np.nan
    if has.any():
        s_uvw = R.frame.to_uvw(contacts.loc[has, ["x", "y", "z"]].to_numpy(float) * vox_nm / 1000)
        contacts.loc[has, "soma_u"], contacts.loc[has, "soma_v"] = s_uvw[:, 0], s_uvw[:, 1]
    return contacts


def analyse(R, target_uv, vox_nm, types=None, n_perm=999, weight_radius_um=10.0, field_margin_um=10.0,
            min_n=3, source="manual+machine", seed=0):
    """Returns (summary DataFrame, details dict for plotting)."""
    rng = np.random.default_rng(seed)
    vox_nm = np.asarray(vox_nm, float)
    contacts = partner_contacts(R, vox_nm)

    C_all = contacts[["u", "v"]].to_numpy(float)
    area_all = _hull_area(C_all) if len(C_all) >= 3 else 1.0
    radii = np.linspace(0, max(5.0, min(60.0, np.ptp(C_all[:, 0]) / 3 if len(C_all) else 60.0)), 41)

    target_uv = np.asarray(target_uv, float)
    if len(target_uv) > 40000:
        target_uv = target_uv[rng.choice(len(target_uv), 40000, replace=False)]
    arbor_tree = cKDTree(target_uv) if len(target_uv) else None

    lab = R.labels
    col = "label" if source == "manual" else "any_type"
    types = types if types is not None else list(contacts.best_type.value_counts().index)
    rows, details = [], {}
    for t in types:
        if t in ("unknown", "no partner"):
            continue
        sel = contacts[contacts.best_type == t]
        n = len(sel)
        row = {"type": t, "partners": n, "synapses": int(sel.n_syn.sum())}
        det = {"contacts": sel}
        # 1. contacts: random labelling among all partners
        obs = _mean_nn(sel[["u", "v"]].to_numpy(float))
        if n >= min_n and len(C_all) > n:
            null = [_mean_nn(C_all[rng.choice(len(C_all), n, replace=False)]) for _ in range(n_perm)]
            m0, p_c, p_e = _mc(obs, null)
            Lobs = l_function(sel[["u", "v"]].to_numpy(float), radii, area_all)
            Lnull = np.array([l_function(C_all[rng.choice(len(C_all), n, replace=False)], radii, area_all)
                              for _ in range(min(n_perm, 199))])
            det["L"] = (radii, Lobs, np.nanpercentile(Lnull, 2.5, axis=0), np.nanpercentile(Lnull, 97.5, axis=0))
        else:
            m0, p_c, p_e = np.nan, np.nan, np.nan
        row.update(contact_nn_um=obs, contact_nn_null_um=m0, contact_p_clustered=p_c, contact_p_even=p_e,
                   contacts=_verdict(p_c, p_e))

        # 2. somata within the type's mosaic under the arbor
        mos = lab[lab[col] == t].dropna(subset=["x", "y", "z"])
        cand = pd.DataFrame(columns=["root_id", "u", "v", "w"])
        if len(mos) and arbor_tree is not None:
            m_uvw = R.frame.to_uvw(mos[["x", "y", "z"]].to_numpy(float) * vox_nm / 1000)
            d_arbor, _ = arbor_tree.query(m_uvw[:, :2])
            cand = pd.DataFrame({"root_id": mos.root_id.to_numpy(), "u": m_uvw[:, 0], "v": m_uvw[:, 1], "d": d_arbor})
            cand = cand[cand.d <= field_margin_um].copy()
            cand["w"] = [len(x) for x in arbor_tree.query_ball_point(cand[["u", "v"]].to_numpy(float), weight_radius_um)] if len(cand) else []
        ps = sel.dropna(subset=["soma_u"])
        # make sure every contacted cell with a soma is among the candidates
        extra = ps[~ps.root_id.isin(cand.root_id)]
        if len(extra):
            w = [len(x) for x in arbor_tree.query_ball_point(extra[["soma_u", "soma_v"]].to_numpy(float), weight_radius_um)] \
                if arbor_tree is not None else [1] * len(extra)
            cand = pd.concat([cand, pd.DataFrame({"root_id": extra.root_id.to_numpy(), "u": extra.soma_u.to_numpy(),
                                                  "v": extra.soma_v.to_numpy(), "w": w})], ignore_index=True)
        cand["contacted"] = cand.root_id.isin(ps.root_id)
        det["mosaic"] = cand
        k = len(ps)
        row.update(somata=k, mosaic_cells_in_field=len(cand),
                   fraction_contacted=k / len(cand) if len(cand) else np.nan,
                   soma_nnri_partners=_nnri(ps[["soma_u", "soma_v"]].to_numpy(float)),
                   soma_nnri_mosaic=_nnri(cand[["u", "v"]].to_numpy(float)))
        obs_s = _mean_nn(ps[["soma_u", "soma_v"]].to_numpy(float))
        if k >= min_n and len(cand) > k:
            U = cand[["u", "v"]].to_numpy(float)
            wts = cand.w.to_numpy(float) + 1e-9
            wts = wts / wts.sum()
            n_pos = int((wts > 1e-6).sum())
            null_w = [_mean_nn(U[rng.choice(len(U), k, replace=False, p=wts)]) for _ in range(n_perm)] if n_pos >= k else []
            null_u = [_mean_nn(U[rng.choice(len(U), k, replace=False)]) for _ in range(n_perm)]
            mw, pcw, pew = _mc(obs_s, null_w)
            mu, pcu, peu = _mc(obs_s, null_u)
        else:
            mw = pcw = pew = mu = pcu = peu = np.nan
        row.update(soma_nn_um=obs_s, soma_nn_null_um=mw, soma_p_clustered=pcw, soma_p_even=pew,
                   somata_in_mosaic=_verdict(pcw, pew),
                   soma_nn_null_uniform_um=mu, soma_p_clustered_uniform=pcu, soma_p_even_uniform=peu)
        rows.append(row)
        details[t] = det
    summary = pd.DataFrame(rows)
    if len(summary):
        m = summary.contact_p_clustered.notna().sum() or 1
        for c in ("contact_p_clustered", "contact_p_even", "soma_p_clustered", "soma_p_even"):
            summary[c + "_bonf"] = (summary[c] * m).clip(upper=1)
    return summary, details, contacts


# ---------------------------------------------------------------------------------------------
# centre vs periphery, and direction / orientation, relative to an origin (the target's soma)
# ---------------------------------------------------------------------------------------------
def _circ(theta, k=1):
    """Vector strength and mean angle (degrees) of k·theta (k=1: one direction, k=2: an axis)."""
    z = np.exp(1j * k * np.asarray(theta, float))
    m = z.mean() if len(z) else np.nan
    return float(abs(m)), float((np.degrees(np.angle(m)) / k) % (360 / k))


def radial_orientation(contacts, origin_uv, arbor_uv, types, n_perm=999, min_n=3, seed=0):
    """Per type: does it prefer the centre or the periphery, and one direction or one axis?

    One point per partner (its contact on the target). Two references for each question:
      * other partners: random labelling of the types among all partners (permutation test);
      * the target arbor: where the dendrite membrane is (KS test for distance; random arbor
        points for direction), so a type is not called 'peripheral' only because most dendrite
        is far from the soma, or 'oriented' only because the arbor itself is lopsided.
    Angles: 0° = +x, 90° = +y of the dataset (as in Neuroglancer coordinates).
    """
    from scipy.stats import ks_2samp, mannwhitneyu
    rng = np.random.default_rng(seed)
    o = np.asarray(origin_uv, float)[:2]
    C = contacts.copy()
    du, dv = C.u - o[0], C.v - o[1]
    C["r_um"] = np.hypot(du, dv)
    C["angle_deg"] = np.degrees(np.arctan2(dv, du)) % 360
    T = np.asarray(arbor_uv, float)[:, :2]
    if len(T) > 40000:
        T = T[rng.choice(len(T), 40000, replace=False)]
    r_arb = np.hypot(T[:, 0] - o[0], T[:, 1] - o[1])
    th_arb = np.arctan2(T[:, 1] - o[1], T[:, 0] - o[0])
    r_field = float(np.percentile(r_arb, 95)) if len(r_arb) else float(C.r_um.max())
    C["r_rel"] = C.r_um / r_field
    keep = ~C.best_type.isin(["unknown", "no partner"])
    allr = C.r_um.to_numpy(float)
    allth = np.radians(C.angle_deg.to_numpy(float))
    rows = []
    for t in types:
        m = (C.best_type == t).to_numpy()
        n = int(m.sum())
        if t in ("unknown", "no partner") or n == 0:
            continue
        r, th = allr[m], allth[m]
        row = {"type": t, "partners": n, "median_r_um": float(np.median(r)), "median_r_rel": float(np.median(r) / r_field)}
        R1, a1 = _circ(th, 1)
        R2, a2 = _circ(th, 2)
        row.update(direction_deg=a1, direction_strength=R1, axis_deg=a2, axis_strength=R2)
        if n >= min_n and len(r_arb):
            # against the target's own arbor: possible even when this is the only partner type
            ks = ks_2samp(r, r_arb)
            ia = [rng.choice(len(th_arb), n, replace=n > len(th_arb)) for _ in range(n_perm)]
            row.update(p_ks_vs_arbor=float(ks.pvalue), arbor_median_r_um=float(np.median(r_arb)),
                       p_direction_vs_arbor=(np.sum(np.array([_circ(th_arb[i], 1)[0] for i in ia]) >= R1) + 1) / (n_perm + 1),
                       p_axis_vs_arbor=(np.sum(np.array([_circ(th_arb[i], 2)[0] for i in ia]) >= R2) + 1) / (n_perm + 1))
        if n >= min_n and len(allr) > n:
            # against the other partners (random labelling): needs partners of other types
            idx = [rng.choice(len(allr), n, replace=False) for _ in range(n_perm)]
            med0 = np.array([np.median(allr[i]) for i in idx])
            _, p_c, p_p = _mc(np.median(r), med0)
            rest = allr[~m]
            p_mw = float(mannwhitneyu(r, rest).pvalue) if len(rest) >= 3 else np.nan
            R1_0 = np.array([_circ(allth[i], 1)[0] for i in idx])
            R2_0 = np.array([_circ(allth[i], 2)[0] for i in idx])
            row.update(p_centre_vs_partners=p_c, p_periphery_vs_partners=p_p, p_mannwhitney_vs_partners=p_mw,
                       p_direction_vs_partners=(np.sum(R1_0 >= R1) + 1) / (n_perm + 1),
                       p_axis_vs_partners=(np.sum(R2_0 >= R2) + 1) / (n_perm + 1))
        rows.append(row)
    # all partners together, against the arbor only (does the cell get its input in one place?)
    if len(allr) >= min_n and len(r_arb):
        R1, a1 = _circ(allth, 1); R2, a2 = _circ(allth, 2)
        ia = [rng.choice(len(th_arb), len(allth), replace=len(allth) > len(th_arb)) for _ in range(n_perm)]
        rows.insert(0, {"type": "all partners", "partners": len(allr), "median_r_um": float(np.median(allr)),
                        "median_r_rel": float(np.median(allr) / r_field), "direction_deg": a1, "direction_strength": R1,
                        "axis_deg": a2, "axis_strength": R2, "p_ks_vs_arbor": float(ks_2samp(allr, r_arb).pvalue),
                        "arbor_median_r_um": float(np.median(r_arb)),
                        "p_direction_vs_arbor": (np.sum(np.array([_circ(th_arb[i], 1)[0] for i in ia]) >= R1) + 1) / (n_perm + 1),
                        "p_axis_vs_arbor": (np.sum(np.array([_circ(th_arb[i], 2)[0] for i in ia]) >= R2) + 1) / (n_perm + 1)})
    S = pd.DataFrame(rows)
    pcols = [c for c in S if c.startswith("p_")]
    k = int((S.type != "all partners").sum()) if len(S) else 1
    for c in pcols:
        S[c + "_bonf"] = (S[c] * max(k, 1)).clip(upper=1)
    g = lambda r, c: r.get(c, np.nan) if c in r else np.nan

    def rad(r):
        if r.type != "all partners" and not np.isnan(g(r, "p_centre_vs_partners_bonf")):
            if r.p_centre_vs_partners_bonf < 0.05:
                return "more central than other partners"
            if r.p_periphery_vs_partners_bonf < 0.05:
                return "more peripheral than other partners"
            return "no difference"
        p = g(r, "p_ks_vs_arbor") if r.type == "all partners" else g(r, "p_ks_vs_arbor_bonf")
        if np.isnan(p):
            return "too few cells"
        if p >= 0.05:
            return "follows the arbor"
        return ("more central" if r.median_r_um < r.arbor_median_r_um else "more peripheral") + " than the arbor"

    def ori(r):
        sfx = "" if r.type == "all partners" else "_bonf"
        pda, paa = g(r, "p_direction_vs_arbor" + sfx), g(r, "p_axis_vs_arbor" + sfx)
        if np.isnan(pda):
            return "too few cells"
        pdp, pap = g(r, "p_direction_vs_partners_bonf"), g(r, "p_axis_vs_partners_bonf")
        both = r.type != "all partners" and not np.isnan(pdp)
        out = []
        if pda < 0.05 and (not both or pdp < 0.05):
            out.append(f"direction {r.direction_deg:.0f}°")
        if paa < 0.05 and (not both or pap < 0.05):
            out.append(f"axis {r.axis_deg:.0f}°/{(r.axis_deg + 180) % 360:.0f}°")
        if not out:
            return "no preference" if both else "follows the arbor"
        return ", ".join(out) + ("" if both or r.type == "all partners" else " (vs arbor)")

    if len(S):
        S["centre_periphery"] = S.apply(rad, axis=1)
        S["orientation"] = S.apply(ori, axis=1)
    else:
        S["centre_periphery"] = []; S["orientation"] = []
    # pairwise differences in distance from the soma (Mann–Whitney, Bonferroni over pairs)
    tt = [t for t in types if (C.best_type == t).sum() >= min_n and t not in ("unknown", "no partner")]
    pw = pd.DataFrame(np.nan, index=tt, columns=tt)
    npairs = max(len(tt) * (len(tt) - 1) // 2, 1)
    for i, a in enumerate(tt):
        for b in tt[i + 1:]:
            p = mannwhitneyu(C.r_um[C.best_type == a], C.r_um[C.best_type == b]).pvalue
            pw.loc[a, b] = pw.loc[b, a] = min(1.0, p * npairs)
    return S, C[keep], dict(r_arbor=r_arb, th_arbor=th_arb, r_field=r_field, pairwise_bonf=pw)


# ---------------------------------------------------------------------------------------------
# two types: mixed (alternating / together at every input site) or segregated (patches)?
# ---------------------------------------------------------------------------------------------
def _sites(uv, radius):
    """Input sites = groups of contacts linked by gaps <= radius (single linkage)."""
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    n = len(uv)
    pairs = cKDTree(uv).query_pairs(radius, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    return connected_components(g, directed=False)[1]


def two_type_mixing(contacts, type_a, type_b, n_perm=999, radii=(2, 3, 5, 7.5, 10, 15, 20), site_radius=5.0, seed=0):
    """Random-labelling tests on the contacts of two types (positions fixed, A/B labels shuffled).

    * same-type nearest neighbour: fraction of contacts whose nearest A-or-B neighbour is the same type.
      High = segregated into patches, low = intermixed / alternating.
    * A→B and B→A distance: mean distance from each contact to the nearest contact of the other type.
      Small = the other type is always close by (co-localised).
    * mixed input sites: contacts linked by gaps <= r form a site; fraction of multi-contact sites that
      contain both types, for a range of r (the main r is `site_radius`).
    * cross-type L function L_AB(r) − r, with a random-labelling envelope.
    """
    rng = np.random.default_rng(seed)
    C = contacts[contacts.best_type.isin([type_a, type_b])].reset_index(drop=True)
    uv = C[["u", "v"]].to_numpy(float)
    lab = (C.best_type == type_a).to_numpy()
    nA, nB = int(lab.sum()), int((~lab).sum())
    out = dict(type_a=type_a, type_b=type_b, n_a=nA, n_b=nB, contacts=C)
    if nA < 3 or nB < 3:
        out["verdict"] = "too few cells (need ≥ 3 of each type)"
        return out
    tree = cKDTree(uv)
    _, nn = tree.query(uv, k=2)
    nn = nn[:, 1]
    D = np.sqrt(((uv[:, None, :] - uv[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    site_ids = {r: _sites(uv, r) for r in radii}
    area = _hull_area(uv)
    lr = np.linspace(0, max(5.0, min(40.0, np.ptp(uv[:, 0]) / 4)), 41)

    def stats(L):
        same = float(np.mean(L == L[nn]))
        dab = float(D[np.ix_(L, ~L)].min(axis=1).mean())
        dba = float(D[np.ix_(~L, L)].min(axis=1).mean())
        mixed = []
        for r in radii:
            sid = site_ids[r]
            df = pd.DataFrame({"s": sid, "a": L})
            g = df.groupby("s").a.agg(["size", "sum"])
            g = g[g["size"] >= 2]
            mixed.append(float(((g["sum"] > 0) & (g["sum"] < g["size"])).mean()) if len(g) else np.nan)
        dab_all = D[np.ix_(L, ~L)].ravel()
        cnt = np.searchsorted(np.sort(dab_all), lr, side="right")
        Lab = np.sqrt(area * cnt / (L.sum() * (~L).sum()) / np.pi) - lr
        return same, dab, dba, np.array(mixed), Lab

    import warnings
    o_same, o_dab, o_dba, o_mixed, o_L = stats(lab)
    nulls = [stats(rng.permutation(lab)) for _ in range(n_perm)]
    warnings.filterwarnings("ignore", "Mean of empty slice")
    warnings.filterwarnings("ignore", "All-NaN slice")
    n_same = np.array([x[0] for x in nulls]); n_dab = np.array([x[1] for x in nulls]); n_dba = np.array([x[2] for x in nulls])
    n_mixed = np.array([x[3] for x in nulls]); n_L = np.array([x[4] for x in nulls])
    pv = lambda obs, null, lower: (np.sum(null <= obs if lower else null >= obs) + 1) / (len(null) + 1)
    ri = list(radii).index(site_radius) if site_radius in radii else int(np.argmin(abs(np.array(radii) - site_radius)))
    sid = site_ids[radii[ri]]
    g = pd.DataFrame({"s": sid, "a": lab}).groupby("s").a.agg(["size", "sum"])
    multi = g[g["size"] >= 2]
    out.update(
        same_nn=o_same, same_nn_null=float(n_same.mean()),
        p_segregated=pv(o_same, n_same, False), p_intermixed=pv(o_same, n_same, True),
        dist_a_to_b_um=o_dab, dist_a_to_b_null_um=float(n_dab.mean()),
        p_a_near_b=pv(o_dab, n_dab, True), p_a_far_from_b=pv(o_dab, n_dab, False),
        dist_b_to_a_um=o_dba, dist_b_to_a_null_um=float(n_dba.mean()),
        p_b_near_a=pv(o_dba, n_dba, True), p_b_far_from_a=pv(o_dba, n_dba, False),
        radii=np.array(radii, float), mixed_frac=o_mixed,
        mixed_lo=np.nanpercentile(n_mixed, 2.5, axis=0), mixed_hi=np.nanpercentile(n_mixed, 97.5, axis=0),
        mixed_null=np.nanmean(n_mixed, axis=0),
        p_more_mixed=np.array([pv(o_mixed[i], n_mixed[:, i], False) for i in range(len(radii))]),
        p_less_mixed=np.array([pv(o_mixed[i], n_mixed[:, i], True) for i in range(len(radii))]),
        site_radius=float(radii[ri]), site_ids=sid, n_sites=int(len(multi)),
        n_sites_mixed=int(((multi["sum"] > 0) & (multi["sum"] < multi["size"])).sum()),
        n_single_contacts=int((g["size"] == 1).sum()),
        L_r=lr, L_obs=o_L, L_lo=np.nanpercentile(n_L, 2.5, axis=0), L_hi=np.nanpercentile(n_L, 97.5, axis=0),
        same_null_dist=n_same)
    if out["p_intermixed"] < 0.05 and (out["p_a_near_b"] < 0.05 or out["p_b_near_a"] < 0.05):
        v = "intermixed: neighbours tend to be the other type"
    elif out["p_segregated"] < 0.05:
        v = "segregated: neighbours tend to be the same type (patches)"
    elif out["p_a_near_b"] < 0.05 or out["p_b_near_a"] < 0.05:
        v = "co-localised: the other type is closer than chance"
    else:
        v = "independent: no more mixed or segregated than random labelling"
    out["verdict"] = v
    return out
