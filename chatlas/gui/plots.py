"""Matplotlib figures used by the dialogs."""
import numpy as np

from .colors import STORE
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.patches import Polygon


def _c(col):
    return col


def depth_figure(R, colors, types, s, edges_centres):
    edges, centres = edges_centres
    fig = Figure(figsize=(13, 6), layout="constrained")
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    tf = R.target_features
    if tf:
        prof = np.array([tf[k] for k in tf if k.startswith("p") and k[1] in "+-"])
        ax1.fill_betweenx(centres, 0, prof / s.bin, color=STORE.get("target"), alpha=0.4, step="mid", label="target cell membrane")
    a = R.ann[(R.ann.partner != 0) & R.ann.syn_covered]
    h, _ = np.histogram(a.syn_depth, bins=edges)
    ax1.plot(h / max(h.sum(), 1) / s.bin, centres, color="k", lw=2, drawstyle="steps-mid", label=f"annotations (n={len(a)})")
    for y in (0, 1):
        ax1.axhline(y, color="k", ls="--", lw=0.8)
    ax1.set_ylim(s.ipl_range[1], s.ipl_range[0])
    ax1.set_xlabel("density"); ax1.set_ylabel("ChAT depth (0 = OFF band, 1 = ON band)")
    ax1.set_title("Target stratification and annotation depth"); ax1.legend()
    rng = np.random.default_rng(0)
    for i, t in enumerate(types):
        d = a[a.best_type == t].syn_depth
        ax2.scatter(rng.normal(i, 0.08, len(d)), d, s=12, color=colors.get(t, "grey"))
    ax2.set_xticks(range(len(types))); ax2.set_xticklabels(types, rotation=60, ha="right", fontsize=8)
    for y in (0, 1):
        ax2.axhline(y, color="k", ls="--", lw=0.8)
    ax2.invert_yaxis(); ax2.set_ylabel("annotation ChAT depth"); ax2.set_title("Annotation depth by partner type")
    return fig


def distance_figure(A, colors, types, min_n=3, col="dist3d_um", label="3D distance from origin (µm)"):
    a = A[(A.partner != 0) & A.best_type.isin(types)].dropna(subset=[col])
    order = [t for t in a.groupby("best_type")[col].median().sort_values().index if (a.best_type == t).sum() >= min_n]
    fig = Figure(figsize=(16, 11), layout="constrained")
    rng = np.random.default_rng(0)
    ax = fig.add_subplot(2, 2, 1)
    for i, t in enumerate(order):
        d = a[a.best_type == t][col]
        ax.boxplot(d, positions=[i], widths=0.6, showfliers=False, medianprops=dict(color="k"))
        ax.scatter(rng.normal(i, 0.08, len(d)), d, s=12, color=colors.get(t, "grey"), zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{t}\n(n={(a.best_type == t).sum()})" for t in order], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(label); ax.set_title("Distance per partner type")
    ax = fig.add_subplot(2, 2, 2)
    for t in order:
        d = np.sort(a[a.best_type == t][col])
        ax.step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=colors.get(t, "grey"), label=t)
    ax.set_xlabel(label); ax.set_ylabel("cumulative fraction"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Cumulative distributions")
    ax = fig.add_subplot(2, 2, 3)
    for t in order:
        s_ = a[a.best_type == t]
        ax.scatter(s_.du, s_.dv, s=14, color=colors.get(t, "grey"), edgecolor="k", lw=0.2, label=t)
    ax.plot(0, 0, marker="*", color="red", ms=18, mec="k")
    ax.set_aspect("equal"); ax.set_xlabel("Δu ≈ Δx (µm)"); ax.set_ylabel("Δv ≈ Δy (µm)"); ax.set_title("Around the origin (retinal plane)")
    ax = fig.add_subplot(2, 2, 4)
    for t in order:
        s_ = a[a.best_type == t]
        ax.scatter(s_[col], s_.syn_depth, s=14, color=colors.get(t, "grey"), edgecolor="k", lw=0.2)
    for y in (0, 1):
        ax.axhline(y, color="k", ls="--", lw=0.8)
    ax.invert_yaxis(); ax.set_xlabel(label); ax.set_ylabel("ChAT depth")
    ax.set_title("Depth vs distance")
    return fig, order


def path_vs_straight_figure(A, colors, types):
    a = A[(A.partner != 0) & A.best_type.isin(types)].dropna(subset=["dist_path_um"])
    fig = Figure(figsize=(13, 5.5), layout="constrained")
    ax = fig.add_subplot(1, 2, 1)
    for t in types:
        s_ = a[a.best_type == t]
        ax.scatter(s_.dist3d_um, s_.dist_path_um, s=14, color=colors.get(t, "grey"), edgecolor="k", lw=0.2, label=t)
    m = np.nanmax([a.dist3d_um.max(), a.dist_path_um.max()]) if len(a) else 1
    ax.plot([0, m], [0, m], "k--", lw=0.8, label="path = straight")
    ax.set_xlabel("straight 3D distance (µm)"); ax.set_ylabel("path distance along the cell (µm)")
    ax.set_title("Path vs straight distance"); ax.legend(fontsize=7, ncol=2)
    ax2 = fig.add_subplot(1, 2, 2)
    tort = (a.dist_path_um / a.dist3d_um.clip(lower=1)).clip(upper=5)
    ax2.hist(tort, bins=40, color="#4cc9f0")
    ax2.set_xlabel("path / straight (tortuosity)"); ax2.set_ylabel("annotations")
    ax2.set_title(f"Tortuosity (median {np.nanmedian(tort):.2f})")
    return fig


def polar_figure(A, colors, order):
    n = max(len(order), 1)
    ncol = min(5, n); nrow = int(np.ceil(n / ncol))
    fig = Figure(figsize=(3.2 * ncol, 3.2 * nrow), layout="constrained")
    a = A[A.partner != 0]
    rmax = a.dist_plane_um.max() * 1.05 if len(a) else 1
    for k, t in enumerate(order):
        ax = fig.add_subplot(nrow, ncol, k + 1, projection="polar")
        s_ = a[a.best_type == t]
        ax.scatter(np.radians(s_.angle_deg), s_.dist_plane_um, s=10, color=colors.get(t, "grey"))
        ax.set_ylim(0, rmax); ax.set_title(f"{t} (n={len(s_)})", fontsize=9); ax.tick_params(labelsize=6)
    fig.suptitle("Direction and distance from the origin, per partner type")
    return fig


def nn_stats(uv):
    """Nearest-neighbour distance (mean, SD) and regularity index (mean / SD) of soma positions."""
    from scipy.spatial import cKDTree
    uv = np.asarray(uv, float)
    if len(uv) < 3:
        return np.nan, np.nan, np.nan
    d, _ = cKDTree(uv).query(uv, k=2)
    nn = d[:, 1]
    return float(nn.mean()), float(nn.std()), float(nn.mean() / nn.std()) if nn.std() > 0 else np.nan


def strat_figure(feat, centres, s, title, square=None, somata_uv=None):
    fig = Figure(figsize=(16, 6.5), layout="constrained")
    ax1 = fig.add_subplot(1, 3, 1)
    cols = [c for c in feat.columns if c.startswith("p") and c[1:2] in "+-"]
    for _, r in feat.iterrows():
        ax1.plot(r[cols].to_numpy(float) / s.bin, centres, color="#e8590c", alpha=0.3, lw=1)
    if len(feat):
        ax1.plot(feat[cols].mean().to_numpy() / s.bin, centres, color="k", lw=2.5, label="mean")
    for y in (0, 1):
        ax1.axhline(y, color="k", ls="--", lw=0.8)
    ax1.set_ylim(s.ipl_range[1], s.ipl_range[0]); ax1.set_xlabel("density"); ax1.set_ylabel("ChAT depth (0 = OFF, 1 = ON)")
    ax1.set_title(f"{title} (n={len(feat)})"); ax1.legend()
    ax2 = fig.add_subplot(1, 3, 2)
    many = len(feat) > 25
    for _, r in feat.iterrows():
        h = r.get("hull")
        if isinstance(h, np.ndarray):
            if many:      # many / large overlapping arbors: thin outlines only, so the somata stay visible
                ax2.add_patch(Polygon(h, closed=True, fill=False, edgecolor="#e8590c", alpha=0.25, lw=0.6))
            else:
                ax2.add_patch(Polygon(h, closed=True, facecolor="#e8590c", alpha=0.25, edgecolor="#e8590c"))
    if square is not None:
        ax2.add_patch(square)
    t2 = "Outlines at main depth"
    if somata_uv is not None and len(somata_uv):
        ax2.scatter(somata_uv[:, 0], somata_uv[:, 1], s=18, color="k", edgecolor="white", lw=0.6, zorder=5, label="somata")
        m, sd, ri = nn_stats(somata_uv)
        if not np.isnan(m):
            t2 = f"Somata (n={len(somata_uv)}) + outlines\nNN {m:.0f} ± {sd:.0f} µm · regularity {ri:.1f}"
        ax2.legend(loc="lower right", fontsize=8)
    ax2.autoscale_view(); ax2.set_aspect("equal"); ax2.set_xlabel("u ≈ x (µm)"); ax2.set_ylabel("v ≈ y (µm)")
    ax2.set_title(t2, fontsize=10)
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.scatter(feat.get("term_diam_um", []), feat.get("median", []), s=25, color="#e8590c", edgecolor="k", lw=0.3)
    for y in (0, 1):
        ax3.axhline(y, color="k", ls="--", lw=0.8)
    ax3.invert_yaxis(); ax3.set_xlabel("diameter (µm)"); ax3.set_ylabel("median ChAT depth")
    ax3.set_title("Depth vs size")
    return fig


def _fmt_p(p):
    return "–" if p is None or np.isnan(p) else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def spatial_maps_figure(summary, details, target_uv, colors, order, origin=None):
    """One x–y map per partner type: target arbor, the type's mosaic in the field, contacted cells and contacts."""
    small = [t for t in order if t in details and len(details[t]["contacts"]) < 3]
    order = [t for t in order if t in details and len(details[t]["contacts"]) >= 3]
    n = max(len(order), 1)
    ncol = min(4, n); nrow = int(np.ceil(n / ncol))
    fig = Figure(figsize=(4.4 * ncol, 4.6 * nrow + 0.9), layout="constrained")
    # one set of limits for every panel: the target arbor (and anything drawn) with a margin, equal scale
    pts = [np.asarray(target_uv, float)[:, :2]] if len(target_uv) else []
    for t in order:
        c = details[t]["contacts"]
        pts.append(c[["u", "v"]].to_numpy(float))
        pts.append(c[["soma_u", "soma_v"]].dropna().to_numpy(float))
    P = np.vstack([p for p in pts if len(p)]) if pts else np.zeros((1, 2))
    lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
    half = max(hi - lo) / 2 * 1.08 + 5
    mid = (lo + hi) / 2
    xlim, ylim = (mid[0] - half, mid[0] + half), (mid[1] - half, mid[1] + half)
    rng = np.random.default_rng(0)
    T = np.asarray(target_uv, float)
    if len(T) > 8000:
        T = T[rng.choice(len(T), 8000, replace=False)]
    S = summary.set_index("type")
    for k, t in enumerate(order):
        ax = fig.add_subplot(nrow, ncol, k + 1)
        d, col = details[t], colors.get(t, "#888888")
        if len(T):
            ax.scatter(T[:, 0], T[:, 1], s=0.3, color="#9aa0a6", alpha=0.35, linewidths=0, rasterized=True)
        mos = d["mosaic"]
        if len(mos):
            other = mos[~mos.contacted]
            ax.scatter(other.u, other.v, s=34, facecolors="none", edgecolors="#555555", linewidths=0.8,
                       label="cells of this type in the field, not contacted")
        c = d["contacts"]
        cs = c.dropna(subset=["soma_u"])
        for _, r in cs.iterrows():
            ax.plot([r.soma_u, r.u], [r.soma_v, r.v], color=col, lw=0.6, alpha=0.6)
        ax.scatter(cs.soma_u, cs.soma_v, s=40, color=col, edgecolors="k", linewidths=0.5, label="somata of contacted partners")
        ax.scatter(c.u, c.v, s=18, marker="x", color=col, linewidths=1.2, label="contact on the target (centroid of its synapses)")
        r = S.loc[t]
        def short(v, pc, pe):
            p = pe if v.startswith("more even") else pc
            return v if np.isnan(p) else f"{v} (p {_fmt_p(p)})"
        ax.set_title(f"{t}: {int(r.partners)} partners, {int(r.somata)}/{int(r.mosaic_cells_in_field)} of mosaic\n"
                     f"contacts: {short(r.contacts, r.contact_p_clustered, r.contact_p_even)}\n"
                     f"somata: {short(r.somata_in_mosaic, r.soma_p_clustered, r.soma_p_even)}", fontsize=7)
        if origin is not None:
            ax.scatter([origin[0]], [origin[1]], marker="*", s=160, color="k", zorder=5, label="target soma / origin")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box"); ax.set_xlabel("u (µm)", fontsize=8); ax.set_ylabel("v (µm)", fontsize=8)
        ax.tick_params(labelsize=7)
        if k == 0:
            handles, labs = ax.get_legend_handles_labels()
    if order:
        fig.legend(handles, labs, loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    note = f"\nnot mapped (fewer than 3 partners): {', '.join(small)}" if small else ""
    fig.suptitle("Partners in the retinal plane\ngrey dots = target arbor; lines join each partner's soma to its contact" + note,
                 fontsize=8)
    return fig


def spatial_l_figure(details, colors, order):
    """L(r) − r of each type's contacts, with the 95 % envelope of random labelling among all partners."""
    order = [t for t in order if "L" in details.get(t, {})]
    n = max(len(order), 1)
    ncol = min(4, n); nrow = int(np.ceil(n / ncol))
    fig = Figure(figsize=(3.6 * ncol, 3.0 * nrow), layout="constrained")
    for k, t in enumerate(order):
        ax = fig.add_subplot(nrow, ncol, k + 1)
        r, Lo, lo, hi = details[t]["L"]
        ax.fill_between(r, lo, hi, color="#cccccc", label="random partners (95 %)")
        ax.plot(r, Lo, color=colors.get(t, "k"), lw=2, label=t)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(t, fontsize=9); ax.tick_params(labelsize=7)
        ax.set_xlabel("r (µm)", fontsize=8); ax.set_ylabel("L(r) − r", fontsize=8)
        if k == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Contacts on the target: above the band = clustered at that scale, below = more even", fontsize=10)
    return fig


def radial_figure(S, C, ext, colors, order):
    """Distance of each type's contacts from the soma: cumulative curves, per-type spread, pairwise tests."""
    order = [t for t in order if t in set(S.type)]
    fig = Figure(figsize=(16, 5.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.3, 1])
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    ra = np.sort(ext["r_arbor"])
    if len(ra):
        ax1.plot(ra, np.linspace(0, 1, len(ra)), color="k", ls="--", lw=1.5, label="target arbor membrane")
    allr = np.sort(C.r_um.to_numpy(float))
    ax1.plot(allr, np.linspace(0, 1, len(allr)), color="#999999", lw=2, label="all partners")
    for t in order:
        r = np.sort(C.r_um[C.best_type == t].to_numpy(float))
        if len(r) >= 2:
            ax1.plot(r, np.linspace(0, 1, len(r)), color=colors.get(t, "k"), lw=1.5, label=t)
    ax1.set_xlabel("distance from the soma (µm)", fontsize=8); ax1.set_ylabel("cumulative fraction", fontsize=8)
    ax1.set_title("Cumulative distance\n(left = central, right = peripheral)", fontsize=8)
    ax1.tick_params(labelsize=7); ax1.legend(fontsize=7)
    rng = np.random.default_rng(0)
    St = S.set_index("type")
    for i, t in enumerate(order):
        r = C.r_um[C.best_type == t].to_numpy(float)
        ax2.scatter(rng.normal(i, 0.08, len(r)), r, s=12, color=colors.get(t, "grey"), alpha=0.8)
        if len(r):
            ax2.plot([i - 0.3, i + 0.3], [np.median(r)] * 2, color="k", lw=2)
        v = St.loc[t, "centre_periphery"] if "centre_periphery" in St else ""
        mark = {"more central than other partners": "central", "more peripheral than other partners": "peripheral"}.get(v, "")
        if mark:
            ax2.text(i, 0.99, mark, transform=ax2.get_xaxis_transform(), ha="center", va="top", fontsize=7,
                     color="#d00000", fontweight="bold")
    if len(ra):
        ax2.axhline(np.median(ra), color="k", ls="--", lw=1, label="arbor median")
    ax2.axhline(np.median(allr), color="#999999", lw=1, label="all partners median")
    ax2.set_xticks(range(len(order))); ax2.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
    ax2.set_ylabel("distance from the soma (µm)", fontsize=8); ax2.tick_params(axis="y", labelsize=7)
    ax2.legend(fontsize=7, loc="lower right")
    ax2.set_title("Per type (bar = median)\nred: vs other partners, p < 0.05", fontsize=8)
    pw = ext["pairwise_bonf"]
    if len(pw) >= 2:
        P = pw.to_numpy(float)
        im = ax3.imshow(-np.log10(np.clip(P, 1e-6, 1)), cmap="magma_r", vmin=0, vmax=4)
        for i in range(len(pw)):
            for j in range(len(pw)):
                if i != j and not np.isnan(P[i, j]):
                    ax3.text(j, i, "<.001" if P[i, j] < 0.001 else (f"{P[i, j]:.3f}" if P[i, j] < 0.01 else f"{P[i, j]:.2f}"), ha="center", va="center", fontsize=6,
                             color="w" if P[i, j] < 0.01 else "k")
        ax3.set_xticks(range(len(pw))); ax3.set_xticklabels(pw.columns, rotation=60, ha="right", fontsize=7)
        ax3.set_yticks(range(len(pw))); ax3.set_yticklabels(pw.index, fontsize=7)
        cb = fig.colorbar(im, ax=ax3, shrink=0.6)
        cb.set_label("−log10 p", fontsize=8); cb.ax.tick_params(labelsize=7)
        ax3.set_title("Type vs type, distance from soma\nMann–Whitney, Bonferroni p", fontsize=8)
    else:
        ax3.axis("off")
    return fig


def orientation_figure(S, C, ext, colors, order):
    """Polar histogram of contact directions per type, with the arbor's own direction distribution."""
    big = set(S.type[S.partners >= 3])
    order = [t for t in ["all partners"] + order if t in big]
    n = max(len(order), 1)
    ncol = min(4, n); nrow = int(np.ceil(n / ncol))
    fig = Figure(figsize=(3.9 * ncol, 4.2 * nrow), layout="constrained")
    bins = np.radians(np.arange(0, 361, 30))
    ha, _ = np.histogram(np.asarray(ext["th_arbor"]) % (2 * np.pi), bins=bins)
    ha = ha / max(ha.sum(), 1)
    St = S.set_index("type")
    for k, t in enumerate(order):
        ax = fig.add_subplot(nrow, ncol, k + 1, projection="polar")
        th = np.radians(C.angle_deg.to_numpy(float) if t == "all partners" else C.angle_deg[C.best_type == t].to_numpy(float))
        h, _ = np.histogram(th, bins=bins)
        h = h / max(h.sum(), 1)
        col = "#777777" if t == "all partners" else colors.get(t, "grey")
        ax.bar(bins[:-1], h, width=np.radians(30), align="edge", color=col, alpha=0.75, edgecolor="k", lw=0.4)
        ax.step(np.r_[bins[:-1], bins[0] + 2 * np.pi], np.r_[ha, ha[0]], where="post", color="k", ls="--", lw=1)
        r = St.loc[t]
        top = max(h.max(), ha.max(), 1e-3) * 1.1
        ax.set_ylim(0, top)
        ax.annotate("", xy=(np.radians(r.direction_deg), r.direction_strength * top), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="#d00000", lw=1.8))
        ax.set_yticklabels([]); ax.tick_params(labelsize=6, pad=-2)
        pd_ = r.get("p_direction_vs_partners", np.nan); pa_ = r.get("p_axis_vs_partners", np.nan)
        extra = "" if t == "all partners" else f"\nvs partners: dir p {_fmt_p(pd_)}, axis p {_fmt_p(pa_)}"
        ax.set_title(f"{t} (n={int(r.partners)}): {r.get('orientation', '')}\nvs arbor: dir p {_fmt_p(r.get('p_direction_vs_arbor', np.nan))}, "
                     f"axis p {_fmt_p(r.get('p_axis_vs_arbor', np.nan))}{extra}", fontsize=7)
    fig.suptitle("Direction of contacts from the soma (0° = +x, 90° = +y in dataset coordinates; types with ≥ 3 partners)\n"
                 "bars = this type, dashed = target arbor, red arrow = mean direction (length = strength)", fontsize=8)
    return fig


def two_type_figure(o, colors, target_uv=None):
    """Map of two types' contacts with input sites, plus the random-labelling tests."""
    a, b = o["type_a"], o["type_b"]
    ca, cb = colors.get(a, "#ff006e"), colors.get(b, "#3a86ff")
    fig = Figure(figsize=(14, 10), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax0 = fig.add_subplot(gs[0, :])
    C = o["contacts"]
    if target_uv is not None and len(target_uv):
        T = np.asarray(target_uv, float)
        if len(T) > 8000:
            T = T[np.random.default_rng(0).choice(len(T), 8000, replace=False)]
        ax0.scatter(T[:, 0], T[:, 1], s=0.3, color="#9aa0a6", alpha=0.35, linewidths=0, rasterized=True)
    if "site_ids" in o:
        uv = C[["u", "v"]].to_numpy(float)
        sid = o["site_ids"]
        from scipy.spatial import cKDTree
        for i, j in cKDTree(uv).query_pairs(o["site_radius"]):
            ax0.plot(uv[[i, j], 0], uv[[i, j], 1], color="k", lw=0.6, alpha=0.5)
    for t, c in ((a, ca), (b, cb)):
        sub = C[C.best_type == t]
        ax0.scatter(sub.u, sub.v, s=22, color=c, edgecolors="k", linewidths=0.4, label=f"{t} (n={len(sub)})", zorder=3)
    ax0.set_aspect("equal", adjustable="datalim"); ax0.legend(fontsize=7, loc="lower left")
    ax0.set_xlabel("u (µm)", fontsize=8); ax0.set_ylabel("v (µm)", fontsize=8); ax0.tick_params(labelsize=7)
    if "same_nn" not in o:
        ax0.set_title(f"{a} vs {b}: {o['verdict']}", fontsize=8)
        return fig
    ax0.set_title(f"{a} vs {b}: {o['verdict']}\nlines join contacts ≤ {o['site_radius']:g} µm apart (one input site); "
                  f"{o['n_sites_mixed']} of {o['n_sites']} multi-contact sites have both types", fontsize=9)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.hist(o["same_null_dist"], bins=30, color="#cccccc", label="random labelling")
    ax1.axvline(o["same_nn"], color="#d00000", lw=2, label="observed")
    ax1.set_xlabel("same-type nearest neighbour (fraction)", fontsize=8); ax1.tick_params(labelsize=7)
    ax1.set_title(f"Nearest neighbour same type?\np segregated {_fmt_p(o['p_segregated'])}, intermixed {_fmt_p(o['p_intermixed'])}", fontsize=8)
    ax1.legend(fontsize=7)
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.fill_between(o["radii"], o["mixed_lo"], o["mixed_hi"], color="#cccccc", label="random labelling (95 %)")
    ax2.plot(o["radii"], o["mixed_frac"], "o-", color="#d00000", label="observed")
    for r, p in zip(o["radii"], o["p_more_mixed"]):
        if p < 0.05:
            ax2.text(r, 1.02, "*", ha="center", fontsize=10, color="#d00000")
    ax2.set_ylim(0, 1.08); ax2.set_xlabel("site size = max gap (µm)", fontsize=8)
    ax2.set_ylabel("sites with both types", fontsize=8); ax2.tick_params(labelsize=7); ax2.legend(fontsize=7, loc="lower right")
    ax2.set_title("Both types at each input site?\n* = more mixed than random (p < 0.05)", fontsize=8)
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.fill_between(o["L_r"], o["L_lo"], o["L_hi"], color="#cccccc", label="random labelling (95 %)")
    ax3.plot(o["L_r"], o["L_obs"], color="#d00000", lw=2, label=f"{a}–{b}")
    ax3.axhline(0, color="k", lw=0.6); ax3.legend(fontsize=7)
    ax3.set_xlabel("r (µm)", fontsize=8); ax3.set_ylabel("cross L(r) − r", fontsize=8); ax3.tick_params(labelsize=7)
    ax3.set_title(f"Cross L function (above = attraction)\n{a}→{b} {o['dist_a_to_b_um']:.1f} µm, "
                  f"random {o['dist_a_to_b_null_um']:.1f}, p closer {_fmt_p(o['p_a_near_b'])}", fontsize=8)
    return fig


# IPL borders in ChAT units (OFF band = 0, ON band = 1), from the usual positions of the ChAT bands at
# ~29 % and ~62 % of IPL depth. Only used to draw the layers of the schematic.
IPL_INL_EDGE, IPL_GCL_EDGE = -0.88, 2.15


def _kind(cls):
    c = str(cls)
    if "BC" in c:
        return "BC"
    if "RGC" in c:
        return "RGC"
    if "AC" in c:
        return "AC"
    return "?"


def network_table(R, types):
    """One row per partner type: class, cells, synapses, synapse depth (median, IQR), partner arbor depth."""
    a = R.ann[R.ann.partner != 0]
    P = R.partners
    rows = []
    for t in types:
        pt = P[P.best_type == t]
        at = a[(a.best_type == t) & a.syn_covered] if "syn_covered" in a else a[a.best_type == t]
        if not len(pt):
            continue
        d = at.syn_depth.dropna()
        med = pt["median"].dropna() if "median" in pt else pd.Series(dtype=float)
        rows.append(dict(type=t, kind=_kind(pt["class"].mode()[0]), cls=pt["class"].mode()[0], cells=len(pt),
                         synapses=int(pt.n_annotations.sum()),
                         syn_depth=float(d.median()) if len(d) else np.nan,
                         syn_q25=float(d.quantile(0.25)) if len(d) else np.nan,
                         syn_q75=float(d.quantile(0.75)) if len(d) else np.nan,
                         arbor_depth=float(med.median()) if len(med) else np.nan,
                         arbor_q10=float(pt["q10"].median()) if "q10" in pt and pt["q10"].notna().any() else np.nan,
                         arbor_q90=float(pt["q90"].median()) if "q90" in pt and pt["q90"].notna().any() else np.nan))
    return pd.DataFrame(rows)


def stratification_layers(tf, s, rel=0.25, min_bins=2):
    """The target's arbor layers from its depth profile: contiguous depth ranges (inside the IPL proper) where
    the smoothed membrane density is >= rel of its maximum. Returns [(lo, hi, peak, share)] and (centres, profile)."""
    keys = [k for k in (tf or {}) if k.startswith("p") and k[1:2] in "+-"]
    if not keys:
        return [], (np.array([]), np.array([]))
    centres = np.array([float(k[1:]) for k in keys])
    prof = np.array([tf[k] for k in keys], float)
    o = np.argsort(centres); centres, prof = centres[o], prof[o]
    lo_a, hi_a = getattr(s, "arbor_range", (-0.95, 1.95))
    inside = (centres >= lo_a) & (centres <= hi_a)
    sm = np.convolve(np.where(inside, prof, 0), [1, 2, 1], mode="same") / 4
    if sm.max() <= 0:
        return [], (centres, prof)
    on = sm >= rel * sm.max()
    layers, i, b = [], 0, (centres[1] - centres[0]) if len(centres) > 1 else 0.1
    total = sm.sum()
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j - i + 1 >= min_bins:
                k = i + int(np.argmax(sm[i:j + 1]))
                layers.append((float(centres[i] - b / 2), float(centres[j] + b / 2), float(centres[k]),
                               float(sm[i:j + 1].sum() / total)))
            i = j + 1
        else:
            i += 1
    return layers, (centres, prof)


def network_schematic_figure(R, colors, types, s, title=None, target_name="target cell"):
    """Side view of the target cell and one cartoon cell per partner type, each at its measured ChAT depth."""
    from matplotlib.patches import Ellipse, FancyBboxPatch
    N = network_table(R, types)
    order = {"BC": 0, "AC": 1, "?": 2, "RGC": 3}
    if len(N):
        N = N.assign(_k=N.kind.map(order)).sort_values(["_k", "syn_depth"]).drop(columns="_k").reset_index(drop=True)
    n = max(len(N), 1)
    W = n + 1.6
    fig = Figure(figsize=(max(10, 1.15 * n + 5.0), 8.2), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[max(7.0, 1.15 * n + 3.5), 1.5])
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1], sharey=ax)
    top, bot = IPL_INL_EDGE - 2.0, IPL_GCL_EDGE + 1.2
    # layers
    ax.axhspan(top, IPL_INL_EDGE, color="#efe7f5", zorder=0)
    ax.axhspan(IPL_INL_EDGE, IPL_GCL_EDGE, color="#f7f7f2", zorder=0)
    ax.axhspan(IPL_GCL_EDGE, bot, color="#e6f0f5", zorder=0)
    for y, lab in ((0, "OFF ChAT band"), (1, "ON ChAT band")):
        ax.axhline(y, color="#7a7a7a", ls="--", lw=0.9, zorder=1)
        ax.text(W - 0.05, y - 0.04, lab, ha="right", va="bottom", fontsize=7, color="#555555")
    ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls=":", zorder=1)
    ax.text(W - 0.05, 0.47, "OFF  ↑   ↓  ON", ha="right", va="bottom", fontsize=6, color="#888888")
    for y, lab in (((top + IPL_INL_EDGE) / 2, "INL"), ((IPL_INL_EDGE + IPL_GCL_EDGE) / 2, "IPL"), ((IPL_GCL_EDGE + bot) / 2, "GCL")):
        ax.text(-0.95, y, lab, ha="center", va="center", fontsize=11, fontweight="bold", color="#666666", rotation=90)
    # target cell: arbor band at its stratification, soma by class
    tf = R.target_features or {}
    t_cls = ""
    if hasattr(R, "labels"):
        row = R.labels[R.labels.root_id == R.target]
        if len(row):
            t_cls = str(row.cls.iloc[0])
    tcol = STORE.get("target")
    layers, (pc, pp) = stratification_layers(tf, s)
    if not layers:                                   # no profile: fall back to the synapse depths
        t_med = float(R.ann.syn_depth.median()) if len(R.ann) else 0.5
        layers = [(t_med - 0.1, t_med + 0.1, t_med, 1.0)]
    peaks = [L[2] for L in layers]
    main = max(layers, key=lambda L: L[3])[2]        # the layer with most membrane
    x0, x1 = -0.4, W - 0.6
    xs = np.linspace(x0, x1, 400)
    for lo, hi, pk, share in layers:                 # one band per arbor layer, line at its peak
        ax.add_patch(FancyBboxPatch((x0, lo), x1 - x0, max(hi - lo, 0.04), boxstyle="round,pad=0,rounding_size=0.06",
                                    color=tcol, alpha=0.28, lw=0, zorder=2))
        ax.plot(xs, pk + 0.03 * np.sin(xs * 9), color=tcol, lw=1.5 + 3 * min(share / max(L[3] for L in layers), 1),
                zorder=3, solid_capstyle="round")
        ax.text(x1 + 0.05, pk, f"{pk:.2f}\n{share:.0%}", ha="left", va="center", fontsize=6.5, color="#006830")
    soma_y = IPL_GCL_EDGE + 0.45 if _kind(t_cls) == "RGC" else IPL_INL_EDGE - 0.45
    far = max(peaks, key=lambda p: abs(p - soma_y))  # primary neurite from the soma through every layer
    ax.plot([x0 + 0.05, x0 + 0.05], [soma_y, far], color=tcol, lw=3, zorder=3)
    t_med = main
    nearest = lambda y: min(peaks, key=lambda p: abs(p - y))
    ax.add_patch(Ellipse((x0 + 0.05, soma_y), 0.42, 0.42, color=tcol, zorder=4))
    ax.text(x0 + 0.05, soma_y + (0.38 if soma_y > 1 else -0.38), f"{target_name}\n{t_cls}".strip(), ha="center",
            va="top" if soma_y > 1 else "bottom", fontsize=8, color="#006830", fontweight="bold")
    # partners
    smax = max(N.synapses.max(), 1) if len(N) else 1
    for i, r in N.iterrows():
        x = i + 1.0
        col = colors.get(r.type, "#888888")
        y = r.syn_depth if not np.isnan(r.syn_depth) else t_med
        lw = 1.2 + 4.5 * np.sqrt(r.synapses / smax)
        if r.kind == "BC":
            sy = IPL_INL_EDGE - 0.75
            ty = r.arbor_depth if not np.isnan(r.arbor_depth) else y
            lo = r.arbor_q10 if not np.isnan(r.arbor_q10) else ty - 0.12
            hi = r.arbor_q90 if not np.isnan(r.arbor_q90) else ty + 0.12
            ax.plot([x, x], [sy, ty], color=col, lw=2, zorder=5)
            ax.add_patch(Ellipse((x, (lo + hi) / 2), 0.55, max(hi - lo, 0.12), color=col, alpha=0.85, zorder=5))
            ax.plot([x - 0.14, x, x + 0.14], [sy - 0.35, sy, sy - 0.35], color=col, lw=1.2, zorder=5)  # dendrites toward the OPL
            ax.add_patch(Ellipse((x, sy), 0.34, 0.3, color=col, zorder=6))
        elif r.kind == "RGC":
            sy = IPL_GCL_EDGE + 0.5
            ax.plot([x, x], [sy, y], color=col, lw=2, zorder=5)
            ax.plot([x - 0.38, x + 0.38], [y, y], color=col, lw=2.2, zorder=5)
            ax.plot([x, x], [sy, sy + 0.55], color=col, lw=1.2, ls="-", zorder=5)  # axon
            ax.add_patch(Ellipse((x, sy), 0.42, 0.36, color=col, zorder=6))
        else:
            sy = IPL_INL_EDGE - 0.4
            ax.plot([x, x], [sy, y], color=col, lw=1.6, zorder=5)
            ax.plot([x - 0.4, x + 0.4], [y, y], color=col, lw=2.2, zorder=5)
            ax.add_patch(Ellipse((x, sy), 0.32, 0.28, color=col, zorder=6, hatch="///" if r.kind == "?" else None,
                                 fill=r.kind != "?", ec=col, lw=1.5))
        # contact with the target: from the partner (at the synapse depth) to the target arbor
        ax.plot([x, x], [y, nearest(y)], color="#333333", lw=lw, alpha=0.35, zorder=4, solid_capstyle="butt")
        ax.scatter([x], [y], s=25 + 160 * r.synapses / smax, color="#d00000", edgecolors="k", linewidths=0.5, zorder=7)
        if not np.isnan(r.syn_q25):
            ax.plot([x + 0.3, x + 0.3], [r.syn_q25, r.syn_q75], color="#d00000", lw=1, zorder=7)
        lab_y = top + 0.12 if r.kind != "RGC" else bot - 0.08
        ax.text(x, lab_y, f"{r.type}\n{r.cells} cells · {r.synapses} syn\ndepth {y:.2f}", ha="center",
                va="top" if r.kind != "RGC" else "bottom", fontsize=7, color=col if col != "#ffffff" else "k", rotation=0,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
    ax.set_xlim(-1.2, W + 0.35)
    ax.set_ylim(bot, top)
    # the target's depth profile (whole cell, soma and axon included) next to the schematic, same depth axis
    axp.axhspan(top, IPL_INL_EDGE, color="#efe7f5", zorder=0)
    axp.axhspan(IPL_INL_EDGE, IPL_GCL_EDGE, color="#f7f7f2", zorder=0)
    axp.axhspan(IPL_GCL_EDGE, bot, color="#e6f0f5", zorder=0)
    if len(pp):
        b = (pc[1] - pc[0]) if len(pc) > 1 else 0.1
        axp.fill_betweenx(pc, 0, pp / b, step="mid", color=tcol, alpha=0.5, lw=0, label="target membrane")
    a_syn = R.ann[(R.ann.partner != 0)].syn_depth.dropna() if "syn_depth" in R.ann else []
    if len(a_syn):
        edges = np.arange(top, bot + 0.05, 0.1)
        h, _ = np.histogram(a_syn, bins=edges)
        axp.step(h / max(h.sum(), 1) / 0.1, (edges[:-1] + edges[1:]) / 2, where="mid", color="#d00000", lw=1.2, label="synapses")
    for lo, hi, pk, share in layers:
        axp.axhspan(lo, hi, color=tcol, alpha=0.15, lw=0)
    for y in (0, 1):
        axp.axhline(y, color="#7a7a7a", ls="--", lw=0.9)
    axp.set_xlabel("density", fontsize=8); axp.tick_params(labelsize=7, labelleft=False)
    axp.set_title("target stratification", fontsize=8); axp.legend(fontsize=6.5, loc="lower right")
    axp.set_xlim(left=0)
    ax.set_xticks([])
    ax.set_ylabel("ChAT depth (0 = OFF band, 1 = ON band)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title or f"Synaptic partners of {target_name} — side view", fontsize=10)
    ax.set_xlabel("Green bands: the target's arbor layers (right edge: depth of the layer's peak and its share of the cell's membrane).\n"
                  "Red dots: median ChAT depth of each type's synapses with the target (size and grey bar width = synapses, red bar = IQR).\n"
                  "Bipolar terminals at their measured depth (q10–q90). Line annotations carry no direction, so no arrows. "
                  "Layer borders are approximate.", fontsize=7, color="#555555")
    return fig
