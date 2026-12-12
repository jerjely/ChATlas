"""Figures for comparing several annotated cells (Compare cells tab)."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from matplotlib.lines import Line2D

from ..core.pooled import RARE
from .plot_interact import cell_legend, cell_of, hover_grid, hover_points

CELL_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
CELL_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def cell_colors(cells):
    return {c: CELL_COLORS[i % len(CELL_COLORS)] for i, c in enumerate(cells)}


def short(c):
    return f"…{str(c)[-6:]}"


def cell_markers(cells):
    return {c: CELL_MARKERS[i % len(CELL_MARKERS)] for i, c in enumerate(cells)}


def _partner_labels(q, names):
    return [f"{r.type}\npartner {int(r.partner)}\nof {names.get(r.cell, short(r.cell))} · {int(r.n_syn)} syn."
            f"\n{r.r_rel:.2f} of the field radius, {np.degrees(r.theta) % 360:.0f}°" for r in q.itertuples()]


def _cell_handles(fig, cells, markers, names, **kw):
    hs = [Line2D([], [], ls="", marker=markers[c], color="#555555", markersize=7, label=names.get(c, short(c))) for c in cells]
    return cell_legend(fig, hs, cells, **kw)


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def profiles_figure(H, colors, names):
    """Heatmap of each cell's partner fractions, with the pooled profile, and stacked bars."""
    cells, types, F = H["cells"], H["types"], H["fractions"]
    T = H["per_type"].set_index("type")
    nt = len(types)
    fig = Figure(figsize=(max(10, 0.55 * nt + 5), 4.2 + 0.45 * len(cells)), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[len(cells) + 1, 2.2])
    ax = fig.add_subplot(gs[0])
    M = np.vstack([F, H["pooled"][None, :]])
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.05, M.max()))
    unit_w = "synapses" if H["unit"] == "synapses" else "partners"
    counts = np.vstack([H["M"], H["M"].sum(0)[None, :]]) if "M" in H else None
    hover_grid(im, [[f"{(names.get(c, short(c)) if i < len(cells) else 'pooled')} · {t}\n{M[i, j] * 100:.1f} %"
                     + (f" ({int(counts[i, j])} {unit_w})" if counts is not None else "")
                     for j, t in enumerate(types)] for i, c in enumerate(list(cells) + ["pooled"])])
    for i in range(M.shape[0]):
        for j in range(nt):
            v = M[i, j]
            ax.text(j, i, f"{v * 100:.0f}" if v >= 0.005 else "·", ha="center", va="center", fontsize=7,
                    color="white" if v < 0.6 * M.max() else "black")
    ax.axhline(len(cells) - 0.5, color="white", lw=2)
    ax.set_yticks(range(len(cells) + 1))
    ax.set_yticklabels([names.get(c, short(c)) for c in cells] + ["pooled"])
    ax.set_xticks(range(nt))
    ax.set_xticklabels([f"{t}{' ' + _stars(T.loc[t, 'p_differs_bonf']) if t in T.index else ''}" for t in types],
                       rotation=55, ha="right", fontsize=8)
    unit = "synapses" if H["unit"] == "synapses" else "partner cells"
    scope = H.get("scope") or ""
    ax.set_title(f"Share of {unit} per partner type (%){' ' + scope if scope else ''}\n* types that differ between cells (Bonferroni)",
                 fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.02, label="fraction")

    ax2 = fig.add_subplot(gs[1])
    left = np.zeros(len(cells) + 1)
    for j, t in enumerate(types):
        ax2.barh(range(len(cells) + 1), M[:, j], left=left, color=colors.get(t, "#bbbbbb"), edgecolor="white", lw=0.4,
                 label=t if j < 18 else None)
        left += M[:, j]
    ax2.set_yticks(range(len(cells) + 1))
    ax2.set_yticklabels([names.get(c, short(c)) for c in cells] + ["pooled"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("fraction")
    ax2.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
    return fig


def subtypes_figure(H, pw, emb, groups, cols, names):
    cells = pw["cells"]
    nc = len(cells)
    fig = Figure(figsize=(16, 5.6), layout="constrained")
    a1, a2, a3 = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3)
    lab = [names.get(c, short(c)) for c in cells]

    im = a1.imshow(pw["D"], cmap="magma_r", vmin=0, vmax=max(0.3, pw["D"].max()))
    for i in range(nc):
        for j in range(nc):
            if i != j:
                a1.text(j, i, f"{pw['D'][i, j]:.2f}\n{_stars(pw['p_holm'][i, j]) or 'ns'}", ha="center", va="center", fontsize=8,
                        color="white" if pw["D"][i, j] > 0.6 * max(0.3, pw["D"].max()) else "black")
    a1.set_xticks(range(nc)); a1.set_xticklabels(lab, rotation=45, ha="right")
    a1.set_yticks(range(nc)); a1.set_yticklabels(lab)
    a1.set_title("Profile distance between cells (Hellinger)\nns = not different beyond sampling noise (Holm)")
    fig.colorbar(im, ax=a1, fraction=0.04)

    if nc >= 3:
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import squareform
        Z = linkage(squareform(pw["D"], checks=False), "average")
        dendrogram(Z, labels=lab, ax=a2, color_threshold=0, above_threshold_color="#444444", leaf_rotation=45)
        null = pw["D_null"][np.triu_indices(nc, 1)].mean()
        a2.axhline(null, color="#888888", ls="--", lw=1)
        a2.text(a2.get_xlim()[1], null, " typical distance\n from noise alone", va="center", fontsize=8, color="#666666")
        a2.set_ylabel("Hellinger distance")
        a2.set_title("Clustering (average linkage)")
    else:
        a2.axis("off")
        a2.text(0.5, 0.5, "clustering needs 3 or more cells", ha="center", va="center")

    Yc, Yb, bc, var, _ = emb
    for i, c in enumerate(cells):
        m = bc == i
        a3.scatter(Yb[m, 0], Yb[m, 1], s=5, alpha=0.15, color=cols[c], lw=0)
        hover_points(a3.scatter(Yc[i, 0], Yc[i, 1], s=90, color=cols[c], edgecolor="black", zorder=3, label=lab[i]), [f"cell {c} ({lab[i]})"])
    a3.set_xlabel(f"PC1 ({var[0]:.0%})"); a3.set_ylabel(f"PC2 ({var[1]:.0%})" if len(var) > 1 else "PC2")
    a3.set_title("Profiles (PCA); clouds = each cell's\nsampling noise (partners resampled)")
    a3.legend(fontsize=8)
    a3.set_aspect("equal", adjustable="datalim")
    g_txt = " | ".join("+".join(names.get(c, short(c)) for c in g) for g in groups)
    scope = f" · {H['scope']}" if H.get("scope") else ""
    fig.suptitle(f"Overall: cells differ p = {H['p']:.3g} ({H['n_perm']} shuffles of partners); groups that look alike: {g_txt}{scope}", fontsize=11)
    return fig


def depth_cells_figure(P, cells, cols, names, colors, s):
    fig = Figure(figsize=(14, 6), layout="constrained")
    a1, a2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    edges = np.linspace(s.ipl_range[0], s.ipl_range[1], 41)
    centres = (edges[1:] + edges[:-1]) / 2
    for c in cells:
        d = c["ann"]
        sub = P[P.cell == c["target"]]
        a = d[d.partner.isin(sub.partner)]
        if "syn_covered" in a:
            a = a[a.syn_covered]
        h, _ = np.histogram(a.syn_depth.dropna(), bins=edges)
        ln, = a1.plot(h / max(h.sum(), 1) / (edges[1] - edges[0]), centres, color=cols[c["target"]], lw=2, drawstyle="steps-mid",
                      label=f"{names.get(c['target'], short(c['target']))} (n={len(a)})")
        cell_of(ln, c["target"])
    for y in (0, 1):
        a1.axhline(y, color="k", ls="--", lw=0.8)
    a1.set_ylim(s.ipl_range[1], s.ipl_range[0])
    a1.set_xlabel("density"); a1.set_ylabel("ChAT depth of synapses (0 = OFF band, 1 = ON band)")
    a1.set_title("Where each cell's synapses are")
    types = list(P.groupby("type").n_syn.sum().sort_values(ascending=False).index)[:25]
    for k, c in enumerate(pd.unique(P.cell)):
        sub = P[P.cell == c]
        med = sub.groupby("type").depth.median()
        xs = [types.index(t) + (k - len(pd.unique(P.cell)) / 2) * 0.08 for t in med.index if t in types]
        ys = [med[t] for t in med.index if t in types]
        sc = a2.scatter(xs, ys, color=cols[c], s=30, label=names.get(c, short(c)), edgecolor="black", lw=0.3)
        hover_points(sc, [f"{t} in {names.get(c, short(c))}\nmedian depth {med[t]:.2f}" for t in med.index if t in types])
        cell_of(sc, c)
    a2.set_xticks(range(len(types))); a2.set_xticklabels(types, rotation=60, ha="right", fontsize=8)
    for y in (0, 1):
        a2.axhline(y, color="k", ls="--", lw=0.8)
    a2.invert_yaxis(); a2.set_ylabel("median synapse depth per partner type")
    a2.set_title("Same partner type, same depth in every cell?")
    ids = [c["target"] for c in cells]
    cell_legend(fig, [Line2D([], [], color=cols[t], lw=2, marker="o", label=names.get(t, short(t))) for t in ids], ids,
                loc="outside lower center", ncol=min(6, len(ids)))
    return fig


def _marks(r):
    """Short verdict labels: C central, P peripheral, ↗ one side (angle), ↔ along an axis (angle)."""
    out = []
    if r.get("p_central_bonf", 1) < 0.05:
        out.append("C")
    elif r.get("p_peripheral_bonf", 1) < 0.05:
        out.append("P")
    if r.get("p_one_side_bonf", 1) < 0.05:
        out.append(f"↗{r['direction_deg']:.0f}°")
    elif r.get("p_axis_bonf", 1) < 0.05:
        out.append(f"↔{r['axis_deg']:.0f}°")
    return out


def _polar_axes(ax):
    """Polar axes oriented as Neuroglancer's xy view: 0° = +x (right), 90° = +y (down)."""
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 1.25)
    ax.set_rticks([0.5, 1.0])
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.35)


def radial_pooled_figure(S, Q, arb, tcols, names=None, min_n=4):
    """Left: distance from the soma per partner type (field radius = 1). Right: all chosen partners around a
    common soma (angle as in the volume). Colours per partner type."""
    S = S[S.partners >= min_n] if "partners" in S else S
    types = [t for t in S.type if t in set(Q.type)]
    St = S.set_index("type")
    fig = Figure(figsize=(max(13, 0.42 * len(types) + 8), 6.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[max(1.2, 0.09 * len(types) + 0.8), 1])
    ax = fig.add_subplot(gs[0])
    vp = ax.violinplot([np.clip(arb[:, 0], 0, 1.25)], positions=[-1], widths=0.8, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor("#cccccc"); b.set_alpha(0.8)
    rng = np.random.default_rng(0)
    names = names or {}
    cells = list(pd.unique(Q.cell))
    mk_ = cell_markers(cells)
    for i, t in enumerate(types):
        q = Q[Q.type == t]
        col = tcols.get(t, "#888888")
        for c in cells:
            qc = q[q.cell == c]
            if len(qc):
                sc = ax.scatter(i + rng.normal(0, 0.09, len(qc)), qc.r_rel, s=18, color=col, alpha=0.85, lw=0.3,
                                edgecolor="black", marker=mk_[c])
                hover_points(sc, _partner_labels(qc, names)); cell_of(sc, c)
        ax.plot([i - 0.32, i + 0.32], [q.r_rel.median()] * 2, color="k", lw=2)
        r = St.loc[t]
        ax.text(i, 1.27, f"n={int(r.partners)}", ha="center", fontsize=7, color="#555555", rotation=90, va="bottom")
        mk = _marks(r)
        if mk:
            ax.text(i, 1.2, "\n".join(mk), ha="center", va="top", fontsize=9, fontweight="bold", color="#b30000")
    ax.set_xticks([-1] + list(range(len(types))))
    labels = ax.set_xticklabels(["target\narbor"] + types, rotation=55, ha="right", fontsize=8)
    for lab, t in zip(labels[1:], types):
        lab.set_color(tcols.get(t, "black"))
    ax.set_ylabel("distance from soma / field radius (95 % of arbor)")
    ax.set_ylim(0, 1.45)
    ax.set_xlim(-1.6, len(types) - 0.4)
    ax.set_title("Distance from the soma, pooled over cells\nC central · P peripheral · ↗ one side · ↔ along an axis "
                 "(Bonferroni; labels shuffled within each cell)", fontsize=10)

    pa = fig.add_subplot(gs[1], projection="polar")
    _polar_axes(pa)
    k = rng.choice(len(arb), min(len(arb), 6000), replace=False)
    pa.scatter(arb[k, 1], np.clip(arb[k, 0], 0, 1.25), s=2, color="#bbbbbb", alpha=0.35, lw=0)
    for t in types:
        q = Q[Q.type == t]
        pa.scatter([], [], s=30, color=tcols.get(t, "#888888"), label=f"{t} ({len(q)})")
        for c in cells:
            qc = q[q.cell == c]
            if len(qc):
                sc = pa.scatter(qc.theta, np.clip(qc.r_rel, 0, 1.25), s=20, color=tcols.get(t, "#888888"), alpha=0.85, lw=0.3,
                                edgecolor="black", marker=mk_[c])
                hover_points(sc, _partner_labels(qc, names)); cell_of(sc, c)
    pa.set_title("All chosen partners around a common soma\n(grey: the target arbors; 0° = +x, 90° = +y as in Neuroglancer)", fontsize=10)
    if len(types) <= 24:
        pa.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.05, 1.0), frameon=False, title="partner types", title_fontsize=7)
    _cell_handles(fig, cells, mk_, names, loc="outside lower center", ncol=min(6, len(cells)))
    return fig


def polar_types_figure(S, Q, arb, tcols, names=None, min_n=4, bins=12):
    """One polar panel per partner type: its partners (dots), how they spread over angle (bars, share of that
    type's partners) and, where significant, the preferred side (arrow) or axis (line). Grey: the arbors."""
    S = S[S.partners >= min_n] if "partners" in S else S
    types = [t for t in S.type if t in set(Q.type)]
    St = S.set_index("type")
    n = max(1, len(types))
    nc = min(5, n)
    nr = int(np.ceil(n / nc))
    fig = Figure(figsize=(3.3 * nc, 3.5 * nr + 0.6), layout="constrained")
    rng = np.random.default_rng(1)
    k = rng.choice(len(arb), min(len(arb), 3000), replace=False)
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    arb_h, _ = np.histogram(arb[:, 1], bins=edges)
    arb_h = arb_h / max(arb_h.sum(), 1)
    names = names or {}
    cells = list(pd.unique(Q.cell))
    mk_ = cell_markers(cells)
    for i, t in enumerate(types):
        ax = fig.add_subplot(nr, nc, i + 1, projection="polar")
        _polar_axes(ax)
        col = tcols.get(t, "#888888")
        q = Q[Q.type == t]
        ax.scatter(arb[k, 1], np.clip(arb[k, 0], 0, 1.25), s=1.5, color="#cccccc", alpha=0.3, lw=0)
        h, _ = np.histogram(q.theta, bins=edges)
        h = h / max(h.sum(), 1)
        scale = 1.2 / max(h.max(), arb_h.max(), 1e-9)
        ax.bar((edges[:-1] + edges[1:]) / 2, h * scale, width=2 * np.pi / bins, color=col, alpha=0.25, edgecolor=col, lw=0.6)
        ax.step(np.r_[edges[:-1], edges[-1]], np.r_[arb_h, arb_h[:1]] * scale, where="post", color="#777777", lw=0.8, ls="--")
        for c in cells:
            qc = q[q.cell == c]
            if len(qc):
                sc = ax.scatter(qc.theta, np.clip(qc.r_rel, 0, 1.25), s=16, color=col, lw=0.3, edgecolor="black", zorder=3, marker=mk_[c])
                hover_points(sc, _partner_labels(qc, names)); cell_of(sc, c)
        r = St.loc[t]
        if r.get("p_one_side_bonf", 1) < 0.05:
            a = np.radians(r["direction_deg"])
            ax.annotate("", xy=(a, 1.15), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#b30000", lw=2))
        elif r.get("p_axis_bonf", 1) < 0.05:
            a = np.radians(r["axis_deg"])
            ax.plot([a, 0, a + np.pi], [1.15, 0, 1.15], color="#b30000", lw=2)
        verdict = r.get("verdict", "")
        ax.set_title(f"{t}  (n={int(r.partners)}, {int(r.cells)} cells)\n{verdict}", fontsize=8.5,
                     color="#b30000" if verdict not in ("no pooled pattern", "too few") else "black")
    fig.suptitle("Partners per type around a common soma (distance / field radius) · bars: share per direction, "
                 "dashed: the arbors · arrow: one side, line: axis (Bonferroni)", fontsize=10)
    _cell_handles(fig, cells, mk_, names, loc="outside lower center", ncol=min(6, len(cells)))
    return fig


def shared_figure(R, names, tcols, max_types=20):
    """Shared partners: every pair of cells (observed vs chance in the overlap of their fields), per partner type,
    and how many annotated cells contact each partner."""
    pairs, by_type, conv, cells = R["pairs"], R["by_type"], R["convergence"], R["cells"]
    nc = len(cells)
    fig = Figure(figsize=(17, 6.2), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.3, 1])
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    lab = [names.get(c, short(c)) for c in cells]
    M = np.full((nc, nc), np.nan)
    T = [["" for _ in cells] for _ in cells]
    for r in pairs.itertuples():
        i, j = cells.index(r.cell_a), cells.index(r.cell_b)
        exp = getattr(r, "expected", np.nan)
        obs = getattr(r, "shared_in_overlap", np.nan)
        ratio = np.log2((obs + 0.5) / (exp + 0.5)) if np.isfinite(exp) else np.nan
        M[i, j] = M[j, i] = ratio
        p = min(getattr(r, "p_more", 1), getattr(r, "p_less", 1)) if np.isfinite(exp) else 1
        txt = f"{r.shared} shared"
        if np.isfinite(exp):
            txt += f"\nin overlap {obs} vs {exp:.1f}\n{_stars(min(1, 2 * p)) or 'ns'}"
        T[i][j] = T[j][i] = txt
    lim = max(1.0, np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1)
    im = a1.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(nc):
        for j in range(nc):
            if i != j:
                dark = np.isfinite(M[i, j]) and abs(M[i, j]) > 0.6 * lim
                a1.text(j, i, T[i][j], ha="center", va="center", fontsize=7, color="white" if dark else "black")
    a1.set_xticks(range(nc)); a1.set_xticklabels(lab, rotation=45, ha="right")
    a1.set_yticks(range(nc)); a1.set_yticklabels(lab)
    fig.colorbar(im, ax=a1, fraction=0.04, label="log2 (shared / chance)")
    a1.set_title("Partners shared by each pair\n(in the overlap of the two fields vs chance)", fontsize=10)
    hov = [["" if i == j else T[i][j].replace("\n", " · ") for j in range(nc)] for i in range(nc)]
    for r in pairs.itertuples():
        i, j = cells.index(r.cell_a), cells.index(r.cell_b)
        extra = ""
        if hasattr(r, "frac_a_shared") and np.isfinite(getattr(r, "frac_a_shared", np.nan)):
            extra = (f"\n{lab[i]}: {r.frac_a_shared:.0%} of its {r.a_in_overlap} partners in {lab[j]}'s field are shared"
                     f"\n{lab[j]}: {r.frac_b_shared:.0%} of its {r.b_in_overlap} partners in {lab[i]}'s field are shared")
        hov[i][j] = hov[j][i] = f"{lab[i]} & {lab[j]}: {r.shared} partners in common" + extra
    hover_grid(im, hov)

    bt = by_type[(by_type.partners_in_overlap > 0) & (by_type.type != RARE)].head(max_types)
    ys = np.arange(len(bt))
    bars = a2.barh(ys, bt.frac_shared_in_overlap, color=[tcols.get(t, "#888888") for t in bt.type], edgecolor="black", lw=0.4)
    for y, r in zip(ys, bt.itertuples()):
        a2.text(min(r.frac_shared_in_overlap, 1) + 0.01, y, f"{r.shared_by_2plus}/{r.partners_in_overlap}", va="center", fontsize=7)
    hover_points(a2.scatter(bt.frac_shared_in_overlap, ys, s=0.1, alpha=0),
                 [f"{r.type}: {r.shared_by_2plus} of {r.partners_in_overlap} partners in an overlap of fields are contacted by "
                  f"2+ cells (max {r.max_cells}); {r.partners} partners in all" for r in bt.itertuples()])
    a2.set_yticks(ys); a2.set_yticklabels(bt.type, fontsize=8); a2.invert_yaxis()
    a2.set_xlim(0, 1.1)
    a2.set_xlabel("fraction contacted by 2 or more annotated cells")
    a2.set_title("Per partner type: of the partners lying where two or more fields overlap,\nhow many are shared?", fontsize=10)

    ks = np.arange(1, nc + 1)
    top = [t for t in by_type.type if t != RARE][:8]
    left = np.zeros(len(ks))
    for t in top + ["other"]:
        g = conv[conv.type == t] if t != "other" else conv[~conv.type.isin(top)]
        h = np.array([(g.n_cells == k).sum() for k in ks], float)
        a3.bar(ks, h, bottom=left, color=tcols.get(t, "#bbbbbb") if t != "other" else "#bbbbbb", label=t, edgecolor="white", lw=0.4)
        left += h
    for k, v in zip(ks, left):
        a3.text(k, v, f"{int(v)}", ha="center", va="bottom", fontsize=8)
    a3.set_yscale("symlog", linthresh=10)
    a3.set_ylim(0, max(left.max(), 1) * 3)
    a3.set_xticks(ks); a3.set_xlabel("number of annotated cells contacting the partner")
    a3.set_ylabel("partner cells")
    a3.set_title("Convergence: partners contacted by 1, 2, … of the ticked cells", fontsize=10)
    a3.legend(fontsize=7)
    return fig
