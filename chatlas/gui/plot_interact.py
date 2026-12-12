"""Hover labels and cell on/off toggles for matplotlib figures in ChATlas windows.

Figures tag their artists; PlotDialog switches the interaction on for any figure:
  hover_points(artist, labels)  – a label per point of a scatter (shown when the mouse is over it)
  hover_grid(image, labels)     – a label per cell of an imshow grid
  cell_of(artist, cell)         – the artist belongs to this annotated cell (hidden/shown with it)
  cell_legend(fig, handles)     – legend entries that hide/show their cell's artists when clicked
"""
import numpy as np


def hover_points(artist, labels):
    artist._hover = list(labels)
    return artist


def hover_grid(image, labels):
    image._hover_grid = np.asarray(labels, dtype=object)
    return image


def cell_of(artist, cell):
    artist._cell = cell
    return artist


def cell_legend(fig, handles, cells, title="annotated cells (click to hide/show)", **kw):
    """A figure legend of the annotated cells; clicking an entry hides or shows that cell everywhere in the figure."""
    leg = fig.legend(handles=handles, title=title, fontsize=8, title_fontsize=8, **kw)
    fig._cell_legend = {}
    for h, t, c in zip(leg.legend_handles, leg.get_texts(), cells):
        for a in (h, t):
            a.set_picker(6)
            fig._cell_legend[a] = (c, h, t)
    return leg


def enable(fig, canvas):
    """Switch on hover labels and cell toggles for whatever the figure tagged."""
    notes = {}

    def note_for(ax):
        if ax not in notes:
            n = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points", fontsize=8, zorder=100,
                            bbox=dict(boxstyle="round,pad=0.3", fc="#ffffe8", ec="#888888", alpha=0.95),
                            annotation_clip=False)
            n.set_visible(False)
            notes[ax] = n
        return notes[ax]

    def tagged(ax):
        return [a for a in ax.get_children() if (getattr(a, "_hover", None) is not None or
                                                 getattr(a, "_hover_grid", None) is not None) and a.get_visible()]

    if not any(tagged(ax) for ax in fig.axes) and not getattr(fig, "_cell_legend", None):
        return

    def on_move(ev):
        changed = False
        for ax, n in list(notes.items()):
            if ev.inaxes is not ax and n.get_visible():
                n.set_visible(False); changed = True
        if ev.inaxes is not None:
            ax = ev.inaxes
            text, xy = None, None
            for a in tagged(ax):
                if getattr(a, "_hover_grid", None) is not None and ev.xdata is not None:
                    g = a._hover_grid
                    j, i = int(round(ev.xdata)), int(round(ev.ydata))
                    if 0 <= i < g.shape[0] and 0 <= j < g.shape[1] and g[i, j]:
                        text, xy = g[i, j], (ev.xdata, ev.ydata)
                elif getattr(a, "_hover", None) is not None:
                    hit, info = a.contains(ev)
                    if hit and len(info.get("ind", [])):
                        k = int(info["ind"][0])
                        if k < len(a._hover):
                            text, xy = a._hover[k], a.get_offsets()[k]
                if text:
                    break
            n = note_for(ax)
            if text:
                n.xy = xy
                n.set_text(text)
                # keep the label inside the figure: flip it to the left/below near the right/top edge
                bb = ax.get_window_extent()
                n.set_position((-12 if ev.x > bb.x0 + 0.7 * bb.width else 12, -12 if ev.y > bb.y0 + 0.8 * bb.height else 12))
                n.set_ha("right" if ev.x > bb.x0 + 0.7 * bb.width else "left")
                n.set_va("top" if ev.y > bb.y0 + 0.8 * bb.height else "bottom")
                n.set_visible(True); changed = True
            elif n.get_visible():
                n.set_visible(False); changed = True
        if changed:
            canvas.draw_idle()

    def on_pick(ev):
        hit = getattr(fig, "_cell_legend", {}).get(ev.artist)
        if hit is None:
            return
        cell, h, t = hit
        arts = [a for ax in fig.axes for a in ax.get_children() if getattr(a, "_cell", None) == cell]
        if not arts:
            return
        on = not arts[0].get_visible()
        for a in arts:
            a.set_visible(on)
        h.set_alpha(1.0 if on else 0.2)
        t.set_alpha(1.0 if on else 0.35)
        canvas.draw_idle()

    canvas.mpl_connect("motion_notify_event", on_move)
    canvas.mpl_connect("pick_event", on_pick)
    fig._interact = (on_move, on_pick)          # keep the callbacks alive with the figure
