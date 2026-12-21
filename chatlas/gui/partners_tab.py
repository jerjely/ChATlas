"""Tab 1: synapse partners of an annotated cell."""
import os

import numpy as np
import pandas as pd
from qtpy import QtCore, QtGui, QtWidgets

from ..core.chat import profile_bins
from ..core.partners import distances_from, parse_state, run_partner_pipeline
from .common import CLASS_COLORS, TableFilter, class_group, CLASS_GROUPS, ClassTypePicker, hrow, make_table, ngl_open, PlotDialog, run_in_thread, type_colors
from .colors import STORE
from .plots import depth_figure, distance_figure, path_vs_straight_figure, polar_figure
from .viewer import Viewer3D


class PartnersTab(QtWidgets.QWidget):
    def __init__(self, ctx, log, parent=None):
        super().__init__(parent)
        self.ctx, self.log = ctx, log
        self.parsed = None
        self.R = None
        self.A = None
        self.colors = {}
        self.loaded_partner_types = set()
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        lay = QtWidgets.QHBoxLayout(self)
        lay.addWidget(split)

        # left controls
        left = QtWidgets.QWidget()
        L = QtWidgets.QVBoxLayout(left)
        g1 = QtWidgets.QGroupBox("1 · Annotations")
        l1 = QtWidgets.QVBoxLayout(g1)
        self.btn_load = QtWidgets.QPushButton("Load Neuroglancer state…")
        self.btn_load.setToolTip("A .txt / .json file with the Neuroglancer JSON state (e.g. copied from an email).\n"
                                 "Line annotations: one end on the target cell, the other on a partner.")
        self.lbl_state = QtWidgets.QLabel("no state loaded")
        self.lbl_state.setWordWrap(True)
        self.btn_run = QtWidgets.QPushButton("Analyse partners")
        self.btn_run.setObjectName("primary")
        self.btn_run.setEnabled(False)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.prog = QtWidgets.QProgressBar()
        self.prog_lbl = QtWidgets.QLabel("")
        for w in (self.btn_load, self.lbl_state, hrow(self.btn_run, self.btn_cancel), self.prog, self.prog_lbl):
            l1.addWidget(w)
        L.addWidget(g1)

        g2 = QtWidgets.QGroupBox("2 · Partner types")
        l2 = QtWidgets.QVBoxLayout(g2)
        self.types = QtWidgets.QListWidget()
        self.types.setMinimumHeight(220)
        b_all, b_none = QtWidgets.QPushButton("All"), QtWidgets.QPushButton("None")
        self.btn_groups = {}
        for g in CLASS_GROUPS:
            b = QtWidgets.QPushButton(g)
            b.setToolTip(f"Tick / untick all {g} partner types" if g != "other" else
                         "Tick / untick all other partner types (unclassified, not in the tables, …)")
            b.clicked.connect(lambda _=False, g=g: self._toggle_group(g))
            self.btn_groups[g] = b
        self.chk_target = QtWidgets.QCheckBox("Target cell mesh"); self.chk_target.setChecked(True)
        self.chk_surf = QtWidgets.QCheckBox("ChAT surfaces"); self.chk_surf.setChecked(True)
        self.chk_points = QtWidgets.QCheckBox("Annotation points"); self.chk_points.setChecked(True)
        self.chk_hover = QtWidgets.QCheckBox("Hover labels"); self.chk_hover.setChecked(True)
        self.btn_meshes = QtWidgets.QPushButton("Load partner meshes (checked types)")
        self.btn_meshes.setEnabled(False)
        self.btn_ngl = QtWidgets.QPushButton("Open checked types in Neuroglancer")
        self.btn_spatial = QtWidgets.QPushButton("Spatial pattern in x–y (checked types)…")
        self.btn_spatial.setToolTip("Do the partners of each type cluster in the retinal plane, or form an even mosaic?\n"
                                    "Tests the contacts on the target and the partner somata against random partners.")
        self.cb_mix_a, self.cb_mix_b = ClassTypePicker(), ClassTypePicker()
        self.btn_mix = QtWidgets.QPushButton("Two types: mixed or segregated?…")
        self.btn_mix.setToolTip("Are the contacts of type A and type B intermixed (alternating, both at every input site)\n"
                                "or segregated into patches? Positions stay fixed, A/B labels are shuffled 999 times.")
        self.btn_ngl.setEnabled(False)
        self.btn_spatial.setEnabled(False)
        self.btn_mix.setEnabled(False)
        self.btn_schema = QtWidgets.QPushButton("Network schematic, side view (checked types)…")
        self.btn_schema.setToolTip("Cartoon of the target cell and one cell per partner type at its measured ChAT depth.\n"
                                   "Save it as SVG or PDF from the window's save button to edit it further.")
        self.btn_schema.setEnabled(False)
        for w in (self.types, hrow(b_all, b_none, *self.btn_groups.values(), None), self.chk_target, self.chk_surf, self.chk_points, self.chk_hover, self.btn_meshes, self.btn_ngl, self.btn_spatial,
                  hrow("A", self.cb_mix_a), hrow("B", self.cb_mix_b), self.btn_mix, self.btn_schema):
            l2.addWidget(w)
        L.addWidget(g2)

        g3 = QtWidgets.QGroupBox("3 · Distance from soma / primary dendrite")
        l3 = QtWidgets.QVBoxLayout(g3)
        self.btn_pick = QtWidgets.QPushButton("Pick origin on the target cell (click in 3D)")
        self.ed_origin = QtWidgets.QLineEdit()
        self.ed_origin.setPlaceholderText("or type voxel x, y, z (Neuroglancer)")
        self.btn_set = QtWidgets.QPushButton("Set")
        self.lbl_origin = QtWidgets.QLabel("origin: not set")
        self.cb_metric = QtWidgets.QComboBox()
        self.cb_metric.addItems(["straight line in 3D", "along the cell (path through the arbor)"])
        self.lbl_path = QtWidgets.QLabel("")
        self.lbl_path.setWordWrap(True)
        self.btn_dist = QtWidgets.QPushButton("Distance plots…")
        self.btn_depth = QtWidgets.QPushButton("Depth plots…")
        self.btn_export = QtWidgets.QPushButton("Export tables…")
        for w in (self.btn_pick, hrow(self.ed_origin, self.btn_set), self.lbl_origin, hrow("distance", self.cb_metric), self.lbl_path,
                  self.btn_dist, self.btn_depth, self.btn_export):
            l3.addWidget(w)
        for b in (self.btn_pick, self.btn_set, self.btn_dist, self.btn_depth, self.btn_export):
            b.setEnabled(False)
        L.addWidget(g3)
        L.addStretch(1)
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(left); scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(330)
        split.addWidget(scroll)

        # right: viewer + table
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.viewer = Viewer3D()
        right.addWidget(self.viewer)
        self.table, self.model = make_table()
        self.model.check_col = "3D"
        self.tfilter = TableFilter(self.model, "class", "best_type", show_selected=self.show_selected)
        self.hidden = set()                      # partner cells unticked in the table's 3D column
        self.model.checkToggled.connect(self._row_visible)
        self.table.color_handler = lambda rid: self._color_cell(rid)
        self.viewer.visibilityChanged.connect(self._hidden_in_3d)
        self.viewer.menu_extra = self._mesh_menu_extra
        box = QtWidgets.QWidget(); vb = QtWidgets.QVBoxLayout(box); vb.setContentsMargins(0, 0, 0, 0)
        self.lbl_sel = QtWidgets.QLabel("click a partner, then:")
        self.btn_syn_em = QtWidgets.QPushButton("Its synapses in the EM… (double-click)")
        self.btn_syn_ngl = QtWidgets.QPushButton("Its synapses in Neuroglancer")
        for b in (self.btn_syn_em, self.btn_syn_ngl):
            b.setEnabled(False)
        self.btn_syn_em.clicked.connect(lambda: self.show_partner_synapses())
        self.btn_syn_ngl.clicked.connect(lambda: self.partner_synapses_ngl())
        vb.addWidget(self.tfilter); vb.addWidget(self.table)
        sel = QtWidgets.QHBoxLayout(); sel.addWidget(self.lbl_sel, 1); sel.addWidget(self.btn_syn_em); sel.addWidget(self.btn_syn_ngl)
        vb.addLayout(sel)
        self.sel_partner = None
        right.addWidget(box)
        right.setSizes([650, 250])
        split.addWidget(right)
        split.setSizes([340, 1100])

        # signals
        self.btn_load.clicked.connect(self.load_state)
        self.btn_run.clicked.connect(self.run)
        self.btn_cancel.clicked.connect(self.cancel)
        b_all.clicked.connect(lambda: self._check_all(True))
        b_none.clicked.connect(lambda: self._check_all(False))
        self.types.itemChanged.connect(self._type_toggled)
        self.chk_target.toggled.connect(lambda v: self.viewer.set_group_visible("target", v))
        self.chk_surf.toggled.connect(lambda v: self.viewer.set_group_visible("surfaces", v))
        self.chk_points.toggled.connect(lambda v: self._apply_visibility())
        self.btn_meshes.clicked.connect(self.load_partner_meshes)
        self.btn_ngl.clicked.connect(self.open_ngl)
        self.btn_spatial.clicked.connect(self.show_spatial)
        self.types.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.types.customContextMenuRequested.connect(self._type_menu)
        self.types.setToolTip("Tick to show; right-click a type to change its colour")
        self.btn_mix.clicked.connect(self.show_mixing)
        self.btn_schema.clicked.connect(self.show_schematic)
        self.chk_hover.toggled.connect(lambda v: setattr(self.viewer, "hover_enabled", v))
        self.btn_pick.clicked.connect(self.start_pick)
        self.viewer.picked.connect(self.on_picked)
        self.btn_set.clicked.connect(self.set_origin_text)
        self.btn_dist.clicked.connect(self.show_distance)
        self.cb_metric.currentIndexChanged.connect(lambda i: self._ensure_path() if i == 1 else None)
        self.btn_depth.clicked.connect(self.show_depth)
        self.btn_export.clicked.connect(self.export)
        self.table.clicked.connect(self.row_clicked)
        self.table.doubleClicked.connect(lambda idx: (self.row_clicked(idx), self.show_partner_synapses()))

    # ------------------------------------------------------------------ steps
    def load_state(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Neuroglancer state", "", "State (*.txt *.json);;All files (*)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                self.parsed = parse_state(f.read())
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Could not read state", str(e))
            return
        self.state_path = path
        p = self.parsed
        segs = p["segments"]
        seg_txt = ", ".join(map(str, segs)) if len(segs) <= 3 else f"{len(segs)} selected (not used for the analysis)"
        self.lbl_state.setText(f"<b>{os.path.basename(path)}</b><br>{len(p['lines'])} line annotations "
                               f"(layer '{p['layer']}')<br>segments in link: {seg_txt or '-'}")
        self.lbl_state.setToolTip(", ".join(map(str, segs)))
        self.btn_run.setEnabled(len(p["lines"]) > 0)
        self.log(f"loaded state {path}: {len(p['lines'])} line annotations")
        # analysed before with exactly these lines: show that result straight away
        from ..core import partner_cache
        R, when = partner_cache.load_result(partner_cache.result_key(p, self.ctx.settings)) if len(p["lines"]) else (None, None)
        if R is not None:
            self.lbl_state.setText(self.lbl_state.text() + f"<br><i>analysis from {when} loaded — "
                                   "'Analyse again' redoes it with the current cell-type tables</i>")
            self.log(f"these lines were analysed on {when}: results loaded from the cache")
            self.btn_run.setText("Analyse again")
            self.on_done(R)
        else:
            self.btn_run.setText("Analyse partners")

    def run(self):
        self.btn_run.setEnabled(False); self.btn_cancel.setEnabled(True)
        self.ctx.cave.refresh_time()
        from ..core import partner_cache

        def job(log, progress, cancelled):
            # fresh analysis (line ends already looked up and fitted ChAT surfaces are reused from the cache)
            return partner_cache.analyse(self.parsed, self.ctx.cave, self.ctx.meshes, self.ctx.settings, log=log,
                                         progress=progress, cancelled=cancelled, reuse=False)[0]
        self.worker = run_in_thread(self, job, self.on_done, self.on_fail, self.on_progress, self.log)

    def cancel(self):
        if getattr(self, "worker", None):
            self.worker.cancel()
            self.log("cancelling…")

    def on_progress(self, i, n, msg):
        self.prog.setMaximum(n if n > 0 else 0)
        self.prog.setValue(i)
        self.prog_lbl.setText(msg)

    def on_fail(self, msg):
        self.btn_run.setEnabled(True); self.btn_cancel.setEnabled(False)
        self.btn_meshes.setEnabled(True); self.tfilter.b_show.setEnabled(True)
        self.prog.setMaximum(1); self.prog.setValue(0); self.prog_lbl.setText("failed")
        self.log("ERROR: " + msg.splitlines()[0])
        QtWidgets.QMessageBox.critical(self, "Analysis failed", msg[:3000])

    def on_done(self, R):
        self.R, self.A = R, None
        self.graph = None
        self.btn_run.setEnabled(True); self.btn_cancel.setEnabled(False)
        self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText("done")
        P = R.partners
        cnt = P.groupby("best_type").agg(cells=("root_id", "size"), annotations=("n_annotations", "sum"),
                                         cls=("class", lambda s: s.mode()[0])).sort_values("annotations", ascending=False)
        self.type_order = list(cnt.index)
        self.colors = type_colors(self.type_order)
        self.types.blockSignals(True)
        self.types.clear()
        for t, r in cnt.iterrows():
            it = QtWidgets.QListWidgetItem(f"{t}   [{r.cls}]   {r.cells} cells · {r.annotations} ann.")
            it.setData(QtCore.Qt.UserRole, t)
            it.setData(QtCore.Qt.UserRole + 1, "other" if t in ("unknown", "no partner") else class_group(r.cls))
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked)
            it.setForeground(QtGui_color(self.colors[t]))
            self.types.addItem(it)
        self.types.blockSignals(False)
        cols = ["root_id", "best_type", "class", "source", "n_annotations", "inputs", "outputs", "label", "auto_type", "predicted", "p", "median", "term_diam_um", "qc"]
        T = P[[c for c in cols if c in P]].copy()
        T.insert(0, "3D", True)
        self.hidden = set()
        self.model.set(T)
        self.tfilter.refresh()
        self.draw_scene()
        mix = [(t, r.cls, r.cells) for t, r in cnt.iterrows() if t not in ("unknown", "no partner")]
        mix_types = [m[0] for m in mix]
        for cb in (self.cb_mix_a, self.cb_mix_b):
            cb.set_types(mix, keep=False)
        da = "t3a" if "t3a" in mix_types else (mix_types[0] if mix_types else "")
        db = "t3b" if "t3b" in mix_types else next((t for t in mix_types if t != da), "")
        self.cb_mix_a.set_current(da); self.cb_mix_b.set_current(db)
        self.mixing = None
        for b in (self.btn_meshes, self.btn_ngl, self.btn_spatial, self.btn_mix, self.btn_schema, self.btn_pick, self.btn_set, self.btn_depth, self.btn_export):
            b.setEnabled(True)
        self.spatial = None
        acc = "" if np.isnan(R.cv_accuracy) else f", classifier CV accuracy {R.cv_accuracy:.0%}"
        self.log(f"partners: {len(P)}, types: {len(self.type_order)}{acc}")
        try:                                  # keep it for Compare cells
            from ..core import pooled
            src = getattr(self, "state_path", None)
            pooled.save_result(pooled.slim_result(R, self.ctx.settings, source=src,
                                                  coverage=pooled.session_coverage(src) if src else {}))
        except Exception as e:
            self.log(f"(could not keep this cell for Compare cells: {e})")

    # ------------------------------------------------------------------ scene
    def draw_scene(self):
        R, s, v = self.R, self.ctx.settings, self.viewer
        v.clear()
        self.loaded_partner_types = set()
        uvw = R.syn_uvw
        pad = 25
        grid = R.frame.surface_grid(uvw[:, 0].min() - pad, uvw[:, 0].max() + pad, uvw[:, 1].min() - pad, uvw[:, 1].max() + pad, n=140)
        v.add_surface("OFF", *grid["OFF"], color=STORE.get("off_surface"), group="surfaces", label="OFF ChAT band", opacity=0.25)
        v.add_surface("ON", *grid["ON"], color=STORE.get("on_surface"), group="surfaces", label="ON ChAT band", opacity=0.25)
        if self.ctx.meshes.has(R.target):
            tv, tf = self.ctx.meshes.simplified(R.target, s.faces_target)
            v.add_mesh("target", R.frame.to_uvw(tv), tf, STORE.get("target"), group="target", label=f"target cell {R.target}", opacity=0.55)
        a = R.ann[R.ann.partner != 0]
        for t in self.type_order:
            m = (a.best_type == t).to_numpy()
            if not m.any():
                continue
            sub = a[m]
            labs = [f"{t} · partner {p} · depth {d:.2f}" for p, d in zip(sub.partner, sub.syn_depth)]
            v.add_points(f"ann:{t}", uvw[a.index[m]], self.colors[t], group=f"ann:{t}", labels=labs, size=9)
        v.reset_view(depth_axis=(0, 0, 1))
        self._apply_visibility()

    def _checked_types(self):
        out = []
        for i in range(self.types.count()):
            it = self.types.item(i)
            if it.checkState() == QtCore.Qt.Checked:
                out.append(it.data(QtCore.Qt.UserRole))
        return out

    def _row_visible(self, rid, on):
        """The table's 3D tick box: show or hide that partner cell's mesh (if loaded)."""
        rid = int(rid)
        (self.hidden.discard if on else self.hidden.add)(rid)
        t = self.R.partners.set_index("root_id").best_type.get(rid) if self.R is not None else None
        type_on = t in set(self._checked_types()) if t is not None else True
        self.viewer.set_visible(f"p:{rid}", on and type_on)
        self.viewer.render()

    def _hidden_in_3d(self, key, on):
        if key.startswith("p:") and not on:
            rid = int(key[2:])
            self.hidden.add(rid)
            self.model.set_checked_key(rid, False)
            self.tfilter.update_count()

    def _color_cell(self, rid):
        if f"p:{rid}" not in self.viewer.items:
            QtWidgets.QMessageBox.information(self, "Not in 3D", "Tick the cell and click 'Show selected in 3D' first.")
            return
        self.viewer.pick_color(f"p:{rid}", f"Colour of {rid}")

    def _mesh_menu_extra(self, key):
        """Extra 3D right-click entries: recolour the whole type of a partner cell."""
        if not key.startswith("p:") or self.R is None:
            return []
        t = self.R.partners.set_index("root_id").best_type.get(int(key[2:]))
        if t is None:
            return []

        def recolor_type():
            c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.colors.get(t, "#cccccc")), self, f"Colour of {t}")
            if c.isValid():
                STORE.set_type(t, c.name())
                self.recolor_type(t)
        return [(f"Change colour of all {t}…", recolor_type)]

    def _type_menu(self, pos):
        it = self.types.itemAt(pos)
        if it is None:
            return
        t = it.data(QtCore.Qt.UserRole)
        menu = QtWidgets.QMenu(self)
        a_pick = menu.addAction(f"Change colour of {t}…")
        a_reset = menu.addAction("Back to the automatic colour")
        a_reset.setEnabled(t in STORE.user)
        act = menu.exec(self.types.viewport().mapToGlobal(pos))
        if act is a_pick:
            c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.colors.get(t, "#cccccc")), self, f"Colour of {t}")
            if not c.isValid():
                return
            STORE.set_type(t, c.name())
        elif act is a_reset:
            STORE.reset_type(t)
        else:
            return
        self.recolor_type(t)

    def recolor_type(self, t):
        """Apply a type's (new) colour to the list, the 3D view and the A/B pickers; graphs use it when next drawn."""
        col = STORE.type_color(t)
        self.colors[t] = col
        for i in range(self.types.count()):
            it = self.types.item(i)
            if it.data(QtCore.Qt.UserRole) == t:
                it.setForeground(QtGui_color(col))
        self.viewer.set_group_color(f"mesh:{t}", col)
        self.viewer.set_group_color(f"ann:{t}", col)

    def recolor_all(self):
        if not getattr(self, "R", None):
            return
        for t in list(self.colors):
            self.recolor_type(t)
        for key, name in (("OFF", "off_surface"), ("ON", "on_surface"), ("target", "target")):
            self.viewer.set_color(key, STORE.get(name), render=False)
        self.viewer.render()

    def _toggle_group(self, g):
        """Tick all types of a class (BC / AC / RGC / other); if they are all ticked already, untick them."""
        items = [self.types.item(i) for i in range(self.types.count())
                 if self.types.item(i).data(QtCore.Qt.UserRole + 1) == g]
        if not items:
            return
        on = not all(it.checkState() == QtCore.Qt.Checked for it in items)
        self.types.blockSignals(True)
        for it in items:
            it.setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.types.blockSignals(False)
        self._apply_visibility()

    def _check_all(self, on):
        self.types.blockSignals(True)
        for i in range(self.types.count()):
            self.types.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.types.blockSignals(False)
        self._apply_visibility()

    def _type_toggled(self, item):
        self._apply_visibility()

    def _apply_visibility(self):
        if self.R is None:
            return
        checked = set(self._checked_types())
        for t in self.type_order:
            on = t in checked
            self.viewer.set_group_visible(f"ann:{t}", on and self.chk_points.isChecked())
            self.viewer.set_group_visible(f"mesh:{t}", on)
        for rid in self.hidden:                  # cells unticked in the table stay hidden
            self.viewer.set_visible(f"p:{rid}", False)
        self.viewer.render()

    def load_partner_meshes(self):
        types = [t for t in self._checked_types() if t not in self.loaded_partner_types]
        if not types:
            self.log("partner meshes for the checked types are already shown")
            return
        P = self.R.partners[self.R.partners.best_type.isin(types)]
        P = P[~P.root_id.map(lambda r: f"p:{r}" in self.viewer.items)]
        if len(P) > 300 and QtWidgets.QMessageBox.question(
                self, "Many meshes", f"{len(P)} partner meshes — this can take a while the first time. Continue?") != QtWidgets.QMessageBox.Yes:
            return
        self._load_rows(P, types)

    def show_selected(self):
        """Load the partner cells ticked in the table (not yet in 3D) and show exactly the ticked ones."""
        if self.R is None:
            return
        sel = set(int(r) for r in self.model.checked_keys())
        if not sel:
            QtWidgets.QMessageBox.information(self, "Nothing selected", "Tick the cells to show in the table's 3D column.")
        # the types of the selected cells must be ticked in the type list for them to be visible
        sel_types = set(self.R.partners[self.R.partners.root_id.isin(sel)].best_type)
        self.types.blockSignals(True)
        for i in range(self.types.count()):
            it = self.types.item(i)
            if it.data(QtCore.Qt.UserRole) in sel_types:
                it.setCheckState(QtCore.Qt.Checked)
        self.types.blockSignals(False)
        P = self.R.partners[self.R.partners.root_id.isin(sel)]
        P = P[~P.root_id.map(lambda r: f"p:{r}" in self.viewer.items)]
        if len(P) > 300 and QtWidgets.QMessageBox.question(
                self, "Many meshes", f"{len(P)} partner meshes — this can take a while the first time. Continue?") != QtWidgets.QMessageBox.Yes:
            return
        if len(P):
            self._load_rows(P, [])
        else:
            self._apply_visibility()

    def _load_rows(self, P, types):
        s = self.ctx.settings

        def job(log, progress, cancelled):
            avail = self.ctx.meshes.ensure(P.root_id, progress=progress, log=log, cancelled=cancelled)
            out = []
            for k, r in enumerate(P.itertuples()):
                if cancelled():
                    break
                if r.root_id in avail:
                    vv, ff = self.ctx.meshes.simplified(r.root_id, s.faces_per_cell)
                    out.append((r.best_type, r.root_id, r.n_annotations, vv, ff))
                progress(k + 1, len(P), "preparing partner meshes")
            return out

        self.btn_meshes.setEnabled(False)
        self.tfilter.b_show.setEnabled(False)
        run_in_thread(self, job, lambda out: self._add_partner_meshes(out, types), self.on_fail, self.on_progress, self.log)

    def _add_partner_meshes(self, out, types):
        cls = self.R.partners.set_index("root_id")["class"].to_dict()
        for t, rid, n, vv, ff in out:
            self.viewer.add_mesh(f"p:{rid}", self.R.frame.to_uvw(vv), ff, self.colors.get(t, "#cccccc"), group=f"mesh:{t}",
                                 label=f"{t} · {cls.get(rid, '')} · {rid} · {n} annotations")
        self.loaded_partner_types |= set(types)
        self.btn_meshes.setEnabled(True)
        self.tfilter.b_show.setEnabled(True)
        self._apply_visibility()
        self.viewer.render()
        self.log(f"added {len(out)} partner meshes")

    def open_ngl(self):
        types = self._checked_types()
        P = self.R.partners[self.R.partners.best_type.isin(types)]
        segs = {self.R.target: STORE.get("target")}
        segs.update({int(r.root_id): self.colors.get(r.best_type, "#cccccc") for r in P.itertuples()})
        a = self.R.ann[(self.R.ann.partner != 0) & self.R.ann.best_type.isin(types)]
        layers = []
        for t in types:
            sub = a[a.best_type == t]
            if len(sub):
                layers.append(dict(name=f"syn {t}", color=self.colors.get(t, "#ffff00"),
                                   points=sub[["sx", "sy", "sz"]].to_numpy(float),
                                   descriptions=[f"{t} | partner {p}" for p in sub.partner]))
        pos = a[["sx", "sy", "sz"]].to_numpy(float).mean(axis=0) if len(a) else None
        if len(segs) > 400:
            self.log(f"{len(segs)} cells — Neuroglancer will load them progressively")
        ngl_open(self, segs, layers, pos, layer_name="partners")

    def row_clicked(self, idx):
        df = self.model.df()
        rid = int(df.iloc[idx.row()]["root_id"])
        QtWidgets.QApplication.clipboard().setText(str(rid))
        if f"p:{rid}" in self.viewer.items:
            self.viewer.focus(f"p:{rid}")
            self.viewer.highlight(f"p:{rid}")
        else:
            a = self.R.ann[self.R.ann.partner == rid]
            if len(a):
                c = self.R.syn_uvw[a.index].mean(axis=0)
                self.viewer.plotter.set_focus(c)
                self.viewer.mark(c, color="#ffffff", key="__sel__")
        self.log(f"partner {rid} (copied to clipboard)")
        self.sel_partner = rid
        n = int((self.R.ann.partner == rid).sum())
        row = df.iloc[idx.row()]
        t = row["best_type"] if "best_type" in row else ""
        self.lbl_sel.setText(f"<b>{rid}</b> · {t} · {n} synapse{'s' if n != 1 else ''}")
        for b in (self.btn_syn_em, self.btn_syn_ngl):
            b.setEnabled(n > 0)

    def _partner_items(self, rid):
        R = self.R
        a = R.ann[R.ann.partner == rid]
        vox = np.asarray(self.ctx.settings.voxel_nm, float)
        res = getattr(R, "res_nm", None)
        if res is None and len(a):                     # results saved before 1.14.11: work it out from the site
            r0 = a.iloc[0]
            end = np.array([r0.Bx, r0.By, r0.Bz] if r0.get("target_end") == "B" else [r0.Ax, r0.Ay, r0.Az], float)
            site = np.array([r0.sx, r0.sy, r0.sz], float)
            if np.all(end != 0):
                res = site / end * vox
        items = []
        for k, r in enumerate(a.itertuples()):
            it = dict(site=(r.sx, r.sy, r.sz), label=f"{getattr(r, 'direction', '')} · line {r.annotation_id}")
            if res is not None:
                it["a"] = np.array([r.Ax, r.Ay, r.Az], float) * res / vox
                it["b"] = np.array([r.Bx, r.By, r.Bz], float) * res / vox
            items.append(it)
        # along the target: nearest-neighbour order from the first, so J walks the cell instead of jumping around
        if len(items) > 2:
            P = np.array([i["site"] for i in items], float) * vox
            order, left = [0], set(range(1, len(items)))
            while left:
                last = P[order[-1]]
                nxt = min(left, key=lambda j: float(((P[j] - last) ** 2).sum()))
                order.append(nxt); left.discard(nxt)
            items = [items[i] for i in order]
        return items

    def show_partner_synapses(self, rid=None):
        rid = rid or self.sel_partner
        if not rid:
            return
        from .synapse_viewer import SynapseViewer
        items = self._partner_items(rid)
        if not items:
            return
        t = self.R.partners.loc[self.R.partners.root_id == rid, "best_type"]
        title = f"Synapses of {rid} ({t.iloc[0] if len(t) else '?'}) with the target"
        dlg = SynapseViewer(self, items, self.ctx.cave, self.ctx.settings.voxel_nm, self.R.target, rid, title,
                            ngl_cb=lambda it: self.partner_synapses_ngl(rid, at=it["site"]))
        dlg.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dlg.show()
        self.log(f"synapses of {rid}: {len(items)} (J/K to move, ↑/↓ sections)")

    def partner_synapses_ngl(self, rid=None, at=None):
        rid = rid or self.sel_partner
        if not rid:
            return
        items = self._partner_items(rid)
        if not items:
            return
        t = self.R.partners.loc[self.R.partners.root_id == rid, "best_type"]
        t = t.iloc[0] if len(t) else "partner"
        segs = {self.R.target: STORE.get("target"), rid: self.colors.get(t, "#ff4fd8")}
        layers = [dict(name=f"synapses {rid}", color="#ffff00",
                       points=np.array([i["site"] for i in items], float),
                       descriptions=[f"{k + 1}/{len(items)} {i['label']}" for k, i in enumerate(items)])]
        ngl_open(self, segs, layers, at if at is not None else items[0]["site"], layer_name="target + partner", zoom=1.0)

    # ------------------------------------------------------------------ distances
    def start_pick(self):
        if "target" not in self.viewer.items:
            QtWidgets.QMessageBox.information(self, "No target mesh", "The target cell mesh is not loaded.")
            return
        self.chk_target.setChecked(True)
        self.viewer.start_pick(["target"])
        self.log("click on the target cell where the primary dendrite leaves the soma…")

    def on_picked(self, pos_uvw):
        s = self.ctx.settings
        um = self.R.frame.from_uvw(np.asarray(pos_uvw)[None, :])[0]
        vox = um * 1000 / np.asarray(s.voxel_nm, float)
        self.ed_origin.setText(f"{vox[0]:.0f}, {vox[1]:.0f}, {vox[2]:.0f}")
        self.set_origin(vox)

    def set_origin_text(self):
        try:
            vox = [float(x) for x in self.ed_origin.text().replace(";", ",").split(",")]
            assert len(vox) == 3
        except Exception:
            QtWidgets.QMessageBox.warning(self, "Origin", "Enter three numbers: x, y, z (Neuroglancer voxels).")
            return
        s = self.ctx.settings
        um = np.asarray(vox) * np.asarray(s.voxel_nm, float) / 1000
        self.viewer.mark(self.R.frame.to_uvw(um[None, :])[0])
        self.set_origin(vox)

    def set_origin(self, vox):
        self.origin_vox = np.asarray(vox, float)
        self.A = distances_from(self.R, self.origin_vox, self.ctx.settings)
        a = self.A[self.A.partner != 0]
        self.lbl_origin.setText(f"origin voxel {self.origin_vox.round(0).astype(int).tolist()}<br>"
                                f"annotation distances {a.dist3d_um.min():.0f}–{a.dist3d_um.max():.0f} µm (median {a.dist3d_um.median():.0f})")
        self.btn_dist.setEnabled(True)
        self.log(f"origin set at voxel {self.origin_vox.round(0).astype(int).tolist()}")
        if self.cb_metric.currentIndex() == 1:
            self._ensure_path()

    # ------------------------------------------------------------------ path distances
    def _ensure_path(self):
        if self.A is None:
            self.lbl_path.setText("set the origin first")
            return
        if "dist_path_um" in self.A:
            return
        from ..core.paths import build_arbor_graph
        s, R = self.ctx.settings, self.R
        vox = np.asarray(s.voxel_nm, float)
        o_um = self.origin_vox * vox / 1000
        t_um = self.A[["sx", "sy", "sz"]].to_numpy(float) * vox / 1000
        graph = getattr(self, "graph", None)

        def job(log, progress, cancelled):
            progress(0, 0, "building the arbor graph of the target cell")
            g = graph or build_arbor_graph(self.ctx.cave, self.ctx.meshes, R.target, s, log=log)
            progress(0, 0, "computing path distances")
            path, snap = g.distances(o_um, t_um)
            return g, path, snap

        self.lbl_path.setText("computing path distances…")
        self.btn_dist.setEnabled(False)
        run_in_thread(self, job, self._path_done, self.on_fail, self.on_progress, self.log)

    def _path_done(self, res):
        g, path, snap = res
        self.graph = g
        self.A["dist_path_um"] = path
        self.A["snap_um"] = snap
        a = self.A[self.A.partner != 0]
        ok = a.dist_path_um.notna()
        ratio = (a.dist_path_um / a.dist3d_um.clip(lower=1))[ok]
        self.lbl_path.setText(f"path distances: {g.source}, {ok.mean():.0%} of annotations connected to the origin, "
                              f"median snap {np.nanmedian(a.snap_um):.1f} µm"
                              + (f", median path/straight {ratio.median():.2f}" if ok.any() else
                                 " — no annotation is connected to the origin (fragmented cell?)"))
        self.btn_dist.setEnabled(True)
        self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText("path distances ready")
        if (~ok).any():
            self.log(f"{int((~ok).sum())} annotations sit on pieces not connected to the origin (no path; left out)")

    def show_distance(self):
        types = self._checked_types()
        path = self.cb_metric.currentIndex() == 1
        if path and "dist_path_um" not in self.A:
            self._ensure_path()
            return
        col, label = ("dist_path_um", "path distance along the cell (µm)") if path else ("dist3d_um", "3D distance from origin (µm)")
        fig, order = distance_figure(self.A, self.colors, types, col=col, label=label)
        PlotDialog(fig, f"Distance from origin by partner type — {'along the cell' if path else 'straight line'}", self).show()
        PlotDialog(polar_figure(self.A, self.colors, order), "Direction and distance by partner type", self).show()
        if path:
            PlotDialog(path_vs_straight_figure(self.A, self.colors, types), "Path vs straight distance", self).show()
        from scipy.stats import ks_2samp
        a = self.A[self.A.partner != 0].dropna(subset=[col])
        rows = []
        for t in order:
            d_in, d_out = a[a.best_type == t][col], a[a.best_type != t][col]
            p = ks_2samp(d_in, d_out).pvalue if len(d_in) >= 3 else np.nan
            rows.append(f"{t:30s} n={len(d_in):4d}  median {d_in.median():7.1f} µm  KS p={p:.3g}  (Bonferroni {min(1, p * len(order)):.3g})")
        self.log("distance per type (KS test vs all other annotations):\n" + "\n".join(rows))

    def _soma_origin_uv(self):
        """Origin for centre/periphery and direction: the picked origin, else the target's soma from the tables."""
        R, s = self.R, self.ctx.settings
        vox_nm = np.asarray(s.voxel_nm, float)
        if getattr(self, "origin_vox", None) is not None:
            return R.frame.to_uvw((self.origin_vox * vox_nm / 1000)[None, :])[0], "picked origin"
        row = R.labels[R.labels.root_id == R.target].dropna(subset=["x", "y", "z"])
        if len(row):
            xyz = row[["x", "y", "z"]].to_numpy(float)[0]
            return R.frame.to_uvw((xyz * vox_nm / 1000)[None, :])[0], "target soma from the cell-type table"
        return None, ""

    def show_spatial(self):
        from ..core import spatial
        from .plots import orientation_figure, radial_figure, spatial_l_figure, spatial_maps_figure
        R, s = self.R, self.ctx.settings
        types = [t for t in self._checked_types() if t not in ("unknown", "no partner")]
        if not types:
            QtWidgets.QMessageBox.information(self, "Spatial pattern", "Tick at least one partner type.")
            return
        tuv = getattr(R, "target_uvw", None)
        if tuv is None or not len(tuv):
            tuv = R.frame.to_uvw(self.ctx.meshes.sample(R.target, s.samples_per_um2_cell)) if (self.ctx.meshes.has(R.target) or self.ctx.meshes.has_points(R.target, s.samples_per_um2_cell)) else np.empty((0, 3))
            R.target_uvw = tuv
        origin, origin_src = self._soma_origin_uv()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            arb = spatial.dendrite_points(tuv, R.frame, s)       # no axon: it makes no synapses and has no 'field'
            if len(arb) < len(tuv):
                self.log(f"spatial pattern: target arbor in the IPL only ({len(tuv) - len(arb):,} of {len(tuv):,} "
                         "surface points left out: axon and soma)")
            summary, details, contacts = spatial.analyse(R, arb[:, :2], s.voxel_nm, types=types)
            radial = None
            if origin is not None and len(summary):
                radial = spatial.radial_orientation(contacts, origin[:2], arb[:, :2], types)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not len(summary):
            QtWidgets.QMessageBox.information(self, "Spatial pattern", "No partner types to test.")
            return
        order = [t for t in self.type_order if t in details]
        PlotDialog(spatial_maps_figure(summary, details, arb[:, :2], self.colors, order,
                                       origin=None if origin is None else origin[:2]), "Partners in the retinal plane", self).show()
        if any("L" in d for d in details.values()):
            PlotDialog(spatial_l_figure(details, self.colors, order), "Clustering scale of contacts (L function)", self).show()
        table = summary[["type", "partners", "contacts", "somata_in_mosaic", "fraction_contacted"]].copy()
        if radial is not None:
            S, C, ext = radial
            PlotDialog(radial_figure(S, C, ext, self.colors, order), "Centre vs periphery by partner type", self).show()
            PlotDialog(orientation_figure(S, C, ext, self.colors, order), "Direction / orientation by partner type", self).show()
            table = S[["type", "partners", "median_r_um", "centre_periphery", "orientation"]].merge(
                table.drop(columns="partners"), on="type", how="left")
            self.log(f"centre/periphery and direction measured from the {origin_src}; field radius (95 % of arbor) {ext['r_field']:.0f} µm")
        else:
            S = C = None
            self.log("centre/periphery and direction skipped: set an origin (section 3) on the soma first")
        self.spatial = (summary, contacts, S, C)
        SummaryDialog(table, "Spatial pattern per partner type", self).show()
        self.log("spatial pattern per type (999 random draws; Bonferroni-corrected verdicts, full p-values in Export tables):\n"
                 + table.to_string(index=False))

    def show_mixing(self):
        from ..core import spatial
        from .plots import two_type_figure
        R, s = self.R, self.ctx.settings
        a, b = self.cb_mix_a.current_type(), self.cb_mix_b.current_type()
        if not a or not b or a == b:
            QtWidgets.QMessageBox.information(self, "Two types", "Choose two different partner types.")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            o = spatial.two_type_mixing(spatial.partner_contacts(R, s.voxel_nm), a, b)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        tuv = getattr(R, "target_uvw", None)
        if tuv is not None and len(tuv):
            tuv = spatial.dendrite_points(tuv, R.frame, s)
        PlotDialog(two_type_figure(o, self.colors, None if tuv is None else tuv[:, :2]), f"{a} vs {b}: mixed or segregated?", self).show()
        if "same_nn" not in o:
            self.log(f"{a} vs {b}: {o['verdict']}")
            return
        keys = ["type_a", "type_b", "n_a", "n_b", "verdict", "same_nn", "same_nn_null", "p_segregated", "p_intermixed",
                "dist_a_to_b_um", "dist_a_to_b_null_um", "p_a_near_b", "p_a_far_from_b",
                "dist_b_to_a_um", "dist_b_to_a_null_um", "p_b_near_a", "p_b_far_from_a",
                "site_radius", "n_sites", "n_sites_mixed", "n_single_contacts"]
        row = {k: o[k] for k in keys}
        for r, f_, lo, hi, pm, pl in zip(o["radii"], o["mixed_frac"], o["mixed_lo"], o["mixed_hi"], o["p_more_mixed"], o["p_less_mixed"]):
            row[f"mixed_sites_{r:g}um"] = f_
            row[f"mixed_sites_{r:g}um_random95"] = f"{lo:.2f}-{hi:.2f}"
            row[f"p_more_mixed_{r:g}um"] = pm
            row[f"p_less_mixed_{r:g}um"] = pl
        self.mixing = pd.DataFrame([row]) if self.mixing is None else pd.concat([self.mixing, pd.DataFrame([row])], ignore_index=True)
        self.log(f"{a} ({o['n_a']}) vs {b} ({o['n_b']}) — {o['verdict']}\n"
                 f"  same-type nearest neighbour {o['same_nn']:.0%} (random {o['same_nn_null']:.0%}); p segregated {o['p_segregated']:.3g}, intermixed {o['p_intermixed']:.3g}\n"
                 f"  {a}→nearest {b} {o['dist_a_to_b_um']:.1f} µm (random {o['dist_a_to_b_null_um']:.1f}, p closer {o['p_a_near_b']:.3g}); "
                 f"{b}→nearest {a} {o['dist_b_to_a_um']:.1f} µm (random {o['dist_b_to_a_null_um']:.1f}, p closer {o['p_b_near_a']:.3g})\n"
                 f"  sites (gaps ≤ {o['site_radius']:g} µm): {o['n_sites_mixed']}/{o['n_sites']} have both types; "
                 f"{o['n_single_contacts']} contacts stand alone")

    def show_schematic(self):
        from .plots import network_schematic_figure, network_table
        types = [t for t in self._checked_types() if t not in ("no partner",)]
        if not types:
            QtWidgets.QMessageBox.information(self, "Network schematic", "Tick at least one partner type.")
            return
        R = self.R
        fig = network_schematic_figure(R, self.colors, types, self.ctx.settings, target_name=f"target {R.target}")
        PlotDialog(fig, "Network schematic (side view)", self).show()
        self.network = network_table(R, types)
        self.log("network schematic: " + ", ".join(f"{r.type} {r.synapses} syn @ {r.syn_depth:.2f}" for r in self.network.itertuples()))

    def show_depth(self):
        s = self.ctx.settings
        edges, centres, _ = profile_bins(s)
        fig = depth_figure(self.R, self.colors, self._checked_types(), s, (edges, centres))
        PlotDialog(fig, "ChAT depth of annotations", self).show()

    def export(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Export to folder", self.ctx.settings.output_dir)
        if not d:
            return
        self.R.partners.to_csv(os.path.join(d, "partners.csv"), index=False)
        (self.A if self.A is not None else self.R.ann).to_csv(os.path.join(d, "annotations.csv"), index=False)
        if self.R.cv_report:
            with open(os.path.join(d, "classifier_report.txt"), "w") as f:
                f.write(f"cross-validated accuracy: {self.R.cv_accuracy:.3f}\n\n{self.R.cv_report}")
        if getattr(self, "spatial", None) is not None:
            summary, contacts, S, C = self.spatial
            summary.to_csv(os.path.join(d, "spatial_clustering.csv"), index=False)
            (C if C is not None else contacts).to_csv(os.path.join(d, "partner_contacts_xy.csv"), index=False)
            if S is not None:
                S.to_csv(os.path.join(d, "spatial_centre_orientation.csv"), index=False)
        if getattr(self, "network", None) is not None:
            self.network.to_csv(os.path.join(d, "network_schematic_table.csv"), index=False)
        if getattr(self, "mixing", None) is not None:
            self.mixing.to_csv(os.path.join(d, "two_type_mixing.csv"), index=False)
        self.viewer.screenshot(os.path.join(d, "partners_3d.png"))
        self.log(f"exported to {d}")


class SummaryDialog(QtWidgets.QDialog):
    def __init__(self, df, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1150, min(700, 130 + 30 * len(df)))
        lay = QtWidgets.QVBoxLayout(self)
        table, model = make_table()
        model.set(df.round(3))
        table.resizeColumnsToContents()
        lay.addWidget(table)
        note = QtWidgets.QLabel("One point per partner cell (its contact on the target). Verdicts use Bonferroni-corrected p < 0.05 "
                                "against random partners and, for direction, also against the target arbor. Full p-values: Export tables.")
        note.setWordWrap(True)
        lay.addWidget(note)


def QtGui_color(hexcol):
    from qtpy import QtGui
    return QtGui.QBrush(QtGui.QColor(hexcol))
