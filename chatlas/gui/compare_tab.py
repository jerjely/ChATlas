"""Compare cells: several annotated cells together — one shared partner pattern, or groups (subtypes)?"""
import json
import os

import numpy as np
import pandas as pd
from qtpy import QtCore, QtGui, QtWidgets

from ..core import pooled, volume
from .common import CLASS_GROUPS, PlotDialog, class_group, hrow, make_table, run_in_thread, type_colors
from .pooled_plots import (cell_colors, depth_cells_figure, polar_types_figure, profiles_figure, radial_pooled_figure,
                           shared_figure, short, subtypes_figure)

HELP = (
    "Every cell analysed in <b>Synapse partners</b> (or added here) is kept, so several cells can be compared. "
    "Tick the cells, choose what to compare, then:<br>"
    "• <b>Partner profiles</b>: each cell's share of every partner type, side by side with the pooled profile.<br>"
    "• <b>One pattern or subtypes?</b> tests whether the cells differ more than chance (partners shuffled between "
    "cells), which partner types differ, and which cells look alike.<br>"
    "Statistics treat each <i>partner cell</i> as one unit: all its synapses move together.")


class CompareTab(QtWidgets.QWidget):
    def __init__(self, ctx, log, parent=None):
        super().__init__(parent)
        self.ctx, self.log = ctx, log
        self.cells = []
        self.bounds, self.edges, self._bounds_loading = None, {}, False
        self.last = {}
        self._settings = QtCore.QSettings("ChATlas", "ChATlas")
        self._build()
        self.reload()

    # ------------------------------------------------------------------ UI
    def _build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        QtWidgets.QHBoxLayout(self).addWidget(split)
        left = QtWidgets.QWidget()
        L = QtWidgets.QVBoxLayout(left)

        help_ = QtWidgets.QLabel(HELP); help_.setWordWrap(True)
        L.addWidget(help_)

        g1 = QtWidgets.QGroupBox("1 · Cells")
        v1 = QtWidgets.QVBoxLayout(g1)
        self.tbl = QtWidgets.QTableWidget(0, 9)
        self.tbl.setHorizontalHeaderLabels(["use", "name (editable)", "cell", "type", "outputs", "inputs", "checked out / in",
                                            "volume edge", "analysed"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setMinimumHeight(200)
        self.tbl.itemChanged.connect(self._item_changed)
        self.btn_add = QtWidgets.QPushButton("Add annotation sessions…")
        self.btn_add.setToolTip("ChATlas session files (~/ChATlas/annotation_sessions) or Neuroglancer states.\n"
                                "Each one is analysed as in Synapse partners (cell types, ChAT depth) and kept.")
        self.btn_redo = QtWidgets.QPushButton("Analyse ticked again")
        self.btn_redo.setToolTip("After more annotation (cells marked 'changed' were edited since they were analysed)")
        self.btn_remove = QtWidgets.QPushButton("Remove ticked from the list")
        b_all, b_none = QtWidgets.QPushButton("All"), QtWidgets.QPushButton("None")
        self.prog = QtWidgets.QProgressBar(); self.prog_lbl = QtWidgets.QLabel("")
        self.btn_cancel = QtWidgets.QPushButton("Cancel"); self.btn_cancel.setEnabled(False)
        for w in (self.tbl, hrow(b_all, b_none, None), self.btn_add, hrow(self.btn_redo, self.btn_remove),
                  hrow(self.prog, self.btn_cancel), self.prog_lbl):
            v1.addWidget(w)
        L.addWidget(g1)

        g2 = QtWidgets.QGroupBox("2 · What to compare")
        f2 = QtWidgets.QFormLayout(g2)
        self.cb_dir = QtWidgets.QComboBox()
        self.cb_dir.addItem("outputs (cells the target makes synapses onto)", "output")
        self.cb_dir.addItem("inputs (cells that make synapses onto the target)", "input")
        self.cb_dir.addItem("all synapses", "all")
        self.cb_unit = QtWidgets.QComboBox()
        self.cb_unit.addItem("synapses", "synapses")
        self.cb_unit.addItem("partner cells", "partners")
        self.cb_unit.setToolTip("Share of synapses (weighted by how many each partner gets) or share of partner cells")
        self.cb_level = QtWidgets.QComboBox()
        self.cb_level.addItem("partner type", "best_type")
        self.cb_level.addItem("partner class (BC / AC / RGC …)", "class")
        self.sp_min = QtWidgets.QSpinBox(); self.sp_min.setRange(1, 200); self.sp_min.setValue(5)
        self.sp_min.setToolTip("Types with fewer (synapses or partners, over all ticked cells) are lumped as 'other (rare)'")
        self.ck_unknown = QtWidgets.QCheckBox("leave out partners of unknown type"); self.ck_unknown.setChecked(True)
        self.sp_perm = QtWidgets.QSpinBox(); self.sp_perm.setRange(199, 19999); self.sp_perm.setSingleStep(1000); self.sp_perm.setValue(1999)
        f2.addRow("synapses:", self.cb_dir)
        f2.addRow("count:", self.cb_unit)
        f2.addRow("group by:", self.cb_level)
        f2.addRow("rare types below:", self.sp_min)
        f2.addRow("", self.ck_unknown)
        f2.addRow("shuffles:", self.sp_perm)
        L.addWidget(g2)

        g4 = QtWidgets.QGroupBox("3 · Partner types")
        v4 = QtWidgets.QVBoxLayout(g4)
        self.types = QtWidgets.QListWidget(); self.types.setMinimumHeight(200)
        self.types.itemChanged.connect(self._type_ticked)
        tb_all, tb_none = QtWidgets.QPushButton("All"), QtWidgets.QPushButton("None")
        tb_all.clicked.connect(lambda: self._tick_types(None, True))
        tb_none.clicked.connect(lambda: self._tick_types(None, False))
        grp = []
        for g in CLASS_GROUPS:
            b = QtWidgets.QPushButton(g)
            b.setToolTip(f"Tick / untick all {g} partner types")
            b.clicked.connect(lambda _=False, g=g: self._toggle_type_group(g))
            grp.append(b)
        note = QtWidgets.QLabel("<small>Everything uses only the ticked types: shares and the subtype test are then "
                                "<i>within</i> them (e.g. tick RGC: do the cells differ in which RGCs they contact?). "
                                "Field statistics still compare each ticked type with all other partners.</small>")
        note.setWordWrap(True)
        for w in (self.types, hrow(tb_all, tb_none, *grp), note):
            v4.addWidget(w)
        L.addWidget(g4)

        g3 = QtWidgets.QGroupBox("4 · Analyses")
        v3 = QtWidgets.QVBoxLayout(g3)
        self.btn_prof = QtWidgets.QPushButton("Partner profiles of the ticked cells…")
        self.btn_sub = QtWidgets.QPushButton("One pattern or subtypes?…"); self.btn_sub.setObjectName("primary")
        self.btn_sub.setToolTip("Do the cells differ more than if their partners were dealt out at random?\n"
                                "Which partner types differ, and which cells look alike (candidate subtypes)?")
        self.btn_depth = QtWidgets.QPushButton("ChAT depth by cell…")
        self.btn_rad = QtWidgets.QPushButton("Where on the dendritic field (distance, polar, orientation)…")
        self.btn_rad.setToolTip("Per partner type, over all ticked cells: centre or periphery of the field, one side, one axis?\n"
                                "Type labels are shuffled within each cell, so differences between cells do not count.")
        self.btn_shared = QtWidgets.QPushButton("Shared partners (convergence)…")
        self.btn_shared.setToolTip("How many partner cells are contacted by more than one of the ticked cells, per pair and per type,\n"
                                   "compared with chance in the overlap of their dendritic fields")
        self.btn_export = QtWidgets.QPushButton("Export tables…")
        self.ck_edge = QtWidgets.QCheckBox("leave out cells cut by the volume edge, more than")
        self.ck_edge.setToolTip("Part of the field outside the EM volume looks like 'no partners on that side'.\n"
                                "Used by the dendritic-field analysis (distance / polar / orientation). Shared partners measure\n"
                                "overlap and chance on the visible part of each field, so they keep all cells.")
        self.sp_edge = QtWidgets.QSpinBox(); self.sp_edge.setRange(0, 90); self.sp_edge.setValue(10); self.sp_edge.setSuffix(" % outside")
        self.ck_edge.setChecked(self._settings.value("compare/edge_on", "true") == "true")
        self.sp_edge.setValue(int(self._settings.value("compare/edge_pct", 10)))
        self.ck_edge.toggled.connect(lambda on: self._settings.setValue("compare/edge_on", "true" if on else "false"))
        self.sp_edge.valueChanged.connect(lambda v: self._settings.setValue("compare/edge_pct", int(v)))
        for w in (self.btn_prof, self.btn_sub, self.btn_shared, self.btn_depth, self.btn_rad,
                  hrow(self.ck_edge, self.sp_edge, None), self.btn_export):
            v3.addWidget(w)
        L.addWidget(g3)
        L.addStretch(1)
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left); scroll.setMinimumWidth(470)
        split.addWidget(scroll)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.txt = QtWidgets.QTextBrowser()
        self.txt.setHtml("<i>Results appear here.</i>")
        right.addWidget(self.txt)
        self.table, self.model = make_table()
        right.addWidget(self.table)
        right.setSizes([380, 420])
        split.addWidget(right)
        split.setSizes([480, 1000])

        for cb in (self.cb_dir, self.cb_unit, self.cb_level):
            cb.currentIndexChanged.connect(lambda _=0: self._refresh_types())
        self.sp_min.valueChanged.connect(lambda _=0: self._refresh_types())
        self.ck_unknown.toggled.connect(lambda _=False: self._refresh_types())
        b_all.clicked.connect(lambda: self._tick_all(True))
        b_none.clicked.connect(lambda: self._tick_all(False))
        self.btn_add.clicked.connect(self.add_sessions)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_remove.clicked.connect(self.remove)
        self.btn_cancel.clicked.connect(self.cancel)
        self.btn_prof.clicked.connect(self.show_profiles)
        self.btn_sub.clicked.connect(self.show_subtypes)
        self.btn_depth.clicked.connect(self.show_depth)
        self.btn_rad.clicked.connect(self.show_radial)
        self.btn_export.clicked.connect(self.export)
        self.btn_shared.clicked.connect(self.show_shared)

    def showEvent(self, e):
        super().showEvent(e)
        if getattr(self, "worker", None) is None or not self.btn_cancel.isEnabled():
            self.reload()                    # cells analysed in Synapse partners meanwhile

    # ------------------------------------------------------------------ cell list
    def _names(self):
        try:
            return json.loads(self._settings.value("compare/names", "{}") or "{}")
        except Exception:
            return {}

    def _ticked_saved(self):
        try:
            return set(json.loads(self._settings.value("compare/ticked", "[]") or "[]"))
        except Exception:
            return set()

    def _edge_tip(self, e):
        if self.bounds is None:
            return "The volume's edges load once ChATlas is connected to CAVE"
        if e is None:
            return "No soma position or arbor for this cell"
        t = (f"{e['touching']} arbor points within {volume.NEAR_UM:g} µm of the volume's edge; about {e['outside']:.0%} of the "
             f"dendritic field (radius {e['field_radius']:.0f} µm, measured on the side that is not cut) lies outside the volume.")
        if not e["soma_inside"]:
            t += " The soma itself is outside or at the edge."
        if e["approx"]:
            t += "\nApproximate (taken as lying flat in x/y): 'Analyse ticked again' places the edge exactly."
        return t

    def _compute_edges(self):
        self.edges = {}
        if self.bounds is None:
            return
        for d in self.cells:
            try:
                self.edges[int(d["target"])] = volume.edge_info(d, self.bounds)
            except Exception as e:
                self.log(f"volume edge for {d['target']}: {e}")

    def _load_bounds(self):
        """The volume's box: from the cache at once, else read in the background once connected."""
        if self.bounds is not None or self._bounds_loading:
            return
        cave = getattr(self.ctx, "cave", None)
        try:
            src = cave.client.info.segmentation_source().replace("middleauth+", "")
            self.bounds = volume.cached_bounds(src)
        except Exception:
            return                                        # not connected yet: the next reload tries again
        if self.bounds is not None:
            return
        self._bounds_loading = True

        def done(b):
            self._bounds_loading = False
            self.bounds = b
            self.reload()

        def fail(msg):
            self._bounds_loading = False
            self.log("could not read the EM volume's edges: " + msg.splitlines()[0])
        run_in_thread(self, lambda log, progress, cancelled: volume.fetch_bounds(cave, log=log), done, fail, None, self.log)

    def reload(self):
        self.cells = pooled.load_results()
        self._load_bounds()
        self._compute_edges()
        names, ticked = self._names(), self._ticked_saved()
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self.cells))
        for i, d in enumerate(self.cells):
            a = d["ann"]
            n_out = int((a.direction == "output").sum()) if "direction" in a else 0
            n_in = int((a.direction == "input").sum()) if "direction" in a else 0
            cov = d.get("coverage", {})
            fmt = lambda k: f"{cov[k]:.0%}" if k in cov else "–"
            use = QtWidgets.QTableWidgetItem()
            use.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            use.setCheckState(QtCore.Qt.Checked if (str(d["target"]) in ticked or not ticked) else QtCore.Qt.Unchecked)
            e = self.edges.get(int(d["target"]))
            vals = [names.get(str(d["target"]), ""), str(d["target"]), d.get("label", ""), str(n_out), str(n_in),
                    f"{fmt('output')} / {fmt('input')}", volume.describe(e) if self.bounds is not None else "…",
                    d.get("analysed", "") + ("  · changed since" if pooled.is_stale(d) else "")]
            self.tbl.setItem(i, 0, use)
            for j, v in enumerate(vals, start=1):
                it = QtWidgets.QTableWidgetItem(v)
                if j != 1:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if j == 7:
                    it.setToolTip(self._edge_tip(e))
                    if e is not None and e["cut"]:
                        it.setForeground(QtGui.QColor("#d08a2a"))
                self.tbl.setItem(i, j, it)
        self.tbl.blockSignals(False)
        self.tbl.resizeColumnsToContents()
        self._refresh_types()

    def _item_changed(self, it):
        if it.column() == 1:
            names = self._names()
            names[str(self.cells[it.row()]["target"])] = it.text().strip()
            self._settings.setValue("compare/names", json.dumps(names))
        elif it.column() == 0:
            self._settings.setValue("compare/ticked", json.dumps([str(d["target"]) for d in self._ticked()]))
            self._refresh_types()

    def _tick_all(self, on):
        for i in range(self.tbl.rowCount()):
            self.tbl.item(i, 0).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)

    def _ticked(self):
        return [d for i, d in enumerate(self.cells)
                if self.tbl.item(i, 0) is not None and self.tbl.item(i, 0).checkState() == QtCore.Qt.Checked]

    # ------------------------------------------------------------------ partner types
    def _types_off(self):
        try:
            return set(json.loads(self._settings.value("compare/types_off", "[]") or "[]"))
        except Exception:
            return set()

    def _refresh_types(self):
        """List the partner types of the ticked cells (with the current options), keeping what was unticked."""
        if not hasattr(self, "types"):
            return
        cells = self._ticked()
        off = self._types_off()
        self.types.blockSignals(True)
        self.types.clear()
        if cells:
            P = pooled.partner_rows(cells, direction=self.cb_dir.currentData(), level=self.cb_level.currentData(),
                                    drop_unknown=self.ck_unknown.isChecked())
            if len(P):
                P, _ = pooled.merge_rare(P, unit=self.cb_unit.currentData(), min_total=self.sp_min.value())
                cnt = P.groupby("type").agg(partners=("partner", "size"), syn=("n_syn", "sum"), cells=("cell", "nunique"),
                                            cls=("cls", lambda x: x.mode().iloc[0] if len(x.mode()) else ""))
                cnt = cnt.sort_values("syn", ascending=False)
                cols = self._colors_for(list(cnt.index))
                for t, r in cnt.iterrows():
                    it = QtWidgets.QListWidgetItem(f"{t}   [{r.cls}]   {r.partners} partners · {r.syn} syn. · {r.cells} cells")
                    it.setData(QtCore.Qt.UserRole, t)
                    it.setData(QtCore.Qt.UserRole + 1, "other" if t in (pooled.RARE, "unknown") else class_group(r.cls))
                    it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                    it.setCheckState(QtCore.Qt.Unchecked if t in off else QtCore.Qt.Checked)
                    it.setForeground(QtGui.QBrush(QtGui.QColor(cols[t])))
                    self.types.addItem(it)
        self.types.blockSignals(False)

    def _type_ticked(self, it):
        off = self._types_off()
        t = it.data(QtCore.Qt.UserRole)
        (off.discard if it.checkState() == QtCore.Qt.Checked else off.add)(t)
        self._settings.setValue("compare/types_off", json.dumps(sorted(off)))

    def _tick_types(self, group, on):
        self.types.blockSignals(True)
        for i in range(self.types.count()):
            it = self.types.item(i)
            if group is None or it.data(QtCore.Qt.UserRole + 1) == group:
                it.setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.types.blockSignals(False)
        off = self._types_off()
        for i in range(self.types.count()):
            it = self.types.item(i)
            (off.discard if it.checkState() == QtCore.Qt.Checked else off.add)(it.data(QtCore.Qt.UserRole))
        self._settings.setValue("compare/types_off", json.dumps(sorted(off)))

    def _toggle_type_group(self, g):
        items = [self.types.item(i) for i in range(self.types.count()) if self.types.item(i).data(QtCore.Qt.UserRole + 1) == g]
        if items:
            self._tick_types(g, not all(it.checkState() == QtCore.Qt.Checked for it in items))

    def _chosen_types(self):
        return {self.types.item(i).data(QtCore.Qt.UserRole) for i in range(self.types.count())
                if self.types.item(i).checkState() == QtCore.Qt.Checked}

    def _display_names(self):
        n = self._names()
        return {d["target"]: (n.get(str(d["target"])) or short(d["target"])) for d in self.cells}

    # ------------------------------------------------------------------ analysing sessions
    def add_sessions(self):
        from ..core.annotate import SESSION_DIR
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Annotation sessions / Neuroglancer states", SESSION_DIR,
                                                          "State (*.json *.txt);;All files (*)")
        if paths:
            self._analyse(paths)

    def redo(self):
        paths = [d["source"] for d in self._ticked() if d.get("source") and os.path.exists(d["source"])]
        missing = [d["target"] for d in self._ticked() if not (d.get("source") and os.path.exists(d["source"]))]
        if missing:
            self.log(f"no session file known for {', '.join(map(str, missing))}: add it with 'Add annotation sessions…'")
        if paths:
            self._analyse(paths, reuse=False)

    def _analyse(self, paths, reuse=True):
        from ..core import partner_cache
        from ..core.partners import parse_state
        ctx = self.ctx
        ctx.cave.refresh_time()

        def job(log, progress, cancelled):
            done = []
            for k, p in enumerate(paths):
                if cancelled():
                    break
                log(f"[{k + 1}/{len(paths)}] analysing {os.path.basename(p)}")
                with open(p, encoding="utf-8", errors="ignore") as f:
                    parsed = parse_state(f.read())
                if not len(parsed["lines"]):
                    log(f"  {os.path.basename(p)}: no lines, skipped")
                    continue
                R, _ = partner_cache.analyse(parsed, ctx.cave, ctx.meshes, ctx.settings, log=log, progress=progress,
                                             cancelled=cancelled, reuse=reuse)
                pooled.save_result(pooled.slim_result(R, ctx.settings, source=p, coverage=pooled.session_coverage(p)))
                done.append(R.target)
            return done

        def finished(done):
            self.btn_cancel.setEnabled(False)
            self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText(f"{len(done)} cell(s) analysed")
            ticked = self._ticked_saved() | {str(t) for t in done}
            self._settings.setValue("compare/ticked", json.dumps(sorted(ticked)))
            self.reload()

        def failed(msg):
            self.btn_cancel.setEnabled(False)
            self.prog_lbl.setText("failed")
            self.log("ERROR: " + msg.splitlines()[0])
            QtWidgets.QMessageBox.critical(self, "Analysis failed", msg[:3000])
            self.reload()

        self.btn_cancel.setEnabled(True)
        self.worker = run_in_thread(self, job, finished, failed, self._progress, self.log)

    def _progress(self, i, n, msg):
        self.prog.setMaximum(n if n > 0 else 0); self.prog.setValue(i); self.prog_lbl.setText(msg)

    def cancel(self):
        if getattr(self, "worker", None):
            self.worker.cancel()
            self.log("cancelling…")

    def remove(self):
        sel = self._ticked()
        if not sel or QtWidgets.QMessageBox.question(
                self, "Remove", f"Remove {len(sel)} cell(s) from this list? Their annotation sessions are not touched; "
                                "add them again any time.") != QtWidgets.QMessageBox.Yes:
            return
        for d in sel:
            try:
                os.remove(pooled.result_path(d["target"]))
            except OSError:
                pass
        self.reload()

    # ------------------------------------------------------------------ analyses
    def _prepare(self, min_cells=2, selected=True):
        """Partner table of the ticked cells. selected: only the ticked partner types (shares then add up to 100 %
        within them); the field statistics pass False, as they compare a type with all other partners."""
        cells = self._ticked()
        if len(cells) < min_cells:
            QtWidgets.QMessageBox.information(self, "Compare cells", f"Tick at least {min_cells} cells.")
            return None
        direction, unit = self.cb_dir.currentData(), self.cb_unit.currentData()
        P = pooled.partner_rows(cells, direction=direction, level=self.cb_level.currentData(), drop_unknown=self.ck_unknown.isChecked())
        P, rare = pooled.merge_rare(P, unit=unit, min_total=self.sp_min.value())
        self.scope = ""
        if selected:
            chosen = self._chosen_types()
            every = {self.types.item(i).data(QtCore.Qt.UserRole) for i in range(self.types.count())}
            if not chosen:
                QtWidgets.QMessageBox.information(self, "Compare cells", "Tick some partner types first.")
                return None
            if chosen != every:
                P = P[P.type.isin(chosen)]
                self.scope = ("among the ticked types: " + ", ".join(sorted(chosen)) if len(chosen) <= 6
                              else f"among {len(chosen)} ticked types")
        empty = [d["target"] for d in cells if d["target"] not in set(P.cell)]
        if empty:
            self.log(f"no {direction if direction != 'all' else ''} synapses with typed partners on: {', '.join(map(str, empty))} (left out)")
        cells = [d for d in cells if d["target"] in set(P.cell)]
        if len(cells) < min_cells:
            QtWidgets.QMessageBox.information(self, "Compare cells", "Too few cells have synapses of this kind with typed partners.")
            return None
        return cells, P, rare, unit

    def _colors_for(self, types):
        cols = type_colors([t for t in types if t != pooled.RARE])
        cols[pooled.RARE] = "#bbbbbb"
        return cols

    def _cov_note(self, cells):
        k = self.cb_dir.currentData()
        low = [(d["target"], d["coverage"].get(k)) for d in cells if k in ("input", "output") and d.get("coverage", {}).get(k, 1) < 0.9]
        if not low:
            return ""
        n = self._display_names()
        return ("<p style='color:#b36b00'>Checked less than 90 % for these: " + ", ".join(f"{n[c]} {v:.0%}" for c, v in low) +
                ". Fractions are still fair if the missing parts are typical of the cell; counts are not.</p>")

    def show_profiles(self):
        prep = self._prepare(min_cells=1)
        if prep is None:
            return
        cells, P, rare, unit = prep
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            H = pooled.heterogeneity(P, unit=unit, n_perm=min(self.sp_perm.value(), 999)) if len(cells) >= 2 else self._single(P, unit)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        cols = self._colors_for(H["types"])
        H["scope"] = self.scope
        PlotDialog(profiles_figure(H, cols, self._display_names()), "Partner profiles of the ticked cells", self).show()
        C = pooled.count_table(P, unit)
        C.index = [self._display_names()[c] for c in C.index]
        self.last["counts"] = C
        self.model.set(C.reset_index().rename(columns={"index": "cell"}))
        self.txt.setHtml(f"<h3>Partner profiles</h3><p>{len(cells)} cells, {len(P)} partner cells, {int(P.n_syn.sum())} synapses "
                         f"({self.cb_dir.currentText().split(' (')[0]}{'; ' + self.scope if self.scope else ''}). Table: {unit} per type and cell."
                         + (f" Lumped as rare: {', '.join(rare)}." if rare else "") + "</p>" + self._cov_note(cells))

    def _single(self, P, unit):
        C = pooled.count_table(P, unit)
        F = C.to_numpy() / max(C.to_numpy().sum(), 1)
        T = pd.DataFrame({"type": C.columns, "p_differs_bonf": 1.0})
        return dict(cells=list(C.index), types=list(C.columns), fractions=F, pooled=F[0], per_type=T, unit=unit)

    def show_subtypes(self):
        prep = self._prepare(min_cells=2)
        if prep is None:
            return
        cells, P, rare, unit = prep
        n_perm = self.sp_perm.value()
        scope = self.scope

        def job(log, progress, cancelled):
            progress(0, 0, "shuffling partners between cells")
            H = pooled.heterogeneity(P, unit=unit, n_perm=n_perm)
            progress(0, 0, "comparing every two cells")
            pw = pooled.pairwise(P, unit=unit, n_perm=max(499, n_perm // 2))
            return H, pw

        def done(res):
            H, pw = res
            H["scope"] = scope
            self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText("done")
            groups, clean, _ = pooled.groups_from_pairs(pw)
            emb = pooled.embedding(pw)
            names = self._display_names()
            cc = cell_colors(pw["cells"])
            PlotDialog(subtypes_figure(H, pw, emb, groups, cc, names), "One pattern or subtypes?", self).show()
            PlotDialog(profiles_figure(H, self._colors_for(H["types"]), names), "Partner profiles of the ticked cells", self).show()
            self.last.update(H=H, pw=pw, groups=groups)
            T = H["per_type"].copy()
            T["most_above"] = T.most_above.map(names); T["most_below"] = T.most_below.map(names)
            self.model.set(T.round(4))
            self.txt.setHtml(self._subtype_text(H, pw, groups, clean, names, rare) + self._cov_note(cells))
            self.log(f"compare cells: {len(pw['cells'])} cells, differ p = {H['p']:.3g}; groups: "
                     + " | ".join("+".join(names[c] for c in g) for g in groups))

        self.worker = run_in_thread(self, job, done, lambda m: QtWidgets.QMessageBox.critical(self, "Failed", m[:3000]),
                                    self._progress, self.log)

    def _subtype_text(self, H, pw, groups, clean, names, rare):
        nc = len(pw["cells"])
        unit = "synapses" if H["unit"] == "synapses" else "partner cells"
        T = H["per_type"]
        h = [f"<h3>One pattern or subtypes? ({nc} cells, counting {unit})</h3>"]
        if H.get("scope"):
            h.append(f"<p><i>Shares {H['scope']} (they add up to 100 % within these).</i></p>")
        if H["p"] < 0.05:
            h.append(f"<p><b>The cells differ</b> in partner composition more than chance (p = {H['p']:.3g}; "
                     f"χ² {H['chi2']:.0f} vs {H['chi2_null']:.0f} expected from shuffling partners; Cramér's V {H['cramers_v']:.2f}).</p>")
        else:
            h.append(f"<p><b>No evidence that the cells differ</b> (p = {H['p']:.3g}): their profiles are as similar as "
                     f"partners dealt out at random would make them — consistent with <b>one shared pattern</b>.</p>")
        shared = T[(T.pattern == "shared by all cells") & (T.type != pooled.RARE)].sort_values("pooled_fraction", ascending=False)
        if len(shared):
            h.append("<p><b>Shared by every cell, same share</b>: " + ", ".join(
                f"{r.type} {r.pooled_fraction:.0%} ({r.min_fraction:.0%}–{r.max_fraction:.0%})" for r in shared.head(12).itertuples()) + "</p>")
        diff = T[T.pattern == "differs between cells"].sort_values("p_differs")
        if len(diff):
            h.append("<p><b>Differs between cells</b> (Bonferroni p &lt; 0.05): " + ", ".join(
                f"{r.type} ({r.min_fraction:.0%}–{r.max_fraction:.0%}; most in {names[r.most_above]}, least in {names[r.most_below]})"
                for r in diff.itertuples()) + "</p>")
        if nc >= 3:
            if len(groups) == 1:
                h.append("<p><b>Groups</b>: none — no two cells differ beyond sampling noise after correction. "
                         "With few cells or few synapses per cell, real subtypes can hide here: more annotated cells help most.</p>")
            else:
                h.append("<p><b>Cells that look alike</b> (no pair inside differs; Holm-corrected pair tests): " + " &nbsp;|&nbsp; ".join(
                    "+".join(names[c] for c in g) + ("" if ok else " (chained: not every pair alike)") for g, ok in zip(groups, clean))
                    + ". These are <i>candidate</i> subtypes: check them against morphology or more cells.</p>")
        pairs = []
        for i in range(nc):
            for j in range(i + 1, nc):
                pairs.append(f"{names[pw['cells'][i]]}–{names[pw['cells'][j]]} {pw['D'][i, j]:.2f} "
                             f"(noise ~{pw['D_null'][i, j]:.2f}, p {pw['p_holm'][i, j]:.3g})")
        h.append("<p><small>Pair distances (Hellinger; 0 = identical profiles): " + "; ".join(pairs) + "</small></p>")
        if rare:
            h.append(f"<p><small>Lumped as rare: {', '.join(rare)}</small></p>")
        h.append("<p><small>Shuffles keep each cell's number of partners; a partner moves with all its synapses. "
                 "The table below lists every type: pooled and per-cell share, and whether it differs between cells.</small></p>")
        return "".join(h)

    def show_depth(self):
        prep = self._prepare(min_cells=1)
        if prep is None:
            return
        cells, P, rare, unit = prep
        P = P[P.type.isin(self._chosen_types())]
        if not len(P):
            QtWidgets.QMessageBox.information(self, "Depth", "Tick some partner types first.")
            return
        cc = cell_colors([d["target"] for d in cells])
        fig = depth_cells_figure(P, cells, cc, self._display_names(), self._colors_for(P.type.unique()), self.ctx.settings)
        PlotDialog(fig, "ChAT depth by cell", self).show()
        D = P.groupby(["type", "cell"]).depth.median().unstack()
        D.columns = [self._display_names()[c] for c in D.columns]
        self.last["depth"] = D
        self.model.set(D.round(3).reset_index())

    def _edge_filter(self, cells, P):
        """Cells cut by the volume's edge left out (when ticked); returns cells, P and an HTML note."""
        if self.bounds is None:
            return cells, P, ("<p style='color:#b36b00'>The EM volume's edges are not loaded yet (connect to CAVE), so cells "
                              "cut by the edge could not be checked.</p>" if self.ck_edge.isChecked() else "")
        cut = [d for d in cells if (self.edges.get(int(d["target"])) or {}).get("cut")]
        lim = self.sp_edge.value() / 100
        names = self._display_names()
        if not self.ck_edge.isChecked():
            if not cut:
                return cells, P, ""
            return cells, P, ("<p style='color:#b36b00'>Cut by the volume's edge (included): " + ", ".join(
                f"{names[d['target']]} ~{self.edges[int(d['target'])]['outside']:.0%} outside" for d in cut) +
                ". Their missing side has no partners at all.</p>")
        drop = [d for d in cut if self.edges[int(d["target"])]["outside"] > lim]
        keep_cut = [d for d in cut if d not in drop]
        cells = [d for d in cells if d not in drop]
        P = P[P.cell.isin([d["target"] for d in cells])]
        note = ""
        if drop:
            note += ("<p style='color:#b36b00'>Left out, more than " + f"{lim:.0%}" + " of the field outside the volume: " +
                     ", ".join(f"{names[d['target']]} (~{self.edges[int(d['target'])]['outside']:.0%})" for d in drop) + ".</p>")
        if keep_cut:
            note += ("<p>Touching the edge but kept (less outside): " + ", ".join(
                f"{names[d['target']]} (~{self.edges[int(d['target'])]['outside']:.0%})" for d in keep_cut) + ".</p>")
        return cells, P, note

    def show_radial(self):
        prep = self._prepare(min_cells=1, selected=False)
        if prep is None:
            return
        cells, P, rare, unit = prep
        cells, P, edge_note = self._edge_filter(cells, P)
        if not cells:
            QtWidgets.QMessageBox.information(self, "Dendritic field", "All ticked cells are cut by the volume's edge.")
            return
        chosen = self._chosen_types() - {pooled.RARE}
        if not chosen:
            QtWidgets.QMessageBox.information(self, "Dendritic field", "Tick some partner types first.")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            S, Q, arb = pooled.pooled_radial(cells, P, n_perm=self.sp_perm.value(), report=chosen)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not len(S):
            QtWidgets.QMessageBox.information(self, "Dendritic field", "The soma position of these cells is not in the tables, "
                                                                     "or the ticked types have no partners here.")
            return
        Qc = Q[Q.type.isin(chosen)]
        tcols = self._colors_for(sorted(set(P.type)))
        names = self._display_names()
        PlotDialog(radial_pooled_figure(S, Qc, arb, tcols, names), "Where on the dendritic field, pooled", self).show()
        PlotDialog(polar_types_figure(S, Qc, arb, tcols, names), "Partner types around the soma (polar)", self).show()
        self.last["radial"] = S
        self.model.set(S.round(4))
        missing = sorted(set(d["target"] for d in cells) - set(Q.cell))
        few = S[S.partners < 4].type.tolist()
        self.txt.setHtml("<h3>Where on the dendritic field (pooled)</h3><p>" + "<br>".join(
            f"<b>{r.type}</b> ({r.partners} partners, {r.cells} cells): {r.verdict}" for r in S.itertuples()
            if r.verdict not in ("too few",)) + "</p>"
            + (f"<p>Too few partners to test (left out of the plots): {', '.join(few)}.</p>" if few else "")
            + (f"<p>No soma position for {', '.join(map(str, missing))} (left out).</p>" if missing else "")
            + edge_note
            + "<p><small>Distance from the soma divided by each cell's field radius (95 % of its arbor), so cells of "
              "different size can be pooled. Type labels are shuffled among <i>all</i> partners of each cell, so a type is "
              "compared with the other partners, which also takes care of the arbor's own shape. Bonferroni over the ticked "
              "types. Angles as in the volume (0° = +x, 90° = +y, as in Neuroglancer's xy view), the same for every cell.</small></p>")

    def show_shared(self):
        prep = self._prepare(min_cells=2)
        if prep is None:
            return
        cells, P, rare, unit = prep
        ctx, scope = self.ctx, self.scope

        def job(log, progress, cancelled):
            progress(0, 0, "comparing partners")
            try:
                labels = ctx.cave.labels()           # typed cells available in each overlap (cached on disk)
            except Exception as e:
                log(f"cell-type tables not available ({e}); chance uses only the partners found")
                labels = None
            return pooled.shared_partners(cells, P, labels=labels, voxel_nm=tuple(ctx.settings.voxel_nm))

        def done(R):
            self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText("done")
            names = self._display_names()
            tcols = self._colors_for(sorted(set(P.type)))
            PlotDialog(shared_figure(R, names, tcols), "Shared partners", self).show()
            self.last["shared"] = R
            pairs = R["pairs"].copy()
            pairs["cell_a"] = pairs.cell_a.map(names); pairs["cell_b"] = pairs.cell_b.map(names)
            self.model.set(pairs.round(4))
            self.txt.setHtml(self._shared_text(R, names, scope))
            conv = R["convergence"]
            self.log(f"shared partners: {int((conv.n_cells >= 2).sum())} of {len(conv)} partner cells contacted by 2+ ticked cells")

        self.worker = run_in_thread(self, job, done, lambda m: QtWidgets.QMessageBox.critical(self, "Failed", m[:3000]),
                                    self._progress, self.log)

    def _shared_text(self, R, names, scope):
        conv, pairs, bt = R["convergence"], R["pairs"], R["by_type"]
        n2 = int((conv.n_cells >= 2).sum())
        h = [f"<h3>Shared partners ({len(R['cells'])} cells)</h3>"]
        if scope:
            h.append(f"<p><i>Partners {scope}.</i></p>")
        ov = conv[conv.fields_here >= 2] if "fields_here" in conv else conv.iloc[:0]
        h.append(f"<p><b>{n2} of {len(conv)}</b> partner cells ({n2 / max(len(conv), 1):.0%}) are contacted by two or more of the "
                 f"ticked cells; they receive {int(conv[conv.n_cells >= 2].syn.sum())} of {int(conv.syn.sum())} synapses."
                 + (f" Counting only partners where two or more fields overlap (the only places sharing is possible): "
                    f"<b>{int((ov.n_cells >= 2).sum())} of {len(ov)}</b> ({(ov.n_cells >= 2).mean():.0%})." if len(ov) else "")
                 + "</p>")
        if "expected" in pairs:
            lines = []
            for r in pairs.itertuples():
                if not np.isfinite(getattr(r, "expected", np.nan)):
                    continue
                verdict = ("more than chance" if r.p_more < 0.05 else "fewer than chance" if r.p_less < 0.05 else "as expected by chance")
                lines.append(f"{names[r.cell_a]} &amp; {names[r.cell_b]}: {r.shared} in common; in the overlap of their fields "
                             f"{r.shared_in_overlap} vs {r.expected:.1f} by chance (<b>{verdict}</b>, p {min(r.p_more, r.p_less):.3g}); "
                             f"{r.frac_a_shared:.0%} / {r.frac_b_shared:.0%} of each one's partners in the other's field are shared")
            h.append("<p>" + "<br>".join(lines) + "</p>")
        top = bt[(bt.partners_in_overlap >= 3) & (bt.type != pooled.RARE)].sort_values("frac_shared_in_overlap", ascending=False)
        if len(top):
            h.append("<p><b>Most shared types</b> (where fields overlap): " + ", ".join(
                f"{r.type} {r.shared_by_2plus}/{r.partners_in_overlap} ({r.frac_shared_in_overlap:.0%})" for r in top.head(8).itertuples()) + "</p>")
        h.append("<p><small>Chance: for each partner type, the cells of that type in the overlap of the two fields (typed cells "
                 "from the cell-type tables with their soma there, at least as many as were found contacted), each annotated cell "
                 "contacting its partners of that type at random among them. Fields are the convex outline of each arbor. "
                 "Unannotated parts of a cell lower the shared counts: compare cells that are checked well.</small></p>")
        return "".join(h)

    def export(self):
        if not self.last:
            QtWidgets.QMessageBox.information(self, "Export", "Run an analysis first.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Export to folder", self.ctx.settings.output_dir)
        if not d:
            return
        names = self._display_names()
        if "counts" in self.last:
            self.last["counts"].to_csv(os.path.join(d, "compare_counts.csv"))
        if "H" in self.last:
            H, pw = self.last["H"], self.last["pw"]
            H["per_type"].to_csv(os.path.join(d, "compare_per_type.csv"), index=False)
            lab = [names[c] for c in pw["cells"]]
            pd.DataFrame(H["fractions"], index=lab, columns=H["types"]).to_csv(os.path.join(d, "compare_fractions.csv"))
            pd.DataFrame(pw["D"], index=lab, columns=lab).to_csv(os.path.join(d, "compare_distance.csv"))
            pd.DataFrame(pw["p_holm"], index=lab, columns=lab).to_csv(os.path.join(d, "compare_pair_p_holm.csv"))
            with open(os.path.join(d, "compare_summary.txt"), "w") as f:
                f.write(f"cells differ: p = {H['p']:.4g} (chi2 {H['chi2']:.1f}, expected {H['chi2_null']:.1f}, "
                        f"{H['n_perm']} shuffles, unit {H['unit']})\n")
                f.write("groups: " + " | ".join("+".join(names[c] for c in g) for g in self.last["groups"]) + "\n")
        if "depth" in self.last:
            self.last["depth"].to_csv(os.path.join(d, "compare_depth_by_type.csv"))
        if "shared" in self.last:
            R = self.last["shared"]
            P_ = R["pairs"].copy()
            P_["cell_a"] = P_.cell_a.map(names); P_["cell_b"] = P_.cell_b.map(names)
            P_.to_csv(os.path.join(d, "compare_shared_pairs.csv"), index=False)
            R["by_type"].to_csv(os.path.join(d, "compare_shared_by_type.csv"), index=False)
            R["convergence"].to_csv(os.path.join(d, "compare_partner_convergence.csv"), index=False)
        if "radial" in self.last:
            self.last["radial"].to_csv(os.path.join(d, "compare_field_position.csv"), index=False)
        self.log(f"exported to {d}")
