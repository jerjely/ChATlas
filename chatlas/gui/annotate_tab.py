"""Tab: annotate the synapses of one cell in Neuroglancer, with live progress on the cell's 3D mesh."""
import os
import re
import time

import numpy as np
import pandas as pd
from qtpy import QtCore, QtGui, QtWidgets

from ..core.annotate import AnnotationSession, MeshSlicer, _face_frame, default_session_path, load_session_file, lines_from_state
from ..core.ngl import image_source, segmentation_source
from .colors import STORE
from .common import hrow, make_table, run_in_thread
from .viewer import Viewer3D

UNCHECKED = "#59616e"
INPUT_COLOR, OUTPUT_COLOR, PROBLEM_COLOR = "#ff3b6b", "#3aa0ff", "#ffcc00"
# parts checked for both: the average of the two colours (red + blue -> purple)
BOTH_COLOR = "#" + "".join(f"{(int(INPUT_COLOR[i:i + 2], 16) + int(OUTPUT_COLOR[i:i + 2], 16)) // 2:02x}" for i in (1, 3, 5))


def _mix(a, b, f=0.5):
    """Colour between a and b (f = share of b)."""
    return "#" + "".join(f"{round(int(a[i:i + 2], 16) * (1 - f) + int(b[i:i + 2], 16) * f):02x}" for i in (1, 3, 5))


# checked by reviewing the synapse learner's proposals: the same colours, paler
REV_INPUT, REV_OUTPUT, REV_BOTH = (_mix(c, UNCHECKED, 0.55) for c in (INPUT_COLOR, OUTPUT_COLOR, BOTH_COLOR))


def _rgb(hexcol):
    c = QtGui.QColor(hexcol)
    return np.array([c.red(), c.green(), c.blue()], np.uint8)


class AnnotateTab(QtWidgets.QWidget):
    open_in_partners = QtCore.Signal(str)        # path of a saved session -> Synapse partners

    def __init__(self, ctx, log, parent=None):
        super().__init__(parent)
        self.ctx, self.log = ctx, log
        self.sess = None          # AnnotationSession
        self.ngl = None           # LiveNeuroglancer
        self.path = None          # autosave file
        self._restore = None      # (state, session dict) waiting for Neuroglancer
        self._last_pos = None
        self._last_lines_key = None
        self._dirty = False
        self._last_save = 0.0
        self._recolor_due = False
        self._build()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._poll)
        self.timer.start()          # also without Neuroglancer: lines accepted in the review window arrive this way

    # ------------------------------------------------------------------ layout
    def _build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        QtWidgets.QHBoxLayout(self).addWidget(split)
        left = QtWidgets.QWidget()
        L = QtWidgets.QVBoxLayout(left)

        g1 = QtWidgets.QGroupBox("1 · Target cell")
        v1 = QtWidgets.QVBoxLayout(g1)
        self.ed_id = QtWidgets.QLineEdit(); self.ed_id.setPlaceholderText("root ID of the cell to annotate")
        self.btn_load = QtWidgets.QPushButton("Load cell"); self.btn_load.setObjectName("primary")
        self.btn_resume = QtWidgets.QPushButton("Resume a session…")
        self.btn_resume.setToolTip("Open a saved annotation session (progress and synapses) and carry on")
        self.prog = QtWidgets.QProgressBar(); self.prog_lbl = QtWidgets.QLabel("")
        self.lbl_cell = QtWidgets.QLabel("no cell loaded"); self.lbl_cell.setWordWrap(True)
        for w in (self.ed_id, hrow(self.btn_load, self.btn_resume), self.prog, self.prog_lbl, self.lbl_cell):
            v1.addWidget(w)
        L.addWidget(g1)

        g2 = QtWidgets.QGroupBox("2 · Annotate in Neuroglancer")
        v2 = QtWidgets.QVBoxLayout(g2)
        self.btn_ngl = QtWidgets.QPushButton("Open Neuroglancer"); self.btn_ngl.setEnabled(False)
        self.btn_ngl.setToolTip("Starts a Neuroglancer that ChATlas reads live and opens it in your browser")
        self.cb_mode = QtWidgets.QComboBox()
        self.cb_mode.addItem("inputs (synapses onto the target)", "inputs")
        self.cb_mode.addItem("outputs (synapses from the target)", "outputs")
        self.cb_mode.addItem("both at once", "both")
        self.cb_mode.setToolTip("Which progress advances while you move through the EM. "
                                "The direction of each synapse comes from the line itself.")
        how = QtWidgets.QLabel(
            "Scroll through the sections along the cell. For each synapse draw a line from the "
            "<b>presynaptic</b> side to the <b>postsynaptic</b> side: <b>Ctrl+click</b> the presynaptic cell first, then "
            "<b>Ctrl+click</b> the postsynaptic one. A line that starts on another cell and ends on the target is an "
            f"<span style='color:{INPUT_COLOR}'>input</span>; one that starts on the target is an "
            f"<span style='color:{OUTPUT_COLOR}'>output</span>. "
            "<b>Click the cell in the 3D view</b> to jump there in Neuroglancer.")
        how.setWordWrap(True)
        self.lbl_link = QtWidgets.QLabel("Neuroglancer not running"); self.lbl_link.setWordWrap(True)
        for w in (self.btn_ngl, hrow("checking for:", self.cb_mode), how, self.lbl_link):
            v2.addWidget(w)
        L.addWidget(g2)

        g3 = QtWidgets.QGroupBox("3 · Progress")
        v3 = QtWidgets.QVBoxLayout(g3)
        self.bar_in = QtWidgets.QProgressBar(); self.bar_in.setRange(0, 1000); self.bar_in.setFormat("inputs: %p% checked")
        self.bar_out = QtWidgets.QProgressBar(); self.bar_out.setRange(0, 1000); self.bar_out.setFormat("outputs: %p% checked")
        for b, col in ((self.bar_in, INPUT_COLOR), (self.bar_out, OUTPUT_COLOR)):
            b.setStyleSheet(f"QProgressBar::chunk {{ background-color: {col}; }}")
        legend = QtWidgets.QLabel(
            f"<span style='color:{UNCHECKED}'>■</span> not checked &nbsp; "
            f"<span style='color:{INPUT_COLOR}'>■</span> inputs &nbsp; "
            f"<span style='color:{OUTPUT_COLOR}'>■</span> outputs &nbsp; "
            f"<span style='color:{BOTH_COLOR}'>■</span> both &nbsp; paler "
            f"<span style='color:{REV_INPUT}'>■</span><span style='color:{REV_OUTPUT}'>■</span>: by reviewing proposals")
        legend.setWordWrap(True)
        legend.setToolTip("Parts the synapse learner scanned and whose proposals you have all accepted or rejected count as "
                          "checked too (paler).\nThey are not used as 'no synapse here' when training, only the parts you checked by eye.")
        self.sp_radius = QtWidgets.QDoubleSpinBox(); self.sp_radius.setRange(0.5, 50); self.sp_radius.setValue(4.0)
        self.sp_radius.setSuffix(" µm"); self.sp_radius.setToolTip("Around the view centre, in the section plane, counts as checked")
        self.sp_depth = QtWidgets.QSpinBox(); self.sp_depth.setRange(0, 25); self.sp_depth.setValue(2)
        self.sp_depth.setSuffix(" sections"); self.sp_depth.setToolTip("Sections above and below the current one that count as checked")
        self.btn_next = QtWidgets.QPushButton("Go to the next unchecked part"); self.btn_next.setEnabled(False)
        self.btn_reset = QtWidgets.QPushButton("Reset progress"); self.btn_reset.setEnabled(False)
        self.btn_all_reviewed = QtWidgets.QPushButton("I reviewed all proposals: mark the cell checked…")
        self.btn_all_reviewed.setEnabled(False)
        self.btn_all_reviewed.setToolTip("For cells whose proposals you went through before ChATlas tracked this: counts the "
                                         "whole cell as checked by reviewing proposals,\nfor the kind(s) of the 'checking for' setting.")
        self.btn_all_checked = QtWidgets.QPushButton("I annotated every synapse: count the whole cell as checked…")
        self.btn_all_checked.setEnabled(False)
        self.btn_all_checked.setToolTip("When every synapse of the 'checking for' kind on this cell has a line: all membrane "
                                        "without a line becomes 'no synapse here' for training.")
        self.lbl_cover = QtWidgets.QLabel(""); self.lbl_cover.setWordWrap(True)
        self.lbl_counts = QtWidgets.QLabel("")
        for w in (self.bar_in, self.bar_out, legend, hrow("checked around the view:", self.sp_radius, self.sp_depth), hrow(self.btn_next, self.btn_reset),
                  self.btn_all_reviewed, self.btn_all_checked, self.lbl_cover, self.lbl_counts):
            v3.addWidget(w)
        L.addWidget(g3)

        g4 = QtWidgets.QGroupBox("4 · Session")
        v4 = QtWidgets.QVBoxLayout(g4)
        self.lbl_save = QtWidgets.QLabel("saved automatically"); self.lbl_save.setWordWrap(True)
        self.btn_save_as = QtWidgets.QPushButton("Save a copy…"); self.btn_save_as.setEnabled(False)
        self.btn_partners = QtWidgets.QPushButton("Analyse these synapses in Synapse partners"); self.btn_partners.setEnabled(False)
        for w in (self.lbl_save, self.btn_save_as, self.btn_partners):
            v4.addWidget(w)
        L.addWidget(g4)
        from .learn_panel import LearnPanel
        self.learn = LearnPanel(self)
        L.addWidget(self.learn)
        L.addStretch(1)

        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left); scroll.setMinimumWidth(430)
        split.addWidget(scroll)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.viewer = Viewer3D()
        right.addWidget(self.viewer)
        self.table, self.model = make_table()
        right.addWidget(self.table)
        right.setSizes([650, 230])
        split.addWidget(right)
        split.setSizes([430, 1100])

        last = QtCore.QSettings("ChATlas", "ChATlas").value("annotate/last_target", "")
        if last:
            self.ed_id.setText(str(last))            # the cell annotated last time
        self.btn_load.clicked.connect(self.load_cell)
        self.btn_resume.clicked.connect(self.resume)
        self.btn_ngl.clicked.connect(self.open_ngl)
        self.cb_mode.currentIndexChanged.connect(self._mode_changed)
        self.btn_next.clicked.connect(self.next_unchecked)
        self.btn_reset.clicked.connect(self.reset_progress)
        self.btn_all_reviewed.clicked.connect(self.mark_all_reviewed)
        self.btn_all_checked.clicked.connect(self.mark_all_checked)
        self.btn_save_as.clicked.connect(self.save_as)
        self.btn_partners.clicked.connect(self.to_partners)
        self.sp_radius.valueChanged.connect(self._params_changed)
        self.sp_depth.valueChanged.connect(self._params_changed)
        self.table.clicked.connect(self._row_clicked)
        # click on the cell (or a synapse) in 3D: Neuroglancer jumps there
        self.viewer.click_keys = {"target", "syn_in", "syn_out", "syn_bad", "soma"}
        self.viewer.clicked.connect(self._clicked_3d)

    # ------------------------------------------------------------------ load the target
    def load_cell(self, _=False, root=None, restore=None):
        txt = root if root is not None else self.ed_id.text()
        m = re.search(r"\d{6,}", str(txt))
        if not m:
            QtWidgets.QMessageBox.information(self, "Target cell", "Paste the root ID of the cell to annotate.")
            return
        rid = int(m.group(0))
        # the cell loaded so far: save it from its own Neuroglancer view, then let go of that view, so its lines
        # can never end up in the next cell's session
        if self.sess is not None and self._ngl_live():
            try:
                self._autosave()
            except Exception:
                pass
        self._ngl_target = None
        if self.ngl is not None:
            self.lbl_link.setText("Neuroglancer shows the previous cell: press <b>Open Neuroglancer</b> for this one")
        s, cave, meshes = self.ctx.settings, self.ctx.cave, self.ctx.meshes
        faces = max(int(getattr(s, "faces_target", 80000) or 80000), 40000)

        def job(log, progress, cancelled):
            progress(0, 0, "checking the root ID")
            try:
                cur, frac = cave.current_root(rid)
            except Exception as e:
                log(f"{rid}: could not check the ID ({e}); using it as given")
                cur, frac = rid, np.nan
            if cur != rid:
                log(f"{rid} is outdated -> current {cur} ({frac:.0%} of the old cell)")
            progress(0, 0, "loading the cell-type tables")
            try:
                labels = cave.labels()
            except Exception as e:                 # server down: carry on without types (mesh and EM are local)
                log(f"cell-type tables not available ({str(e).splitlines()[0][:90]}); continuing without them")
                labels = pd.DataFrame(columns=["root_id", "x", "y", "z", "cls", "any_type"])
            row = labels[labels.root_id == cur]
            soma = row[["x", "y", "z"]].iloc[0].to_numpy(float) if len(row) and row[["x", "y", "z"]].iloc[0].notna().all() else None
            info = dict(root_id=cur, requested=rid, cls=row.cls.iloc[0] if len(row) else "not in tables",
                        type=row.any_type.iloc[0] if len(row) and pd.notna(row.any_type.iloc[0]) else None, soma_vox=soma)
            progress(0, 0, "downloading the mesh")
            avail = meshes.ensure([cur], log=log, progress=progress, cancelled=cancelled)
            if cur not in avail:
                raise RuntimeError(f"no mesh available for {cur}")
            vv, ff = meshes.simplified(cur, faces)
            progress(0, 0, "sampling the cell surface")
            surf = meshes.sample(cur, 25.0, max_n=1_500_000)     # µm points on the full-resolution mesh
            progress(0, 0, "preparing the outline")
            tm = meshes.load(cur)
            fv, fff = np.asarray(tm.vertices) / 1000.0, np.asarray(tm.faces)
            slicer = MeshSlicer(fv, fff)
            frame = _face_frame(fv, fff)         # inside/outside test for short lines across the cleft
            del tm, fv, fff
            return info, vv, ff, surf, slicer, frame

        self.btn_load.setEnabled(False)
        run_in_thread(self, job, lambda out: self._loaded(out, restore), self._fail, self._progress, self.log)

    def _loaded(self, out, restore=None):
        self.btn_load.setEnabled(True)
        self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText("cell loaded")
        info, vv, ff, surf, self.slicer = out[:5]
        frame = out[5] if len(out) > 5 else (None, None)
        self._outline_at = None
        s = self.ctx.settings
        vox = np.asarray(s.voxel_nm, float)
        soma_um = info["soma_vox"] * vox / 1000 if info["soma_vox"] is not None else None
        self.sess = AnnotationSession(info["root_id"], vv, ff, vox_nm=vox, soma_um=soma_um, surface_pts=surf,
                                      face_centers=frame[0], face_normals=frame[1],
                                      radius_um=self.sp_radius.value(), depth_sections=self.sp_depth.value())
        self.sess.mode = self.cb_mode.currentData() or "inputs"
        self.info = info
        self.path = default_session_path(info["root_id"])
        self.ed_id.setText(str(info["root_id"]))
        QtCore.QSettings("ChATlas", "ChATlas").setValue("annotate/last_target", str(info["root_id"]))
        self._restore = None
        if restore is None and os.path.exists(self.path):
            if QtWidgets.QMessageBox.question(self, "Earlier session",
                                              f"There is a saved session for {info['root_id']}. Continue it?") == QtWidgets.QMessageBox.Yes:
                restore = load_session_file(self.path)
        if restore is not None:
            st, sess = restore
            if sess:
                ok = self.sess.apply_session_json(sess)
                self.sp_radius.setValue(self.sess.radius_um); self.sp_depth.setValue(self.sess.depth_sections)
                i = self.cb_mode.findData(self.sess.mode)
                self.cb_mode.blockSignals(True); self.cb_mode.setCurrentIndex(max(i, 0)); self.cb_mode.blockSignals(False)
                same = int(sess.get("n_vertices", -1)) == len(self.sess.verts)
                carried = getattr(self.sess, "carried_over", [])
                if same:
                    self.log("session restored" + ("" if ok else " (no progress saved)"))
                elif ok:
                    self.log("session restored; the cell's mesh was rebuilt since, progress carried over by position: "
                             + ", ".join(carried))
                else:
                    self.log("session restored (lines and rejections); the cell's mesh was rebuilt since and the "
                             "progress could not be carried over" + (": " + ", ".join(carried) if carried else ""))
            self._restore = st
            self.sess.classify([(i, a, b) for i, a, b in lines_from_state(st)])
        self.lbl_cell.setText(f"<b>{info['root_id']}</b> · {info['cls']} {info['type'] or ''}"
                              + ("" if soma_um is not None else "<br>no soma in the tables: progress starts from the cell's middle"))
        v = self.viewer
        v.clear()
        v.add_mesh_rgb("target", vv, ff, self._colors(), group="target", label=f"target {info['root_id']}")
        if soma_um is not None:
            v.add_points("soma", soma_um[None, :], STORE.get("target"), group="soma", labels=["soma"], size=16)
        v.reset_view()
        self._refresh_synapses()
        self._update_progress()
        for b in (self.btn_ngl, self.btn_next, self.btn_reset, self.btn_all_reviewed, self.btn_all_checked, self.btn_save_as,
                  self.btn_partners):
            b.setEnabled(True)
        self.learn.reset()
        self.log(f"annotation target {info['root_id']} loaded ({len(vv):,} vertices); next: Open Neuroglancer")

    def resume(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Resume an annotation session",
                                                        os.path.dirname(default_session_path(0)), "Session (*.json)")
        if not path:
            return
        try:
            st, sess = load_session_file(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Resume", f"Could not read {path}:\n{e}")
            return
        if not sess:
            QtWidgets.QMessageBox.information(self, "Resume", "This file is a Neuroglancer state without a ChATlas session; "
                                              "its synapse lines will be loaded, progress starts at zero.")
        target = (sess or {}).get("target")
        if not target:
            segs = [str(x).lstrip("!") for l in st.get("layers", []) if l.get("type") == "segmentation" for x in l.get("segments", [])]
            target = segs[0] if segs else self.ed_id.text()
        self.ed_id.setText(str(target))
        self.load_cell(root=str(target), restore=(st, sess))

    # ------------------------------------------------------------------ Neuroglancer
    def open_ngl(self):
        if self.sess is None:
            return
        try:
            from ..core.nglive import LiveNeuroglancer
            if self.ngl is None:
                self.ngl = LiveNeuroglancer()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Neuroglancer", f"Could not start Neuroglancer:\n{e}")
            return
        s = self.ctx.settings
        try:
            img, seg = image_source(self.ctx.cave), segmentation_source(self.ctx.cave)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Neuroglancer", f"Could not get the dataset's image source:\n{e}")
            return
        start = self.info["soma_vox"] if self.info["soma_vox"] is not None else self.sess.um_to_vox(self.sess.verts.mean(0))
        anns = []
        if self._restore is not None:
            for layer in self._restore.get("layers", []):
                if layer.get("name") == "synapses":
                    anns = [a for a in layer.get("annotations", []) if a.get("type") == "line"]
            pos = self._restore.get("position")
            if pos:
                start = pos
        self.ngl.setup(img, seg, self.sess.target, start, vox_nm=s.voxel_nm, annotations=anns,
                       cell_color=STORE.get("target"))
        self._ngl_target = int(self.sess.target)
        self.ngl.open_browser()
        self._last_pos = None
        self._last_lines_key = None
        self._outline_at = None
        self.timer.start()
        self.lbl_link.setText(f"Neuroglancer running: <a href='{self.ngl.url}'>{self.ngl.url}</a> (opened in your browser)")
        self.lbl_link.setOpenExternalLinks(True)
        self.learn._refresh()
        self.log(f"Neuroglancer opened at {self.ngl.url}. If the cell does not appear, log in when Neuroglancer asks.")

    CAND_SKIP_UM = 3.0

    def _outside_current_candidate(self, path):
        L = self.learn
        cands = getattr(L, "cands", None)
        if not cands or getattr(L, "mode", None) == "check":
            return path
        c = cands[min(max(int(getattr(L, "idx", 0)), 0), len(cands) - 1)]
        cur = np.asarray(c.get("pos_um"), float) if c.get("pos_um") is not None else None
        if cur is None:
            return path
        P = self.sess.vox_to_um(np.asarray(path, float))
        far = np.hypot(P[:, 0] - cur[0], P[:, 1] - cur[1]) > self.CAND_SKIP_UM
        return [p for p, k in zip(path, far) if k]

    def _poll(self):
        if self.sess is not None and not self._ngl_live():
            self.learn.on_poll()                       # reviewing inside ChATlas: accepted lines still arrive
        if not self._ngl_live():                       # Neuroglancer still shows another cell: never read its lines
            return
        try:
            pos, lines, st = self.ngl.read()
        except Exception:
            return
        changed = False
        path = self.ngl.take_positions()
        if pos is not None and (not path or np.any(np.abs(path[-1] - pos) > 1e-3)):
            path.append(pos)
        if path and (self._last_pos is None or np.any(np.abs(path[-1] - self._last_pos) > 1e-3) or len(path) > 1):
            self._last_pos = path[-1]
            # while reviewing proposed synapses the view jumps from candidate to candidate: looking at one candidate
            # is not checking the area around it, so views right at the candidate being shown do not count
            counted = self._outside_current_candidate(path)
            if counted and self.sess.update_path(counted):
                self._recolor_due = True
                changed = True
            self.viewer.mark(self.sess.vox_to_um(path[-1]), color="#ffffff", key="__here__")
        if pos is not None:
            self._update_outline(pos)
        key = tuple((i, tuple(np.round(a, 1)), tuple(np.round(b, 1))) for i, a, b in lines)
        if key != self._last_lines_key:
            self._last_lines_key = key
            self.sess.classify(lines)
            self._refresh_synapses()
            changed = True
        if self._recolor_due:
            self._recolor_due = False
            self.viewer.update_rgb("target", self._colors())
            self._update_progress()
        if changed:
            self._dirty = True
        self.learn.on_poll()
        if self._dirty and time.time() - self._last_save > 3:
            self._autosave(st)

    def _update_outline(self, pos_vox, force=False):
        """Redraw the target's outline in Neuroglancer when the section changes or the view moves far."""
        if getattr(self, "slicer", None) is None or self.ngl is None:
            return
        c = self.sess.vox_to_um(pos_vox)
        z_vox = float(np.floor(float(pos_vox[2]))) + 0.5         # Neuroglancer shows section floor(z); its centre
        if not force and self._outline_at is not None:
            z0, xy0 = self._outline_at
            if z0 == z_vox and np.linalg.norm(c[:2] - xy0) < 8:
                return
        z_um = z_vox * self.sess.vox_nm[2] / 1000.0
        seg = self.slicer.section(z_um, center_xy=c[:2], radius_um=30, max_segments=1200)
        vox = np.asarray(seg, float) * 1000.0 / self.sess.vox_nm
        vox[:, :, 2] = z_vox
        try:
            self.ngl.set_outline(vox)
            self._outline_at = (z_vox, c[:2].copy())
        except Exception as e:
            self.log(f"outline: {e}")

    # ------------------------------------------------------------------ progress
    def _colors(self):
        S = self.sess
        rgb = np.tile(_rgb(UNCHECKED), (len(S.verts), 1))
        # paler first (reviewed proposals), then checked by eye on top
        for (ci, co), (c_in, c_out, c_both) in (((S.covered("input"), S.covered("output")), (REV_INPUT, REV_OUTPUT, REV_BOTH)),
                                                ((S.checked["input"], S.checked["output"]), (INPUT_COLOR, OUTPUT_COLOR, BOTH_COLOR))):
            rgb[ci & ~co] = _rgb(c_in)
            rgb[co & ~ci] = _rgb(c_out)
            rgb[ci & co] = _rgb(c_both)
        return rgb

    def refresh_progress(self):
        """Recolour the cell and update the bars (after progress changed outside the Neuroglancer polling)."""
        if self.sess is None:
            return
        self.viewer.update_rgb("target", self._colors())
        self._update_progress()
        self._dirty = True

    def _update_progress(self):
        S = self.sess
        self.bar_in.setValue(int(round(S.fraction_covered("input") * 1000)))
        self.bar_out.setValue(int(round(S.fraction_covered("output") * 1000)))
        parts = []
        for k, label in (("input", "inputs"), ("output", "outputs")):
            eye, rev = S.fraction_checked(k), S.fraction_reviewed_only(k)
            if rev > 0.0005:
                parts.append(f"{label}: {eye:.0%} by eye + {rev:.0%} by reviewing proposals")
        pending = len(getattr(self.learn, "cands", []) or [])
        if pending:
            parts.append(f"{pending} proposals still to review")
        self.lbl_cover.setText(" · ".join(parts))
        n_in, n_out, n_bad = self.sess.counts()
        self.lbl_counts.setText(f"{n_in} inputs · {n_out} outputs" + (f" · <span style='color:{PROBLEM_COLOR}'>{n_bad} need a look</span>"
                                                                     if n_bad else ""))

    def _params_changed(self):
        if self.sess is not None:
            self.sess.radius_um = self.sp_radius.value()
            self.sess.depth_sections = self.sp_depth.value()

    def _mode_changed(self):
        if self.sess is not None:
            self.sess.mode = self.cb_mode.currentData()
            self.log(f"now checking the cell for {self.sess.mode if self.sess.mode != 'both' else 'inputs and outputs'}")

    def next_unchecked(self):
        if self.sess is None:
            return
        p = self.sess.next_unchecked()
        if p is None:
            what = {"inputs": "inputs", "outputs": "outputs", "both": "inputs and outputs"}[self.sess.mode]
            QtWidgets.QMessageBox.information(self, "Progress", f"The whole cell has been checked for {what}.")
            return
        self.viewer.mark(p, color="#ffcc00", key="__next__")
        if self._ngl_live():
            self.ngl.go_to(self.sess.um_to_vox(p))
        else:
            self.log(f"next unchecked part at {np.round(self.sess.um_to_vox(p)).astype(int).tolist()} (voxels)")

    def mark_all_reviewed(self):
        if self.sess is None:
            return
        from ..core.annotate import MODE_KINDS
        kinds = MODE_KINDS.get(self.sess.mode, ("input",))
        what = " and ".join(k + "s" for k in kinds)
        if QtWidgets.QMessageBox.question(
                self, "Mark as checked",
                f"Count the whole cell as checked for {what} by reviewing the synapse learner's proposals?\n\n"
                "Do this only if you went through all proposals over the whole cell. It is used for progress; "
                "training still uses only the parts you checked by eye as 'no synapse here'.") != QtWidgets.QMessageBox.Yes:
            return
        for k in kinds:
            self.sess.reviewed[k][:] = True
        self.refresh_progress()
        self.log(f"whole cell counted as checked for {what} by reviewing proposals")

    def mark_all_checked(self):
        if self.sess is None:
            return
        from ..core.annotate import MODE_KINDS
        kinds = MODE_KINDS.get(self.sess.mode, ("input",))
        what = " and ".join(k + "s" for k in kinds)
        n = sum(1 for x in self.sess.synapses if x.get("direction") in kinds)
        if QtWidgets.QMessageBox.question(
                self, "Count the whole cell as checked",
                f"Count the whole cell as checked for {what}?\n\nThis cell has {n} {what} annotated. Do this only if every "
                f"{' and every '.join(kinds)} synapse on the cell has a line: for training, all membrane without a line then "
                f"counts as 'no synapse here', so a missed synapse would teach the network the wrong thing.\n\n"
                "Reset progress undoes it.") != QtWidgets.QMessageBox.Yes:
            return
        for k in kinds:
            self.sess.checked[k][:] = True
        self.viewer.update_rgb("target", self._colors())
        self._update_progress()
        self._dirty = True
        self._autosave()
        self.log(f"whole cell counted as checked for {what}")

    def reset_progress(self):
        if self.sess is None:
            return
        what = {"inputs": "inputs", "outputs": "outputs", "both": "both inputs and outputs"}[self.sess.mode]
        if QtWidgets.QMessageBox.question(self, "Reset progress",
                                          f"Mark the whole cell as unchecked for {what} again? Synapses are kept.") \
                != QtWidgets.QMessageBox.Yes:
            return
        self.sess.reset_progress()
        self.viewer.update_rgb("target", self._colors())
        self._update_progress()
        self._dirty = True

    # ------------------------------------------------------------------ synapses
    def _refresh_synapses(self):
        S = self.sess.synapses
        v = self.viewer
        for g in ("syn_in", "syn_out", "syn_bad"):
            v.remove_group(g)
        groups = {"input": ("syn_in", INPUT_COLOR), "output": ("syn_out", OUTPUT_COLOR)}
        for d, (g, col) in groups.items():
            pts = [x["site_um"] for x in S if x["direction"] == d]
            labs = [f"{d} {x['id'][:8]} · {x['dist_soma_um']:.0f} µm from soma" for x in S if x["direction"] == d]
            if pts:
                v.add_points(g, np.array(pts), col, group=g, labels=labs, size=11)
        bad = [x for x in S if x["direction"] not in groups]
        if bad:
            v.add_points("syn_bad", np.array([x["site_um"] for x in bad]), PROBLEM_COLOR, group="syn_bad",
                         labels=["both ends on the target" if x["target_end"] == "both" else "neither end touches the target"
                                 for x in bad], size=11)
        v.render()
        rows = [dict(id=x["id"][:12], direction=x["direction"],
                     line={"A": "target → partner", "B": "partner → target", "both": "both ends on target",
                           "none": "neither end on target"}[x["target_end"]],
                     dist_soma_um=round(x["dist_soma_um"], 1),
                     x=int(round(x["a_vox"][0])), y=int(round(x["a_vox"][1])), z=int(round(x["a_vox"][2])), _full=x["id"])
                for x in S]
        df = pd.DataFrame(rows, columns=["id", "direction", "line", "dist_soma_um", "x", "y", "z", "_full"])
        self._syn_ids = list(df["_full"])
        self.model.set(df.drop(columns="_full"))
        self._update_progress()

    def _clicked_3d(self, key, pos):
        if self.sess is None:
            return
        self.viewer.mark(pos, color="#ffffff", key="__pick__")
        if not self._ngl_live():
            self.log("click the cell after opening Neuroglancer to jump there")
            return
        self.ngl.go_to(self.sess.um_to_vox(pos))

    def _row_clicked(self, idx):
        if self.sess is None or idx.row() >= len(self._syn_ids):
            return
        sid = self._syn_ids[idx.row()]
        x = next((s for s in self.sess.synapses if s["id"] == sid), None)
        if x is None:
            return
        self.viewer.mark(x["site_um"], color="#ffffff", key="__pick__")
        if self._ngl_live():
            self.ngl.go_to(self.sess.um_to_vox(x["site_um"]))

    # ------------------------------------------------------------------ saving
    def add_line(self, aid, a_vox, b_vox):
        """Add a synapse line (presynaptic end first): into Neuroglancer if it is open (read back by the poll),
        otherwise straight into the session's state, which is saved and given to Neuroglancer when it opens."""
        if self._ngl_live():
            self.ngl.add_line(aid, a_vox, b_vox)
            return
        if self._restore is None:
            self._restore = self._state_for_save()
        layers = self._restore.setdefault("layers", [])
        syn = [l for l in layers if l.get("name") == "synapses"]
        if not syn:
            layers.append({"type": "annotation", "name": "synapses", "annotations": []})
            syn = [layers[-1]]
        syn[0].setdefault("annotations", []).append(
            {"type": "line", "id": str(aid), "pointA": [float(v) for v in a_vox], "pointB": [float(v) for v in b_vox]})
        self.sess.classify([(i, a, b) for i, a, b in lines_from_state(self._restore)])
        self._refresh_synapses()
        self._dirty = True
        self._autosave()

    def replace_line(self, aid, a_vox, b_vox):
        """Move both ends of a line already drawn (in Neuroglancer, or in the saved state when it is closed)."""
        if self._ngl_live():
            if not self.ngl.replace_line(aid, a_vox, b_vox):
                self.ngl.add_line(aid, a_vox, b_vox)
            return
        if self._restore is None:
            self._restore = self._state_for_save()
        for l in self._restore.get("layers", []):
            if l.get("name") == "synapses":
                for x in l.get("annotations", []):
                    if str(x.get("id")) == str(aid):
                        x["pointA"] = [float(v) for v in a_vox]
                        x["pointB"] = [float(v) for v in b_vox]
        self.sess.classify([(i, a, b) for i, a, b in lines_from_state(self._restore)])
        self._refresh_synapses()
        self._dirty = True
        self._autosave()

    def _syn_layer_json(self, create=False):
        if self._restore is None:
            self._restore = self._state_for_save()
        layers = self._restore.setdefault("layers", [])
        syn = [l for l in layers if l.get("name") == "synapses"]
        if not syn and create:
            layers.append({"type": "annotation", "name": "synapses", "annotations": []})
            syn = [layers[-1]]
        return syn[0] if syn else None

    def _lines_changed(self):
        self.sess.classify([(i, a, b) for i, a, b in lines_from_state(self._restore)])
        self._refresh_synapses()
        self._dirty = True
        self._autosave()

    def line_notes(self):
        """{line id: description} of the synapse lines."""
        st = self._state_for_save()
        for l in st.get("layers", []):
            if l.get("name") == "synapses":
                return {str(x.get("id")): (x.get("description") or "") for x in l.get("annotations", [])}
        return {}

    def remove_line(self, aid):
        """Delete a synapse line; returns (pointA, pointB, description) for undo, or None."""
        if self._ngl_live():
            return self.ngl.remove_line(aid)
        syn = self._syn_layer_json()
        if syn is None:
            return None
        anns = syn.get("annotations", [])
        for k, x in enumerate(anns):
            if str(x.get("id")) == str(aid):
                del anns[k]
                self._lines_changed()
                return np.asarray(x["pointA"], float), np.asarray(x["pointB"], float), x.get("description")
        return None

    def set_line_note(self, aid, text):
        if self._ngl_live():
            return self.ngl.set_line_note(aid, text)
        syn = self._syn_layer_json()
        for x in (syn or {}).get("annotations", []):
            if str(x.get("id")) == str(aid):
                if text:
                    x["description"] = text
                else:
                    x.pop("description", None)
                self._dirty = True
                self._autosave()
                return True
        return False

    def _ngl_live(self):
        """Neuroglancer is open and shows the cell loaded now (not a cell loaded before it)."""
        return (self.ngl is not None and self.sess is not None
                and getattr(self, "_ngl_target", None) == int(self.sess.target))

    def _state_for_save(self, st=None):
        if self._ngl_live():
            return (st or self.ngl.viewer.state).to_json()
        if self._restore is not None:
            return self._restore
        return {"dimensions": {a: [float(n) * 1e-9, "m"] for a, n in zip("xyz", self.ctx.settings.voxel_nm)},
                "layers": [{"type": "segmentation", "name": "cells", "segments": [str(self.sess.target)]},
                           {"type": "annotation", "name": "synapses", "annotations": []}]}

    def _autosave(self, st=None):
        if self.sess is None or self.path is None:
            return
        try:
            self.sess.save(self.path, self._state_for_save(st))
            self._dirty = False
            self._last_save = time.time()
            self.lbl_save.setText(f"saved automatically · {time.strftime('%H:%M:%S')}<br><small>{self.path}</small>")
        except Exception as e:
            self.lbl_save.setText(f"<span style='color:{PROBLEM_COLOR}'>autosave failed: {e}</span>")

    def save_as(self):
        if self.sess is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the session", self.path or "", "Session (*.json)")
        if path:
            self.sess.save(path, self._state_for_save())
            self.log(f"session saved to {path}")

    def to_partners(self):
        if self.sess is None:
            return
        self._autosave()
        if not self.sess.synapses:
            QtWidgets.QMessageBox.information(self, "No synapses", "Annotate some synapses first.")
            return
        self.open_in_partners.emit(self.path)

    # ------------------------------------------------------------------ misc
    def _progress(self, i, n, msg):
        self.prog.setMaximum(n if n > 0 else 0); self.prog.setValue(i); self.prog_lbl.setText(msg)

    def _fail(self, msg):
        self.btn_load.setEnabled(True)
        self.prog.setMaximum(1); self.prog.setValue(0); self.prog_lbl.setText("failed")
        self.log("ERROR: " + msg.splitlines()[0])
        QtWidgets.QMessageBox.critical(self, "Annotate", msg[:3000])

    def recolor_all(self):
        if self.sess is not None:
            self.viewer.update_rgb("target", self._colors())
            self.viewer.set_color("soma", STORE.get("target"))

    def shutdown(self):
        """Save before the app closes."""
        if self._dirty:
            self._autosave()
