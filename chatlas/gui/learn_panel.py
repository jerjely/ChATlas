"""Annotate tab, extra panels: the cell-only EM view and the synapse learner (train, propose, review)."""
import json
import os
import re
import subprocess
import sys

import numpy as np
from qtpy import QtCore, QtWidgets

from ..core.annotate import AnnotationSession, MeshSlicer, _face_frame, load_session_file
from ..core.config import DATA_DIR
from ..core.ngl import image_source
from .common import hrow, run_in_thread

MODEL_DIR = os.path.join(DATA_DIR, "synapse_models")
INPUT_COLOR, OUTPUT_COLOR, CAND_COLOR = "#ff3b6b", "#3aa0ff", "#ffcc00"


def _ensure_imagecodecs(log, progress):
    """The dataset's EM is stored as JPEG XL, which CloudVolume decodes with imagecodecs: install it if missing."""
    try:
        import imagecodecs  # noqa: F401
        return
    except Exception:
        pass
    progress(0, 0, "installing imagecodecs (needed to read the EM)")
    log("installing imagecodecs (the EM is stored as JPEG XL)")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--no-warn-script-location", "imagecodecs"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("could not install imagecodecs (needed to read the EM):\n" + (r.stderr or r.stdout)[-2000:]
                           + "\n\nIn Terminal: \"" + sys.executable + "\" -m pip install imagecodecs")
    import importlib
    importlib.invalidate_caches()


def _order_along(cands, sess):
    """Visit order for reviewing: start at the candidate nearest the soma (or the first), then always go to the
    nearest one not yet visited, so consecutive candidates are close and Neuroglancer can reuse its EM."""
    if len(cands) < 3:
        return cands
    P = np.array([c["pos_um"] for c in cands], float)
    start = int(np.argmin(np.linalg.norm(P - sess.soma_um, axis=1))) if sess.soma_um is not None else 0
    left = np.ones(len(P), bool)
    order, cur = [], start
    for _ in range(len(P)):
        order.append(cur)
        left[cur] = False
        if not left.any():
            break
        idx = np.flatnonzero(left)
        cur = int(idx[np.argmin(((P[idx] - P[cur]) ** 2).sum(1))])
    return [cands[i] for i in order]


def state_lines(st):
    """Lines of the annotation layer to learn from: 'synapses' if present, otherwise the layer with most lines
    (never ChATlas's 'outline')."""
    layers = [l for l in st.get("layers", []) if l.get("type") == "annotation" and l.get("name") != "outline"]
    named = [l for l in layers if l.get("name") == "synapses"]
    if not layers:
        return [], None
    lay = named[0] if named else max(layers, key=lambda l: len(l.get("annotations", [])))
    return [(a.get("id"), a["pointA"], a["pointB"]) for a in lay.get("annotations", []) if a.get("type") == "line"], lay.get("name")


def visible_segments(st):
    return [str(x) for l in st.get("layers", []) if l.get("type") == "segmentation"
            for x in l.get("segments", []) if not str(x).startswith("!")]



def checked_reliable(sjs, sess=None):
    """Whether a saved session's 'checked' parts can be trusted as 'no synapse' ground: saved by 1.14.4 or later
    (where only what was looked at counts), or the whole cell was marked checked by hand."""
    if sjs.get("checked_reliable"):
        return True
    if str(sjs.get("saved", "")) >= "2026-12-20 12:30":          # 1.14.4 and later, before the flag existed
        return True
    if sess is not None:
        kinds = [k for k in sess.checked if sess.checked[k].size]
        if kinds and max(float(sess.checked[k].mean()) for k in kinds) >= 0.98:
            return True
    return False

class ReferenceDialog(QtWidgets.QDialog):
    def __init__(self, segs, n_lines, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add a reference cell")
        f = QtWidgets.QFormLayout(self)
        self.cb_cell = QtWidgets.QComboBox(); self.cb_cell.setEditable(True); self.cb_cell.addItems(segs)
        self.cb_dir = QtWidgets.QComboBox()
        self.cb_dir.addItem("all are outputs of this cell (whichever way drawn)", "output")
        self.cb_dir.addItem("all are inputs of this cell (whichever way drawn)", "input")
        self.cb_dir.addItem("lines go presynaptic → postsynaptic", "lines")
        self.cb_dir.addItem("unknown (learn only 'synapse here')", "unknown")
        self.cb_dir.setCurrentIndex(3)
        self.ck_all = QtWidgets.QCheckBox("(nearly) all synapses of this kind on this cell are annotated")
        self.ck_all.setChecked(True)
        self.ck_all.setToolTip("Then membrane far from every line is used as 'no synapse'. "
                               "Without it, only the lines are used (no 'no synapse' examples from this cell).")
        f.addRow(QtWidgets.QLabel(f"{n_lines} line annotations in the file."))
        f.addRow("cell:", self.cb_cell)
        f.addRow("direction of the lines:", self.cb_dir)
        f.addRow(self.ck_all)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        f.addRow(bb)


def annotated_sessions(folder):
    """Saved ChATlas sessions: [dict(path, target, lines, mode, saved, policy, sjs)], most lines first."""
    out = []
    try:
        names = os.listdir(folder)
    except OSError:
        return out
    for f in names:
        # only the live session of each cell (target_<id>.json), not copies kept beside it
        if not (f.startswith("target_") and f.endswith(".json") and f[len("target_"):-len(".json")].isdigit()):
            continue
        p = os.path.join(folder, f)
        try:
            st, sjs = load_session_file(p)
            lines, _ = state_lines(st)
        except Exception:
            continue
        if not sjs or not sjs.get("target"):
            continue
        out.append(dict(path=p, target=str(sjs["target"]), lines=lines, mode=sjs.get("mode", ""),
                        saved=str(sjs.get("saved", ""))[:10], sjs=sjs,
                        # version-2 sessions draw every line pre -> post; older ones did not record it
                        policy="lines" if int(sjs.get("version", 1)) >= 2 else "unknown"))
    return sorted(out, key=lambda c: -len(c["lines"]))


class AnnotatedCellsDialog(QtWidgets.QDialog):
    def __init__(self, folder, target, have, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add annotated cells as reference cells")
        self.resize(620, 460)
        v = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QLabel("Your saved annotation sessions. Ticked cells are added as reference cells, so Train "
                             "learns from all of them. Each adds its mesh and EM to memory and makes training "
                             "longer; cells with few lines add little.")
        t.setWordWrap(True)
        v.addWidget(t)
        self.ck_all = QtWidgets.QCheckBox("select all")
        v.addWidget(self.ck_all)
        self.lst = QtWidgets.QListWidget()
        v.addWidget(self.lst, 1)
        self.cells = annotated_sessions(folder)
        for c in self.cells:
            why = ("the target cell" if c["target"] == target else "already added" if c["target"] in have
                   else "no lines" if not c["lines"] else "")
            it = QtWidgets.QListWidgetItem(f"{c['target']}   {len(c['lines'])} lines   {c['mode']}   {c['saved']}"
                                           + (f"   ({why})" if why else "")
                                           + ("" if c["policy"] == "lines" or why else "   (older session: direction unknown)"))
            if why:
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEnabled & ~QtCore.Qt.ItemIsUserCheckable)
            else:
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Unchecked)
            it.setData(QtCore.Qt.UserRole, bool(why))
            self.lst.addItem(it)
        self.lbl = QtWidgets.QLabel("")
        v.addWidget(self.lbl)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.btn_ok = bb.button(QtWidgets.QDialogButtonBox.Ok)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.ck_all.toggled.connect(self._all)
        self.lst.itemChanged.connect(lambda *_: self._count())
        if not self.cells:
            self.lbl.setText("No saved sessions found in " + folder)
        self._count()

    def _usable(self):
        return [i for i in range(self.lst.count()) if not self.lst.item(i).data(QtCore.Qt.UserRole)]

    def _all(self, on):
        for i in self._usable():
            self.lst.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)

    def chosen(self):
        return [self.cells[i] for i in self._usable() if self.lst.item(i).checkState() == QtCore.Qt.Checked]

    def _count(self):
        c = self.chosen()
        self.lbl.setText(f"{len(c)} cell(s), {sum(len(x['lines']) for x in c)} lines selected" if c else
                         self.lbl.text() if not self.cells else "nothing selected")
        self.btn_ok.setText(f"Add {len(c)} cell(s)" if c else "Add")
        self.btn_ok.setEnabled(bool(c))


class LearnPanel(QtWidgets.QWidget):
    """Lives in the Annotate tab's left column; `tab` is the AnnotateTab (session, Neuroglancer, 3D viewer)."""

    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.store = None
        self.learner = None
        self.cands = []
        self.idx = 0
        self._n_accepted = 0
        import queue
        self._refined = queue.Queue()          # (id, a, b, partner) from the background line placement
        self._build()
        self.reset()

    # ------------------------------------------------------------------ layout
    def _build(self):
        L = QtWidgets.QVBoxLayout(self); L.setContentsMargins(0, 0, 0, 0)
        g5 = QtWidgets.QGroupBox("5 · Cell-only EM")
        v5 = QtWidgets.QVBoxLayout(g5)
        info = QtWidgets.QLabel("Shows only the target and a band around its membrane; the rest of the EM is dimmed. "
                                "The EM is downloaded in blocks as you go and kept on disk.")
        info.setWordWrap(True)
        self.sp_band = QtWidgets.QDoubleSpinBox(); self.sp_band.setRange(0.1, 3.0); self.sp_band.setSingleStep(0.1)
        self.sp_band.setValue(0.5); self.sp_band.setSuffix(" µm")
        self.sp_band.setToolTip("How much EM to keep around the target's membrane (the partner's vesicles / ribbon "
                                "are within ~0.3 µm of the cleft)")
        self.ck_meshmask = QtWidgets.QCheckBox("outline from the cell's mesh (faster, no segmentation download)")
        self.ck_meshmask.setChecked(QtCore.QSettings("ChATlas", "ChATlas").value("learn/meshmask", "true") == "true")
        self.ck_meshmask.setToolTip("New EM blocks need only the EM itself; the cell's outline is cut from its mesh. "
                                    "Untick to take the outline from the segmentation (exact, but needs the dataset "
                                    "server for every block).")
        self.ck_meshmask.toggled.connect(self._meshmask_toggled)
        self.btn_em = QtWidgets.QPushButton("Show cell-only EM in Neuroglancer")
        self.btn_em.setToolTip("In Neuroglancer the layer 'cell-only EM' has sliders: 'dim' (how dark the rest gets) "
                               "and 'only_cell' (hide the rest completely)")
        self.btn_dl = QtWidgets.QPushButton("Download the EM around the whole cell")
        self.btn_dl.setToolTip("Optional: everything at once (the learner also downloads what it needs by itself)")
        self.lbl_em = QtWidgets.QLabel(""); self.lbl_em.setWordWrap(True)
        for w in (info, hrow("band around the membrane:", self.sp_band), self.ck_meshmask, self.btn_em, self.btn_dl, self.lbl_em):
            v5.addWidget(w)
        L.addWidget(g5)

        g6 = QtWidgets.QGroupBox("6 · Learn synapses")
        v6 = QtWidgets.QVBoxLayout(g6)
        self.lbl_torch = QtWidgets.QLabel(""); self.lbl_torch.setWordWrap(True)
        self.btn_torch = QtWidgets.QPushButton("Install PyTorch (about 200–300 MB, needs internet)")
        how = QtWidgets.QLabel(
            "Learns from your lines (synapses) and from the parts you checked without finding one (no synapse), "
            "then proposes synapses in the parts not checked yet. Review them in Neuroglancer: "
            "<b>Y</b> accept (becomes a line), <b>N</b> reject (teaches 'no synapse'), <b>J</b> (or ]) next, <b>K</b> (or [) back, "
            "<b>P</b> moves the last accepted line to the next likely partner cell. Train again after a round of reviews: it gets better each time.")
        how.setWordWrap(True)
        self.btn_ref = QtWidgets.QPushButton("Add a reference cell…")
        self.btn_ref.setToolTip("Another cell with many synapses annotated (a Neuroglancer state or ChATlas session)")
        self.lbl_refs = QtWidgets.QLabel("no reference cells"); self.lbl_refs.setWordWrap(True)
        self.btn_refs_all = QtWidgets.QPushButton("Add annotated cells…")
        self.btn_refs_all.setToolTip("Pick any or all of your saved annotation sessions as reference cells at once")
        self.sp_epochs = QtWidgets.QSpinBox(); self.sp_epochs.setRange(4, 200); self.sp_epochs.setValue(40)
        self.sp_epochs.setSuffix(" epochs")
        self.btn_train = QtWidgets.QPushButton("Train"); self.btn_train.setObjectName("primary")
        self.btn_cancel = QtWidgets.QPushButton("Cancel"); self.btn_cancel.setEnabled(False)
        self.ck_gpu = QtWidgets.QCheckBox("use the GPU (Apple silicon / NVIDIA)")
        self.ck_gpu.setChecked(QtCore.QSettings("ChATlas", "ChATlas").value("learn/gpu", "true") == "true")
        self.ck_gpu.setToolTip("Much faster. Untick if training fails or the model does not learn: the CPU always works.")
        self.ck_gpu.toggled.connect(lambda on: QtCore.QSettings("ChATlas", "ChATlas").setValue("learn/gpu", "true" if on else "false"))
        self.btn_networks = QtWidgets.QPushButton("Networks…")
        self.btn_networks.setToolTip("Your networks and the shared ones (e.g. 'w45 inhibitory'): load one to find synapses, "
                                     "or retrain it on this cell")
        self.ck_finetune = QtWidgets.QCheckBox("retrain the loaded network (fine-tune)")
        self.ck_finetune.setToolTip("Train adapts the loaded network (e.g. a shared one) to this cell's annotations instead "
                                    "of starting from zero. The result is your own network with a new name, e.g. "
                                    "'w45 inhibitory (tuned on <cell>)'; the shared one is not changed")
        self.prog = QtWidgets.QProgressBar(); self.prog_lbl = QtWidgets.QLabel("")
        self.lbl_model = QtWidgets.QLabel("no model yet"); self.lbl_model.setWordWrap(True)
        self.cb_where = QtWidgets.QComboBox()
        self.cb_where.addItem("in the parts not checked yet", "unchecked")
        self.cb_where.addItem("on the whole cell", "all")
        self.sp_thr = QtWidgets.QDoubleSpinBox(); self.sp_thr.setRange(0.05, 0.99); self.sp_thr.setSingleStep(0.05)
        self.sp_thr.setValue(0.5); self.sp_thr.setPrefix("certainty ≥ ")
        self.sp_thr.setToolTip("Set after training: the certainty at which the model found 90 % of the synapses it "
                               "had not seen. Lower finds more (and more false ones).")
        self.cb_order = QtWidgets.QComboBox()
        self.cb_order.addItem("review in order along the cell (faster)", "path")
        self.cb_order.addItem("review the most certain first", "certainty")
        self.cb_order.setToolTip("Along the cell: each candidate is next to the previous one, so Neuroglancer reuses the "
                                 "EM it just loaded instead of jumping across the cell")
        self.ck_local = QtWidgets.QCheckBox("review with the EM saved on this computer (faster)")
        self.ck_local.setToolTip("Shows the downloaded EM (the cell and the band around it) and switches off the EM "
                                 "streamed from the internet. Outside the band the image is black.")
        self.ck_local.toggled.connect(self._local_em_toggled)
        self.btn_find = QtWidgets.QPushButton("Find synapses")
        self.lbl_cand = QtWidgets.QLabel(""); self.lbl_cand.setWordWrap(True)
        self.ck_stay = QtWidgets.QCheckBox("after Y, stay to check the line (J goes on)")
        self.ck_stay.setChecked(QtCore.QSettings("ChATlas", "ChATlas").value("learn/stay", "true") == "true")
        self.ck_stay.setToolTip("Shows the new line and names the partner cell before moving to the next candidate")
        self.ck_stay.toggled.connect(lambda on: QtCore.QSettings("ChATlas", "ChATlas").setValue("learn/stay", "true" if on else "false"))
        self.btn_here = QtWidgets.QPushButton("Review here, without Neuroglancer (faster)")
        self.btn_here.setToolTip("Shows each candidate's EM with the target's outline and the proposed line in ChATlas; "
                                 "Y accept, N reject, J next, K back, ↑/↓ sections")
        self.btn_here.clicked.connect(self.review_here)
        self.btn_check_lines = QtWidgets.QPushButton("Check my lines one by one…")
        self.btn_check_lines.setToolTip("Steps through the lines you drew, in the same view as the synapse review: "
                                        "Y correct, N wrong (removes it), click to move an end. Checked lines are marked "
                                        "remembered in the session and skipped next time.")
        self.btn_check_lines.clicked.connect(self.check_lines)
        self.btn_back = QtWidgets.QPushButton("◀ K")
        self.btn_acc = QtWidgets.QPushButton("Accept (Y)")
        self.btn_rej = QtWidgets.QPushButton("Reject (N)")
        self.btn_skip = QtWidgets.QPushButton("J ▶")
        self.btn_partner = QtWidgets.QPushButton("Other partner (P)")
        self.btn_partner.setToolTip("Moves the partner end of the last accepted line to the next cell touching the target "
                                    "at that site (up to 3 are offered)")
        self.btn_check_partners = QtWidgets.QPushButton("Check the partner ends on lines already drawn")
        self.btn_check_partners.setToolTip("Tests how often the automatic partner end lands in the right cell, on 40 lines "
                                           "of each reference cell and of this cell (needs the segmentation server)")
        for w in (self.lbl_torch, self.btn_torch, how, hrow(self.btn_ref, self.btn_refs_all), self.lbl_refs,
                  hrow(self.sp_epochs, self.btn_train, self.btn_cancel), self.ck_finetune, self.ck_gpu,
                  hrow(self.btn_networks), self.prog, self.prog_lbl,
                  self.lbl_model, hrow(self.cb_where, self.sp_thr), self.cb_order, self.ck_local, self.btn_find, self.lbl_cand,
                  self.btn_here, self.btn_check_lines, hrow(self.btn_back, self.btn_acc, self.btn_rej, self.btn_skip), self.btn_partner, self.ck_stay,
                  self.btn_check_partners):
            v6.addWidget(w)
        L.addWidget(g6)

        self.btn_em.clicked.connect(self.show_cell_em)
        self.btn_dl.clicked.connect(self.download_all)
        self.btn_torch.clicked.connect(self.install_torch)
        self.btn_ref.clicked.connect(self.add_reference)
        self.btn_refs_all.clicked.connect(self.add_annotated_cells)
        self.btn_train.clicked.connect(self.train)
        self.btn_cancel.clicked.connect(self.cancel)
        self.btn_networks.clicked.connect(self.networks)
        self.btn_find.clicked.connect(self.find)
        self.btn_acc.clicked.connect(lambda: self.review("accept"))
        self.btn_rej.clicked.connect(lambda: self.review("reject"))
        self.btn_skip.clicked.connect(lambda: self.review("skip"))
        self.btn_back.clicked.connect(lambda: self.review("back"))
        self.btn_partner.clicked.connect(lambda: self.review("partner", from_dialog=True))
        self.btn_check_partners.clicked.connect(self.check_partners)
        self.sp_band.valueChanged.connect(self._band_changed)

    # ------------------------------------------------------------------ state
    def reset(self):
        """A new target cell was loaded."""
        self.store, self.learner, self.cands, self.idx = None, None, [], 0
        self._hold = False
        if hasattr(self, "ck_finetune"):
            self.ck_finetune.setChecked(False)
        self._scan = None
        self._job = getattr(self, "_job", None)
        self.lbl_refs.setText("no reference cells")
        self.lbl_model.setText("no model yet")
        self.lbl_em.setText("")
        self._show_cands()
        self._refresh()
        if getattr(self.tab, "sess", None) is not None and os.path.exists(self._model_path()):
            self.lbl_model.setText("this cell's own network from an earlier session is loaded when needed")

    def _refresh(self):
        from ..core import synlearn as _sl
        has = getattr(self.tab, "sess", None) is not None
        tav = _sl.torch_available()
        self.lbl_torch.setVisible(not tav)
        self.btn_torch.setVisible(not tav)
        if not tav:
            if _sl.TORCH_ERROR in ("", "missing"):
                self.lbl_torch.setText("The synapse learner needs PyTorch, which is not installed yet.")
                self.btn_torch.setText("Install PyTorch (about 200–300 MB, needs internet)")
            else:
                self.lbl_torch.setText(_sl.torch_problem_text(_sl.TORCH_ERROR))
                self.btn_torch.setText("Reinstall PyTorch")
        busy = self._job is not None
        for b in (self.btn_em, self.btn_dl):
            b.setEnabled(has and not busy)
        for b in (self.btn_ref, self.btn_refs_all, self.btn_train, self.btn_networks):
            b.setEnabled(has and tav and not busy)
        loaded = self.learner is not None and self.learner.net is not None
        self.ck_finetune.setEnabled(has and tav and not busy and loaded)
        if not loaded:
            self.ck_finetune.setChecked(False)
        self.btn_find.setEnabled(has and tav and not busy and (self.learner is not None and self.learner.net is not None
                                                                or os.path.exists(self._model_path())))
        self.btn_cancel.setEnabled(busy)
        self.btn_partner.setEnabled(len((getattr(self, "_last_line", None) or {}).get("options") or []) > 1)
        self.btn_check_partners.setEnabled(has and not busy and self.learner is not None)
        self.btn_here.setEnabled(bool(self.cands) and self.store is not None and getattr(self, "mode", None) != "check")
        self.btn_check_lines.setEnabled(has and not busy and bool(getattr(self.tab.sess, "synapses", None)))
        rev = bool(self.cands) and self.tab._ngl_live()
        for b in (self.btn_acc, self.btn_rej, self.btn_skip, self.btn_back):
            b.setEnabled(rev)

    def _model_path(self):
        return os.path.join(MODEL_DIR, f"target_{self.tab.sess.target}.pt") if self.tab.sess is not None else ""

    def _meshmask_toggled(self, on):
        QtCore.QSettings("ChATlas", "ChATlas").setValue("learn/meshmask", "true" if on else "false")
        self.store = None                           # made again with the chosen outline source when next needed
        if self.learner is not None:
            self.learner.target.store = None

    def _band_changed(self):
        if self.store is not None and abs(self.store.band_um - self.sp_band.value()) > 1e-6:
            self.store = None                       # rebuilt with the new band when next needed
            if self.learner is not None:
                self.learner.target.store = None
            if self.tab._ngl_live():
                self.tab.ngl.remove_cell_em()
            self.lbl_em.setText("band changed: click 'Show cell-only EM' again")

    # ------------------------------------------------------------------ store
    def _make_store(self, root, sess, log, slicer=None):
        from ..core.emcells import CellEMStore, CloudCellSource, MeshCellSource
        s = self.tab.ctx.settings
        if slicer is None and int(root) == int(getattr(self.tab.sess, "target", -1)):
            slicer = getattr(self.tab, "slicer", None)
        try:
            if self.ck_meshmask.isChecked() and slicer is not None:
                src = MeshCellSource(image_source(self.tab.ctx.cave), s.voxel_nm, slicer, cave=self.tab.ctx.cave,
                                     root=root, log=log)
            else:
                src = CloudCellSource(self.tab.ctx.cave, root, image_source(self.tab.ctx.cave), s.voxel_nm, log=log)
        except Exception as e:
            src = None
            log(f"dataset server not reachable ({str(e).splitlines()[0][:90]}): using only the EM already saved "
                f"for this cell; new lines get the simple placement until the server is back")
        store = CellEMStore(root, src, sess.touch_tree.data, s.voxel_nm, band_um=self.sp_band.value())
        if src is None:
            n = store.n_cached()
            if n == 0:
                raise RuntimeError("The dataset server is not reachable and no EM is saved for this cell yet.")
            log(f"offline: {n} of {len(store.blocks)} EM blocks of this cell are on disk")
        return store

    def _with_store(self, then):
        """Run then() once the target's store exists (made in the background the first time)."""
        if self.store is not None:
            then()
            return
        sess = self.tab.sess

        def job(log, progress, cancelled):
            _ensure_imagecodecs(log, progress)
            progress(0, 0, "connecting to the EM")
            return self._make_store(sess.target, sess, log)

        def done(store):
            self._job = None
            self.store = store
            if self.learner is not None:
                self.learner.target.store = store
            self._em_status()
            self._refresh()
            then()
        self._start(job, done)

    def _em_status(self):
        if self.store is not None:
            n, c = len(self.store.blocks), self.store.n_cached()
            self.lbl_em.setText(f"{c} of {n} blocks around the cell downloaded "
                                f"({self.store.B.tolist()} voxels each)<br><small>{self.store.cache_dir}</small>")

    def show_cell_em(self):
        if not self.tab._ngl_live():
            QtWidgets.QMessageBox.information(self, "Cell-only EM", "Open Neuroglancer first (step 2).")
            return

        def go():
            self.tab.ngl.add_cell_em(self.store)
            self.tab.log("cell-only EM added to Neuroglancer (layer 'cell-only EM': sliders 'dim' and 'only_cell')")
        self._with_store(go)

    def _local_em_toggled(self, on):
        if not self.tab._ngl_live():
            return
        if on:
            def go():
                self.tab.ngl.add_cell_em(self.store, dim=1.0)    # outside the band: black (nothing to load there)
                self.tab.ngl.set_layer_visible("EM", False)
                self.tab.log("reviewing with the saved EM (the internet EM layer is switched off)")
            self._with_store(go)
        else:
            self.tab.ngl.set_layer_visible("EM", True)
            self.tab.ngl.remove_cell_em()
            self.tab.log("reviewing with the EM from the internet again")

    def download_all(self):
        def go():
            store = self.store

            def job(log, progress, cancelled):
                failed = store.prefetch(sorted(store.blocks), progress=progress, cancelled=cancelled)
                return failed

            def done(failed):
                self._job = None
                self._em_status()
                self._refresh()
                self.tab.log(f"EM around the cell downloaded" + (f" ({failed} blocks failed)" if failed else ""))
            self._start(job, done)
        self._with_store(go)

    # ------------------------------------------------------------------ PyTorch
    def install_torch(self):
        def _cuda_note():
            try:
                r = subprocess.run([sys.executable, "-s", "-c", "from chatlas.core.synlearn import prepare_torch; "
                                    "prepare_torch(); import torch; print(torch.cuda.is_available() or "
                                    "bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available()))"],
                                   capture_output=True, text=True, timeout=60)
                return r.stdout.strip() == "True"
            except Exception:
                return False
        if QtWidgets.QMessageBox.question(
                self, "Install PyTorch", "Download and install PyTorch into ChATlas's Python (about 200–300 MB)?") \
                != QtWidgets.QMessageBox.Yes:
            return

        def job(log, progress, cancelled):
            progress(0, 0, "installing PyTorch (this takes a few minutes)")
            # -s: like ChATlas itself, ignore the user's own Python folder, so torch lands where ChATlas looks for it
            r = subprocess.run([sys.executable, "-s", "-m", "pip", "install", "--disable-pip-version-check",
                                "--no-warn-script-location", "--upgrade", "--force-reinstall", "--no-deps", "torch"],
                               capture_output=True, text=True) if self.btn_torch.text().startswith("Reinstall") else None
            if r is None or r.returncode == 0:
                r = subprocess.run([sys.executable, "-s", "-m", "pip", "install", "--disable-pip-version-check",
                                    "--no-warn-script-location", "torch", "imagecodecs"], capture_output=True, text=True)
            out = (r.stdout or "") + (r.stderr or "")
            if r.returncode != 0:
                raise RuntimeError("pip could not install PyTorch:\n" + out[-2500:])
            if "Defaulting to user installation" in out:
                raise RuntimeError("PyTorch went into your own Python folder, because ChATlas's folder is not writable "
                                   f"({os.path.dirname(sys.executable)}). Reinstall ChATlas for your user only, "
                                   "or run ChATlas once as administrator and install PyTorch again.")
            # does it start? (in a fresh Python, the same way ChATlas starts)
            t = subprocess.run([sys.executable, "-s", "-c",
                                "from chatlas.core.synlearn import prepare_torch; prepare_torch(); "
                                "import torch; print(torch.__version__)"], capture_output=True, text=True)
            if t.returncode != 0:
                from ..core.synlearn import torch_hint
                err = (t.stderr or t.stdout).strip().splitlines()
                hint = torch_hint("\n".join(err)).replace("<b>", "").replace("</b>", "")
                raise RuntimeError("PyTorch is installed but does not start:\n" + "\n".join(err[-6:]) +
                                   ("\n\n" + hint if hint else ""))
            log(f"PyTorch {t.stdout.strip()} works" + ("" if _cuda_note() else " (no NVIDIA GPU: training runs on the processor)"))
            return True

        def done(_):
            self._job = None
            import importlib
            importlib.invalidate_caches()
            self.tab.log("PyTorch installed and working")
            self._refresh()
        self._start(job, done)

    # ------------------------------------------------------------------ learner
    def _ensure_learner(self):
        from ..core.synlearn import SynapseLearner
        if self.learner is None:
            self.learner = SynapseLearner(self.tab.sess, self.store)
        self.learner.target.store = self.store
        self.learner.device = None if self.ck_gpu.isChecked() else "cpu"
        return self.learner

    def add_reference(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Reference cell: Neuroglancer state or ChATlas session",
                                                        "", "JSON (*.json)")
        if not path:
            return
        try:
            st, sjs = load_session_file(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Reference cell", f"Could not read the file:\n{e}")
            return
        lines, layer = state_lines(st)
        if not lines:
            QtWidgets.QMessageBox.information(self, "Reference cell", "No line annotations in this file.")
            return
        segs = visible_segments(st)
        if sjs and sjs.get("target"):
            segs = [str(sjs["target"])] + [x for x in segs if x != str(sjs["target"])]
        dlg = ReferenceDialog(segs, len(lines), self)
        if sjs:                                     # a ChATlas session: directions are drawn pre -> post
            dlg.cb_dir.setCurrentIndex(2 if int(sjs.get("version", 1)) >= 2 else 3)
            dlg.ck_all.setChecked(False)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        m = re.search(r"\d{6,}", dlg.cb_cell.currentText())
        if not m:
            return
        self._load_reference(path, lines, sjs, int(m.group(0)), dlg.cb_dir.currentData(), dlg.ck_all.isChecked())

    def _load_reference(self, path, lines, sjs, rid, policy, all_checked, then=None):
        """Load one reference cell in the background. With `then` (batch mode) a failure is logged and skipped,
        and then() is called afterwards either way."""
        dir_known = policy == "lines"
        fixed = policy if policy in ("input", "output") else None
        cave, meshes, s = self.tab.ctx.cave, self.tab.ctx.meshes, self.tab.ctx.settings
        vox = np.asarray(s.voxel_nm, float)
        name = os.path.basename(path)

        def job(log, progress, cancelled):
            progress(0, 0, "reference cell: checking the ID")
            try:
                cur, _ = cave.current_root(rid)
            except Exception:
                cur = rid
            progress(0, 0, "reference cell: mesh")
            if cur not in meshes.ensure([cur], log=log, progress=progress, cancelled=cancelled):
                raise RuntimeError(f"no mesh for {cur}")
            vv, ff = meshes.simplified(cur, 80000)
            surf = meshes.sample(cur, 25.0, max_n=1_500_000)
            tm = meshes.load(cur)
            fv, fff = np.asarray(tm.vertices) / 1000.0, np.asarray(tm.faces)
            frame = _face_frame(fv, fff)
            ref_slicer = MeshSlicer(fv, fff)
            del tm
            rs = AnnotationSession(cur, vv, ff, vox_nm=vox, surface_pts=surf, face_centers=frame[0], face_normals=frame[1])
            if sjs and not all_checked:
                rs.apply_session_json(sjs)
                if not checked_reliable(sjs, rs):
                    # sessions saved before 1.14.4 also marked parts as checked while jumping between proposed
                    # synapses, so they are not reliable "no synapse" ground: use only the lines and the rejections
                    for k in rs.checked:
                        rs.checked[k][:] = False
                    log(f"reference {cur}: checked parts saved by an older version are not used (only lines and "
                        "rejections); open the cell once and save, or tick 'every synapse annotated'")
                else:
                    log(f"reference {cur}: checked parts used as 'no synapse' ground "
                        + ", ".join(f"{k}s {rs.checked[k].mean():.0%}" for k in rs.checked if rs.checked[k].any()))
            rs.classify([(i, np.asarray(a, float), np.asarray(b, float)) for i, a, b in lines])
            _ensure_imagecodecs(log, progress)
            progress(0, 0, "reference cell: connecting to the EM")
            store = self._make_store(cur, rs, log, slicer=ref_slicer)
            return cur, rs, store

        def job_batch(log, progress, cancelled):
            try:
                return job(log, progress, cancelled)
            except Exception as e:
                if "cancelled" in str(e).lower():
                    raise
                return ("failed", rid, str(e))

        def done(out):
            self._job = None
            if out and out[0] == "failed":
                self.tab.log(f"reference cell {out[1]} skipped: {out[2]}")
                then()
                return
            cur, rs, store = out
            if int(cur) == int(self.tab.sess.target):
                QtWidgets.QMessageBox.warning(
                    self, "Reference cell",
                    "The reference is the same cell as the target. Training works, but the test on held-out synapses "
                    "will look better than it is, and 'Find synapses' will mostly find synapses already in the "
                    "reference. To get new proposals, load another cell as the target.")
            L = self._ensure_learner()
            same = [r for r in L.references if str(r.sess.target) == str(cur)]
            if same:                                   # the same cell twice would count its synapses twice
                L.references = [r for r in L.references if r not in same]
                self.tab.log(f"reference cell {cur} was already added: the earlier copy is replaced by this one")
            L.add_reference(rs, store, direction_known=dir_known, assume_checked=all_checked,
                            name=f"reference {cur}", fixed_kind=fixed)
            n_on = sum(1 for x in rs.synapses if x["target_end"] != "none")
            self.tab.log(f"reference cell {cur} ({name}): {len(lines)} lines, {n_on} touch the cell"
                         + ("" if n_on > 0.7 * len(lines) else " — is this the right cell?"))
            self.lbl_refs.setText("<br>".join(
                f"{r.name}: {sum(1 for x in r.sess.synapses if x['target_end'] != 'none')} synapses"
                + (f", all {r.fixed_kind}s" if r.fixed_kind else ("" if r.direction_known else ", direction unknown"))
                + (", whole cell checked" if r.assume_checked else "")
                for r in self.learner.references))
            self._refresh()
            if then:
                then()

        run = job_batch if then else job
        if self.store is None:
            self._with_store(lambda: self._start(run, done))
        else:
            self._start(run, done)

    def add_annotated_cells(self):
        """Tick any or all of your saved annotation sessions and add them as reference cells in one go."""
        from ..core.annotate import SESSION_DIR
        have = {str(r.sess.target) for r in (self.learner.references if self.learner else [])}
        dlg = AnnotatedCellsDialog(SESSION_DIR, str(self.tab.sess.target), have, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        todo = dlg.chosen()
        if not todo:
            return
        self.tab.log(f"adding {len(todo)} annotated cell(s) as reference cells, one after another")
        n = len(todo)

        def step():
            if not todo:
                self.tab.log(f"{n} reference cell(s) processed; press Train")
                return
            c = todo.pop(0)
            self.prog_lbl.setText(f"reference cell {n - len(todo)} of {n}")
            self._load_reference(c["path"], c["lines"], c["sjs"], int(c["target"]), c["policy"], False, then=step)
        step()

    def train(self):
        def go():
            learner = self._ensure_learner()
            epochs = self.sp_epochs.value()
            try:                                       # enough counterexamples? (cheap: no EM needed)
                _, _, _, P, _ = learner.target.examples()
                n_pos, n_neg = int(P.sum()), int((~P).sum())
                ns = getattr(learner.target, "neg_stats", {}) or {}
            except Exception:
                n_pos, n_neg, ns = 0, 1, {}
            r_pos = r_neg = 0                          # the reference cells count too: the training uses all of them
            for ref in getattr(learner, "references", []):
                try:
                    _, _, _, Pr, _ = ref.examples()
                    r_pos += int(Pr.sum()); r_neg += int((~Pr).sum())
                except Exception:
                    pass
            if n_pos and n_neg + r_neg < 2 * (n_pos + r_pos):
                why = ("Most of the checked membrane lies right next to your lines" if ns.get("checked") and
                       ns.get("near_lines", 0) > 0.6 * ns["checked"] else "Little of the cell is marked as checked")
                if QtWidgets.QMessageBox.question(
                        self, "Train",
                        f"This cell has {n_pos} synapses but only {n_neg} 'no synapse' examples "
                        f"({ns.get('membrane', '?')} from checked membrane, {ns.get('rejected', '?')} from rejected "
                        f"candidates). With fewer than two per synapse the network learns to call nearly everything a "
                        f"synapse.\n\n{why}. To add counterexamples: scroll through finished parts with 'checking for' "
                        f"set, so they count as checked, or run Find synapses and reject (N) the wrong candidates."
                        f"\n\nTrain anyway?") != QtWidgets.QMessageBox.Yes:
                    return
            finetune = self.ck_finetune.isChecked() and learner.net is not None
            learner.own_name = None
            if not finetune and os.path.exists(self._model_path()):
                try:                                   # a name the person gave this cell's network survives retraining
                    from ..core.model_library import network_info
                    i = network_info(self._model_path())
                    if not i.get("based_on") and not i.get("shared") and i["name"] != f"cell {self.tab.sess.target}":
                        learner.own_name = i["name"]
                except Exception:
                    pass

            path = self._model_path()                  # fixed now: another cell may be loaded while it trains
            cell = str(getattr(getattr(getattr(self, "tab", None), "sess", None), "target", "?"))

            def job(log, progress, cancelled):
                m = learner.train(epochs=epochs, log=log, progress=progress, cancelled=cancelled, finetune=finetune)
                os.makedirs(MODEL_DIR, exist_ok=True)
                learner.save(path)
                return m

            def done(m):
                self._job = None
                if self.learner is not learner:          # another cell was loaded meanwhile: leave its panel alone
                    self.tab.log(f"network '{learner.name}' (cell {cell}) saved; another cell is loaded now — "
                                 "load it from Networks… when you need it")
                    self._refresh()
                    return
                self.ck_finetune.setChecked(False)
                self._model_text()
                self.sp_thr.setValue(learner.suggested_threshold())
                self.tab.log(f"network '{learner.name}' saved")
                self._refresh()
            self._start(job, done)
        self._with_store(go)

    def _model_text(self):
        from ..core.synlearn import _describe
        L = self.learner
        if L is None or L.net is None:
            return
        name = getattr(L, "name", None) or "network"
        sh, b = getattr(L, "shared_from", None), getattr(L, "based_on", None)
        txt = f"network: <b>{name}</b>"
        if sh:
            txt += f" (shared, version {sh.get('version')})"
        elif b:
            txt += f" (yours, retrained from {b.get('name')}" + (f" v{b['version']}" if b.get("version") else "") + ")"
        txt += "<br>"
        txt += f"trained on {L.n_train[0]} synapses and {L.n_train[1]} non-synapse spots" if L.n_train else "loaded"
        if L.metrics:
            txt += "<br>tested on synapses it did not see: " + _describe(L.metrics)
        self.lbl_model.setText(txt)

    def load_model(self, path=None):
        """Load a network file (kept for older callers; the Networks window is the usual way)."""
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load a synapse network", MODEL_DIR, "Network (*.pt)")
        if path:
            self.use_network(path)

    def networks(self):
        from .models_ui import NetworksDialog
        dlg = NetworksDialog(self)
        dlg.show()
        self._networks_dialog = dlg

    def use_network(self, path, finetune=False):
        """Load any network (own, shared or a file); with finetune, Train then retrains it on this cell."""
        def go():
            try:
                d = self._ensure_learner().load(path)
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Network", f"Could not load the network:\n{e}")
                return
            if abs(float(d.get("band_um", self.store.band_um)) - self.store.band_um) > 1e-6:
                self.tab.log(f"note: this network was trained with a {d.get('band_um')} µm band; set the band to match")
            self._model_text()
            self.sp_thr.setValue(self.learner.suggested_threshold())
            self._refresh()
            self.ck_finetune.setChecked(bool(finetune))
            self.tab.log(f"network '{self.learner.name}' loaded" +
                         (": Train now retrains it on this cell, saved as your own network" if finetune else ""))
        self._with_store(go)

    def find(self):
        def go():
            L = self._ensure_learner()
            if L.net is None and os.path.exists(self._model_path()):
                L.load(self._model_path())
                self._model_text()
            mode = self.tab.sess.mode
            kinds = {"inputs": ("input",), "outputs": ("output",)}.get(mode, ("input", "output"))
            where, thr = self.cb_where.currentData(), self.sp_thr.value()

            def job(log, progress, cancelled):
                return L.scan(kinds=kinds, where=where, threshold=thr, progress=progress, cancelled=cancelled, log=log)

            def done(c):
                self._job = None
                if self.cb_order.currentData() == "path":
                    c = _order_along(c, self.tab.sess)
                self.cands, self.idx = c, 0
                self.tab.log(f"{len(c)} possible synapses found ({', '.join(kinds)}); review them in Neuroglancer")
                scan = getattr(L, "last_scan", None)
                S = self.tab.sess
                if scan is not None and len(scan["pts"]):
                    # the scanned surface counts as checked wherever no proposal is left to review
                    self._scan = dict(mask=S.vertices_near(scan["pts"], 0.6), kinds=scan["kinds"])
                    n0 = sum(S.fraction_covered(k) for k in scan["kinds"])
                    self._update_reviewed()
                    gain = sum(S.fraction_covered(k) for k in scan["kinds"]) - n0
                    if gain > 0.001:
                        self.tab.log(f"{gain / len(scan['kinds']):.0%} of the cell now counts as checked by reviewing proposals "
                                     "(scanned, nothing proposed there); the parts around each proposal follow as you accept or reject them")
                self._show_cands()
                self._refresh()
            self._start(job, done)
        self._with_store(go)

    # ------------------------------------------------------------------ review
    def review_here(self):
        from .review_dialog import ReviewDialog
        if getattr(self, "_dialog", None) is not None and self._dialog.isVisible():
            self._dialog.raise_(); self._dialog.activateWindow()
            return
        self._dialog = ReviewDialog(self)
        self._dialog.resize(760, 900)
        self._dialog.show()

    # ------------------------------------------------------------------ checking the person's own lines
    CHECKED = "✓ checked"

    def check_lines(self):
        S = self.tab.sess
        if S is None or not S.synapses:
            return
        done_ids = getattr(S, "checked_lines", set())
        todo = [x for x in S.synapses if str(x["id"]) not in done_ids]
        if not todo:
            if QtWidgets.QMessageBox.question(
                    self, "Check my lines", f"All {len(S.synapses)} lines are checked already. Go through them all again?") \
                    != QtWidgets.QMessageBox.Yes:
                return
            todo = list(S.synapses)
        items = []
        for x in todo:
            a, b = np.asarray(x["a_vox"], float), np.asarray(x["b_vox"], float)
            sure = x["direction"] in ("input", "output")
            items.append(dict(check=True, aid=x["id"], kind=x["direction"] if sure else "input", unsure=not sure,
                              pos_um=np.asarray(x["site_um"], float), a_vox=a.copy(), b_vox=b.copy(), orig=(a, b),
                              manual=True, prob=float("nan")))

        def go():
            d = getattr(self, "_dialog", None)
            if d is not None and d.isVisible():
                d.close()
            self._finder = (self.cands, self.idx)           # the synapse finder's list comes back afterwards
            self.mode, self.cands, self.idx = "check", items, 0
            self._n_checked, self._n_moved, self._removed, self._n_total = 0, 0, [], len(items)
            self.tab.log(f"checking {len(items)} line(s)" + (f" ({len(S.synapses) - len(items)} checked before)"
                                                            if len(items) < len(S.synapses) else ""))
            from .review_dialog import ReviewDialog
            self._dialog = ReviewDialog(self)
            self._dialog.resize(760, 900)
            self._dialog.show()
            self._refresh()
        self._with_store(go)

    def check_summary(self):
        return (f"correct {self._n_checked}" + (f" ({self._n_moved} moved)" if self._n_moved else "")
                + f" · removed {len(self._removed)}")

    def _check_act(self, action):
        if action == "undo":
            if not self._removed:
                return
            c, (a, b, _desc) = self._removed.pop()
            self.tab.add_line(c["aid"], a, b)
            self.cands.insert(min(self.idx, len(self.cands)), c)
            self._last_partner = f"line {c['aid']} restored"
            return
        if not self.cands:
            return
        self.idx = int(np.clip(self.idx, 0, len(self.cands) - 1))
        c = self.cands[self.idx]
        if action == "accept":
            a, b = np.asarray(c["a_vox"], float), np.asarray(c["b_vox"], float)
            if c.get("site_vox") is not None:                # synapse end moved by hand on the target
                if c["kind"] == "output":
                    a = np.asarray(c["site_vox"], float)
                else:
                    b = np.asarray(c["site_vox"], float)
            moved = not (np.allclose(a, c["orig"][0], atol=0.5) and np.allclose(b, c["orig"][1], atol=0.5))
            if moved:
                self.tab.replace_line(c["aid"], a, b)
                self._n_moved += 1
            S = self.tab.sess
            if not hasattr(S, "checked_lines"):
                S.checked_lines = set()
            S.checked_lines.add(str(c["aid"]))
            self.tab._dirty = True
            self.tab._autosave()
            self._n_checked += 1
            del self.cands[self.idx]
            self._last_partner = f"line {c['aid']}: correct" + (" (ends moved and saved)" if moved else "")
        elif action == "reject":
            r = self.tab.remove_line(c["aid"])
            getattr(self.tab.sess, "checked_lines", set()).discard(str(c["aid"]))
            if r is not None:
                self._removed.append((c, r))
                del self.cands[self.idx]
                self._last_partner = f"line {c['aid']} removed · U undoes"
        elif action == "skip":
            self.idx = (self.idx + 1) % len(self.cands)
        elif action == "back":
            self.idx = (self.idx - 1) % len(self.cands)
        if not self.cands:
            self.tab.log("all lines checked: " + self.check_summary())

    def end_check(self):
        if getattr(self, "mode", None) != "check":
            return
        self.tab.log(f"line check: {self.check_summary()}"
                     + (f", {len(self.cands)} not looked at yet" if self.cands else ""))
        self.mode = None
        self.cands, self.idx = getattr(self, "_finder", ([], 0))
        self._refresh()

    def _show_cands(self):
        v = getattr(self.tab, "viewer", None)          # (not built yet while the tab is being set up)
        if v is None or getattr(self, "mode", None) == "check":
            return
        v.remove_group("cand")
        if not self.cands:
            self.lbl_cand.setText("")
            if self.tab._ngl_live():
                try:
                    self.tab.ngl.set_candidates([])
                except Exception:
                    pass
            return
        self.idx = int(np.clip(self.idx, 0, len(self.cands) - 1))
        c = self.cands[self.idx]
        sure = c.get("direction_sure", 1.0)
        col = INPUT_COLOR if c["kind"] == "input" else OUTPUT_COLOR
        self._label_main = (f"candidate <b>{self.idx + 1}</b> of {len(self.cands)} · certainty {c['prob']:.2f} · "
                            f"<span style='color:{col}'>{c['kind']}</span>"
                            + (f" (direction {sure:.0%} sure)" if sure < 0.8 else "")
                            + f" · accepted so far: {self._n_accepted}")
        self._show_label()
        pts = np.array([x["pos_um"] for x in self.cands])
        v.add_points("cand", pts, CAND_COLOR, group="cand",
                     labels=[f"{x['kind']} {x['prob']:.2f}" for x in self.cands], size=9)
        hold = getattr(self, "_hold", False)
        if not hold:
            v.mark(c["pos_um"], color=CAND_COLOR, key="__cand__")
        if self.tab._ngl_live():
            S = self.tab.sess
            self.tab.ngl.set_candidates([(S.um_to_vox(x["pos_um"]), x["kind"]) for x in self.cands],
                                        current=None if hold else self.idx, around=self.idx)
            if not hold:
                self.tab.ngl.go_to(S.um_to_vox(c["pos_um"]))

    def _show_label(self):
        main = getattr(self, "_label_main", "")
        last = getattr(self, "_last_partner", "")
        self.lbl_cand.setText(main + (f"<br><small>{last}</small>" if last else ""))

    def _update_reviewed(self):
        """Scanned parts with no proposal left to review count as checked (paler colour)."""
        sc = getattr(self, "_scan", None)
        S = self.tab.sess
        if sc is None or S is None or len(sc["mask"]) != len(S.verts):
            return
        pending = [x["pos_um"] for x in self.cands]
        S.mark_reviewed(sc["mask"], pending, sc["kinds"])
        self.tab.refresh_progress()

    def review(self, action, from_dialog=False):
        if getattr(self, "mode", None) == "check":
            return self._check_act(action)
        if action == "partner":
            self._next_partner()
            return
        if not self.cands or (not self.tab._ngl_live() and not from_dialog):
            return
        self.idx = int(np.clip(self.idx, 0, len(self.cands) - 1))     # the list may have shrunk (accept/reject)
        c = self.cands[self.idx]
        if action == "accept" and getattr(self, "_hold", False):
            action = "skip"                                 # Y again while looking at the accepted line: go on
        if action == "accept":
            self._n_accepted += 1
            aid = f"auto{int(QtCore.QDateTime.currentMSecsSinceEpoch())}"
            self._place_line(aid, c)
            del self.cands[self.idx]
            self._update_reviewed()
            self._hold = self.ck_stay.isChecked()          # stay here until ] (the line appears in a moment)
            if self._hold:
                S = self.tab.sess
                self.tab.ngl.set_candidates([(S.um_to_vox(x["pos_um"]), x["kind"]) for x in self.cands], current=None,
                                            around=self.idx)
                self.tab.viewer.remove("__cand__") if hasattr(self.tab.viewer, "remove") else None
                self._label_main = (f"accepted — the line appears here in a moment · <b>J</b> next candidate "
                                    f"({len(self.cands)} left) · accepted so far: {self._n_accepted}")
                self._show_label()
                self._refresh()
                return
        elif action in ("reject", "back") and getattr(self, "_hold", False):
            self._hold = False                              # still looking at the accepted one: just go on
            if action == "back":
                self.idx = (self.idx - 1) % len(self.cands)
        elif action == "reject":
            self.tab.sess.rejected.append((np.asarray(c["pos_um"], float), c["kind"]))
            self.tab._dirty = True
            del self.cands[self.idx]
            self._update_reviewed()
        elif action == "skip":
            if getattr(self, "_hold", False):               # after an accept: go to the candidate that is next now
                self._hold = False
            else:
                self.idx = (self.idx + 1) % len(self.cands)
        elif action == "back":
            self.idx = (self.idx - 1) % len(self.cands)
        if not self.cands:
            self.tab.log("all candidates reviewed: train again to learn from your answers")
        self._show_cands()
        self._refresh()

    def _place_line(self, aid, cand):
        """Accepted candidate -> a line whose partner end sits inside the neighbouring cell (worked out in the
        background from the segmentation); the simple line is used if that fails."""
        import threading
        learner = self.learner
        cave = self.tab.ctx.cave

        def work():
            opts, i = cand.get("options") or [], int(cand.get("opt_i", 0))
            if cand.get("manual"):                   # the partner end was clicked in the review window: keep it
                a, b = cand["a_vox"], cand["b_vox"]
                partner = self._partner_at(b if cand["kind"] == "output" else a)
                opts, i = [], 0
            elif opts:                               # partners already worked out (and maybe chosen) in the review window
                o = opts[min(i, len(opts) - 1)]
                a, b, partner = o["a_vox"], o["b_vox"], o["partner"]
            else:
                try:
                    a, b, partner = learner.refine_line(cand)
                except Exception:
                    a, b, partner = cand["a_vox"], cand["b_vox"], None
                opts, i = cand.get("options") or [], 0
            if cand.get("site_vox") is not None:     # the synapse end was placed by hand in the review window
                if cand["kind"] == "output":
                    a = np.asarray(cand["site_vox"], float)
                else:
                    b = np.asarray(cand["site_vox"], float)
            self._last_line = dict(aid=aid, kind=cand["kind"], options=opts, i=i)
            self._refined.put(("line", aid, a, b, partner, cand["kind"]))     # draw it now
            what = ""
            if partner:
                try:                                   # the partner's type from the cell tables (cached after once)
                    lab = cave.labels()
                    row = lab[lab["root_id"].astype("int64") == int(partner)]
                    if len(row):
                        r = row.iloc[0]
                        typ = r.get("any_type") or r.get("label") or ""
                        what = f"{typ} [{r.get('cls', '')}]".strip()
                    else:
                        what = "not in the cell tables"
                except Exception:
                    what = ""
            self._refined.put(("info", aid, partner, what, cand["kind"]))     # then name the partner
        threading.Thread(target=work, daemon=True).start()

    def on_poll(self):
        """Called by the tab's timer: review keys pressed in Neuroglancer; lines placed in the background."""
        if not self.tab._ngl_live():
            self._drain_lines()                      # reviewing inside ChATlas: lines still arrive
            return
        self._drain_lines()
        for a in self.tab.ngl.take_actions():
            self.review(a)

    def _partner_at(self, v):
        """The cell (root ID) at one voxel, or None (the target itself, empty space, or no segmentation)."""
        try:
            src = self.store.source
            v = np.round(np.asarray(v, float)[:3]).astype(int)
            r = int(src.cells(v, v + 1)[0, 0, 0])
            return r if r and r != int(self.tab.sess.target) else None
        except Exception:
            return None

    def _partner_type(self, partner):
        try:
            lab = self.tab.ctx.cave.labels()
            row = lab[lab["root_id"].astype("int64") == int(partner)]
            if not len(row):
                return "not in the cell tables"
            r = row.iloc[0]
            typ = r.get("any_type") or r.get("label") or ""
            return f"{typ} [{r.get('cls', '')}]".strip()
        except Exception:
            return ""

    def _next_partner(self):
        L = getattr(self, "_last_line", None)
        opts = (L or {}).get("options") or []
        if len(opts) < 2:
            self.tab.log("no other cell touches the target at the last accepted site: "
                         "if the partner is still wrong, move the line's end by hand")
            return
        L["i"] = (L["i"] + 1) % len(opts)
        o = opts[L["i"]]
        try:
            self.tab.replace_line(L["aid"], o["a_vox"], o["b_vox"])
        except Exception as e:
            self.tab.log(f"could not move the line: {e}")
            return
        what = self._partner_type(o["partner"])
        arrow = "target → " if L["kind"] == "output" else "→ target from "
        self._last_partner = (f"last accepted: {L['kind']}, {arrow}{o['partner']}" + (f" · {what}" if what else "")
                              + f" · partner {L['i'] + 1} of {len(opts)} (P: next)")
        self.tab.log(self._last_partner)
        self._show_label()

    def check_partners(self):
        def go():
            learner = self._ensure_learner()

            def job(log, progress, cancelled):
                return learner.check_partners(log=log, progress=progress, cancelled=cancelled)

            def done(_):
                self._job = None
                self._refresh()
            self._start(job, done)
        if self.store is None:
            self._with_store(go)
        else:
            go()

    def _drain_lines(self):
        while not self._refined.empty():
            item = self._refined.get()
            if item[0] == "line":
                _, aid, a, b, partner, kind = item
                try:
                    self.tab.add_line(aid, a, b)
                except Exception as e:
                    self.tab.log(f"could not add the line: {e}")
                continue
            _, aid, partner, what, kind = item
            if partner:
                arrow = "target → " if kind == "output" else "→ target from "
                self._last_partner = f"last accepted: {kind}, {arrow}{partner}" + (f" · {what}" if what else "")
                L = getattr(self, "_last_line", None) or {}
                n_opt = len(L.get("options") or [])
                if n_opt > 1:
                    self._last_partner += f" · partner {L.get('i', 0) + 1} of {n_opt}"
            else:
                self._last_partner = f"last accepted: {kind} (partner not found in the segmentation: check the line)"
            self.tab.log(self._last_partner)
            self._show_label()
            self._refresh()

    # ------------------------------------------------------------------ jobs
    def _start(self, job, done):
        def finished(out):
            self.prog.setMaximum(1); self.prog.setValue(1); self.prog_lbl.setText("done")
            done(out)
        self._job = run_in_thread(self, job, finished, self._fail, self._progress, self.tab.log)
        self._refresh()

    def cancel(self):
        if self._job is not None and hasattr(self._job, "cancel"):
            self._job.cancel()
            self.prog_lbl.setText("cancelling…")

    def _progress(self, i, n, msg):
        self.prog.setMaximum(n if n > 0 else 0); self.prog.setValue(i); self.prog_lbl.setText(msg)

    def _fail(self, msg):
        self._job = None
        self.prog.setMaximum(1); self.prog.setValue(0); self.prog_lbl.setText("stopped")
        self._refresh()
        if "cancelled" in msg.splitlines()[0].lower():
            self.tab.log("cancelled")
            return
        self.tab.log("ERROR: " + msg.splitlines()[0])
        QtWidgets.QMessageBox.critical(self, "Learn synapses", msg[:3000])
