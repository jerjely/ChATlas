"""Review proposed synapses inside ChATlas: a small EM view around each candidate with the target's outline and the
proposed line, without Neuroglancer. Y accept · N reject · J next · K back · ↑/↓ or the wheel: sections.
The EM comes from the dataset's image server (full context) or, offline, from the EM saved for the cell."""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

HALF_XY = 80          # crop half-width in voxels (80 x 16 nm = 1.28 µm each side)
HALF_Z = 6            # sections above and below
SCALE = 4             # screen pixels per voxel


class ReviewDialog(QtWidgets.QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.check = getattr(panel, "mode", None) == "check"      # checking the person's own lines
        self.setWindowTitle("Check your lines" if self.check else "Review proposed synapses")
        self.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, False)
        self._cache = {}                   # candidate key -> (em zyx, mask zyx, lo)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(3)
        self._pending = set()
        self.dz = 0
        L = QtWidgets.QVBoxLayout(self)
        self.lbl_top = QtWidgets.QLabel(""); self.lbl_top.setWordWrap(True)
        self.img = QtWidgets.QLabel(); self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setMinimumSize(2 * HALF_XY * SCALE, 2 * HALF_XY * SCALE)
        self.img.setStyleSheet("background:#000")
        self.lbl_z = QtWidgets.QLabel(""); self.lbl_z.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_last = QtWidgets.QLabel(""); self.lbl_last.setWordWrap(True)
        row = QtWidgets.QHBoxLayout()
        self.b_back = QtWidgets.QPushButton("◀ K back")
        self.b_acc = QtWidgets.QPushButton("Y accept")
        self.b_rej = QtWidgets.QPushButton("N reject")
        self.b_next = QtWidgets.QPushButton("J next ▶")
        self.b_ngl = QtWidgets.QPushButton("open here in Neuroglancer")
        self.b_undo = QtWidgets.QPushButton("U undo remove")
        self.b_undo.setVisible(self.check)
        if self.check:
            self.b_acc.setText("Y correct")
            self.b_rej.setText("N wrong · remove")
        for b in (self.b_back, self.b_acc, self.b_rej, self.b_next, self.b_undo, self.b_ngl):
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            row.addWidget(b)
        help_ = QtWidgets.QLabel("<small>Y accept · N reject (only when there is no synapse) · J next · K back · "
                                 "<b>click the partner cell</b> to move the line's end there · <b>Ctrl/⌘-click or right-click</b> to move the synapse end on the target · P: next likely partner · "
                                 "&lt; &gt; (or ↑/↓, the wheel): sections · green: the target's outline · magenta: the partner cell · yellow: the proposed line "
                                 "(dot = presynaptic end)</small>")
        if self.check:
            help_.setText("<small>Y correct (moved ends are saved) · N wrong: removes the line (U undoes) · J next · K back · "
                          "<b>click the partner cell</b> to move the partner end there · <b>Ctrl/⌘-click or right-click</b> to move "
                          "the synapse end on the target · P: next cell touching the target here · &lt; &gt; (or ↑/↓, the wheel): "
                          "sections · green: the target's outline · magenta: the partner cell · yellow: your line "
                          "(dot = presynaptic end) · checked lines are remembered in the session and skipped next time</small>")
        help_.setWordWrap(True)
        self.img.installEventFilter(self)
        self.img.setCursor(QtCore.Qt.CrossCursor)
        self._lo, self._zi = None, HALF_Z
        for w in (self.lbl_top, self.img, self.lbl_z, self.lbl_last):
            L.addWidget(w)
        L.addLayout(row)
        L.addWidget(help_)
        self.b_back.clicked.connect(lambda: self._act("back"))
        self.b_acc.clicked.connect(lambda: self._act("accept"))
        self.b_rej.clicked.connect(lambda: self._act("reject"))
        self.b_next.clicked.connect(lambda: self._act("skip"))
        self.b_undo.clicked.connect(lambda: self._act("undo"))
        self.b_ngl.clicked.connect(self._to_ngl)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(120)
        self._shown_key = None
        self.show_current()

    # ------------------------------------------------------------------ data
    @staticmethod
    def _key(c):
        return tuple(np.round(np.asarray(c["pos_um"], float), 3))

    def _fetch(self, c):
        """EM and target mask around a candidate (background thread)."""
        S, store = self.panel.tab.sess, self.panel.store
        centre = np.round(S.um_to_vox(c["pos_um"])).astype(int)
        lo = centre - np.array([HALF_XY, HALF_XY, HALF_Z])
        hi = centre + np.array([HALF_XY, HALF_XY, HALF_Z + 1])
        em = None
        src = getattr(store, "source", None)
        if src is not None:
            try:
                em = src.image(lo, hi)                      # full EM, with context outside the band
            except Exception:
                em = None
        em_band, mask = store.region(lo, hi)                # target mask (and the saved EM as a fallback)
        if em is None:
            em = em_band
        opts, cells, outline = [], None, None
        if src is not None and hasattr(src, "cells"):        # the likely partner cells, so the line shown is the one kept
            try:
                from ..core.synlearn import partner_options
                vox = np.asarray(S.vox_nm, float)
                half = np.ceil(0.65 * 1000 / vox).astype(int)
                clo, chi = centre - half, centre + half + 1
                # the cells in the whole crop: the partner's outline, and the target's own outline from the
                # segmentation (the outline cut from the mesh can join separate pieces with straight lines)
                # one read covering both the view and the partner box (the box reaches more sections than the view)
                ulo, uhi = np.minimum(lo, clo), np.maximum(hi, chi)
                big = src.cells(ulo, uhi)
                cut = lambda a, b: big[a[0] - ulo[0]:b[0] - ulo[0], a[1] - ulo[1]:b[1] - ulo[1], a[2] - ulo[2]:b[2] - ulo[2]]
                roots, full = cut(clo, chi), cut(lo, hi)
                opts = partner_options(S, src, c["pos_um"], c["kind"], roots=roots, lo=clo)
                cells = (full.transpose(2, 1, 0), np.zeros(3, int))  # (z, y, x) and its offset in the crop
                t = full == np.uint64(int(S.target))
                outline = t.transpose(2, 1, 0) if t.any() else None
            except Exception as e:
                opts, cells, outline = [], None, None
                self._cells_error = f"{type(e).__name__}: {str(e)[:120]}"
        return em.transpose(2, 1, 0), mask.transpose(2, 1, 0), lo, (opts, cells), outline     # (z, y, x)

    def _request(self, c):
        k = self._key(c)
        with self._lock:
            if k in self._cache or k in self._pending:
                return
            self._pending.add(k)

        def work():
            try:
                out = self._fetch(c)
            except Exception as e:
                out = e
            with self._lock:
                self._cache[k] = out
                self._pending.discard(k)
                if len(self._cache) > 40:                   # keep memory small
                    for old in list(self._cache)[:10]:
                        if old != self._shown_key:
                            self._cache.pop(old, None)
        self._pool.submit(work)

    def _prefetch(self):
        P = self.panel
        for d in range(0, 5):
            if P.cands:
                self._request(P.cands[(P.idx + d) % len(P.cands)])

    # ------------------------------------------------------------------ drawing
    def show_current(self, reset_z=True):
        P = self.panel
        if not P.cands:
            self.lbl_top.setText(("all lines checked — " + P.check_summary()) if self.check else
                                 "no candidates left — train again to learn from your answers, or find synapses again")
            self.img.clear()
            return
        P.idx = int(np.clip(P.idx, 0, len(P.cands) - 1))
        c = P.cands[P.idx]
        if reset_z:
            self.dz = 0
        col = "#ff3b6b" if c["kind"] == "input" else "#3aa0ff"
        if self.check:
            self.lbl_top.setText(f"line <b>{P.idx + 1}</b> of {len(P.cands)} left · <span style='color:{col}'>{c['kind']}</span>"
                                 + (" <b>(direction unclear: both ends at the membrane)</b>" if c.get("unsure") else "")
                                 + f" · {P.check_summary()}")
        else:
            self.lbl_top.setText(f"candidate <b>{P.idx + 1}</b> of {len(P.cands)} · certainty {c['prob']:.2f} · "
                                 f"<span style='color:{col}'>{c['kind']}</span> · accepted so far: {P._n_accepted}")
        self._shown_key = self._key(c)
        self._prefetch()
        self._draw()

    def _draw(self):
        P = self.panel
        if not P.cands:
            return
        c = P.cands[P.idx]
        with self._lock:
            data = self._cache.get(self._key(c))
        if data is None:
            self.lbl_z.setText("loading the EM…")
            return
        if isinstance(data, Exception):
            self.lbl_z.setText(f"could not load the EM here: {data}")
            return
        em, mask, lo, (opts, cells) = data[:4]
        outline = data[4] if len(data) > 4 else None
        if outline is not None:
            mask = outline                               # the target as the segmentation has it
        if opts and "options" not in c and not c.get("manual"):
            c["options"], c["opt_i"] = opts, 0
        if c.get("options") and not c.get("manual"):
            o = c["options"][c.get("opt_i", 0)]
            c["a_vox"], c["b_vox"] = o["a_vox"], o["b_vox"]
        if c.get("site_vox") is not None:            # synapse end placed by hand (Ctrl/⌘/right-click)
            c["a_vox" if c["kind"] == "output" else "b_vox"] = np.asarray(c["site_vox"], float)
        self._lo = lo
        zi = int(np.clip(HALF_Z + self.dz, 0, em.shape[0] - 1))
        sl = np.ascontiguousarray(em[zi]).astype(np.uint8)
        h, w = sl.shape
        img = QtGui.QImage(sl.data, w, h, w, QtGui.QImage.Format_Grayscale8).copy()
        img = img.convertToFormat(QtGui.QImage.Format_RGB32)
        pix = QtGui.QPixmap.fromImage(img).scaled(w * SCALE, h * SCALE, QtCore.Qt.IgnoreAspectRatio,
                                                   QtCore.Qt.SmoothTransformation)
        qp = QtGui.QPainter(pix)
        # outline of the target in this section
        m = mask[zi]
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        qp.setPen(QtCore.Qt.NoPen)
        qp.setBrush(QtGui.QColor(0, 200, 100, 190))
        for y, x in np.argwhere(edge):
            qp.drawRect(int(x * SCALE), int(y * SCALE), SCALE, SCALE)
        # the chosen partner cell, outlined in magenta (the cell the line's end is in)
        pe = np.round(np.asarray(c["b_vox"] if c["kind"] == "output" else c["a_vox"], float)).astype(int) - lo
        if cells is not None:
            R, off = cells
            rz = zi - off[2]
            if 0 <= rz < R.shape[0]:
                pid = None
                j = pe - off
                tgt = np.uint64(int(P.tab.sess.target))
                # the cell at the line's partner end: the most common cell (not the target, not unlabelled) in a
                # small neighbourhood, so an end placed on a membrane or a gap in the segmentation still finds it
                for r in (0, 1, 2, 4):
                    zs = slice(max(j[2], 0), min(j[2] + 1, R.shape[0]))
                    ys = slice(max(j[1] - r, 0), min(j[1] + r + 1, R.shape[1]))
                    xs = slice(max(j[0] - r, 0), min(j[0] + r + 1, R.shape[2]))
                    v = R[zs, ys, xs].ravel()
                    v = v[(v > 0) & (v != tgt)]
                    if len(v):
                        u, n = np.unique(v, return_counts=True)
                        pid = u[np.argmax(n)]
                        break
                if pid:
                    pm = R[rz] == pid
                    pedge = pm & ~(np.roll(pm, 1, 0) & np.roll(pm, -1, 0) & np.roll(pm, 1, 1) & np.roll(pm, -1, 1))
                    qp.setBrush(QtGui.QColor(255, 60, 200, 200))
                    for y, x in np.argwhere(pedge):
                        qp.drawRect(int((x + off[0]) * SCALE), int((y + off[1]) * SCALE), SCALE, SCALE)
        # the proposed line (presynaptic end = dot); faded when not in this section
        a, b = np.asarray(c["a_vox"], float) - lo, np.asarray(c["b_vox"], float) - lo
        in_sec = abs((a[2] + b[2]) / 2 - zi) <= 1.0
        pen = QtGui.QPen(QtGui.QColor(255, 204, 0, 255 if in_sec else 90), 3)
        qp.setPen(pen)
        qp.drawLine(QtCore.QPointF(a[0] * SCALE, a[1] * SCALE), QtCore.QPointF(b[0] * SCALE, b[1] * SCALE))
        qp.setBrush(QtGui.QColor(255, 204, 0, 255 if in_sec else 90))
        qp.drawEllipse(QtCore.QPointF(a[0] * SCALE, a[1] * SCALE), 5, 5)
        # scale bar 500 nm
        vox = float(P.tab.sess.vox_nm[0])
        bar = 500.0 / vox * SCALE
        qp.setPen(QtGui.QPen(QtGui.QColor("white"), 4))
        qp.drawLine(QtCore.QPointF(12, h * SCALE - 14), QtCore.QPointF(12 + bar, h * SCALE - 14))
        qp.end()
        self.img.setPixmap(pix)
        self._zi = zi
        self.lbl_z.setText(f"section {int(lo[2] + zi)} ({self.dz:+d} from the {'line' if self.check else 'candidate'}) · bar 500 nm"
                           + self._partner_text(c))

    def _partner_text(self, c):
        if getattr(self, "_cells_error", None) and not c.get("options"):
            return f" · partner cells could not be read here ({self._cells_error})"
        return self._partner_text_ok(c)

    def _partner_text_ok(self, c):
        site = " · synapse end: your click" if c.get("site_vox") is not None else ""
        if c.get("manual"):
            return " · partner end: your click (Y keeps it)" + site
        opts = c.get("options") or []
        if not opts:
            return ""
        i = c.get("opt_i", 0)
        typ = self.panel._partner_type(opts[i]["partner"])
        return f" · partner {i + 1} of {len(opts)}: {opts[i]['partner']}" + (f" ({typ})" if typ else "") \
            + (" · P: next" if len(opts) > 1 else "") + site

    def eventFilter(self, obj, ev):
        if obj is self.img and ev.type() == QtCore.QEvent.MouseButtonPress:
            pos = ev.position() if hasattr(ev, "position") else ev.pos()
            M = QtCore.Qt.KeyboardModifier
            mods = ev.modifiers()
            site = ev.button() == QtCore.Qt.RightButton or (ev.button() == QtCore.Qt.LeftButton and bool(
                mods & (M.ControlModifier | M.MetaModifier | M.ShiftModifier)))
            if site:
                self._click(pos, site=True)          # Ctrl / ⌘ / Shift / right-click: the synapse end
                return True
            if ev.button() == QtCore.Qt.LeftButton:
                self._click(pos)
                return True
        return super().eventFilter(obj, ev)

    def _click(self, pos, site=False):
        """Move the partner end of the shown line to the clicked point (in the section shown); with site=True the
        synapse end on the target instead (snapped onto the target's membrane)."""
        P = self.panel
        pix = self.img.pixmap()
        if not P.cands or self._lo is None or pix is None or pix.isNull():
            return
        ox = (self.img.width() - pix.width()) / 2.0
        oy = (self.img.height() - pix.height()) / 2.0
        x, y = (pos.x() - ox) / SCALE, (pos.y() - oy) / SCALE
        if not (0 <= x < pix.width() / SCALE and 0 <= y < pix.height() / SCALE):
            return
        c = P.cands[P.idx]
        v = np.array([x, y, self._zi], float) + self._lo
        if site:
            snapped = self._on_membrane(v)
            if snapped is None:
                self.lbl_z.setText(self.lbl_z.text().split(" · ")[0] + " · click on or next to the green outline (the target's membrane) "
                                   "to move the synapse end")
                return
            c["site_vox"] = snapped
            self._draw()
            return
        if c["kind"] == "output":
            c["b_vox"] = v                     # presynaptic end stays in the target
        else:
            c["a_vox"] = v
        c["manual"] = True
        self._draw()

    def _on_membrane(self, v_vox, keep_um=0.3, reach_um=1.5):
        """The clicked point if it is on the target's membrane; else the nearest membrane point in (about) this
        section; None if the membrane is too far. The line's end has to touch the target to count as its end."""
        S = self.panel.tab.sess
        p = S.vox_to_um(v_vox)
        d, _ = S.touch_tree.query(p)
        if d <= keep_um:
            return np.asarray(v_vox, float)
        dd, ii = S.touch_tree.query(p, k=64, distance_upper_bound=reach_um)
        ok = np.isfinite(dd)
        if not ok.any():
            return None
        pts = S.touch_tree.data[ii[ok]]
        half = S.vox_nm[2] / 1000.0                     # stay in this section where possible
        same = np.abs(pts[:, 2] - p[2]) <= half
        pts = pts[same] if same.any() else pts
        q = pts[np.argmin(((pts - p) ** 2).sum(1))]
        return S.um_to_vox(q)

    def _tick(self):
        P = self.panel
        last = getattr(P, "_last_partner", "")
        if last != self.lbl_last.text():
            self.lbl_last.setText(last)
        if self.img.pixmap() is None or self.img.pixmap().isNull() or self.lbl_z.text().startswith("loading"):
            self._draw()

    # ------------------------------------------------------------------ actions
    def _act(self, action):
        P = self.panel
        if action == "partner":                # the shown candidate: the next likely partner cell
            c = P.cands[P.idx] if P.cands else None
            if c is not None and len(c.get("options") or []) > 1:
                c.pop("manual", None)
                c["opt_i"] = (c.get("opt_i", 0) + 1) % len(c["options"])
                self._draw()
            elif c is not None and c.get("options"):
                self.lbl_z.setText(self.lbl_z.text().split(" · partner")[0]
                                   + " · only one cell touches the target here: click to place the end elsewhere")
            elif c is not None:
                self.lbl_z.setText(self.lbl_z.text().split(" · partner")[0] + " · partners still loading…")
            return
        if not P.cands and action != "undo":
            return
        P._hold = False                       # here the next candidate comes straight away
        stay = P.ck_stay.isChecked()
        P.ck_stay.blockSignals(True); P.ck_stay.setChecked(False)
        try:
            P.review(action, from_dialog=True)
        finally:
            P.ck_stay.setChecked(stay); P.ck_stay.blockSignals(False)
        self.show_current()

    def _to_ngl(self):
        P = self.panel
        if not P.cands:
            return
        tab = P.tab
        if not tab._ngl_live():
            tab.open_ngl()
        if tab._ngl_live():
            S = tab.sess
            c = P.cands[P.idx]
            p = S.um_to_vox(c["pos_um"]).copy()
            p[2] += self.dz
            tab.ngl.go_to(p)

    def keyPressEvent(self, ev):
        k = ev.key()
        m = {QtCore.Qt.Key_Y: "accept", QtCore.Qt.Key_N: "reject", QtCore.Qt.Key_J: "skip", QtCore.Qt.Key_K: "back", QtCore.Qt.Key_P: "partner"}
        if self.check:
            m[QtCore.Qt.Key_U] = "undo"
        if k in m:
            self._act(m[k])
        elif k in (QtCore.Qt.Key_Up, QtCore.Qt.Key_W, QtCore.Qt.Key_Period, QtCore.Qt.Key_Greater):
            self.dz = min(self.dz + 1, HALF_Z); self._draw()
        elif k in (QtCore.Qt.Key_Down, QtCore.Qt.Key_S, QtCore.Qt.Key_Comma, QtCore.Qt.Key_Less):
            self.dz = max(self.dz - 1, -HALF_Z); self._draw()
        else:
            super().keyPressEvent(ev)

    def wheelEvent(self, ev):
        """One section per wheel notch, or per long swipe on a trackpad (which sends many small steps)."""
        import time
        trackpad = not ev.pixelDelta().isNull()
        self._wheel_acc = getattr(self, "_wheel_acc", 0) + ev.angleDelta().y()
        step = 480 if trackpad else 120
        now = time.monotonic()
        if abs(self._wheel_acc) < step or now - getattr(self, "_wheel_t", 0) < 0.15:
            ev.accept()
            return
        d = 1 if self._wheel_acc > 0 else -1
        self._wheel_acc, self._wheel_t = 0, now
        self.dz = int(np.clip(self.dz + d, -HALF_Z, HALF_Z))
        self._draw()
        ev.accept()

    def closeEvent(self, ev):
        if self.check and hasattr(self.panel, "end_check"):
            self.panel.end_check()
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(ev)
