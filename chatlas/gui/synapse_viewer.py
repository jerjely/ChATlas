"""Click through the synapses between the target and one partner cell, in a small EM view (like the review of
proposed synapses): green = the target's outline, magenta = the partner's, yellow = your line (dot = presynaptic
end). J/K or the arrows: next / back · ↑/↓, < >, the wheel: sections."""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

HALF_XY = 80          # voxels each side (80 x 16 nm = 1.28 µm)
HALF_Z = 6
SCALE = 4

_SRC = {}             # one EM/segmentation source per CAVE client, made once


def view_source(cave, vox_nm, log=print):
    """EM + segmentation reader for small crops (no cell mask needed)."""
    key = id(cave)
    if key not in _SRC:
        from ..core.emcells import CloudCellSource
        from ..core.ngl import image_source
        _SRC[key] = CloudCellSource(cave, None, image_source(cave), vox_nm, log=log)
    return _SRC[key]


def _edges(m):
    """Boundary pixels of a 2-D mask."""
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return e


class SynapseViewer(QtWidgets.QDialog):
    """items: list of dict(site=(x,y,z) voxels, a=(x,y,z) or None, b=..., label=str)."""

    def __init__(self, parent, items, cave, vox_nm, target, partner, title, ngl_cb=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.items, self.cave, self.vox = items, cave, np.asarray(vox_nm, float)
        self.target, self.partner = int(target), int(partner)
        self.idx, self.dz = 0, 0
        self._cache, self._pending, self._lock = {}, set(), threading.Lock()
        self._pool = ThreadPoolExecutor(3)
        self._src, self._src_err = None, None
        L = QtWidgets.QVBoxLayout(self)
        self.lbl_top = QtWidgets.QLabel("")
        self.img = QtWidgets.QLabel(); self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setMinimumSize(2 * HALF_XY * SCALE, 2 * HALF_XY * SCALE)
        self.img.setStyleSheet("background:#000")
        self.lbl_z = QtWidgets.QLabel(""); self.lbl_z.setAlignment(QtCore.Qt.AlignCenter)
        row = QtWidgets.QHBoxLayout()
        b_back, b_next = QtWidgets.QPushButton("◀ K back"), QtWidgets.QPushButton("J next ▶")
        b_ngl = QtWidgets.QPushButton("open here in Neuroglancer")
        for b in (b_back, b_next, b_ngl):
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            row.addWidget(b)
        b_ngl.setVisible(ngl_cb is not None)
        help_ = QtWidgets.QLabel("<small>J next · K back · ↑/↓, &lt; &gt; or the wheel: sections · green: the target · "
                                 "magenta: this partner · yellow: your line (dot = presynaptic end)</small>")
        help_.setWordWrap(True)
        for w in (self.lbl_top, self.img, self.lbl_z):
            L.addWidget(w)
        L.addLayout(row); L.addWidget(help_)
        b_back.clicked.connect(lambda: self.step(-1))
        b_next.clicked.connect(lambda: self.step(1))
        if ngl_cb is not None:
            b_ngl.clicked.connect(lambda: ngl_cb(self.items[self.idx]))
        self.img.installEventFilter(self)
        self._timer = QtCore.QTimer(self); self._timer.timeout.connect(self._tick); self._timer.start(120)
        self._pool.submit(self._make_source)
        self.show_current()

    # ---------------------------------------------------------------- data
    def _make_source(self):
        try:
            self._src = view_source(self.cave, self.vox, log=lambda *_: None)
        except Exception as e:
            self._src_err = e

    def _fetch(self, i):
        it = self.items[i]
        c = np.round(np.asarray(it["site"], float)).astype(int)
        lo = c - np.array([HALF_XY, HALF_XY, HALF_Z])
        hi = c + np.array([HALF_XY, HALF_XY, HALF_Z + 1])
        em = self._src.image(lo, hi)
        try:
            cells = self._src.cells(lo, hi)
            tm, pm = cells == self.target, cells == self.partner
        except Exception:
            tm = pm = np.zeros(em.shape, bool)
        return em.transpose(2, 1, 0), tm.transpose(2, 1, 0), pm.transpose(2, 1, 0), lo

    def _request(self, i):
        i %= len(self.items)
        with self._lock:
            if i in self._cache or i in self._pending or self._src is None:
                return
            self._pending.add(i)

        def work():
            try:
                out = self._fetch(i)
            except Exception as e:
                out = e
            with self._lock:
                self._cache[i] = out
                self._pending.discard(i)
                if len(self._cache) > 30:
                    for old in list(self._cache)[:8]:
                        if old != self.idx:
                            self._cache.pop(old, None)
        self._pool.submit(work)

    # ---------------------------------------------------------------- view
    def step(self, d):
        if self.items:
            self.idx = (self.idx + d) % len(self.items)
            self.dz = 0
            self.show_current()

    def show_current(self):
        if not self.items:
            self.lbl_top.setText("no synapses with this partner")
            return
        it = self.items[self.idx]
        self.lbl_top.setText(f"synapse <b>{self.idx + 1}</b> of {len(self.items)} · {it.get('label', '')}")
        self._draw()

    def _tick(self):
        if self._src_err is not None:
            self.lbl_z.setText(f"could not reach the EM: {self._src_err}")
            self._timer.stop()
            return
        if self._src is None:
            self.lbl_z.setText("connecting to the EM…")
            return
        for d in range(4):
            self._request(self.idx + d)
        self._draw()

    def _draw(self):
        with self._lock:
            data = self._cache.get(self.idx)
        if data is None:
            if self._src is not None:
                self.lbl_z.setText("loading the EM…")
            return
        if isinstance(data, Exception):
            self.lbl_z.setText(f"could not load the EM here: {data}")
            return
        em, tm, pm, lo = data
        zi = int(np.clip(HALF_Z + self.dz, 0, em.shape[0] - 1))
        sl = np.ascontiguousarray(em[zi]).astype(np.uint8)
        h, w = sl.shape
        rgb = np.repeat(sl[:, :, None], 3, 2)
        for m, col in ((tm[zi], (60, 220, 90)), (pm[zi], (230, 70, 230))):
            rgb[_edges(m)] = col
        rgb = np.ascontiguousarray(rgb)
        img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        pix = QtGui.QPixmap.fromImage(img).scaled(w * SCALE, h * SCALE, QtCore.Qt.IgnoreAspectRatio,
                                                   QtCore.Qt.SmoothTransformation)
        it = self.items[self.idx]
        qp = QtGui.QPainter(pix)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        z_here = lo[2] + zi
        to_px = lambda p: QtCore.QPointF((p[0] - lo[0] + 0.5) * SCALE, (p[1] - lo[1] + 0.5) * SCALE)
        if it.get("a") is not None and it.get("b") is not None:
            a, b = np.asarray(it["a"], float), np.asarray(it["b"], float)
            near = abs(a[2] - z_here) <= 1 or abs(b[2] - z_here) <= 1
            pen = QtGui.QPen(QtGui.QColor(255, 220, 60, 255 if near else 110), 2.5)
            qp.setPen(pen)
            qp.drawLine(to_px(a), to_px(b))
            qp.setBrush(QtGui.QColor(255, 220, 60))
            qp.drawEllipse(to_px(a), 5, 5)
        else:
            qp.setPen(QtGui.QPen(QtGui.QColor(255, 220, 60), 2))
            qp.drawEllipse(to_px(it["site"]), 10, 10)
        qp.end()
        self.img.setPixmap(pix)
        self.lbl_z.setText(f"section {z_here} ({self.dz:+d})")

    # ---------------------------------------------------------------- keys / wheel
    def keyPressEvent(self, e):
        k = e.key()
        if k in (QtCore.Qt.Key_J, QtCore.Qt.Key_Right, QtCore.Qt.Key_BracketRight):
            self.step(1)
        elif k in (QtCore.Qt.Key_K, QtCore.Qt.Key_Left, QtCore.Qt.Key_BracketLeft):
            self.step(-1)
        elif k in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Greater, QtCore.Qt.Key_Period):
            self.dz = min(self.dz + 1, HALF_Z); self._draw()
        elif k in (QtCore.Qt.Key_Down, QtCore.Qt.Key_Less, QtCore.Qt.Key_Comma):
            self.dz = max(self.dz - 1, -HALF_Z); self._draw()
        else:
            super().keyPressEvent(e)

    def eventFilter(self, obj, e):
        if obj is self.img and e.type() == QtCore.QEvent.Wheel:
            self.dz = int(np.clip(self.dz + (1 if e.angleDelta().y() > 0 else -1), -HALF_Z, HALF_Z))
            self._draw()
            return True
        return super().eventFilter(obj, e)

    def closeEvent(self, e):
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)
