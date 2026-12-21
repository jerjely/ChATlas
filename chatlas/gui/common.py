"""Shared GUI pieces: background worker, pandas table, plot dialog, colours."""
import traceback

import numpy as np
import pandas as pd
from qtpy import QtCore, QtGui, QtWidgets

PALETTE = ["#4cc9f0", "#f72585", "#ffb703", "#80ed99", "#b5179e", "#fb8500", "#3a86ff", "#e9c46a",
           "#06d6a0", "#ef476f", "#a0c4ff", "#ffd6a5", "#9b5de5", "#00bbf9", "#f15bb5", "#c0fdff",
           "#caffbf", "#ff9f1c", "#8ecae6", "#d0f4de"]
CLASS_COLORS = {"BC": "#ff9f1c", "BC (predicted)": "#ffd166", "AC": "#4cc9f0", "RGC": "#80ed99",
                "not in tables": "#9aa5b1", "unknown": "#9aa5b1"}


def type_colors(types):
    """Colour per type: picked by the user, or assigned once and kept (same colour everywhere)."""
    from .colors import STORE
    return STORE.type_colors(types)


class Worker(QtCore.QObject):
    progress = QtCore.Signal(int, int, str)
    log = QtCore.Signal(str)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._cancel = False

    def cancel(self):
        self._cancel = True

    @QtCore.Slot()
    def run(self):
        try:
            res = self.fn(*self.args, log=self.log.emit, progress=lambda i, n, msg="": self.progress.emit(int(i), int(n), msg),
                          cancelled=lambda: self._cancel, **self.kwargs)
            self.finished.emit(res)
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


class _Relay(QtCore.QObject):
    """Lives in the GUI thread, so worker signals are delivered (queued) to the GUI thread."""

    def __init__(self, parent, on_done, on_fail, on_progress, on_log):
        super().__init__(parent)
        self.cb = (on_done, on_fail, on_progress, on_log)

    @QtCore.Slot(object)
    def done(self, res):
        self.cb[0](res)

    @QtCore.Slot(str)
    def fail(self, msg):
        self.cb[1](msg)

    @QtCore.Slot(int, int, str)
    def prog(self, i, n, msg):
        if self.cb[2]:
            self.cb[2](i, n, msg)

    @QtCore.Slot(str)
    def log(self, msg):
        if self.cb[3]:
            self.cb[3](msg)


RUNNING = []          # background jobs in progress: (owner class name, job name) — checked before an update quits


def running_jobs():
    return list(RUNNING)


def run_in_thread(owner, fn, on_done, on_fail=None, on_progress=None, on_log=None, *args, **kwargs):
    """Run fn(*args, log=, progress=, cancelled=) in a QThread; callbacks run in the GUI thread."""
    on_fail = on_fail or (lambda m: QtWidgets.QMessageBox.critical(owner, "Error", m[:3000]))
    relay = _Relay(owner, on_done, on_fail, on_progress, on_log)
    thread = QtCore.QThread(owner)
    worker = Worker(fn, *args, **kwargs)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    Q = QtCore.Qt.QueuedConnection
    worker.finished.connect(relay.done, Q)
    worker.failed.connect(relay.fail, Q)
    worker.progress.connect(relay.prog, Q)
    worker.log.connect(relay.log, Q)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    jobs = getattr(owner, "_jobs", [])
    jobs.append((thread, worker, relay))
    owner._jobs = jobs
    tag = (type(owner).__name__, getattr(fn, "__name__", "job"))
    RUNNING.append(tag)

    def cleanup():
        try:
            owner._jobs.remove((thread, worker, relay))
        except ValueError:
            pass
        try:
            RUNNING.remove(tag)
        except ValueError:
            pass
        relay.deleteLater()
        worker.deleteLater()
        thread.deleteLater()
    thread.finished.connect(cleanup)
    thread.start()
    return worker


class PandasModel(QtCore.QAbstractTableModel):
    """A DataFrame as a table. Optional: a filter (rows hidden, data kept) and a tick-box column (e.g. '3D')
    whose changes are reported with checkToggled(key, on), key = the row's value in key_col."""
    checkToggled = QtCore.Signal(object, bool)

    def __init__(self, df=None):
        super().__init__()
        self._full = df if df is not None else pd.DataFrame()
        self._df = self._full
        self._rows = np.arange(len(self._full))
        self._filter = None
        self.check_col = None
        self.key_col = "root_id"

    def set(self, df):
        self.beginResetModel()
        self._full = df.reset_index(drop=True)
        self._apply()
        self.endResetModel()

    def _apply(self):
        if self._filter is not None and len(self._full):
            m = np.asarray(self._filter(self._full), bool)
            self._rows = np.flatnonzero(m)
        else:
            self._rows = np.arange(len(self._full))
        self._df = self._full.iloc[self._rows].reset_index(drop=True)

    def set_filter(self, fn):
        """fn(full_df) -> boolean mask of the rows to list, or None for all rows."""
        self.beginResetModel()
        self._filter = fn
        self._apply()
        self.endResetModel()

    def df(self):
        return self._df

    def full(self):
        return self._full

    def rowCount(self, parent=QtCore.QModelIndex()):
        return len(self._df)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return self._df.shape[1]

    def _is_check(self, index):
        return self.check_col is not None and self._df.columns[index.column()] == self.check_col

    def flags(self, index):
        f = super().flags(index)
        if index.isValid() and self._is_check(index):
            f |= QtCore.Qt.ItemIsUserCheckable
        return f

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self._df.iat[index.row(), index.column()]
        if self._is_check(index):
            if role == QtCore.Qt.CheckStateRole:
                return QtCore.Qt.Checked if bool(v) else QtCore.Qt.Unchecked
            if role == QtCore.Qt.ToolTipRole:
                return "tick: show this cell in 3D"
            return None
        if role == QtCore.Qt.DisplayRole:
            if isinstance(v, (float, np.floating)):
                return "" if np.isnan(v) else f"{v:.3g}" if abs(v) < 1e5 else f"{v:.0f}"
            if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
                return ""
            return str(v)
        if role == QtCore.Qt.UserRole:
            return v
        return None

    def setData(self, index, value, role=QtCore.Qt.EditRole):
        if not (index.isValid() and self._is_check(index) and role == QtCore.Qt.CheckStateRole):
            return False
        on = (value == QtCore.Qt.Checked) or (value == 2) or (getattr(value, "value", None) == 2)
        self._set_checked(index.row(), on)
        self.dataChanged.emit(index, index, [QtCore.Qt.CheckStateRole])
        return True

    def _set_checked(self, view_row, on):
        j = int(self._rows[view_row])
        c = self._full.columns.get_loc(self.check_col)
        self._full.iat[j, c] = bool(on)
        self._df.iat[view_row, self._df.columns.get_loc(self.check_col)] = bool(on)
        key = self._full.iat[j, self._full.columns.get_loc(self.key_col)] if self.key_col in self._full else j
        self.checkToggled.emit(key, bool(on))

    def set_checked_key(self, key, on):
        """Set a row's tick by key without emitting checkToggled (e.g. the cell was hidden from the 3D menu)."""
        if self.check_col is None or self.key_col not in self._full:
            return
        m = (self._full[self.key_col] == key).to_numpy()
        if not m.any():
            return
        self._full.loc[m, self.check_col] = bool(on)
        self.beginResetModel(); self._apply(); self.endResetModel()

    def checked_keys(self):
        if self.check_col is None or self.key_col not in self._full or not len(self._full):
            return []
        return list(self._full.loc[self._full[self.check_col].astype(bool), self.key_col])

    def set_checked_listed(self, on):
        """Tick / untick every row currently listed (after filtering)."""
        if self.check_col is None:
            return
        for r in range(len(self._df)):
            if bool(self._df.iat[r, self._df.columns.get_loc(self.check_col)]) != bool(on):
                self._set_checked(r, on)
        if len(self._df):
            col = self._df.columns.get_loc(self.check_col)
            self.dataChanged.emit(self.index(0, col), self.index(len(self._df) - 1, col), [QtCore.Qt.CheckStateRole])

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if role == QtCore.Qt.DisplayRole:
            return str(self._df.columns[section]) if orientation == QtCore.Qt.Horizontal else str(section + 1)
        return None

    def sort(self, column, order):
        if self._df.empty:
            return
        col = self._df.columns[column]
        self.beginResetModel()
        self._full = self._full.sort_values(col, ascending=order == QtCore.Qt.AscendingOrder, kind="mergesort").reset_index(drop=True)
        self._apply()
        self.endResetModel()


def make_table():
    view = QtWidgets.QTableView()
    model = PandasModel()
    view.setModel(model)
    view.setSortingEnabled(True)
    view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    view.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    view.horizontalHeader().setStretchLastSection(True)
    view.verticalHeader().setVisible(False)
    view.setAlternatingRowColors(True)
    view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)

    def menu(pos):
        idx = view.indexAt(pos)
        if not idx.isValid():
            return
        m = QtWidgets.QMenu(view)
        a1 = m.addAction("Copy cell")
        a2 = m.addAction("Copy root ID")
        df = model.df()
        a3 = None
        if getattr(view, "color_handler", None) is not None and "root_id" in df:
            m.addSeparator()
            a3 = m.addAction("Change colour in 3D…")
        act = m.exec_(view.viewport().mapToGlobal(pos)) if hasattr(m, "exec_") else m.exec(view.viewport().mapToGlobal(pos))
        if act == a1:
            QtWidgets.QApplication.clipboard().setText(str(df.iat[idx.row(), idx.column()]))
        elif act == a2 and "root_id" in df:
            QtWidgets.QApplication.clipboard().setText(str(df.iloc[idx.row()]["root_id"]))
        elif a3 is not None and act == a3:
            view.color_handler(int(df.iloc[idx.row()]["root_id"]))
    view.customContextMenuRequested.connect(menu)
    return view, model


class PlotDialog(QtWidgets.QDialog):
    """A resizable window with a matplotlib figure and a save button."""

    def __init__(self, fig, title, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        self.setWindowTitle(title)
        self.resize(1200, 850)
        lay = QtWidgets.QVBoxLayout(self)
        canvas = FigureCanvasQTAgg(fig)
        lay.addWidget(NavigationToolbar2QT(canvas, self))
        h_px = int(fig.get_figheight() * fig.dpi)
        if h_px > 1150:                   # many panels: scroll instead of squeezing them into the window
            canvas.setMinimumHeight(h_px)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(canvas)
            lay.addWidget(scroll)
        else:
            lay.addWidget(canvas)
        self.fig = fig
        try:                              # hover labels and cell toggles, where the figure has them
            from .plot_interact import enable
            enable(fig, canvas)
        except Exception:
            pass


def hrow(*widgets):
    w = QtWidgets.QWidget()
    l = QtWidgets.QHBoxLayout(w)
    l.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        if isinstance(x, str):
            l.addWidget(QtWidgets.QLabel(x))
        elif x is None:
            l.addStretch(1)
        else:
            l.addWidget(x)
    return w

def ngl_open(owner, segments, point_layers=None, position=None, layer_name="cells", zoom=None):
    """Build a Neuroglancer state for these cells (root_id -> colour) and open it in the browser."""
    from ..core.ngl import build_state, image_source, open_state, segmentation_source
    if not segments:
        QtWidgets.QMessageBox.information(owner, "Neuroglancer", "Nothing to show yet.")
        return
    ctx = owner.ctx
    try:
        state = build_state(segmentation_source(ctx.cave), image_source(ctx.cave), segments, ctx.settings.voxel_nm,
                            point_layers=point_layers, position=position, layer_name=layer_name)
        if zoom is not None:
            state["crossSectionScale"] = float(zoom)       # zoomed in on the EM at `position`
        url = open_state(ctx.cave, state, log=owner.log)
        QtWidgets.QApplication.clipboard().setText(url)
        owner.log(f"opened {len(segments)} cells in Neuroglancer (link copied): {url[:120]}{'…' if len(url) > 120 else ''}")
    except Exception as e:
        QtWidgets.QMessageBox.critical(owner, "Neuroglancer", str(e)[:2000])


# ---------------------------------------------------------------------------------------------
# class → type picking (BC / AC / RGC / other), used wherever a cell type is chosen
# ---------------------------------------------------------------------------------------------
CLASS_GROUPS = ("BC", "AC", "RGC", "other")


def class_group(cls):
    """Map a table class (e.g. 'BC', 'RGC', 'AC', 'unclassified', 'not in tables') to BC / AC / RGC / other."""
    import re
    words = set(re.split(r"[^A-Z]+", str(cls or "").upper()))   # e.g. "BC (predicted)" -> {"BC", "PREDICTED"}
    hits = [g for g, keys in (("RGC", {"RGC", "GANGLION"}), ("BC", {"BC", "BIPOLAR"}), ("AC", {"AC", "AMACRINE"}))
            if words & keys]
    return hits[0] if len(hits) == 1 else "other"          # none, or filed under several classes


class ClassTypePicker(QtWidgets.QWidget):
    """A class combo (all / BC / AC / RGC / other) and a type combo showing only that class's types."""
    changed = QtCore.Signal()

    def __init__(self, editable=False, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.cb_class = QtWidgets.QComboBox()
        self.cb_class.setToolTip("Cell class: bipolar (BC), amacrine (AC), ganglion (RGC) or other")
        self.cb_type = QtWidgets.QComboBox()
        self.cb_type.setMaxVisibleItems(25)
        self.cb_type.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        if editable:
            self.cb_type.setEditable(True)
            self.cb_type.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        lay.addWidget(self.cb_class)
        lay.addWidget(self.cb_type, 1)
        self.rows = []                                    # (type, class, group, n)
        self.cb_class.currentIndexChanged.connect(self._fill)
        self.cb_type.currentIndexChanged.connect(lambda *_: self.changed.emit())

    def set_types(self, rows, keep=True):
        """rows: iterable of (type, class, n). Keeps the current selection when possible."""
        cur = self.current_type() if keep else ""
        self.rows = [(str(t), str(c), class_group(c), int(n)) for t, c, n in rows]
        grp = self.cb_class.currentData()
        self.cb_class.blockSignals(True)
        self.cb_class.clear()
        self.cb_class.addItem(f"all classes ({sum(r[3] for r in self.rows):,})", None)
        for g in CLASS_GROUPS:
            n = sum(r[3] for r in self.rows if r[2] == g)
            if n:
                self.cb_class.addItem(f"{g} ({n:,})", g)
        i = self.cb_class.findData(grp)
        self.cb_class.setCurrentIndex(i if i >= 0 else 0)
        self.cb_class.blockSignals(False)
        self._fill(select=cur)

    def _fill(self, *_, select=None):
        cur = select if select is not None else self.current_type()
        g = self.cb_class.currentData()
        rows = [r for r in self.rows if g is None or r[2] == g]
        rows.sort(key=lambda r: (CLASS_GROUPS.index(r[2]), -r[3]))
        self.cb_type.blockSignals(True)
        self.cb_type.clear()
        for t, c, grp, n in rows:
            self.cb_type.addItem(f"{t}  ({c} · {n:,})" if g is None else f"{t}  ({n:,})", t)
        i = self.cb_type.findData(cur) if cur else -1
        if i >= 0:
            self.cb_type.setCurrentIndex(i)
        elif cur and self.cb_type.isEditable() and not any(r[0] == cur for r in self.rows):
            self.cb_type.setEditText(cur)                 # a typed name that is not in the tables
        elif self.cb_type.count():
            self.cb_type.setCurrentIndex(0)               # the class changed: first (largest) type of that class
        self.cb_type.blockSignals(False)
        self.changed.emit()

    def current_type(self):
        i = self.cb_type.currentIndex()
        txt = self.cb_type.currentText()
        if i >= 0 and self.cb_type.itemText(i) == txt and self.cb_type.itemData(i):
            return self.cb_type.itemData(i)
        return txt.split("  (")[0].strip()

    def set_current(self, t, emit=True):
        if not t:
            return
        i = self.cb_type.findData(t)
        if i < 0 and self.cb_class.currentData() is not None and any(r[0] == t for r in self.rows):
            self.cb_class.blockSignals(True); self.cb_class.setCurrentIndex(0); self.cb_class.blockSignals(False)
            self._fill(select=t)
            return
        if i >= 0:
            self.cb_type.setCurrentIndex(i)
        elif self.cb_type.isEditable():
            self.cb_type.setEditText(t)
        if emit:
            self.changed.emit()


class TableFilter(QtWidgets.QWidget):
    """Bar above a table: filter by class (all / BC / AC / RGC / other) and type (leave out with class_col=None),
    'Select all' / 'Select none' for the rows listed, and 'Show selected in 3D' (show_selected callback)."""

    def __init__(self, model, class_col, type_col, show_selected=None, parent=None):
        super().__init__(parent)
        self.model, self.class_col, self.type_col = model, class_col, type_col
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.cb_class = QtWidgets.QComboBox()
        self.cb_type = QtWidgets.QComboBox()
        self.cb_type.setMaxVisibleItems(25)
        self.cb_type.setMinimumContentsLength(14)
        self.lbl = QtWidgets.QLabel("")
        self.b_all = QtWidgets.QPushButton("Select all")
        self.b_none = QtWidgets.QPushButton("Select none")
        self.b_show = QtWidgets.QPushButton("Show selected in 3D"); self.b_show.setObjectName("primary")
        self.b_all.setToolTip("Tick every row listed (as filtered now)")
        self.b_none.setToolTip("Untick every row listed (as filtered now)")
        self.b_show.setToolTip("Load and show the ticked cells in 3D; unticked cells are hidden")
        if class_col is not None:
            for w in (QtWidgets.QLabel("filter:"), self.cb_class, self.cb_type):
                lay.addWidget(w)
        lay.addWidget(self.lbl)
        lay.addStretch(1)
        for w in (self.b_all, self.b_none, self.b_show):
            lay.addWidget(w)
        self.b_show.setVisible(show_selected is not None)
        self.cb_class.currentIndexChanged.connect(self._class_changed)
        self.cb_type.currentIndexChanged.connect(self._apply)
        self.b_all.clicked.connect(lambda: model.set_checked_listed(True))
        self.b_none.clicked.connect(lambda: model.set_checked_listed(False))
        if show_selected is not None:
            self.b_show.clicked.connect(show_selected)
        model.checkToggled.connect(self.update_count)
        self.refresh()

    def _groups(self, df):
        return df[self.class_col].map(class_group) if self.class_col and self.class_col in df else pd.Series("other", index=df.index)

    def update_count(self, *_):
        sel = len(self.model.checked_keys())
        self.lbl.setText(f"{len(self.model.df())} of {len(self.model.full())} rows · {sel} selected")

    def refresh(self):
        """Call after model.set(): rebuild the choices, keeping the current ones when possible."""
        df = self.model.full()
        g_cur, t_cur = self.cb_class.currentData(), self.cb_type.currentData()
        self.cb_class.blockSignals(True)
        self.cb_class.clear()
        self.cb_class.addItem(f"all classes ({len(df)})", None)
        if len(df):
            g = self._groups(df)
            for name in CLASS_GROUPS:
                n = int((g == name).sum())
                if n:
                    self.cb_class.addItem(f"{name} ({n})", name)
        i = self.cb_class.findData(g_cur)
        self.cb_class.setCurrentIndex(i if i >= 0 else 0)
        self.cb_class.blockSignals(False)
        self._fill_types(t_cur)
        self._apply()

    def _fill_types(self, keep=None):
        df = self.model.full()
        g = self.cb_class.currentData()
        self.cb_type.blockSignals(True)
        self.cb_type.clear()
        self.cb_type.addItem("all types", None)
        if len(df) and self.type_col in df:
            sub = df if g is None else df[self._groups(df) == g]
            vc = sub[self.type_col].fillna("(none)").astype(str).value_counts()
            for t, n in vc.items():
                self.cb_type.addItem(f"{t} ({n})", t)
        i = self.cb_type.findData(keep)
        self.cb_type.setCurrentIndex(i if i >= 0 else 0)
        self.cb_type.blockSignals(False)

    def _class_changed(self, *_):
        self._fill_types(self.cb_type.currentData())
        self._apply()

    def _apply(self, *_):
        g, t = self.cb_class.currentData(), self.cb_type.currentData()
        if g is None and t is None:
            self.model.set_filter(None)
        else:
            def fn(df, g=g, t=t):
                m = np.ones(len(df), bool)
                if g is not None:
                    m &= (self._groups(df) == g).to_numpy()
                if t is not None and self.type_col in df:
                    m &= (df[self.type_col].fillna("(none)").astype(str) == t).to_numpy()
                return m
            self.model.set_filter(fn)
        sel = len(self.model.checked_keys())
        self.lbl.setText(f"{len(self.model.df())} of {len(self.model.full())} rows · {sel} selected")
