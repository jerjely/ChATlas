"""Synapse networks: the person's own and the shared ones in one list; the maintainer publishes new ones."""
import os
import re
import threading
import webbrowser

from qtpy import QtCore, QtWidgets

from ..core import model_library as ML
from ..core import updater

STATUS = {"new": "not downloaded", "update": "newer version published", "current": "downloaded"}


class _Bridge(QtCore.QObject):
    """Carries results from worker threads to the GUI thread."""
    index = QtCore.Signal(object)
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    allowed = QtCore.Signal(bool)


def _thread(fn):
    threading.Thread(target=fn, daemon=True).start()


class NetworksDialog(QtWidgets.QDialog):
    """All synapse networks in one list: the person's own (one per cell they trained on) and the shared ones
    published on GitHub. Any of them can be loaded and used the same way, or retrained (fine-tuned) on this cell,
    which makes a network of the person's own with a new name."""

    COLS = ["network", "from", "what it is", "date"]

    def __init__(self, panel, fetch_index=None, download=None):
        super().__init__(panel)
        self.panel = panel
        self.fetch_index = fetch_index or ML.fetch_index
        self.download = download or ML.download
        self.rows = []                                      # dicts: kind 'mine' | 'shared', info / entry
        self.index = None
        self._note = ""                                     # kept on the status line across a reload
        self.b = _Bridge(self)
        self.setWindowTitle("Synapse networks")
        self.resize(960, 500)
        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Your own networks and the shared ones published for everyone. <b>Load</b> any of them to find synapses. "
            "<b>Load and retrain</b> adapts it to this cell's annotations when you press Train (fine-tuning): the "
            "result is your own network, with a new name; the shared one stays as published.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.tbl = QtWidgets.QTableWidget(0, len(self.COLS))
        self.tbl.setHorizontalHeaderLabels(self.COLS)
        self.tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tbl.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.itemSelectionChanged.connect(self._selected)
        self.tbl.doubleClicked.connect(lambda *_: self._take(False))
        v.addWidget(self.tbl, 1)
        self.lbl_desc = QtWidgets.QLabel("")
        self.lbl_desc.setWordWrap(True)
        v.addWidget(self.lbl_desc)
        self.prog = QtWidgets.QProgressBar()
        self.prog.setVisible(False)
        self.status = QtWidgets.QLabel("loading…")
        v.addWidget(self.prog)
        v.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.btn_use = QtWidgets.QPushButton("Load")
        self.btn_use.setObjectName("primary")
        self.btn_ft = QtWidgets.QPushButton("Load and retrain on this cell")
        self.btn_rename = QtWidgets.QPushButton("Rename…")
        self.btn_file = QtWidgets.QPushButton("Open a file…")
        self.btn_file.setToolTip("A network file someone sent you (.pt)")
        self.btn_page = QtWidgets.QPushButton("Shared networks page")
        self.btn_publish = QtWidgets.QPushButton("Publish…")
        self.btn_publish.setVisible(False)                 # only where a token with write access is saved
        self.btn_setup = QtWidgets.QPushButton("Publishing…")
        self.btn_setup.setFlat(True)
        self.btn_setup.setToolTip("For the maintainer: save a GitHub token that can write to " + ML.REPO)
        btn_close = QtWidgets.QPushButton("Close")
        for w in (self.btn_use, self.btn_ft, self.btn_rename, self.btn_file, self.btn_page):
            row.addWidget(w)
        row.addStretch(1)
        for w in (self.btn_setup, self.btn_publish, btn_close):
            row.addWidget(w)
        v.addLayout(row)
        self.btn_use.clicked.connect(lambda: self._take(finetune=False))
        self.btn_ft.clicked.connect(lambda: self._take(finetune=True))
        self.btn_rename.clicked.connect(self.rename)
        self.btn_file.clicked.connect(self.open_file)
        self.btn_page.clicked.connect(lambda: webbrowser.open(ML.PAGE))
        self.btn_publish.clicked.connect(self.publish)
        self.btn_setup.clicked.connect(self.setup_publishing)
        btn_close.clicked.connect(self.accept)
        self.b.index.connect(self._got_index)
        self.b.allowed.connect(self.btn_publish.setVisible)
        self._fill()                                        # own + downloaded networks at once, shared list follows
        self.reload()
        self._check_publisher()

    # ------------------------------------------------------------ list
    def reload(self):
        _thread(lambda: self.b.index.emit(self.fetch_index()))

    def _got_index(self, index):
        self.index = index if index is not None else self.index
        self._fill(offline=index is None)

    def _loaded_name(self):
        L = getattr(self.panel, "learner", None)
        return getattr(L, "name", None) if L is not None and getattr(L, "net", None) is not None else None

    def _fill(self, offline=False):
        keep = self._current()
        keep = (keep["kind"], keep["key"]) if keep else None
        local = ML.local_index()
        rows = []
        published = {m["id"]: m for m in (self.index or {}).get("models", [])}
        for mid in sorted(set(published) | set(local), key=lambda k: (published.get(k) or local[k]).get("name", k).lower()):
            m = published.get(mid) or local[mid]
            have = local.get(mid)
            v = int(m.get("version", 1))
            if have is None:
                frm = f"shared · v{v} · not downloaded yet"
            elif int(have.get("version", 1)) < v:
                frm = f"shared · v{have.get('version')} here, <b>v{v} available</b>"
            else:
                frm = f"shared · v{v}"
            rows.append(dict(kind="shared", key=mid, name=m.get("name", mid), entry=m, have=have, frm=frm,
                             what=ML.describe(m), date=m.get("published", "")))
        for i in ML.my_networks():
            b = i.get("based_on")
            frm = "mine" + (f" · retrained from {b.get('name')}" + (f" v{b['version']}" if b.get("version") else "")
                            if b else "")
            rows.append(dict(kind="mine", key=i["path"], name=i["name"], info=i, frm=frm,
                             what=ML.describe(dict(i, cell_type=f"cell {i['target']}")), date=i["modified"]))
        self.rows = rows
        loaded = self._loaded_name()
        self.tbl.setRowCount(len(rows))
        for r, row in enumerate(rows):
            name = row["name"] + ("   ● loaded" if loaded and row["name"] == loaded else "")
            frm = QtWidgets.QLabel(row["frm"])
            for j, val in enumerate([name, None, row["what"], row["date"]]):
                if val is not None:
                    self.tbl.setItem(r, j, QtWidgets.QTableWidgetItem(val))
            self.tbl.setItem(r, 1, QtWidgets.QTableWidgetItem(""))
            self.tbl.setCellWidget(r, 1, frm)
        self.tbl.resizeColumnsToContents()
        n_sh = sum(r["kind"] == "shared" for r in rows)
        msg = f"{n_sh} shared, {len(rows) - n_sh} of your own"
        if offline:
            msg += (f" · shared list not available ({ML.LAST_ERROR or 'could not reach GitHub'}): "
                    "shared networks not downloaded yet are not listed")
        if self._note:
            msg = self._note + " · " + msg
            self._note = ""
        self.status.setText(msg)
        idx = next((k for k, r in enumerate(rows) if keep and (r["kind"], r["key"]) == keep), 0 if rows else -1)
        if idx >= 0:
            self.tbl.selectRow(idx)
        self._selected()

    def _current(self):
        r = self.tbl.currentRow() if hasattr(self, "tbl") else -1
        return self.rows[r] if 0 <= r < len(self.rows) else None

    def _has_cell(self):
        return getattr(self.panel.tab, "sess", None) is not None

    def _selected(self):
        row = self._current()
        ok = row is not None and self._has_cell() and (row["kind"] == "mine" or ML.compatible(row["entry"]))
        self.btn_use.setEnabled(ok)
        self.btn_ft.setEnabled(ok)
        self.btn_rename.setEnabled(row is not None and row["kind"] == "mine")
        self.btn_rename.setToolTip("" if row is None or row["kind"] == "mine" else
                                   "Shared networks keep their published name; retrain one to get your own copy")
        self.btn_file.setEnabled(self._has_cell())
        if row is None:
            self.lbl_desc.setText("")
            return
        if row["kind"] == "shared":
            txt = row["entry"].get("description") or ""
            if not ML.compatible(row["entry"]):
                txt += f"<br><i>Needs ChATlas {row['entry'].get('min_chatlas')} or newer.</i>"
        else:
            cells = row["info"]["trained_on"].get("cells") or [row["info"]["target"]]
            txt = "Trained on cell(s) " + ", ".join(cells)
        if not self._has_cell():
            txt += "<br><i>Load a target cell in Annotate first.</i>"
        self.lbl_desc.setText(txt)

    # ------------------------------------------------------------ load
    def _take(self, finetune):
        row = self._current()
        if row is None or not self.btn_use.isEnabled():
            return
        if row["kind"] == "mine":
            self._loaded(row["info"]["path"], row["name"], "your network", finetune)
            return
        m, have = row["entry"], row["have"]
        if have is not None and ML.status(m, ML.local_index()) == "current":
            self._loaded(os.path.join(ML.SHARED_DIR, have["file"]), m.get("name"), f"shared, version {have.get('version')}",
                         finetune)
            return
        if self.index is None:                              # offline: use what is here
            if have is not None:
                self._loaded(os.path.join(ML.SHARED_DIR, have["file"]), m.get("name"),
                             f"shared, version {have.get('version')}", finetune)
            return
        self.prog.setVisible(True)
        self.prog.setRange(0, 0)
        self.status.setText(f"downloading {m.get('name')} version {m.get('version')}…")
        for w in (self.btn_use, self.btn_ft):
            w.setEnabled(False)

        def on_prog(d, t):
            if t:
                self.prog.setRange(0, t)
                self.prog.setValue(d)

        def on_done(path):
            self.prog.setVisible(False)
            self._loaded(path, m.get("name"), f"shared, version {m.get('version')}", finetune)
            self._fill()

        def on_fail(err):
            self.prog.setVisible(False)
            self.status.setText("download failed: " + err)
            self._selected()
        self._connect(on_prog, on_done, on_fail)

        def work():
            try:
                self.b.done.emit(self.download(m, progress=lambda d, t: self.b.progress.emit(d, t)))
            except Exception as e:
                self.b.failed.emit(f"{e}")
        _thread(work)

    def _connect(self, on_prog, on_done, on_fail):
        old = getattr(self, "_slots", None)
        if old:
            for sig, slot in zip((self.b.progress, self.b.done, self.b.failed), old):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self.b.progress.connect(on_prog)
        self.b.done.connect(on_done)
        self.b.failed.connect(on_fail)
        self._slots = (on_prog, on_done, on_fail)

    def _loaded(self, path, name, origin, finetune):
        self.panel.use_network(path, finetune=finetune)
        self._note = (f"'{name}' ({origin}) is loaded" +
                      (": press Train to retrain it on this cell" if finetune else ": press Find synapses"))
        self.status.setText(self._note)
        QtCore.QTimer.singleShot(0, self._fill)

    def open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a synapse network", ML.MY_DIR, "Network (*.pt)")
        if path:
            self.panel.use_network(path)
            self._note = f"loaded {os.path.basename(path)}"
            QtCore.QTimer.singleShot(0, self._fill)

    def rename(self):
        row = self._current()
        if row is None or row["kind"] != "mine":
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename network", "New name:", text=row["name"])
        name = (name or "").strip()
        if not ok or not name or name == row["name"]:
            return
        shared_names = {r["name"].lower() for r in self.rows if r["kind"] == "shared"}
        if name.lower() in shared_names:
            QtWidgets.QMessageBox.information(
                self, "Rename", f"'{name}' is the name of a shared network. Pick another name, so the two are "
                                "never mixed up (for example add your initials or the cell).")
            return
        try:
            ML.rename_network(row["info"]["path"], name)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Rename", f"Could not rename: {e}")
            return
        L = getattr(self.panel, "learner", None)
        if L is not None and getattr(L, "name", None) == row["name"]:
            L.name = name
            self.panel._model_text()
        self._note = f"renamed to '{name}'"
        self._fill()

    # ------------------------------------------------------------ publishing (maintainer)
    def _check_publisher(self):
        if not ML.load_token():
            return
        _thread(lambda: self.b.allowed.emit(ML.can_publish()))

    def setup_publishing(self):
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Publishing models")
        v = QtWidgets.QVBoxLayout(d)
        t = QtWidgets.QLabel(
            f"Only someone who can write to <b>{ML.REPO}</b> can publish models; everyone else can download them.<br><br>"
            "Paste a GitHub token: a fine-grained personal access token for that repository only, with "
            "<i>Contents: Read and write</i>. It is saved in ~/ChATlas/github_token, readable only by you. "
            "Leave it empty and press Save to remove it.")
        t.setWordWrap(True)
        t.setMinimumWidth(460)
        e = QtWidgets.QLineEdit(ML.load_token() or "")
        e.setEchoMode(QtWidgets.QLineEdit.Password)
        e.setPlaceholderText("github_pat_…")
        res = QtWidgets.QLabel("")
        row = QtWidgets.QHBoxLayout()
        b_save = QtWidgets.QPushButton("Save")
        b_save.setObjectName("primary")
        b_cancel = QtWidgets.QPushButton("Cancel")
        row.addStretch(1)
        row.addWidget(b_cancel)
        row.addWidget(b_save)
        for w in (t, e, res):
            v.addWidget(w)
        v.addLayout(row)
        b_cancel.clicked.connect(d.reject)

        def save():
            tok = e.text().strip()
            if tok and not ML.can_publish(tok):
                res.setText(f"<span style='color:#ff8080'>This token cannot write to {ML.REPO} (or GitHub cannot be reached).</span>")
                return
            ML.save_token(tok)
            self.btn_publish.setVisible(bool(tok))
            d.accept()
        b_save.clicked.connect(save)
        d.exec()

    def publish(self):
        mine = [r for r in self.rows if r["kind"] == "mine"]
        sel = self._current()
        shared = {r["entry"].get("name", ""): r["entry"] for r in self.rows if r["kind"] == "shared"}
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Publish a network")
        f = QtWidgets.QFormLayout(d)
        src = QtWidgets.QComboBox()
        for r in mine:
            src.addItem(f"{r['name']}  ({r['date']})", r["info"]["path"])
        src.addItem("a network file…", "")
        if sel is not None and sel["kind"] == "mine":
            src.setCurrentIndex(mine.index(sel))
        name = QtWidgets.QComboBox()
        name.setEditable(True)
        name.addItems(sorted(shared))
        name.setToolTip("An existing shared name publishes a new version of that network (everyone is told); "
                        "a new name makes a new shared network")
        ctype = QtWidgets.QLineEdit()
        desc = QtWidgets.QPlainTextEdit()
        desc.setFixedHeight(80)
        desc.setPlaceholderText("What it was trained on and what it is good for")
        what = QtWidgets.QLabel("")
        what.setWordWrap(True)

        def src_changed():
            p = src.currentData()
            info = next((r["info"] for r in mine if r["info"]["path"] == p), None)
            if info is None:
                return
            b = info.get("based_on") or {}
            # retrained from a shared network: by default it becomes that network's next version
            name.setCurrentText(b["name"] if b.get("shared") and b.get("name") in shared else
                                re.sub(r" \(tuned on [^)]*\)$", "", info["name"]))

        def name_changed(t):
            e = shared.get(t.strip())
            if e is not None:
                ctype.setText(e.get("cell_type", ""))
                desc.setPlainText(e.get("description", ""))
                what.setText(f"publishes <b>version {int(e.get('version', 1)) + 1}</b> of '{t.strip()}'; "
                             "everyone using it is told")
            else:
                what.setText("a new shared network" if t.strip() else "")
        src.currentIndexChanged.connect(src_changed)
        name.currentTextChanged.connect(name_changed)
        src_changed()
        name_changed(name.currentText())
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Publish")
        f.addRow("network:", src)
        f.addRow("publish as:", name)
        f.addRow("", what)
        f.addRow("cell type:", ctype)
        f.addRow("description:", desc)
        f.addRow(bb)
        bb.rejected.connect(d.reject)
        bb.accepted.connect(d.accept)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return
        path = src.currentData()
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Network to publish", ML.MY_DIR, "Network (*.pt)")
            if not path:
                return
        P = self.panel
        if not name.currentText().strip():
            QtWidgets.QMessageBox.information(self, "Publish", "Give the network a name.")
            return
        self.status.setText("publishing…")
        self.prog.setVisible(True)
        self.prog.setRange(0, 0)

        def on_done(entry):
            self.prog.setVisible(False)
            self._note = f"published '{entry['name']}' version {entry['version']}"
            self.status.setText(self._note)
            P.tab.log(f"shared model '{entry['name']}' version {entry['version']} published")
            self.reload()

        def on_fail(err):
            self.prog.setVisible(False)
            self.status.setText("publishing failed: " + err)
            QtWidgets.QMessageBox.warning(self, "Publish", "Publishing failed:\n" + err)
        self._connect(lambda *_: None, on_done, on_fail)
        n, ct, ds = name.currentText().strip(), ctype.text().strip(), desc.toPlainText().strip()

        def work():
            try:
                self.b.done.emit(ML.publish(path, n, ct, ds, log=lambda m: None))
            except Exception as e:
                self.b.failed.emit(f"{e}")
        _thread(work)


class ModelNews(QtCore.QObject):
    """At start-up (in the background): tells about shared models published since the person last looked."""
    _got = QtCore.Signal(object)
    _fetched = QtCore.Signal(object, object)

    def __init__(self, win, settings, log, fetch_index=None, download=None):
        super().__init__(win)
        self.win, self.settings, self.log = win, settings, log
        self.fetch_index = fetch_index or ML.fetch_index
        self.download = download or ML.download
        self._got.connect(self._show)
        self._fetched.connect(self._downloaded)
        self.dialog = None

    def start(self, delay_ms=4000):
        if updater.check_disabled():
            return
        QtCore.QTimer.singleShot(delay_ms, lambda: _thread(lambda: self._got.emit(self.fetch_index())))

    def _show(self, index):
        if index is None:
            return
        seen = dict(self.settings.extra.get("models_seen") or {})
        new = ML.news(index, seen)
        if not new:
            return
        self.log("new shared synapse network(s): " + ", ".join(f"{m.get('name')} v{m.get('version')}" for m in new))
        d = QtWidgets.QDialog(self.win)
        d.setWindowTitle("New synapse networks")
        v = QtWidgets.QVBoxLayout(d)
        local = ML.local_index()

        def line(m):
            had = local.get(m["id"])
            head = (f"a new version of <b>{m.get('name')}</b> (version {m.get('version')}, you have {had.get('version')})"
                    if had else f"<b>{m.get('name')}</b> (new, version {m.get('version')})")
            return f"<li>{head}: {ML.describe(m)}</li>"
        t = QtWidgets.QLabel(f"New shared synapse networks:<ul>{''.join(line(m) for m in new)}</ul>"
                             "Download them now? They then appear in Annotate → Networks… like your own.")
        t.setWordWrap(True)
        t.setMinimumWidth(480)
        v.addWidget(t)
        row = QtWidgets.QHBoxLayout()
        b_skip = QtWidgets.QPushButton("Don't tell me about these")
        b_later = QtWidgets.QPushButton("Later")
        b_dl = QtWidgets.QPushButton("Download")
        b_dl.setObjectName("primary")
        b_dl.setDefault(True)
        row.addWidget(b_skip)
        row.addStretch(1)
        row.addWidget(b_later)
        row.addWidget(b_dl)
        v.addLayout(row)

        def mark_seen():
            for m in new:
                seen[m["id"]] = int(m.get("version", 1))
            self.settings.extra["models_seen"] = seen
            try:
                self.settings.save()
            except Exception:
                pass

        def skip():
            mark_seen()
            d.reject()

        def dl():
            mark_seen()
            d.accept()

            def work():
                got, bad = [], []
                for m in new:
                    try:
                        self.download(m)
                        got.append(m)
                    except Exception as e:
                        bad.append((m, str(e)))
                self._fetched.emit(got, bad)
            _thread(work)
        b_skip.clicked.connect(skip)
        b_later.clicked.connect(d.reject)
        b_dl.clicked.connect(dl)
        self.dialog = d
        d.open()

    def _downloaded(self, got, bad):
        for m in got:
            self.log(f"shared model '{m.get('name')}' version {m.get('version')} downloaded: choose it in Annotate → Networks…")
        for m, e in bad:
            self.log(f"could not download shared model '{m.get('name')}': {e}")
