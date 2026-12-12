"""Version label in the header, the update check at start-up and "Update now"."""
import os
import sys
import threading
import webbrowser

from qtpy import QtCore, QtWidgets

from .. import __version__
from ..core import updater

NORMAL = "color:#7f8db3; font-size:11px;"
HIGHLIGHT = "color:#ffd76a; font-size:11px; font-weight:600;"


class ClickLabel(QtWidgets.QLabel):
    clicked = QtCore.Signal()

    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(e)


class Updater(QtCore.QObject):
    """Owned by the main window. `label` goes into the header (top-right)."""
    _checked = QtCore.Signal(object, bool)          # release (or None), manual
    _prog = QtCore.Signal(int, int)
    _got = QtCore.Signal(str)
    _failed = QtCore.Signal(str)

    def __init__(self, win, settings, log, fetch_release=None, fetch_file=None):
        super().__init__(win)
        self.win, self.settings, self.log = win, settings, log
        self.fetch_release = fetch_release or updater.latest_release     # replaceable in tests
        self.fetch_file = fetch_file or updater.fetch
        self.kind = updater.install_kind()
        self.label = ClickLabel(f"v{__version__}")
        self.label.setStyleSheet(NORMAL)
        self.label.setCursor(QtCore.Qt.PointingHandCursor)
        self.label.setToolTip("ChATlas version — click to check for updates")
        self.label.clicked.connect(lambda: self.check(manual=True))
        self._checked.connect(self._show)
        self._busy = False
        self.dialog = None
        self.progress = None

    # ------------------------------------------------------------ checking
    def start(self, delay_ms=1500):
        """Check once at start-up, in the background (nothing happens when offline)."""
        if updater.check_disabled():
            return
        QtCore.QTimer.singleShot(delay_ms, lambda: self.check(manual=False))

    def check(self, manual=False):
        if self._busy:
            return
        self._busy = True
        if manual:
            self.label.setText(f"v{__version__} · checking…")

        def work():
            try:
                res = self.fetch_release()
            except Exception:
                res = None
            self._checked.emit(res, manual)
        threading.Thread(target=work, daemon=True).start()

    def _show(self, res, manual):
        self._busy = False
        if res is None or not updater.is_newer(res["version"]):
            self.label.setText(f"v{__version__}")
            self.label.setStyleSheet(NORMAL)
            if manual:
                QtWidgets.QMessageBox.information(
                    self.win, "Updates", "Could not reach GitHub to check for updates (offline?)." if res is None
                    else f"ChATlas {__version__} is the latest version.")
            return
        new = res["version"]
        self.label.setText(f"v{__version__} · ⬆ {new} available")
        self.label.setStyleSheet(HIGHLIGHT)
        self.label.setToolTip(f"ChATlas {new} is available — click to update")
        if not manual and self.settings.extra.get("skip_version") == new:
            return
        self.offer(res)

    # ------------------------------------------------------------ the dialog
    def offer(self, res):
        new = res["version"]
        asset = updater.pick_asset(res["assets"], self.kind)
        can = asset is not None or self.kind == "source"
        d = QtWidgets.QDialog(self.win)
        d.setWindowTitle("Update available")
        v = QtWidgets.QVBoxLayout(d)
        head = QtWidgets.QLabel(f"<b style='font-size:14px'>ChATlas {new} is available</b> — you have {__version__}")
        if can:
            how = ("Update now downloads it and installs it over this version. Settings, sessions, models and the "
                   "mesh cache (in ~/ChATlas) are kept; an unsaved annotation session is saved first.")
        elif self.kind == "git":
            how = ("This copy runs from a git checkout: pull the new version with GitHub Desktop (or git pull), "
                   "then start ChATlas again.")
        else:
            how = "Download the installer for your computer from the release page and run it; your data is kept."
        body = QtWidgets.QLabel(how)
        body.setWordWrap(True)
        body.setMinimumWidth(440)
        v.addWidget(head)
        v.addWidget(body)
        row = QtWidgets.QHBoxLayout()
        b_skip = QtWidgets.QPushButton("Skip this version")
        b_later = QtWidgets.QPushButton("Later")
        b_go = QtWidgets.QPushButton("Update now" if can else "Download")
        b_go.setObjectName("primary")
        b_go.setDefault(True)
        row.addWidget(b_skip)
        row.addStretch(1)
        row.addWidget(b_later)
        row.addWidget(b_go)
        v.addLayout(row)

        def skip():
            self.settings.extra["skip_version"] = new
            try:
                self.settings.save()
            except Exception as e:
                self.log(f"could not save settings: {e}")
            d.reject()

        def go():
            d.accept()
            if can:
                self.update_now(new, asset, res["url"])
            else:
                webbrowser.open(res["url"])
        b_skip.clicked.connect(skip)
        b_later.clicked.connect(d.reject)
        b_go.clicked.connect(go)
        self.dialog = d
        d.open()
        return d

    # ------------------------------------------------------------ downloading
    def update_now(self, new, asset, page_url):
        w = QtWidgets.QDialog(self.win)
        w.setWindowTitle("Updating ChATlas")
        w.setModal(True)
        v = QtWidgets.QVBoxLayout(w)
        msg = QtWidgets.QLabel(f"Downloading ChATlas {new}…")
        bar = QtWidgets.QProgressBar()
        bar.setMinimumWidth(420)
        bar.setRange(0, 0)
        v.addWidget(msg)
        v.addWidget(bar)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        v.addWidget(cancel_btn, 0, QtCore.Qt.AlignRight)
        stop = {"flag": False}
        cancel_btn.clicked.connect(lambda: stop.update(flag=True))
        self.progress = (w, bar, msg)
        w.show()

        def on_prog(done, total):
            if total:
                bar.setRange(0, 1000)
                bar.setValue(int(done * 1000 / total))
                msg.setText(f"Downloading ChATlas {new}… {done / 1e6:.0f} MB of {total / 1e6:.0f} MB")
            else:
                msg.setText(f"Downloading ChATlas {new}… {done / 1e6:.0f} MB")

        def on_fail(err):
            w.close()
            self.log(f"update failed: {err}")
            if "cancelled" in err:
                return
            if QtWidgets.QMessageBox.question(
                    self.win, "Update", f"The update could not be downloaded ({err[:200]}).\n\n"
                                        "Open the download page instead?") == QtWidgets.QMessageBox.Yes:
                webbrowser.open(page_url)

        def on_got(path):
            w.close()
            self.finish(new, asset, path, page_url)

        old = getattr(self, "_slots", {})                 # one download at a time: drop the previous handlers
        for name, sig, slot in (("prog", self._prog, on_prog), ("failed", self._failed, on_fail), ("got", self._got, on_got)):
            if name in old:
                try:
                    sig.disconnect(old[name])
                except (RuntimeError, TypeError):
                    pass
            sig.connect(slot)
        self._slots = dict(prog=on_prog, failed=on_fail, got=on_got)

        def work():
            try:
                path = self.fetch_file(new, asset, self.kind, progress=lambda d_, t: self._prog.emit(d_, t),
                                       cancelled=lambda: stop["flag"])
                self._got.emit(path)
            except Exception as e:
                self._failed.emit(f"{e.__class__.__name__}: {e}" if str(e) != "cancelled" else "cancelled")
        threading.Thread(target=work, daemon=True).start()
        return w

    # ------------------------------------------------------------ installing
    def finish(self, new, asset, path, page_url):
        app = QtWidgets.QApplication.instance()
        if asset is None:                                   # source copy: check, close, replace, restart
            try:
                pkg = updater.unpack_source(path, new)
            except Exception as e:
                self.log(f"update failed: {e}")
                QtWidgets.QMessageBox.warning(self.win, "Update", f"The downloaded version could not be used ({e}).")
                return False
            QtWidgets.QMessageBox.information(self.win, "Update", f"ChATlas {new} is ready. ChATlas closes, "
                                                                  "replaces its program files and starts again.")
            app.setQuitOnLastWindowClosed(False)
            if not self.win.close_for_update():
                app.setQuitOnLastWindowClosed(True)
                return False                                # the person chose not to quit yet
            try:
                prev = updater.replace_package(pkg)
                self.log(f"updated to {new}; the old version is kept in {prev}")
                updater.launch_detached(updater.restart_command())
            except Exception as e:
                QtWidgets.QMessageBox.critical(None, "Update", f"Could not put the new version in place ({e}).\n"
                                                               f"Nothing was changed; download it from {page_url}")
            app.quit()
            return True
        if sys.platform.startswith("win"):
            text = f"ChATlas closes now; the installer puts in {new} and starts it again. This takes a minute or two."
        else:
            text = (f"ChATlas closes now and the Installer opens with version {new}: click Continue / Install "
                    "(it may ask for your Mac password), then open ChATlas again.")
        QtWidgets.QMessageBox.information(self.win, "Update", text)
        app.setQuitOnLastWindowClosed(False)
        if not self.win.close_for_update():
            app.setQuitOnLastWindowClosed(True)
            return False
        try:
            updater.launch_detached(updater.installer_command(path))
        except Exception as e:
            QtWidgets.QMessageBox.critical(None, "Update", f"Could not start the installer ({e}).\n{path}")
        app.quit()
        return True
