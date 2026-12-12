"""Checking GitHub for a newer ChATlas release, and getting it onto this computer.

How ChATlas was installed decides how it is updated:
  installer – the Windows installer (Inno Setup, upgrades in place) or a Mac .pkg (constructor): download the
              installer for this computer and run it after ChATlas has closed;
  source    – the chatlas package from a source download (or pip): download the tagged source, check it, keep
              the old package as chatlas.previous, put the new one in place and restart;
  git       – a git checkout: nothing is overwritten (pull the new version with GitHub Desktop / git).
Settings, the mesh cache, sessions and models live in ~/ChATlas, outside the program, and are never touched.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile

from .. import __version__

REPO = "jerjely/ChATlas"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
SOURCE_ZIP = "https://github.com/" + REPO + "/archive/refs/tags/v{version}.zip"
NO_CHECK_ENV = "CHATLAS_NO_UPDATE_CHECK"
PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # .../chatlas


def version_tuple(v):
    """'v2.10.0' -> (2, 10, 0); compared as numbers, so 2.10.0 > 2.9.0."""
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:3])


def is_newer(new, current=__version__):
    return version_tuple(new) > version_tuple(current)


def check_disabled(argv=None):
    argv = sys.argv if argv is None else argv
    return bool(os.environ.get(NO_CHECK_ENV)) or "--selftest" in argv


def _ssl_context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get(url, timeout, accept="application/json"):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": f"ChATlas/{__version__}", "Accept": accept})
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())


def latest_release(timeout=6):
    """The newest published release: dict(version, url, notes, assets=[{name, url, size}]), or None when
    GitHub cannot be reached, answers with an error, or the newest one is a draft / pre-release."""
    try:
        with _get(RELEASES_API, timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(d, dict) or d.get("draft") or d.get("prerelease") or not d.get("tag_name"):
        return None
    assets = [dict(name=a.get("name", ""), url=a.get("browser_download_url", ""), size=int(a.get("size") or 0))
              for a in d.get("assets") or []]
    return dict(version=str(d["tag_name"]).lstrip("vV"), url=d.get("html_url") or RELEASES_PAGE,
                notes=d.get("body") or "", assets=assets)


# ------------------------------------------------------------------ how this copy was installed
def install_kind(prefix=None, pkg_dir=None, platform=None):
    """'installer', 'git' or 'source' (see the module docstring)."""
    pkg_dir = pkg_dir or PKG_DIR
    prefix = sys.prefix if prefix is None else prefix
    platform = sys.platform if platform is None else platform
    if getattr(sys, "frozen", False):
        return "installer"
    if platform.startswith("win") and os.path.exists(os.path.join(prefix, "unins000.exe")):
        return "installer"                                   # Inno Setup install folder
    if os.path.basename(os.path.normpath(prefix)).lower().startswith("chatlas-app"):
        return "installer"                                   # constructor environment (Mac .pkg, older installers)
    d = os.path.dirname(pkg_dir)
    for _ in range(4):                                       # a git checkout: the repo folder holds .git
        if os.path.exists(os.path.join(d, ".git")):
            return "git"
        d = os.path.dirname(d)
    return "source"


def pick_asset(assets, kind="installer", platform=None, machine=None):
    """The release file for this computer: the Windows installer, or the Mac .pkg for this processor.
    None when there is none (Linux, or not an installer copy)."""
    import platform as _pf
    platform = sys.platform if platform is None else platform
    machine = (_pf.machine() if machine is None else machine).lower()
    if kind != "installer":
        return None
    if platform.startswith("win"):
        want = lambda n: n.lower().endswith(".exe") and "windows" in n.lower()
    elif platform == "darwin":
        arm = machine in ("arm64", "aarch64")
        want = lambda n: n.lower().endswith(".pkg") and (("applesilicon" in n.lower() or "arm64" in n.lower()) if arm
                                                         else ("intel" in n.lower() or "x86_64" in n.lower()))
    else:
        return None
    return next((a for a in assets if want(a.get("name", ""))), None)


# ------------------------------------------------------------------ downloading
def download(url, dest, progress=None, expected_size=0, timeout=30, cancelled=lambda: False):
    """Download to dest (via dest + '.part'); progress(done_bytes, total_bytes). Checks the size."""
    part = dest + ".part"
    with _get(url, timeout, accept="application/octet-stream") as r, open(part, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0) or int(expected_size or 0)
        done = 0
        while True:
            if cancelled():
                raise InterruptedError("cancelled")
            chunk = r.read(1 << 18)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    size = os.path.getsize(part)
    if expected_size and size != expected_size:
        os.remove(part)
        raise IOError(f"incomplete download ({size} of {expected_size} bytes)")
    os.replace(part, dest)
    return dest


def update_folder():
    d = os.path.join(tempfile.gettempdir(), "ChATlasUpdate")
    os.makedirs(d, exist_ok=True)
    return d


def fetch(new, asset, kind, progress=None, cancelled=lambda: False):
    """Download what the update needs: the installer (asset), or the tagged source zip."""
    if asset is not None:
        return download(asset["url"], os.path.join(update_folder(), asset["name"]), progress,
                        expected_size=asset.get("size", 0), cancelled=cancelled)
    if kind == "source":
        return download(SOURCE_ZIP.format(version=new), os.path.join(update_folder(), f"ChATlas-{new}-source.zip"),
                        progress, cancelled=cancelled)
    raise ValueError("nothing to download for this kind of installation")


# ------------------------------------------------------------------ source copies
def unpack_source(zip_path, new):
    """Unpack the chatlas package from a source zip and check it: every file compiles and the version is new.
    Returns the folder with the new package."""
    out = tempfile.mkdtemp(prefix="chatlas-new-", dir=update_folder())
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    cands = [os.path.join(r, "chatlas") for r, ds, _ in os.walk(out) if "chatlas" in ds
             and os.path.exists(os.path.join(r, "chatlas", "__init__.py"))]
    if not cands:
        raise IOError("the download does not contain the chatlas package")
    pkg = min(cands, key=len)
    with open(os.path.join(pkg, "__init__.py"), encoding="utf-8") as f:
        init = f.read()
    if not re.search(r"__version__\s*=\s*['\"]" + re.escape(new) + r"['\"]", init):
        raise IOError(f"the downloaded package is not version {new}")
    for r, _, fs in os.walk(pkg):
        for fn in fs:
            if fn.endswith(".py"):
                p = os.path.join(r, fn)
                with open(p, encoding="utf-8") as f:
                    compile(f.read(), p, "exec")             # SyntaxError -> no update
    return pkg


def replace_package(new_pkg, pkg_dir=None):
    """Keep the current package as chatlas.previous (replacing an older one) and put the new one in place."""
    pkg_dir = pkg_dir or PKG_DIR
    prev = pkg_dir + ".previous"
    if os.path.exists(prev):
        shutil.rmtree(prev)
    shutil.copytree(pkg_dir, prev, ignore=shutil.ignore_patterns("__pycache__"))
    staged = pkg_dir + ".new"
    if os.path.exists(staged):
        shutil.rmtree(staged)
    shutil.copytree(new_pkg, staged, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(pkg_dir)
    os.replace(staged, pkg_dir)
    return prev


def restart_command(argv=None):
    """The command that starts ChATlas again with the same arguments."""
    argv = sys.argv if argv is None else argv
    return [sys.executable, "-m", "chatlas"] + list(argv[1:])


def installer_command(path, platform=None):
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        # /RESTARTAPP: the installer starts the new ChATlas when it is done (see installer/chatlas.iss)
        return [path, "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", "/RESTARTAPP"]
    return ["open", path]


def launch_detached(cmd):
    import subprocess
    kw = dict(close_fds=True)
    if sys.platform.startswith("win"):
        kw["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)
