"""Shared synapse models: published by the maintainer, downloaded by everyone.

The models live as files in one release (tag "models") of the public repository jerjely/ChATlas-models, next to an
index, models.json. Anyone can download them without an account; only someone with write access to that repository
can publish (GitHub checks the token), so the button for it appears only where such a token is saved.

models.json:
  {"format": 1, "models": [{"id": "w45-outputs", "name": "w45 outputs", "version": 3, "file": "w45-outputs-v3.pt",
     "sha256": "…", "size": 1306159, "cell_type": "w45", "kinds": ["output"], "description": "…",
     "trained_on": {"synapses": 3238, "non_synapse": 19029, "cells": ["7205…"]}, "metrics": {…},
     "band_um": 0.08, "published": "2026-12-13", "min_chatlas": "1.12.0"}, …]}
Downloaded models go to ~/ChATlas/synapse_models/shared/; which versions are there is kept in index.json beside them.
"""
import hashlib
import json
import os
import re
import tempfile
import time

from .. import __version__
from .config import DATA_DIR
from .updater import _ssl_context, version_tuple

REPO = "jerjely/ChATlas-models"
TAG = "models"
INDEX = "models.json"
API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
DOWNLOAD = f"https://github.com/{REPO}/releases/download/{TAG}/" + "{name}"
PAGE = f"https://github.com/{REPO}/releases/tag/{TAG}"
SHARED_DIR = os.path.join(DATA_DIR, "synapse_models", "shared")
TOKEN_FILE = os.path.join(DATA_DIR, "github_token")
TOKEN_ENV = "CHATLAS_GITHUB_TOKEN"


# ------------------------------------------------------------------ http
def _request(url, data=None, method=None, headers=None, timeout=20):
    import urllib.request
    h = {"User-Agent": f"ChATlas/{__version__}"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())


def _json(url, token=None, data=None, method=None, timeout=20):
    h = {"Accept": "application/vnd.github+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        h["Content-Type"] = "application/json"
    with _request(url, body, method, h, timeout) as r:
        txt = r.read().decode("utf-8")
    return json.loads(txt) if txt.strip() else {}


# ------------------------------------------------------------------ reading the library (everyone)
LAST_ERROR = ""


def _why(e):
    import socket
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        return "not found on GitHub yet" if e.code == 404 else f"GitHub answered {e.code}"
    if isinstance(e, (socket.timeout, TimeoutError)) or "timed out" in str(e):
        return "GitHub did not answer in time"
    if isinstance(e, urllib.error.URLError):
        return f"no connection ({getattr(e, 'reason', e)})"
    if isinstance(e, ValueError):
        return "the list on GitHub could not be read"
    return str(e)


def fetch_index(timeout=15, retries=1, wait=2.0):
    """The published index (dict with a 'models' list), or None when it cannot be reached (LAST_ERROR says why).
    Tries once more after a short pause: a list published seconds ago can be briefly 'not found'."""
    global LAST_ERROR
    for attempt in range(retries + 1):
        try:
            with _request(DOWNLOAD.format(name=INDEX), headers={"Accept": "application/octet-stream"}, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
            if not isinstance(d, dict) or not isinstance(d.get("models"), list):
                raise ValueError("unexpected index")
            d["models"] = [m for m in d["models"] if isinstance(m, dict) and m.get("id") and m.get("file")]
            LAST_ERROR = ""
            return d
        except Exception as e:
            LAST_ERROR = _why(e)
            if attempt < retries:
                time.sleep(wait)
    return None


def local_index():
    """{model id: entry} of the shared models downloaded to this computer."""
    try:
        with open(os.path.join(SHARED_DIR, "index.json"), encoding="utf-8") as f:
            d = json.load(f)
        return {k: v for k, v in d.items() if os.path.exists(os.path.join(SHARED_DIR, v.get("file", "")))}
    except Exception:
        return {}


def _save_local_index(idx):
    os.makedirs(SHARED_DIR, exist_ok=True)
    tmp = os.path.join(SHARED_DIR, "index.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=1)
    os.replace(tmp, os.path.join(SHARED_DIR, "index.json"))


def compatible(entry, current=__version__):
    return version_tuple(entry.get("min_chatlas", "0")) <= version_tuple(current)


def status(entry, local=None):
    """'new' (not on this computer), 'update' (a newer version is published) or 'current'."""
    local = local_index() if local is None else local
    have = local.get(entry["id"])
    if have is None:
        return "new"
    return "update" if int(entry.get("version", 1)) > int(have.get("version", 1)) else "current"


def news(index, seen, local=None):
    """Published models the person has not been told about: newer than both what is downloaded and what they
    already dismissed (seen: {id: version})."""
    local = local_index() if local is None else local
    out = []
    for m in index.get("models", []):
        v = int(m.get("version", 1))
        if v > int(local.get(m["id"], {}).get("version", 0)) and v > int(seen.get(m["id"], 0)) and compatible(m):
            out.append(m)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(entry, progress=None, cancelled=lambda: False, timeout=30):
    """Download a model (checked against its checksum) into the shared folder; returns its path."""
    os.makedirs(SHARED_DIR, exist_ok=True)
    dest = os.path.join(SHARED_DIR, entry["file"])
    part = dest + ".part"
    with _request(DOWNLOAD.format(name=entry["file"]), headers={"Accept": "application/octet-stream"},
                  timeout=timeout) as r, open(part, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0) or int(entry.get("size") or 0)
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
    if entry.get("sha256") and sha256(part) != entry["sha256"]:
        os.remove(part)
        raise IOError("the downloaded model does not match its checksum (try again)")
    os.replace(part, dest)
    idx = local_index()
    old = idx.get(entry["id"])
    idx[entry["id"]] = dict(entry, downloaded=time.strftime("%Y-%m-%d %H:%M"))
    _save_local_index(idx)
    if old and old.get("file") != entry["file"]:              # keep one file per model
        try:
            os.remove(os.path.join(SHARED_DIR, old["file"]))
        except OSError:
            pass
    return dest


def describe(entry):
    """One line for lists: who it is for, what it was trained on, how good it is."""
    kinds = " and ".join(k + "s" for k in entry.get("kinds", [])) or "synapses"
    t = entry.get("trained_on") or {}
    bits = [f"{entry.get('cell_type') or 'any cell'}, {kinds}"]
    if t.get("synapses"):
        n = len(t.get("cells") or [])
        bits.append(f"trained on {t['synapses']} synapses" + (f" of {n} cell{'s' if n != 1 else ''}" if n else ""))
    m = entry.get("metrics") or {}
    syn = m.get("synapse") or {}
    if not syn:                                   # a network for inputs only (or outputs only): its one kind's test
        one = [m[k] for k in ("input", "output") if isinstance(m.get(k), dict)]
        syn = one[0] if len(one) == 1 else {}
        if syn and syn.get("recall_at_t") is None and syn.get("recall_at_0_5") is not None:
            syn = dict(syn, recall_at_t=syn["recall_at_0_5"], false_pos_at_t=syn.get("false_pos_at_0_5", 0))
    if syn.get("recall_at_t") is not None:
        bits.append(f"on unseen synapses finds {syn['recall_at_t']:.0%}, false alarms {syn.get('false_pos_at_t', 0):.1%}"
                    + (f" (AUC {syn['auc']:.2f})" if syn.get("auc") else ""))
    return " · ".join(bits)


# ------------------------------------------------------------------ networks on this computer (named)
MY_DIR = os.path.dirname(SHARED_DIR)          # ~/ChATlas/synapse_models: the person's own networks
_info_cache = {}


def network_name(d):
    """The name a network goes by: its own, else the shared name it was published under, else its cell."""
    if d.get("name"):
        return str(d["name"])
    if d.get("shared") and d["shared"].get("name"):
        return str(d["shared"]["name"])
    return f"cell {d.get('target', '?')}"


def tuned_name(base, target):
    """The new name of a network retrained (fine-tuned) from `base` on cell `target`."""
    tag = f" (tuned on {target})"
    base = re.sub(r" \(tuned on [^)]*\)$", "", str(base))
    return base + tag


def network_info(path):
    """What a network file says about itself (cached by modification time)."""
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _info_cache:
        from .synlearn import prepare_torch
        prepare_torch()
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        n = d.get("n_train") or (None, None)
        _info_cache[key] = dict(
            path=path, name=network_name(d), target=str(d.get("target", "")), shared=d.get("shared"),
            based_on=d.get("based_on"), kinds=list(d.get("kinds_learnt") or []),
            trained_on=dict(synapses=n[0], non_synapse=n[1], cells=[str(c) for c in (d.get("cells") or [])]),
            metrics=d.get("metrics") or {}, modified=time.strftime("%Y-%m-%d", time.localtime(st.st_mtime)))
    return _info_cache[key]


def my_networks(folder=None):
    """The person's own networks (one per cell they trained on), newest first."""
    folder = folder or MY_DIR
    out = []
    try:
        names = os.listdir(folder)
    except OSError:
        return out
    for f in names:
        p = os.path.join(folder, f)
        if f.endswith(".pt") and os.path.isfile(p):
            try:
                out.append(network_info(p))
            except Exception:
                pass                                  # unreadable or half-written file: not offered
    return sorted(out, key=lambda i: os.path.getmtime(i["path"]), reverse=True)


def rename_network(path, name):
    """Give one of the person's own networks a new name (written into the file)."""
    from .synlearn import prepare_torch
    prepare_torch()
    import torch
    name = str(name).strip()
    if not name:
        raise ValueError("a network needs a name")
    d = torch.load(path, map_location="cpu", weights_only=False)
    d["name"] = name
    tmp = path + ".tmp"
    torch.save(d, tmp)
    os.replace(tmp, path)
    return name


# ------------------------------------------------------------------ publishing (maintainer only)
def load_token():
    t = os.environ.get(TOKEN_ENV, "").strip()
    if t:
        return t
    try:
        with open(TOKEN_FILE, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def save_token(token):
    """Saved in ~/ChATlas/github_token, readable only by this user; an empty token removes the file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not token:
        try:
            os.remove(TOKEN_FILE)
        except OSError:
            pass
        return
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token.strip())
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass


def can_publish(token=None):
    """True when this computer has a token that may write to the models repository (asks GitHub)."""
    token = token or load_token()
    if not token:
        return False
    try:
        d = _json(f"{API}/repos/{REPO}", token=token, timeout=8)
        return bool((d.get("permissions") or {}).get("push"))
    except Exception:
        return False


def slug(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "model"


def _release(token, log=print):
    try:
        return _json(f"{API}/repos/{REPO}/releases/tags/{TAG}", token=token)
    except Exception as e:
        if getattr(e, "code", None) != 404:
            raise
    log("creating the 'models' release in " + REPO)
    return _json(f"{API}/repos/{REPO}/releases", token=token, method="POST",
                 data=dict(tag_name=TAG, name="Synapse models",
                           body="Synapse models for ChATlas. Download them from inside ChATlas: Annotate → Shared models.",
                           draft=False, prerelease=False))


def _upload(token, release, name, data, content_type="application/octet-stream"):
    for a in release.get("assets") or []:                    # same name: replace
        if a.get("name") == name:
            _json(f"{API}/repos/{REPO}/releases/assets/{a['id']}", token=token, method="DELETE")
    url = f"{UPLOADS}/repos/{REPO}/releases/{release['id']}/assets?name={name}"
    with _request(url, data=data, method="POST", headers={"Authorization": f"Bearer {token}", "Content-Type": content_type,
                                                           "Accept": "application/vnd.github+json"}, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def publish(model_path, name, cell_type="", description="", token=None, log=print, extra=None):
    """Upload a trained model (.pt) as a new version of the shared model called `name`, and update models.json.
    Returns the new index entry."""
    from .synlearn import prepare_torch
    prepare_torch()
    import torch
    token = token or load_token()
    if not token:
        raise PermissionError("no GitHub token saved on this computer")
    d = torch.load(model_path, map_location="cpu", weights_only=False)
    rel = _release(token, log)
    index = fetch_index() or {"format": 1, "models": []}
    mid = slug(name)
    prev = [m for m in index["models"] if m["id"] == mid]
    version = max([int(m.get("version", 1)) for m in prev] + [0]) + 1
    fname = f"{mid}-v{version}.pt"
    m = json.loads(json.dumps(d.get("metrics") or {}, default=float))      # plain numbers for the index
    n = d.get("n_train") or (None, None)
    cells = list(d.get("cells") or ([d["target"]] if d.get("target") else []))
    entry = dict(id=mid, name=name, version=version, file=fname, cell_type=cell_type, description=description,
                 kinds=list(d.get("kinds_learnt") or []),
                 trained_on=dict(synapses=n[0], non_synapse=n[1], cells=[str(c) for c in cells]),
                 metrics=m,
                 band_um=d.get("band_um"), vox_nm=d.get("vox_nm"), patch=d.get("patch"),
                 published=time.strftime("%Y-%m-%d"), min_chatlas=__version__)
    entry.update(extra or {})
    # the uploaded file carries its own description, so a downloaded model explains itself
    d["shared"] = {k: entry[k] for k in ("id", "name", "version", "cell_type", "description", "published")}
    d["name"] = name                                   # downloaded, it goes by exactly this name
    tmp = os.path.join(tempfile.mkdtemp(prefix="chatlas-publish-"), fname)
    torch.save(d, tmp)
    entry["sha256"], entry["size"] = sha256(tmp), os.path.getsize(tmp)
    log(f"uploading {fname} ({entry['size'] / 1e6:.1f} MB) to {REPO}")
    with open(tmp, "rb") as f:
        _upload(token, rel, fname, f.read())
    index["models"] = [x for x in index["models"] if x["id"] != mid] + [entry]
    index["format"] = 1
    index["updated"] = time.strftime("%Y-%m-%d %H:%M")
    rel = _json(f"{API}/repos/{REPO}/releases/{rel['id']}", token=token)        # fresh asset list
    _upload(token, rel, INDEX, json.dumps(index, indent=1).encode(), "application/json")
    log(f"published '{name}' version {version}: everyone's ChATlas will offer it at the next start")
    return entry
