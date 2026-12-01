"""Colours: a chosen scheme, per-type colours (picked by the user or assigned once and then kept), and the fixed
colours of the target cell and the ChAT surfaces. Stored in the data folder (colors.json), so a type keeps the same
colour in every tab, graph and session."""
import json
import os

from ..core.config import DATA_DIR

COLORS_FILE = os.path.join(DATA_DIR, "colors.json")

SCHEMES = {
    "bright (dark background)": ["#4cc9f0", "#f72585", "#ffb703", "#80ed99", "#b5179e", "#fb8500", "#3a86ff", "#e9c46a",
                                 "#06d6a0", "#ef476f", "#a0c4ff", "#ffd6a5", "#9b5de5", "#00bbf9", "#f15bb5", "#c0fdff",
                                 "#caffbf", "#ff9f1c", "#8ecae6", "#d0f4de"],
    # Okabe & Ito, then Paul Tol's muted set: distinguishable with the common colour-vision deficiencies
    "colour-blind safe": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999",
                          "#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255",
                          "#AA4499"],
    "Tol bright": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"],
    "print (white background)": ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf",
                                 "#bcbd22", "#7f7f7f", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"],
    "pastel": ["#8dd3c7", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#bebada", "#ffffb3", "#d9d9d9",
               "#bc80bd", "#ccebc5", "#ffed6f"],
}
DEFAULT_SCHEME = "bright (dark background)"
FIXED_DEFAULTS = {"target": "#00c864", "off_surface": "#b5179e", "on_surface": "#3a86ff"}
FIXED_LABELS = {"target": "target cell", "off_surface": "OFF ChAT surface", "on_surface": "ON ChAT surface"}
GREY_TYPES = ("unknown", "no partner")


class ColorStore:
    def __init__(self, path=COLORS_FILE):
        self.path = path
        self.scheme = DEFAULT_SCHEME
        self.user = {}          # type -> colour the user picked
        self.auto = {}          # type -> index into the scheme, assigned the first time the type is seen
        self.fixed = dict(FIXED_DEFAULTS)
        self.load()

    # ---------------------------------------------------------------- persistence
    def load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return
        self.scheme = d.get("scheme", DEFAULT_SCHEME) if d.get("scheme") in SCHEMES else DEFAULT_SCHEME
        self.user = {str(k): str(v) for k, v in d.get("types", {}).items()}
        self.auto = {str(k): int(v) for k, v in d.get("auto", {}).items()}
        self.fixed.update({k: v for k, v in d.get("fixed", {}).items() if k in FIXED_DEFAULTS})

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"scheme": self.scheme, "types": self.user, "auto": self.auto, "fixed": self.fixed}, f, indent=2)
        except OSError:
            pass

    # ---------------------------------------------------------------- lookups
    @property
    def palette(self):
        return SCHEMES.get(self.scheme, SCHEMES[DEFAULT_SCHEME])

    def cycle(self, k):
        """k-th colour of the scheme (for individual cells, not types)."""
        p = self.palette
        return p[k % len(p)]

    def type_color(self, t):
        if t in self.user:
            return self.user[t]
        if t in GREY_TYPES:
            return "#9aa5b1"
        if t not in self.auto:
            used = set(self.auto.values())
            free = next((i for i in range(10_000) if i not in used), len(used))
            self.auto[t] = free
            self.save()
        return self.cycle(self.auto[t])

    def type_colors(self, types):
        return {t: self.type_color(t) for t in types}

    def get(self, key):
        return self.fixed.get(key, FIXED_DEFAULTS.get(key, "#cccccc"))

    # ---------------------------------------------------------------- changes
    def set_type(self, t, color):
        self.user[t] = color
        self.save()

    def reset_type(self, t):
        self.user.pop(t, None)
        self.save()

    def set_fixed(self, key, color):
        self.fixed[key] = color
        self.save()

    def set_scheme(self, name):
        if name in SCHEMES:
            self.scheme = name
            self.save()

    def reset_all(self):
        self.user.clear()
        self.auto.clear()
        self.fixed = dict(FIXED_DEFAULTS)
        self.save()


STORE = ColorStore()
