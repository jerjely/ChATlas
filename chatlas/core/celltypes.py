"""Cells of one type around a point."""
import numpy as np
import pandas as pd


def type_catalog(labels, source="manual+machine"):
    """Cells per type, each type under one class: the class most of its cells have, taken from the same
    table as the type (manual type -> manual class, machine type -> machine class)."""
    col = "label" if source == "manual" else "any_type"
    if source == "manual":
        cls = labels["manual_class"]
    elif "type_class" in labels:
        cls = labels["type_class"]
    else:
        cls = labels["manual_class"].where(labels["label"].notna(), labels["auto_class"])
    df = pd.DataFrame({"class": cls.fillna("unclassified").astype(str), "type": labels[col]}).dropna(subset=["type"])
    df = df[df["type"].astype(str).str.len() > 0]
    df.loc[df["class"].str.contains("|", regex=False), "class"] = "unclassified"   # cells filed under several classes
    major = df.groupby("type")["class"].agg(lambda c: c.value_counts().index[0])
    out = df.groupby("type").size().rename("n").reset_index()
    out["class"] = out["type"].map(major)
    return out[["class", "type", "n"]].sort_values(["class", "n"], ascending=[True, False]).reset_index(drop=True)


def cells_of_type(labels, cell_type, center_vox, radius_um, vox_nm, source="manual+machine"):
    col = "label" if source == "manual" else "any_type"
    sel = labels[labels[col] == cell_type].copy()
    d = np.hypot(sel.x - center_vox[0], sel.y - center_vox[1]) * vox_nm[0] / 1000
    sel["dist_um"] = d
    sel = sel[d <= radius_um].sort_values("dist_um")
    sel["label_source"] = np.where(sel.label == cell_type, "manual", "machine")
    return sel


def context_cells(labels, center_vox, radius_um, vox_nm):
    d = np.hypot(labels.x - center_vox[0], labels.y - center_vox[1]) * vox_nm[0] / 1000
    out = labels[d <= radius_um].copy()
    out["dist_um"] = d[d <= radius_um]
    return out
