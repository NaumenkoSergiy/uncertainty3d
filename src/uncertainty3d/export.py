"""Експорт: PLY з тепловою картою та скалярами, NPZ, JSON-звіт із зонами для повторного сканування."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from scipy import ndimage


def confidence_colors(conf: np.ndarray, cmap: str = "RdYlGn") -> np.ndarray:
    """Червоний — низька довіра, зелений — висока."""
    return colormaps[cmap](np.clip(conf, 0, 1))[:, :3]


def vertex_normals(verts, faces):
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def write_ply(path, verts, faces, colors=None, scalars: dict | None = None) -> None:
    """Binary little-endian PLY; scalars → додаткові float-властивості вершин (напр. confidence)."""
    scalars = scalars or {}
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    fields += [(k, "<f4") for k in scalars]
    v = np.empty(len(verts), dtype=fields)
    v["x"], v["y"], v["z"] = verts.T
    if colors is not None:
        c = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        v["red"], v["green"], v["blue"] = c.T
    for k, a in scalars.items():
        v[k] = a
    tnames = {"<f4": "float", "u1": "uchar"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(verts)}"]
    header += [f"property {tnames[t]} {n}" for n, t in fields]
    header += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    f = np.empty(len(faces), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    f["n"], f["i"] = 3, faces
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(v.tobytes())
        fh.write(f.tobytes())


def rescan_zones(verts, faces, conf, threshold=0.4, cell=0.25, min_vertices=40,
                 min_density=0.6, standoff=1.5):
    """Групує ненадійні вершини (C < τ) у зв'язні зони і пропонує точку для повторної зйомки."""
    bad = conf < threshold
    if bad.sum() == 0:
        return []
    vn = vertex_normals(verts, faces)
    lo = verts.min(0)
    allc = np.floor((verts - lo) / cell).astype(int)
    tot = np.zeros(allc.max(0) + 1, int)
    badc = np.zeros_like(tot)
    np.add.at(tot, tuple(allc.T), 1)
    np.add.at(badc, tuple(allc[bad].T), 1)
    # зона = зв'язна група комірок, де ненадійних вершин більшість (тонкі краї не зливаються)
    occ = badc > min_density * np.maximum(tot, 1)
    lab, nlab = ndimage.label(occ)
    cells = allc[bad]
    vlab = lab[tuple(cells.T)]
    bad_idx = np.flatnonzero(bad)
    zones = []
    for z in range(1, nlab + 1):
        ii = bad_idx[vlab == z]
        if len(ii) < min_vertices:
            continue
        c = verts[ii].mean(0)
        n = vn[ii].mean(0)
        n = n / (np.linalg.norm(n) + 1e-9)
        zones.append({
            "centroid": np.round(c, 3).tolist(),
            "n_vertices": len(ii),
            "bbox_min": np.round(verts[ii].min(0), 3).tolist(),
            "bbox_max": np.round(verts[ii].max(0), 3).tolist(),
            "mean_confidence": float(conf[ii].mean()),
            "suggested_viewpoint": np.round(c + n * standoff, 3).tolist(),
        })
    return sorted(zones, key=lambda z: -z["n_vertices"])


class Report(dict):
    def to_json(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
