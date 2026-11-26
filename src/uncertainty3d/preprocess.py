"""Попередня обробка RGB-D: обрізання діапазону, медіанна фільтрація, видалення «літаючих» пікселів."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .io import Frame, Intrinsics, Sequence


@dataclass
class PreprocessConfig:
    min_depth: float = 0.1
    max_depth: float = 4.0
    median: int = 3            # розмір медіанного вікна (0 — вимкнено)
    edge_jump: float = 0.08    # м; стрибок глибини, вище якого піксель вважається «літаючим»
    min_cos_incidence: float = 0.25  # відкидати пікселі з надто ковзним кутом огляду (0 — вимкнено)


def incidence_cos(depth: np.ndarray, K: Intrinsics) -> np.ndarray:
    """|cos| кута між променем і нормаллю, оціненою з карти глибини (центральні різниці)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    P = np.stack([(u - K.cx) / K.fx * depth, (v - K.cy) / K.fy * depth, depth], -1)
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    r = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-9)
    return np.abs((n * r).sum(-1))


def filter_depth(depth: np.ndarray, cfg: PreprocessConfig, K: Intrinsics | None = None) -> np.ndarray:
    d = depth.copy()
    invalid = (d < cfg.min_depth) | (d > cfg.max_depth) | ~np.isfinite(d)
    d[invalid] = 0.0
    if cfg.median and cfg.median > 1:
        # пропуски (0) не повинні тягнути медіану донизу → заповнюємо найближчим валідним
        _, ind = ndimage.distance_transform_edt(invalid, return_indices=True)
        med = ndimage.median_filter(d[tuple(ind)], size=cfg.median)
        d = np.where(invalid, 0.0, med)
    if cfg.edge_jump > 0:
        mx = ndimage.maximum_filter(d, size=3)
        mn = ndimage.minimum_filter(np.where(d > 0, d, np.inf), size=3)
        flying = (mx - mn) > cfg.edge_jump * np.maximum(d, 1.0)
        d[flying] = 0.0
    if K is not None and cfg.min_cos_incidence > 0:
        d[incidence_cos(d, K) < cfg.min_cos_incidence] = 0.0
    return d.astype(np.float32)


def preprocess(seq: Sequence, cfg: PreprocessConfig | None = None) -> Sequence:
    cfg = cfg or PreprocessConfig()
    frames = [Frame(f.color, filter_depth(f.depth, cfg, seq.intrinsics), f.pose, f.index) for f in seq.frames]
    return Sequence(seq.intrinsics, frames, seq.name, seq.gt_points, seq.gt_sdf)
