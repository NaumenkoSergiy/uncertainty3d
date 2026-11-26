"""Метрики валідації: RMSE, Chamfer, Spearman ρ між U та похибкою, AUROC, підбір ваг."""

from __future__ import annotations

import itertools

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree


def vertex_errors(verts, gt_points=None, gt_sdf=None) -> np.ndarray:
    """Фактична похибка кожної вершини, м: |SDF_gt| або відстань до найближчої еталонної точки."""
    if gt_sdf is not None:
        return np.abs(gt_sdf(verts))
    if gt_points is not None:
        return cKDTree(gt_points).query(verts, workers=-1)[0]
    raise ValueError("Потрібні gt_points або gt_sdf")


def gt_points_from_sdf(gt_sdf, lo, hi, step=0.02) -> np.ndarray:
    from skimage import measure
    axes = [np.arange(a, b, step) for a, b in zip(lo, hi)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    v, *_ = measure.marching_cubes(gt_sdf(P), 0.0)
    return np.asarray(lo) + v * step


def chamfer(pred, gt):
    acc = cKDTree(gt).query(pred, workers=-1)[0]
    comp = cKDTree(pred).query(gt, workers=-1)[0]
    return float(acc.mean()), float(comp.mean()), float((acc.mean() + comp.mean()) / 2)


def auroc(scores, labels) -> float:
    """AUROC через статистику Манна–Вітні (без sklearn)."""
    labels = np.asarray(labels, bool)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = stats.rankdata(scores)
    return float((r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def evaluate(U, err, err_threshold=0.05, unc=None, pred=None, gt_points=None) -> dict:
    rho = stats.spearmanr(U, err).statistic
    out = {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mean_error": float(err.mean()),
        "spearman_rho": float(rho),
        "err_threshold": err_threshold,
        "bad_fraction": float((err > err_threshold).mean()),
        "auroc": auroc(U, err > err_threshold),
    }
    if unc is not None:  # внесок кожного компонента окремо
        out["per_component"] = {
            k: {"spearman_rho": float(stats.spearmanr(getattr(unc, k), err).statistic),
                "auroc": auroc(getattr(unc, k), err > err_threshold)}
            for k in ("U_obs", "U_photo", "U_geom")
        }
    if pred is not None and gt_points is not None:
        a, c, ch = chamfer(pred, gt_points)
        out.update(accuracy=a, completeness=c, chamfer=ch)
    return out


def fit_weights(unc, err, step=0.1, objective="spearman", err_threshold=0.05):
    """Перебір ваг на симплексі (зворотний зв'язок валідації → w₁…w₃)."""
    best, best_w = -np.inf, unc.weights
    grid = np.round(np.arange(0, 1 + 1e-9, step), 6)
    for w1, w2 in itertools.product(grid, grid):
        w3 = round(1 - w1 - w2, 6)
        if w3 < -1e-9:
            continue
        U = unc.combine((w1, w2, max(w3, 0))).U
        s = (stats.spearmanr(U, err).statistic if objective == "spearman"
             else auroc(U, err > err_threshold))
        if s > best:
            best, best_w = s, (float(w1), float(w2), float(max(w3, 0)))
    return best_w, float(best)
