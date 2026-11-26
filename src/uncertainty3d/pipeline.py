"""Високорівневий API: RGB-D → TSDF + VoxelStats → U_obs/U_photo/U_geom → Confidence → експорт/звіт."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import io, synthetic
from .export import Report, confidence_colors, rescan_zones, write_ply
from .metrics import evaluate, fit_weights, gt_points_from_sdf, vertex_errors
from .preprocess import PreprocessConfig, preprocess
from .recon import TSDFVolume, estimate_bounds
from .uncertainty import UncertaintyConfig, UncertaintyResult, vertex_uncertainty


@dataclass
class Mesh:
    verts: np.ndarray
    faces: np.ndarray
    colors: np.ndarray


class Pipeline:
    def __init__(self, seq: io.Sequence, bounds=None,
                 pre: PreprocessConfig | None = None, unc: UncertaintyConfig | None = None):
        self.seq = seq
        self.bounds = bounds
        self.pre_cfg = pre or PreprocessConfig()
        self.unc_cfg = unc or UncertaintyConfig()
        self.mesh: Mesh | None = None
        self.unc: UncertaintyResult | None = None
        self.volume: TSDFVolume | None = None
        self.timings: dict = {}
        self._eval: dict | None = None

    # ---------- конструктори
    @classmethod
    def from_scannet(cls, root, **kw):
        return cls(io.load_scannet(root, **kw))

    @classmethod
    def from_replica(cls, root, **kw):
        return cls(io.load_replica(root, **kw))

    @classmethod
    def from_synthetic(cls, **kw):
        return cls(synthetic.make_scene(**kw), bounds=synthetic.scene_bounds())

    # ---------- основний прохід
    def run(self, voxel: float = 0.04, trunc_mult: float = 4.0):
        t0 = time.perf_counter()
        seq = preprocess(self.seq, self.pre_cfg)
        lo, hi = self.bounds if self.bounds is not None else estimate_bounds(seq)
        t1 = time.perf_counter()
        vol = TSDFVolume(lo, hi, voxel=voxel, trunc_mult=trunc_mult)
        for f in seq.frames:
            vol.integrate(f, seq.intrinsics)
        verts, faces, colors = vol.extract_mesh()
        t2 = time.perf_counter()
        self.unc = vertex_uncertainty(vol, verts, self.unc_cfg)
        t3 = time.perf_counter()
        self.volume, self.mesh = vol, Mesh(verts, faces, colors)
        self.timings = {"preprocess_s": t1 - t0, "tsdf_with_stats_s": t2 - t1,
                        "uncertainty_s": t3 - t2, "n_frames": len(seq.frames),
                        "voxel": voxel, "grid": [int(d) for d in vol.dims]}
        return self.mesh, self.unc.confidence

    def benchmark_overhead(self, voxel: float = 0.04) -> float:
        """Додатковий час модуля відносно базової TSDF (без статистик), частка."""
        seq = preprocess(self.seq, self.pre_cfg)
        lo, hi = self.bounds if self.bounds is not None else estimate_bounds(seq)
        t0 = time.perf_counter()
        base = TSDFVolume(lo, hi, voxel=voxel, with_stats=False)
        for f in seq.frames:
            base.integrate(f, seq.intrinsics)
        base.extract_mesh()
        t_base = time.perf_counter() - t0
        if not self.timings:
            self.run(voxel)
        full = self.timings["tsdf_with_stats_s"] + self.timings["uncertainty_s"]
        self.timings["tsdf_baseline_s"] = t_base
        self.timings["overhead"] = full / t_base - 1
        return self.timings["overhead"]

    # ---------- валідація
    def evaluate(self, err_threshold: float = 0.05, fit: bool = False) -> dict:
        """Порівняння з еталоном (потрібен gt_points або синтетична сцена)."""
        self._require()
        s = self.seq
        err = vertex_errors(self.mesh.verts, s.gt_points, s.gt_sdf)
        gt_pts = s.gt_points
        if gt_pts is None and s.gt_sdf is not None and self.bounds is not None:
            gt_pts = gt_points_from_sdf(s.gt_sdf, *self.bounds)
        res = evaluate(self.unc.U, err, err_threshold, self.unc, self.mesh.verts, gt_pts)
        if fit:
            w, _score = fit_weights(self.unc, err, err_threshold=err_threshold)
            fitted = self.unc.combine(w)
            res["fitted"] = {"weights": w, **{k: v for k, v in evaluate(
                fitted.U, err, err_threshold).items() if k in ("spearman_rho", "auroc")}}
        self.errors = err
        self._eval = res
        return res

    # ---------- вихід
    def export(self, path, conf=None):
        """PLY (теплова карта + скаляри confidence/u_obs/u_photo/u_geom) або NPZ — за розширенням."""
        self._require()
        conf = self.unc.confidence if conf is None else conf
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        m, u = self.mesh, self.unc
        if path.suffix == ".npz":
            np.savez_compressed(path, verts=m.verts, faces=m.faces, colors=m.colors,
                                confidence=conf, U=u.U, U_obs=u.U_obs, U_photo=u.U_photo,
                                U_geom=u.U_geom)
        else:
            write_ply(path, m.verts, m.faces, confidence_colors(conf),
                      {"confidence": conf, "u_obs": u.U_obs, "u_photo": u.U_photo,
                       "u_geom": u.U_geom})
        return path

    def report(self, threshold: float = 0.4) -> Report:
        self._require()
        u, m = self.unc, self.mesh
        bad = u.confidence < threshold
        zones = rescan_zones(m.verts, m.faces, u.confidence, threshold)
        rep = Report(
            scene=self.seq.name,
            threshold=threshold,
            n_vertices=len(m.verts),
            unreliable_fraction=float(bad.mean()),
            mean_uncertainty=float(u.U.mean()),
            mean_components={"U_obs": float(u.U_obs.mean()), "U_photo": float(u.U_photo.mean()),
                             "U_geom": float(u.U_geom.mean())},
            weights=list(u.weights),
            normalization_scales=u.scales,
            timings=self.timings,
            rescan_zones=zones,
            recommendations=_recommend(u, bad, zones),
        )
        if self._eval:
            rep["validation"] = self._eval
        return rep

    def plot(self, path, threshold: float = 0.4):
        from .viz import plot_maps
        self._require()
        return plot_maps(self.mesh.verts, self.mesh.faces, self.unc, path, threshold,
                         title=self.seq.name)

    def show(self, conf=None, threshold: float | None = 0.4):
        from .viz import show
        self._require()
        show(self.mesh.verts, self.mesh.faces,
             self.unc.confidence if conf is None else conf, threshold)

    def _require(self):
        if self.mesh is None:
            raise RuntimeError("Спершу викличте run()")


def _recommend(u, bad, zones):
    rec = []
    if bad.mean() > 0.3:
        rec.append("Понад 30% поверхні ненадійні — рекомендовано повторне сканування сцени.")
    if not bad.any():
        return ["Ненадійних зон не виявлено."]
    dom = {k: float(getattr(u, k)[bad].mean()) for k in ("U_obs", "U_photo", "U_geom")}
    main = max(dom, key=dom.get)
    rec.append({
        "U_obs": "Основна причина — неповний огляд: зніміть зони з інших кутів і ближче.",
        "U_photo": "Основна причина — фотометрія: додайте освітлення або зменште експозицію/рух.",
        "U_geom": "Основна причина — нестабільна геометрія: повільніший рух камери, "
                  "менша відстань до поверхні.",
    }[main])
    for i, z in enumerate(zones[:5], 1):
        rec.append(f"Зона {i}: центр {z['centroid']}, {z['n_vertices']} вершин, "
                   f"точка зйомки ≈ {z['suggested_viewpoint']}")
    return rec
