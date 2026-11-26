"""CLI: `u3d demo` — синтетична сцена; `u3d run --scannet DIR | --replica DIR` — реальні дані."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import Pipeline
from .uncertainty import UncertaintyConfig


def _finish(p: Pipeline, a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.benchmark:
        p.benchmark_overhead(a.voxel)
    if p.seq.gt_points is not None or p.seq.gt_sdf is not None:
        p.evaluate(err_threshold=a.err_threshold, fit=a.fit_weights)
    p.export(out / "scene_uncertainty.ply")
    p.export(out / "scene_uncertainty.npz")
    rep = p.report(threshold=a.threshold)
    rep.to_json(out / "report.json")
    p.plot(out / "uncertainty_maps.png", threshold=a.threshold)
    summary = {k: rep[k] for k in ("n_vertices", "unreliable_fraction", "mean_uncertainty")}
    if "validation" in rep:
        v = rep["validation"]
        summary.update({k: v.get(k) for k in ("spearman_rho", "auroc", "rmse", "chamfer")})
        if "fitted" in v:
            summary["fitted"] = v["fitted"]
    if "overhead" in p.timings:
        summary["overhead"] = round(p.timings["overhead"], 3)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n".join(rep["recommendations"]))
    print(f"\nРезультати: {out.resolve()}")
    if a.show:
        p.show(threshold=a.threshold)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="u3d", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--voxel", type=float, default=0.04)
    common.add_argument("--threshold", type=float, default=0.4, help="поріг τ для маски C < τ")
    common.add_argument("--err-threshold", type=float, default=0.05, help="м, для AUROC")
    common.add_argument("--weights", type=float, nargs=3, default=(0.6, 0.1, 0.3))
    common.add_argument("--fit-weights", action="store_true")
    common.add_argument("--benchmark", action="store_true", help="виміряти накладні витрати")
    common.add_argument("--show", action="store_true", help="інтерактивний 3D-перегляд")
    common.add_argument("--out", default="out")

    d = sub.add_parser("demo", parents=[common], help="синтетична пошкоджена кімната")
    d.add_argument("--frames", type=int, default=60)
    d.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("run", parents=[common], help="ScanNet / Replica")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--scannet")
    src.add_argument("--replica")
    r.add_argument("--gt-mesh", help="PLY з еталонною геометрією для валідації")
    r.add_argument("--stride", type=int, default=10)
    r.add_argument("--max-frames", type=int)
    r.add_argument("--scale", type=float, default=None, help="масштаб кадрів (швидкість)")

    a = ap.parse_args(argv)
    cfg = UncertaintyConfig(weights=tuple(a.weights))
    if a.cmd == "demo":
        p = Pipeline.from_synthetic(n_frames=a.frames, seed=a.seed)
    else:
        kw = {"stride": a.stride, "max_frames": a.max_frames, "gt_mesh": a.gt_mesh}
        if a.scale is not None:
            kw["scale"] = a.scale
        p = Pipeline.from_scannet(a.scannet, **kw) if a.scannet else Pipeline.from_replica(
            a.replica, **kw)
    p.unc_cfg = cfg
    p.run(voxel=a.voxel)
    _finish(p, a)


if __name__ == "__main__":
    main()
