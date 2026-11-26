"""Швидкий старт: python examples/quickstart.py [шлях_до_scannet_сцени]

Без аргументів працює на синтетичній «пошкодженій кімнаті» (еталон відомий → є валідація).
"""

import sys

from uncertainty3d import Pipeline

if len(sys.argv) > 1:
    p = Pipeline.from_scannet(sys.argv[1], stride=10)
    voxel = 0.02
else:
    p = Pipeline.from_synthetic(n_frames=60)
    voxel = 0.04

mesh, conf = p.run(voxel=voxel)
print(f"Вершин: {len(mesh.verts)}, середня довіра: {conf.mean():.2f}")

if p.seq.gt_sdf is not None or p.seq.gt_points is not None:
    val = p.evaluate(err_threshold=0.02, fit=True)
    print(f"Spearman ρ = {val['spearman_rho']:.2f}, AUROC = {val['auroc']:.2f}, "
          f"RMSE = {val['rmse'] * 100:.1f} см")
    print("Підібрані ваги:", val["fitted"]["weights"])

p.export("out/scene.ply", conf)
p.report(threshold=0.4).to_json("out/rep.json")
p.plot("out/uncertainty_maps.png")
# p.show(conf, threshold=0.4)   # інтерактивно (Open3D, якщо встановлено)
