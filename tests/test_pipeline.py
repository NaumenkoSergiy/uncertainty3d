import json

import numpy as np
import pytest
from PIL import Image

from uncertainty3d import Pipeline, load_scannet
from uncertainty3d.export import write_ply
from uncertainty3d.io import read_ply_points
from uncertainty3d.metrics import auroc


@pytest.fixture(scope="module")
def pipe():
    p = Pipeline.from_synthetic(n_frames=20, width=96, height=72)
    p.run(voxel=0.06)
    return p


def test_confidence_in_range(pipe):
    c = pipe.unc.confidence
    assert len(c) == len(pipe.mesh.verts) > 1000
    assert np.all((c >= 0) & (c <= 1))
    for k in ("U_obs", "U_photo", "U_geom"):
        u = getattr(pipe.unc, k)
        assert np.all((u >= 0) & (u <= 1))


def test_reconstruction_is_accurate(pipe):
    r = pipe.evaluate(err_threshold=0.03)
    assert r["rmse"] < 0.03  # реконструкція без фантомних поверхонь


def test_uncertainty_detects_bad_regions(pipe):
    r = pipe.evaluate(err_threshold=0.03)
    assert r["spearman_rho"] > 0.1
    assert r["auroc"] > 0.7


def test_reweighting(pipe):
    u2 = pipe.unc.combine((1, 0, 0))
    np.testing.assert_allclose(u2.U, pipe.unc.U_obs, atol=1e-6)


def test_export_and_report(pipe, tmp_path):
    ply = pipe.export(tmp_path / "s.ply")
    pts = read_ply_points(ply)
    np.testing.assert_allclose(pts, pipe.mesh.verts, atol=1e-5)
    pipe.export(tmp_path / "s.npz")
    rep = pipe.report(threshold=0.4)
    path = rep.to_json(tmp_path / "rep.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert 0 <= data["unreliable_fraction"] <= 1
    assert data["recommendations"]


def test_auroc_basic():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0


def test_ply_roundtrip(tmp_path):
    v = np.random.rand(10, 3)
    f = np.array([[0, 1, 2], [3, 4, 5]])
    write_ply(tmp_path / "a.ply", v, f, scalars={"confidence": np.ones(10)})
    np.testing.assert_allclose(read_ply_points(tmp_path / "a.ply"), v, atol=1e-6)


def test_scannet_loader(tmp_path):
    """Фейкова тека у форматі експорту SensReader."""
    for d in ("color", "depth", "pose", "intrinsic"):
        (tmp_path / d).mkdir()
    K = np.array([[50, 0, 32, 0], [0, 50, 24, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    np.savetxt(tmp_path / "intrinsic" / "intrinsic_depth.txt", K)
    for i in range(3):
        Image.fromarray(np.full((48, 64), 1500, np.uint16)).save(tmp_path / "depth" / f"{i}.png")
        Image.fromarray(np.zeros((96, 128, 3), np.uint8)).save(tmp_path / "color" / f"{i}.jpg")
        np.savetxt(tmp_path / "pose" / f"{i}.txt", np.eye(4))
    seq = load_scannet(tmp_path, stride=1)
    assert len(seq.frames) == 3
    assert seq.frames[0].color.shape == (48, 64, 3)
    assert np.isclose(seq.frames[0].depth.max(), 1.5)
