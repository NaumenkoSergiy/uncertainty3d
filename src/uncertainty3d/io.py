"""Завантаження RGB-D послідовностей: ScanNet (експорт SensReader), Replica (формат NICE-SLAM)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def scaled(self, s: float) -> Intrinsics:
        return Intrinsics(
            round(self.width * s), round(self.height * s),
            self.fx * s, self.fy * s, self.cx * s, self.cy * s,
        )


@dataclass
class Frame:
    """Один RGB-D кадр. color: (H,W,3) float32 у [0,1]; depth: (H,W) float32 у метрах (0 = пропуск);
    pose: 4x4 camera-to-world."""

    color: np.ndarray
    depth: np.ndarray
    pose: np.ndarray
    index: int = 0


@dataclass
class Sequence:
    intrinsics: Intrinsics
    frames: list[Frame]
    name: str = "sequence"
    gt_points: np.ndarray | None = None  # (M,3) еталонна геометрія, якщо є
    gt_sdf: object | None = field(default=None, repr=False)  # callable(p)->sdf, лише для синтетики


def _load_rgb(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _load_depth(path: Path, scale: float, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path)
    if size is not None and img.size != size:
        img = img.resize(size, Image.NEAREST)
    return np.asarray(img, dtype=np.float32) / scale


def _resize_depth(depth: np.ndarray, s: float) -> np.ndarray:
    if s == 1.0:
        return depth
    h, w = depth.shape
    img = Image.fromarray(depth).resize((round(w * s), round(h * s)), Image.NEAREST)
    return np.asarray(img, dtype=np.float32)


def load_scannet(root: str | Path, stride: int = 10, max_frames: int | None = None,
                 scale: float = 1.0, gt_mesh: str | Path | None = None) -> Sequence:
    """ScanNet, експортований `SensReader/python/reader.py`:
    root/color/*.jpg, root/depth/*.png (мм), root/pose/*.txt, root/intrinsic/intrinsic_depth.txt.
    Колір масштабується до розміру глибини."""
    root = Path(root)
    K = np.loadtxt(root / "intrinsic" / "intrinsic_depth.txt")
    depth_files = sorted((root / "depth").glob("*.png"), key=lambda p: int(p.stem))
    w, h = Image.open(depth_files[0]).size
    intr = Intrinsics(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]).scaled(scale)
    frames = []
    for i, dp in enumerate(depth_files[::stride]):
        idx = int(dp.stem)
        pose = np.loadtxt(root / "pose" / f"{idx}.txt")
        if not np.all(np.isfinite(pose)):
            continue  # у ScanNet трапляються -inf пози
        depth = _resize_depth(_load_depth(dp, 1000.0), scale)
        color = _load_rgb(root / "color" / f"{idx}.jpg", (intr.width, intr.height))
        frames.append(Frame(color, depth, pose, idx))
        if max_frames and len(frames) >= max_frames:
            break
    gt = read_ply_points(gt_mesh) if gt_mesh else None
    return Sequence(intr, frames, name=root.name, gt_points=gt)


def load_replica(root: str | Path, stride: int = 10, max_frames: int | None = None,
                 scale: float = 0.5, gt_mesh: str | Path | None = None) -> Sequence:
    """Replica у форматі NICE-SLAM: root/results/frame*.jpg, depth*.png (scale 6553.5), root/traj.txt."""
    root = Path(root)
    intr = Intrinsics(1200, 680, 600.0, 600.0, 599.5, 339.5).scaled(scale)
    poses = np.loadtxt(root / "traj.txt").reshape(-1, 4, 4)
    colors = sorted((root / "results").glob("frame*.jpg"))
    depths = sorted((root / "results").glob("depth*.png"))
    frames = []
    for i in range(0, len(colors), stride):
        depth = _resize_depth(_load_depth(depths[i], 6553.5), scale)
        color = _load_rgb(colors[i], (intr.width, intr.height))
        frames.append(Frame(color, depth, poses[i], i))
        if max_frames and len(frames) >= max_frames:
            break
    gt = read_ply_points(gt_mesh) if gt_mesh else None
    return Sequence(intr, frames, name=root.name, gt_points=gt)


_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}


def read_ply_points(path: str | Path) -> np.ndarray:
    """Мінімальний читач вершин PLY (ascii / binary_little_endian). Повертає (N,3) float64."""
    with open(path, "rb") as f:
        header, props, n_vert, fmt, in_vertex = [], [], 0, "ascii", False
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            tok = line.split()
            if tok[:1] == ["format"]:
                fmt = tok[1]
            elif tok[:2] == ["element", "vertex"]:
                n_vert, in_vertex = int(tok[2]), True
            elif tok[:1] == ["element"]:
                in_vertex = False
            elif tok[:1] == ["property"] and in_vertex:
                props.append((tok[2], _PLY_TYPES[tok[1]]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n_vert)
            names = [p[0] for p in props]
            return data[:, [names.index("x"), names.index("y"), names.index("z")]]
        dtype = np.dtype([(n, ("<" if "little" in fmt else ">") + t) for n, t in props])
        v = np.frombuffer(f.read(dtype.itemsize * n_vert), dtype=dtype, count=n_vert)
        return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
