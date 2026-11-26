"""Щільна TSDF Fusion на NumPy з накопиченням статистик VoxelStats.

Кожен воксель під час інтеграції накопичує:
  n      — кількість спостережень поблизу поверхні (|sdf| < trunc)
  vdir   — сума одиничних векторів напрямку огляду (→ діапазон кутів θ)
  I, M2I — середнє та M2 (Велфорд) яскравості → σ²_c
  S, M2S — середнє та M2 спостережуваної SDF → σ²_SDF
Open3D тут не потрібен: стандартний ScalableTSDFVolume не віддає повиксельну статистику,
тому ядро реалізоване векторизовано; Open3D використовується опційно для перегляду.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage import measure

from .io import Frame, Intrinsics, Sequence


@dataclass
class VoxelStats:
    n: np.ndarray
    vdir: np.ndarray
    I_mean: np.ndarray
    I_M2: np.ndarray
    S_mean: np.ndarray
    S_M2: np.ndarray

    @property
    def color_var(self):
        return np.where(self.n > 1, self.I_M2 / np.maximum(self.n - 1, 1), 0.0)

    @property
    def sdf_var(self):
        return np.where(self.n > 1, self.S_M2 / np.maximum(self.n - 1, 1), 0.0)

    @property
    def view_spread(self):
        """Кутовий розкид напрямків огляду, рад: arccos(довжина середнього вектора)."""
        R = np.linalg.norm(self.vdir, axis=-1) / np.maximum(self.n, 1)
        return np.arccos(np.clip(R, 0, 1))


class TSDFVolume:
    def __init__(self, lo, hi, voxel: float = 0.04, trunc_mult: float = 4.0,
                 max_voxels: int = 30_000_000, with_stats: bool = True):
        self.with_stats = with_stats
        self.voxel = float(voxel)
        self.trunc = trunc_mult * self.voxel
        self.origin = np.asarray(lo, np.float64)
        self.dims = np.ceil((np.asarray(hi) - self.origin) / self.voxel).astype(int) + 1
        N = int(np.prod(self.dims))
        if N > max_voxels:
            raise MemoryError(f"Сітка {tuple(self.dims)} = {N:,} вокселів; збільште voxel "
                              f"або обріжте bounds")
        g = np.stack(np.meshgrid(*[np.arange(d) for d in self.dims], indexing="ij"), -1)
        self.centers = (self.origin + g.reshape(-1, 3) * self.voxel).astype(np.float32)
        f32 = lambda *s: np.zeros((N, *s), np.float32)
        self.tsdf = np.ones(N, np.float32)
        self.weight = f32()
        self.rgb = f32(3)
        self.stats = VoxelStats(f32(), f32(3), f32(), f32(), f32(), f32())

    def integrate(self, frame: Frame, K: Intrinsics) -> None:
        T = frame.pose
        R, t = T[:3, :3].astype(np.float32), T[:3, 3].astype(np.float32)
        pc = (self.centers - t) @ R          # world → camera
        z = pc[:, 2]
        zs = np.where(z > 1e-3, z, 1.0)
        u = np.round(pc[:, 0] * K.fx / zs + K.cx - 0.5).astype(np.int32)
        v = np.round(pc[:, 1] * K.fy / zs + K.cy - 0.5).astype(np.int32)
        inimg = (z > 1e-3) & (u >= 0) & (u < K.width) & (v >= 0) & (v < K.height)
        idx = np.flatnonzero(inimg)
        d = frame.depth[v[idx], u[idx]]
        ok = d > 0
        idx, d = idx[ok], d[ok]
        sdf = d - z[idx]
        keep = sdf > -self.trunc
        idx, sdf = idx[keep], sdf[keep]
        tsdf = np.clip(sdf / self.trunc, -1, 1)
        w0 = self.weight[idx]
        self.tsdf[idx] = (self.tsdf[idx] * w0 + tsdf) / (w0 + 1)
        self.weight[idx] = w0 + 1
        if not self.with_stats:  # режим «базова TSDF» для вимірювання накладних витрат
            return

        near = np.abs(sdf) < self.trunc
        ni, s = idx[near], sdf[near]
        col = frame.color[v[ni], u[ni]]
        st = self.stats
        n1 = st.n[ni] + 1
        st.n[ni] = n1
        self.rgb[ni] += col
        vd = t - self.centers[ni]
        st.vdir[ni] += vd / np.linalg.norm(vd, axis=1, keepdims=True)
        I = col.mean(1)
        dI = I - st.I_mean[ni]
        st.I_mean[ni] += dI / n1
        st.I_M2[ni] += dI * (I - st.I_mean[ni])
        dS = s - st.S_mean[ni]
        st.S_mean[ni] += dS / n1
        st.S_M2[ni] += dS * (s - st.S_mean[ni])

    def grid(self, a: np.ndarray) -> np.ndarray:
        return a.reshape(*self.dims, *a.shape[1:])

    def extract_mesh(self):
        """Marching cubes лише в спостереженій області. Повертає (verts, faces, vertex_colors)."""
        from scipy import ndimage
        obs = self.grid(self.weight) > 0
        # Неспостережені воксели (init=+1) поряд із від'ємними дають фантомні поверхні «за стіною».
        # Заповнюємо їх значенням найближчого спостереженого вокселя — нових перетинів нуля немає.
        _, ind = ndimage.distance_transform_edt(~obs, return_indices=True)
        vol = self.grid(self.tsdf)[tuple(ind)]
        verts, faces, _, _ = measure.marching_cubes(vol, level=0.0, mask=obs)
        # прибираємо грані, що торкаються неспостережених вокселів
        good_v = sample_grid(obs.astype(np.float32), verts) > 0.999  # обидва кінці ребра видимі
        keep = good_v[faces].all(1)
        used = np.unique(faces[keep])
        remap = -np.ones(len(verts), np.int64)
        remap[used] = np.arange(len(used))
        verts, faces = verts[used], remap[faces[keep]]
        colors = sample_grid(self.grid(self.rgb / np.maximum(self.stats.n, 1)[:, None]), verts)
        return (self.origin + verts * self.voxel), faces.astype(np.int32), np.clip(colors, 0, 1)

    def world_to_grid(self, pts: np.ndarray) -> np.ndarray:
        return (pts - self.origin) / self.voxel


def sample_grid(grid: np.ndarray, gpts: np.ndarray) -> np.ndarray:
    """Трилінійна інтерполяція скалярної (X,Y,Z) або векторної (X,Y,Z,C) сітки в точках сітки."""
    from scipy.ndimage import map_coordinates
    c = gpts.T
    if grid.ndim == 3:
        return map_coordinates(grid, c, order=1, mode="nearest")
    return np.stack([map_coordinates(grid[..., k], c, order=1, mode="nearest")
                     for k in range(grid.shape[-1])], -1)


def estimate_bounds(seq: Sequence, step: int = 8, margin: float = 0.15):
    """Габарити сцени за зворотною проекцією підвибірки пікселів глибини."""
    K, pts = seq.intrinsics, []
    for f in seq.frames:
        v, u = np.mgrid[0:K.height:step, 0:K.width:step]
        d = f.depth[v, u]
        m = d > 0
        x = (u[m] + 0.5 - K.cx) / K.fx * d[m]
        y = (v[m] + 0.5 - K.cy) / K.fy * d[m]
        pts.append(np.stack([x, y, d[m]], 1) @ f.pose[:3, :3].T + f.pose[:3, 3])
    P = np.concatenate(pts)
    return np.percentile(P, 0.5, 0) - margin, np.percentile(P, 99.5, 0) + margin
