"""Три джерела невизначеності та інтегральний Confidence Score.

U_obs   — мало спостережень, вузький діапазон кутів, ковзний кут, близькість до неоглянутої зони
U_photo — неузгодженість яскравості між кадрами (σ_c)
U_geom  — нестабільність SDF (σ_SDF), порушення ейконального рівняння, розкид нормалей
U = Σ wᵢ·Uᵢ / Σ wᵢ,   C = 1 − U ∈ [0, 1]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .recon import TSDFVolume, sample_grid


@dataclass
class UncertaintyConfig:
    weights: tuple[float, float, float] = (0.6, 0.1, 0.3)  # w_obs, w_photo, w_geom
    n0: float = 5.0                # характерна кількість спостережень
    theta0_deg: float = 10.0       # характерний кутовий розкид
    frontier_size: int = 5         # вікно (вокселів) для частки неоглянутого сусідства
    incidence_weight: float = 0.0  # внесок ковзного кута (нормаль з TSDF шумна; 0 — вимкнено)
    photo_prior: float = 0.5       # U_photo, якщо спостережень < 2
    scales: dict = field(default_factory=dict)  # фіксовані масштаби нормалізації; порожньо → адаптивні


@dataclass
class UncertaintyResult:
    U_obs: np.ndarray
    U_photo: np.ndarray
    U_geom: np.ndarray
    U: np.ndarray
    confidence: np.ndarray
    scales: dict
    weights: tuple[float, float, float]

    def combine(self, weights) -> UncertaintyResult:
        """Перерахунок U/C з іншими вагами без повторної реконструкції."""
        w = np.asarray(weights, float)
        U = np.clip((w[0] * self.U_obs + w[1] * self.U_photo + w[2] * self.U_geom) / w.sum(), 0, 1)
        return UncertaintyResult(self.U_obs, self.U_photo, self.U_geom, U, 1 - U,
                                 self.scales, tuple(w))


def _squash(x, scale):
    return 1.0 - np.exp(-x / max(scale, 1e-9))


def _adaptive_scale(x, mask):
    vals = x[mask]
    med = np.median(vals) if vals.size else 1.0
    return float(med / np.log(2) + 1e-9)  # медіана поверхні → 0.5


def compute_voxel_uncertainty(vol: TSDFVolume, cfg: UncertaintyConfig | None = None):
    """Повертає словник 3D-сіток U_obs, U_photo, U_geom і використані масштаби."""
    cfg = cfg or UncertaintyConfig()
    g = vol.grid
    st = vol.stats
    n = g(st.n)
    observed = g(vol.weight) > 0
    surface = (np.abs(g(vol.tsdf)) < 0.5) & (n >= 2)

    # --- геометрія сітки: нормалі з градієнта SDF
    sdf_m = g(vol.tsdf) * vol.trunc
    grad = np.stack(np.gradient(sdf_m, vol.voxel), -1)
    gnorm = np.linalg.norm(grad, axis=-1)
    normal = grad / np.maximum(gnorm, 1e-6)[..., None]

    # --- U_obs
    vdir = g(st.vdir)
    vmean = vdir / np.maximum(np.linalg.norm(vdir, axis=-1), 1e-6)[..., None]
    cos_inc = np.abs((vmean * normal).sum(-1))
    theta = g(st.view_spread)
    c_count = 1 - np.exp(-n / cfg.n0)
    c_spread = 1 - np.exp(-theta / np.deg2rad(cfg.theta0_deg))
    c_angle = 0.5 + 0.5 * c_spread  # навіть один ракурс дає половину довіри за кутом
    c_angle = (1 - cfg.incidence_weight) * c_angle + cfg.incidence_weight * cos_inc
    frontier = ndimage.uniform_filter((~observed).astype(np.float32), size=cfg.frontier_size)
    U_obs = 1 - c_count * c_angle * (1 - frontier)

    # --- U_photo
    sc = cfg.scales
    sig_c = np.sqrt(g(st.color_var))
    s_c = sc.get("color", _adaptive_scale(sig_c, surface))
    U_photo = np.where(n >= 2, _squash(sig_c, s_c), cfg.photo_prior)

    # --- U_geom
    sig_s = np.sqrt(g(st.sdf_var)) / vol.trunc
    eik = np.abs(gnorm - 1.0)
    nm = np.stack([ndimage.uniform_filter(normal[..., k], 3) for k in range(3)], -1)
    ndisp = 1 - np.linalg.norm(nm, axis=-1)
    s_s = sc.get("sdf", _adaptive_scale(sig_s, surface))
    s_e = sc.get("eikonal", _adaptive_scale(eik, surface))
    s_n = sc.get("normal", _adaptive_scale(ndisp, surface))
    U_geom = (_squash(sig_s, s_s) + _squash(eik, s_e) + _squash(ndisp, s_n)) / 3

    for U in (U_obs, U_photo, U_geom):
        U[~observed] = 1.0
    scales = {"color": s_c, "sdf": s_s, "eikonal": s_e, "normal": s_n}
    return {"U_obs": U_obs, "U_photo": U_photo, "U_geom": U_geom}, scales


def vertex_uncertainty(vol: TSDFVolume, verts: np.ndarray,
                       cfg: UncertaintyConfig | None = None) -> UncertaintyResult:
    cfg = cfg or UncertaintyConfig()
    grids, scales = compute_voxel_uncertainty(vol, cfg)
    gp = vol.world_to_grid(verts)
    comp = {k: np.clip(sample_grid(v.astype(np.float32), gp), 0, 1) for k, v in grids.items()}
    base = UncertaintyResult(comp["U_obs"], comp["U_photo"], comp["U_geom"],
                             None, None, scales, cfg.weights)
    return base.combine(cfg.weights)
