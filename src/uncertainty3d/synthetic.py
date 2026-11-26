"""Синтетична «пошкоджена кімната» з аналітичною SDF: пролом у стіні, завали, шафа-перешкода,
темна зона, повторювана текстура підлоги. Рендер RGB-D сфер-трейсингом + реалістичні шуми.

Дає еталонну геометрію, тож валідацію (Spearman, AUROC) можна запустити без завантаження датасетів.
"""

from __future__ import annotations

import numpy as np

from .io import Frame, Intrinsics, Sequence

ROOM_LO = np.array([0.0, 0.0, 0.0])
ROOM_HI = np.array([4.0, 3.0, 2.6])
BREACH_LO = np.array([1.2, 2.85, 0.6])  # пролом у стіні y=3
BREACH_HI = np.array([2.0, 3.45, 1.6])


def _inside_box(p, lo, hi):
    """Відстань усередину коробки (додатна всередині)."""
    return np.minimum(p - lo, hi - p).min(axis=-1)


def _outside_box(p, c, h):
    q = np.abs(p - c) - h
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)


def scene_sdf(p: np.ndarray) -> np.ndarray:
    """SDF вільного простору (>0 — повітря, <0 — матеріал), метри. p: (...,3)."""
    free = np.maximum(_inside_box(p, ROOM_LO, ROOM_HI), _inside_box(p, BREACH_LO, BREACH_HI))
    rubble1 = _outside_box(p, np.array([2.8, 0.9, 0.25]), np.array([0.35, 0.3, 0.25]))
    rubble2 = np.linalg.norm(p - np.array([1.0, 1.9, -0.15]), axis=-1) - 0.55
    cabinet = _outside_box(p, np.array([3.35, 2.25, 0.9]), np.array([0.25, 0.45, 0.9]))
    return np.minimum.reduce([free, rubble1, rubble2, cabinet])


def _normals(p, eps=1e-3):
    e = np.eye(3) * eps
    g = np.stack([scene_sdf(p + e[i]) - scene_sdf(p - e[i]) for i in range(3)], axis=-1)
    return g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12)


def _albedo(p, n):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    base = np.full(x.shape + (3,), 0.0)
    floor = np.abs(n[..., 2]) > 0.9
    # повторювана текстура підлоги (плитка 10 см)
    tile = ((np.floor(x / 0.1) + np.floor(y / 0.1)) % 2)[..., None]
    base[floor] = (0.35 + 0.3 * tile[floor]) * np.array([0.8, 0.75, 0.7])
    # стіни: велика клітинка + градієнт
    walls = ~floor
    check = ((np.floor(x / 0.5) + np.floor(y / 0.5) + np.floor(z / 0.5)) % 2)[..., None]
    base[walls] = (0.45 + 0.25 * check[walls]) * np.array([0.7, 0.8, 0.9])
    # завали: шум
    rub = (scene_sdf(p) > -1) & ((np.abs(p[..., 0] - 2.8) < 0.4) & (p[..., 1] < 1.3)
                                 | (np.linalg.norm(p[..., :2] - [1.0, 1.9], axis=-1) < 0.6))
    hsh = np.sin(x * 91.7 + y * 47.3 + z * 13.1) * 43758.5453
    noise = (hsh - np.floor(hsh))[..., None]
    base[rub] = (0.3 + 0.4 * noise[rub]) * np.array([0.7, 0.6, 0.5])
    return base


def _light(p, n):
    lp = np.array([0.6, 0.6, 2.4])  # єдине джерело в кутку — дальня частина кімнати темна
    d = lp - p
    r = np.linalg.norm(d, axis=-1, keepdims=True)
    lam = np.clip((d / r * n).sum(-1, keepdims=True), 0, 1)
    return 0.03 + 1.6 * lam / (1 + r**2)


def look_at(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """Поза camera-to-world у конвенції OpenCV (x вправо, y вниз, z вперед)."""
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4)
    T[:3, :3] = np.stack([r, d, f], axis=1)
    T[:3, 3] = eye
    return T


def render(pose: np.ndarray, K: Intrinsics, max_range=5.0, iters=96):
    """Сфер-трейсинг: повертає (depth z, color, normals, hit-mask)."""
    u, v = np.meshgrid(np.arange(K.width) + 0.5, np.arange(K.height) + 0.5)
    dirs_c = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u)], -1)
    dirs = dirs_c @ pose[:3, :3].T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    o = pose[:3, 3]
    t = np.full(u.shape, 0.02)
    for _ in range(iters):
        d = scene_sdf(o + dirs * t[..., None])
        active = (d > 5e-4) & (t < max_range)
        if not active.any():
            break
        t = np.where(active, t + d, t)
    p = o + dirs * t[..., None]
    hit = (np.abs(scene_sdf(p)) < 5e-3) & (t < max_range)
    n = _normals(p)
    z = t * (dirs @ pose[:3, 2])
    color = np.clip(_albedo(p, n) * _light(p, n), 0, 1)
    return np.where(hit, z, 0.0).astype(np.float32), color.astype(np.float32), n, hit, dirs


def make_scene(n_frames: int = 60, width: int = 160, height: int = 120, seed: int = 0,
               pose_noise: tuple[float, float] = (0.005, 0.3)) -> Sequence:
    """Генерує RGB-D послідовність з неповним оглядом. Пози для інтеграції зашумлені
    (pose_noise = (σ_t м, σ_r град) — незалежна похибка пози кожного кадру), рендер — за точними позами."""
    rng = np.random.default_rng(seed)
    K = Intrinsics(width, height, 0.9 * width, 0.9 * width, width / 2, height / 2)
    frames = []
    for i in range(n_frames):
        s = i / max(n_frames - 1, 1)
        eye = np.array([0.9 + 1.4 * s, 0.7 + 0.3 * np.sin(np.pi * s), 1.45])
        yaw = np.deg2rad(110 - 120 * s)  # від стіни з проломом до правої стіни
        target = eye + np.array([np.cos(yaw), np.sin(yaw), -0.35])
        T = look_at(eye, target)
        z, col, n, hit, dirs = render(T, K)
        # шум глибини (модель Kinect-подібного сенсора) + пропуски на ковзних кутах
        cos_inc = np.abs((n * dirs).sum(-1))
        sigma = 0.0012 + 0.0035 * (z - 0.4) ** 2 + 0.006 * (1 - cos_inc)
        # пасивне стерео (RealSense-подібний сенсор): у темряві шум глибини зростає,
        # на повторюваній текстурі трапляються хибні зіставлення (викиди)
        lum0 = col.mean(-1)
        sigma = sigma * np.where(lum0 < 0.12, 3.0, 1.0)
        floor_rep = (np.abs(n[..., 2]) > 0.9) & (rng.random(z.shape) < 0.04)
        z = z + rng.normal(0, 1, z.shape) * sigma + floor_rep * rng.choice([-1, 1], z.shape) * 0.05
        drop = (~hit) | (cos_inc < 0.2) | (rng.random(z.shape) < 0.02) | (z > 4.0)
        z = np.where(drop, 0.0, z).astype(np.float32)
        # фотометричний шум: сильніший у темряві (високий ISO)
        lum = col.mean(-1, keepdims=True)
        col = col * rng.uniform(0.95, 1.05) + rng.normal(0, 1, col.shape) * (0.01 + 0.04 * (lum < 0.12))
        col = np.clip(col, 0, 1).astype(np.float32)
        # похибка оцінки пози (незалежна для кожного кадру, як після bundle adjustment)
        ax = rng.normal(0, 1, 3)
        ax /= np.linalg.norm(ax)
        ang = np.deg2rad(rng.normal(0, pose_noise[1]))
        Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Tn = T.copy()
        Tn[:3, :3] = (np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx) @ T[:3, :3]
        Tn[:3, 3] = T[:3, 3] + rng.normal(0, pose_noise[0], 3)
        frames.append(Frame(col, z, Tn, i))
    return Sequence(K, frames, name="synthetic_damaged_room", gt_sdf=scene_sdf)


def scene_bounds(margin: float = 0.1):
    return ROOM_LO - margin, np.maximum(ROOM_HI, BREACH_HI) + margin
