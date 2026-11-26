"""Візуалізація: статичні теплові карти (Matplotlib) та інтерактивний перегляд (Open3D, опційно)."""

from __future__ import annotations

import numpy as np

from .export import confidence_colors, vertex_normals


def _ceiling_mask(verts, faces):
    vn = vertex_normals(verts, faces)
    return (np.abs(vn[:, 2]) > 0.8) & (verts[:, 2] > verts[:, 2].max() - 0.15)


def plot_maps(verts, faces, unc, path=None, threshold=0.4, max_faces=40_000,
              elev=50, azim=-60, title=None):
    """Чотири панелі: C, U_obs, U_photo, U_geom (меш, стеля прихована)."""
    import matplotlib
    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    hide = _ceiling_mask(verts, faces)
    fidx = np.flatnonzero(~hide[faces].any(1))
    if len(fidx) > max_faces:
        fidx = np.random.default_rng(0).choice(fidx, max_faces, replace=False)
    F = faces[fidx]
    tris = verts[F]
    P = verts[np.unique(F)]
    panels = [
        (f"Confidence C (червоне: C < {threshold:.2f})", unc.confidence, "RdYlGn"),
        ("U_obs — спостереження", unc.U_obs, "inferno"),
        ("U_photo — фотометрія", unc.U_photo, "inferno"),
        ("U_geom — геометрія", unc.U_geom, "inferno"),
    ]
    fig = plt.figure(figsize=(14, 11))
    for k, (name, val, cmap) in enumerate(panels):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        fc = colormaps[cmap](val[F].mean(1))
        ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, linewidths=0))
        lo, hi = P.min(0), P.max(0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(hi - lo)
        ax.set_axis_off()
        ax.set_title(name)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        fig.colorbar(sm, ax=ax, shrink=0.6)
    if title:
        fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


def show(verts, faces, conf, threshold=None):
    """Інтерактивний 3D-візуалізатор. Open3D, якщо встановлено; інакше — Matplotlib."""
    colors = confidence_colors(conf)
    if threshold is not None:  # ненадійні ділянки — насичено червоні
        colors[conf < threshold] = [0.9, 0.05, 0.05]
    try:
        import open3d as o3d
    except ImportError:
        import matplotlib.pyplot as plt
        keep = ~_ceiling_mask(verts, faces)
        ax = plt.figure(figsize=(9, 7)).add_subplot(projection="3d")
        ax.scatter(*verts[keep].T, c=colors[keep], s=0.5)
        ax.set_box_aspect(np.ptp(verts[keep], axis=0))
        plt.show()
        return
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),
                                  o3d.utility.Vector3iVector(faces))
    m.vertex_colors = o3d.utility.Vector3dVector(colors)
    m.compute_vertex_normals()
    o3d.visualization.draw_geometries([m], window_name="Uncertainty Map", mesh_show_back_face=True)
