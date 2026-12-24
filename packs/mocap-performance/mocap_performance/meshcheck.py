"""Review local motion spikes and dual-reference edge stretch in fixed-topology meshes."""
from __future__ import annotations

from numbers import Integral
import numpy as np


def scan(
    xyz,
    materials,
    triangles,
    *,
    rest_xyz=None,
    jump_m: float = 0.002,
    stretch_ratio: float = 1.5,
    top_k: int = 10,
) -> list[dict]:
    """Return the strongest material-local risks with zero-based frames and vertices.

    Parameters
    ----------
    xyz : [F, V, 3]
        Vertex positions in metres at uniform time steps.
    materials : [V]
        One integer material ID per vertex.
    triangles : [T, 3]
        Integer triangle vertex index array.
    rest_xyz : [V, 3] or None
        Optional rest-pose positions in metres. When supplied, edges are checked
        against BOTH the clip-median length (`risk="stretch"`, catching transient
        spikes) and the rest length (`risk="rest_stretch"`, catching persistent
        deformation already present across the clip).
    """
    xyz_arr, mat, tri = map(np.asarray, (xyz, materials, triangles))
    if xyz_arr.ndim != 3 or xyz_arr.shape[2] != 3 or not all(xyz_arr.shape):
        raise ValueError("xyz must have shape [frames, vertices, 3] and be nonempty")
    frames, vertices, _ = xyz_arr.shape
    if xyz_arr.dtype.kind not in "fiu":
        raise ValueError("xyz must be real numeric positions")
    if mat.shape != (vertices,) or mat.dtype.kind not in "iu":
        raise ValueError("materials must contain one integer ID per vertex")
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in "iu":
        raise ValueError("triangles must be an integer [faces, 3] array")
    if np.any(tri < 0) or np.any(tri >= vertices):
        raise ValueError("triangle vertex index out of bounds")
    if not (
        np.isfinite(jump_m)
        and jump_m > 0
        and np.isfinite(stretch_ratio)
        and stretch_ratio > 1
    ):
        raise ValueError("jump_m must be positive and stretch_ratio greater than one")
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not all(np.isfinite(frame).all() for frame in xyz_arr):
        raise ValueError("xyz contains non-finite positions")

    rest_arr = None
    if rest_xyz is not None:
        rest_arr = np.asarray(rest_xyz, dtype=np.float64)
        if rest_arr.shape != (vertices, 3) or not np.isfinite(rest_arr).all():
            raise ValueError("rest_xyz must be finite with shape [vertices, 3]")

    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.intp)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    if not len(edges):
        return []
    a, b = edges.T
    if np.any(a == b):
        raise ValueError("triangle has repeated indices")

    degree = np.bincount(edges.ravel(), minlength=vertices)
    groups = []
    for label in np.unique(mat[degree > 0]):
        mask = mat == label
        groups.append(
            (
                int(label),
                np.flatnonzero(mask & (degree > 0)),
                np.flatnonzero(mask[a] | mask[b]),
            )
        )

    def edge_lengths(points_frame: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_frame, dtype=np.float64)
        return np.linalg.norm(pts[a] - pts[b], axis=1)

    samples = np.linspace(0, frames - 1, min(frames, 9), dtype=int)
    clip_ref = np.maximum(np.median([edge_lengths(xyz_arr[t]) for t in samples], axis=0), 0.00048)
    rest_ref = np.maximum(edge_lengths(rest_arr), 0.00048) if rest_arr is not None else None

    results: list[dict] = []
    for t in range(frames):
        jump = np.zeros(vertices, dtype=np.float64)
        if 0 < t < frames - 1:
            prev, cur, nxt = xyz_arr[t - 1 : t + 2].astype(np.float64, copy=False)
            delta = (nxt - cur) - (cur - prev)
            neighbours = np.column_stack(
                [
                    np.bincount(a, delta[b, c], minlength=vertices)
                    + np.bincount(b, delta[a, c], minlength=vertices)
                    for c in range(3)
                ]
            )
            jump = np.linalg.norm(delta - neighbours / np.maximum(degree[:, None], 1), axis=1)

        cur_len = edge_lengths(xyz_arr[t])
        stretch = cur_len / clip_ref
        rest_stretch = (cur_len / rest_ref) if rest_ref is not None else None

        for label, vi, ei in groups:
            v = vi[int(np.argmax(jump[vi]))]
            if jump[v] > jump_m:
                results.append(
                    dict(
                        material=label,
                        frame=t,
                        vertex=int(v),
                        risk="jump",
                        value=float(jump[v]),
                        unit="m",
                        threshold=float(jump_m),
                        score=float(jump[v] / jump_m),
                    )
                )
            for risk_name, ratios in (("stretch", stretch), ("rest_stretch", rest_stretch)):
                if ratios is None:
                    continue
                e = ei[int(np.argmax(ratios[ei]))]
                if ratios[e] > stretch_ratio:
                    i, j = edges[e]
                    if mat[i] != label or (mat[j] == label and jump[j] > jump[i]):
                        i, j = j, i
                    results.append(
                        dict(
                            material=label,
                            frame=t,
                            vertex=int(i),
                            other_vertex=int(j),
                            risk=risk_name,
                            value=float(ratios[e]),
                            unit="ratio",
                            threshold=float(stretch_ratio),
                            score=float(ratios[e] / stretch_ratio),
                        )
                    )
    return sorted(results, key=lambda event: -event["score"])[: int(top_k)]
