"""Pack xyz in [-2, 2] and a unit normal into three little-endian uint32s per vertex.

The first two words store 21 bits per coordinate. The third carries two signed
16-bit octahedral normal coordinates. Zero normals fall back to (0, -1, 0).
"""
from __future__ import annotations

import numpy as np

_CHUNK = 65536
_POS_MAX_Q = 2097151.0
_POS_ENC_SCALE = _POS_MAX_Q / 4.0
_POS_DEC_SCALE = np.float32(4.0) / np.float32(2097151.0)
_POS_DEC_BIAS = np.float32(2.0)
_OCT_DEC_SCALE = np.float32(1.0) / np.float32(32767.0)

_U21 = np.uint32(0x1FFFFF)
_U11 = np.uint32(0x7FF)
_U10 = np.uint32(0x3FF)
_U16 = np.uint32(0xFFFF)
_U16_SHIFT = np.uint32(16)
_U21_SHIFT = np.uint32(21)
_U11_SHIFT = np.uint32(11)
_U10_SHIFT = np.uint32(10)


def _decode_oct_f32(ix: np.ndarray, iy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fx = np.maximum(ix.astype(np.float32) * _OCT_DEC_SCALE, np.float32(-1.0))
    fy = np.maximum(iy.astype(np.float32) * _OCT_DEC_SCALE, np.float32(-1.0))
    nz = np.float32(1.0) - np.abs(fx) - np.abs(fy)
    t = np.where(nz < np.float32(0.0), -nz, np.float32(0.0))
    nx = np.where(fx >= np.float32(0.0), fx - t, fx + t)
    ny = np.where(fy >= np.float32(0.0), fy - t, fy + t)
    inv_len = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz)
    return nx * inv_len, ny * inv_len, nz * inv_len


def pack(v: np.ndarray) -> np.ndarray:
    """Encode `[..., 6]` float `(x, y, z, nx, ny, nz)` vertices into `[..., 3]` `<u4` words."""
    v_arr = np.asarray(v, dtype=np.float32)
    if v_arr.ndim < 1 or v_arr.shape[-1] != 6:
        raise ValueError("Expected shape [..., 6]")

    out_shape = v_arr.shape[:-1] + (3,)
    if v_arr.size == 0:
        return np.empty(out_shape, dtype="<u4", order="C")

    v_flat = v_arr.reshape(-1, 6)
    n_verts = v_flat.shape[0]
    out = np.empty((n_verts, 3), dtype="<u4", order="C")

    for s in range(0, n_verts, _CHUNK):
        e = min(s + _CHUNK, n_verts)
        c = v_flat[s:e]

        xyz = c[:, :3].astype(np.float64)
        if not np.isfinite(c).all() or np.max(np.abs(xyz)) > 2:
            raise ValueError("Non-finite vertex or position outside [-2, 2]")
        q = np.rint((xyz + 2.0) * _POS_ENC_SCALE).astype(np.uint32)
        qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
        out[s:e, 0] = qx | ((qy & _U11) << _U21_SHIFT)
        out[s:e, 1] = (qy >> _U11_SHIFT) | (qz << _U10_SHIFT)

        n = c[:, 3:6].astype(np.float64)
        len2 = n[:, 0] * n[:, 0] + n[:, 1] * n[:, 1] + n[:, 2] * n[:, 2]
        valid = np.isfinite(len2) & (len2 > 0.0)
        inv_len = 1.0 / np.sqrt(np.where(valid, len2, 1.0))
        nx = np.where(valid, n[:, 0] * inv_len, 0.0)
        ny = np.where(valid, n[:, 1] * inv_len, -1.0)
        nz = np.where(valid, n[:, 2] * inv_len, 0.0)

        l1 = np.abs(nx) + np.abs(ny) + np.abs(nz)
        px, py = nx / l1, ny / l1
        neg_z = nz < 0.0
        sx = np.where(px >= 0.0, 1.0, -1.0)
        sy = np.where(py >= 0.0, 1.0, -1.0)
        fx = np.where(neg_z, (1.0 - np.abs(py)) * sx, px)
        fy = np.where(neg_z, (1.0 - np.abs(px)) * sy, py)

        best_x = np.clip(np.rint(fx * 32767.0), -32767.0, 32767.0).astype(np.int32)
        best_y = np.clip(np.rint(fy * 32767.0), -32767.0, 32767.0).astype(np.int32)
        ix16 = best_x.astype(np.int16).view(np.uint16).astype(np.uint32)
        iy16 = best_y.astype(np.int16).view(np.uint16).astype(np.uint32)
        out[s:e, 2] = ix16 | (iy16 << _U16_SHIFT)

    return out.reshape(out_shape)


def unpack(p: np.ndarray) -> np.ndarray:
    """Decode `[..., 3]` uint32 words back into `[..., 6]` float32 `(x, y, z, nx, ny, nz)`."""
    p_arr = np.asarray(p, dtype=np.uint32)
    if p_arr.ndim < 1 or p_arr.shape[-1] != 3:
        raise ValueError("Expected shape [..., 3]")

    out_shape = p_arr.shape[:-1] + (6,)
    if p_arr.size == 0:
        return np.empty(out_shape, dtype=np.float32, order="C")

    p_flat = p_arr.reshape(-1, 3)
    n_verts = p_flat.shape[0]
    out = np.empty((n_verts, 6), dtype=np.float32, order="C")

    for s in range(0, n_verts, _CHUNK):
        e = min(s + _CHUNK, n_verts)
        c = p_flat[s:e]
        u0, u1, u2 = c[:, 0], c[:, 1], c[:, 2]

        qx = u0 & _U21
        qy = (u0 >> _U21_SHIFT) | ((u1 & _U10) << _U11_SHIFT)
        qz = (u1 >> _U10_SHIFT) & _U21
        out[s:e, 0] = qx.astype(np.float32) * _POS_DEC_SCALE - _POS_DEC_BIAS
        out[s:e, 1] = qy.astype(np.float32) * _POS_DEC_SCALE - _POS_DEC_BIAS
        out[s:e, 2] = qz.astype(np.float32) * _POS_DEC_SCALE - _POS_DEC_BIAS

        ix = (u2 & _U16).astype(np.uint16).view(np.int16)
        iy = (u2 >> _U16_SHIFT).astype(np.uint16).view(np.int16)
        nx, ny, nz = _decode_oct_f32(ix, iy)
        out[s:e, 3] = nx
        out[s:e, 4] = ny
        out[s:e, 5] = nz

    return out.reshape(out_shape)
