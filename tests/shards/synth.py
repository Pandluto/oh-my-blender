"""Synthetic shard burst with ground truth. Neutral names, no real-footage data.

~36 polygon shards of three flat colours on a blue ground. They start as a touching, overlapping
cluster (same-colour neighbours merge into one region) and fly apart along ONE shared easing curve
s(t - tau_i); each shard brings its own direction, distance, spin and start offset. Some appear late,
some vanish early; the frame is a short-shutter average so fast shards blur.
"""
import math

import cv2
import numpy as np

W, H = 960, 540
BG = (239, 144, 0)          # BGR
COLORS = {"white": (255, 255, 255), "black": (0, 0, 0), "navy": (63, 21, 23)}
T_MOVE = 20.0               # frames the shared curve takes to go 0 -> 1


def master_curve(x):
    """Ease-out with a soft tail, 0 for x <= 0 and 1 for x >= T_MOVE. Shared by every shard."""
    u = np.clip(np.asarray(x, float) / T_MOVE, 0, 1)
    return 1 - (1 - u) ** 3.2


def _shape(rng, area):
    aspect = float(np.exp(rng.uniform(math.log(1.2), math.log(9.0)))) if area > 150 else float(rng.uniform(1.0, 2.5))
    wd = math.sqrt(area / (aspect * 0.55))
    ln = wd * aspect
    k = int(rng.integers(3, 6))
    ang = np.sort(rng.uniform(0, 2 * math.pi, k))
    ang = (np.arange(k) * 2 * math.pi / k) + rng.uniform(-0.35, 0.35, k)
    pts = np.stack([np.cos(ang) * ln / 2, np.sin(ang) * wd / 2], 1) * rng.uniform(0.8, 1.15, (k, 1))
    a = cv2.contourArea(pts.astype(np.float32))
    pts *= math.sqrt(area / max(a, 1e-3))
    return pts - pts.mean(0)


def make_scene(seed=7, n=36, frames=36, shutter=0.5, subframes=9):
    """Returns (images, truth). truth = dict(shards=[...], labels=[int16 HxW per frame], frames=int)."""
    rng = np.random.default_rng(seed)
    bands = [(30, 150, 8), (150, 800, 10), (800, 5000, 12), (5000, 20000, n - 30)]
    areas = np.concatenate([np.exp(rng.uniform(math.log(lo), math.log(hi), c)) for lo, hi, c in bands])
    rng.shuffle(areas)
    shards = []
    origin = np.array([260.0, 330.0])
    for i, area in enumerate(areas):
        colour = rng.choice(list(COLORS), p=[0.45, 0.40, 0.15])
        ang = math.radians(-25 + rng.normal(0, 30))
        dist = rng.uniform(150, 600)
        shards.append(dict(
            id=i + 1, colour=str(colour), area=float(area), poly=_shape(rng, float(area)),
            start=origin + rng.normal(0, 70, 2),
            d=np.array([math.cos(ang), math.sin(ang)]) * dist,
            spin=math.radians(rng.uniform(-150, 150)), tau=float(rng.uniform(0, 8)),
            t_on=0, t_off=10 ** 6))
    late = rng.choice(n, 6, replace=False)
    for i in late:
        shards[i]["t_on"] = int(rng.integers(4, 18))
    for i in rng.choice([j for j in range(n) if j not in late], 5, replace=False):
        shards[i]["t_off"] = int(rng.integers(22, 33))

    def pose(sh, t):
        s = float(master_curve(t - sh["tau"]))
        return sh["start"] + sh["d"] * s, sh["spin"] * s

    def draw(t, ids=False):
        img = np.empty((H, W, 3), np.uint8) if not ids else np.zeros((H, W), np.int16)
        if not ids:
            img[:] = BG
        for sh in shards:
            if not (sh["t_on"] <= round(t) <= sh["t_off"]):
                continue
            c, th = pose(sh, t)
            R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            pts = (sh["poly"] @ R.T + c) * 16
            cv2.fillPoly(img, [np.round(pts).astype(np.int32)], sh["id"] if ids else COLORS[sh["colour"]], lineType=cv2.LINE_AA if not ids else cv2.LINE_8, shift=4)
        return img

    images, labels = [], []
    for f in range(frames):
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(subframes):
            acc += draw(f + (k / (subframes - 1) - 0.5) * shutter if subframes > 1 else f)
        images.append(np.clip(acc / subframes + 0.5, 0, 255).astype(np.uint8))
        labels.append(draw(f, ids=True))
    return images, dict(shards=shards, labels=labels, frames=frames, pose=pose)


def truth_centroids(truth, f):
    """{id: (visible_area, cx, cy)} from the exact label image."""
    lab = truth["labels"][f]
    out = {}
    for i in np.unique(lab):
        if i == 0:
            continue
        ys, xs = np.nonzero(lab == i)
        out[int(i)] = (len(xs), float(xs.mean() + 0.5), float(ys.mean() + 0.5))
    return out
