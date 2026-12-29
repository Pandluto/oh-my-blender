"""Synthetic fragment burst for the whole-mass checks. Neutral names, no real-footage data.

Shards start as one tight pile and fly out along an easing curve. Modes:
  "shared"  every shard follows ONE master curve s(t - tau_i) (tau small, per shard);
  "random"  every shard has its own easing family, duration and start (no shared curve);
  "shared_clip"  shared curve, distances so large that most of the mass leaves the picture (heavy clipping);
  "graze"   shared curve, plus one large shard that leaves through the right edge and comes back in the middle of the burst.
A moving "text" (black and white bars on their own path and easing) is drawn on top; its exact mask is returned so the
caller can treat it as a separate layer. Everything is rendered on a canvas larger than the picture, so the true
unclipped mass is known too.
"""
import math

import cv2
import numpy as np

import synth

W, H = 960, 540
M = 420                       # margin of the big canvas on every side
FRAMES = 40
T_START = 8.0                 # frame at which the master curve starts
T_MOVE = 14.0                 # frames the master curve takes from 0 to 1
P_MASTER = 2.6


def master(x):
    """Shared easing: ease-out, 0 for x <= 0, 1 for x >= T_MOVE (x in frames after T_START)."""
    u = np.clip(np.asarray(x, float) / T_MOVE, 0, 1)
    return 1 - (1 - u) ** P_MASTER


def _random_curve(rng):
    fam = rng.choice(["out", "in", "s"])
    p = float(rng.uniform(1.3, 6.0)) if fam == "out" else float(rng.uniform(1.6, 3.5)) if fam == "in" else float(rng.uniform(2.0, 4.0))
    T = float(rng.uniform(5, 22))
    t0 = float(rng.uniform(0, 12))

    def fn(x):
        u = np.clip((np.asarray(x, float) - t0) / T, 0, 1)
        if fam == "out":
            return 1 - (1 - u) ** p
        if fam == "in":
            return u ** p
        return u ** p / (u ** p + (1 - u) ** p)
    return fn


def make(mode="shared", seed=11, n=30):
    rng = np.random.default_rng(seed)
    bands = [(60, 300, 8), (300, 2000, 10), (2000, 12000, n - 18)]
    areas = np.concatenate([np.exp(rng.uniform(math.log(lo), math.log(hi), c)) for lo, hi, c in bands])
    rng.shuffle(areas)
    origin = np.array([300.0, 330.0]) + M
    shards = []
    for i, a in enumerate(areas):
        ang = math.radians(-25 + rng.normal(0, 22))
        dist = rng.uniform(250, 1000) if mode == "shared_clip" else rng.uniform(200, 560)
        sh = dict(id=i + 1, colour=str(rng.choice(list(synth.COLORS), p=[0.45, 0.40, 0.15])), poly=synth._shape(rng, float(a)),
                  start=origin + rng.normal(0, 10, 2), d=np.array([math.cos(ang), math.sin(ang)]) * dist,
                  spin=math.radians(rng.uniform(-120, 120)), tau=float(rng.uniform(0, 3)), fn=None)
        if mode == "random":
            sh["fn"] = _random_curve(rng)
        shards.append(sh)
    graze = None
    if mode == "graze":
        graze = dict(id=n + 1, colour="white", poly=synth._shape(rng, 14000.0), spin=math.radians(40))
    text = [("black", (60, 90, 330, 150)), ("white", (80, 170, 250, 235)), ("black", (260, 175, 470, 240))]

    def progress(sh, t):
        if sh["fn"] is not None:
            return float(sh["fn"](t))
        return float(master(t - T_START - sh["tau"]))

    def text_off(t):
        u = float(np.clip(t / 30.0, 0, 1))
        e = 1 - (1 - u) ** 2                       # the text has its own, different, ease
        return np.array([260.0 * (1 - e) - 60.0, -180.0 * (1 - e) + 60.0])

    def graze_pos(t):
        if t < 12 or t > 26:
            return None
        u = (t - 12) / 14.0
        x = 560 + 620 * math.sin(math.pi * u)          # leaves through the right edge around t = 17..21 and returns
        return np.array([x, 180.0 + 20 * u]) + M

    def draw(t, big=True, parts=("shards", "text", "graze"), ids=False):
        img = np.zeros((H + 2 * M, W + 2 * M), np.int16) if ids else np.full((H + 2 * M, W + 2 * M, 3), synth.BG, np.uint8)

        def poly(pts, col):
            cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], col, lineType=cv2.LINE_8 if ids else cv2.LINE_AA, shift=4)
        if "shards" in parts:
            for sh in shards:
                s = progress(sh, t)
                th = sh["spin"] * s
                R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                poly(sh["poly"] @ R.T + sh["start"] + sh["d"] * s, sh["id"] if ids else synth.COLORS[sh["colour"]])
        if "graze" in parts and graze is not None:
            g = graze_pos(t)
            if g is not None:
                th = graze["spin"] * t / 10.0
                R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                poly(graze["poly"] @ R.T + g, 900 if ids else synth.COLORS["white"])
        if "text" in parts:
            o = text_off(t) + M
            for k, (c, (x0, y0, x1, y1)) in enumerate(text):
                cv2.rectangle(img, (int(x0 + o[0]), int(y0 + o[1])), (int(x1 + o[0]), int(y1 + o[1])), 1000 + k if ids else synth.COLORS[c], -1)
        return img

    imgs, text_masks, shard_masks, graze_contact = [], [], [], []
    for f in range(FRAMES):
        full = draw(f)
        imgs.append(full[M:M + H, M:M + W].copy())
        tl = draw(f, parts=("text",), ids=True)
        text_masks.append(tl[M:M + H, M:M + W] > 0)
        sl = draw(f, parts=("shards", "graze"), ids=True)
        shard_masks.append(sl)                                   # full canvas
        gl = sl[M:M + H, M:M + W] == 900
        graze_contact.append(int(gl[0].sum() + gl[-1].sum() + gl[:, 0].sum() + gl[:, -1].sum()))
    return dict(images=imgs, text_masks=text_masks, shard_full=shard_masks, graze_contact=graze_contact, shards=shards,
                progress=progress, mode=mode)


def truth_tracks(sc):
    """Exact per-shard tracks in picture coordinates (a perfect tracker): one obs per frame while the centre is inside the picture."""
    out = []
    for sh in sc["shards"]:
        obs = []
        for f in range(FRAMES):
            s = sc["progress"](sh, f)
            c = sh["start"] + sh["d"] * s - M
            if 0 <= c[0] < W and 0 <= c[1] < H:
                obs.append({"f": f, "cx": float(c[0]), "cy": float(c[1]), "src": "measured"})
        out.append({"id": sh["id"], "class": sh["colour"], "obs": obs})
    return out
