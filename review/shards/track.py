"""Link per-frame blobs into tracks: motion prediction, gated Hungarian matching, local registration."""
import math

import cv2
import numpy as np

DEFAULT_TRACK = {
    "max_gap": 4,          # frames a track may go unseen (occluded, merged) before it is closed
    "base_sigma": 4.0,     # px, position noise floor
    "vel_sigma": 0.30,     # fraction of speed added to the position noise (prediction error grows with speed)
    "size_sigma": 0.18,    # fraction of sqrt(area) added to the position noise
    "area_sigma": 0.55,    # tolerated |ln area ratio|
    "gate": 3.2,           # reject pairs farther than gate * sigma from the prediction
    "unmatched": 11.0,     # assignment cost above which a pair is not worth taking
    "knn_vel": 5,          # new tracks borrow their velocity from this many nearest moving tracks
    "ecc_min_area": 300,
    "stitch_gap": 12,
    "stitch_sigma": 18.0,
}


def hungarian(cost):
    """Minimum-cost assignment on a rectangular matrix (Kuhn-Munkres with potentials). Returns [(row, col)]."""
    cost = np.asarray(cost, np.float64)
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    transposed = n > m
    if transposed:
        cost = cost.T
        n, m = m, n
    u = np.zeros(n + 1); v = np.zeros(m + 1)
    p = np.zeros(m + 1, np.int64); way = np.zeros(m + 1, np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]
            way[1:][upd] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = [(int(p[j] - 1), j - 1) for j in range(1, m + 1) if p[j] != 0]
    return [(c, r) for r, c in pairs] if transposed else pairs


def _wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _canvas(blob, R, f):
    img = np.zeros((R, R), np.float32)
    lx, ly = blob.cx - blob.x, blob.cy - blob.y
    ox, oy = int(round(R / 2 - lx)), int(round(R / 2 - ly))
    h, w = blob.mask.shape
    x0, y0 = max(ox, 0), max(oy, 0)
    x1, y1 = min(ox + w, R), min(oy + h, R)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = blob.mask[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return img


def _sim(theta, s, R):
    c = R / 2.0
    ct, st = math.cos(theta) * s, math.sin(theta) * s
    return np.array([[ct, -st, c - ct * c + st * c], [st, ct, c - st * c - ct * c]], np.float32)


def _iou(a, b):
    ia = a > 0.5; ib = b > 0.5
    u = np.logical_or(ia, ib).sum()
    return float(np.logical_and(ia, ib).sum() / u) if u else 0.0


def register(A, B, pred_dtheta=0.0, ecc_min_area=300):
    """Similarity from blob A (previous frame) to blob B (this frame), about the centroids.

    Returns dict(dtheta, scale, dx, dy, iou, rot_ok). dx,dy is the extra shift on top of the centroid
    difference (non-zero when the visible shape changed). iou is the overlap after the alignment.
    """
    s0 = math.sqrt(B.area / max(A.area, 1))
    reach = lambda b: math.hypot(max(b.cx - b.x, b.x + b.w - b.cx), max(b.cy - b.y, b.y + b.h - b.cy))
    half = max(reach(A) * s0, reach(B)) + 3
    f = max(1, int(math.ceil(2 * half / 160)))
    R = int(math.ceil(2 * half / f))
    # canvases are built at full resolution when f == 1, otherwise via an area-averaged downscale
    if f == 1:
        a_img, b_img = _canvas(A, R, 1), _canvas(B, R, 1)
    else:
        Rf = R * f
        a_img = cv2.resize(_canvas(A, Rf, f), (R, R), interpolation=cv2.INTER_AREA)
        b_img = cv2.resize(_canvas(B, Rf, f), (R, R), interpolation=cv2.INTER_AREA)
    round_shape = A.elong < 1.25 or B.elong < 1.25
    base = _wrap_pi(B.theta - A.theta) if not round_shape else 0.0
    cands = [pred_dtheta if round_shape else base + k * math.pi for k in (-1, 0, 1)]
    if not round_shape:
        cands = [c for c in cands if abs(c) <= math.pi + 1e-6]
    best = (-1.0, 0.0, None)
    # a principal axis only fixes the angle modulo pi, so keep every in-range candidate and compare overlap
    for th in cands:
        warped = cv2.warpAffine(a_img, _sim(th, s0, R), (R, R), flags=cv2.INTER_LINEAR)
        score = _iou(warped, b_img) - 0.02 * abs(_wrap_pi(th - pred_dtheta))
        if score > best[0]:
            best = (score, th, warped)
    _, th, warped = best
    iou = _iou(warped, b_img)
    dx = dy = 0.0
    if min(A.area, B.area) >= ecc_min_area and iou < 0.985:
        try:
            tpl = cv2.GaussianBlur(b_img, (0, 0), 1.2)
            inp = cv2.GaussianBlur(warped, (0, 0), 1.2)
            W = np.eye(2, 3, dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
            cc, W = cv2.findTransformECC(tpl, inp, W, cv2.MOTION_EUCLIDEAN, crit, None, 5)
            re = cv2.warpAffine(warped, W, (R, R), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            iou2 = _iou(re, b_img)
            if iou2 > iou + 0.005:
                Wi = cv2.invertAffineTransform(W)
                th = th + math.atan2(Wi[1, 0], Wi[0, 0])
                dx, dy = float(Wi[0, 2] * f), float(Wi[1, 2] * f)
                iou = iou2
        except cv2.error:
            pass
    return {"dtheta": _wrap_pi(th), "scale": s0, "dx": dx, "dy": dy, "iou": iou, "rot_ok": not round_shape}


class Track:
    __slots__ = ("id", "cls", "obs", "closed", "vel_hint", "fwd")

    def __init__(self, tid, cls):
        self.id, self.cls, self.obs, self.closed, self.vel_hint, self.fwd = tid, cls, [], False, None, None

    @property
    def last(self):
        return self.obs[-1]

    def velocity(self):
        """px per frame (true time, either pass direction) from the last two measured observations."""
        m = [o for o in self.obs if o["src"] == "measured"]
        if len(m) >= 2:
            a, b = m[-2], m[-1]
            g = b["f"] - a["f"]
            return np.array([(b["cx"] - a["cx"]) / g, (b["cy"] - a["cy"]) / g])
        return np.zeros(2) if self.vel_hint is None else self.vel_hint


def _predicted_hint(t, pos, g, dth=None):
    """Move the track's last measured mask to its predicted place: shift to `pos`, spin by rate * g (or `dth`)."""
    from .segment import Hint
    b = t.last["_blob"]
    if b is None:
        return None
    th = dth if dth is not None else (t.last.get("dtheta", 0.0) * g if t.last.get("rot_ok") else 0.0)
    lx, ly = b.cx - b.x, b.cy - b.y
    c, s = math.cos(th), math.sin(th)
    corners = np.array([[0, 0], [b.w, 0], [0, b.h], [b.w, b.h]], float) - [lx, ly]
    rc = corners @ np.array([[c, s], [-s, c]])
    x0, y0 = int(np.floor(rc.min(0)[0])) - 1, int(np.floor(rc.min(0)[1])) - 1
    wd, ht = int(rc.max(0)[0]) - x0 + 2, int(rc.max(0)[1]) - y0 + 2
    M = np.array([[c, -s, 0], [s, c, 0]], np.float32)
    M[:, 2] = -M[:, :2] @ np.array([lx, ly], np.float32) - np.array([x0, y0], np.float32)
    m = cv2.warpAffine(b.mask, M, (wd, ht), flags=cv2.INTER_NEAREST)
    return Hint(t.cls, m, int(round(pos[0] + x0)), int(round(pos[1] + y0)), t.id)


def flow_motion(flow, blob, max_pts=700):
    """Rigid-ish motion of a blob from a dense flow field (crop coordinates).

    Fits  d = t + A p  over (a sample of) the blob's pixels with one trimming pass. Returns (dx, dy, dtheta) where
    (dx, dy) is the move of the centroid and dtheta the spin from the antisymmetric part of A (clamped).
    """
    ys, xs = np.nonzero(blob.mask)
    if len(xs) == 0:
        return None
    if len(xs) > max_pts:
        sel = np.linspace(0, len(xs) - 1, max_pts).astype(int)
        ys, xs = ys[sel], xs[sel]
    X = xs + blob.x
    Y = ys + blob.y
    H, W = flow.shape[:2]
    d = flow[np.clip(Y, 0, H - 1), np.clip(X, 0, W - 1)]
    p = np.stack([X - blob.cx, Y - blob.cy], 1)
    design = np.hstack([np.ones((len(p), 1)), p])
    keep = np.ones(len(p), bool)
    for _ in range(2):
        coef, *_r = np.linalg.lstsq(design[keep], d[keep], rcond=None)      # (3, 2): rows t, A^T
        res = np.hypot(*(d - design @ coef).T)
        lim = max(1.5, 2.5 * float(np.median(res)))
        keep = res <= lim
        if keep.sum() < 8:
            break
    t = coef[0]
    A = coef[1:].T
    dth = float((A[1, 0] - A[0, 1]) / 2)
    return float(t[0]), float(t[1]), max(-1.0, min(1.0, dth))


def _cover(cls_map, blob, dx, dy, cls, max_pts=1200):
    """Share of the blob's pixels that land on its own colour when the blob is moved by (dx, dy)."""
    ys, xs = np.nonzero(blob.mask)
    if len(xs) > max_pts:
        sel = np.linspace(0, len(xs) - 1, max_pts).astype(int)
        ys, xs = ys[sel], xs[sel]
    X = np.round(xs + blob.x + dx).astype(int)
    Y = np.round(ys + blob.y + dy).astype(int)
    H, W = cls_map.shape
    inside = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
    if not inside.any():
        return 0.0
    return float((cls_map[Y[inside], X[inside]] == cls).sum()) / len(xs)


def _predict(active, fid, c):
    preds = []
    movers = [(np.array([t.last["cx"], t.last["cy"]]), t.velocity()) for t in active
              if len([o for o in t.obs if o["src"] == "measured"]) >= 2]
    for t in active:
        g = fid - t.last["f"]
        v = t.velocity()
        if len(t.obs) == 1 and movers:
            p0 = np.array([t.last["cx"], t.last["cy"]])
            d = np.array([np.hypot(*(m[0] - p0)) for m in movers])
            near = np.argsort(d)[:c["knn_vel"]]
            v = np.mean([movers[i][1] for i in near], axis=0)
            t.vel_hint = v
        decay = 0.92 ** max(abs(g) - 1, 0)
        preds.append((np.array([t.last["cx"], t.last["cy"]]) + v * g * decay, v))
    return preds


def _run(order, tracks, active, seg_fn, size, c, out_blobs, progress, first_is_seeded, flow_fn=None, cls_fn=None):
    W, H = size
    for k, fid in enumerate(order):
        if k == 0 and first_is_seeded:
            continue
        for t in active:
            if abs(fid - t.last["f"]) > c["max_gap"] + 1:
                t.closed = True
        active = [t for t in active if not t.closed]
        preds = _predict(active, fid, c)
        dths = [None] * len(active)
        cls_map = cls_fn(fid) if cls_fn is not None else None
        for i, t in enumerate(active):
            b0 = t.last.get("_blob")
            if b0 is None:
                continue
            pos0, v0 = preds[i]
            g = fid - t.last["f"]
            cands = [("vel", pos0, v0, None)]
            if flow_fn is not None:
                fl = flow_fn(t.last["f"], fid)
                mo = flow_motion(fl, b0) if fl is not None else None
                if mo is not None:
                    cands.append(("flow", np.array([b0.cx + mo[0], b0.cy + mo[1]]), np.array([mo[0], mo[1]]) / g, mo[2]))
            if cls_map is not None and len(cands) > 0:
                cands.append(("still", np.array([b0.cx, b0.cy]), np.zeros(2), None))
                best, bs = 0, -1.0
                for ci, (_, p, _v, _d) in enumerate(cands):
                    sc = _cover(cls_map, b0, p[0] - b0.cx, p[1] - b0.cy, t.cls)
                    if sc > bs + 0.02:
                        best, bs = ci, sc
                _, p, v, dth = cands[best]
                preds[i] = (p, v)
                dths[i] = dth
            elif len(cands) > 1:
                preds[i] = (cands[1][1], cands[1][2])
                dths[i] = cands[1][3]
        hints = []
        for t, (pos, v), dth in zip(active, preds, dths):
            if t.last["src"] == "measured" or t.last.get("_blob") is not None:
                h = _predicted_hint(t, pos, fid - t.last["f"], dth)
                if h is not None and h.mask.sum() >= 40:
                    hints.append(h)
        blobs, labels = seg_fn(fid, hints)
        out_blobs[fid] = (blobs, labels)
        matched = {}
        if active and blobs:
            cost = np.full((len(active), len(blobs)), 1e6)
            for i, t in enumerate(active):
                pos, v = preds[i]
                gap = abs(fid - t.last["f"])
                sp = float(np.hypot(*v))
                sig = c["base_sigma"] + c["vel_sigma"] * sp * gap + c["size_sigma"] * math.sqrt(t.last["area"])
                for j, b in enumerate(blobs):
                    if b.cls != t.cls:
                        continue
                    if b.hint == t.id:
                        cost[i, j] = 0.5
                        continue
                    d = math.hypot(b.cx - pos[0], b.cy - pos[1])
                    if d > c["gate"] * sig + math.sqrt(max(b.area, t.last["area"])) * 0.5:
                        continue
                    la = math.log(max(b.area, 1) / max(t.last["area"], 1))
                    cost[i, j] = (d / sig) ** 2 + (la / c["area_sigma"]) ** 2 + 0.6 * abs(math.log(b.elong / t.last.get("elong", b.elong)))
            for i, j in hungarian(cost):
                if cost[i, j] <= c["unmatched"]:
                    matched[i] = j
        used = set(matched.values())
        for i, t in enumerate(active):
            if i not in matched:
                continue
            b = blobs[matched[i]]
            prev = t.last
            g = fid - prev["f"]
            if prev["src"] == "measured":
                reg = register(prev["_blob"], b, prev.get("dtheta", 0.0) * g, c["ecc_min_area"])
            else:
                reg = {"dtheta": 0.0, "scale": 1.0, "dx": 0.0, "dy": 0.0, "iou": 0.0, "rot_ok": False}
            t.obs.append(dict(f=fid, bi=matched[i], cx=b.cx, cy=b.cy, theta=prev["theta"] + reg["dtheta"],
                              scale=prev["scale"] * reg["scale"], area=b.area, iou=reg["iou"], src="measured", elong=b.elong,
                              dtheta=reg["dtheta"] / g if reg["rot_ok"] else prev.get("dtheta", 0.0) * 0.5,
                              _blob=b, rot_ok=reg["rot_ok"], border=b.border))
        for i, t in enumerate(active):
            if i in matched:
                continue
            pos, v = preds[i]
            t.obs.append(dict(f=fid, bi=None, cx=float(pos[0]), cy=float(pos[1]), theta=t.last["theta"], scale=t.last["scale"],
                              area=t.last["area"], iou=0.0, src="coast", elong=t.last.get("elong", 1.0), dtheta=0.0,
                              _blob=t.last["_blob"], rot_ok=False, border=False))
        for j, b in enumerate(blobs):
            if j in used:
                continue
            t = Track(len(tracks), b.cls)
            t.obs.append(dict(f=fid, bi=j, cx=b.cx, cy=b.cy, theta=b.theta, scale=1.0, area=b.area, iou=0.0, src="measured",
                              elong=b.elong, dtheta=0.0, _blob=b, rot_ok=False, border=b.border))
            tracks.append(t)
            active.append(t)
        for t in active:
            o = t.last
            if o["src"] == "coast" and not (-80 < o["cx"] < W + 80 and -80 < o["cy"] < H + 80):
                t.closed = True
        if progress:
            progress(fid)
    return active


def track_clip(seg_fn, frame_ids, size, cfg=None, anchor=None, progress=None, flow_fn=None, cls_fn=None):
    """seg_fn(frame, hints) -> (blobs, labels). Frames are visited outward from `anchor` (the best-separated
    frame): forward to the end, then backward to the start, so pieces that merge in time were first seen apart.

    Returns (tracks, per_frame) with per_frame = {frame: (blobs, labels)}. Every observation is a dict
    (f, bi, cx, cy, theta, scale, area, iou, src, ...); bi indexes that frame's blobs (None when coasting).
    """
    c = dict(DEFAULT_TRACK, **(cfg or {}))
    ids = list(frame_ids)
    a = ids.index(anchor) if anchor is not None else 0
    tracks, out_blobs = [], {}
    fwd = ids[a:]
    active = _run(fwd, tracks, [], seg_fn, size, c, out_blobs, progress, False, flow_fn, cls_fn)
    back = ids[:a + 1][::-1]
    if len(back) > 1:
        seeded = []
        for t in tracks:
            m = [o for o in t.obs if o["f"] == ids[a]]
            if m:
                t.fwd, t.obs, t.closed = t.obs, [m[0]], False
                seeded.append(t)
        _run(back, tracks, seeded, seg_fn, size, c, out_blobs, progress, True, flow_fn, cls_fn)
        for t in tracks:
            if t.fwd is not None:
                t.obs = t.obs[::-1][:-1] + t.fwd
                t.fwd = None
            else:
                t.obs = t.obs[::-1]
    for t in tracks:
        t.obs.sort(key=lambda o: o["f"])
        while t.obs and t.obs[-1]["src"] == "coast":
            t.obs.pop()
        while t.obs and t.obs[0]["src"] == "coast":
            t.obs.pop(0)
    tracks = [t for t in tracks if t.obs]
    return tracks, out_blobs


def stitch(tracks, cfg=None):
    """Join a track that ended to one that began later when the second continues the first's motion."""
    c = dict(DEFAULT_TRACK, **(cfg or {}))

    def meas(t):
        return [o for o in t.obs if o["src"] == "measured"]

    ends = [t for t in tracks if len(meas(t)) >= 2]
    cand = []
    for a in ends:
        ma = meas(a)
        for b in tracks:
            if b is a or b.cls != a.cls:
                continue
            mb = meas(b)
            gap = mb[0]["f"] - ma[-1]["f"]
            if gap < 2 or gap > c["stitch_gap"]:
                continue
            pa = np.array([ma[-1]["cx"], ma[-1]["cy"]]); pb = np.array([mb[0]["cx"], mb[0]["cy"]])
            va = np.array([ma[-1]["cx"] - ma[-2]["cx"], ma[-1]["cy"] - ma[-2]["cy"]]) / max(ma[-1]["f"] - ma[-2]["f"], 1)
            vb = np.zeros(2) if len(mb) < 2 else np.array([mb[1]["cx"] - mb[0]["cx"], mb[1]["cy"] - mb[0]["cy"]]) / max(mb[1]["f"] - mb[0]["f"], 1)
            fwd = np.hypot(*(pa + va * gap - pb))
            back = np.hypot(*(pb - vb * gap - pa))
            sig = c["stitch_sigma"] + 0.3 * math.hypot(*va) * gap
            la = abs(math.log(max(mb[0]["area"], 1) / max(ma[-1]["area"], 1)))
            cost = (min(fwd, back) / sig) ** 2 + (la / 0.8) ** 2
            if cost < 6.0:
                cand.append((cost, a.id, b.id))
    cand.sort()
    by_id = {t.id: t for t in tracks}
    nxt, prv = {}, {}
    for cost, ia, ib in cand:
        if ia in nxt or ib in prv:
            continue
        # no cycles
        x = ia
        while x in prv:
            x = prv[x]
        if x == ib:
            continue
        nxt[ia] = ib; prv[ib] = ia
    merged = []
    for t in tracks:
        if t.id in prv:
            continue
        chain = [t]
        while chain[-1].id in nxt:
            chain.append(by_id[nxt[chain[-1].id]])
        if len(chain) > 1:
            for a, b in zip(chain, chain[1:]):
                ma, mb = [o for o in a.obs if o["src"] == "measured"][-1], [o for o in b.obs if o["src"] == "measured"][0]
                # carry the pose across the gap: keep b's own theta/scale relative history aligned to a's end
                dth, ds = ma["theta"] - mb["theta"], ma["scale"] / max(mb["scale"], 1e-6)
                for o in b.obs:
                    o["theta"] += dth
                    o["scale"] *= ds
            t.obs = [o for x in chain for o in x.obs]
            t.obs.sort(key=lambda o: o["f"])
        merged.append(t)
    for k, t in enumerate(merged):
        t.id = k
    return merged
