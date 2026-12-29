"""Whole-mass motion of a fragment burst: measure the mass as one body, fit the transition curve.

While the fragments of a burst are still one merged mass nothing separates them in a single frame, so they are not
followed one by one. Per frame the fragment layer is measured as a whole:

  * area, centre, principal direction, elongation, convex-hull area;
  * spread along a fixed axis as quantiles of the pixel projection (10-90 and 25-75 percent width; far less
    sensitive to stray pixels than a standard deviation);
  * dense optical flow fitted inside the mask: translation, scale rate and rotation rate (a cross-check for the
    quantile spread, not a replacement);
  * border contact. A frame whose mask touches the picture edge is flagged `clipped`: the mass is cut off there and
    its spread is under-estimated. Clipped frames are never used in the fit and never filled in; a run of them in
    the middle of the burst sets `interrupted`.

The transition curve is the spread (or any other measure) over time, normalised to 0..1 progress. Several easing
families are fitted; the one with the lowest BIC wins, and how closely the points follow the line is reported as a
number, because a curve that merely exists says nothing about whether the points sit on it.
"""
import math

import cv2
import numpy as np

DEFAULT_GROUP_MOTION = {
    "quantiles": (10, 50, 90),
    "clip_px": 25,            # mask pixels on the picture edge (counted sides) that mark a frame as clipped
    "clip_sides": ("top", "right", "bottom"),
    "min_area": 400,          # a layer thinner than this is not measured in that frame
    "hull_max_pts": 4000,
    "flow_scale": 0.5,
    "flow_erode": 3,
}


# ------------------------------------------------------------------ per-frame measurement
def layer_masks(idx, names, exclude=None, layers=None):
    """Boolean masks per layer from a class-index map (Segmenter.classify). `names` = palette names by class index.

    `exclude` is a boolean mask of pixels that do not belong to the fragments (text, a person, letterbox).
    `layers` maps a layer name to a list of palette names; the default is every palette colour that is a shard
    plus "all" (their union).
    """
    layers = layers or {n: [n] for n in names}
    out = {}
    for lname, members in layers.items():
        m = np.zeros(idx.shape, bool)
        for n in members:
            if n in names:
                m |= idx == names.index(n)
        if exclude is not None:
            m &= ~exclude
        out[lname] = m
    return out


def border_contact(mask, sides):
    """Mask pixels in the outermost row/column of each named side."""
    c = {}
    if "top" in sides:
        c["top"] = int(mask[0].sum())
    if "bottom" in sides:
        c["bottom"] = int(mask[-1].sum())
    if "left" in sides:
        c["left"] = int(mask[:, 0].sum())
    if "right" in sides:
        c["right"] = int(mask[:, -1].sum())
    return c


def measure_mask(mask, axis=None, cfg=None):
    """One frame, one layer. axis = unit vector (x, y) to project on; default = this frame's principal axis."""
    c = dict(DEFAULT_GROUP_MOTION, **(cfg or {}))
    ys, xs = np.nonzero(mask)
    area = len(xs)
    if area < c["min_area"]:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    cen = pts.mean(0)
    cov = np.cov((pts - cen).T)
    ev, evec = np.linalg.eigh(cov)
    pdir = evec[:, 1]
    if pdir[0] < 0:
        pdir = -pdir
    elong = float(math.sqrt(ev[1] / max(ev[0], 1e-9)))
    ax = np.asarray(axis if axis is not None else pdir, float)
    ax = ax / np.hypot(*ax)
    perp = np.array([-ax[1], ax[0]])
    pa = (pts - cen) @ ax
    pp = (pts - cen) @ perp
    off = float(cen @ ax)             # absolute position of the centre along the axis (origin = picture corner)
    q = c["quantiles"]
    qa = np.percentile(pa, [q[0], 25, q[1], 75, q[2]])
    qp = np.percentile(pp, [q[0], 25, q[1], 75, q[2]])
    sub = pts[:: max(1, area // c["hull_max_pts"])].astype(np.float32)
    hull = float(cv2.contourArea(cv2.convexHull(sub))) if len(sub) >= 3 else 0.0
    contact = border_contact(mask, c["clip_sides"])
    return {
        "area": int(area), "cx": float(cen[0]), "cy": float(cen[1]),
        "angle_deg": float(math.degrees(math.atan2(pdir[1], pdir[0]))), "elong": elong,
        "hull": hull, "hull_fill": float(area / max(hull, 1.0)),
        "w1090": float(qa[4] - qa[0]), "w2575": float(qa[3] - qa[1]), "lo": float(qa[0]), "mid": float(qa[2]), "hi": float(qa[4]),
        "across1090": float(qp[4] - qp[0]),
        # absolute positions along the axis: the near end (q10) does not depend on how much of the far end left the picture
        "a10": float(off + qa[0]), "a25": float(off + qa[1]), "a50": float(off + qa[2]), "a75": float(off + qa[3]), "a90": float(off + qa[4]),
        "contact": contact, "clipped": bool(sum(contact.values()) >= c["clip_px"]),
    }


def flow_fit(g0, g1, mask, cfg=None):
    """Whole-mass motion from dense flow between two grey frames, fitted inside `mask` (of the first frame).

    d(p) = t + A (p - centre), p in pixels. Returns tx, ty (centre translation), scale_rate = tr(A)/2 (relative growth
    per frame, 0 = no spreading) and rot_rate = (A10 - A01)/2 (radians per frame), plus the fit residual in px.
    """
    c = dict(DEFAULT_GROUP_MOTION, **(cfg or {}))
    s = c["flow_scale"]
    a = cv2.resize(g0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = cv2.resize(g1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 25, 3, 5, 1.1, 0) / s
    m = cv2.resize(mask.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    if c["flow_erode"]:
        m = cv2.erode(m, np.ones((c["flow_erode"], c["flow_erode"]), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    X = xs / s
    Y = ys / s
    d = fl[ys, xs]
    cen = np.array([X.mean(), Y.mean()])
    P = np.stack([X, Y], 1) - cen
    D = np.hstack([np.ones((len(P), 1)), P])
    keep = np.ones(len(P), bool)
    for _ in range(2):
        coef, *_r = np.linalg.lstsq(D[keep], d[keep], rcond=None)
        res = np.hypot(*(d - D @ coef).T)
        keep = res <= max(2.0, 2.5 * float(np.median(res)))
        if keep.sum() < 30:
            break
    A = coef[1:].T
    return {"tx": float(coef[0][0]), "ty": float(coef[0][1]), "scale_rate": float((A[0, 0] + A[1, 1]) / 2),
            "rot_rate": float((A[1, 0] - A[0, 1]) / 2), "resid_px": float(np.median(res))}


def global_axis(rows, key="angle_deg"):
    """Median principal direction over frames (unit vector)."""
    a = np.radians([r[key] for r in rows if r is not None])
    # directions are modulo pi; average on the doubled angle
    m = 0.5 * math.atan2(np.sin(2 * a).mean(), np.cos(2 * a).mean())
    return np.array([math.cos(m), math.sin(m)])


# ------------------------------------------------------------------ curve fitting
def _ease_out(u, p):
    return 1 - (1 - u) ** p


def _s_curve(u, p):
    return u ** p / (u ** p + (1 - u) ** p)


def _exp_out(u, k):
    return (1 - np.exp(-k * u)) / (1 - math.exp(-k))


def _back_out(u, s):
    return 1 + (s + 1) * (u - 1) ** 3 + s * (u - 1) ** 2


FAMILIES = {
    "ease_out": (_ease_out, (1.3, 1.6, 2, 2.5, 3, 4, 5, 6, 8)),
    "s_curve": (_s_curve, (1.3, 1.6, 2, 2.5, 3, 4)),
    "exp_out": (_exp_out, (1, 2, 3, 4, 6, 8)),
    "back_out": (_back_out, (0.5, 1.0, 1.7, 2.5)),
    "linear": (lambda u, p: u, (1.0,)),
}
T_GRID = (1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 32, 40, 50, 64, 80)


def _grid_fit(t, y, fam, drift, t0_grid):
    fn, shapes = FAMILIES[fam]
    best = None
    n = len(t)
    for t0 in t0_grid:
        for T in T_GRID:
            u = np.clip((t - t0) / T, 0, 1)
            for p in shapes:
                s = fn(u, p)
                cols = [np.ones(n), s] + ([t - t0] if drift else [])
                M = np.stack(cols, 1)
                coef, *_r = np.linalg.lstsq(M, y, rcond=None)
                if coef[1] <= 0:
                    continue
                rss = float(((y - M @ coef) ** 2).sum())
                if best is None or rss < best["rss"]:
                    best = {"t0": float(t0), "T": float(T), "shape": float(p), "coef": coef.tolist(), "rss": rss}
    return best


def fit_curve(t, y, valid=None, families=None):
    """Fit easing families to y(t) on the valid points. Returns dict with the BIC ranking and the winner.

    Model: y = B + A * s((t - t0) / T) [+ m (t - t0)], s one of FAMILIES, 0 before t0 and 1 after t0 + T.
    BIC = n ln(RSS / n) + k ln n with k counting t0, T, the shape parameter, B, A (and m).
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.ones(len(t), bool) if valid is None else np.asarray(valid, bool)
    ok &= np.isfinite(y)
    tt, yy = t[ok], y[ok]
    n = len(tt)
    if n < 8:
        return {"ok": False, "reason": f"only {n} usable points", "n": int(n)}
    t0_grid = np.arange(tt.min() - 6, tt.max() - 1, 0.5)
    ranking = []
    for fam in families or list(FAMILIES) + ["ease_out+drift"]:
        drift = fam.endswith("+drift")
        f = _grid_fit(tt, yy, fam.split("+")[0], drift, t0_grid)
        if f is None:
            continue
        k = 5 + (0 if fam == "linear" else 0) + (1 if drift else 0) - (1 if fam == "linear" else 0)
        f["bic"] = float(n * math.log(max(f["rss"], 1e-12) / n) + k * math.log(n))
        f["family"] = fam
        f["k"] = k
        ranking.append(f)
    ranking.sort(key=lambda r: r["bic"])
    best = ranking[0]
    amp = abs(best["coef"][1])
    res = yy - _predict_one(best, tt)
    best["rms_norm"] = float(math.sqrt((res ** 2).mean()) / max(amp, 1e-9))
    best["max_norm"] = float(np.abs(res).max() / max(amp, 1e-9))
    best["r2"] = float(1 - (res ** 2).sum() / max(((yy - yy.mean()) ** 2).sum(), 1e-12))
    return {"ok": True, "n": int(n), "best": best, "ranking": [{k: r[k] for k in ("family", "bic", "t0", "T", "shape", "rms_norm") if k in r} | {"rss": r["rss"]} for r in ranking]}


def _predict_one(f, t):
    fam = f["family"]
    fn, _ = FAMILIES[fam.split("+")[0]]
    u = np.clip((np.asarray(t, float) - f["t0"]) / f["T"], 0, 1)
    c = f["coef"]
    out = c[0] + c[1] * fn(u, f["shape"])
    if fam.endswith("+drift"):
        out = out + c[2] * (np.asarray(t, float) - f["t0"])
    return out


def curve_predict(fit, t):
    """Fitted y at times t."""
    return _predict_one(fit["best"], t)


def progress(fit, t):
    """Progress 0..1 of the fitted easing alone (drift removed) at times t."""
    f = fit["best"]
    fn, _ = FAMILIES[f["family"].split("+")[0]]
    return fn(np.clip((np.asarray(t, float) - f["t0"]) / f["T"], 0, 1), f["shape"])


def progress_times(fit, levels=(0.1, 0.5, 0.9)):
    """Times at which the fitted progress reaches the given levels (fine grid)."""
    f = fit["best"]
    tt = np.linspace(f["t0"], f["t0"] + f["T"], 4001)
    p = progress(fit, tt)
    return {lv: float(tt[int(np.argmax(p >= lv))]) for lv in levels}


def curve_shape_error(fit, truth_fn, t_lo, t_hi):
    """Difference between the fitted progress and a true progress function, on [t_lo, t_hi], both rescaled to 0..1 over that range."""
    tt = np.linspace(t_lo, t_hi, 200)
    a = progress(fit, tt)
    b = np.asarray(truth_fn(tt), float)
    a = (a - a.min()) / max(np.ptp(a), 1e-9)
    b = (b - b.min()) / max(np.ptp(b), 1e-9)
    d = np.abs(a - b)
    return {"max": float(d.max()), "rms": float(math.sqrt((d ** 2).mean()))}


def clipped_runs(frames, clipped, active):
    """Runs of clipped frames. `active` = (first, last) frames of the burst; a run strictly inside it that has unclipped
    frames on both sides interrupts the curve."""
    runs = []
    cur = None
    for f, c in zip(frames, clipped):
        if c and cur is None:
            cur = [f, f]
        elif c:
            cur[1] = f
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    first, last = active
    mid = [r for r in runs if r[0] > first and r[1] < last]
    return {"runs": runs, "interrupted": bool(mid), "inner_runs": mid}


# ------------------------------------------------------------------ clip level
def measure_clip(frame_ids, mask_fn, gray_fn=None, axis=None, cfg=None, layer_names=("all",)):
    """Measure every frame. mask_fn(f) -> {layer: bool mask} or None (frame not measurable). gray_fn(f) -> grey image.

    Returns {layer: [row or None per frame]}; each row carries the frame number `f`. The axis is the median principal
    direction of the first layer unless given.
    """
    masks = {}
    rows = {ln: [] for ln in layer_names}
    for f in frame_ids:
        m = mask_fn(f)
        masks[f] = m
    if axis is None:
        tmp = [measure_mask(masks[f][layer_names[-1]], None, cfg) if masks[f] else None for f in frame_ids]
        axis = global_axis(tmp) if any(r is not None for r in tmp) else np.array([1.0, 0.0])
    for ln in layer_names:
        for i, f in enumerate(frame_ids):
            m = masks[f]
            r = measure_mask(m[ln], axis, cfg) if m else None
            if r is not None:
                r["f"] = f
                if gray_fn is not None and i + 1 < len(frame_ids) and masks[frame_ids[i + 1]] is not None:
                    fl = flow_fit(gray_fn(f), gray_fn(frame_ids[i + 1]), m[ln], cfg)
                    if fl:
                        r["flow"] = fl
            rows[ln].append(r)
    return {"axis": [float(axis[0]), float(axis[1])], "rows": rows, "frames": list(frame_ids)}


def series(rows, key, valid_unclipped=True, frame_ids=None):
    """(frames, values, valid mask) of one measure from rows (None rows -> NaN value, invalid, frame number from frame_ids)."""
    f = np.array([r["f"] if r else (frame_ids[i] if frame_ids is not None else np.nan) for i, r in enumerate(rows)], float)
    v = np.array([r[key] if r and key in r else np.nan for r in rows], float)
    clipped = np.array([bool(r and r["clipped"]) for r in rows])
    ok = np.isfinite(v) & (~clipped if valid_unclipped else True)
    return f, v, ok


# ------------------------------------------------------------------ individuals vs the whole
def handoff_frame(masks_by_frame, max_share=0.35, min_area=2000):
    """First frame from which the layer stays split into pieces: the largest connected piece holds at most `max_share` of
    the layer's area in that frame and in every later one. Returns (frame or None, {frame: share})."""
    shares = {}
    for f in sorted(masks_by_frame):
        m = masks_by_frame[f]
        if m is None or int(m.sum()) < min_area:
            continue
        n, _l, st, _c = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        shares[f] = float(st[1:, cv2.CC_STAT_AREA].max() / st[1:, cv2.CC_STAT_AREA].sum()) if n > 1 else 1.0
    fr = sorted(shares)
    hand = None
    for f in reversed(fr):
        if shares[f] <= max_share:
            hand = f
        else:
            break
    return hand, shares


def inherit_check_tail(tracks, fit, handoff, min_cover=0.8, min_travel=12.0, max_lag=3, skip=None):
    """Do the separated pieces keep moving like the whole mass did?

    Looks at the tail of the fitted curve, from the hand-off frame to the end of the transition. A piece is scored when it
    is measured on >= min_cover of the frames of that tail and moves >= min_travel px in it. Its own tail progress is the
    distance covered since the hand-off along its start->end line, divided by the total; the whole mass's tail progress
    is (s(t) - s(t_h)) / (1 - s(t_h)). The score `rms` is the rms difference over the tail (shift of +-max_lag frames
    allowed). The control compares with the time-reversed tail. Returns one row per scored piece.
    """
    b = fit["best"]
    hi = b["t0"] + b["T"]
    t_h = max(float(handoff), b["t0"])
    win = np.arange(np.ceil(t_h), np.floor(hi) + 1)
    if len(win) < 3:
        return []
    out = []
    for tr in tracks:
        if skip is not None and skip(tr):
            continue
        ob = [o for o in tr["obs"] if o["src"] == "measured" and win[0] <= o["f"] <= win[-1] + 1]
        if len(ob) < 4:
            continue
        fs = np.array([o["f"] for o in ob], float)
        xy = np.array([[o["cx"], o["cy"]] for o in ob])
        if np.isin(win, fs).mean() < min_cover:
            continue
        u = xy[-1] - xy[0]
        if float(np.hypot(*u)) < min_travel:
            continue
        prog = ((xy - xy[0]) @ u) / float(u @ u)
        best = _tail_lag(fit, fs, prog, win, max_lag, False)
        ctrl = _tail_lag(fit, fs, prog, win, max_lag, True)
        out.append({"id": tr["id"], "class": tr["class"], "n": int(len(fs)), "rms": best[0], "lag": best[1], "rms_control": ctrl[0],
                    "travel_px": float(np.hypot(*u))})
    return out


def _tail_lag(fit, fs, prog, win, max_lag, reverse):
    t0 = fs[0]
    best = (9.0, 0.0)
    for lag in np.arange(-max_lag, max_lag + 0.01, 0.5):
        tt = fs - lag
        if reverse:
            tt = 2 * (fs[0] + fs[-1]) / 2 - tt
        s = progress(fit, tt)
        den = 1 - s[0]
        if den < 1e-3:
            continue
        g = (s - s[0]) / den
        # compare after rescaling the piece to end where the curve ends
        gp = g / max(g[-1], 1e-9)
        d = prog / max(prog[-1], 1e-9) - gp
        r = float(math.sqrt((d ** 2).mean()))
        if r < best[0]:
            best = (r, float(lag))
    return best


def inherit_check(tracks, fit, min_cover=0.8, min_travel=15.0, max_lag=4, skip=None):
    """Does each tracked piece follow the whole mass's progress curve, up to its own start time?

    Scores only pieces seen across the whole transition window of the fitted curve (>= min_cover of its frames, plus one
    frame before and one after), because only those show both ends of the motion. A piece's own progress is its
    distance along its start->end line divided by the total; it is compared with the whole-mass progress shifted by a
    lag (searched within +-max_lag frames). `rms` is the rms difference of the two over the window: 0 = identical,
    about 0.1-0.3 for pieces with their own easing. The control compares with the time-reversed curve.
    """
    b = fit["best"]
    lo, hi = b["t0"], b["t0"] + b["T"]
    win = np.arange(np.ceil(lo), np.floor(hi) + 1)
    out = []
    if len(win) < 3:
        return out
    for tr in tracks:
        if skip is not None and skip(tr):
            continue
        ob = [o for o in tr["obs"] if o["src"] == "measured"]
        if len(ob) < 4:
            continue
        fs = np.array([o["f"] for o in ob], float)
        xy = np.array([[o["cx"], o["cy"]] for o in ob])
        u = xy[-1] - xy[0]
        if float(np.hypot(*u)) < min_travel or fs[0] > lo - 1 + 1e-9 or fs[-1] < hi + 1 - 1e-9:
            continue
        if np.isin(win, fs).mean() < min_cover:
            continue
        prog = ((xy - xy[0]) @ u) / float(u @ u)
        sel = (fs >= win[0] - 1) & (fs <= win[-1] + 1)
        best = _prog_lag(fit, fs[sel], prog[sel], win, max_lag, False)
        ctrl = _prog_lag(fit, fs[sel], prog[sel], win, max_lag, True)
        out.append({"id": tr["id"], "class": tr["class"], "n": int(sel.sum()), "rms": best[0], "lag": best[1], "rms_control": ctrl[0],
                    "travel_px": float(np.hypot(*u))})
    return out


def _prog_lag(fit, t, y, win, max_lag, reverse):
    t_mid = 0.5 * (win[0] + win[-1])
    best = (9.0, 0.0)
    for lag in np.arange(-max_lag, max_lag + 0.01, 0.5):
        tt = t - lag
        if reverse:
            tt = 2 * t_mid - tt
        r = float(math.sqrt(((y - progress(fit, tt)) ** 2).mean()))
        if r < best[0]:
            best = (r, float(lag))
    return best


def summarize_inherit(rows, thr=0.10):
    """Median rms difference, share of pieces with rms <= thr, and the same for the control."""
    if not rows:
        return {"n": 0, "median_rms": None, "share_ok": None, "median_control": None, "thr": thr}
    r = np.array([x["rms"] for x in rows])
    c = np.array([x["rms_control"] for x in rows])
    return {"n": int(len(rows)), "median_rms": float(np.median(r)), "share_ok": float((r <= thr).mean()),
            "median_control": float(np.median(c)), "share_control_ok": float((c <= thr).mean()), "thr": thr}


# ------------------------------------------------------------------ report
NEAR_END = ("a10", "a25")        # near-end quantiles: kept in clipped frames (the far end is what leaves the picture)


def curve_report(rows, key, frame_ids=None, min_transition=4, rms_max=0.06, min_plateau=3, t_last=None):
    """Fit one measure and say what can and cannot be concluded.

    Spread-like measures (and the far-end positions) use unclipped frames only. Near-end positions (NEAR_END) also use
    clipped frames, flagged as such, because the far end is what gets cut off; how far that holds is checked on
    synthetic scenes (tests) and stated in the docs, not assumed.

    `determined` is True only when the fit has at least `min_transition` points inside its own transition window
    (between 3 and 97 percent progress) and the points sit on the line (rms / amplitude <= rms_max). A curve fitted
    through two or three points always "fits" and is reported as undetermined.
    """
    f, v, ok = series(rows, key, valid_unclipped=key not in NEAR_END, frame_ids=frame_ids)
    if t_last is not None:
        ok &= f <= t_last
    meas = np.array([bool(r) for r in rows])
    clipped = np.array([bool(r and r["clipped"]) for r in rows])
    fit = fit_curve(f, v, ok)
    rep = {"key": key, "frames": [int(x) if np.isfinite(x) else None for x in f], "values": [float(x) if np.isfinite(x) else None for x in v],
           "used": [bool(x) for x in ok], "clipped": clipped.tolist(), "fit": fit}
    if not fit["ok"]:
        rep.update(determined=False, reason=fit["reason"], interrupted=False, runs={"runs": [], "interrupted": False, "inner_runs": []})
        return rep
    b = fit["best"]
    ff = np.array([x for x, u in zip(f, ok) if u])
    prog = progress(fit, ff)
    n_tr = int(((prog > 0.03) & (prog < 0.97)).sum())
    runs = clipped_runs(f.tolist(), clipped.tolist(), (b["t0"], b["t0"] + b["T"]))
    win = (f > b["t0"]) & (f < b["t0"] + b["T"])
    gaps = [int(x) for x in f[win & ~meas]]
    n_after = int((ff > b["t0"] + b["T"]).sum())
    n_before = int((ff <= b["t0"]).sum())
    in_win_used = (f > b["t0"]) & (f < b["t0"] + b["T"]) & ok
    n_clip_used = int((in_win_used & clipped).sum())
    reasons = []
    if n_after < min_plateau:
        reasons.append(f"plateau not observed: only {n_after} usable frames after the fitted end (need {min_plateau}); the series may be cut off by clipping")
    if n_before < 1:
        reasons.append("no usable frame before the fitted start")
    if n_tr < min_transition:
        reasons.append(f"only {n_tr} points inside the transition window (need {min_transition})")
    if b["rms_norm"] > rms_max:
        reasons.append(f"points are off the line: rms {b['rms_norm']:.3f} of the amplitude (limit {rms_max})")
    if runs["interrupted"]:
        reasons.append(f"clipped frames inside the transition: {runs['inner_runs']}")
    if gaps:
        reasons.append(f"unmeasurable frames inside the transition: {gaps}")
    rep.update(determined=not reasons, reason="; ".join(reasons) or "ok", n_transition=n_tr, runs=runs, interrupted=runs["interrupted"] or bool(gaps),
               missing_inside=gaps, times=progress_times(fit), n_clipped_used_in_transition=n_clip_used, n_in_transition=int(in_win_used.sum()))
    return rep


def verdict_shared(summary, max_median=0.10, min_share=0.7, min_n=5):
    """Do the individual pieces follow the whole mass's curve? Needs enough pieces seen across the transition."""
    if summary["n"] < min_n:
        return {"shared": None, "reason": f"only {summary['n']} pieces seen across the whole transition (need {min_n})"}
    ok = summary["median_rms"] <= max_median and summary["share_ok"] >= min_share
    return {"shared": bool(ok), "reason": f"median rms {summary['median_rms']:.3f} (limit {max_median}), share within {summary['thr']}: {summary['share_ok']:.2f} (need {min_share}), control median {summary['median_control']:.3f}"}
