"""Shared master curve: every shard of one burst moves as  p_i(t) = a_i + d_i * s(t - tau_i).

s is one monotone curve (0 -> 1) shared by all shards; each shard only brings its start offset tau_i,
a direction and distance d_i, and (optionally) a rotation amplitude and a log-scale amplitude that ride
the same curve. The fit uses only measured observations and never overwrites them: the model is used to
fill unseen frames inside a track's life and to flag shards that do not follow the curve.
"""
import numpy as np

DEFAULT_MASTER = {
    "min_obs": 6,          # a shard needs this many measured frames to take part in the fit
    "min_move": 8.0,       # px of total travel below which a shard is treated as static
    "iters": 8,
    "tau_lo": -10.0, "tau_hi": 14.0, "tau_step": 0.25,
    "grid_step": 0.5,      # frames
    "min_iou": 0.0,        # observations with a registration IoU below this are skipped for rotation/scale
    "off_k": 3.0,          # a shard is off-curve when its residual exceeds off_k * median (and off_floor px)
    "off_floor": 4.0,
}


def _pav(x, y, w):
    """Weighted isotonic (non-decreasing) regression. Returns fitted values for x sorted ascending."""
    order = np.argsort(x, kind="stable")
    xs, ys, ws = x[order], y[order].astype(float), w[order].astype(float)
    vals, wts, cnt = [], [], []
    for yy, ww in zip(ys, ws):
        vals.append(yy); wts.append(ww); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            vals[-2:] = [(vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw]
            wts[-2:] = [tw]
            cnt[-2:] = [cnt[-2] + cnt[-1]]
    return xs, np.repeat(vals, cnt)


class Master:
    """Monotone curve on a regular grid; s(x) is 0 left of the grid and 1 right of it."""

    def __init__(self, x, s):
        self.x, self.s = np.asarray(x, float), np.asarray(s, float)

    def __call__(self, t):
        return np.interp(t, self.x, self.s, left=0.0, right=1.0)

    def to_json(self):
        return {"x": [round(float(v), 4) for v in self.x], "s": [round(float(v), 5) for v in self.s]}


def _lsq(g, Y):
    """Fit Y ~ a + d g for every tau at once. g: (nt, n); Y: (n, k). Returns (res, a, d) with a,d: (nt, k)."""
    gm = g.mean(1, keepdims=True)
    gc = g - gm
    var = (gc ** 2).sum(1)
    Ym = Y.mean(0)
    cov = gc @ (Y - Ym)                      # (nt, k)
    ok = var > 1e-6
    d = np.where(ok[:, None], cov / np.where(ok, var, 1)[:, None], 0.0)
    a = Ym[None, :] - d * gm
    res = ((Y - Ym) ** 2).sum() - (d * cov).sum(1)
    res = np.where(ok, res, ((Y - Ym) ** 2).sum())
    return res, a, d, ok


def _core(use, c):
    """Alternate between per-shard (tau, a, d) and the pooled monotone curve. Returns (master, tau, par)."""
    taus = np.arange(c["tau_lo"], c["tau_hi"] + 1e-9, c["tau_step"])
    fa = np.concatenate([np.asarray(t["f"], float) for t in use])
    gx = np.arange(fa.min() - c["tau_hi"] - 1, fa.max() - c["tau_lo"] + 2, c["grid_step"])
    tau = {t["id"]: 0.0 for t in use}
    par = {}
    # start: every shard goes straight from its first to its last measured place; pool those progress samples
    for t in use:
        Y = np.asarray(t["xy"], float)
        par[t["id"]] = (Y[0], Y[-1] - Y[0])
    master = None
    for it in range(c["iters"] + 1):
        if master is not None:
            for t in use:
                f = np.asarray(t["f"], float)
                Y = np.asarray(t["xy"], float)
                g = master(f[None, :] - taus[:, None])
                res, a, d, ok = _lsq(g, Y)
                res = np.where(ok, res, np.inf)
                if not np.isfinite(res).any():
                    continue
                res = res + 1e-3 * (taus - tau[t["id"]]) ** 2 * (1 + float(res[np.isfinite(res)].min()))
                k = int(np.argmin(res))
                tau[t["id"]] = float(taus[k])
                par[t["id"]] = (a[k], d[k])
        xs, ys, ws = [], [], []
        for t in use:
            a, d = par[t["id"]]
            n2 = float(d @ d)
            if n2 < c["min_move"] ** 2 * 0.25:
                continue
            f = np.asarray(t["f"], float)
            Y = np.asarray(t["xy"], float)
            xs.append(f - tau[t["id"]])
            ys.append(((Y - a) @ d) / n2)
            ws.append(np.full(len(f), n2))
        if not xs:
            break
        xs, ys, ws = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
        px, py = _pav(xs, np.clip(ys, -0.5, 1.5), ws)
        s = np.interp(gx, px, py, left=py[0], right=py[-1])
        k = np.exp(-0.5 * (np.arange(-4, 5) / 1.2) ** 2); k /= k.sum()
        s = np.convolve(np.pad(s, 4, mode="edge"), k, mode="valid")
        s = np.maximum.accumulate(s)
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-6:
            break
        s = (s - lo) / (hi - lo)
        i0 = max(int(np.searchsorted(s, 0.002, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(s, 0.998, side="left")) + 1, len(gx) - 1)
        master = Master(gx[i0:i1 + 1], s[i0:i1 + 1])
        med = float(np.median(list(tau.values())))
        for key in tau:
            tau[key] -= med
        master = Master(master.x + med, master.s)
    return master, taus


def _solve_shard(t, master, taus):
    f = np.asarray(t["f"], float)
    Y = np.asarray(t["xy"], float)
    g = master(f[None, :] - taus[:, None])
    res, a, d, ok = _lsq(g, Y)
    res = np.where(ok, res, np.inf)
    if not np.isfinite(res).any():
        return None
    k = int(np.argmin(res))
    tau_i = float(taus[k])
    gi = master(f - tau_i)
    pred = a[k] + d[k] * gi[:, None]
    err = np.hypot(*(Y - pred).T)
    return {"tau": tau_i, "a": a[k].tolist(), "d": d[k].tolist(), "rms_px": float(np.sqrt((err ** 2).mean())),
            "max_px": float(err.max()), "n": int(len(f)), "dist": float(np.hypot(*d[k])), "_err": err}, gi


def fit_master(tracks, cfg=None):
    """tracks: list of dicts {id, f: (n,), xy: (n,2), theta: (n,), logscale: (n,), rot_ok: (n,) bool, ok: (n,) bool}.
    `ok` marks observations fit to use (not clipped by the frame edge, not a coasted guess).

    Returns {"master": Master, "shards": {id: params}, "used": [ids], "median_rms": float}.
    """
    c = dict(DEFAULT_MASTER, **(cfg or {}))
    use = []
    for t in tracks:
        keep = np.asarray(t.get("ok", np.ones(len(t["f"]), bool)), bool)
        if keep.sum() < c["min_obs"]:
            continue
        u = {k: (np.asarray(v)[keep] if isinstance(v, (list, np.ndarray)) and len(v) == len(keep) else v) for k, v in t.items()}
        xy = np.asarray(u["xy"], float)
        if np.hypot(*(xy.max(0) - xy.min(0))) < c["min_move"]:
            continue
        use.append(u)
    if len(use) < 3:
        return {"master": None, "shards": {}, "used": [], "median_rms": None}
    # rounds: fit, drop the shards that do not follow the curve, fit again on the rest
    core = list(use)
    for rnd in range(c.get("rounds", 4)):
        master, taus = _core(core, c)
        if master is None:
            return {"master": None, "shards": {}, "used": [], "median_rms": None}
        rms, trimmed = {}, []
        for t in core:
            sol = _solve_shard(t, master, taus)
            if not sol:
                continue
            err = sol[0]["_err"]
            # a track that jumped between two shards keeps the longer stretch it can explain
            lim_o = max(c["off_floor"] * 1.5, 2.5 * float(np.median(err)))
            keep = err <= lim_o
            if keep.sum() >= c["min_obs"] and keep.sum() < len(keep):
                t = {k: (np.asarray(v)[keep] if isinstance(v, (list, np.ndarray)) and len(v) == len(keep) else v) for k, v in t.items()}
                sol = _solve_shard(t, master, taus) or sol
            trimmed.append(t)
            rms[t["id"]] = sol[0]["rms_px"]
        core = trimmed
        med = float(np.median(list(rms.values())))
        lim = max(c["off_floor"], c["off_k"] * med)
        nxt = [t for t in core if rms.get(t["id"], 1e9) <= lim]
        if len(nxt) < 4 or (len(nxt) == len(core) and rnd >= 1):
            break
        core = nxt
    shards, rms_all = {}, []
    final = {t["id"]: t for t in use}
    final.update({t["id"]: t for t in core})
    for t in final.values():
        sol = _solve_shard(t, master, taus)
        if not sol:
            continue
        p, gi = sol
        p.pop("_err", None)
        p["s_cover"] = float(gi.max() - gi.min())      # share of the curve this shard was seen over; small = d is a guess
        for key, name in (("theta", "rot"), ("logscale", "scale")):
            if key in t and t[key] is not None:
                v = np.asarray(t[key], float)
                ok_obs = np.asarray(t.get("rot_ok", np.ones(len(v), bool)), bool) if key == "theta" else np.ones(len(v), bool)
                if ok_obs.sum() >= c["min_obs"]:
                    gg = gi[ok_obs]
                    var = ((gg - gg.mean()) ** 2).sum()
                    if var > 1e-6:
                        amp = float(((gg - gg.mean()) * (v[ok_obs] - v[ok_obs].mean())).sum() / var)
                        off = float(v[ok_obs].mean() - amp * gg.mean())
                        e = v[ok_obs] - (off + amp * gg)
                        p[name] = {"amp": amp, "off": off, "rms": float(np.sqrt((e ** 2).mean()))}
        shards[t["id"]] = p
        rms_all.append(p["rms_px"])
    med = float(np.median([shards[t["id"]]["rms_px"] for t in core if t["id"] in shards])) if core else None
    for p in shards.values():
        p["off_curve"] = bool(p["rms_px"] > max(c["off_floor"], c["off_k"] * (med or 0)))
    return {"master": master, "shards": shards, "used": [t["id"] for t in core if t["id"] in shards], "median_rms": med}


def predict(master, p, frames):
    """Model position of one fitted shard at the given frames -> (n, 2)."""
    g = master(np.asarray(frames, float) - p["tau"])
    return np.asarray(p["a"]) + np.outer(g, np.asarray(p["d"]))


def stitch_with_master(tracks, master, cfg=None):
    """Join track pieces that one (a, d, tau) fit on the shared curve explains together.

    tracks: list of track.Track. A piece that ended (merged into a neighbour, hidden) and a later piece of the
    same colour are joined when their measured points lie on one trajectory of the master curve. Returns the new list.
    """
    c = dict(DEFAULT_MASTER, **(cfg or {}))
    taus = np.arange(c["tau_lo"], c["tau_hi"] + 1e-9, c["tau_step"])
    max_gap, tol_floor, tol_rel = c.get("stitch_gap", 14), c.get("stitch_tol", 3.5), c.get("stitch_rel", 0.04)

    def pts(t):
        m = [o for o in t.obs if o["src"] == "measured" and not o.get("border")]
        return np.array([o["f"] for o in m], float), np.array([[o["cx"], o["cy"]] for o in m], float), m

    info = {t.id: pts(t) for t in tracks}
    cands = []
    for a in tracks:
        fa, Ya, ma = info[a.id]
        if len(fa) < 3:
            continue
        for b in tracks:
            if b is a or b.cls != a.cls:
                continue
            fb, Yb, mb = info[b.id]
            if len(fb) < 2 or fb[0] <= fa[-1] or fb[0] - fa[-1] > max_gap:
                continue
            if abs(np.log(max(mb[0]["area"], 1) / max(ma[-1]["area"], 1))) > 1.1:
                continue
            f = np.concatenate([fa, fb]); Y = np.vstack([Ya, Yb])
            res, aa, dd, ok = _lsq(master(f[None, :] - taus[:, None]), Y)
            res = np.where(ok, res, np.inf)
            if not np.isfinite(res).any():
                continue
            k = int(np.argmin(res))
            rms = float(np.sqrt(res[k] / len(f)))
            dist = float(np.hypot(*dd[k]))
            tol = max(tol_floor, min(tol_rel * dist, c.get("stitch_tol_cap", 12.0)))
            if rms <= tol:
                cands.append((rms / tol, a.id, b.id))
    cands.sort()
    nxt, prv = {}, {}
    for _, ia, ib in cands:
        if ia in nxt or ib in prv:
            continue
        x = ia
        while x in prv:
            x = prv[x]
        if x == ib:
            continue
        nxt[ia], prv[ib] = ib, ia
    by_id = {t.id: t for t in tracks}
    merged = []
    for t in tracks:
        if t.id in prv:
            continue
        chain = [t]
        while chain[-1].id in nxt:
            chain.append(by_id[nxt[chain[-1].id]])
        if len(chain) > 1:
            for a, b in zip(chain, chain[1:]):
                ma = [o for o in a.obs if o["src"] == "measured"][-1]
                mb = [o for o in b.obs if o["src"] == "measured"][0]
                dth, ds = ma["theta"] - mb["theta"], ma["scale"] / max(mb["scale"], 1e-6)
                for o in b.obs:
                    o["theta"] += dth
                    o["scale"] *= ds
            t.obs = sorted([o for x in chain for o in x.obs], key=lambda o: o["f"])
        merged.append(t)
    for k, t in enumerate(merged):
        t.id = k
    return merged
