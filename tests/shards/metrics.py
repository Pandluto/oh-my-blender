"""Scoring of a tracker run against the synthetic ground truth."""
import numpy as np

MIN_TRUTH_PX = 25          # a shard needs this many visible pixels to count in the denominator
EDGE_FRAC = 0.35           # "separable": at least this share of its outline is a colour edge, not hidden in same-colour mass
SIZE_BINS = [(0, 150), (150, 1000), (1000, 5000), (5000, 10 ** 9)]


def _shift_diff(a, b):
    """Return (a != b) for the four neighbour directions, each shaped like a (edges padded as 'different')."""
    outs = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sh = np.full_like(b, -1)
        ys = slice(max(dy, 0), b.shape[0] + min(dy, 0)); yd = slice(max(-dy, 0), b.shape[0] + min(-dy, 0))
        xs = slice(max(dx, 0), b.shape[1] + min(dx, 0)); xd = slice(max(-dx, 0), b.shape[1] + min(-dx, 0))
        sh[yd, xd] = b[ys, xs]
        outs.append(a != sh)
    return outs


def separable_ids(truth_lab, colour_of):
    """Ids whose outline is mostly a colour edge (so the shape is observable in a single frame)."""
    col = np.zeros(truth_lab.max() + 1, np.int16)
    for i, c in colour_of.items():
        col[i] = c
    C = col[truth_lab]
    n = truth_lab.max() + 1
    bnd = np.zeros(n); edge = np.zeros(n)
    for dl, dc in zip(_shift_diff(truth_lab, truth_lab), _shift_diff(C, C)):
        nz = dl & (truth_lab > 0)
        bnd += np.bincount(truth_lab[nz], minlength=n)
        edge += np.bincount(truth_lab[nz & dc], minlength=n)
    return {i for i in range(1, n) if bnd[i] > 0 and edge[i] / bnd[i] >= EDGE_FRAC}


def touching_ids(truth_lab, colour_of):
    """Ids that touch (within 2 px) another visible shard of the same colour: the hard, merge-prone ones."""
    col = np.zeros(truth_lab.max() + 1, np.int16)
    for i, c in colour_of.items():
        col[i] = c
    touch = set()
    for d in (1, 2):
        for a, b in ((truth_lab[:, d:], truth_lab[:, :-d]), (truth_lab[d:, :], truth_lab[:-d, :]),
                     (truth_lab[d:, d:], truth_lab[:-d, :-d]), (truth_lab[d:, :-d], truth_lab[:-d, d:])):
            sel = (a != b) & (a > 0) & (b > 0)
            sel &= col[a] == col[b]
            touch.update(np.unique(a[sel]).tolist())
            touch.update(np.unique(b[sel]).tolist())
    return touch


def blob_truth_map(labels, truth_lab):
    """For every blob label: (best truth id, intersection, blob area). Also truth areas."""
    n_t = int(truth_lab.max()) + 1
    n_b = int(labels.max()) + 1
    sel = (labels > 0) & (truth_lab > 0)
    key = labels[sel].astype(np.int64) * n_t + truth_lab[sel]
    u, c = np.unique(key, return_counts=True)
    inter = {}
    for k, cnt in zip(u, c):
        inter[(int(k // n_t), int(k % n_t))] = int(cnt)
    barea = np.bincount(labels.ravel(), minlength=n_b)
    tarea = np.bincount(truth_lab.ravel(), minlength=n_t)
    return inter, barea, tarea


def evaluate(res, segd, truth, colour_ids, late_from=14):
    """res: analyze() result. segd: [(frame, blobs, labels, shape)]. truth from synth.make_scene."""
    from synth import truth_centroids
    shards = truth["shards"]
    colour_of = {s["id"]: colour_ids[s["colour"]] for s in shards}
    nf = len(segd)
    per_frame = []
    id_seq = {s["id"]: [] for s in shards}        # truth id -> [(frame, track id)]
    pos_err = []                                  # (truth visible area, px error)
    # measured observation lookup
    obs_at = {}
    for t in res["tracks"]:
        for o in t["obs"]:
            if o["src"] == "measured":
                obs_at[(o["f"], o["bi"])] = (t["id"], o)
    for f in range(nf):
        tl = truth["labels"][f]
        _, blobs, lab, _ = segd[f]
        lab = lab.astype(np.int64)
        inter, barea, tarea = blob_truth_map(lab, tl)
        tc = truth_centroids(truth, f)
        sep = separable_ids(tl, colour_of)
        touch = touching_ids(tl, colour_of)
        found, found_tracked = set(), set()
        for (b, t), cnt in inter.items():
            iou = cnt / (barea[b] + tarea[t] - cnt)
            if iou >= 0.5:
                found.add(t)
                hit = obs_at.get((segd[f][0], b - 1))
                if hit is not None:
                    found_tracked.add(t)
                    tid, o = hit
                    id_seq[t].append((f, tid))
                    if t in tc:
                        pos_err.append((tc[t][0], float(np.hypot(o["cx"] - tc[t][1], o["cy"] - tc[t][2]))))
        all_ids = {i for i, v in tc.items() if v[0] >= MIN_TRUTH_PX}
        sep_ids = all_ids & sep
        free_ids = all_ids - touch
        per_frame.append(dict(f=f, truth=len(all_ids), truth_sep=len(sep_ids), found=len(found & all_ids),
                              found_sep=len(found & sep_ids), tracked=len(found_tracked & all_ids),
                              tracked_sep=len(found_tracked & sep_ids), detected=len(blobs),
                              free=len(free_ids), found_free=len(found & free_ids), contact=len(all_ids & touch),
                              found_contact=len(found & all_ids & touch)))
    track_truth = {}
    votes = {}
    for i, seq in id_seq.items():
        for _, tid in seq:
            votes.setdefault(tid, {}).setdefault(i, 0)
            votes[tid][i] += 1
    for tid, v in votes.items():
        track_truth[tid] = max(v, key=v.get)
    # identity: switches and fragmentation
    switches, switches_late, frags = 0, 0, []
    for i, seq in id_seq.items():
        seq.sort()
        ids = [t for _, t in seq]
        switches += sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        switches_late += sum(1 for (fa, a), (fb, b) in zip(seq, seq[1:]) if a != b and fa >= late_from)
        if ids:
            frags.append(len(set(ids)))
    err = np.array(pos_err) if pos_err else np.zeros((0, 2))
    by_size = {}
    for lo, hi in SIZE_BINS:
        e = err[(err[:, 0] >= lo) & (err[:, 0] < hi), 1]
        by_size[f"{lo}-{hi}"] = None if len(e) == 0 else dict(n=int(len(e)), median=float(np.median(e)), p95=float(np.percentile(e, 95)))
    tot = lambda k: sum(p[k] for p in per_frame)
    late = [p for p in per_frame if p["f"] >= late_from]
    totl = lambda k: sum(p[k] for p in late)
    return dict(per_frame=per_frame, track_truth=track_truth, id_switches=switches, id_switches_late=switches_late, tracks_per_shard_max=max(frags) if frags else 0,
                tracks_per_shard_mean=float(np.mean(frags)) if frags else 0,
                recall_free=tot("found_free") / max(tot("free"), 1), recall_contact=tot("found_contact") / max(tot("contact"), 1),
                recall_free_late=totl("found_free") / max(totl("free"), 1), recall_all_late=totl("found") / max(totl("truth"), 1),
                recall_contact_late=totl("found_contact") / max(totl("contact"), 1),
                recall_all=tot("found") / max(tot("truth"), 1), recall_sep=tot("found_sep") / max(tot("truth_sep"), 1),
                tracked_all=tot("tracked") / max(tot("truth"), 1), tracked_sep=tot("tracked_sep") / max(tot("truth_sep"), 1),
                pos_err=by_size, pos_err_median=float(np.median(err[:, 1])) if len(err) else None,
                pos_err_p95=float(np.percentile(err[:, 1], 95)) if len(err) else None)


def _canon(x, s):
    """Curve on a 0..1 axis from its 1% to its 99% point, so a common time shift or offset cannot hide a shape error."""
    x, s = np.asarray(x, float), np.asarray(s, float)
    a = x[np.searchsorted(s, 0.01)]
    b = x[min(np.searchsorted(s, 0.99), len(x) - 1)]
    u = np.linspace(0, 1, 101)
    return u, np.interp(a + u * (b - a), x, s), (a, b)


def master_error(res, truth_curve, track_truth, shards):
    """Shape error of the recovered master curve, and how well each fitted shard's parameters match its true ones.

    truth_curve: callable s(x). track_truth: {track id: truth id}. shards: truth shard dicts (tau, d).
    """
    m = res["master"]
    if m is None:
        return None
    xs = np.linspace(-5, 40, 2251)
    u, s_fit, (a1, b1) = _canon(m["x"], m["s"])
    _, s_true, (a0, b0) = _canon(xs, truth_curve(xs))
    out = dict(curve_max_abs=float(np.abs(s_fit - s_true).max()), curve_rms=float(np.sqrt(((s_fit - s_true) ** 2).mean())),
               span_fit=float(b1 - a1), span_true=float(b0 - a0))
    by_id = {s["id"]: s for s in shards}
    tau_err, dist_err, dir_err = [], [], []
    rows = []
    for t in res["tracks"]:
        mod = t.get("model")
        tid = track_truth.get(t["id"])
        if not mod or tid is None or mod.get("off_curve") or mod.get("s_cover", 1) < 0.3:
            continue
        sh = by_id[tid]
        d = np.array(mod["d"])
        dt = np.array(sh["d"])
        rows.append((mod["tau"] + (a1 - a0) * 0, sh["tau"]))
        dist_err.append(abs(np.hypot(*d) - np.hypot(*dt)) / np.hypot(*dt))
        cos = float(d @ dt / (np.hypot(*d) * np.hypot(*dt) + 1e-9))
        dir_err.append(math_degrees(np.arccos(np.clip(cos, -1, 1))))
    if rows:
        r = np.array(rows)
        off = np.median(r[:, 0] - r[:, 1])
        tau_err = np.abs(r[:, 0] - r[:, 1] - off)
        out.update(n_shards=len(rows), tau_err_median=float(np.median(tau_err)), tau_err_p90=float(np.percentile(tau_err, 90)),
                   dist_rel_err_median=float(np.median(dist_err)), dir_err_deg_median=float(np.median(dir_err)))
    return out


def math_degrees(r):
    return float(np.degrees(r))
