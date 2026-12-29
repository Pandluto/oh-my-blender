"""Review pictures for a shards run: tracked-frame contact sheet, coverage heat map, master-curve plot,
old-versus-new count comparison. Drawing uses OpenCV only; labels are English so no font files are needed."""
import json
from pathlib import Path

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def id_color(tid):
    """Fixed colour per track id (golden-ratio hue walk), BGR."""
    h = int((tid * 0.61803398875 % 1.0) * 179)
    s = 200 + (tid * 37) % 55
    v = 230 + (tid * 11) % 26
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def load(out):
    return json.loads((Path(out) / "tracks.json").read_text(encoding="utf8"))


def _labels(out, f):
    return cv2.imread(str(Path(out) / "labels" / f"F{f:04d}.png"), cv2.IMREAD_UNCHANGED)


def _put(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_tracked(img, res, out, f, min_obs=1, tail=10, y0=None, thickness=2, draw_tails=True, only=None):
    """Outline every measured blob of frame f in its track's colour, plus a short centroid tail. Returns the count."""
    y0 = res["crop_y0"] if y0 is None else y0
    lab = _labels(out, f)
    shown = 0
    by_bi = {}
    for t in res["tracks"]:
        if t["n_measured"] < min_obs or (only is not None and t["id"] not in only):
            continue
        for o in t["obs"]:
            if o["f"] == f and o["src"] == "measured":
                by_bi[o["bi"]] = t
    for bi, t in by_bi.items():
        m = (lab == bi + 1).astype(np.uint8)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        x0, x1, ya, yb = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        cs, _ = cv2.findContours(m[ya:yb, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = id_color(t["id"])
        for k in cs:
            cv2.drawContours(img, [k + [x0, ya + y0]], -1, col, thickness, cv2.LINE_AA)
        shown += 1
    if draw_tails:
        for t in res["tracks"]:
            if t["n_measured"] < 6 or (only is not None and t["id"] not in only):
                continue
            obs = [o for o in t["obs"] if f - tail <= o["f"] <= f and o["src"] == "measured"]
            if len(obs) >= 2 and obs[-1]["f"] == f:
                # a tail stops at the first jump or gap: it shows motion, never a long-range link
                run = [obs[-1]]
                for o in reversed(obs[:-1]):
                    if run[-1]["f"] - o["f"] > 2 or np.hypot(run[-1]["cx"] - o["cx"], run[-1]["cy"] - o["cy"]) > 150:
                        break
                    run.append(o)
                if len(run) >= 2:
                    pts = np.round(np.array([(o["cx"], o["cy"]) for o in run])).astype(np.int32)
                    cv2.polylines(img, [pts], False, id_color(t["id"]), 2, cv2.LINE_AA)
    return shown


def contact_sheet(store, res, out, frames, dest, crop=None, tile_w=760, cols=3, min_obs=1, jpg_quality=88):
    """crop = (x0, y0, x1, y1) in full-frame pixels, applied to every tile."""
    tiles = []
    for f in frames:
        img = store[f].copy()
        n = draw_tracked(img, res, out, f, min_obs=min_obs)
        if crop:
            x0, y0, x1, y1 = crop
            img = img[y0:y1, x0:x1]
        h = int(img.shape[0] * tile_w / img.shape[1])
        tile = cv2.resize(img, (tile_w, h), interpolation=cv2.INTER_AREA)
        _put(tile, f"F{f}  tracked blobs: {n}", (10, 28), 0.75)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    _write(dest, sheet, jpg_quality)
    return sheet


def _write(dest, img, q=88):
    dest = str(dest)
    if dest.lower().endswith((".jpg", ".jpeg")):
        cv2.imwrite(dest, img, [cv2.IMWRITE_JPEG_QUALITY, q])
    else:
        cv2.imwrite(dest, img)


def coverage_heatmap(res, dest, min_obs=6, cell=(11, 4), only_moving=False):
    """Rows: tracks with at least min_obs measured frames (ordered by first frame). Columns: frames.
    green = measured, orange = coasted (no blob found, position predicted), blue = filled from the master curve."""
    frames = res["frames"]
    f0 = frames[0]
    tr = [t for t in res["tracks"] if t["n_measured"] >= min_obs and not (only_moving and t["static"])]
    tr.sort(key=lambda t: (t["first"], t["id"]))
    cw, ch = cell
    left, top = 70, 56
    W, H = left + cw * len(frames) + 10, top + ch * len(tr) + 40
    img = np.full((H, W, 3), 32, np.uint8)
    cols = {"measured": (90, 200, 90), "coast": (40, 150, 240), "model": (230, 150, 70)}
    for r, t in enumerate(tr):
        y = top + r * ch
        for o in t["obs"]:
            c = (o["f"] - f0) * cw + left
            img[y:y + ch - 1 if ch > 2 else y + ch, c:c + cw - 1] = cols[o["src"]]
        for o in (t.get("model") or {}).get("filled", []):
            c = (o["f"] - f0) * cw + left
            img[y:y + ch - 1 if ch > 2 else y + ch, c:c + cw - 1] = cols["model"]
    for i, f in enumerate(frames):
        if f % 5 == 0:
            x = left + i * cw
            cv2.line(img, (x, top - 6), (x, top + ch * len(tr)), (70, 70, 70), 1)
            _put(img, str(f), (x - 14, top - 12), 0.4, thick=1)
    _put(img, f"track x frame coverage ({len(tr)} tracks with >= {min_obs} measured frames)", (8, 20), 0.55, thick=1)
    yb = top + ch * len(tr) + 22
    for k, (name, col) in enumerate((("measured", cols["measured"]), ("coasted guess", cols["coast"]), ("master-curve fill", cols["model"]))):
        x = 10 + k * 190
        cv2.rectangle(img, (x, yb - 10), (x + 16, yb + 2), col, -1)
        _put(img, name, (x + 22, yb + 2), 0.45, thick=1)
    _write(dest, img)
    return len(tr)


def master_plot(res, dest, size=(1500, 520)):
    """Left: shared curve with every shard's normalised progress samples. Right: per-shard residual (px)."""
    W, H = size
    img = np.full((H, W, 3), 28, np.uint8)
    m = res.get("master")
    if not m:
        _put(img, "no master curve fitted", (20, 40))
        _write(dest, img)
        return
    x = np.array(m["x"]); s = np.array(m["s"])
    # panel A
    ax0, ay0, ax1, ay1 = 60, 50, 760, H - 60
    cv2.rectangle(img, (ax0, ay0), (ax1, ay1), (90, 90, 90), 1)
    mod = [t for t in res["tracks"] if t.get("model")]
    xmin = min(x.min(), min(o["f"] - t["model"]["tau"] for t in mod for o in t["obs"] if o["src"] == "measured"))
    xmax = max(x.max(), max(o["f"] - t["model"]["tau"] for t in mod for o in t["obs"] if o["src"] == "measured"))
    X = lambda v: int(ax0 + (v - xmin) / (xmax - xmin) * (ax1 - ax0))
    Y = lambda v: int(ay1 - (np.clip(v, -0.4, 1.4) + 0.4) / 1.8 * (ay1 - ay0))
    cv2.line(img, (ax0, Y(0)), (ax1, Y(0)), (70, 70, 70), 1); cv2.line(img, (ax0, Y(1)), (ax1, Y(1)), (70, 70, 70), 1)
    for t in mod:
        p = t["model"]
        d = np.array(p["d"]); n2 = float(d @ d)
        if n2 < 1 or p.get("s_cover", 1) < 0.15:
            continue
        a = np.array(p["a"])
        col = id_color(t["id"])
        for o in t["obs"]:
            if o["src"] != "measured":
                continue
            u = ((np.array([o["cx"], o["cy"]]) - a) @ d) / n2
            cv2.circle(img, (X(o["f"] - p["tau"]), Y(u)), 2, (150, 150, 150) if p["off_curve"] else col, -1, cv2.LINE_AA)
    cv2.polylines(img, [np.stack([[X(a_) for a_ in x], [Y(b_) for b_ in s]], 1).astype(np.int32)], False, (60, 60, 255), 3, cv2.LINE_AA)
    _put(img, "shared curve s(t - tau): dots are each shard's measured progress, red line is the fit", (ax0, 30), 0.5, thick=1)
    _put(img, "t - tau (frames)", ((ax0 + ax1) // 2 - 60, H - 20), 0.5, thick=1)
    # panel B
    bx0, by0, bx1, by1 = 830, 50, W - 20, H - 60
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (90, 90, 90), 1)
    rms = sorted(((t["model"]["rms_px"], t["model"]["off_curve"], t["id"]) for t in mod))
    top = max(r[0] for r in rms) if rms else 1
    top = max(top, 1.0)
    bw = max(1, (bx1 - bx0 - 4) // max(len(rms), 1))
    for i, (r, off, tid) in enumerate(rms):
        h = int(r / top * (by1 - by0 - 6))
        cv2.rectangle(img, (bx0 + 2 + i * bw, by1 - 2 - h), (bx0 + 2 + (i + 1) * bw - 1, by1 - 2), (70, 70, 230) if off else (90, 200, 90), -1)
    _put(img, f"residual per shard in px (median {res.get('master_median_rms_px', 0):.2f}); red = off the shared curve", (bx0, 30), 0.5, thick=1)
    _put(img, f"max {top:.1f} px", (bx0 + 6, by0 + 18), 0.45, thick=1)
    _write(dest, img)


def old_counts(store, frames, seg, min_px=160):
    """The previous recipe: connected regions per colour layer (white; black+navy as one dark layer) with at least min_px pixels."""
    names = [p["name"] for p in seg.palette]
    out = {}
    for f in frames:
        idx = seg.classify(store[f])
        white = idx == names.index("white") if "white" in names else np.zeros_like(idx, bool)
        dark = np.zeros_like(white)
        for nm in ("black", "navy"):
            if nm in names:
                dark |= idx == names.index(nm)
        cnt = {}
        for key, m in (("white", white), ("dark", dark)):
            k, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            cnt[key] = int((st[1:, 4] >= min_px).sum())
        out[f] = cnt
    return out


def old_vs_new(store, res, out, seg, f, dest, crop=None, min_px=160, min_area_new=160):
    """Same frame twice: left = old recipe (connected regions >= min_px), right = tracked blobs >= min_area_new."""
    names = [p["name"] for p in seg.palette]
    y0 = res["crop_y0"]
    idx = seg.classify(store[f])
    left = store[f].copy()
    n_old = 0
    for layer, members, col in (("white", ["white"], (0, 200, 0)), ("dark", ["black", "navy"], (0, 120, 255))):
        m = np.zeros(idx.shape, bool)
        for nm in members:
            m |= idx == names.index(nm)
        k, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for j in range(1, k):
            if st[j, 4] < min_px:
                continue
            n_old += 1
            x, y, w, h, _a = st[j]
            cs, _ = cv2.findContours((cc[y:y + h, x:x + w] == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for kk in cs:
                cv2.drawContours(left, [kk + [x, y + y0]], -1, col, 3, cv2.LINE_AA)
    right = store[f].copy()
    lab = _labels(out, f)
    n_new = 0
    for t in res["tracks"]:
        for o in t["obs"]:
            if o["f"] == f and o["src"] == "measured" and o["area"] >= min_area_new:
                n_new += 1
                m = (lab == o["bi"] + 1).astype(np.uint8)
                ys, xs = np.nonzero(m)
                x0, x1, ya, yb = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                cs, _ = cv2.findContours(m[ya:yb, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for kk in cs:
                    cv2.drawContours(right, [kk + [x0, ya + y0]], -1, id_color(t["id"]), 3, cv2.LINE_AA)
    if crop:
        x0, y0_, x1, y1 = crop
        left, right = left[y0_:y1, x0:x1], right[y0_:y1, x0:x1]
    w = 900
    sc = w / left.shape[1]
    left = cv2.resize(left, (w, int(left.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, (w, int(right.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    _put(left, f"F{f}  old recipe: {n_old} regions >= {min_px} px", (10, 30), 0.8)
    _put(right, f"F{f}  new: {n_new} tracked blobs >= {min_area_new} px", (10, 30), 0.8)
    _write(dest, np.hstack([left, right]))
    return n_old, n_new


def count_chart(frames, old, new_all, new_big, dest, size=(1200, 420)):
    W, H = size
    img = np.full((H, W, 3), 28, np.uint8)
    x0, y0, x1, y1 = 60, 40, W - 20, H - 50
    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 90, 90), 1)
    top = max(max(old), max(new_all), 1) * 1.08
    X = lambda i: int(x0 + i / max(len(frames) - 1, 1) * (x1 - x0))
    Y = lambda v: int(y1 - v / top * (y1 - y0))
    for series, col, name in ((old, (0, 160, 255), "old recipe: regions >= 160 px"), (new_big, (90, 200, 90), "new: tracked blobs >= 160 px"),
                              (new_all, (230, 150, 70), "new: all tracked blobs (incl. small, low confidence)")):
        cv2.polylines(img, [np.array([[X(i), Y(v)] for i, v in enumerate(series)], np.int32)], False, col, 2, cv2.LINE_AA)
    for k, (name, col) in enumerate((("old recipe: regions >= 160 px", (0, 160, 255)), ("new: tracked blobs >= 160 px", (90, 200, 90)),
                                     ("new: all tracked blobs (incl. small)", (230, 150, 70)))):
        _put(img, name, (x0 + 10 + k * 340, 28), 0.5, col, 1)
    for i, f in enumerate(frames):
        if f % 10 == 0:
            _put(img, str(f), (X(i) - 14, y1 + 20), 0.45, thick=1)
    for v in range(0, int(top), 50):
        cv2.line(img, (x0, Y(v)), (x1, Y(v)), (50, 50, 50), 1)
        _put(img, str(v), (8, Y(v) + 5), 0.4, thick=1)
    _write(dest, img)
