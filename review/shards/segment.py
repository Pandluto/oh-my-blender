"""Per-frame shard segmentation: colour layers, then split touching same-colour shards.

Pure NumPy + OpenCV. Colours are OpenCV 8-bit Lab (L, a, b all 0..255) so a palette can be
sampled straight from a frame (`palette_from_frames`) and written to a JSON config.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_SPLIT = {
    "h_abs": 1.2,      # a saddle shallower than this many pixels of distance never splits
    "h_rel": 0.38,     # ... or shallower than this fraction of the smaller shard's half-width
    "peak_win": 5,     # window used to find distance-transform peaks
    "min_area": 12,    # smaller regions are dropped (never lowered by "smallness" alone)
    "low_area": 160,   # below this a blob is reported with low confidence instead of being dropped
    "cover_min": 0.6,  # a predicted mask seeds a carve when this share of it lies inside the region
    "retry": 1,        # carve attempts; after a failed one the seeds that did not hold may be dropped and tried again
    "clip": True,      # a carved piece may not extend past its predicted mask grown by clip_px + clip_rel * sqrt(area)
    "clip_px": 4,
    "clip_rel": 0.25,
    "hint_min": 80,    # predicted masks smaller than this never seed a carve
}


@dataclass
class Blob:
    cls: int
    area: int
    cx: float
    cy: float
    x: int
    y: int
    w: int
    h: int
    theta: float          # principal axis angle, radians, in (-pi/2, pi/2]
    elong: float          # sqrt(major/minor eigenvalue), >= 1
    solidity: float
    mean_bgr: tuple
    mask: np.ndarray = field(repr=False, default=None)   # uint8, cropped to bbox
    low: bool = False
    border: bool = False
    split: bool = False   # produced by splitting a larger same-colour region
    hint: int = None      # id of the track whose predicted mask carved this blob out of a merged region


def flood(dt, markers):
    """Marker flood over a distance map, highest ground first (a watershed on -dt).

    OpenCV's own watershed follows colour gradients, not heights, so a marker in a thin neck can swallow a whole
    shard; this one admits pixels level by level and lets neighbouring labels grow into each new level.
    """
    lab = markers.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    top = int(np.ceil(dt.max()))
    for level in range(top, 0, -1):
        allowed = dt > level - 1
        while True:
            grown = cv2.dilate(lab, kernel)
            new = (lab == 0) & allowed & (grown > 0)
            if not new.any():
                break
            lab[new] = grown[new]
    return lab.astype(np.int32)


@dataclass
class Hint:
    """A predicted mask for a shard that was already tracked. Coordinates are in the cropped frame."""
    cls: int
    mask: np.ndarray
    x: int
    y: int
    tid: int


def palette_from_frames(frames, k=8, step=37, seed=1):
    """Suggest palette centres by k-means in Lab. Returns [(lab, fraction)] sorted by size."""
    px = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB).reshape(-1, 3)[::step] for f in frames]
    px = np.vstack(px).astype(np.float32)
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.5)
    _, lab, c = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.ravel(), minlength=k)
    return [(c[i].round(1).tolist(), float(cnt[i] / len(px))) for i in np.argsort(-cnt)]


class Segmenter:
    """palette: list of {"name", "lab": [L,a,b], "tol": float, "shard": bool}.

    Every pixel goes to the nearest palette entry if it is within that entry's tol, else to no
    class (anti-aliased halo, unknown colours). Only entries with shard=true produce blobs.
    """

    def __init__(self, palette, crop=(0, None), exclude=(), split=None):
        self.palette = palette
        self.centres = np.array([p["lab"] for p in palette], np.float32)
        self.tols = np.array([p.get("tol", 12.0) for p in palette], np.float32)
        self.shard = [i for i, p in enumerate(palette) if p.get("shard")]
        self.crop = crop
        self.exclude = [tuple(r) for r in exclude]       # x0,y0,x1,y1 in full-frame pixels
        self.split = dict(DEFAULT_SPLIT, **(split or {}))
        self.cls_split = {i: p.get("split", {}) for i, p in enumerate(palette)}
        self.cls_fill = {i: p.get("fill_holes", False) for i, p in enumerate(palette)}

    def _index(self, name):
        return [p["name"] for p in self.palette].index(name)

    # -- colour layers -------------------------------------------------------------------
    def classify(self, bgr):
        y0, y1 = self.crop
        roi = bgr[y0:y1]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        h, w = lab.shape[:2]
        best = np.full((h, w), 1e9, np.float32)
        idx = np.full((h, w), -1, np.int8)
        for i, c in enumerate(self.centres):
            d = np.sqrt(((lab - c) ** 2).sum(-1))
            ok = (d < self.tols[i]) & (d < best)
            best[ok] = d[ok]
            idx[ok] = i
        # blur and anti-aliasing: a pixel on the straight line between a shard colour and the ground colour,
        # at least `mix_t` of the way to the shard colour, still belongs to the shard
        for i, p in enumerate(self.palette):
            if not p.get("mix"):
                continue
            g = self.centres[self._index(p["mix"])]
            v = self.centres[i] - g
            vv = float((v * v).sum())
            if vv < 1.0:
                continue
            d = lab - g
            t = (d @ v) / vv
            r = np.sqrt(np.maximum(((d - t[..., None] * v) ** 2).sum(-1), 0))
            ok = (idx < 0) & (t >= p.get("mix_t", 0.55)) & (t <= 1.15) & (r < p.get("mix_tol", 8.0))
            idx[ok] = i
        for x0, ya, x1, yb in self.exclude:
            idx[max(ya - y0, 0):max(yb - y0, 0), max(x0, 0):x1] = -1
        return idx

    # -- splitting -----------------------------------------------------------------------
    @staticmethod
    def fill_holes(m):
        """Mask with every enclosed hole filled (reflections and other-colour specks inside a shard)."""
        pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        ff = (pad == 0).astype(np.uint8)
        flood_mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
        cv2.floodFill(ff, flood_mask, (0, 0), 2)
        return (ff != 2).astype(np.uint8)[1:-1, 1:-1]

    def split_region(self, m, c=None):
        """m: uint8 0/1 cropped mask of one connected component. Returns int32 labels (0 = bg).

        A colour can set "split" overrides and "fill_holes" in its palette entry: with fill_holes the distance map is
        built on the shape with its holes filled, so a reflection or speck inside a shard cannot cut the shard in two.
        """
        s = dict(self.split, **self.cls_split.get(c, {}))
        orig = m
        if self.cls_fill.get(c):
            m = self.fill_holes(m)
        pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(pad, cv2.DIST_L2, 5)
        win = s["peak_win"]
        peaks = ((dt >= cv2.dilate(dt, np.ones((win, win), np.uint8))) & (pad > 0) & (dt >= 1.0)).astype(np.uint8)
        k, mk = cv2.connectedComponents(peaks, connectivity=8)
        if k <= 2:
            return orig.astype(np.int32)
        markers = flood(dt, mk.astype(np.int32))
        peak = np.zeros(k, np.float32)
        np.maximum.at(peak, markers[markers > 0], dt[markers > 0])
        # saddle height between neighbouring regions
        pairs = {}
        for a, b, da, db in (
            (markers[:, :-1], markers[:, 1:], dt[:, :-1], dt[:, 1:]),
            (markers[:-1, :], markers[1:, :], dt[:-1, :], dt[1:, :]),
        ):
            sel = (a != b) & (a > 0) & (b > 0)
            if not sel.any():
                continue
            lo = np.minimum(a[sel], b[sel]); hi = np.maximum(a[sel], b[sel])
            sad = np.minimum(da[sel], db[sel])
            key = lo.astype(np.int64) * k + hi
            order = np.argsort(key)
            key, sad = key[order], sad[order]
            cut = np.flatnonzero(np.diff(key)) + 1
            for seg_key, seg_val in zip(key[np.r_[0, cut]], np.maximum.reduceat(sad, np.r_[0, cut])):
                pairs[int(seg_key)] = max(pairs.get(int(seg_key), 0.0), float(seg_val))
        parent = list(range(k))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        peak = peak.tolist()
        while True:
            best, bestkey = None, None
            agg = {}
            for key, sad in pairs.items():
                a, b = root(key // k), root(key % k)
                if a == b:
                    continue
                kk = (min(a, b), max(a, b))
                agg[kk] = max(agg.get(kk, 0.0), sad)
            for (a, b), sad in agg.items():
                low = min(peak[a], peak[b])
                depth = low - sad
                thr = max(s["h_abs"], s["h_rel"] * low)
                if depth < thr:
                    ratio = depth / max(thr, 1e-6)
                    if best is None or ratio < best:
                        best, bestkey = ratio, (a, b)
            if bestkey is None:
                break
            a, b = bestkey
            parent[b] = a
            peak[a] = max(peak[a], peak[b])
        lut = np.array([root(i) for i in range(k)], np.int32)
        lut[0] = 0
        out = lut[markers]
        out *= pad.astype(np.int32)
        return out[1:-1, 1:-1] * orig.astype(np.int32)

    # -- main entry ----------------------------------------------------------------------
    def segment(self, bgr, hints=(), idx=None):
        """Returns (blobs, labels): labels is int32 over the cropped rows, 0 = no blob, i+1 = blobs[i].

        hints: [Hint] predicted masks of already-tracked shards (crop coordinates). Where one same-colour
        region holds two or more of them, they carve it up (motion beats shape when pieces touch).
        """
        idx = self.classify(bgr) if idx is None else idx
        h, w = idx.shape
        labels = np.zeros((h, w), np.int32)
        blobs = []
        s = self.split

        def add(c, pm, x, y, was_split, hint=None):
            b = self._blob(c, pm, x, y, w, h, was_split)
            if b is None:
                return
            b.hint = hint
            blobs.append(b)
            bh_, bw_ = pm.shape
            sl = labels[y:y + bh_, x:x + bw_]
            sl[pm > 0] = len(blobs)

        for c in self.shard:
            s = dict(self.split, **self.cls_split.get(c, {}))
            m = (idx == c).astype(np.uint8)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            chints = [k for k in hints if k.cls == c]
            for j in range(1, n):
                x, y, bw, bh, area = stats[j]
                if area < s["min_area"]:
                    continue
                sub = (cc[y:y + bh, x:x + bw] == j).astype(np.uint8)
                inside = [k for k in chints if self._covered(k, sub, x, y) >= s.get("cover_min", 0.8)] if chints else []
                inside = [k for k in inside if int(k.mask.sum()) >= s.get("hint_min", 80)]
                done = False
                for _ in range(int(s.get("retry", 1))):
                    if len(inside) < 2:
                        break
                    pieces = self._carve(sub, inside, x, y)
                    bad = self._implausible(pieces, inside, x, y)
                    if not bad:
                        for pm, px, py, tid in pieces:
                            add(c, pm, px, py, True, tid)
                        done = True
                        break
                    inside = [k for k in inside if k.tid not in bad]       # drop the seeds that did not hold, try again
                if done:
                    continue
                if area >= 60:
                    parts = self.split_region(sub, c)
                    ids = np.unique(parts[parts > 0])
                else:
                    parts, ids = sub, np.array([1])
                for pid in ids:
                    add(c, (parts == pid).astype(np.uint8), x, y, len(ids) > 1)
        return blobs, labels

    def _implausible(self, pieces, hints, ox, oy):
        """Track ids whose carved piece does not resemble the mask it was predicted from (area 0.45..2.2x, IoU >= 0.4)."""
        by = {k.tid: k for k in hints}
        bad = set()
        for pm, _, _, tid in pieces:
            if tid is None:
                continue
            k = by[tid]
            ka = float(k.mask.sum())
            a = float(pm.sum())
            x0, y0 = max(k.x, ox), max(k.y, oy)
            x1, y1 = min(k.x + k.mask.shape[1], ox + pm.shape[1]), min(k.y + k.mask.shape[0], oy + pm.shape[0])
            inter = 0.0
            if x1 > x0 and y1 > y0:
                inter = float((k.mask[y0 - k.y:y1 - k.y, x0 - k.x:x1 - k.x] & pm[y0 - oy:y1 - oy, x0 - ox:x1 - ox]).sum())
            if not (0.45 <= a / max(ka, 1.0) <= 2.2) or inter / (ka + a - inter) < 0.4:
                bad.add(tid)
        # a hinted piece that came out empty is bad too
        got = {tid for _, _, _, tid in pieces if tid is not None}
        bad |= {k.tid for k in hints if k.tid not in got}
        return bad

    @staticmethod
    def _covered(k, sub, ox, oy):
        """Share of hint k's pixels that lie inside the component mask `sub` (placed at ox, oy)."""
        x0, y0 = max(k.x, ox), max(k.y, oy)
        x1, y1 = min(k.x + k.mask.shape[1], ox + sub.shape[1]), min(k.y + k.mask.shape[0], oy + sub.shape[0])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        a = k.mask[y0 - k.y:y1 - k.y, x0 - k.x:x1 - k.x]
        b = sub[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        return float((a & b).sum()) / max(int(k.mask.sum()), 1)

    def _carve(self, sub, hints, ox, oy):
        """Split `sub` using predicted masks as seeds. Yields (mask, x, y, track id); leftovers get id None."""
        H_, W_ = sub.shape
        markers = np.zeros((H_ + 2, W_ + 2), np.int32)
        union = np.zeros((H_, W_), np.uint8)
        grow = 0
        for n, k in enumerate(hints, 1):
            full = np.zeros((H_, W_), np.uint8)
            x0, y0 = max(k.x, ox), max(k.y, oy)
            x1, y1 = min(k.x + k.mask.shape[1], ox + W_), min(k.y + k.mask.shape[0], oy + H_)
            full[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = k.mask[y0 - k.y:y1 - k.y, x0 - k.x:x1 - k.x]
            full &= sub
            if not full.any():
                continue
            dt = cv2.distanceTransform(full, cv2.DIST_L2, 3)
            core = (dt >= 0.5 * dt.max()) & (full > 0)
            markers[1:-1, 1:-1][core] = n
            union |= full
            grow = max(grow, 2 + int(0.12 * np.sqrt(full.sum())))
        near = cv2.dilate(union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        pad = cv2.copyMakeBorder(sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dtc = cv2.distanceTransform(pad, cv2.DIST_L2, 3)
        # pieces of the region that no predicted mask explains get their own seed from the distance map
        nxt = len(hints) + 1
        pk = ((dtc >= cv2.dilate(dtc, np.ones((5, 5), np.uint8))) & (pad > 0) & (dtc >= max(3.0, 0.12 * dtc.max()))).astype(np.uint8)
        pk[1:-1, 1:-1][near > 0] = 0
        kk, pm_ = cv2.connectedComponents(pk, connectivity=8)
        for q in range(1, kk):
            markers[pm_ == q] = nxt + q - 1
        n_all = nxt + kk - 2
        markers[pad == 0] = 0
        markers = flood(dtc, markers)
        markers = markers[1:-1, 1:-1]
        out = []
        taken = np.zeros((H_, W_), np.uint8)
        for n in range(1, n_all + 1):
            pm = (markers == n).astype(np.uint8)
            if n <= len(hints) and self.split.get("clip", True):
                # a piece may not run far past the mask it was predicted from; the excess is left for new pieces
                k = hints[n - 1]
                r = int(round(self.split.get("clip_px", 4) + self.split.get("clip_rel", 0.15) * np.sqrt(k.mask.sum())))
                lim = np.zeros((H_, W_), np.uint8)
                x0, y0 = max(k.x - r, ox), max(k.y - r, oy)
                x1, y1 = min(k.x + k.mask.shape[1] + r, ox + W_), min(k.y + k.mask.shape[0] + r, oy + H_)
                if x1 > x0 and y1 > y0:
                    big = cv2.dilate(cv2.copyMakeBorder(k.mask, r, r, r, r, cv2.BORDER_CONSTANT, value=0),
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                    bx, by = k.x - r, k.y - r
                    lim[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = big[y0 - by:y1 - by, x0 - bx:x1 - bx]
                pm = pm & lim
            taken |= pm
            if pm.sum() >= self.split["min_area"]:
                out.append((pm, ox, oy, hints[n - 1].tid if n <= len(hints) else None))
        rest = (sub > 0) & (taken == 0)
        if rest.any() and self.split.get("clip", True):
            kr, lr = cv2.connectedComponents(rest.astype(np.uint8), connectivity=4)
            seeded_ids = {m[3] for m in out}
            have = {id(m) for m in out}
            # leftovers that belonged to an unseeded piece were already emitted; only add those cut off by clipping
            for q in range(1, kr):
                pm = (lr == q).astype(np.uint8)
                if pm.sum() >= self.split["min_area"]:
                    dup = any(m[3] is None and (m[0] & pm).any() for m in out)
                    if not dup:
                        out.append((pm, ox, oy, None))
        return out

    def _blob(self, c, pm, ox, oy, W, H, was_split):
        ys, xs = np.nonzero(pm)
        if len(xs) < self.split["min_area"]:
            return None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        mask = pm[y0:y1, x0:x1].copy()
        area = int(mask.sum())
        mom = cv2.moments(mask, binaryImage=True)
        cx = mom["m10"] / mom["m00"] + x0 + ox
        cy = mom["m01"] / mom["m00"] + y0 + oy
        mu20, mu02, mu11 = mom["mu20"] / mom["m00"], mom["mu02"] / mom["m00"], mom["mu11"] / mom["m00"]
        theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
        tr, det = mu20 + mu02, mu20 * mu02 - mu11 ** 2
        disc = np.sqrt(max(tr * tr / 4 - det, 0))
        l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-3)
        elong = float(np.sqrt(l1 / l2))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = sum(cv2.contourArea(cv2.convexHull(k)) for k in cnts) or 1.0
        solidity = float(min(area / hull, 1.0))
        bw, bh = x1 - x0, y1 - y0
        border = (x0 + ox == 0) or (y0 + oy == 0) or (x1 + ox >= W) or (y1 + oy >= H)
        return Blob(cls=c, area=area, cx=float(cx), cy=float(cy), x=int(x0 + ox), y=int(y0 + oy), w=int(bw), h=int(bh),
                    theta=float(theta), elong=elong, solidity=solidity, mean_bgr=tuple(self.palette[c].get("bgr", (0, 0, 0))),
                    mask=mask, low=area < self.split["low_area"], border=bool(border), split=was_split)
