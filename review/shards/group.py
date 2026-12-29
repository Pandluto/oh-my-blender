"""Grouping of fragments that belong together, and flagging of one-frame flicker.

Colour segmentation cuts one visible shape into several blobs when something is drawn over it (a reflection, a
highlight, another shard lying on top). Those fragments keep touching and keep the same relative position for as
long as they are seen. Two tracks of the same colour are put in one group when, over the frames where both are
measured,

  * they are adjacent (masks within `gap` px of each other) in at least `adj_frac` of those frames, and
  * at least one of them is a fragment (median area below `frag_area`), and
  * the vector between their centroids hardly changes (std below `rel_px + rel_rel * sqrt(smaller area)`).

Independent shards that happen to touch for a moment do not pass the second test unless they also fly in lockstep.
Groups are only labels on the tracks; the tracks themselves are not changed.
"""
import cv2
import numpy as np

DEFAULT_GROUP = {"min_common": 4, "gap": 3, "adj_frac": 0.75, "rel_px": 1.5, "rel_rel": 0.10, "max_centroid": 420,
                 "flicker_max_obs": 1, "frag_area": 400}


def _adjacent(a, b, gap):
    """Do blob masks a and b come within `gap` px of each other?"""
    x0, y0 = min(a.x, b.x) - gap, min(a.y, b.y) - gap
    x1 = max(a.x + a.mask.shape[1], b.x + b.mask.shape[1]) + gap
    y1 = max(a.y + a.mask.shape[0], b.y + b.mask.shape[0]) + gap
    if a.x - gap > b.x + b.mask.shape[1] or b.x - gap > a.x + a.mask.shape[1]:
        return False
    if a.y - gap > b.y + b.mask.shape[0] or b.y - gap > a.y + a.mask.shape[0]:
        return False
    ca = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cb = np.zeros_like(ca)
    ca[a.y - y0:a.y - y0 + a.mask.shape[0], a.x - x0:a.x - x0 + a.mask.shape[1]] = a.mask
    cb[b.y - y0:b.y - y0 + b.mask.shape[0], b.x - x0:b.x - x0 + b.mask.shape[1]] = b.mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    return bool((cv2.dilate(ca, k) & cb).any())


def group_tracks(tracks, cfg=None):
    """tracks: list of Track. Returns ({track id: group id}, {track id: flicker bool})."""
    c = dict(DEFAULT_GROUP, **(cfg or {}))
    meas = {}
    for t in tracks:
        meas[t.id] = {o["f"]: o for o in t.obs if o["src"] == "measured" and o.get("_blob") is not None}
    ids = [t.id for t in tracks if meas[t.id]]
    cls = {t.id: t.cls for t in tracks}
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_frame = {}
    for i in ids:
        for f in meas[i]:
            by_frame.setdefault(f, []).append(i)
    pairs = set()
    for f, lst in by_frame.items():
        for ai in range(len(lst)):
            for bi in range(ai + 1, len(lst)):
                a, b = lst[ai], lst[bi]
                if cls[a] != cls[b]:
                    continue
                oa, ob = meas[a][f], meas[b][f]
                if np.hypot(oa["cx"] - ob["cx"], oa["cy"] - ob["cy"]) <= c["max_centroid"]:
                    pairs.add((min(a, b), max(a, b)))
    for a, b in sorted(pairs):
        common = sorted(set(meas[a]) & set(meas[b]))
        if len(common) < c["min_common"]:
            continue
        samp = common if len(common) <= 8 else [common[int(k)] for k in np.linspace(0, len(common) - 1, 8)]
        adj = sum(_adjacent(meas[a][f]["_blob"], meas[b][f]["_blob"], c["gap"]) for f in samp)
        if adj < c["adj_frac"] * len(samp):
            continue
        d = np.array([[meas[b][f]["cx"] - meas[a][f]["cx"], meas[b][f]["cy"] - meas[a][f]["cy"]] for f in common])
        spread = float(np.sqrt(d.var(0).sum()))
        small = min(np.median([meas[a][f]["area"] for f in common]), np.median([meas[b][f]["area"] for f in common]))
        if small >= c["frag_area"]:       # two sizeable shapes are never fragments of each other
            continue
        if spread <= c["rel_px"] + c["rel_rel"] * float(np.sqrt(small)):
            parent[find(a)] = find(b)
    grp = {i: find(i) for i in ids}
    flicker = {i: len(meas[i]) <= c["flicker_max_obs"] for i in ids}
    return grp, flicker
