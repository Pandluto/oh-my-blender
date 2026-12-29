"""Entry points: run a frame range through segmentation, tracking and the master-curve fit."""
import hashlib
import json
import math
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

from .master import fit_master, predict, stitch_with_master
from .segment import Segmenter
from .group import group_tracks
from .track import stitch, track_clip

SCHEMA = "shards/1"


def load_config(path_or_dict):
    cfg = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text(encoding="utf8"))
    if "palette" not in cfg:
        raise ValueError("config needs a 'palette' list (see docs/shards.md)")
    return cfg


def read_frames(source, first, last, pattern="F{:04d}.png"):
    """Yield (frame_number, BGR image). source: folder of numbered PNGs, or a video file (frame index = number)."""
    source = Path(source)
    if source.is_dir():
        for n in range(first, last + 1):
            img = cv2.imread(str(source / pattern.format(n)))
            if img is None:
                raise FileNotFoundError(source / pattern.format(n))
            yield n, img
        return
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    for n in range(first, last + 1):
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {n} from {source}")
        yield n, img
    cap.release()


def _write_progress(out, **kw):
    if out is not None:
        (Path(out) / "progress.json").write_text(json.dumps(kw), encoding="utf8")


class FrameStore:
    """Lazy frame access by number (video seek or numbered PNGs); decoded frames stay in memory."""

    def __init__(self, source, first, last, pattern="F{:04d}.png"):
        self.source, self.first, self.last, self.pattern = Path(source), first, last, pattern
        self.cache = {}
        self.cap = None

    def __getitem__(self, n):
        if n not in self.cache:
            if self.source.is_dir():
                img = cv2.imread(str(self.source / self.pattern.format(n)))
            else:
                if self.cap is None:
                    self.cap = cv2.VideoCapture(str(self.source))
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
                ok, img = self.cap.read()
                img = img if ok else None
            if img is None:
                raise FileNotFoundError(f"frame {n} not readable from {self.source}")
            self.cache[n] = img
        return self.cache[n]

    def numbers(self):
        return list(range(self.first, self.last + 1))


def choose_anchor(store, seg, step=3, min_px=60):
    """Frame (sampled every `step`) with the most separate same-colour regions above min_px: the best place to start."""
    best, best_n = None, -1
    nums = store.numbers()
    for n in nums[::step]:
        idx = seg.classify(store[n])
        cnt = 0
        for c in seg.shard:
            k, _, st, _ = cv2.connectedComponentsWithStats((idx == c).astype(np.uint8), connectivity=4)
            cnt += int((st[1:, 4] >= min_px).sum())
        if cnt > best_n:
            best, best_n = n, cnt
    return best


def _cfg_key(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def analyze(frames, cfg, out=None, resume=True, anchor=None):
    """frames: FrameStore (or any mapping-like with numbers()). Returns the result dict and writes tracks.json
    plus labels/F####.png (blob index + 1 per pixel) when `out` is set."""
    t0 = time.time()
    cfg = load_config(cfg)
    seg = Segmenter(cfg["palette"], tuple(cfg.get("crop", (0, None))), cfg.get("exclude", ()), cfg.get("split"))
    fids = frames.numbers()
    cache = None
    if out is not None:
        out = Path(out)
        cache = out / "seg"
        key = cache / "config.key"
        if cache.exists() and (not resume or not key.exists() or key.read_text() != _cfg_key(cfg)):
            for f in cache.glob("*"):
                f.unlink()
        cache.mkdir(parents=True, exist_ok=True)
        key.write_text(_cfg_key(cfg))
        (out / "labels").mkdir(parents=True, exist_ok=True)
    done = [0]

    idx_cache = {}

    def cls_fn(n):
        if n not in idx_cache:
            idx_cache[n] = seg.classify(frames[n])
            if len(idx_cache) > 16:
                idx_cache.pop(next(iter(idx_cache)))
        return idx_cache[n]

    def seg_fn(n, hints):
        path = cache / f"F{n:04d}.pkl" if cache is not None else None
        if path is not None and path.exists():
            return pickle.loads(path.read_bytes())
        blobs, labels = seg.segment(frames[n], hints, cls_fn(n))
        labels = labels.astype(np.uint16)
        if path is not None:
            path.write_bytes(pickle.dumps((blobs, labels), protocol=4))
        return blobs, labels

    gray = {}
    flows = {}
    y0c, y1c = tuple(cfg.get("crop", (0, None)))

    def flow_fn(f0, f1):
        """Dense optical flow f0 -> f1 on the cropped frame (half resolution, scaled back). None if disabled."""
        if not cfg.get("flow", True):
            return None
        key = (f0, f1)
        if key not in flows:
            for n in (f0, f1):
                if n not in gray:
                    g = cv2.cvtColor(frames[n][y0c:y1c], cv2.COLOR_BGR2GRAY)
                    gray[n] = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            fl = cv2.calcOpticalFlowFarneback(gray[f0], gray[f1], None, 0.5, 4, 31, 3, 5, 1.1, 0)
            flows[key] = cv2.resize(fl, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) * 2.0
            if len(flows) > 12:
                flows.pop(next(iter(flows)))
        return flows[key]

    def progress(n):
        done[0] += 1
        _write_progress(out, stage="track", done=done[0], last_frame=n, seconds=round(time.time() - t0, 1))

    if anchor is None:
        anchor = choose_anchor(frames, seg)
    probe = frames[fids[0]]
    y0 = tuple(cfg.get("crop", (0, None)))[0] or 0
    y1 = tuple(cfg.get("crop", (0, None)))[1] or probe.shape[0]
    size = (probe.shape[1], y1 - y0)
    tracks, per = track_clip(seg_fn, fids, size, cfg.get("track"), anchor, progress, flow_fn, cls_fn)
    tracks = stitch(tracks, cfg.get("track"))
    t_track = time.time() - t0
    def pack(tracks):
        mt = []
        for t in tracks:
            m = [o for o in t.obs if o["src"] == "measured"]
            if m:
                mt.append({"id": t.id, "f": [o["f"] for o in m], "xy": [[o["cx"], o["cy"]] for o in m],
                           "theta": [o["theta"] for o in m], "logscale": [math.log(max(o["scale"], 1e-6)) for o in m],
                           "rot_ok": [o["rot_ok"] for o in m], "ok": [not o["border"] for o in m]})
        return mt

    fit = fit_master(pack(tracks), cfg.get("master"))
    if fit["master"] is not None and cfg.get("stitch_master", True):
        tracks = stitch_with_master(tracks, fit["master"], cfg.get("master"))
        fit = fit_master(pack(tracks), cfg.get("master"))
    master = fit["master"]
    grp, flick = group_tracks(tracks, cfg.get("group"))
    low_area = (cfg.get("split") or {}).get("low_area", 160)
    out_tracks = []
    for t in tracks:
        m = [o for o in t.obs if o["src"] == "measured"]
        if not m:
            continue
        xy = np.array([[o["cx"], o["cy"]] for o in m])
        travel = float(np.hypot(*(xy.max(0) - xy.min(0))))
        areas = [o["area"] for o in m]
        rec = {"id": t.id, "class": cfg["palette"][t.cls]["name"], "first": m[0]["f"], "last": m[-1]["f"],
               "n_measured": len(m), "n_coast": sum(o["src"] == "coast" for o in t.obs),
               "group": grp[t.id], "flicker": flick[t.id],
               "median_area": float(np.median(areas)), "low_conf": bool(np.median(areas) < low_area or len(m) < 3),
               "static": bool(len(m) >= 5 and travel < cfg.get("static_px", 3.0)), "travel_px": travel,
               "obs": [{"f": o["f"], "cx": round(o["cx"], 2), "cy": round(o["cy"] + y0, 2), "theta": round(o["theta"], 4),
                        "scale": round(o["scale"], 4), "area": int(o["area"]), "iou": round(o["iou"], 3), "src": o["src"], "bi": o["bi"]}
                       for o in t.obs]}
        p = fit["shards"].get(t.id)
        if p and master is not None:
            have = {o["f"] for o in m}
            gaps = [f for f in range(m[0]["f"], m[-1]["f"] + 1) if f not in have]
            pr = predict(master, p, gaps) if gaps else np.zeros((0, 2))
            rec["model"] = {"tau": round(p["tau"], 3), "a": [round(v, 2) for v in p["a"]], "d": [round(v, 2) for v in p["d"]],
                            "rms_px": round(p["rms_px"], 2), "s_cover": round(p["s_cover"], 3), "max_px": round(p["max_px"], 2), "off_curve": p["off_curve"],
                            "rot": p.get("rot"), "scale": p.get("scale"),
                            "filled": [{"f": f, "cx": round(float(x), 2), "cy": round(float(y + y0), 2), "src": "model"} for f, (x, y) in zip(gaps, pr)]}
        out_tracks.append(rec)
    per_frame = []
    for fid in fids:
        meas = [t for t in out_tracks for o in t["obs"] if o["f"] == fid and o["src"] == "measured"]
        gsum = {}
        for t in out_tracks:
            for o in t["obs"]:
                if o["f"] == fid and o["src"] == "measured" and not t["flicker"]:
                    gsum.setdefault((t["class"], t["group"]), 0)
                    gsum[(t["class"], t["group"])] += o["area"]
        by_class = {}
        for (cl, _g), ar in gsum.items():
            if ar >= low_area:
                by_class[cl] = by_class.get(cl, 0) + 1
        per_frame.append({"f": fid, "blobs": len(per[fid][0]), "tracked": len(meas),
                          "tracked_moving": sum(not t["static"] for t in meas), "groups_by_class": by_class,
                          "flicker": sum(t["flicker"] for t in meas)})
    result = {"schema": SCHEMA, "frames": fids, "anchor": anchor, "size": [probe.shape[1], probe.shape[0]], "crop_y0": y0,
              "palette": cfg["palette"], "tracks": out_tracks, "per_frame": per_frame,
              "master": master.to_json() if master is not None else None,
              "master_median_rms_px": fit["median_rms"], "n_in_fit": len(fit["used"]),
              "seconds": round(time.time() - t0, 1)}
    result["_blobs"] = per          # in-memory only; not written to JSON
    if out is not None:
        for n, (bl, lab) in per.items():
            cv2.imwrite(str(out / "labels" / f"F{n:04d}.png"), lab.astype(np.uint16))
        (out / "tracks.json").write_text(json.dumps({k: v for k, v in result.items() if k != "_blobs"}), encoding="utf8")
        _write_progress(out, stage="done", seconds=result["seconds"])
    return result


def run(source, first, last, cfg, out, pattern="F{:04d}.png", resume=True):
    return analyze(FrameStore(source, first, last, pattern), load_config(cfg), out, resume)
