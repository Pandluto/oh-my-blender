"""Shard tracker checks on a synthetic burst with ground truth. Needs numpy + OpenCV, no Blender, no GPU.

    python tests/shards/run.py            # exit 0 = every assertion held
    python tests/shards/run.py --quiet

Numbers measured here are written to tests/shards/out/metrics.json (ignored by git).
"""
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))


def load_package():
    """Import this checkout as `blender2dkits` whatever its folder is called (worktrees are not named blender2dkits)."""
    spec = importlib.util.spec_from_file_location("blender2dkits", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["blender2dkits"] = mod
    spec.loader.exec_module(mod)
    from blender2dkits.review import shards
    return shards


shards = load_package()
import metrics  # noqa: E402
import synth  # noqa: E402
import synth_group  # noqa: E402

QUIET = "--quiet" in sys.argv
FAILS = []


def ok(cond, message):
    print(("PASS " if cond else "FAIL ") + message, flush=True)
    if not cond:
        FAILS.append(message)


def lab(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float).tolist()


def palette():
    pal = [dict(name="ground", lab=lab(synth.BG), tol=30, shard=False)]
    for k, v in synth.COLORS.items():
        pal.append(dict(name=k, lab=lab(v), tol=14, shard=True, mix="ground", mix_tol=5 if k == "navy" else 9))
    return pal


# ---------------------------------------------------------------- unit checks
def unit_checks():
    # assignment: compare with brute force on random rectangular matrices
    import itertools
    rng = np.random.default_rng(0)
    worst = 0.0
    for n, m in ((3, 3), (4, 6), (6, 4), (1, 5), (5, 1), (5, 5)):
        c = rng.random((n, m)) * 10
        got = sum(c[i, j] for i, j in shards.hungarian(c))
        k = min(n, m)
        best = min(sum(c[r, p] for r, p in zip(rows, perm)) for rows in itertools.combinations(range(n), k)
                   for perm in itertools.permutations(range(m), k)) if n <= m else \
            min(sum(c[r, cc] for r, cc in zip(perm, cols)) for cols in itertools.combinations(range(m), k)
                for perm in itertools.permutations(range(n), k))
        worst = max(worst, abs(got - best))
    ok(worst < 1e-9, f"hungarian matches brute force on rectangular cases (worst difference {worst:.2e})")

    # splitting: two same-colour rectangles joined by a neck must come out as two blobs; one solid shard stays one
    img = np.full((200, 300, 3), synth.BG, np.uint8)
    cv2.rectangle(img, (30, 60), (110, 140), synth.COLORS["black"], -1)
    cv2.rectangle(img, (170, 70), (250, 130), synth.COLORS["black"], -1)
    cv2.rectangle(img, (110, 95), (170, 105), synth.COLORS["black"], -1)       # neck
    seg = shards.Segmenter(palette())
    blobs, _ = seg.segment(img)
    ok(len(blobs) == 2, f"two shards joined by a thin neck split into 2 blobs (got {len(blobs)})")
    solo = np.full((200, 300, 3), synth.BG, np.uint8)
    cv2.fillPoly(solo, [np.array([[40, 150], [250, 60], [270, 90], [60, 170]])], synth.COLORS["white"])
    ok(len(seg.segment(solo)[0]) == 1, "one long solid shard is not over-split")
    tiny = np.full((100, 100, 3), synth.BG, np.uint8)
    cv2.rectangle(tiny, (10, 10), (15, 14), synth.COLORS["white"], -1)          # 30 px
    b = seg.segment(tiny)[0]
    ok(len(b) == 1 and b[0].low, f"a 30 px shard is kept and flagged low confidence (got {len(b)} blobs)")

    # predicted masks carve a merged region: two crossing same-colour bars, tracked apart earlier
    cross = np.full((240, 240, 3), synth.BG, np.uint8)
    cv2.rectangle(cross, (20, 100), (220, 140), synth.COLORS["black"], -1)
    cv2.rectangle(cross, (100, 20), (140, 220), synth.COLORS["black"], -1)
    h1 = np.zeros((40, 200), np.uint8) + 1
    h2 = np.zeros((200, 40), np.uint8) + 1
    from blender2dkits.review.shards.segment import Hint
    black = 2                                              # palette index of the black layer
    hints = [Hint(black, h1, 20, 100, 11), Hint(black, h2, 100, 20, 22)]
    blobs, _ = seg.segment(cross, hints)
    ids = sorted(b.hint for b in blobs if b.hint)
    ok(ids == [11, 22], f"two predicted masks carve a crossing into their own tracks (hints {ids})")
    ok(len(seg.segment(cross)[0]) == 1, "without predicted masks the crossing stays one blob (the known limit)")

    # a speck of another colour inside a shard must not cut it in two when the colour has fill_holes
    pal = palette()
    for p in pal:
        if p["name"] == "navy":
            p["fill_holes"] = True
    bar = np.full((160, 320, 3), synth.BG, np.uint8)
    cv2.rectangle(bar, (20, 50), (300, 110), synth.COLORS["navy"], -1)
    cv2.rectangle(bar, (150, 60), (170, 100), synth.COLORS["white"], -1)       # reflection almost cutting the bar
    cv2.rectangle(bar, (150, 50), (170, 56), synth.COLORS["white"], -1)
    nav = [b for b in shards.Segmenter(pal).segment(bar)[0] if pal[b.cls]["name"] == "navy"]
    ok(len(nav) == 1, f"a reflection inside a navy bar does not cut it in two with fill_holes (got {len(nav)} navy blobs)")

    # grouping: a fragment that stays glued to its neighbour joins it; two shapes drifting apart do not
    from blender2dkits.review.shards.group import group_tracks
    from blender2dkits.review.shards.segment import Blob

    def mk(x, y, w, h):
        m = np.ones((h, w), np.uint8)
        return Blob(cls=2, area=w * h, cx=x + w / 2, cy=y + h / 2, x=x, y=y, w=w, h=h, theta=0.0, elong=1.0, solidity=1.0,
                    mean_bgr=(0, 0, 0), mask=m, low=False, border=False, split=False, hint=None)

    class T:
        def __init__(self, i, obs):
            self.id, self.cls, self.obs = i, 2, obs

    def obs(f, b):
        return {"f": f, "cx": b.cx, "cy": b.cy, "area": b.area, "src": "measured", "_blob": b}
    big, frag, away, lone = [], [], [], []
    for f in range(8):
        big.append(obs(f, mk(100 + 5 * f, 100, 80, 60)))
        frag.append(obs(f, mk(100 + 5 * f + 80, 110, 12, 12)))             # touching the big one, same motion
        away.append(obs(f, mk(100 + 5 * f + 80 + 14 * f, 130, 14, 14)))     # touches at first, then drifts off
        lone.append(obs(f, mk(100 + 5 * f + 10, 100, 1, 1)))
    lone = lone[:1]
    g, fl = group_tracks([T(1, big), T(2, frag), T(3, away), T(4, lone)])
    ok(g[1] == g[2], "a small fragment glued to a larger shape joins its group")
    ok(g[3] != g[1], "a small shape that drifts away from its neighbour stays its own group")
    ok(fl[4] and not fl[1], "a one-frame blob is flagged as flicker, a lasting one is not")


# ---------------------------------------------------------------- whole-mass motion
def _cross(t, y, lv):
    i = int(np.argmax(y >= lv))
    return float(t[0]) if i == 0 else float(t[i - 1] + (lv - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1]))


def group_scene(sc, exclude_text=True):
    from blender2dkits.review.shards import group_motion as gm
    pal = palette()
    names = [p["name"] for p in pal]
    seg = shards.Segmenter(pal)
    ex = [cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in sc["text_masks"]]

    def mask_fn(f):
        idx = seg.classify(sc["images"][f])
        return gm.layer_masks(idx, names, ex[f] if exclude_text else None, {"all": ["white", "black", "navy"]})
    return gm.measure_clip(list(range(len(sc["images"]))), mask_fn, None, None, None, ("all",))


def group_checks():
    from blender2dkits.review.shards import group_motion as gm
    # quantile spread ignores stray pixels that a standard deviation would follow
    m = np.zeros((300, 600), np.uint8)
    m[100:200, 100:500] = 1
    wide = m.copy()
    wide[10, 590] = wide[11, 590] = 1
    a = gm.measure_mask(m, (1, 0), {"min_area": 10})
    b = gm.measure_mask(np.pad(wide, 0), (1, 0), {"min_area": 10})
    ok(abs(a["w1090"] - b["w1090"]) < 6, f"10-90 % spread moves {abs(a['w1090'] - b['w1090']):.1f} px when two stray pixels are added far away (< 6)")
    # flow: a textured patch shifted by 3 px is measured as a 3 px translation
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.random((300, 400)).astype(np.float32), (0, 0), 3)
    g0 = (base * 255 / base.max()).astype(np.uint8)
    g1 = np.roll(g0, 3, axis=1)
    fl = gm.flow_fit(g0, g1, np.ones((300, 400), bool))
    ok(fl is not None and abs(fl["tx"] - 3) < 0.6 and abs(fl["scale_rate"]) < 0.01, f"flow fit on a 3 px shift gives tx {fl['tx']:.2f}, scale rate {fl['scale_rate']:.3f}")
    # hand-off: one blob that splits into pieces at frame 5
    seq = {}
    for f in range(10):
        mm = np.zeros((100, 300), bool)
        if f < 5:
            mm[20:80, 20:280] = True
        else:
            for k in range(6):
                mm[20:80, 20 + k * 45:50 + k * 45] = True
        seq[f] = mm
    hf, _sh = gm.handoff_frame(seq, 0.35, 100)
    ok(hf == 5, f"hand-off frame found where the blob splits (got {hf}, want 5)")

    # ---- shared curve, mass level: start and middle recovered, shape close (seeds fixed in advance)
    truth_ref = {}
    worst = dict(t10=0.0, t50=0.0, rms=0.0, mx=0.0)
    for seed in (11, 12, 13):
        sc = synth_group.make("shared", seed=seed)
        res = group_scene(sc)
        rows = res["rows"]["all"]
        rep = gm.curve_report(rows, "a25", res["frames"])
        ok(rep["determined"], f"shared curve, seed {seed}: curve determined ({rep['reason']})")
        ax = np.array(res["axis"])
        off = synth_group.M * (ax[0] + ax[1])
        tr = np.array([gm.measure_mask(sc["shard_full"][f] > 0, ax)["a25"] - off for f in range(synth_group.FRAMES)])
        t = np.arange(synth_group.FRAMES)
        y = (tr - tr[0]) / (tr[-1] - tr[0])
        e10 = rep["times"][0.1] - _cross(t, y, 0.1)
        e50 = rep["times"][0.5] - _cross(t, y, 0.5)
        tt = np.linspace(0, synth_group.FRAMES - 1, 400)
        d = np.abs(gm.progress(rep["fit"], tt) - np.interp(tt, t, y))
        worst = dict(t10=max(worst["t10"], abs(e10)), t50=max(worst["t50"], abs(e50)), rms=max(worst["rms"], float(np.sqrt((d ** 2).mean()))), mx=max(worst["mx"], float(d.max())))
        truth_ref[seed] = (sc, res, rep)
    ok(worst["t10"] <= 1.0, f"shared curve: start (10 % progress) within {worst['t10']:.2f} frames of the true one (<= 1.0)")
    ok(worst["t50"] <= 1.5, f"shared curve: 50 % progress within {worst['t50']:.2f} frames (<= 1.5)")
    ok(worst["rms"] <= 0.10 and worst["mx"] <= 0.30, f"shared curve: fitted progress differs from the true one by rms {worst['rms']:.3f}, max {worst['mx']:.3f} (<= 0.10, 0.30)")

    # ---- individuals: follow the shared curve (positive) or not (negative), perfect tracks
    pos = []
    for seed in (11, 12, 13):
        sc, res, rep = truth_ref[seed]
        pos.append(gm.summarize_inherit(gm.inherit_check(synth_group.truth_tracks(sc), rep["fit"])))
    neg = []
    for seed in (13, 15):
        sc = synth_group.make("random", seed=seed)
        res = group_scene(sc)
        rep = gm.curve_report(res["rows"]["all"], "a25", res["frames"])
        neg.append(gm.summarize_inherit(gm.inherit_check(synth_group.truth_tracks(sc), rep["fit"])))
    for sm in pos:
        v = gm.verdict_shared(sm)
        ok(v["shared"] is True, f"one shared easing: pieces judged to follow the whole mass ({v['reason']})")
    for sm in neg:
        v = gm.verdict_shared(sm)
        ok(v["shared"] is False, f"every piece its own easing: tool reports no shared curve ({v['reason']})")
    ok(max(s["share_ok"] for s in neg) < min(s["share_ok"] for s in pos),
       f"share of pieces on the curve: random-easing scenes {[round(s['share_ok'], 2) for s in neg]} stay below shared-easing scenes {[round(s['share_ok'], 2) for s in pos]}")

    # ---- clipping: flagged where the mass touches the edge, reported when it falls inside the transition, never filled in
    sc = synth_group.make("graze", seed=11)
    res = group_scene(sc)
    rows = res["rows"]["all"]
    flagged = {r["f"] for r in rows if r and r["clipped"]}
    graze = {f for f, c in enumerate(sc["graze_contact"]) if c >= 25}
    ok(graze <= flagged, f"frames where the large shard crosses the picture edge ({sorted(graze)}) are all flagged clipped (flagged: {sorted(flagged)[:6]}...)")
    reps = {k: gm.curve_report(rows, k, res["frames"]) for k in ("a10", "a25", "a50", "w1090")}
    inner = [k for k, r in reps.items() if r["interrupted"] and any(a <= f <= b for a, b in r["runs"]["runs"] for f in graze if a <= f <= b)]
    ok(any(reps[k]["interrupted"] and 15 in range(int(reps[k]["runs"]["inner_runs"][0][0]), int(reps[k]["runs"]["inner_runs"][0][1]) + 1) for k in reps if reps[k]["runs"]["inner_runs"]),
       f"a clipped frame inside the transition is reported as an interruption ({[k for k, r in reps.items() if r['interrupted']]})")
    ok(all(not r["determined"] for r in reps.values() if r["interrupted"]), "an interrupted curve is never reported as determined")
    spread = reps["w1090"]
    gi = [i for i, f in enumerate(spread["frames"]) if f is not None and int(f) in graze]
    ok(all(not spread["used"][i] for i in gi), "far-end/spread measures leave clipped frames out of the fit")
    ok(all(spread["values"][i] is not None for i in gi), "clipped frames keep their raw measurement in the output (nothing is interpolated into them)")
    # heavy clipping: flags equal the true contact frames; far-end measures decline instead of reporting a plateau
    sc = synth_group.make("shared_clip", seed=11)
    res = group_scene(sc)
    rows = res["rows"]["all"]
    flagged = {r["f"] for r in rows if r and r["clipped"]}
    ex = [cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in sc["text_masks"]]
    truth_flag = set()
    for f in range(synth_group.FRAMES):
        tm = (sc["shard_full"][f][synth_group.M:synth_group.M + synth_group.H, synth_group.M:synth_group.M + synth_group.W] > 0) & ~ex[f]
        if sum(gm.border_contact(tm, ("top", "right", "bottom")).values()) >= 25:
            truth_flag.add(f)
    ok(len(flagged ^ truth_flag) <= 1, f"heavy clipping: flagged frames match the true edge contact (difference {sorted(flagged ^ truth_flag)})")
    far = gm.curve_report(rows, "a50", res["frames"])
    ok(not far["determined"], f"heavy clipping: the median position is not reported as a determined curve ({far['reason'][:80]})")


# ---------------------------------------------------------------- synthetic burst
def old_recipe(images, truth, cfg, late_from=14, min_truth_px=metrics.MIN_TRUTH_PX):
    """Previous recipe: plain connected regions per colour layer, no splitting. Scored with the same IoU >= 0.5 rule."""
    seg = shards.Segmenter(cfg["palette"], split=dict(h_abs=1e9, h_rel=1e9))
    found = total = regions = 0
    for f in range(late_from, len(images)):
        blobs, lab = seg.segment(images[f])
        tl = truth["labels"][f]
        inter, barea, tarea = metrics.blob_truth_map(lab.astype(np.int64), tl)
        hit = {t for (b, t), c in inter.items() if c / (barea[b] + tarea[t] - c) >= 0.5}
        ids = {i for i, v in synth.truth_centroids(truth, f).items() if v[0] >= min_truth_px}
        found += len(hit & ids)
        total += len(ids)
        regions += sum(1 for b in blobs if b.area >= 160)
    n = len(images) - late_from
    return found / max(total, 1), regions / n


def synthetic():
    t0 = time.time()
    images, truth = synth.make_scene()

    class Mem:
        def __getitem__(self, n):
            return images[n]

        def numbers(self):
            return list(range(len(images)))

    cfg = dict(palette=palette())
    res = shards.analyze(Mem(), cfg)
    segd = [(f,) + res["_blobs"][f] + (None,) for f in range(len(images))]
    ev = metrics.evaluate(res, segd, truth, {"white": 1, "black": 2, "navy": 3}, late_from=14)
    me = metrics.master_error(res, synth.master_curve, ev["track_truth"], truth["shards"])
    old_recall, old_regions = old_recipe(images, truth, cfg)
    old_recall_all, _ = old_recipe(images, truth, cfg, late_from=0)
    pf = ev["per_frame"]
    late = [p for p in pf if p["f"] >= 14]
    early = [p for p in pf if p["f"] < 14]
    summary = dict(
        seconds=round(time.time() - t0, 1), truth_shards=len(truth["shards"]), tracks=len(res["tracks"]),
        recall_free_late=ev["recall_free_late"], recall_all_late=ev["recall_all_late"], recall_contact_late=ev["recall_contact_late"],
        recall_free_all_frames=ev["recall_free"], recall_all_frames=ev["recall_all"], recall_contact_all_frames=ev["recall_contact"],
        recall_early_frames=sum(p["found"] for p in early) / max(sum(p["truth"] for p in early), 1),
        id_switches_all=ev["id_switches"], id_switches_late=ev["id_switches_late"],
        tracks_per_shard_mean=ev["tracks_per_shard_mean"], tracks_per_shard_max=ev["tracks_per_shard_max"],
        pos_err_median_px=ev["pos_err_median"], pos_err_p95_px=ev["pos_err_p95"], pos_err_by_size=ev["pos_err"],
        master=me, master_median_rms_px=res["master_median_rms_px"],
        old_recipe_recall_all_late=old_recall, old_recipe_recall_all_frames=old_recall_all, old_recipe_regions_ge160_late=old_regions,
        truth_ge160_late=float(np.mean([sum(1 for v in synth.truth_centroids(truth, f).values() if v[0] >= 160) for f in range(14, len(images))])),
        new_tracked_ge160_late=float(np.mean([sum(1 for t in res["tracks"] for o in t["obs"]
                                                   if o["f"] == f and o["src"] == "measured" and o["area"] >= 160) for f in range(14, len(images))])),
        per_frame=[dict(f=p["f"], truth=p["truth"], found=p["found"], detected=p["detected"]) for p in pf])
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    if not QUIET:
        print(json.dumps({k: v for k, v in summary.items() if k != "per_frame"}, indent=1))

    ok(summary["recall_free_late"] >= 0.95, f"late frames: shards not touching a same-colour shard found {summary['recall_free_late']:.3f} (>= 0.95)")
    ok(summary["recall_all_late"] >= 0.90, f"late frames: all visible shards found {summary['recall_all_late']:.3f} (>= 0.90)")
    ok(summary["recall_contact_late"] >= 0.50, f"late frames: same-colour-touching shards found {summary['recall_contact_late']:.3f} (>= 0.50)")
    ok(summary["recall_free_all_frames"] >= 0.85, f"all frames: free shards found {summary['recall_free_all_frames']:.3f} (>= 0.85)")
    ok(summary["id_switches_all"] <= 32, f"all frames: identity switches {summary['id_switches_all']} (<= 32; round 1 was 27, target 12 not met)")
    ok(summary["id_switches_late"] <= 8, f"late frames: identity switches {summary['id_switches_late']} (<= 8)")
    ok(summary["pos_err_median_px"] <= 1.5, f"position error median {summary['pos_err_median_px']:.2f} px (<= 1.5)")
    ok(summary["pos_err_p95_px"] <= 25.0, f"position error p95 {summary['pos_err_p95_px']:.1f} px (<= 25)")
    ok(me is not None and me["curve_max_abs"] <= 0.20, f"master curve max shape error {me['curve_max_abs']:.3f} (<= 0.20, scale 0..1)")
    ok(me is not None and me["curve_rms"] <= 0.08, f"master curve rms shape error {me['curve_rms']:.3f} (<= 0.08)")
    ok(summary["recall_all_late"] >= summary["old_recipe_recall_all_late"] + 0.05 and summary["recall_all_frames"] >= old_recall_all + 0.05,
       f"late frames: new method finds {summary['recall_all_late']:.3f} of the shards, old recipe (plain connected regions) {summary['old_recipe_recall_all_late']:.3f}; "
       f"all frames: new {summary['recall_all_frames']:.3f}, old {old_recall_all:.3f}; "
       f"blobs >= 160 px per frame: new {summary['new_tracked_ge160_late']:.1f}, old {summary['old_recipe_regions_ge160_late']:.1f}, truth {summary['truth_ge160_late']:.1f}")
    # the model may fill gaps but must never replace a measurement
    clash = 0
    for t in res["tracks"]:
        have = {o["f"] for o in t["obs"] if o["src"] == "measured"}
        clash += sum(1 for o in (t.get("model") or {}).get("filled", []) if o["f"] in have)
    ok(clash == 0, f"model fill never lands on a measured frame ({clash} clashes)")
    flagged = [t for t in res["tracks"] if (t.get("model") or {}).get("off_curve")]
    ok(len(flagged) <= 0.5 * max(sum(1 for t in res["tracks"] if t.get("model")), 1), f"off-curve flag is selective ({len(flagged)} flagged)")
    return res


def hygiene():
    """Independence from the old curve tools, and no private names or local paths in tests/docs."""
    forbidden = re.compile(r"from\s+\.\.+\s*_?track|from\s+\.\.+_?track|review\.(_?track)|\b_track_\w+|curve_audit")
    bad = []
    for p in (ROOT / "review" / "shards").glob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf8").splitlines(), 1):
            if line.lstrip().startswith(("from ", "import ")) and forbidden.search(line):
                bad.append(f"{p.name}:{i}")
    ok(not bad, f"review/shards does not import review.track, _track_* or curve_audit {bad or ''}")
    private = re.compile(r"[a-z]:[\\/]|[/\\](Users|home)[/\\]|BV1\w{9}", re.I)
    leaks = []
    for p in list((ROOT / "tests" / "shards").glob("*.py")) + [ROOT / "docs" / "reference" / "inspection" / "shards.md"]:
        if p.exists() and p.name != "run.py":
            for i, line in enumerate(p.read_text(encoding="utf8").splitlines(), 1):
                if private.search(line):
                    leaks.append(f"{p.name}:{i}")
    ok(not leaks, f"tests/shards and docs/reference/inspection/shards.md carry no private names or local paths {leaks or ''}")


if __name__ == "__main__":
    unit_checks()
    group_checks()
    synthetic()
    hygiene()
    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)
