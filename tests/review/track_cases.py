"""Draw three independently moving layers. Ground truth comes from the drawing transforms."""
import json
import math
import subprocess
import sys
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from blender2dkits import review
from blender2dkits.review.cli import main
from blender2dkits.review._track_report import aligned, comparison_picks
from blender2dkits.review._track_curves import axis, number
from blender2dkits.review._track_images import font, system_label_font, tile
from blender2dkits.review._track_predict import CHANNELS, evaluate_segment, export_keyframes, predict_curves
from blender2dkits.review._track_gate import evaluate_gate, kink_candidates, merge_gate_config


def report_cases():
    for q, values in [("scale", [.993, 1.406]), ("x", [836, 934]), ("y", [1240, 1240]),
                      ("y", [0.2, 6.8]), ("rot", [-.12, .37])]:
        lo, hi, marks = axis(values, q)
        margin = .0499 * (max(values)-min(values))
        assert lo <= min(values)-margin and hi >= max(values)+margin
        assert 4 <= len(marks) <= 6 and lo <= marks[0] <= marks[-1] <= hi
        labels = [number(mark, q) for mark in marks]
        assert len(set(labels)) == len(marks) and all("e" not in text for text in labels)
    candidates = [dict(element=e, seconds=t, rms_px=r) for e,t,r in [
        ("a",.20,10), ("a",.21,9), ("b",.22,8), ("a",.60,7), ("b",.43,6), ("c",.80,5)]]
    picks = comparison_picks(candidates, 4)
    assert [p["element"] for p in picks] == ["a","b","c","a"]
    assert all(abs(p["seconds"]-q["seconds"]) >= .15 for i,p in enumerate(picks) for q in picks[:i])
    # Zoom wholly inside a footprint. The crop window itself is not an element edge.
    image = np.zeros((80,120,3), np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[5:-5,5:-5] = 1
    assert np.asarray(tile(image, mask, "#ffc755", (30,20,60,40))).max() == 0
    shot = SimpleNamespace(cfg={}, specs={"stand": {"label": "台座"}})
    with patch("blender2dkits.review._track_images.system_candidates", return_value=[]), redirect_stderr(StringIO()) as log:
        system_label_font.cache_clear()
        font(shot, 24)
        font(shot, 17)
        assert len(log.getvalue().splitlines()) == 1 and "system CJK font" in log.getvalue()
        system_label_font.cache_clear()


def texture(rng, low, high):
    image = rng.integers(low, high, (114,154), dtype=np.uint8)
    for _ in range(85):
        x,y = rng.integers([0,0], [154,114])
        cv2.circle(image,(x,y),rng.integers(2,8),int(rng.integers(low,high)),-1)
    return cv2.GaussianBlur(image,(3,3),0)


def fixture(root):
    rng = np.random.default_rng(831)
    original, redraw = [texture(rng,25,196) for _ in range(2)]
    faint = texture(rng,113,138)
    specs = [dict(name="type",label="White strokes",preset="bright-text",dilate=9),
             dict(name="disc",label="Patterned tile",preset="object",region={"rect":[38,151,98,70]}),
             dict(name="grain",label="Faint print",preset="flat-texture",sigma=5,
                  region={"polygon":[[236,149],[329,149],[329,214],[236,214]]})]
    cfg = dict(anchor=10,elements=specs,active_rows=[4,260],active_cols=[6,372])
    truth = {}
    for side,fps,origin,count in (("source",24,10,10),("recreation",36,25,15)):
        cfg[side] = dict(directory=side,pattern="img{:03d}.png",range=[origin,origin+count-1],fps=fps,origin=origin)
        (root/side).mkdir()
        for i in range(count):
            # Two exposures of the same pose followed by continuous independent motion.
            p = max(0,i-1)*24/fps
            layers = []
            glyph = np.zeros((256,366),np.uint8)
            cv2.putText(glyph,"H7E",(24,93),cv2.FONT_HERSHEY_SIMPLEX,2.4,255,8)
            tile = np.zeros_like(glyph)
            alpha = {4:.35,5:.70,6:1.,7:1.}.get(i,0.)
            tile[129:243,12:166] = cv2.addWeighted(original,1-alpha,redraw,alpha,0)
            grain = np.full_like(glyph,125)
            grain[120:234,207:361] = faint
            tr = {}
            for k,(name,image,centre) in enumerate((("type",glyph,(96,65)),("disc",tile,(87,186)),("grain",grain,(280,182)))):
                rot = (.53,-.71,.32)[k]*p
                scale = 1+(.009,-.007,.006)[k]*p
                mat = cv2.getRotationMatrix2D(centre,-rot,scale)
                mat[:,2] += np.array(((1.9,-.5),(-.7,.9),(.5,-.8))[k])*p
                tr[name] = mat
                warped = cv2.warpAffine(image,mat,(366,256),borderMode=cv2.BORDER_REPLICATE)
                if i==3:
                    warped = cv2.blur(warped,(5,1))
                layers.append(warped)
            frame = layers[2].copy()
            for layer in layers[:2]:
                frame[layer>0] = layer[layer>0]
            frame = np.pad(frame,((4,4),(6,6)),constant_values=0)
            f = origin+i
            assert cv2.imwrite(str(root/side/f"img{f:03d}.png"),frame)
            truth[side,f] = tr
    return cfg,truth


def check_redraw(root, truth):
    def gray(f):
        return cv2.imread(str(root/"source"/f"img{f:03d}.png"),0)[4:260,6:372]

    def similarity(a,b):
        return float(np.corrcoef(a.ravel(),b.ravel())[0,1])

    def pose(f):
        return np.vstack((truth["source",f]["disc"], [0,0,1]))

    def warped(f, matrix):
        return cv2.warpAffine(gray(f),matrix[:2],(366,256))[160:202,56:115]

    # The replacement remains recognizable in its neighbour at the known motion.
    # Its interior has lost the anchor pattern entirely.
    target = gray(17)[160:202,56:115]
    local = similarity(warped(16,pose(17) @ np.linalg.inv(pose(16))),target)
    anchor = similarity(warped(10,pose(17)),target)
    assert local > .95 and abs(anchor) < .25, (local,anchor)
    print(f"TRACK redraw correlation neighbour {local:.4f}, anchor {anchor:.4f}")


def run(root):
    report_cases()
    root.mkdir(parents=True)
    cfg,truth = fixture(root)
    check_redraw(root,truth)
    path = root/"shot.json"
    path.write_text(json.dumps(cfg))
    init = root/"starter.json"
    assert main(["track","--init","--source",str(root/"source"),"--recreation",str(root/"recreation"),
                 "--recreation-fps","36","--out",str(init)]) == 0
    draft = json.loads(init.read_text())
    def sharpness(f):
        image = cv2.imread(str(root/"source"/f"img{f:03d}.png"),0)
        return cv2.Laplacian(image,cv2.CV_32F).var()
    assert draft["source"]["range"] == [10,19] and draft["recreation"]["fps"] == 36
    assert draft["anchor"] == max(range(10,20),key=sharpness) and list(root.glob("starter_frames_*.jpg"))
    packet = root/"packet"
    assert main(["track",str(path),"--masks","--out",str(packet)]) == 0
    assert {f.name for f in packet.iterdir()} == {"masks.jpg"}
    report = review.track(path,packet)
    tracks = json.loads((packet/"tracks.json").read_text())
    # Default mode is a verdict-free triage for a person.
    assert "gate" not in report and report["triage"]["mode"] == "triage"
    assert report["triage"] == json.loads((packet/"triage.json").read_text())
    assert "not a recreation failure" in (packet/"triage.md").read_text(encoding="utf8")
    disc_gaps = next(u for u in report["triage"]["unmeasured"]["elements"] if u["element"] == "disc")
    assert any(a <= 16 and 17 <= b for a, b in disc_gaps["streams"]["source"]["runs"])
    assert disc_gaps["image"] == "triage_unmeasured.jpg"
    for image in ["curves.png","masks.jpg","overlay.jpg","compare.jpg","triage_worst.jpg","triage_unmeasured.jpg",
                  "triage_kinks.jpg"]:
        with Image.open(packet/image) as im:
            if image == "curves.png":
                assert im.width >= 1800 and im.height >= 300*len(cfg["elements"])
            elif image == "masks.jpg":
                assert im.width >= 1280
            elif image == "overlay.jpg":
                assert im.width >= 2*640
            elif image.startswith("triage_"):
                assert im.width >= 480
            else:
                assert im.width >= 640
            im.verify()
    for side in ("source","recreation"):
        rows = tracks[side]
        first = cfg[side]["origin"]
        errs = []
        for name,centre in tracks["centres"].items():
            g = tracks["gates"][side][name]
            absolute = .45 if name == "grain" else .75
            assert np.isclose(g["gate"],min(absolute,.8*g["base_cc"]))
            assert rows[str(first+1)][name]["method"] == "hold"
            assert rows[str(first+3)][name], "blurred exposure was never measured"
            for f,frame in rows.items():
                row = frame[name]
                if not row:
                    continue
                assert row["cc"] >= g["gate"] and row["seed"]
                if name!="type":
                    assert row["audit_cc"] >= (.45 if name=="grain" else .60)
                mat = truth[side,int(f)][name]
                expected = mat @ [*centre,1]
                err = (abs(row["scale"]/math.hypot(*mat[:,0])-1)*100,
                       abs(row["rot"]-math.degrees(math.atan2(*mat[::-1,0]))),
                       math.dist(expected,(row["x"],row["y"])))
                assert np.all(np.array(err)<[1.3,.8,1.5]), (side,f,name,err)
                errs.append(err)
        assert all(rows[str(first+i)]["disc"] is None for i in (6,7))
        assert rows[str(first+8)]["disc"]
        print(f"TRACK {side} {len(errs)}/{len(rows)*3} accepted. Max scale %, deg, px {np.max(errs,axis=0)}")
    recreated = {int(f):r for f,r in tracks["recreation"].items()}
    assert aligned(recreated,"disc",30.5) is None and aligned(recreated,"disc",31) is None
    assert aligned(recreated,"disc",32.5) is None and aligned(recreated,"disc",33)
    expected = sum(bool(row["disc"] and aligned(recreated,"disc",25+(int(f)-10)*1.5)) for f,row in tracks["source"].items())
    assert report["comparison"]["disc"]["count"] == expected
    del cfg["recreation"]
    path.write_text(json.dumps(cfg))
    result = review.track(path,root/"source_only")
    assert result["comparison"]=={} and (root/"source_only/curves.png").is_file()
    assert "gate" not in result and result["triage"]["worst_differences"] == []
    gaps = result["triage"]["unmeasured"]["elements"]
    assert gaps and all(set(u["streams"]) == {"source"} for u in gaps)
    assert all(t["bottom"]["frame"] is None for u in gaps for t in u["tiles"])
    assert json.loads((root/"source_only/tracks.json").read_text())["source"] == tracks["source"]
    # The outer stationary pixels can pass the direct gate despite a redrawn
    # interior. Only the independent footprint veto should remove this row.
    tile = cfg["elements"][1]
    cfg["elements"] = [dict(tile, support={"all":True}, absolute_cc=.35, audit_min=None,
                            audit_reason="Control for the independent audit test")]
    path.write_text(json.dumps(cfg))
    review.track(path,root/"loose")
    loose = json.loads((root/"loose/tracks.json").read_text())["source"]["16"]["disc"]
    assert loose and loose["cc"] >= .35 and loose["audit_cc"] < .60, loose
    cfg["elements"][0]["audit_min"] = .60
    path.write_text(json.dumps(cfg))
    review.track(path,root/"checked")
    assert json.loads((root/"checked/tracks.json").read_text())["source"]["16"]["disc"] is None
    cfg["elements"][0]["region"] = {"rect":[999,999,5,5]}
    path.write_text(json.dumps(cfg))
    try:
        review.track(path)
    except ValueError as exc:
        assert "disc" in str(exc) and "empty mask" in str(exc) and "region" in str(exc)
    else:
        raise AssertionError("empty anchor mask accepted")
    predict_cases(root)
    gate_cases(root)
    predict_seed_cases(root)


def _seed_texture(rng):
    t = rng.integers(25, 220, (120, 160), dtype=np.uint8)
    for _ in range(120):
        x, y = rng.integers([0, 0], [160, 120])
        cv2.circle(t, (int(x), int(y)), int(rng.integers(2, 8)), int(rng.integers(25, 220)), -1)
    return cv2.GaussianBlur(t, (3, 3), 0)


def _seed_clip(folder, steps, blur=0, replace=()):
    """Accelerating card with known similarity transforms; `replace` frames show different content."""
    rng = np.random.default_rng(23)
    card, other = _seed_texture(rng), _seed_texture(rng)
    (folder / "src").mkdir(parents=True)
    truth, x = {}, 0.0
    for i, s in enumerate([0] + list(steps)):
        x += s
        canvas = np.zeros((240, 640), np.uint8)
        canvas[60:180, 30:190] = other if (i + 1) in replace else card
        mat = cv2.getRotationMatrix2D((110.0, 120.0), -0.15 * i, 1.0 + 0.004 * i)
        mat[:, 2] += [x, 0.25 * x]
        frame = cv2.warpAffine(canvas, mat, (640, 240))
        if blur and s:
            frame = cv2.filter2D(frame, -1, np.full((1, blur), 1 / blur, np.float32))
        assert cv2.imwrite(str(folder / "src" / f"F{i+1:03d}.png"), frame)
        truth[i + 1] = mat
    cfg = dict(anchor=1, elements=[dict(name="el", label="El", preset="object", region={"rect": [34, 64, 152, 112]})],
               source=dict(directory="src", pattern="F{:03d}.png", range=[1, len(steps) + 1], fps=24, origin=1))
    (folder / "shot.json").write_text(json.dumps(cfg))
    return truth


def _seed_run(folder, out, truth, *, predict=True, other_seeds=True):
    from blender2dkits.review import _track_register as reg
    patches = []
    if not predict:
        patches.append(patch.object(reg.Element, "predicted", lambda self: None))
    if not other_seeds:
        patches += [patch.object(reg, "flow_fit", lambda *a, **k: None),
                    patch.object(reg, "sift_fit", lambda *a, **k: None)]
    for p in patches:
        p.start()
    try:
        review.track(folder / "shot.json", folder / out)
    finally:
        for p in patches:
            p.stop()
    tracks = json.loads((folder / out / "tracks.json").read_text())
    centre = np.array(tracks["centres"]["el"])
    rows = {}
    for f, r in tracks["source"].items():
        row = r["el"]
        rows[int(f)] = row and dict(row, err=math.dist(truth[int(f)] @ [*centre, 1], (row["x"], row["y"])))
    return rows


def predict_seed_cases(root):
    from blender2dkits.review._track_register import Element
    from blender2dkits.review._track_fit import pose_row

    # Constant-velocity extrapolation in either walk direction; no guess across large gaps or reversals.
    el = Element.__new__(Element)
    el.centre = np.array([200.0, 100.0])
    for first, last in ((10, 12), (12, 10)):
        sign = 1 if last > first else -1
        el.history = [(first, math.log(1.00), 1.0, 300.0, 100.0), (last, math.log(1.02), 2.0, 310.0, 104.0)]
        el.target_frame = last + 2 * sign
        row = pose_row(el.predicted(), el.centre, "x")
        assert abs(row["x"] - 320.0) < 1e-3 and abs(row["y"] - 108.0) < 1e-3, row
        assert abs(row["rot"] - 3.0) < 1e-4 and abs(row["scale"] - 1.02 ** 2) < 1e-5, row
    # History now walks backwards (12 -> 10).
    el.target_frame = 10 - 7
    assert el.predicted() is None  # target frame too far from the last exposure
    el.target_frame = 10 + 2
    assert el.predicted() is None  # walk direction reversed
    el.history = el.history[-1:]
    el.target_frame = 9
    assert el.predicted() is None  # a single exposure carries no velocity

    # Fast accelerating blurred motion: the predicted starting guess alone (flow and SIFT seeds
    # disabled) must lock every frame and pass the full-resolution direct and audit checks.
    fast = root / "predict_fast"
    fast.mkdir()
    truth = _seed_clip(fast, [4, 8, 12, 16, 20, 24, 28, 32], blur=9)
    without = _seed_run(fast, "without", truth, predict=False, other_seeds=False)
    with_prior = _seed_run(fast, "with", truth, predict=True, other_seeds=False)
    got_without = sum(bool(r) for r in without.values())
    assert all(with_prior.values()), with_prior
    assert got_without < len(with_prior), (got_without, len(with_prior))
    assert max(r["err"] for r in with_prior.values()) < 0.5
    assert all(r["cc"] >= 0.75 and r["audit_cc"] >= 0.60 for r in with_prior.values())
    assert any("predict" in r["method"] for r in with_prior.values())
    normal = _seed_run(fast, "normal", truth)
    assert all(normal.values()) and max(r["err"] for r in normal.values()) < 0.5

    # Replaced content keeps failing the direct gate even when the prediction lands exactly on it.
    swap = root / "predict_swap"
    swap.mkdir()
    truth = _seed_clip(swap, [10] * 9, replace=(6, 7))
    rows = _seed_run(swap, "with", truth)
    assert rows[6] is None and rows[7] is None, (rows[6], rows[7])
    assert all(rows[f] and rows[f]["err"] < 0.5 for f in (1, 2, 3, 4, 5, 8, 9, 10)), rows
    print(f"PASS predict_seed_cases: seeds-off {got_without}/{len(with_prior)} -> {len(with_prior)}/{len(with_prior)}, "
          f"replaced frames rejected")


def _synthetic_tracks(frames, rows_by_frame, *, fps=24.0, origin=0, anchor=None, rec_frames=None, rec_rows=None, rec_fps=60.0, rec_origin=0):
    tracks = {
        "anchor": frames[0] if anchor is None else anchor,
        "centres": {"el": [500.0, 400.0]},
        "streams": {
            "source": {"range": [frames[0], frames[-1]], "fps": fps, "origin": origin},
        },
        "source": {str(f): {"el": rows_by_frame.get(f)} for f in frames},
    }
    if rec_frames is not None:
        tracks["streams"]["recreation"] = {"range": [rec_frames[0], rec_frames[-1]], "fps": rec_fps, "origin": rec_origin}
        tracks["recreation"] = {str(f): {"el": rec_rows.get(f)} for f in rec_frames}
    return tracks


def _pose(x=500.0, y=400.0, scale=1.0, rot=0.0, cc=0.95):
    cc_val = None if cc is None else float(cc)
    return {"x": float(x), "y": float(y), "scale": float(scale), "rot": float(rot), "cc": cc_val, "audit_cc": cc_val, "method": "anchor-lk", "seed": "anchor-lk"}


def predict_cases(root):
    # 1. BIC multi-model selection across hold, linear, bezier, exponential, spring.
    frames = list(range(1, 31))
    u = np.linspace(0.0, 1.0, len(frames))
    signals = {
        "hold": np.full_like(u, 250.0),
        "linear": 100.0 + 180.0 * u,
        "bezier": 100.0 + 200.0 * (3.0 * u ** 2 - 2.0 * u ** 3),
        "exponential": 300.0 - 200.0 * np.exp(-6.0 * u),
        "spring": 200.0 - 100.0 * np.exp(-2.0 * u) * np.cos(12.56 * u),
    }
    for expected_model, xs in signals.items():
        rows = {f: _pose(x=val) for f, val in zip(frames, xs)}
        tr = _synthetic_tracks(frames, rows, origin=1)
        c1 = predict_curves(tr)
        c2 = predict_curves(tr)
        assert json.dumps(c1, sort_keys=True, allow_nan=False) == json.dumps(c2, sort_keys=True, allow_nan=False)
        ch = c1["streams"]["source"]["elements"]["el"]["parameters"]["x"]
        assert len(ch["segments"]) == 1, (expected_model, ch["segments"])
        seg = ch["segments"][0]
        assert seg["model"] == expected_model, (expected_model, seg)
        if expected_model == "bezier":
            assert "control_points" in seg and len(seg["control_points"]) == 2
        kf = export_keyframes(c1, "el", "x", stream="source")
        assert kf["spans"] == [[1, 30]] and len(kf["keyframes"]) >= 2

    # 2. trend_change split: stationary hold (15f) followed by linear ramp (15f).
    ramp = [100.0] * 15 + [100.0 + 10.0 * (i + 1) for i in range(15)]
    tr_tc = _synthetic_tracks(frames, {f: _pose(x=v) for f, v in zip(frames, ramp)}, origin=1)
    c_tc = predict_curves(tr_tc)
    segs_tc = c_tc["streams"]["source"]["elements"]["el"]["parameters"]["x"]["segments"]
    assert len(segs_tc) == 2 and segs_tc[1]["start_reason"] == "trend_change", segs_tc
    assert segs_tc[0]["model"] == "hold" and segs_tc[1]["model"] == "linear"
    kf_tc = export_keyframes(c_tc, "el", "x")
    assert kf_tc["keyframes"][1]["interpolation"] == "LINEAR"

    # 3. Interior short gap prediction vs endpoint non-extrapolation vs unsupported_gap (> max_prediction_gap) & jump cut.
    g_frames = list(range(0, 45))
    # Leading 0..4 unmeasured, 5..14 measured, 15..18 short missing (4 <= 12), 19..24 measured,
    # 25..38 long missing (14 > 12 -> unsupported_gap), 39..42 measured, 43..44 trailing unmeasured.
    g_rows = {}
    for f in range(5, 15):
        g_rows[f] = _pose(x=100.0 + 4.0 * f, cc=0.9)
    for f in range(19, 25):
        g_rows[f] = _pose(x=100.0 + 4.0 * f, cc=0.9)
    for f in range(39, 43):
        g_rows[f] = _pose(x=300.0 + 2.0 * (f - 39), cc=0.9)
    c_gap = predict_curves(_synthetic_tracks(g_frames, g_rows, origin=0))
    el_c = c_gap["streams"]["source"]["elements"]["el"]
    assert any(e["frame"] == 39 and "unsupported_gap" in e["reason"] for e in el_c["events"]), el_c["events"]
    samples = {s["frame"]: s for s in el_c["parameters"]["x"]["samples"]}
    for f in list(range(0, 5)) + list(range(25, 39)) + [43, 44]:
        assert samples[f]["value"] is None and samples[f]["source"] is None and samples[f]["confidence"] is None, samples[f]
    for f in (15, 16, 17, 18):
        s = samples[f]
        assert s["source"] == "predicted" and s["value"] is not None
        assert 0.0 < s["confidence"] <= 0.95
        assert abs(s["value"] - (100.0 + 4.0 * f)) < 0.1
    assert samples[16]["confidence"] < samples[15]["confidence"]

    # Hard cut jump (> 50 px) cuts cleanly even across a short gap.
    j_frames = list(range(0, 12))
    j_rows = {f: _pose(x=100.0 if f < 5 else 240.0) for f in j_frames if f not in (5, 6)}
    c_jump = predict_curves(_synthetic_tracks(j_frames, j_rows, origin=0))
    j_el = c_jump["streams"]["source"]["elements"]["el"]
    assert any(e["frame"] == 7 and "parameter_jump" in e["reason"] for e in j_el["events"]), j_el["events"]
    j_samp = {s["frame"]: s for s in j_el["parameters"]["x"]["samples"]}
    assert j_samp[5]["value"] is None and j_samp[6]["source"] is None

    # 4. Anti-fake-smoothing: measured transient spike keeps exact measured value, records residual + spike=True.
    sp_frames = list(range(0, 20))
    sp_rows = {f: _pose(x=100.0 + 3.0 * f + (24.0 if f == 10 else 0.0)) for f in sp_frames}
    c_sp = predict_curves(_synthetic_tracks(sp_frames, sp_rows, origin=0))
    sp_samples = {s["frame"]: s for s in c_sp["streams"]["source"]["elements"]["el"]["parameters"]["x"]["samples"]}
    assert sp_samples[10]["source"] == "measured"
    assert sp_samples[10]["value"] == sp_rows[10]["x"]
    assert sp_samples[10]["spike"] is True and abs(sp_samples[10]["residual"]) > 18.0
    assert sp_samples[5]["spike"] is False

    # 5. Rotation unwrapping across +-180 deg without spurious cut or 360-deg residual.
    r_frames = list(range(0, 10))
    raw_degs = [((174.0 + 2.0 * f + 180.0) % 360.0) - 180.0 for f in r_frames]
    r_rows = {f: _pose(rot=deg) for f, deg in zip(r_frames, raw_degs)}
    c_rot = predict_curves(_synthetic_tracks(r_frames, r_rows, origin=0))
    rot_el = c_rot["streams"]["source"]["elements"]["el"]
    assert rot_el["events"] == []
    rot_s = rot_el["parameters"]["rot"]["samples"]
    assert all(abs(s["residual"]) < 1e-3 for s in rot_s)
    kf_rot = export_keyframes(c_rot, "el", "rot", output=root / "rot_keys.json")
    assert abs(kf_rot["keyframes"][1]["value"] - 192.0) < 1e-3 and (root / "rot_keys.json").is_file()
    # 6. Isolated 1-frame large jump/flash (scale 1.0 -> 1.6 -> 1.0) preserves value & warns in gate.
    fl_frames = list(range(0, 30))
    fl_rows = {f: _pose(scale=1.6 if f == 15 else 1.0) for f in fl_frames}
    tr_fl = _synthetic_tracks(fl_frames, fl_rows, origin=0)
    c_fl = predict_curves(tr_fl)
    fl_samples = c_fl["streams"]["source"]["elements"]["el"]["parameters"]["scale"]["samples"]
    assert fl_samples[15]["value"] == 1.6 and fl_samples[15]["source"] == "measured"
    assert fl_samples[15].get("isolated_jump") is True
    g_fl = evaluate_gate(tr_fl, c_fl)
    assert any(w["metric"] == "source_scale_isolated_jump" and w["frame"] == 15 for w in g_fl["warnings"]), g_fl["warnings"]
    fl_kinks = kink_candidates(tr_fl, c_fl)
    assert any(k["kind"] == "single_frame_jump" and k["frame"] == 15 and k["side"] == "source" for k in fl_kinks), fl_kinks
    assert all(k["status"].startswith("candidate") for k in fl_kinks)

    # 7. Defensive errors on missing tracks metadata / cc=None.
    tr_cc_none = _synthetic_tracks(list(range(6)), {f: _pose(x=100.0 + f, cc=None) for f in range(6)}, origin=0)
    c_cc_none = predict_curves(tr_cc_none)
    assert c_cc_none["streams"]["source"]["elements"]["el"]["parameters"]["x"]["samples"][0]["confidence"] == 1.0
    tr_no_fps = _synthetic_tracks(list(range(6)), {f: _pose(x=100.0 + f) for f in range(6)}, origin=0)
    del tr_no_fps["streams"]["source"]["fps"]
    try:
        predict_curves(tr_no_fps)
    except ValueError as exc:
        assert "fps" in str(exc)
    else:
        raise AssertionError("Missing fps accepted")
    print("PASS predict_cases: BIC models, trend_change, interior gap vs no-extrapolation, spike preservation, rot unwrap")


def _render_motion_clip(folder, pattern, count, fps, origin, *, shift_xy=(0.0, 0.0), scale_mul=1.0, blank_after=None,
                        cfg_bg=None, marker=False, xs=None):
    """marker draws a white bar in the top-left corner, away from the card, to tell streams apart in sheets.
    xs replaces the steady horizontal drift with explicit per-frame offsets."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base = np.zeros((160, 220, 3), np.uint8)
    patch = rng.integers(30, 230, (60, 80, 3), dtype=np.uint8)
    cv2.rectangle(patch, (8, 8), (70, 50), (240, 240, 240), 2)
    cv2.circle(patch, (40, 30), 14, (80, 200, 255), -1)
    base[50:110, 70:150] = patch
    centre = (110.0, 80.0)
    for i in range(count):
        f = origin + i
        if blank_after is not None and i >= blank_after:
            frame = np.zeros_like(base)
        else:
            p = i * 24.0 / fps
            mat = cv2.getRotationMatrix2D(centre, -0.4 * p, (1.0 + 0.008 * p) * scale_mul)
            dx = 1.2 * p if xs is None else xs[i]
            mat[:, 2] += np.array([dx + shift_xy[0], -0.4 * p + shift_xy[1]])
            frame = cv2.warpAffine(base, mat, (220, 160), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if marker:
            frame[0:12, 0:40] = 255
        assert cv2.imwrite(str(folder / pattern.format(f)), frame)


def gate_cases(root):
    # 1. Anti-forgery guard & real-trajectory kink checks (chained ease-out vs cinema/bounce/hold/2s).
    try:
        evaluate_gate([1, 2, 3], [1, 2, 3])
    except ValueError as exc:
        assert "synthetic arrays" in str(exc) or "dictionary" in str(exc)
    else:
        raise AssertionError("Gate accepted raw arrays")

    # Chained ease-out-cubic (two back-to-back segments f=0..6->12, same direction, v->0->reaccel).
    ease_u = np.array([0.0, 0.48, 0.78, 0.94, 0.99, 1.0])
    kink_x = np.concatenate([100.0 + 80.0 * ease_u, 180.0 + 80.0 * ease_u[1:]])
    k_frames = list(range(len(kink_x)))
    tr_kink = _synthetic_tracks(
        k_frames, {f: _pose(x=v) for f, v in zip(k_frames, kink_x)}, origin=0,
        rec_frames=k_frames, rec_rows={f: _pose(x=v) for f, v in zip(k_frames, kink_x)}, rec_fps=24.0,
    )
    c_kink = predict_curves(tr_kink)
    g_kink = evaluate_gate(tr_kink, c_kink)
    assert not g_kink["passed"] and any(f["metric"] == "position_stop_reaccel_kink" for f in g_kink["failures"]), g_kink
    # The same kink is listed for human review with its speeds, without a verdict.
    k_list = kink_candidates(tr_kink, c_kink)
    stop = [k for k in k_list if k["kind"] == "stop_reaccel" and k["channel"] == "position"]
    assert {k["side"] for k in stop} == {"source", "recreation"}, k_list
    assert all(k["v_pre"] > k["v_valley"] < k["v_post"] and k["unit"] == "px/frame" for k in stop), stop
    assert all("passed" not in k for k in k_list)

    # Forged curves check: tampering a measured sample value is rejected.
    tampered = json.loads(json.dumps(c_kink))
    tampered["streams"]["source"]["elements"]["el"]["parameters"]["x"]["samples"][2]["value"] += 5.0
    try:
        evaluate_gate(tr_kink, tampered)
    except ValueError as exc:
        assert "Forgery" in str(exc)
    else:
        raise AssertionError("Tampered curve accepted by gate")

    # Anti-bypass 1: dropping an element present in tracks from curves MUST FAIL (never skipped).
    rows2 = {
        f: {"good": _pose(x=100.0 + f), "bad": _pose(x=v)}
        for f, v in zip(k_frames, kink_x)
    }
    tr_two_el = {
        "anchor": 0,
        "centres": {"good": [0.0, 0.0], "bad": [0.0, 0.0]},
        "streams": {
            "source": {"range": [k_frames[0], k_frames[-1]], "fps": 24.0, "origin": 0},
            "recreation": {"range": [k_frames[0], k_frames[-1]], "fps": 24.0, "origin": 0},
        },
        "source": {str(f): rows2[f] for f in k_frames},
        "recreation": {str(f): rows2[f] for f in k_frames},
    }
    c_dropped_el = predict_curves(tr_two_el)
    for s in ("source", "recreation"):
        del c_dropped_el["streams"][s]["elements"]["bad"]
    g_dropped = evaluate_gate(tr_two_el, c_dropped_el)
    assert not g_dropped["passed"] and any(f["element"] == "bad" and f["metric"] == "missing_curves_element" for f in g_dropped["failures"]), g_dropped

    # Anti-bypass 2: empty or truncated samples in curves MUST FAIL (never silently skip kink scan).
    for mode_label, slicer in (("empty", slice(0, 0)), ("half", slice(None, None, 2))):
        c_trunc = json.loads(json.dumps(c_kink))
        for s in ("source", "recreation"):
            for ch in CHANNELS:
                c_trunc["streams"][s]["elements"]["el"]["parameters"][ch]["samples"] = (
                    c_trunc["streams"][s]["elements"]["el"]["parameters"][ch]["samples"][slicer]
                )
        g_trunc = evaluate_gate(tr_kink, c_trunc)
        assert not g_trunc["passed"], (mode_label, g_trunc)
        metrics_set = {f["metric"] for f in g_trunc["failures"]}
        assert "missing_curve_samples" in metrics_set and "position_stop_reaccel_kink" in metrics_set, (mode_label, g_trunc)

    # Anti-bypass 3: forged events (parameter_jump at every frame) MUST FAIL and MUST NOT suppress kink detection.
    c_forged_ev = json.loads(json.dumps(c_kink))
    for s in ("source", "recreation"):
        c_forged_ev["streams"][s]["elements"]["el"]["events"] = [
            {"frame": f, "reason": ["parameter_jump"]} for f in k_frames
        ]
    g_forged_ev = evaluate_gate(tr_kink, c_forged_ev)
    assert not g_forged_ev["passed"]
    metrics_ev = {f["metric"] for f in g_forged_ev["failures"]}
    assert "forged_curve_events" in metrics_ev and "position_stop_reaccel_kink" in metrics_ev, g_forged_ev

    # Unknown per-element gate key typo must raise ValueError immediately (both nested under gate and direct).
    for bad_cfg in (
        {"gate": {"elements": {"el": {"max_pos_err_pxx": 999.0}}}},
        {"elements": {"el": {"max_pos_err_pxx": 999.0}}},
    ):
        try:
            merge_gate_config(bad_cfg)
        except ValueError as exc:
            assert "max_pos_err_pxx" in str(exc)
        else:
            raise AssertionError(f"Typo in gate.elements accepted: {bad_cfg}")
    _, direct_ov = merge_gate_config({"elements": {"el": {"max_pos_err_px": 99.0}}})
    assert direct_ov["el"]["max_pos_err_px"] == 99.0

    # Missing tracks.streams.source.fps raises ValueError (no raw KeyError), and missing element in recreation frames is handled cleanly.
    tr_bad_meta = json.loads(json.dumps(tr_kink))
    del tr_bad_meta["streams"]["source"]["fps"]
    try:
        evaluate_gate(tr_bad_meta, c_kink)
    except ValueError as exc:
        assert "fps" in str(exc)
    else:
        raise AssertionError("Missing fps accepted")
    tr_missing_rec_el = json.loads(json.dumps(tr_two_el))
    for fk in tr_missing_rec_el["recreation"]:
        del tr_missing_rec_el["recreation"][fk]["bad"]
    c_missing_rec_el = predict_curves(tr_missing_rec_el)
    g_missing_rec = evaluate_gate(tr_missing_rec_el, c_missing_rec_el)
    assert not g_missing_rec["passed"] and any(f["element"] == "bad" and f["metric"] == "recreation_measured_frames" for f in g_missing_rec["failures"]), g_missing_rec

    # Smooth settle-to-stop (cinema-like S curve ending in a hold) must PASS.
    s_u = np.linspace(0.0, 1.0, 12)
    settle_x = np.concatenate([100.0 + 120.0 * (3.0 * s_u ** 2 - 2.0 * s_u ** 3), np.full(5, 220.0)])
    s_frames = list(range(len(settle_x)))
    tr_settle = _synthetic_tracks(
        s_frames, {f: _pose(x=v) for f, v in zip(s_frames, settle_x)}, origin=0,
        rec_frames=s_frames, rec_rows={f: _pose(x=v) for f, v in zip(s_frames, settle_x)}, rec_fps=24.0,
    )
    assert evaluate_gate(tr_settle, predict_curves(tr_settle))["passed"]

    # Unified 8-frame deliberate hold rule: 6-frame pause (< 8) FAILS, >= 8-frame pause warns & PASSES.
    short_pause_x = [100.0 + 10.0 * i for i in range(5)] + [140.0] * 7 + [140.0 + 10.0 * (i + 1) for i in range(5)]
    sp_f = list(range(len(short_pause_x)))
    tr_short_pause = _synthetic_tracks(
        sp_f, {f: _pose(x=v) for f, v in zip(sp_f, short_pause_x)}, origin=0,
        rec_frames=sp_f, rec_rows={f: _pose(x=v) for f, v in zip(sp_f, short_pause_x)}, rec_fps=24.0,
    )
    g_sp = evaluate_gate(tr_short_pause, predict_curves(tr_short_pause))
    assert not g_sp["passed"] and any(f["metric"] == "position_stop_reaccel_kink" for f in g_sp["failures"]), g_sp

    hold_x = [100.0 + 10.0 * i for i in range(5)] + [140.0] * 9 + [140.0 + 10.0 * (i + 1) for i in range(5)]
    h_frames = list(range(len(hold_x)))
    tr_hold = _synthetic_tracks(
        h_frames, {f: _pose(x=v) for f, v in zip(h_frames, hold_x)}, origin=0,
        rec_frames=h_frames, rec_rows={f: _pose(x=v) for f, v in zip(h_frames, hold_x)}, rec_fps=24.0,
    )
    g_hold = evaluate_gate(tr_hold, predict_curves(tr_hold))
    assert g_hold["passed"] and any("deliberate_hold" in w["metric"] for w in g_hold["warnings"]), g_hold

    # Exact 8-frame plateau with method="anchor-ncc" must NOT be truncated to 7 frames by sticky_ncc.
    exact8_x = [100.0 + 15.0 * i for i in range(8)] + [220.0] * 9 + [220.0 + 15.0 * (i + 1) for i in range(13)]
    e8_frames = list(range(1, 1 + len(exact8_x)))
    e8_rows = {f: dict(_pose(x=v), method="anchor-ncc") for f, v in zip(e8_frames, exact8_x)}
    tr_e8 = _synthetic_tracks(
        e8_frames, e8_rows, fps=24.0, origin=1,
        rec_frames=e8_frames, rec_rows=e8_rows, rec_fps=24.0, rec_origin=1,
    )
    g_e8 = evaluate_gate(tr_e8, predict_curves(tr_e8))
    assert g_e8["passed"] and any("deliberate_hold" in w["metric"] for w in g_e8["warnings"]), g_e8

    # Backtest Round-2 regression: 24fps H.264 re-encode single-frame scale jitter (1.0799->1.0636->1.0641->1.0468)
    # must NOT falsely trigger scale_stop_reaccel_kink.
    reenc24_scales = [1.102, 1.091, 1.0799, 1.0636, 1.0641, 1.0468, 1.036, 1.025, 1.014, 1.003]
    r24_f = list(range(936, 936 + len(reenc24_scales)))
    tr_r24 = _synthetic_tracks(
        r24_f, {f: _pose(x=1200.0 + 4.0 * i, scale=s) for i, (f, s) in enumerate(zip(r24_f, reenc24_scales))}, fps=24.0, origin=936,
        rec_frames=r24_f, rec_rows={f: _pose(x=1200.0 + 4.0 * i, scale=s) for i, (f, s) in enumerate(zip(r24_f, reenc24_scales))}, rec_fps=24.0, rec_origin=936,
    )
    assert evaluate_gate(tr_r24, predict_curves(tr_r24))["passed"]

    # Calibrated partial-shot element (e.g. visible only in last 9/28 = 32.1% of source & recreation) PASSES
    # when aligned_ratio is high, whereas mostly-broken source (2/28 = 7.1%) FAILS.
    p_frames = list(range(28))
    p_rows = {f: _pose(x=100.0 + f) for f in range(19, 28)}
    tr_partial = _synthetic_tracks(p_frames, p_rows, origin=0, rec_frames=p_frames, rec_rows=p_rows, rec_fps=24.0)
    assert evaluate_gate(tr_partial, predict_curves(tr_partial))["passed"]
    p_bad_rows = {f: _pose(x=100.0 + f) for f in (26, 27)}
    tr_too_low = _synthetic_tracks(p_frames, p_bad_rows, origin=0, rec_frames=p_frames, rec_rows=p_bad_rows, rec_fps=24.0)
    g_too_low = evaluate_gate(tr_too_low, predict_curves(tr_too_low))
    assert not g_too_low["passed"] and any(f["metric"] == "source_coverage_ratio" for f in g_too_low["failures"]), g_too_low

    # Stepped 2s animation (method="hold") must PASS without false kink failures.
    twos_x = [100.0 + 14.0 * (i // 2) for i in range(14)]
    t_frames = list(range(len(twos_x)))
    t_rows = {
        f: dict(_pose(x=v), method="hold" if f % 2 == 1 else "anchor-lk")
        for f, v in zip(t_frames, twos_x)
    }
    tr_twos = _synthetic_tracks(t_frames, t_rows, origin=0, rec_frames=t_frames, rec_rows=t_rows, rec_fps=24.0)
    assert evaluate_gate(tr_twos, predict_curves(tr_twos))["passed"]

    # Backtest regression 1: fast pre-segment slowing to gentle drift (~0.16%/f) with 1-frame jitter spikes
    # (-0.50%/+0.13%, -0.52%/+0.13%) must NOT trigger a false scale_stop_reaccel_kink.
    gun_scales = [
        1.072, 1.061, 1.050, 1.048, 1.0465, 1.0448, 1.0432, 1.0424, 1.0407,
        1.0357, 1.0370, 1.0352, 1.0335, 1.0318, 1.0266, 1.0279, 1.0262, 1.0245,
    ]
    g_f = list(range(28, 28 + len(gun_scales)))
    tr_gun = _synthetic_tracks(
        g_f, {f: _pose(scale=s) for f, s in zip(g_f, gun_scales)}, fps=60.0, origin=28,
        rec_frames=g_f, rec_rows={f: _pose(scale=s) for f, s in zip(g_f, gun_scales)}, rec_fps=60.0, rec_origin=28,
    )
    g_gun = evaluate_gate(tr_gun, predict_curves(tr_gun))
    assert g_gun["passed"], g_gun["failures"]

    # Backtest regression 2: reversal bounce (drop -> rise -> single-frame drop) must NOT cross the
    # opposite-direction lobe to pair two drops as a same-direction stop-and-reaccel kink.
    wm_scales = [1.040, 1.028, 1.016, 1.004, 1.000, 1.010, 1.020, 1.030, 1.040, 1.000, 1.000, 1.000]
    w_f = list(range(1, 1 + len(wm_scales)))
    tr_wm = _synthetic_tracks(
        w_f, {f: _pose(scale=s) for f, s in zip(w_f, wm_scales)}, fps=60.0, origin=1,
        rec_frames=w_f, rec_rows={f: _pose(scale=s) for f, s in zip(w_f, wm_scales)}, rec_fps=60.0, rec_origin=1,
    )
    g_wm = evaluate_gate(tr_wm, predict_curves(tr_wm))
    assert not any(f["metric"] == "scale_stop_reaccel_kink" for f in g_wm["failures"]), g_wm["failures"]

    # Backtest regression 3 (true positive): ease-out-cubic stopping (~0.07%/f) into sustained same-direction
    # drift (-0.51%..-1.54%/f) MUST still be caught as scale_stop_reaccel_kink.
    body_scales = [1.100, 1.080, 1.064, 1.053, 1.047, 1.0463, 1.0410, 1.0340, 1.0250, 1.0140, 1.0010, 0.9860, 0.9710]
    b_f = list(range(16, 16 + len(body_scales)))
    tr_body = _synthetic_tracks(
        b_f, {f: _pose(scale=s) for f, s in zip(b_f, body_scales)}, fps=60.0, origin=16,
        rec_frames=b_f, rec_rows={f: _pose(scale=s) for f, s in zip(b_f, body_scales)}, rec_fps=60.0, rec_origin=16,
    )
    g_body = evaluate_gate(tr_body, predict_curves(tr_body))
    assert not g_body["passed"] and any(f["metric"] == "scale_stop_reaccel_kink" and f["frame"] == 21 for f in g_body["failures"]), g_body["failures"]

    # Backtest regression 4: isolated 1-frame sticky anchor-ncc duplicate inside continuous ramp must PASS.
    ncc_scales = [1.050, 1.044, 1.038, 1.032, 1.032, 1.020, 1.014, 1.008]
    n_f = list(range(36, 36 + len(ncc_scales)))
    n_rows = {
        f: dict(_pose(scale=s), method="anchor-ncc" if i == 4 else "anchor-lk")
        for i, (f, s) in enumerate(zip(n_f, ncc_scales))
    }
    tr_ncc = _synthetic_tracks(n_f, n_rows, fps=60.0, origin=36, rec_frames=n_f, rec_rows=n_rows, rec_fps=60.0, rec_origin=36)
    assert evaluate_gate(tr_ncc, predict_curves(tr_ncc))["passed"]

    # 2. End-to-end CLI --gate tests on real rendered image sequences.
    gate_dir = root / "gate_e2e"
    src_dir = gate_dir / "src"
    rec_ok = gate_dir / "rec_ok"
    rec_shift = gate_dir / "rec_shift"
    rec_scale = gate_dir / "rec_scale"
    rec_lowcov = gate_dir / "rec_lowcov"
    _render_motion_clip(src_dir, "F{:04d}.png", 8, 24, 1)
    _render_motion_clip(rec_ok, "R{:04d}.png", 12, 36, 1)
    _render_motion_clip(rec_shift, "R{:04d}.png", 12, 36, 1, shift_xy=(22.0, 0.0), marker=True)
    _render_motion_clip(rec_scale, "R{:04d}.png", 12, 36, 1, scale_mul=1.10)
    _render_motion_clip(rec_lowcov, "R{:04d}.png", 12, 36, 1, blank_after=3)

    base_shot = {
        "anchor": 1,
        "source": {"directory": "src", "pattern": "F{:04d}.png", "range": [1, 8], "fps": 24, "origin": 1},
        "elements": [{"name": "card", "label": "Card", "preset": "object", "region": {"rect": [60, 40, 100, 80]}}],
    }
    cli_tool = Path(__file__).resolve().parents[2] / "tools" / "review.py"

    # Matching sequence -> exit 0.
    ok_shot = gate_dir / "shot_ok.json"
    ok_shot.write_text(json.dumps({**base_shot, "recreation": {"directory": "rec_ok", "pattern": "R{:04d}.png", "range": [1, 12], "fps": 36, "origin": 1}}))
    res_ok = subprocess.run([sys.executable, str(cli_tool), "track", str(ok_shot), "--out", str(gate_dir / "out_ok"), "--gate"], capture_output=True, text=True)
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
    assert json.loads((gate_dir / "out_ok" / "summary.json").read_text())["gate"]["passed"] is True

    # Position offset -> exit 1 + failure details.
    shift_shot = gate_dir / "shot_shift.json"
    shift_shot.write_text(json.dumps({**base_shot, "recreation": {"directory": "rec_shift", "pattern": "R{:04d}.png", "range": [1, 12], "fps": 36, "origin": 1}}))
    res_shift = subprocess.run([sys.executable, str(cli_tool), "track", str(shift_shot), "--out", str(gate_dir / "out_shift"), "--gate"], capture_output=True, text=True)
    assert res_shift.returncode == 1, res_shift.stdout + res_shift.stderr
    g_sh = json.loads((gate_dir / "out_shift" / "summary.json").read_text())["gate"]
    assert not g_sh["passed"] and any("pos_err_px" in f["metric"] for f in g_sh["failures"]), g_sh

    # Scale offset -> exit 1 + scale failure.
    scale_shot = gate_dir / "shot_scale.json"
    scale_shot.write_text(json.dumps({**base_shot, "recreation": {"directory": "rec_scale", "pattern": "R{:04d}.png", "range": [1, 12], "fps": 36, "origin": 1}}))
    assert main(["track", str(scale_shot), "--out", str(gate_dir / "out_scale"), "--gate"]) == 1
    g_sc = json.loads((gate_dir / "out_scale" / "summary.json").read_text())["gate"]
    assert not g_sc["passed"] and any("scale_err_pct" in f["metric"] for f in g_sc["failures"]), g_sc

    # Low coverage -> exit 1 + compared_ratio failure, and gate.enforce=true works without --gate.
    cov_shot = gate_dir / "shot_lowcov.json"
    cov_shot.write_text(json.dumps({
        **base_shot,
        "recreation": {"directory": "rec_lowcov", "pattern": "R{:04d}.png", "range": [1, 12], "fps": 36, "origin": 1},
        "gate": {"enforce": True},
    }))
    assert main(["track", str(cov_shot), "--out", str(gate_dir / "out_lowcov")]) == 1
    g_lc = json.loads((gate_dir / "out_lowcov" / "summary.json").read_text())["gate"]
    assert not g_lc["passed"] and any(f["metric"] in ("compared_ratio", "aligned_coverage_ratio", "recreation_coverage_ratio") for f in g_lc["failures"]), g_lc

    # Python API gate=True raises ReviewFailed after writing curves.json and summary.json.
    try:
        review.track(shift_shot, gate_dir / "out_py_gate", gate=True)
    except review.ReviewFailed as exc:
        assert not exc.result.gate["passed"] and (gate_dir / "out_py_gate" / "curves.json").is_file()
    else:
        raise AssertionError("review.track(..., gate=True) did not raise ReviewFailed on failing gate")
    triage_cases(gate_dir, base_shot, cli_tool)
    print("PASS gate_cases: anti-forgery, motion kinks, 2s/hold immunity, CLI --gate, gate.enforce, ReviewFailed")


def _corner_brightness(gray, rect):
    """Mean of the region where the recreation clips draw their white top-left marker."""
    x, y, w, h = rect
    return float(gray[y:y + max(1, int(h * 8 / 160)), x:x + max(1, int(w * 30 / 220))].mean())


def _check_original_on_top(packet, entries):
    for entry in entries:
        assert entry.get("tiles"), entry
        with Image.open(packet / entry["image"]) as im:
            gray = np.asarray(im.convert("L"))
        for column in entry["tiles"]:
            assert column["top"]["side"] == "source" and column["bottom"]["side"] == "recreation"
            # Only recreation frames carry the marker: the original must be on top.
            assert _corner_brightness(gray, column["top"]["rect"]) < 60, column
            assert _corner_brightness(gray, column["bottom"]["rect"]) > 180, column


def triage_cases(gate_dir, base_shot, cli_tool):
    from contextlib import redirect_stdout

    def run_default(shot_path, out):
        buffer = StringIO()
        with redirect_stdout(buffer):
            code = main(["track", str(shot_path), "--out", str(out)])
        return code, buffer.getvalue()

    # A 22 px offset that the experimental gate fails: the default run still exits 0 with no verdict.
    shift_shot = gate_dir / "shot_shift.json"
    code, text = run_default(shift_shot, gate_dir / "triage_shift")
    packet = gate_dir / "triage_shift"
    assert code == 0, text
    assert "PASS" not in text and "FAIL" not in text, text
    summary = json.loads((packet / "summary.json").read_text())
    assert "gate" not in summary and summary["triage"]["mode"] == "triage"
    for name in ("triage.json", "triage.md", "triage_worst.jpg", "triage_unmeasured.jpg", "triage_kinks.jpg"):
        assert (packet / name).is_file(), name
    tri = json.loads((packet / "triage.json").read_text())
    assert tri["worst_differences"] and tri["worst_differences"][0]["position_px"] > 15
    _check_original_on_top(packet, tri["worst_differences"])
    markdown = (packet / "triage.md").read_text(encoding="utf8")
    assert "PASS" not in markdown and "FAIL" not in markdown and "ORIGINAL on top" in markdown

    # A recreation that loses the card after three frames: unmeasured frames are listed separately,
    # never as differences or kinks, and the default run gives no verdict.
    cov_shot = gate_dir / "shot_lowcov_triage.json"
    cov_shot.write_text(json.dumps({**base_shot, "recreation": {"directory": "rec_lowcov", "pattern": "R{:04d}.png",
                                                                "range": [1, 12], "fps": 36, "origin": 1}}))
    code, text = run_default(cov_shot, gate_dir / "triage_lowcov")
    assert code == 0 and "PASS" not in text and "FAIL" not in text, text
    tri = json.loads((gate_dir / "triage_lowcov" / "triage.json").read_text())
    gaps = tri["unmeasured"]["elements"]
    assert len(gaps) == 1 and gaps[0]["streams"]["recreation"]["runs"] == [[4, 12]], gaps
    assert gaps[0]["streams"]["recreation"]["unmeasured"] == 9 and gaps[0]["note"].endswith("not a recreation failure")
    assert all(w["recreation_frame"] <= 3 for w in tri["worst_differences"]), tri["worst_differences"]
    assert all(not (k["side"] == "recreation" and k["frame"] >= 4) for k in tri["kink_candidates"])
    assert "not a recreation failure" in (gate_dir / "triage_lowcov" / "triage.md").read_text(encoding="utf8")

    # Two chained ease-outs in the recreation: a stop-and-reaccelerate candidate, drawn original over recreation.
    ease = [0.0, 0.48, 0.78, 0.94, 0.99, 1.0]
    xs = [30.0 * u for u in ease] + [30.0 + 30.0 * u for u in ease[1:]] + [60.0]
    _render_motion_clip(gate_dir / "rec_kink", "R{:04d}.png", 12, 36, 1, marker=True, xs=xs)
    kink_shot = gate_dir / "shot_kink.json"
    kink_shot.write_text(json.dumps({**base_shot, "recreation": {"directory": "rec_kink", "pattern": "R{:04d}.png",
                                                                 "range": [1, 12], "fps": 36, "origin": 1}}))
    code, text = run_default(kink_shot, gate_dir / "triage_kink")
    assert code == 0 and "PASS" not in text and "FAIL" not in text, text
    tri = json.loads((gate_dir / "triage_kink" / "triage.json").read_text())
    stops = [k for k in tri["kink_candidates"] if k["side"] == "recreation" and k["kind"] == "stop_reaccel"]
    assert stops and any(5 <= k["frame"] <= 7 for k in stops), tri["kink_candidates"]
    assert all(k["status"] == "candidate: needs human review" for k in tri["kink_candidates"])
    drawn = [k for k in stops if k["image"] == "triage_kinks.jpg"]
    assert drawn and any("candidate" in k["status"] for k in drawn)
    _check_original_on_top(gate_dir / "triage_kink", drawn)
    assert len(drawn[0]["tiles"]) == 3  # candidate frame and its neighbours
    print("PASS triage_cases: default exit 0 with no verdict, unmeasured listed separately, "
          "kink candidates, ORIGINAL above RECREATION in every sheet")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(Path(directory)/"tracking")
