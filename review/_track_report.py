"""Time alignment, diagnostic images and sequence discovery for element tracking."""
from collections import defaultdict
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

from ._cv import cv
from .track import dump

from ._track_curves import QUANTITIES, curves
from ._track_gate import evaluate_gate, kink_candidates
from ._track_images import (BG, INK, color_for, font, inspection_pair, pair_sheet, preview, resized,
                            rgb, TILE_WIDTH, tile, tile_sheet, warped_mask)
from ._track_predict import predict_curves

GATE_NOTE = ("Note: --gate / gate.enforce is experimental. Its thresholds have not been backtested against "
             "human review on approved recreations; do not use it to block delivery.")
UNMEASURED_NOTE = ("Unmeasured means the tracker could not verify the element in that frame. "
                   "It is not a recreation failure. Check the paired images.")
TRIAGE_NOTE = ("Review list for a person. It gives no pass/fail verdict. Every image shows the ORIGINAL "
               "on top and the RECREATION below.")


def thumbnail(image, width, height):
    pic = Image.fromarray(cv().cvtColor(image, cv().COLOR_BGR2RGB))
    pic.thumbnail((width,height))
    return pic


def sheet(cards, columns, path, face, width=440, height=245):
    columns = min(columns, len(cards))
    line_height = face.getbbox("Ag")[3]+6
    captions = max(len(lines) for _,lines in cards)
    cell = height+line_height*captions+12
    canvas = Image.new("RGB", (columns*width, math.ceil(len(cards)/columns)*cell), BG)
    draw = ImageDraw.Draw(canvas)
    for i,(image,lines) in enumerate(cards):
        x,y = i%columns*width, i//columns*cell
        pic = thumbnail(image,width-8,height)
        canvas.paste(pic,(x+(width-pic.width)//2,y+(height-pic.height)//2))
        for j,line in enumerate(lines):
            draw.text((x+6,y+height+j*line_height+3), line, fill=INK, font=face)
    canvas.save(path, quality=91)


def aligned(rows, name, at):
    nearest = round(at)
    if abs(nearest-at) < 1e-8:
        return rows.get(nearest, {}).get(name)
    low = math.floor(at)
    left, right = (rows.get(i, {}).get(name) for i in (low,low+1))
    if not left or not right:
        return None
    result = {}
    for q in QUANTITIES:
        delta = right[q]-left[q]
        if q == "rot":
            delta = (delta+180)%360-180
        result[q] = left[q]+(at-low)*delta
    return result


def comparison_picks(samples, count):
    """Rank by RMS displacement, preferring distinct elements and separated times."""
    ordered = sorted(samples, key=lambda s: -s["rms_px"])
    chosen = []
    elements = set()
    for distinct in (True, False):
        for sample in ordered:
            if len(chosen) >= count:
                return chosen
            if distinct and sample["element"] in elements:
                continue
            if all(abs(sample["seconds"]-other["seconds"]) >= .15-1e-9 for other in chosen):
                chosen.append(sample)
                elements.add(sample["element"])
    return chosen


def summary_and_picks(shot, rows):
    coverage = {side: {n: {"measured": sum(r[n] is not None for r in data.values()), "total": len(data)}
                       for n in shot.specs} for side,data in rows.items()}
    result = dict(coverage=coverage, comparison={}, worst=[])
    if "recreation" not in rows:
        return result, [], []
    spec = shot.streams["recreation"]
    moments = {}
    candidates = []
    for name in shot.specs:
        samples = []
        y,x = np.nonzero(shot.masks[name])
        radius = math.sqrt(x.var()+y.var())
        for f,frame in rows["source"].items():
            t = shot.time("source", f)
            at = t*spec["fps"]+spec["origin"]
            a,b = frame[name], aligned(rows["recreation"], name, at)
            if not a or not b:
                continue
            pos = math.hypot(a["x"]-b["x"], a["y"]-b["y"])
            # Anchor-relative scale percentage points (|delta_scale| * 100), matching _track_gate.py.
            ds = abs(a["scale"]-b["scale"])
            dr = abs((a["rot"]-b["rot"]+180)%360-180)
            # RMS displacement between the two warped anchor masks.
            linear = ds**2 + 4*a["scale"]*b["scale"]*math.sin(math.radians(dr)/2)**2
            rms = math.sqrt(pos**2 + radius**2*linear)
            sample = dict(element=name, frame=f, seconds=t, recreation_frame=at, scale_pct=ds*100,
                          rotation_deg=dr, position_px=pos, rms_px=rms)
            samples.append(sample)
            if f not in moments or rms > moments[f]["rms_px"]:
                moments[f] = sample
        candidates.extend(samples)
        entry = {"count": len(samples)}
        for key in ("scale_pct","rotation_deg","position_px"):
            values = [s[key] for s in samples]
            entry[key] = dict(median=float(np.median(values)), max=max(values)) if values else None
        entry["worst"] = sorted(samples, key=lambda s:-s["rms_px"])[:3]
        result["comparison"][name] = entry
    result["worst"] = sorted(moments.values(), key=lambda s:-s["rms_px"])[:max(3,shot.cfg.get("compare_count",3))]
    return result, comparison_picks(candidates, shot.cfg.get("compare_count", 3)), candidates


def error_text(m):
    return f"{m['scale_pct']:.2f}% scale   {m['rotation_deg']:.2f} deg   {m['position_px']:.2f} px"


def frame_near(shot, from_side, f, to_side):
    """Nearest actual frame of to_side at the time of from_side frame f, clamped to its range."""
    s = shot.streams[to_side]
    at = shot.time(from_side, f)*s["fps"] + s["origin"]
    a, b = s["range"]
    return int(min(b, max(a, round(at))))


def frame_runs(frames):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def frame_tile(shot, rows, centres, side, f, name):
    im = shot.read(side, f)
    row = rows[side].get(f, {}).get(name)
    if row:
        return tile(im, warped_mask(shot, name, row, centres[name], im), color_for(shot, name)), True
    return rgb(resized(im, TILE_WIDTH)), False


def pair_column(shot, rows, centres, name, source_frame, recreation_frame, top_mark="", bottom_mark=""):
    """One column: original frame on top, the time-matched recreation frame below."""
    picture, ok = frame_tile(shot, rows, centres, "source", source_frame, name)
    stamp = f"F{source_frame}  {shot.time('source', source_frame):.3f}s" + ("" if ok else "  unmeasured")
    column = dict(top=(picture, f"ORIGINAL  {stamp}{top_mark}"), top_frame=source_frame)
    if "recreation" in rows and recreation_frame is not None:
        picture, ok = frame_tile(shot, rows, centres, "recreation", recreation_frame, name)
        stamp = f"F{recreation_frame}  {shot.time('recreation', recreation_frame):.3f}s" + ("" if ok else "  unmeasured")
        column.update(bottom=(picture, f"RECREATION  {stamp}{bottom_mark}"), bottom_frame=recreation_frame)
    else:
        column.update(bottom=(None, "RECREATION"), bottom_frame=None, bottom_missing="no recreation stream")
    return column


def attach_tiles(entries, columns_of, layout, image):
    """Record which sheet row and tile rectangles show each entry."""
    for row, (entry_ids, columns) in enumerate(columns_of, 1):
        tiles = [dict(top=dict(side="source", frame=c["top_frame"], rect=r["top"]),
                      bottom=dict(side="recreation", frame=c["bottom_frame"], rect=r["bottom"]))
                 for c, r in zip(columns, layout[row-1])]
        for entry in entries:
            if entry["id"] in entry_ids:
                entry.update(image=image, image_row=row, tiles=tiles)


def triage(shot, out, rows, centres, samples, tracks_data, curves_data):
    """Write triage.json, triage.md and three ORIGINAL-over-RECREATION sheets. No verdict."""
    has_rec = "recreation" in rows
    label = {n: e["label"] for n, e in shot.specs.items()}

    # 1. Largest differences from the original.
    worst, sheet_rows = [], []
    picks = sorted(comparison_picks(samples, int(shot.cfg.get("triage_count", 6))), key=lambda m: -m["rms_px"])
    for k, m in enumerate(picks, 1):
        a, b = shot.streams["recreation"]["range"]
        rf = int(min(b, max(a, round(m["recreation_frame"]))))
        worst.append(dict(id=k, element=m["element"], label=label[m["element"]], source_frame=m["frame"],
                          recreation_frame=rf, recreation_time_frame=m["recreation_frame"], seconds=m["seconds"],
                          position_px=m["position_px"], scale_pct=m["scale_pct"], rotation_deg=m["rotation_deg"],
                          rms_px=m["rms_px"]))
        column = pair_column(shot, rows, centres, m["element"], m["frame"], rf)
        title = (f"#{k}  {label[m['element']]}   RMS {m['rms_px']:.2f} px   position {m['position_px']:.2f} px   "
                 f"scale {m['scale_pct']:.2f}%   rotation {m['rotation_deg']:.2f} deg")
        sheet_rows.append(({k}, dict(title=title, columns=[column])))
    empty = "No time-aligned measurements" if has_rec else "Source only: no recreation to compare"
    layout = pair_sheet([item for _, item in sheet_rows], out/"triage_worst.jpg", shot, empty)
    attach_tiles(worst, [(ids, item["columns"]) for ids, item in sheet_rows], layout, "triage_worst.jpg")

    # 2. Unmeasured elements and frames. Listed separately: not a recreation failure.
    unmeasured, sheet_rows = [], []
    for name in shot.specs:
        streams = {}
        for side, data in rows.items():
            a, b = shot.streams[side]["range"]
            missing = [f for f in range(a, b+1) if data.get(f, {}).get(name) is None]
            streams[side] = dict(unmeasured=len(missing), total=b-a+1, ratio=len(missing)/(b-a+1),
                                 runs=frame_runs(missing))
        if not any(s["unmeasured"] for s in streams.values()):
            continue
        entry = dict(id=len(unmeasured)+1, element=name, label=label[name], streams=streams,
                     note="unmeasured: not a recreation failure")
        unmeasured.append(entry)
        columns = []
        for side in rows:
            gaps = streams[side]["runs"]
            if not gaps:
                continue
            lo, hi = max(gaps, key=lambda r: (r[1]-r[0], -r[0]))
            f = (lo+hi)//2
            if side == "source":
                columns.append(pair_column(shot, rows, centres, name, f, frame_near(shot, side, f, "recreation")
                                           if has_rec else None, top_mark="  <gap>"))
            else:
                columns.append(pair_column(shot, rows, centres, name, frame_near(shot, side, f, "source"), f,
                                           bottom_mark="  <gap>"))
        counts = "   ".join(f"{side} {s['unmeasured']}/{s['total']} unmeasured" for side, s in streams.items())
        sheet_rows.append(({entry["id"]}, dict(title=f"#{entry['id']}  {label[name]}   {counts}   (not a recreation failure)",
                                              columns=columns)))
    layout = pair_sheet([item for _, item in sheet_rows], out/"triage_unmeasured.jpg", shot,
                        "Every element was measured in every frame")
    attach_tiles(unmeasured, [(ids, item["columns"]) for ids, item in sheet_rows], layout, "triage_unmeasured.jpg")

    # 3. Curve kink candidates, recomputed from the measured tracks.
    kinks = kink_candidates(tracks_data, curves_data, config=shot.cfg)
    groups = {}
    for c in kinks:
        groups.setdefault((c["side"], c["element"], c["frame"]), []).append(c)
    limit = int(shot.cfg.get("triage_images", 12))
    sheet_rows = []
    for k, ((side, name, f), members) in enumerate(list(groups.items())[:limit], 1):
        a, b = shot.streams[side]["range"]
        columns = []
        for g in sorted({max(a, f-1), f, min(b, f+1)}):
            mark = "  <candidate>" if g == f else ""
            if side == "source":
                columns.append(pair_column(shot, rows, centres, name, g,
                                           frame_near(shot, side, g, "recreation") if has_rec else None,
                                           top_mark=mark))
            else:
                columns.append(pair_column(shot, rows, centres, name, frame_near(shot, side, g, "source"), g,
                                           bottom_mark=mark))
        kinds = ", ".join(sorted({f"{c['channel']} {c['kind']}" for c in members}))
        sheet_rows.append(({c["id"] for c in members},
                           dict(title=f"#{k}  {side} {label[name]} F{f}   {kinds}   (needs human review)", columns=columns)))
    layout = pair_sheet([item for _, item in sheet_rows], out/"triage_kinks.jpg", shot, "No kink candidates")
    attach_tiles(kinks, [(ids, item["columns"]) for ids, item in sheet_rows], layout, "triage_kinks.jpg")
    for c in kinks:
        c.setdefault("image", None)
        c["label"] = label[c["element"]]

    data = dict(mode="triage", note=TRIAGE_NOTE, worst_differences=worst,
                unmeasured=dict(note=UNMEASURED_NOTE, elements=unmeasured), kink_candidates=kinks,
                files=dict(worst="triage_worst.jpg", unmeasured="triage_unmeasured.jpg", kinks="triage_kinks.jpg",
                           json="triage.json", markdown="triage.md"))
    dump(out/"triage.json", data)
    (out/"triage.md").write_text(triage_markdown(data, has_rec), encoding="utf8")
    return data


def _num(value, fmt=".2f"):
    return "-" if value is None else format(value, fmt)


def triage_markdown(data, has_rec):
    lines = ["# Tracking triage / 逐帧追踪挑帧清单", "",
             "No pass/fail verdict. 本清单只给人挑帧审阅，不下通过 / 不通过结论。",
             "Every image: ORIGINAL on top, RECREATION below. 图件一律上原片、下复刻。", "",
             "## 1. Largest differences / 和原片差得最多的几帧", ""]
    if data["worst_differences"]:
        lines += ["| # | element | original F | recreation F | time s | position px | scale % | rotation deg | RMS px | image row |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for w in data["worst_differences"]:
            lines.append(f"| {w['id']} | {w['label']} | {w['source_frame']} | {w['recreation_frame']} | {w['seconds']:.3f} | "
                         f"{w['position_px']:.2f} | {w['scale_pct']:.2f} | {w['rotation_deg']:.2f} | {w['rms_px']:.2f} | "
                         f"`{w['image']}` #{w['image_row']} |")
    else:
        lines.append("None." if has_rec else "Source only: no recreation to compare.")
    lines += ["", "## 2. Unmeasured: not a recreation failure / 量不到的元素和帧（不算复刻错）", "",
              data["unmeasured"]["note"], "量不到只说明追踪器没法核实这一帧，不等于复刻做错了；请看对应的上下对比图。", ""]
    if data["unmeasured"]["elements"]:
        lines += ["| # | element | stream | unmeasured / total | ratio | frame ranges | image row |",
                  "|---|---|---|---|---|---|---|"]
        for u in data["unmeasured"]["elements"]:
            for side, s in u["streams"].items():
                ranges = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in s["runs"]) or "-"
                where = f"`{u['image']}` #{u['image_row']}" if u.get("image") else "-"
                lines.append(f"| {u['id']} | {u['label']} | {side} | {s['unmeasured']}/{s['total']} | {s['ratio']:.2f} | "
                             f"{ranges} | {where} |")
    else:
        lines.append("None.")
    lines += ["", "## 3. Kink candidates: needs human review / 曲线拐点候选（待人审）", "",
              "Recomputed from the measured tracks. Candidates only, not failures. 只是候选，不是失败项。", ""]
    if data["kink_candidates"]:
        lines += ["| # | stream | element | channel | frame | time s | kind | v_pre | v_valley | v_post | unit | image row |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in data["kink_candidates"]:
            where = f"`{c['image']}` #{c['image_row']}" if c.get("image") else "not drawn (image limit)"
            lines.append(f"| {c['id']} | {c['side']} | {c['label']} | {c['channel']} | {c['frame']} | {c['seconds']:.3f} | "
                         f"{c['kind']} | {_num(c['v_pre'])} | {_num(c['v_valley'])} | {_num(c['v_post'])} | "
                         f"{c['unit'] or '-'} | {where} |")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def report(shot, out, rows, centres, tracks_data=None, gate=False):
    """Write the packet. Default: a verdict-free triage. gate=True adds the experimental gate verdict."""
    if tracks_data is None:
        tracks_data = dict(anchor=shot.cfg["anchor"], centres=centres, streams=shot.streams, **rows)
    curves_data = predict_curves(tracks_data, config=shot.cfg)
    dump(out/"curves.json", curves_data)
    result, picks, samples = summary_and_picks(shot, rows)
    gate_result = None
    if gate:
        gate_result = evaluate_gate(tracks_data, curves_data, config=shot.cfg, summary=result)
        result["gate"] = dict(gate_result, experimental=True, note=GATE_NOTE)
    curves(shot, rows, out/"curves.png", curves_data=curves_data)
    result["triage"] = triage(shot, out, rows, centres, samples, tracks_data, curves_data)
    dump(out/"summary.json", result)
    cards = []
    for side,data in rows.items():
        for name,e in shot.specs.items():
            accepted = [(f,r[name]) for f,r in data.items() if r[name]]
            def quality(item):
                row = item[1]
                return min(row["cc"],row["audit_cc"]) if e["audit_min"] is not None else row["cc"]
            ordered = sorted(accepted,key=quality)
            chosen = ordered[:1]
            special = next((item for item in ordered if item not in chosen and
                            ("init" in item[1]["seed"] or item[1]["method"] == "hold")), None)
            if special:
                chosen.append(special)
            for f,row in chosen:
                im = shot.read(side,f)
                mask = warped_mask(shot, name, row, centres[name], im)
                overview, detail = inspection_pair(im, mask, color_for(shot, name))
                audit = row["audit_cc"]
                score = "undefined" if audit is None else f"{audit:.3f}"
                caption = f"CC {row['cc']:.3f}    Footprint {score}"
                label = f"{side.title()} F{f}    {e['label']}"
                method = f"Method  {row['method']}"
                if row["seed"] != row["method"]:
                    method += f"    Seed  {row['seed']}"
                cards.extend([(overview, label, caption), (detail, f"2x detail    {e['label']}", method)])
    if not cards:
        cards = [(rgb(resized(shot.anchor, TILE_WIDTH)), "No measured footprints", "")]
    tile_sheet(cards, 4 if len(cards)>8 else 2, out/"overlay.jpg", shot)
    files = ["tracks.json","curves.json","summary.json","curves.png","overlay.jpg",
             "triage.json","triage.md","triage_worst.jpg","triage_unmeasured.jpg","triage_kinks.jpg"]
    if "recreation" in rows:
        cards = []
        for side in rows:
            for m in picks:
                f = m["frame"] if side == "source" else round(m["recreation_frame"])
                name = m["element"]
                im = shot.read(side, f)
                mask = warped_mask(shot, name, rows[side][f][name], centres[name], im)
                picture = tile(im, mask, color_for(shot, name))
                title = f"{side.title()} F{f}    {shot.specs[name]['label']}    {shot.time(side,f):.3f} s"
                cards.append((picture, title, error_text(m)))
        if not cards:
            cards.append((rgb(resized(shot.anchor, TILE_WIDTH)), "No time-aligned measurements", ""))
        tile_sheet(cards, max(1,len(picks)), out/"compare.jpg", shot)
        files.append("compare.jpg")
    for name,e in shot.specs.items():
        counts = [f"{side} {v[name]['measured']}/{v[name]['total']}" for side,v in result["coverage"].items()]
        print(e["label"]+"   "+"   ".join(counts))
    for m in result["worst"][:3]:
        print(f"F{m['frame']}   {shot.specs[m['element']]['label']}   {error_text(m)}")
    t = result["triage"]
    print(f"Triage for human review: {len(t['worst_differences'])} largest differences, "
          f"{len(t['unmeasured']['elements'])} element(s) with unmeasured frames (not recreation failures), "
          f"{len(t['kink_candidates'])} kink candidate(s)")
    if gate_result is not None:
        print(GATE_NOTE, file=sys.stderr)
        status = "PASS" if gate_result["passed"] else f"FAIL ({len(gate_result['failures'])} failure(s))"
        print(f"Experimental gate {status}")
        for fail in gate_result["failures"]:
            print(f"  FAIL {fail['element']} [{fail['metric']}]: {fail['message']}")
    for filename in files:
        print((out/filename).resolve())
    return result


def discover(directory, root, fps):
    folder = Path(directory).resolve()
    groups = defaultdict(list)
    for p in folder.iterdir():
        m = re.fullmatch(r"(.*?)(\d+)(\.(?:png|jpe?g))", p.name, re.I)
        if m:
            groups[m[1],m[3]].append((int(m[2]),m[2]))
    if not groups or fps <= 0:
        raise ValueError(f"{directory}: need numbered images and positive fps")
    (prefix,suffix), frames = max(groups.items(),key=lambda item: len(item[1]))
    frames.sort()
    width = min(len(digits) for _,digits in frames)
    pattern = prefix.replace("{","{{").replace("}","}}")+"{:0"+str(width)+"d}"+suffix
    a,b = frames[0][0],frames[-1][0]
    if len(frames)!=b-a+1 or any(pattern.format(i)!=prefix+digits+suffix for i,digits in frames):
        raise ValueError(f"{directory}: sequence has gaps or inconsistent padding; choose a consecutive range manually")
    try:
        directory = os.path.relpath(folder, root)
    except ValueError:  # Different Windows drive.
        directory = str(folder)
    return dict(directory=directory, pattern=pattern, range=[a,b], origin=a, fps=fps)


def starter(opts):
    path = Path(opts["out"]).resolve()
    if path.exists():
        raise ValueError(f"Starter already exists: {path}")
    cfg = {side: discover(opts[side],path.parent,opts[side+"_fps"]) for side in ("source","recreation") if opts[side]}
    source = cfg["source"]
    a,b = source["range"]
    anchor = opts["anchor"]
    if anchor is not None and not a <= anchor <= b:
        raise ValueError(f"anchor must be in [{a},{b}]")
    path.parent.mkdir(parents=True,exist_ok=True)
    best_score, best = -1.,a
    cards = []
    for f in range(a,b+1):
        frame_path = path.parent/source["directory"]/source["pattern"].format(f)
        image = cv().imread(str(frame_path))
        if image is None:
            raise ValueError(f"Unreadable frame: {frame_path}")
        if anchor is None:
            score = cv().Laplacian(cv().cvtColor(image,cv().COLOR_BGR2GRAY),cv().CV_32F).var()
            if score > best_score:
                best_score,best = score,f
        small = cv().resize(image,(240,max(1,round(240*image.shape[0]/image.shape[1]))),interpolation=cv().INTER_AREA)
        cards.append((small,[f"F{f}"]))
        if len(cards)==60 or f==b:
            target = path.with_name(f"{path.stem}_frames_{f-len(cards)+1}.jpg")
            sheet(cards,5,target,font(size=13),width=240,height=140)
            print(target)
            cards.clear()
    h,w = image.shape[:2]
    cfg.update(anchor=best if anchor is None else anchor,
               elements=[dict(name="subject",label="Subject",preset="object",
                              region={"rect":[w//4,h//4,max(1,w//2),max(1,h//2)]})])
    dump(path,cfg)
    print(f"{path}   anchor {cfg['anchor']}")
