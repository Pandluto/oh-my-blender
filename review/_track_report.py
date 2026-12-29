"""Time alignment, diagnostic images and sequence discovery for element tracking."""
from collections import defaultdict
import math
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from ._cv import cv
from .track import dump

from ._track_curves import QUANTITIES, curves
from ._track_images import (BG, INK, color_for, font, inspection_pair, preview, resized,
                            rgb, TILE_WIDTH, tile, tile_sheet, warped_mask)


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
        return result, []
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
    return result, comparison_picks(candidates, shot.cfg.get("compare_count", 3))


def error_text(m):
    return f"{m['scale_pct']:.2f}% scale   {m['rotation_deg']:.2f} deg   {m['position_px']:.2f} px"


def report(shot, out, rows, centres):
    result, picks = summary_and_picks(shot, rows)
    dump(out/"summary.json", result)
    curves(shot,rows,out/"curves.png")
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
    files = ["tracks.json","summary.json","curves.png","overlay.jpg"]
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
