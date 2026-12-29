"""Full-resolution tracking plots drawn with Pillow."""
import math

import numpy as np
from PIL import Image, ImageDraw

from ._track_images import BG, INK, MUTED, color_for, font
from ._track_predict import evaluate_segment, wrap_deg

QUANTITIES = {"scale": "Scale (x)", "rot": "Rotation (deg)", "x": "Centre X (px)", "y": "Centre Y (px)"}
SOURCE, RECREATION = "#67d9ff", "#ffc45e"
FIT_SOURCE, FIT_RECREATION = "#2f8fb8", "#c88928"
SPIKE = "#ff6b6b"
MISSING, GRID, ANCHOR = "#493d52", "#526375", "#e3d4fc"


def ticks(lo, hi, quantum=0):
    """Prefer five aligned tick marks with representable, easily read labels."""
    ideal = (hi - lo) / 4.5
    power = 10 ** math.floor(math.log10(ideal))
    candidates = []
    for decade in (power / 10, power, power * 10):
        for factor in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5):
            step = factor * decade
            if quantum and (step < quantum or not math.isclose(step / quantum, round(step / quantum))):
                continue
            first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
            count = last - first + 1
            score = (not 4 <= count <= 6, factor not in (1, 2, 2.5, 5), abs(math.log(step / ideal)))
            candidates.append((score, first, last, step))
    _, first, last, step = min(candidates)
    return [i * step for i in range(first, last + 1)]


def axis(values, quantity):
    quantum = {"scale": .001, "rot": .01, "x": 1, "y": 1}[quantity]
    low, high = min(values), max(values)
    span = max((high - low) * 1.10, 4.5 * quantum)
    middle = (low + high) / 2
    lo, hi = middle - span / 2, middle + span / 2
    marks = ticks(lo, hi, quantum)
    # A narrow range with integer-pixel labels can straddle just three
    # multiples of two. Include the nearer fourth tick in that case.
    if len(marks) == 3:
        step = marks[1] - marks[0]
        if marks[0] - lo >= hi - marks[-1]:
            lo = marks[0] - step
            marks.insert(0, lo)
        else:
            hi = marks[-1] + step
            marks.append(hi)
    return lo, hi, marks[:6]


def number(value, quantity):
    if quantity in ("x", "y"):
        return f"{value:.0f}"
    places = 3 if quantity == "scale" else 2
    label = f"{value:.{places}f}"
    return label[:-1] if label.endswith("0") else label


def missing_ranges(shot, rows, name):
    half_frame = .5 / shot.streams["source"]["fps"]
    intervals = []
    for f, row in rows["source"].items():
        if row[name] is None:
            t = shot.time("source", f)
            if intervals and t - half_frame <= intervals[-1][1] + 1e-9:
                intervals[-1] = (intervals[-1][0], t + half_frame)
            else:
                intervals.append((t - half_frame, t + half_frame))
    return intervals


def _draw_legend(draw, face, shot, has_recreation, has_curves):
    anchor = shot.time("source", shot.cfg["anchor"])
    x = 18
    items = [("Source measured", "dot", SOURCE)]
    if has_curves:
        items.append(("Predicted", "ring", SOURCE))
        items.append(("Fitted", "line", FIT_SOURCE))
    if has_recreation:
        items.append(("Recreation", "line", RECREATION))
    items.extend([
        ("Source unmeasured", "box", MISSING),
        (f"Anchor F{shot.cfg['anchor']} ({anchor:.3f}s)", "vline", ANCHOR),
    ])
    for label, kind, color in items:
        if kind == "dot":
            draw.ellipse((x + 6, 25, x + 16, 35), fill=color)
            offset = 24
        elif kind == "ring":
            draw.ellipse((x + 4, 24, x + 16, 36), outline=color, width=2)
            offset = 24
        elif kind == "line":
            draw.line((x, 30, x + 22, 30), fill=color, width=3)
            offset = 30
        elif kind == "box":
            draw.rectangle((x, 21, x + 20, 38), fill=color)
            offset = 28
        else:
            draw.line((x + 10, 17, x + 10, 43), fill=color, width=2)
            offset = 26
        draw.text((x + offset, 30), label, font=face, fill=INK, anchor="lm")
        x += draw.textlength(label, font=face) + offset + 34


def _segment_points(seg, quantity, shot, side, px, py):
    a, b = int(seg["start"]), int(seg["end"])
    if b <= a:
        return []
    count = max(2, min(400, (b - a) * 4 + 1))
    fs = np.linspace(a, b, count)
    ys = evaluate_segment(seg, fs)
    runs = []
    cur = []
    prev_val = None
    for f, y_val in zip(fs, ys):
        val = wrap_deg(y_val) if quantity == "rot" else float(y_val)
        if quantity == "rot" and prev_val is not None and abs(val - prev_val) > 180.0:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
        t = (float(f) - shot.streams[side]["origin"]) / shot.streams[side]["fps"]
        cur.append((px(t), py(val)))
        prev_val = val
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def curves(shot, rows, path, curves_data=None):
    w, h, header = 500, 325, 64
    canvas = Image.new("RGB", (4 * w, header + h * len(shot.specs)), BG)
    draw = ImageDraw.Draw(canvas)
    title, face, small = font(shot, 24), font(shot, 20), font(shot, 16)
    anchor = shot.time("source", shot.cfg["anchor"])
    _draw_legend(draw, face, shot, "recreation" in rows, curves_data is not None)

    times = [shot.time(side, f) for side, data in rows.items() for f in data]
    half_frame = .5 / shot.streams["source"]["fps"]
    start = min(min(times), anchor) - half_frame
    end = max(max(times), anchor) + half_frame
    xticks = ticks(start, end)
    stream_curves = (curves_data or {}).get("streams", {})

    for i, (name, e) in enumerate(shot.specs.items()):
        y = header + i * h
        draw.line((12, y, canvas.width - 12, y), fill="#445361")
        draw.rectangle((17, y + 14, 22, y + 37), fill=color_for(shot, name))
        draw.text((33, y + 26), e["label"], font=title, fill=INK, anchor="lm")
        gaps = missing_ranges(shot, rows, name)
        for j, (q, label) in enumerate(QUANTITIES.items()):
            left, right = j * w + 72, (j + 1) * w - 28
            top, bottom = y + 79, y + h - 40
            draw.text((left, y + 60), label, font=face, fill=INK, anchor="lm")
            values = [r[name][q] for data in rows.values() for r in data.values() if r[name] is not None]
            if stream_curves:
                for side in ("source", "recreation"):
                    ch = stream_curves.get(side, {}).get("elements", {}).get(name, {}).get("parameters", {}).get(q)
                    if not ch:
                        continue
                    for s in ch["samples"]:
                        if s["value"] is not None:
                            values.append(s["value"])
                        if s["fitted"] is not None:
                            values.append(s["fitted"])

            def px(t):
                return left + (t - start) / (end - start) * (right - left)

            draw.rectangle((left, top, right, bottom), fill="#1e2935")
            for a, b in gaps:
                draw.rectangle((px(a), top, px(b), bottom), fill=MISSING)
            for t in xticks:
                gx = px(t)
                draw.line((gx, top, gx, bottom), fill="#3a4956")
                step = xticks[1] - xticks[0] if len(xticks) > 1 else end - start
                precision = max(0, -math.floor(math.log10(step)) + 1)
                stamp = f"{t:.{precision}f}"
                if "." in stamp:
                    stamp = stamp.rstrip("0").rstrip(".")
                draw.text((gx, bottom + 8), stamp + "s", font=small, fill=MUTED, anchor="mt")
            if values:
                lo, hi, yticks = axis(values, q)

                def py(v):
                    return bottom - (v - lo) / (hi - lo) * (bottom - top)

                for v in yticks:
                    draw.line((left, py(v), right, py(v)), fill=GRID)
                    draw.text((left - 7, py(v)), number(v, q), font=small, fill=MUTED, anchor="rm")
            draw.line((px(anchor), top, px(anchor), bottom), fill=ANCHOR, width=1)
            if not values:
                draw.text(((left + right) / 2, (top + bottom) / 2), "Unmeasured", font=face, fill=INK, anchor="mm")
                continue

            if stream_curves:
                for side, dot_color, fit_color, r_dot in (
                    ("recreation", RECREATION, FIT_RECREATION, 2.2),
                    ("source", SOURCE, FIT_SOURCE, 3.0),
                ):
                    ch = stream_curves.get(side, {}).get("elements", {}).get(name, {}).get("parameters", {}).get(q)
                    if not ch:
                        continue
                    for seg in ch["segments"]:
                        for poly in _segment_points(seg, q, shot, side, px, py):
                            draw.line(poly, fill=fit_color, width=2)
                    for sample in ch["samples"]:
                        val = sample["value"]
                        if val is None:
                            continue
                        sx, sy = px(sample["t"]), py(val)
                        if sample["source"] == "predicted":
                            r_ring = r_dot + 1.0
                            draw.ellipse(
                                (sx - r_ring, sy - r_ring, sx + r_ring, sy + r_ring),
                                outline=dot_color,
                                width=2 if side == "source" else 1,
                            )
                        else:
                            if sample.get("spike"):
                                r_sp = r_dot + 2.2
                                draw.ellipse((sx - r_sp, sy - r_sp, sx + r_sp, sy + r_sp), outline=SPIKE, width=1)
                            draw.ellipse((sx - r_dot, sy - r_dot, sx + r_dot, sy + r_dot), fill=dot_color)
            else:
                for side in ("recreation", "source"):
                    previous = None
                    for f, row in rows.get(side, {}).items():
                        if row[name] is None:
                            previous = None
                            continue
                        sx, sy = px(shot.time(side, f)), py(row[name][q])
                        if side == "source":
                            draw.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=SOURCE)
                        elif previous is not None:
                            draw.line((previous, (sx, sy)), fill=RECREATION, width=3)
                        else:
                            draw.ellipse((sx - 1, sy - 1, sx + 1, sy + 1), fill=RECREATION)
                        previous = (sx, sy)
    canvas.save(path)
