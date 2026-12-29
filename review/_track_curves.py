"""Full-resolution tracking plots drawn with Pillow."""
import math

from PIL import Image, ImageDraw

from ._track_images import BG, INK, MUTED, color_for, font

QUANTITIES = {"scale": "Scale (x)", "rot": "Rotation (deg)", "x": "Centre X (px)", "y": "Centre Y (px)"}
SOURCE, RECREATION = "#67d9ff", "#ffc45e"
MISSING, GRID, ANCHOR = "#493d52", "#526375", "#e3d4fc"


def ticks(lo, hi, quantum=0):
    """Prefer five aligned tick marks with representable, easily read labels."""
    ideal = (hi-lo)/4.5
    power = 10**math.floor(math.log10(ideal))
    candidates = []
    for decade in (power/10, power, power*10):
        for factor in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5):
            step = factor*decade
            if quantum and (step < quantum or not math.isclose(step/quantum, round(step/quantum))):
                continue
            first, last = math.ceil(lo/step-1e-9), math.floor(hi/step+1e-9)
            count = last-first+1
            score = (not 4 <= count <= 6, factor not in (1, 2, 2.5, 5), abs(math.log(step/ideal)))
            candidates.append((score, first, last, step))
    _, first, last, step = min(candidates)
    return [i*step for i in range(first, last+1)]


def axis(values, quantity):
    quantum = {"scale": .001, "rot": .01, "x": 1, "y": 1}[quantity]
    low, high = min(values), max(values)
    span = max((high-low)*1.10, 4.5*quantum)
    middle = (low+high)/2
    lo, hi = middle-span/2, middle+span/2
    marks = ticks(lo, hi, quantum)
    # A narrow range with integer-pixel labels can straddle just three
    # multiples of two. Include the nearer fourth tick in that case.
    if len(marks) == 3:
        step = marks[1]-marks[0]
        if marks[0]-lo >= hi-marks[-1]:
            lo = marks[0]-step
            marks.insert(0, lo)
        else:
            hi = marks[-1]+step
            marks.append(hi)
    return lo, hi, marks[:6]


def number(value, quantity):
    if quantity in ("x", "y"):
        return f"{value:.0f}"
    places = 3 if quantity == "scale" else 2
    label = f"{value:.{places}f}"
    return label[:-1] if label.endswith("0") else label


def missing_ranges(shot, rows, name):
    half_frame = .5/shot.streams["source"]["fps"]
    intervals = []
    for f, row in rows["source"].items():
        if row[name] is None:
            t = shot.time("source", f)
            if intervals and t-half_frame <= intervals[-1][1]+1e-9:
                intervals[-1] = (intervals[-1][0], t+half_frame)
            else:
                intervals.append((t-half_frame, t+half_frame))
    return intervals


def curves(shot, rows, path):
    w, h, header = 500, 325, 64
    canvas = Image.new("RGB", (4*w, header+h*len(shot.specs)), BG)
    draw = ImageDraw.Draw(canvas)
    title, face, small = font(shot, 24), font(shot, 20), font(shot, 16)
    anchor = shot.time("source", shot.cfg["anchor"])
    x = 18
    keys = [("Source", SOURCE)]
    if "recreation" in rows:
        keys.append(("Recreation", RECREATION))
    keys.extend([("Source unmeasured", MISSING), (f"Anchor F{shot.cfg['anchor']}  ({anchor:.3f} s)", ANCHOR)])
    for label, color in keys:
        if color == SOURCE:
            draw.ellipse((x,25,x+10,35), fill=color)
        elif color == RECREATION:
            draw.line((x,30,x+24,30), fill=color, width=3)
        elif color == MISSING:
            draw.rectangle((x,21,x+22,38), fill=color)
        else:
            draw.line((x+11,17,x+11,43), fill=color, width=2)
        draw.text((x+32,30), label, font=face, fill=INK, anchor="lm")
        x += draw.textlength(label, font=face)+66
    times = [shot.time(side,f) for side,data in rows.items() for f in data]
    half_frame = .5/shot.streams["source"]["fps"]
    start = min(min(times), anchor)-half_frame
    end = max(max(times), anchor)+half_frame
    xticks = ticks(start, end)
    for i,(name,e) in enumerate(shot.specs.items()):
        y = header+i*h
        draw.line((12,y,canvas.width-12,y), fill="#445361")
        draw.rectangle((17,y+14,22,y+37), fill=color_for(shot,name))
        draw.text((33,y+26), e["label"], font=title, fill=INK, anchor="lm")
        gaps = missing_ranges(shot,rows,name)
        for j,(q,label) in enumerate(QUANTITIES.items()):
            left, right = j*w+72, (j+1)*w-28
            top, bottom = y+79, y+h-40
            draw.text((left,y+60), label, font=face, fill=INK, anchor="lm")
            values = [r[name][q] for data in rows.values() for r in data.values() if r[name] is not None]
            def px(t):
                return left+(t-start)/(end-start)*(right-left)
            draw.rectangle((left,top,right,bottom), fill="#1e2935")
            for a,b in gaps:
                draw.rectangle((px(a),top,px(b),bottom), fill=MISSING)
            for t in xticks:
                x = px(t)
                draw.line((x,top,x,bottom), fill="#3a4956")
                step = xticks[1]-xticks[0] if len(xticks)>1 else end-start
                precision = max(0, -math.floor(math.log10(step))+1)
                stamp = f"{t:.{precision}f}"
                if "." in stamp:
                    stamp = stamp.rstrip("0").rstrip(".")
                draw.text((x,bottom+8), stamp+"s", font=small, fill=MUTED, anchor="mt")
            if values:
                lo, hi, yticks = axis(values,q)
                def py(v):
                    return bottom-(v-lo)/(hi-lo)*(bottom-top)
                for v in yticks:
                    draw.line((left,py(v),right,py(v)), fill=GRID)
                    draw.text((left-7,py(v)), number(v,q), font=small, fill=MUTED, anchor="rm")
            draw.line((px(anchor),top,px(anchor),bottom), fill=ANCHOR, width=1)
            if not values:
                draw.text(((left+right)/2,(top+bottom)/2), "Unmeasured", font=face, fill=INK, anchor="mm")
                continue
            for side in ("recreation","source"):
                previous = None
                for f,row in rows.get(side, {}).items():
                    if row[name] is None:
                        previous = None
                        continue
                    x, v = px(shot.time(side,f)), py(row[name][q])
                    if side == "source":
                        draw.ellipse((x-3,v-3,x+3,v+3), fill=SOURCE)
                    elif previous is not None:
                        draw.line((previous,(x,v)), fill=RECREATION, width=3)
                    else:
                        draw.ellipse((x-1,v-1,x+1,v+1), fill=RECREATION)
                    previous = (x,v)
    canvas.save(path)
