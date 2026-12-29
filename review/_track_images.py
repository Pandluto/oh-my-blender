"""Fonts, colours and inspection-size image tiles shared by tracking reports."""
from functools import lru_cache
from pathlib import Path
import os
import sys

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from ._cv import cv

BG = "#19212b"
INK = "#e8eef4"
MUTED = "#abbac9"
COLORS = ("#61d6ff", "#ffc755", "#ee8ee5", "#9ae67e", "#ff957a", "#bbacff")
TILE_WIDTH = 672


def system_candidates():
    if sys.platform == "win32":
        roots = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                 Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"]
        patterns = ["NotoSansCJK*", "NotoSansSC*", "SourceHanSans*", "msyh.ttc", "simhei.ttf"]
    elif sys.platform == "darwin":
        roots = [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home()/"Library/Fonts"]
        patterns = ["**/PingFang*.ttc", "**/Hiragino*.ttc", "**/ヒラギノ*.ttc",
                    "**/NotoSansCJK*", "**/SourceHanSans*"]
    else:
        roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
                 Path.home()/".local/share/fonts", Path.home()/".fonts"]
        patterns = ["**/NotoSansCJK*", "**/NotoSansSC*", "**/SourceHanSans*"]
    for pattern in patterns:
        for root in roots:
            yield from sorted(root.glob(pattern))


@lru_cache(maxsize=32)
def system_label_font(chars):
    for path in system_candidates():
        try:
            face = ImageFont.truetype(str(path), 20)
            missing = bytes(face.getmask("\u0378"))
            if all(bytes(face.getmask(c)) != missing for c in chars):
                return str(path)
        except OSError:
            continue
    print("Tracking report: no system CJK font covers the labels; using the default font. Set 'font' in the shot JSON.", file=sys.stderr)
    return None


def font(shot=None, size=16):
    if shot and shot.cfg.get("font"):
        return ImageFont.truetype(str(shot.root / shot.cfg["font"]), size)
    if shot:
        chars = {c for e in shot.specs.values() for c in e["label"] if not c.isascii() and not c.isspace()}
        path = system_label_font("".join(sorted(chars))) if chars else None
        if path:
            face = ImageFont.truetype(path, size)
            # Some Noto variable fonts open at their thinnest master.
            try:
                if b"Regular" in face.get_variation_names():
                    face.set_variation_by_name("Regular")
            except OSError:  # Static face
                pass
            return face
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def color_for(shot, name):
    return COLORS[list(shot.specs).index(name) % len(COLORS)]


def warped_mask(shot, name, row, centre, image):
    from ._track_fit import full_matrix
    matrix = full_matrix(row, np.asarray(centre))
    return cv().warpAffine(shot.masks[name].astype(np.uint8), matrix, image.shape[1::-1],
                           flags=cv().INTER_NEAREST)


def resized(image, width):
    h, w = image.shape[:2]
    interpolation = cv().INTER_AREA if width < w else cv().INTER_CUBIC
    return cv().resize(image, (width, max(1, round(width*h/w))), interpolation=interpolation)


def draw_mask(image, mask, color, tint=False, box=None):
    mask = mask.astype(np.uint8, copy=False)
    x, y, w, h = box or (0, 0, mask.shape[1], mask.shape[0])
    size = image.shape[1::-1]
    ink = ImageColor.getrgb(color)[::-1]
    if tint:
        fill = cv().resize(mask[y:y+h, x:x+w], size, interpolation=cv().INTER_NEAREST)
        cv().copyTo(cv().addWeighted(image, .68, np.full_like(image, ink), .32, 0), fill, image)
    # Trace before clipping. An edge crossing the zoom window must stay open.
    paths, _ = cv().findContours(mask, cv().RETR_LIST, cv().CHAIN_APPROX_SIMPLE)
    scale = np.array(size) / (w, h)
    paths = [np.rint((p - (x,y) + .5)*scale - .5).astype(np.int32) for p in paths]
    cv().drawContours(image, paths, -1, (33,32,28), 4, cv().LINE_AA)
    cv().drawContours(image, paths, -1, ink, 2, cv().LINE_AA)


def rgb(image):
    return Image.fromarray(cv().cvtColor(image, cv().COLOR_BGR2RGB))


def preview(shot, path):
    picture = resized(shot.anchor, max(1280, min(shot.anchor.shape[1], 1600)))
    face = font(shot, 24)
    labels = []
    for name, mask in shot.masks.items():
        color = color_for(shot, name)
        draw_mask(picture, mask, color, tint=True)
        caption = f"{shot.specs[name]['label']}   {mask.sum():,} px"
        labels.append((color, caption))
        print(caption)
    image = rgb(picture)
    # Keep the key outside the picture so labels never cover small glyphs.
    x, y = 18, image.height + 12
    positions = []
    for color, label in labels:
        width = face.getlength(label) + 52
        if x > 18 and x + width > image.width:
            x, y = 18, y + 42
        positions.append((x, y, color, label))
        x += width
    canvas = Image.new("RGB", (image.width, y+46), BG)
    canvas.paste(image)
    draw = ImageDraw.Draw(canvas)
    for x, y, color, label in positions:
        draw.rounded_rectangle((x, y+7, x+17, y+24), radius=3, fill=color)
        draw.text((x+28, y), label, font=face, fill=INK)
    canvas.save(path, quality=94, subsampling=0)
    print(path.resolve())


def detail_box(mask):
    """Show the whole footprint at 2x when it fits, otherwise a nearby edge."""
    h, w = mask.shape
    cw, ch = max(1, w//2), max(1, h//2)
    x, y, bw, bh = cv().boundingRect(mask)
    cx, cy = x+bw/2, y+bh/2
    if bw > cw or bh > ch:
        edges, _ = cv().findContours(mask, cv().RETR_LIST, cv().CHAIN_APPROX_NONE)
        points = np.concatenate(edges).reshape(-1,2)
        cx, cy = points[((points - [cx,cy])**2).sum(axis=1).argmin()]
    x = int(np.clip(round(cx-cw/2), 0, w-cw))
    y = int(np.clip(round(cy-ch/2), 0, h-ch))
    return x, y, cw, ch


def tile(image, mask, color, box=None):
    x, y, w, h = box or (0, 0, image.shape[1], image.shape[0])
    view = resized(image[y:y+h, x:x+w], TILE_WIDTH)
    draw_mask(view, mask, color, box=box)
    return rgb(view)


def inspection_pair(image, mask, color):
    overview = tile(image, mask, color)
    x, y, w, h = detail_box(mask)
    detail = tile(image, mask, color, (x,y,w,h))
    sx, sy = overview.width/image.shape[1], overview.height/image.shape[0]
    ImageDraw.Draw(overview).rectangle((x*sx,y*sy,(x+w)*sx-1,(y+h)*sy-1), outline="#ffffff", width=1)
    return overview, detail


def tile_sheet(cards, columns, path, shot):
    face, small = font(shot, 21), font(shot, 17)
    gap = 12
    columns = min(columns, len(cards))
    height = max(picture.height for picture, _, _ in cards)
    cell = height + 94
    canvas = Image.new("RGB", (columns*(TILE_WIDTH+gap)+gap, ((len(cards)+columns-1)//columns)*cell+gap), BG)
    draw = ImageDraw.Draw(canvas)
    for i, (picture, title, caption) in enumerate(cards):
        x = gap + (i%columns)*(TILE_WIDTH+gap)
        y = gap + (i//columns)*cell
        canvas.paste(picture, (x,y))
        draw.text((x+4,y+height+8), title, font=face, fill=INK)
        draw.text((x+4,y+height+43), caption, font=small, fill=MUTED)
    canvas.save(path, quality=94, subsampling=0)
