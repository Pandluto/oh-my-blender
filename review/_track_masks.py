"""Anchor masks and optional frame-local visibility rules in active-picture pixels."""
from functools import cached_property

import numpy as np

from ._cv import cv


def intersection(*rules):
    rules = [r for r in rules if r is not None]
    if not rules:
        raise ValueError("specify a mask, rgb/hsv range or region")
    return rules[0] if len(rules) == 1 else {"and": rules}


def elements(config):
    result = {}
    for item in config["elements"]:
        e = dict(item)
        name = e["name"]
        try:
            if not name or name in result or name in config.get("masks", {}):
                raise ValueError("empty or duplicate mask name")
            preset = e.get("preset")
            region = {"region": e["region"]} if "region" in e else None
            channels = [{k: e[k]} for k in ("rgb", "hsv") if k in e]
            color = intersection(*channels) if channels else None
            mask = e.get("mask")
            if preset == "bright-text":
                mask = intersection(mask, region, color, {"min_channel": [e.get("white_min", 241), 255]})
                mask = {"components": {"of": mask, "min_area": e.get("min_area", 32)}}
                e.setdefault("support", {"dilate": [name, e.get("dilate", 15)]})
                e.setdefault("highlight", [145, 2.5])
                e.setdefault("audit_min", None)
                e.setdefault("audit_reason", "Eroded white glyph interiors can be constant.")
            elif preset == "object":
                mask = {"components": {"of": intersection(mask, region, color),
                                       "relative_area": e.get("relative_area", 1)}}
            elif preset == "flat-texture":
                mask = intersection(mask, region, color)
                e.setdefault("signal", "highpass")
                if color:
                    e.setdefault("surface", color)
            elif preset is None:
                mask = intersection(mask, region, color)
            else:
                raise ValueError(f"unknown preset {preset!r}")
            e.update(mask=mask)
            e.setdefault("label", name)
            e.setdefault("signal", "gray")
            if e["signal"] not in ("gray", "highpass"):
                raise ValueError("signal must be gray or highpass")
            hp = e["signal"] == "highpass"
            e.setdefault("sigma", 25)
            e.setdefault("absolute_cc", .45 if hp else .75)
            e.setdefault("audit_min", .45 if hp else .60)
            if e["audit_min"] is None and not str(e.get("audit_reason") or "").strip():
                raise ValueError("disabling audit_min requires audit_reason")
            if not 0 < e["absolute_cc"] <= 1 or (e["audit_min"] is not None and not -1 <= e["audit_min"] <= 1):
                raise ValueError("invalid correlation gate")
            if e["sigma"] <= 0 or e.get("min_pixels", 160) < 1:
                raise ValueError("sigma and min_pixels must be positive")
            result[name] = e
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Element {name!r}: {exc}") from exc
    if not result:
        raise ValueError("shot requires at least one element")
    return result


class Rules:
    def __init__(self, image, definitions, step=1):
        self.image = image
        self.definitions = definitions
        self.step = step
        self.cache = {}
        self.pending = set()

    @cached_property
    def hsv(self):
        return cv().cvtColor(self.image, cv().COLOR_BGR2HSV)

    @cached_property
    def minimum(self):
        return self.image.min(axis=2)

    def __call__(self, rule):
        if isinstance(rule, str):
            if rule in self.cache:
                return self.cache[rule]
            if rule in self.pending or rule not in self.definitions:
                raise ValueError(f"cyclic or unknown mask reference {rule!r}")
            self.pending.add(rule)
            self.cache[rule] = self(self.definitions[rule])
            self.pending.remove(rule)
            return self.cache[rule]
        if not isinstance(rule, dict) or len(rule) != 1:
            raise ValueError(f"expected a single mask operation in {rule!r}")
        op, value = next(iter(rule.items()))
        if op == "all":
            if value is not True:
                raise ValueError("use {\"all\": true} to select the whole picture")
            return np.ones(self.image.shape[:2], bool)
        if op in ("rgb", "hsv", "min_channel"):
            if op == "min_channel":
                channels = [(self.minimum, value)]
            else:
                im, names = (self.hsv, "hsv") if op == "hsv" else (self.image, "bgr")
                channels = [(im[..., names.index(c)], bounds) for c, bounds in value.items()]
            result = np.ones(self.image.shape[:2], bool)
            for channel, (lo, hi) in channels:
                result &= (channel >= lo) & (channel <= hi)
            return result
        if op == "region":
            mask = np.zeros(self.image.shape[:2], np.uint8)
            if "rect" in value:
                x, y, w, h = value["rect"]
                x0, y0, x1, y1 = np.ceil(np.array([x,y,x+w,y+h])/self.step).astype(int)
                mask[max(0,y0):max(0,y1), max(0,x0):max(0,x1)] = 1
            else:
                pts = np.asarray(value["polygon"])
                if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                    raise ValueError("polygon needs at least three [x,y] vertices")
                cv().fillPoly(mask, [np.rint(pts/self.step).astype(np.int32)], 1)
            return mask.astype(bool)
        if op in ("and", "or"):
            combine = np.logical_and if op == "and" else np.logical_or
            result = self(value[0]).copy()
            for part in value[1:]:
                combine(result, self(part), out=result)
            return result
        if op == "not":
            return ~self(value)
        if op == "subtract":
            left, right = value
            return self(left) & ~self(right)
        if op in ("erode", "dilate"):
            part, size = value
            if size < 1:
                raise ValueError(f"{op} width must be positive")
            n = max(1, int(size // self.step))
            return getattr(cv(), op)(self(part).astype(np.uint8), np.ones((n,n), np.uint8)).astype(bool)
        if op == "components":
            mask = self(value["of"])
            n, labels, stats, _ = cv().connectedComponentsWithStats(mask.astype(np.uint8))
            if n == 1:
                return mask
            area = stats[1:, cv().CC_STAT_AREA]
            keep = (area >= value.get("min_area", 1)/self.step**2)
            keep &= area >= value.get("relative_area", 0)*area.max()
            return np.isin(labels, np.flatnonzero(keep)+1)
        raise ValueError(f"unknown mask operation {op!r}")


def anchor_masks(image, specs, definitions):
    rules = Rules(image, definitions)
    masks, supports = {}, {}
    for name, e in specs.items():
        for target, rule in ((masks, name), (supports, e.get("support", name))):
            try:
                mask = rules(rule)
                if not mask.any():
                    raise ValueError("empty mask")
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise ValueError(f"Element {name!r}, rule {definitions.get(rule, rule) if isinstance(rule,str) else rule}: {exc}") from exc
            target[name] = mask
    return masks, supports
