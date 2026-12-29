"""Track configurable shot elements against one source anchor, in active-picture pixels."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

from ._cv import cv
from .gate import ReviewFailed


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


class Shot:
    def __init__(self, path):
        from ._track_masks import anchor_masks, elements
        path = Path(path).resolve()
        self.root = path.parent
        self.cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        self.out = self.root / self.cfg.get("output", path.stem + "_out")
        self.specs = elements(self.cfg)
        self.definitions = dict(self.cfg.get("masks", {}))
        self.definitions.update({n: e["mask"] for n,e in self.specs.items()})
        self.streams = {k: self.cfg[k] for k in ("source","recreation") if k in self.cfg}
        for side, s in self.streams.items():
            a,b = s["range"]
            if b < a or s["fps"] <= 0:
                raise ValueError(f"{side} requires an inclusive frame range and positive fps")
            s.setdefault("origin", a)
        self.anchor = self.read("source", self.cfg["anchor"])
        self.masks, self.supports = anchor_masks(self.anchor, self.specs, self.definitions)

    def read(self, side, number):
        spec = self.streams[side]
        path = self.root / spec["directory"] / spec["pattern"].format(number, frame=number)
        im = cv().imread(str(path))
        if im is None:
            raise ValueError(f"Cannot read {side} frame {number}: {path}")
        for axis, dim in (("active_rows", 0), ("active_cols", 1)):
            if axis in self.cfg:
                a,b = self.cfg[axis]
                if not 0 <= a < b <= im.shape[dim]:
                    raise ValueError(f"Invalid {axis} for {path}: {[a,b]}")
        return im[slice(*self.cfg.get("active_rows", [None])), slice(*self.cfg.get("active_cols", [None]))]

    def time(self, side, number):
        s = self.streams[side]
        return (number-s["origin"])/s["fps"]


def track(shot, out=None, gate=False):
    """Write a tracking packet and return its summary.

    By default the packet is a verdict-free triage for human review (summary["triage"], triage.json/md and
    ORIGINAL-over-RECREATION sheets). gate=True or shot JSON gate.enforce=true additionally evaluates the
    experimental gate (summary["gate"]) and raises ReviewFailed when it fails. The gate thresholds have not
    been backtested against human review on approved recreations; do not use them to block delivery."""
    cv()
    from ._track_register import Frame, walk
    from ._track_report import report
    import numpy as np

    config = Shot(shot)
    output = Path(out).resolve() if out else config.out
    output.mkdir(parents=True, exist_ok=True)
    anchor = Frame(config.anchor, config.specs, config.definitions)
    def stream(side):
        a,b = config.streams[side]["range"]
        pivot_time = config.time("source", config.cfg["anchor"])
        pivot = min(range(a,b+1), key=lambda n: abs(config.time(side,n)-pivot_time))
        def measure(order):
            return walk(order, lambda f: config.read(side,f), anchor, config.masks,
                        config.supports, config.specs, config.definitions)
        rows, gates = measure(range(pivot,a-1,-1))
        if pivot < b:
            later, _ = measure(range(pivot,b+1))
            rows.update(later)
        return side, dict(sorted(rows.items())), gates
    with ThreadPoolExecutor(len(config.streams)) as pool:
        results = list(pool.map(stream, config.streams))
    rows = {side: data for side,data,_ in results}
    centres = {n: np.array(np.nonzero(m)[::-1]).mean(axis=1).tolist() for n,m in config.masks.items()}
    tracks_data = dict(anchor=config.cfg["anchor"], centres=centres,
                       gates={s:g for s,_,g in results}, streams=config.streams, **rows)
    dump(output/"tracks.json", tracks_data)
    enforce = bool(gate or (config.cfg.get("gate") or {}).get("enforce", False))
    summary = report(config, output, rows, centres, tracks_data=tracks_data, gate=enforce)
    if enforce and not summary["gate"]["passed"]:
        gate_info = dict(summary["gate"], status="FAIL")
        raise ReviewFailed(SimpleNamespace(out=output, gate=gate_info, summary=summary))
    return summary


def command(opts):
    from ._track_report import preview, starter
    if opts["init"]:
        if not opts["source"] or not opts["out"] or opts["shot"] or opts["masks"] or opts.get("gate"):
            raise ValueError("Use track --init --source DIR --out SHOT.json")
        starter(opts)
    else:
        if not opts["shot"]:
            raise ValueError("track requires SHOT.json or --init")
        if opts["source"] or opts["recreation"] or opts["anchor"] is not None:
            raise ValueError("--source, --recreation and --anchor apply to --init; edit the shot JSON for tracking")
        if opts["masks"]:
            if opts.get("gate"):
                raise ValueError("--gate cannot be combined with --masks")
            shot = Shot(opts["shot"])
            out = Path(opts["out"]) if opts["out"] else shot.out
            out.mkdir(parents=True, exist_ok=True)
            preview(shot, out/"masks.jpg")
        else:
            backend = cv()
            threads = backend.getNumThreads()
            try:
                backend.setNumThreads(2)
                track(opts["shot"], opts["out"], gate=bool(opts.get("gate", False)))
            except ReviewFailed:
                return 1
            finally:
                backend.setNumThreads(threads)
    return 0
