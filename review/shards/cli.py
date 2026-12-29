"""python -m blender2dkits.review.shards run|palette ..."""
import argparse
import json
import sys
from pathlib import Path

from . import api


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shards", description="Multi-shard tracking and master-curve fit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="segment, track and fit a frame range")
    r.add_argument("source", help="folder of numbered PNGs or a video file")
    r.add_argument("--first", type=int, required=True)
    r.add_argument("--last", type=int, required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--pattern", default="F{:04d}.png")
    r.add_argument("--no-resume", action="store_true")
    p = sub.add_parser("palette", help="suggest palette colours (OpenCV Lab) from a few frames")
    p.add_argument("images", nargs="+")
    p.add_argument("-k", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = api.run(a.source, a.first, a.last, a.config, a.out, a.pattern, not a.no_resume)
        print(json.dumps({"tracks": len(res["tracks"]), "frames": len(res["frames"]), "seconds": res["seconds"], "anchor": res["anchor"],
                          "per_frame": [(f["f"], f["tracked"]) for f in res["per_frame"]]}))
    else:
        import cv2
        from .segment import palette_from_frames
        for lab, frac in palette_from_frames([cv2.imread(i) for i in a.images], a.k):
            print(f"lab={lab}  share={frac:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
