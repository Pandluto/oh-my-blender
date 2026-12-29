"""Multi-shard tracking: split a frame into many look-alike pieces, keep each piece's identity over time,
and fit the one shared easing curve a burst's pieces usually inherit. Independent of review.track."""
from .api import SCHEMA, FrameStore, analyze, choose_anchor, load_config, read_frames, run
from .master import Master, fit_master, predict, stitch_with_master
from .segment import Blob, Segmenter, palette_from_frames
from .track import hungarian, register, stitch, track_clip

__all__ = ["SCHEMA", "analyze", "load_config", "read_frames", "run", "FrameStore", "choose_anchor", "Master", "fit_master", "predict", "stitch_with_master",
           "Blob", "Segmenter", "palette_from_frames", "hungarian", "register", "stitch", "track_clip"]
