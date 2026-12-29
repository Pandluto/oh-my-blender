# Multi-shard tracking (`review/shards`)

Tracks many look-alike pieces (shards, flakes, debris) through a burst, keeps every piece's identity, and fits the one
easing curve that the pieces of a burst usually share. It does not import `review.track`, `_track_*` or
`curve_audit`, and writes its own JSON. Needs only NumPy and OpenCV (no SciPy, no Blender, no GPU).

## Run

```
python tools/shards.py run <frames dir | video> --first 1002 --last 1060 --config config.json --out out/
python tools/shards.py palette frame1.png frame2.png -k 8      # suggest palette colours
```

`<frames dir>` holds numbered PNGs (`--pattern F{:04d}.png`); a video file is read by frame index. As a function:

```python
from blender2dkits.review import shards
store = shards.FrameStore("frames", 995, 1075)
res = shards.analyze(store, shards.load_config("config.json"), out="out")   # same dict as out/tracks.json
```

The run writes `tracks.json`, `labels/F####.png` (16-bit, blob index + 1 per pixel), `seg/` (per-frame cache; an
interrupted run resumes from it when the config is unchanged) and `progress.json`.

## Config (JSON)

```json
{"palette": [{"name": "ground", "lab": [149,131,72], "tol": 24, "shard": false},
             {"name": "white",  "lab": [254,129,128], "tol": 14, "shard": true, "mix": "ground", "mix_tol": 8}],
 "crop": [128, 952], "exclude": [[0,128,530,952]],
 "split": {"low_area": 160, "min_area": 12}, "track": {}, "master": {}}
```

* Colours are OpenCV 8-bit Lab (L, a, b all 0..255). Sample them from the footage (`palette` command), do not guess.
* `tol` is the Lab distance a pixel may be from the colour. `mix` names a ground colour: a pixel on the straight line
  between the shard colour and that ground, at least `mix_t` (0.55) of the way to the shard, still counts (motion blur,
  anti-aliasing). Pixels that fit no colour belong to no blob.
* `shard: true` colours produce blobs. `crop` is the row range kept (letterbox bars), `exclude` rectangles are blanked.

## How it works

1. **Colour layers**, then connected regions per layer.
2. **Splitting touching same-colour pieces**: distance-transform peaks as seeds, a height-ordered flood, then seeds whose
   saddle is shallower than `h_abs`/`h_rel` are merged back (thin slivers stay attached, necks split). Pieces below
   `low_area` are kept and marked low confidence, never dropped for being small.
3. **Predicted masks carve merged regions.** Each tracked piece's last mask is moved to its predicted place; when one
   same-colour region holds two or more of them they become the seeds. A carve is accepted only if every carved piece
   still resembles its predicted mask (area ratio 0.45..2.2, IoU >= 0.4), otherwise the plain split is used.
4. **Links**: frames are visited outward from the best-separated frame (forward, then backward), so pieces that merge in
   time were seen apart first. Gated Hungarian matching on predicted position (borrowing speed from the nearest moving
   pieces for new tracks), area, elongation; a piece that is hidden coasts up to `max_gap` frames. Every matched pair gets
   a local registration (moment-based similarity, refined by ECC on mask overlap) giving rotation and scale.
5. **Master curve**: `p_i(t) = a_i + d_i * s(t - tau_i)`. `s` is one monotone curve (isotonic fit, smoothed), each piece
   brings only `tau_i` (start offset), `d_i` (direction and distance) and optionally rotation and log-scale amplitudes on
   the same curve. The fit alternates piece parameters and the pooled curve, drops pieces and single points that do not
   follow it, and refits. Pieces that end and begin again are joined when one `(a, d, tau)` on the curve explains both.
   Measured points are never replaced: gaps inside a track are filled in a separate `model.filled` list flagged
   `"src": "model"`; pieces off the curve get `off_curve: true`; `s_cover` says how much of the curve a piece was seen over
   (small means `d` is a guess).

## Output (`tracks.json`, schema `shards/1`)

`tracks[]`: `id, class, first, last, n_measured, n_coast, median_area, low_conf, static, travel_px, obs[], model{}`.
`obs[]`: `f, cx, cy` (full-frame pixels), `theta` (cumulative radians), `scale`, `area`, `iou` (registration overlap with
the previous match), `src` (`measured` or `coast`), `bi` (blob index in that frame's label image, minus one).
`master`: `{x, s}` samples of the curve. `per_frame`: blob and track counts.

## Known limits

* Same-colour pieces that overlap with no visible seam cannot be separated from one frame. They are only separated when
  an earlier or later frame shows them apart; otherwise they stay one blob.
* Heavy motion blur and the first frames of a burst (everything overlapping and fast) lose pieces and identities.
* Colours outside the palette (a blurred grey, say) are not tracked.
* A burst that is not an ease (slow near-linear drift) gives a flat, wide master curve and many off-curve pieces.

## Test

`python tests/shards/run.py` builds a synthetic burst with ground truth (36 pieces, 30 to 20000 px, same-colour pieces
touching and overlapping, short-shutter blur, pieces that appear late or vanish, one shared curve with per-piece
direction, distance, spin and start offset), asserts the numbers, and writes `tests/shards/out/metrics.json`.
Exit code 0 = all assertions held.

## Additions in the second version

- **Palette keys.** A colour may carry `"fill_holes": true` (the distance map is built on the shape with its holes filled, so a
  reflection or speck inside the shape cannot cut it in two) and `"split": {...}` (per-colour overrides of the split settings,
  for example a larger `h_rel` for large rigid colours, or `"hint_min": 1e9` to switch predicted-mask carving off for that colour).
- **Split keys.** `cover_min` (share of a predicted mask that must lie in the region to seed a carve, default 0.6), `retry`,
  `clip` / `clip_px` / `clip_rel` (a carved piece may not run past its predicted mask grown by `clip_px + clip_rel * sqrt(area)`),
  `hint_min`.
- **Optical flow.** Unless `"flow": false`, every track's mask is moved to the next frame with the best of three guesses:
  constant velocity, dense-flow rigid fit of the mask, no move; the one that keeps most of the mask on its own colour wins.
  This helps when shapes move farther than their own size per frame; it does not help when the region is one merged blob with
  no seams, because nothing inside it can be matched.
- **Groups and flicker.** `tracks[].group` labels tracks of one colour that stay adjacent and keep their relative position
  (at least one of them a fragment under `group.frag_area` px). Tracks are not changed. `tracks[].flicker` is true for a track
  measured in one frame only. `per_frame[].groups_by_class` counts groups (sum of member areas >= `low_area`) without flicker.
  Config key `"group"` holds the thresholds (see `group.py`).
- **Known limit that remains.** Same-colour shapes stacked without a visible seam, seen for the first time in a frame where
  none of them was separate before, cannot be told apart; going backward in time only helps when the earlier shapes can be
  followed through the merged frames. On blurred fast frames the shapes are smears, not outlines.

## Whole-mass motion (`group_motion.py`)

While the pieces of a burst are still one merged mass there is nothing to separate in a single frame, so the mass is
measured as one body instead of being tracked piece by piece.

- **Per frame** (`measure_mask`, `measure_clip`): area, centre, principal direction, elongation, convex-hull area; spread
  along one fixed axis as quantiles of the pixel projection (`w1090`, `w2575`, and the absolute positions `a10 .. a90`);
  dense optical flow fitted inside the mask (`flow_fit`: translation, scale rate, rotation rate). Flow is a cross-check:
  it loses track when the motion per frame is larger than about the size of the texture it follows.
- **Layers.** `layer_masks` builds a mask per palette colour and a union. Anything that is not part of the burst (a
  moving title, a person, letterbox) is passed in as an exclusion mask; exclusion removes real fragment pixels that lie
  under it, so report how much was lost.
- **Clipping.** A frame whose mask touches the picture edge (>= `clip_px` pixels on the counted sides) is flagged
  `clipped`. Spread and far-end measures use unclipped frames only. The near-end positions (`a10`, `a25`) are kept in
  clipped frames because the far end is what leaves the picture; this is approximate and the tests measure how well it
  holds. `clipped_runs` lists runs of clipped frames and says whether one falls inside the transition. Nothing is
  interpolated across them; raw values stay in the output.
- **Curve** (`fit_curve`, `curve_report`). Families: ease-out power, S-curve, exponential, back-out (overshoot), linear,
  and ease-out with a slow drift; each is fitted over start, duration and shape with offset and amplitude by least squares
  and ranked by BIC. `curve_report` marks a curve `determined` only if it has at least four points inside its own
  transition window, the plateau and a pre-start frame were observed, the points sit on the line (rms / amplitude <= 0.06),
  and no unmeasured or clipped frame falls inside the transition. A curve through two or three points always fits and is
  reported as undetermined. Compare start and duration across measures before calling a curve shared.
- **Hand-off** (`handoff_frame`): first frame from which the largest connected piece of a layer holds at most a given share
  of the layer's area and keeps doing so.
- **Individuals vs the whole** (`inherit_check`, `inherit_check_tail`, `verdict_shared`). Pieces seen across the whole
  transition are scored by the rms difference between their own progress and the shifted whole-mass progress; the verdict is
  "shared" when the median rms is <= 0.10 and at least 70 % of the pieces are within 0.10. The tail variant scores only the
  part after the hand-off. If the mass curve is flat after the hand-off there is nothing to compare and no verdict is possible.

Known limits, measured on the synthetic scenes in `tests/shards/synth_group.py`: start (10 %) and middle (50 %) of the
transition are recovered within 0.5 and 1.4 frames; the end (90 %) is reached 2-5 frames too early because a quantile of many
pieces saturates before the slowest piece; one of four scenes tried (seed 14) was recovered with a larger shape error
(rms 0.16). The shared-versus-own-easing verdict separates the scenes only because pieces with their own easing often
resemble a shared one: 43-57 % of their pieces still fall within the threshold.
