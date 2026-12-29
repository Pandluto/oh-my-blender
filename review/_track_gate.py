"""Hard tracking quality gate backed strictly by real tracking and curve packets."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from ._track_predict import (
    CHANNELS, _finite, _infer_elements, _normalize_stream, predict_curves, wrap_deg,
)


DEFAULT_GATE_THRESHOLDS = {
    "enforce": False,
    # Dual-stream alignment limits. Note: scale_err_pct is |delta_scale| * 100
    # (anchor-relative percentage points), matching summary.json comparison.scale_pct.
    "max_pos_err_px": 15.0,
    "median_pos_err_px": 6.0,
    "max_scale_err_pct": 5.0,
    "median_scale_err_pct": 2.0,
    "max_rot_err_deg": 2.0,
    "median_rot_err_deg": 1.0,
    # Coverage limits: separate absolute floors (catching dead/untracked streams)
    # from relative aligned coverage (catching recreation drop-offs on partial-shot elements).
    "min_source_ratio": 0.20,
    "min_recreation_ratio": 0.20,
    "min_compared_ratio": 0.20,
    "min_aligned_ratio": 0.50,
    "min_measured_frames": 2,
    # Real-trajectory motion continuity checks.
    "check_motion_kinks": True,
    "kink_stream": "recreation",
    "kink_min_travel_px": 8.0,
    "kink_min_travel_scale_pct": 4.0,
    "kink_min_travel_rot_deg": 4.0,
    "kink_min_peak_speed_px": 2.0,
    "kink_min_peak_speed_scale_pct": 0.5,
    "kink_min_peak_speed_rot_deg": 0.5,
    "kink_floor_ratio": 0.15,
    "kink_reaccel_ratio": 0.35,
    "kink_dip_ratio": 0.40,
    "kink_min_dip_px": 4.0,
    "kink_min_dip_scale_pct": 1.0,
    "kink_min_dip_rot_deg": 1.0,
    "kink_jump_ratio": 3.5,
    "kink_min_jump_px": 12.0,
    "kink_min_jump_scale_pct": 3.0,
    "kink_min_jump_rot_deg": 3.0,
    "kink_min_segment_frames": 5,
    "kink_deliberate_hold_frames": 8,
}


def merge_gate_config(config=None):
    """Return global gate thresholds and per-element overrides from shot config."""
    base = deepcopy(DEFAULT_GATE_THRESHOLDS)
    raw = {} if config is None else config
    if not isinstance(raw, dict):
        raise ValueError("Gate configuration must be a mapping")
    if "gate" in raw:
        raw = {} if raw["gate"] is None else raw["gate"]
        if not isinstance(raw, dict):
            raise ValueError("shot.gate configuration must be a mapping")
    elif any(k in raw for k in ("anchor", "source", "recreation", "masks", "curves", "output")) or isinstance(raw.get("elements"), list):
        raw = {}
    per_element = {}
    for key, value in raw.items():
        if key == "elements":
            if not isinstance(value, dict):
                raise ValueError("gate.elements must be a mapping of element overrides")
            for el_name, el_cfg in value.items():
                if not isinstance(el_cfg, dict):
                    raise ValueError(f"gate.elements.{el_name} must be a mapping")
                for el_key in el_cfg:
                    if el_key not in base:
                        raise ValueError(f"Unknown gate option for element {el_name!r}: {el_key!r}")
                per_element[el_name] = dict(el_cfg)
        elif key in base:
            base[key] = value
        else:
            raise ValueError(f"Unknown gate option: {key!r}")
    if base["kink_stream"] not in ("recreation", "source", "both"):
        raise ValueError("gate.kink_stream must be 'recreation', 'source', or 'both'")
    return base, per_element


def _load_packet(obj, label):
    if isinstance(obj, (str, Path)):
        obj = json.loads(Path(obj).read_text(encoding="utf8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Gate requires a {label} dictionary/packet, not synthetic arrays")
    return obj


def _json_value(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (int, np.integer)):
        return int(value)
    return _finite(value)


def _failure(element, metric, got, limit, frame, message, **extra):
    out = {
        "element": element,
        "metric": metric,
        "got": None if got is None else _finite(got),
        "limit": None if limit is None else _finite(limit),
        "frame": None if frame is None else int(frame),
        "message": message,
    }
    out.update({k: _json_value(v) for k, v in extra.items()})
    return out


_warning = _failure


def _validate_and_audit_packets(tracks, curves, config=None):
    """Verify tracks & curves authenticity, recomputing curves directly from tracks."""
    tracks = _load_packet(tracks, "tracks")
    curves = _load_packet(curves, "curves")
    if "source" not in tracks or "streams" not in tracks:
        raise ValueError("tracks packet must include 'source' and 'streams'")
    if not isinstance(tracks["streams"], dict):
        raise ValueError("tracks.streams must be a mapping")
    if "streams" not in curves or not isinstance(curves["streams"], dict) or "source" not in curves["streams"]:
        raise ValueError("curves packet must include 'streams.source'")

    norm_tracks = {}
    for side in ("source", "recreation"):
        if side not in tracks:
            continue
        if side not in curves["streams"]:
            raise ValueError(f"curves packet missing stream {side!r} present in tracks")
        ordered, _, _ = _normalize_stream(tracks, side)
        by_frame = {}
        for f, row_map in ordered:
            if not isinstance(row_map, dict):
                raise ValueError(f"tracks.{side}[{f}] must map element names to measurements")
            for el_name, row in row_map.items():
                if row is not None:
                    if not isinstance(row, dict):
                        raise ValueError(f"tracks.{side}[{f}][{el_name!r}] must be a dict or null")
                    for ch in CHANNELS:
                        if ch not in row or row[ch] is None or not math.isfinite(float(row[ch])):
                            raise ValueError(f"tracks.{side}[{f}][{el_name!r}] missing finite {ch!r}")
                    if row.get("cc") is not None and not math.isfinite(float(row["cc"])):
                        raise ValueError(f"tracks.{side}[{f}][{el_name!r}] has non-finite 'cc'")
            by_frame[f] = row_map
        norm_tracks[side] = by_frame

    elements = _infer_elements(tracks, config=config)
    authentic_curves = predict_curves(tracks, config=config)
    integrity_failures = []

    for side in norm_tracks:
        c_stream = curves["streams"][side]
        c_elements = c_stream.get("elements")
        if not isinstance(c_elements, dict):
            raise ValueError(f"curves.streams.{side}.elements must be a mapping")
        auth_elements = authentic_curves["streams"][side]["elements"]
        by_frame = norm_tracks[side]

        for el_name in elements:
            if el_name not in c_elements:
                integrity_failures.append(_failure(
                    el_name, "missing_curves_element", 0, 1, None,
                    f"curves.streams.{side}.elements missing element {el_name!r} present in tracks",
                ))
                continue
            el_data = c_elements[el_name]
            auth_el = auth_elements[el_name]

            got_events = [
                (int(e["frame"]), tuple(sorted(e.get("reason", []))))
                for e in (el_data.get("events") or [])
            ]
            exp_events = [
                (int(e["frame"]), tuple(sorted(e.get("reason", []))))
                for e in auth_el["events"]
            ]
            if got_events != exp_events:
                got_set, exp_set = set(got_events), set(exp_events)
                diff = sorted(got_set ^ exp_set)
                diff_frame = diff[0][0] if diff else None
                integrity_failures.append(_failure(
                    el_name, "forged_curve_events", len(got_events), len(exp_events), diff_frame,
                    f"{side}.{el_name}: curves cut events do not match tracks recomputed events",
                ))

            params = el_data.get("parameters", {})
            for ch in CHANNELS:
                exp_ch = auth_el["parameters"][ch]
                exp_samples = exp_ch["samples"]
                if ch not in params or not isinstance(params[ch], dict):
                    integrity_failures.append(_failure(
                        el_name, "missing_curve_samples", 0, len(exp_samples), None,
                        f"{side}.{el_name} missing channel {ch!r}",
                    ))
                    continue
                ch_data = params[ch]
                segments = ch_data.get("segments")
                samples = ch_data.get("samples")
                if not isinstance(segments, list) or not isinstance(samples, list):
                    integrity_failures.append(_failure(
                        el_name, "missing_curve_samples", 0, len(exp_samples), None,
                        f"{side}.{el_name}.{ch} malformed segments or samples",
                    ))
                    continue

                exp_frames = [int(s["frame"]) for s in exp_samples]
                got_frames = [int(s["frame"]) for s in samples]
                if len(samples) != len(exp_samples) or got_frames != exp_frames:
                    integrity_failures.append(_failure(
                        el_name, "missing_curve_samples", len(samples), len(exp_samples), None,
                        f"{side}.{el_name}.{ch}: sample frames ({len(samples)}) do not match track range ({len(exp_samples)})",
                    ))
                    continue

                for sample in samples:
                    f = int(sample["frame"])
                    tr_row = by_frame.get(f, {}).get(el_name)
                    src = sample.get("source")
                    val = sample.get("value")
                    if src == "measured":
                        if tr_row is None or val is None:
                            raise ValueError(f"Forgery check failed: {side}.{el_name}.{ch} F{f} marked measured without track")
                        if abs(float(val) - float(tr_row[ch])) > 1e-4:
                            raise ValueError(
                                f"Forgery check failed: {side}.{el_name}.{ch} F{f} curve measured value "
                                f"{val} differs from track {tr_row[ch]}"
                            )
                    elif src == "predicted":
                        if tr_row is not None:
                            raise ValueError(f"Forgery check failed: {side}.{el_name}.{ch} F{f} marked predicted over measured frame")
                        if val is None or not math.isfinite(float(val)):
                            raise ValueError(f"curves {side}.{el_name}.{ch} F{f} predicted has non-finite value")
                        if float(sample.get("confidence", 1.0)) > 0.95 + 1e-6:
                            raise ValueError(f"curves {side}.{el_name}.{ch} F{f} predicted confidence exceeds 0.95")
                        if not any(int(s["start"]) < f < int(s["end"]) for s in segments):
                            raise ValueError(
                                f"Extrapolation check failed: {side}.{el_name}.{ch} F{f} predicted outside segment support"
                            )
                    elif src is None:
                        if val is not None:
                            raise ValueError(f"curves {side}.{el_name}.{ch} F{f} has unmeasured source=None with non-null value")
                        if tr_row is not None:
                            raise ValueError(f"curves {side}.{el_name}.{ch} F{f} dropped measured track")
                    else:
                        raise ValueError(f"Unknown sample source {src!r} at {side}.{el_name}.{ch} F{f}")

    return tracks, authentic_curves, norm_tracks, elements, integrity_failures


def _aligned_row(rows, name, at):
    nearest = round(at)
    if abs(nearest - at) < 1e-8:
        return rows.get(nearest, {}).get(name)
    low = math.floor(at)
    left = rows.get(low, {}).get(name)
    right = rows.get(low + 1, {}).get(name)
    if not left or not right:
        return None
    frac = at - low
    out = {}
    for q in CHANNELS:
        delta = float(right[q]) - float(left[q])
        if q == "rot":
            delta = wrap_deg(delta)
        out[q] = float(left[q]) + frac * delta
    return out


def _compute_alignment(tracks, norm_tracks, elements):
    """Compute per-element dual-stream alignment errors directly from real tracks."""
    if "recreation" not in norm_tracks:
        return {}
    src_meta = tracks["streams"]["source"]
    rec_meta = tracks["streams"]["recreation"]
    src_fps = float(src_meta["fps"])
    rec_fps = float(rec_meta["fps"])
    src_origin = int(src_meta["range"][0] if src_meta.get("origin") is None else src_meta["origin"])
    rec_origin = int(rec_meta["range"][0] if rec_meta.get("origin") is None else rec_meta["origin"])

    out = {}
    for name in elements:
        pos_errs = []
        scale_errs = []
        rot_errs = []
        frames = []
        for f, row_map in sorted(norm_tracks["source"].items()):
            a = row_map.get(name)
            if a is None:
                continue
            t = (f - src_origin) / src_fps
            at = t * rec_fps + rec_origin
            b = _aligned_row(norm_tracks["recreation"], name, at)
            if b is None:
                continue
            frames.append(f)
            pos_errs.append(math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"])))
            # Percentage points of anchor scale (|delta_scale| * 100), matching summary.json.
            scale_errs.append(abs(float(a["scale"]) - float(b["scale"])) * 100.0)
            rot_errs.append(abs(wrap_deg(float(a["rot"]) - float(b["rot"]))))
        out[name] = {
            "count": len(frames),
            "frames": frames,
            "pos_err_px": pos_errs,
            "scale_err_pct": scale_errs,
            "rot_err_deg": rot_errs,
        }
    return out


def _collapse_stepped_holds(frames, vectors, track_rows, element):
    """Collapse regular 2s/3s repeated-hold exposures and isolated exact anchor-ncc sticky repeats."""
    if len(frames) < 4:
        return frames, vectors
    rows = [track_rows.get(f, {}).get(element) for f in frames]
    hold_flags = [bool(r and r.get("method") == "hold") for r in rows]
    hold_ratio = sum(hold_flags) / len(frames)
    max_run = 0
    cur_run = 0
    for h in hold_flags:
        cur_run = cur_run + 1 if h else 0
        max_run = max(max_run, cur_run)
    collapse_holds = hold_ratio >= 0.25 and max_run <= 2

    # Isolated 1-frame exact identical pose with method=="anchor-ncc" (self.last fallback repeat)
    # is a tracker quantization hold rather than an authored ease-out stop or multi-frame plateau.
    sticky_ncc = [False] * len(frames)
    for i in range(2, len(frames) - 1):
        r = rows[i]
        if (r and r.get("method") == "anchor-ncc"
                and vectors[i] == vectors[i - 1]
                and vectors[i - 1] != vectors[i - 2]
                and vectors[i + 1] != vectors[i]):
            sticky_ncc[i] = True

    if not collapse_holds and not any(sticky_ncc):
        return frames, vectors

    kept_f = [frames[0]]
    kept_v = [vectors[0]]
    for i in range(1, len(frames)):
        if (collapse_holds and hold_flags[i]) or sticky_ncc[i]:
            continue
        kept_f.append(frames[i])
        kept_v.append(vectors[i])
    return kept_f, kept_v


def _lobe_sustained(indices, vel, pts, frames):
    """Return (sustained_speed, direction_unit_vec) from 2-step net velocity in a monotonic lobe."""
    if len(indices) < 2:
        return 0.0, None
    best_spd = 0.0
    best_vec = None
    for a, b in zip(indices, indices[1:]):
        if b != a + 1:
            continue
        dt = float(frames[b + 1] - frames[a])
        if dt <= 0:
            continue
        net = (pts[b + 1] - pts[a]) / dt
        s = float(np.linalg.norm(net))
        if s < 1e-9:
            continue
        unit = net / s
        # Both steps in the pair must support the net velocity (reject 1-frame spikes).
        proj_a = float(np.dot(vel[a], unit))
        proj_b = float(np.dot(vel[b], unit))
        if min(proj_a, proj_b) < 0.35 * s:
            continue
        if s > best_spd:
            best_spd = s
            best_vec = unit
    if best_vec is None:
        return 0.0, None
    return best_spd, best_vec


def _extract_lobe(step_range, vel, spd, min_peak):
    """Collect contiguous same-direction steps starting adjacent to a valley without crossing reversals."""
    noise_floor = 0.25 * min_peak
    anchor = None
    for j in step_range:
        if spd[j] >= noise_floor:
            anchor = j
            break
    if anchor is None:
        return []
    ref_dir = vel[anchor] / max(1e-9, float(spd[anchor]))
    kept = []
    for j in step_range:
        if spd[j] >= noise_floor:
            cos = float(np.dot(vel[j], ref_dir)) / max(1e-9, float(spd[j]))
            if cos <= 0.2:
                break
        kept.append(j)
    return sorted(kept)


def _scan_kinks(frames, coords, element, side, channel_label, lim,
                *, min_travel, min_peak, min_dip, min_jump):
    """Detect stop-and-reaccel kinks, V-shaped cruise dips, and interior velocity jumps."""
    failures = []
    warnings = []
    pts = np.asarray(coords, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    if len(frames) < int(lim["kink_min_segment_frames"]):
        return failures, warnings

    diffs = np.diff(pts, axis=0)
    dts = np.diff(np.asarray(frames, dtype=float))
    step_norms = np.linalg.norm(diffs, axis=1)
    if float(np.sum(step_norms)) < min_travel:
        return failures, warnings

    vel = diffs / dts[:, None]
    spd = np.linalg.norm(vel, axis=1)
    n_steps = len(spd)
    if n_steps < 3:
        return failures, warnings

    floor_ratio = float(lim["kink_floor_ratio"])
    reaccel_ratio = float(lim["kink_reaccel_ratio"])
    dip_ratio = float(lim["kink_dip_ratio"])
    jump_ratio = float(lim["kink_jump_ratio"])
    hold_frames_limit = int(lim["kink_deliberate_hold_frames"])

    visited = set()
    for k in range(1, n_steps - 1):
        if k in visited:
            continue
        # Only evaluate local speed minima as candidate valleys.
        if not (spd[k] <= spd[k - 1] + 1e-9 and spd[k] <= spd[k + 1] + 1e-9):
            continue
        v_min = float(spd[k])
        v0 = k
        v1 = k
        valley_thresh = max(v_min * 1.35 + 1e-6, min_peak * floor_ratio)
        while v0 > 0 and spd[v0 - 1] <= valley_thresh:
            v0 -= 1
        while v1 + 1 < n_steps and spd[v1 + 1] <= valley_thresh:
            v1 += 1
        if v0 == 0 or v1 == n_steps - 1:
            continue
        for idx in range(v0, v1 + 1):
            visited.add(idx)

        pre_lobe = _extract_lobe(range(v0 - 1, max(-1, v0 - 9), -1), vel, spd, min_peak)
        post_lobe = _extract_lobe(range(v1 + 1, min(n_steps, v1 + 9)), vel, spd, min_peak)
        v_pre, dir_pre = _lobe_sustained(pre_lobe, vel, pts, frames)
        v_post, dir_post = _lobe_sustained(post_lobe, vel, pts, frames)
        if dir_pre is None or dir_post is None:
            continue

        cos_dir = float(np.dot(dir_pre, dir_post))
        if cos_dir <= 0.3:
            continue

        valley_span_frames = int(frames[v1 + 1] - frames[v0])
        valley_frame = int(frames[k + 1])

        if (v_pre >= min_peak and v_min <= floor_ratio * v_pre
                and v_post >= max(reaccel_ratio * v_pre, 0.8 * min_peak)):
            if v1 == v0 and v0 >= 1 and v1 + 1 < n_steps:
                # Reject 1-frame quantization sawtooth (big -> ~0 -> big) on continuous ramps.
                enter_2f = float(np.linalg.norm((pts[v0 + 1] - pts[v0 - 1]) / (frames[v0 + 1] - frames[v0 - 1])))
                exit_2f = float(np.linalg.norm((pts[v1 + 2] - pts[v1]) / (frames[v1 + 2] - frames[v1])))
                if min(enter_2f, exit_2f) > 0.45 * v_pre:
                    continue
            if valley_span_frames >= hold_frames_limit and v_min <= 0.25 * min_peak:
                warnings.append(_warning(
                    element,
                    f"{channel_label}_deliberate_hold",
                    valley_span_frames,
                    hold_frames_limit,
                    valley_frame,
                    f"{side}.{element} {channel_label}: sustained hold ({valley_span_frames} frames) near F{valley_frame}",
                    side=side, channel=channel_label, kind="deliberate_hold",
                    v_pre=v_pre, v_valley=v_min, v_post=v_post, hold_frames=valley_span_frames,
                ))
                continue
            failures.append(_failure(
                element,
                f"{channel_label}_stop_reaccel_kink",
                v_min,
                floor_ratio * v_pre,
                valley_frame,
                f"{side}.{element} {channel_label} stop-and-reaccel at F{valley_frame}: "
                f"v_pre={v_pre:.2f}, v_valley={v_min:.2f}, v_post={v_post:.2f}",
                side=side, channel=channel_label, kind="stop_reaccel",
                v_pre=v_pre, v_valley=v_min, v_post=v_post,
            ))
            continue

        # Multi-frame supported V-dip (avoids flagging 1-frame noise dips).
        ref_speed = min(v_pre, v_post)
        if ref_speed >= min_peak and v_min <= dip_ratio * ref_speed and (ref_speed - v_min) >= min_dip:
            failures.append(_failure(
                element,
                f"{channel_label}_cruise_dip_kink",
                v_min,
                dip_ratio * ref_speed,
                valley_frame,
                f"{side}.{element} {channel_label} cruise dip at F{valley_frame}: "
                f"v_pre={v_pre:.2f}, v_valley={v_min:.2f}, v_post={v_post:.2f}",
                side=side, channel=channel_label, kind="cruise_dip",
                v_pre=v_pre, v_valley=v_min, v_post=v_post,
            ))

    # Interior abnormal speed jump (excluding 1-frame isolated spikes).
    for k in range(1, n_steps - 1):
        v_prev = float(spd[k - 1])
        v_curr = float(spd[k])
        v_next = float(spd[k + 1])
        if v_prev < min_peak:
            continue
        cos_forward = float(np.dot(vel[k - 1], vel[k])) / max(1e-9, v_prev * v_curr)
        cos_sustain = float(np.dot(vel[k], vel[k + 1])) / max(1e-9, v_curr * v_next)
        if (cos_forward > 0.3 and cos_sustain > 0.3 and v_curr >= jump_ratio * v_prev
                and (v_curr - v_prev) >= min_jump and v_next >= 0.5 * v_curr):
            join_frame = int(frames[k])
            failures.append(_failure(
                element,
                f"{channel_label}_velocity_jump",
                v_curr,
                jump_ratio * v_prev,
                join_frame,
                f"{side}.{element} {channel_label} sudden speed jump at F{join_frame}: "
                f"{v_prev:.2f} -> {v_curr:.2f}",
                side=side, channel=channel_label, kind="velocity_jump",
                v_pre=v_prev, v_valley=None, v_post=v_curr,
            ))
    return failures, warnings


def _check_element_kinks(norm_tracks, authentic_curves, element, side, lim):
    """Run continuity checks using recomputed authentic_curves (never trusting caller cut events)."""
    failures = []
    warnings = []
    el_curves = authentic_curves["streams"][side]["elements"][element]
    cut_frames = {int(e["frame"]) for e in el_curves.get("events", [])}
    params = el_curves["parameters"]
    samples_by_ch = {ch: params[ch]["samples"] for ch in CHANNELS}
    n_total = len(samples_by_ch["x"])
    if n_total == 0:
        return failures, warnings

    runs = []
    current = []
    for idx in range(n_total):
        frame = int(samples_by_ch["x"][idx]["frame"])
        vals = {ch: samples_by_ch[ch][idx]["value"] for ch in CHANNELS}
        if any(vals[ch] is None for ch in CHANNELS):
            if current:
                runs.append(current)
                current = []
            continue
        if current and (frame in cut_frames or frame != current[-1][0] + 1):
            runs.append(current)
            current = []
        current.append((frame, vals["x"], vals["y"], vals["scale"], vals["rot"]))
    if current:
        runs.append(current)

    track_rows = norm_tracks[side]
    fps = float(authentic_curves["streams"][side]["fps"])
    # Calibrate per-frame speed thresholds (defined at 60fps) to the stream's actual fps.
    fps_scale = max(1.0, 60.0 / fps)
    for run in runs:
        if len(run) < int(lim["kink_min_segment_frames"]):
            continue
        frames = [r[0] for r in run]
        raw_vecs = [(r[1], r[2], r[3], r[4]) for r in run]
        frames, vecs = _collapse_stepped_holds(frames, raw_vecs, track_rows, element)
        if len(frames) < int(lim["kink_min_segment_frames"]):
            continue

        xy = np.array([(v[0], v[1]) for v in vecs], dtype=float)
        scale_pct = np.array([v[2] * 100.0 for v in vecs], dtype=float)
        rot_unwrapped = np.rad2deg(np.unwrap(np.deg2rad([v[3] for v in vecs])))

        f_xy, w_xy = _scan_kinks(
            frames, xy, element, side, "position", lim,
            min_travel=float(lim["kink_min_travel_px"]),
            min_peak=float(lim["kink_min_peak_speed_px"]) * fps_scale,
            min_dip=float(lim["kink_min_dip_px"]) * fps_scale,
            min_jump=float(lim["kink_min_jump_px"]) * fps_scale,
        )
        f_sc, w_sc = _scan_kinks(
            frames, scale_pct, element, side, "scale", lim,
            min_travel=float(lim["kink_min_travel_scale_pct"]),
            min_peak=float(lim["kink_min_peak_speed_scale_pct"]) * fps_scale,
            min_dip=float(lim["kink_min_dip_scale_pct"]) * fps_scale,
            min_jump=float(lim["kink_min_jump_scale_pct"]) * fps_scale,
        )
        f_rt, w_rt = _scan_kinks(
            frames, rot_unwrapped, element, side, "rot", lim,
            min_travel=float(lim["kink_min_travel_rot_deg"]),
            min_peak=float(lim["kink_min_peak_speed_rot_deg"]) * fps_scale,
            min_dip=float(lim["kink_min_dip_rot_deg"]) * fps_scale,
            min_jump=float(lim["kink_min_jump_rot_deg"]) * fps_scale,
        )
        failures.extend(f_xy + f_sc + f_rt)
        warnings.extend(w_xy + w_sc + w_rt)

    return failures, warnings


def evaluate_gate(tracks, curves, *, config=None, summary=None):
    """Evaluate curve integrity, coverage, dual-stream alignment, and motion continuity gates."""
    del summary  # Alignment is always computed directly from verified tracks.
    base_thresholds, per_element = merge_gate_config(config)
    tracks, authentic_curves, norm_tracks, elements, integrity_failures = _validate_and_audit_packets(
        tracks, curves, config=config,
    )

    has_rec = "recreation" in norm_tracks
    alignment = _compute_alignment(tracks, norm_tracks, elements)

    failures = list(integrity_failures)
    warnings = []
    metrics_by_element = {}

    src_range = tracks["streams"]["source"]["range"]
    src_total = max(1, int(src_range[1]) - int(src_range[0]) + 1)
    if has_rec:
        rec_range = tracks["streams"]["recreation"]["range"]
        rec_total = max(1, int(rec_range[1]) - int(rec_range[0]) + 1)
    else:
        rec_total = 0

    for name in elements:
        lim = dict(base_thresholds)
        lim.update(per_element.get(name, {}))
        src_measured = sum(
            1 for f in range(int(src_range[0]), int(src_range[1]) + 1)
            if norm_tracks["source"].get(f, {}).get(name) is not None
        )
        src_ratio = src_measured / src_total

        el_metrics = {
            "source_measured": src_measured,
            "source_total": src_total,
            "source_ratio": _finite(src_ratio),
        }

        min_src_frames = min(int(lim["min_measured_frames"]), src_total)
        if src_measured < min_src_frames:
            failures.append(_failure(
                name, "source_measured_frames", src_measured, min_src_frames, None,
                f"{name}: only {src_measured}/{src_total} source frames measured (< {min_src_frames})",
            ))
        if src_ratio < float(lim["min_source_ratio"]):
            failures.append(_failure(
                name, "source_coverage_ratio", src_ratio, lim["min_source_ratio"], None,
                f"{name}: source coverage {src_ratio:.3f} < {lim['min_source_ratio']:.3f}",
            ))

        if has_rec:
            rec_measured = sum(
                1 for f in range(int(rec_range[0]), int(rec_range[1]) + 1)
                if norm_tracks["recreation"].get(f, {}).get(name) is not None
            )
            rec_ratio = rec_measured / rec_total
            al = alignment[name]
            compared_count = al["count"]
            compared_ratio = compared_count / src_total
            aligned_ratio = compared_count / max(1, src_measured) if src_measured > 0 else 0.0
            el_metrics.update({
                "recreation_measured": rec_measured,
                "recreation_total": rec_total,
                "recreation_ratio": _finite(rec_ratio),
                "compared_count": compared_count,
                "compared_ratio": _finite(compared_ratio),
                "aligned_ratio": _finite(aligned_ratio),
            })

            min_rec_frames = min(int(lim["min_measured_frames"]), rec_total)
            if rec_measured < min_rec_frames:
                failures.append(_failure(
                    name, "recreation_measured_frames", rec_measured, min_rec_frames, None,
                    f"{name}: only {rec_measured}/{rec_total} recreation frames measured (< {min_rec_frames})",
                ))
            if rec_ratio < float(lim["min_recreation_ratio"]):
                failures.append(_failure(
                    name, "recreation_coverage_ratio", rec_ratio, lim["min_recreation_ratio"], None,
                    f"{name}: recreation coverage {rec_ratio:.3f} < {lim['min_recreation_ratio']:.3f}",
                ))
            if compared_count == 0 or compared_ratio < float(lim["min_compared_ratio"]):
                failures.append(_failure(
                    name, "compared_ratio", compared_ratio, lim["min_compared_ratio"], None,
                    f"{name}: time-aligned comparison coverage {compared_count}/{src_total} "
                    f"({compared_ratio:.3f}) < {lim['min_compared_ratio']:.3f}",
                ))
            if src_measured > 0 and aligned_ratio < float(lim["min_aligned_ratio"]):
                failures.append(_failure(
                    name, "aligned_coverage_ratio", aligned_ratio, lim["min_aligned_ratio"], None,
                    f"{name}: aligned/source-measured ratio {compared_count}/{src_measured} "
                    f"({aligned_ratio:.3f}) < {lim['min_aligned_ratio']:.3f}",
                ))

            if compared_count > 0:
                frames = al["frames"]
                checks = [
                    ("pos_err_px", al["pos_err_px"], "median_pos_err_px", "max_pos_err_px", "px"),
                    ("scale_err_pct", al["scale_err_pct"], "median_scale_err_pct", "max_scale_err_pct", "%"),
                    ("rot_err_deg", al["rot_err_deg"], "median_rot_err_deg", "max_rot_err_deg", "deg"),
                ]
                for prefix, vals, med_key, max_key, unit in checks:
                    arr = np.asarray(vals, dtype=float)
                    med_val = float(np.median(arr))
                    max_idx = int(np.argmax(arr))
                    max_val = float(arr[max_idx])
                    worst_frame = int(frames[max_idx])
                    el_metrics[med_key] = _finite(med_val)
                    el_metrics[max_key] = _finite(max_val)
                    el_metrics[f"worst_{prefix}_frame"] = worst_frame
                    if med_val > float(lim[med_key]):
                        failures.append(_failure(
                            name, med_key, med_val, lim[med_key], worst_frame,
                            f"{name}: median {prefix} {med_val:.2f} {unit} > {lim[med_key]:.2f} {unit}",
                        ))
                    if max_val > float(lim[max_key]):
                        failures.append(_failure(
                            name, max_key, max_val, lim[max_key], worst_frame,
                            f"{name}: max {prefix} {max_val:.2f} {unit} at F{worst_frame} > {lim[max_key]:.2f} {unit}",
                        ))

        if lim.get("check_motion_kinks", True):
            mode = lim["kink_stream"]
            if mode == "both":
                sides = [s for s in ("source", "recreation") if s in norm_tracks]
            elif mode == "recreation":
                sides = ["recreation"] if has_rec else ["source"]
            else:
                sides = ["source"]
            for side in sides:
                kf, kw = _check_element_kinks(norm_tracks, authentic_curves, name, side, lim)
                failures.extend(kf)
                warnings.extend(kw)

        # Surface low-confidence curve fits, measured spikes, and isolated 1-frame jumps.
        for side in authentic_curves["streams"]:
            el_c = authentic_curves["streams"][side]["elements"][name]
            for ch in CHANNELS:
                ch_d = el_c["parameters"][ch]
                for seg in ch_d["segments"]:
                    if seg.get("isolated_jump"):
                        warnings.append(_warning(
                            name, f"{side}_{ch}_isolated_jump", seg["coefficients"][0], None, seg["start"],
                            f"{side}.{name}.{ch} isolated single-frame jump at F{seg['start']} "
                            f"(value={seg['coefficients'][0]:.4g} preserved)",
                        ))
                    elif seg.get("low_confidence"):
                        warnings.append(_warning(
                            name, f"{side}_{ch}_low_confidence", seg["rms"], None, seg["start"],
                            f"{side}.{name}.{ch} [{seg['start']}..{seg['end']}] ({seg['model']}) "
                            f"high residual rms={seg['rms']:.3f}",
                        ))
                spikes = [s["frame"] for s in ch_d["samples"] if s.get("spike")]
                if spikes:
                    warnings.append(_warning(
                        name, f"{side}_{ch}_spikes", len(spikes), None, spikes[0],
                        f"{side}.{name}.{ch} has {len(spikes)} measured spike(s): {spikes[:5]}",
                    ))

        metrics_by_element[name] = el_metrics

    thresholds_out = dict(base_thresholds)
    if per_element:
        thresholds_out["elements"] = per_element

    return {
        "passed": len(failures) == 0,
        "enforce": bool(base_thresholds["enforce"]),
        "thresholds": thresholds_out,
        "failures": failures,
        "warnings": warnings,
        "metrics": metrics_by_element,
    }


KINK_UNITS = {"position": "px/frame", "scale": "%/frame", "rot": "deg/frame"}


def kink_candidates(tracks, curves, *, config=None):
    """List curve kinks for human review, recomputed from real tracks. Returns no verdict.

    Kinds: stop_reaccel, cruise_dip, velocity_jump, deliberate_hold (sustained pause),
    single_frame_jump (one exposure cut off by parameter jumps on both sides) and measured_spike.
    Speeds are per frame of the stream that shows the candidate."""
    tracks = _load_packet(tracks, "tracks")
    curves = _load_packet(curves, "curves")
    base, per_element = merge_gate_config(config)
    norm_tracks = {}
    for side in ("source", "recreation"):
        if side in tracks:
            ordered, _, _ = _normalize_stream(tracks, side)
            norm_tracks[side] = {f: row_map for f, row_map in ordered}
    found = []
    for name in _infer_elements(tracks, config=config):
        lim = dict(base)
        lim.update(per_element.get(name, {}))
        for side in norm_tracks:
            stream = curves["streams"][side]
            fps, origin = float(stream["fps"]), int(stream["origin"])
            el = stream["elements"].get(name)
            if el is None:
                continue
            kf, kw = _check_element_kinks(norm_tracks, curves, name, side, lim)
            for item in kf + [w for w in kw if w.get("kind") == "deliberate_hold"]:
                found.append(dict(
                    element=name, side=side, channel=item["channel"], frame=item["frame"],
                    kind=item["kind"], v_pre=item.get("v_pre"), v_valley=item.get("v_valley"),
                    v_post=item.get("v_post"), unit=KINK_UNITS[item["channel"]], detail=item["message"],
                ))
            jumps = sorted({int(seg["start"]) for ch in CHANNELS for seg in el["parameters"][ch]["segments"]
                            if seg.get("isolated_jump")})
            for f in jumps:
                found.append(dict(element=name, side=side, channel="all", frame=f, kind="single_frame_jump",
                                  v_pre=None, v_valley=None, v_post=None, unit=None,
                                  detail=f"{side}.{name}: F{f} is cut off by parameter jumps on both sides; "
                                         "its measured value is kept"))
            for ch in CHANNELS:
                for s in el["parameters"][ch]["samples"]:
                    if s.get("spike"):
                        found.append(dict(element=name, side=side, channel=ch, frame=int(s["frame"]),
                                          kind="measured_spike", v_pre=None, v_valley=None, v_post=None,
                                          unit=None, residual=s["residual"],
                                          detail=f"{side}.{name}.{ch} F{s['frame']}: measured value is "
                                                 f"{s['residual']:+.4g} from the fitted curve"))
            for item in found:
                if item["side"] == side and "seconds" not in item:
                    item["seconds"] = _finite((item["frame"] - origin) / fps)
    order = {"source": 0, "recreation": 1}
    found.sort(key=lambda c: (order[c["side"]], c["element"], c["frame"], c["channel"], c["kind"]))
    for i, item in enumerate(found, 1):
        item["id"] = i
        item["status"] = "candidate: needs human review"
    return found
