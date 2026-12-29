"""Per-element motion segmentation, BIC multi-model curve fitting, and interior gap prediction."""
from copy import deepcopy
import math
from pathlib import Path
import json

import numpy as np


CHANNELS = ("x", "y", "scale", "rot")

DEFAULT_CURVE_CONFIG = {
    "max_prediction_gap": 12,
    "cuts": {
        "position": 50.0,
        "rotation": 8.0,
        "scale_ratio": 1.30,
        "frame_diff": 0.16,
        "local_diff": 0.045,
    },
    "residual": {
        "x": 2.0,
        "y": 2.0,
        "scale": 0.015,
        "rot": 0.6,
    },
    "spike_sigma": 3.0,
    "trend_improvement": 10.0,
}

_EXP_DECAYS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
_SPRING_DECAYS = (0.5, 1.0, 2.0, 4.0, 7.0)
_SPRING_OMEGAS = (3.14, 6.28, 9.42, 12.56, 18.84)


def merge_curve_config(config=None):
    """Deep-merge optional shot/curve overrides onto DEFAULT_CURVE_CONFIG."""
    cfg = deepcopy(DEFAULT_CURVE_CONFIG)
    raw = {} if config is None else config
    if not isinstance(raw, dict):
        raise ValueError("Curve configuration must be a mapping")
    if "curves" in raw:
        raw = {} if raw["curves"] is None else raw["curves"]
        if not isinstance(raw, dict):
            raise ValueError("shot.curves configuration must be a mapping")
    elif any(k in raw for k in ("anchor", "source", "recreation", "masks", "gate", "output")) or isinstance(raw.get("elements"), list):
        raw = {}
    for key in ("max_prediction_gap", "spike_sigma", "trend_improvement"):
        if key in raw and raw[key] is not None:
            cfg[key] = raw[key]
    for group in ("cuts", "residual"):
        if isinstance(raw.get(group), dict):
            cfg[group].update(raw[group])
    if cfg["max_prediction_gap"] < 0:
        raise ValueError("curves.max_prediction_gap must be >= 0")
    if cfg["cuts"]["position"] <= 0 or cfg["cuts"]["rotation"] <= 0 or cfg["cuts"]["scale_ratio"] <= 1:
        raise ValueError("cuts thresholds must be positive (and scale_ratio > 1)")
    for ch, val in cfg["residual"].items():
        if val <= 0:
            raise ValueError(f"residual.{ch} must be positive")
    return cfg


def wrap_deg(angle):
    """Wrap angle difference in degrees into [-180, 180)."""
    return (float(angle) + 180.0) % 360.0 - 180.0


def _finite(value):
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite curve value: {value!r}")
    return val


def _design(kind, u, shape):
    u = np.asarray(u, dtype=float)
    ones = np.ones_like(u)
    if kind == "hold":
        return ones[:, None]
    if kind == "linear":
        return np.column_stack([ones, u])
    if kind == "bezier":
        return np.column_stack([(1.0 - u) ** 3, 3.0 * u * (1.0 - u) ** 2, 3.0 * u * u * (1.0 - u), u ** 3])
    decay = np.exp(-float(shape[0]) * u)
    if kind == "exponential":
        return np.column_stack([ones, decay])
    if kind == "spring":
        phase = float(shape[1]) * u
        return np.column_stack([ones, decay * np.cos(phase), decay * np.sin(phase)])
    raise ValueError(f"Unknown curve model: {kind!r}")


def evaluate_segment(seg, frames):
    """Evaluate a fitted segment dictionary at scalar or sequence frame numbers."""
    scalar_input = np.ndim(frames) == 0
    arr = np.atleast_1d(np.asarray(frames, dtype=float))
    span = max(1, int(seg["end"]) - int(seg["start"]))
    u = (arr - float(seg["start"])) / span
    values = _design(seg["model"], u, seg.get("shape", ())) @ np.asarray(seg["coefficients"], dtype=float)
    return float(values[0]) if scalar_input else values


def fit_segment(f, y, tol, candidates=None):
    """Fit candidate models to 1D segment samples (f, y) and select the best by BIC."""
    f = np.asarray(f, dtype=int)
    y = np.asarray(y, dtype=float)
    if len(f) == 0:
        raise ValueError("Cannot fit an empty segment")
    span = max(1, int(f[-1]) - int(f[0]))
    u = (f - int(f[0])) / span
    if candidates is None:
        models = [("hold", ()), ("linear", ()), ("bezier", ())]
        models += [("exponential", (d,)) for d in _EXP_DECAYS]
        models += [("spring", (d, w)) for d in _SPRING_DECAYS for w in _SPRING_OMEGAS]
    else:
        models = list(candidates)
    floor = (tol * 0.01) ** 2
    best = None
    n = len(f)
    for kind, shape in models:
        mat = _design(kind, u, shape)
        k = mat.shape[1] + len(shape)
        if n < k + (kind not in ("linear", "hold")):
            continue
        coef = np.linalg.lstsq(mat, y, rcond=None)[0]
        if kind == "bezier":
            # Single easing transition requires monotonic control ordinates.
            z = np.diff(coef)
            if float(np.min(z)) < -tol * 0.01 and float(np.max(z)) > tol * 0.01:
                continue
        err = mat @ coef - y
        mse = float(np.mean(err ** 2))
        bic = n * math.log(max(mse, floor)) + k * math.log(max(n, 1))
        if best is None or bic < best["bic"]:
            rms = math.sqrt(mse)
            max_err = float(np.max(np.abs(err)))
            low = rms > tol or max_err > 3.0 * tol
            best = {
                "start": int(f[0]),
                "end": int(f[-1]),
                "model": kind,
                "shape": [_finite(v) for v in shape],
                "coefficients": [_finite(v) for v in coef],
                "bic": _finite(bic),
                "rms": _finite(rms),
                "max_error": _finite(max_err),
                "measured_count": int(n),
                "low_confidence": bool(low),
                "start_reason": None,
            }
            if kind == "bezier":
                best["control_points"] = [
                    [1.0 / 3.0, _finite(coef[1])],
                    [2.0 / 3.0, _finite(coef[2])],
                ]
        if kind == "hold" and mse <= floor:
            break
    return best


def _trend_segments(f, y, tol, improvement=10.0):
    """Test one interior trend_change split when a whole segment has high residual."""
    whole = fit_segment(f, y, tol)
    if not whole["low_confidence"] or len(f) < 10:
        return [whole]

    # Do not mistake 1 (or rare isolated) transient spike(s) inside a clean curve for a trend change.
    errs = np.abs(evaluate_segment(whole, f) - y)
    max_outliers = max(1, len(f) // 12)
    order = np.argsort(errs)[::-1]
    for k in range(1, max_outliers + 1):
        keep = np.ones(len(f), dtype=bool)
        keep[order[:k]] = False
        if keep.sum() < 6:
            break
        inlier_fit = fit_segment(f[keep], y[keep], tol)
        if not inlier_fit["low_confidence"]:
            return [whole]

    u = (f - f[0]).astype(float)
    prefix = np.vstack([np.zeros(5), np.cumsum(np.column_stack([u, y, u * u, u * y, y * y]), axis=0)])

    def linear_sse(start, end):
        sx, sy, sxx, sxy, syy = prefix[end] - prefix[start]
        cnt = end - start
        return max(0.0, syy - sy * sy / cnt - (sxy - sx * sy / cnt) ** 2 / max(1e-12, sxx - sx * sx / cnt))

    splits = [i for i in range(4, len(f) - 3) if f[i] == f[i - 1] + 1]
    if not splits:
        return [whole]
    split = min(splits, key=lambda j: linear_sse(0, j) + linear_sse(j, len(f)))
    parts = [fit_segment(f[:split], y[:split], tol), fit_segment(f[split:], y[split:], tol)]
    n = len(f)
    mse = sum(p["rms"] ** 2 * p["measured_count"] for p in parts) / n
    k = 1 + sum(len(p["coefficients"]) + len(p["shape"]) for p in parts)
    combined_bic = n * math.log(max(mse, (tol * 0.01) ** 2)) + k * math.log(n)
    if combined_bic + improvement >= whole["bic"]:
        return [whole]
    parts[1]["start_reason"] = "trend_change"
    return parts


def _normalize_stream(tracks, side):
    """Return ordered frame range, sorted (frame, row_or_none) pairs, fps, origin."""
    raw = tracks[side]
    if not isinstance(raw, dict):
        raise ValueError(f"tracks.{side} must be a frame mapping")
    stream_meta = tracks.get("streams", {}).get(side)
    if not isinstance(stream_meta, dict):
        raise ValueError(f"tracks.streams missing metadata mapping for {side!r}")
    if "range" not in stream_meta or not isinstance(stream_meta["range"], (list, tuple)) or len(stream_meta["range"]) != 2:
        raise ValueError(f"tracks.streams.{side} missing valid [start, end] 'range'")
    if "fps" not in stream_meta or stream_meta["fps"] is None:
        raise ValueError(f"tracks.streams.{side} missing required 'fps'")
    lo, hi = int(stream_meta["range"][0]), int(stream_meta["range"][1])
    if hi < lo:
        raise ValueError(f"tracks.streams.{side}.range invalid: [{lo}, {hi}]")
    fps = _finite(stream_meta["fps"])
    if fps <= 0:
        raise ValueError(f"Stream {side!r} requires positive fps, got {fps}")
    origin = int(lo if stream_meta.get("origin") is None else stream_meta["origin"])
    by_frame = {int(k): v for k, v in raw.items()}
    ordered = [(f, by_frame.get(f) or {}) for f in range(lo, hi + 1)]
    return ordered, fps, origin


def _infer_elements(tracks, config=None):
    names = []
    seen = set()
    if isinstance(config, dict) and isinstance(config.get("elements"), list):
        for item in config["elements"]:
            if isinstance(item, dict) and item.get("name") and item["name"] not in seen:
                names.append(item["name"])
                seen.add(item["name"])
    for name in tracks.get("centres", {}) or {}:
        if name not in seen:
            names.append(name)
            seen.add(name)
    for side in ("source", "recreation"):
        if side not in tracks or not isinstance(tracks[side], dict):
            continue
        for _, row_map in sorted((int(k), v) for k, v in tracks[side].items()):
            if not isinstance(row_map, dict):
                continue
            for name in row_map:
                if name not in seen:
                    names.append(name)
                    seen.add(name)
    return names


def _step_motion(a, b, cuts):
    pos = math.hypot(b["x"] - a["x"], b["y"] - a["y"]) / cuts["position"]
    rot = abs(wrap_deg(b["rot"] - a["rot"])) / cuts["rotation"]
    if a["scale"] > 0 and b["scale"] > 0:
        scl = abs(math.log(b["scale"] / a["scale"])) / math.log(cuts["scale_ratio"])
    else:
        scl = float("inf")
    return max(pos, rot, scl)


def _velocity(a, b, dt):
    return (
        (b["x"] - a["x"]) / dt,
        (b["y"] - a["y"]) / dt,
        wrap_deg(b["rot"] - a["rot"]) / dt,
        math.log(b["scale"] / a["scale"]) / dt if (a["scale"] > 0 and b["scale"] > 0) else 0.0,
    )


def _vel_jump(v0, v1, cuts):
    pos = math.hypot(v1[0] - v0[0], v1[1] - v0[1]) / cuts["position"]
    rot = abs(v1[2] - v0[2]) / cuts["rotation"]
    scl = abs(v1[3] - v0[3]) / math.log(cuts["scale_ratio"])
    return max(pos, rot, scl)


def detect_events(ordered_frames, element, cfg):
    """Detect cut events (parameter jumps and unsupported gaps) for one element."""
    cuts = cfg["cuts"]
    max_gap = int(cfg["max_prediction_gap"])
    observed = [(f, rows.get(element)) for f, rows in ordered_frames if rows.get(element) is not None]
    if len(observed) < 2:
        return []
    events = []
    for idx in range(1, len(observed)):
        prev_f, a = observed[idx - 1]
        curr_f, b = observed[idx]
        why = []
        gap = curr_f - prev_f - 1
        if gap > max_gap:
            why.append("unsupported_gap")
        dt = curr_f - prev_f
        raw_ratio = _step_motion(a, b, cuts)
        if dt == 1:
            # Allow steady fast pans when adjacent steps have matching velocity, while
            # catching step cuts, sudden velocity changes, and single-frame glitches.
            if raw_ratio >= 1.0:
                v_curr = _velocity(a, b, 1.0)
                disagree = raw_ratio >= 2.0
                if idx >= 2 and observed[idx - 1][0] - observed[idx - 2][0] <= 2:
                    f0, p0 = observed[idx - 2]
                    v_prev = _velocity(p0, a, float(prev_f - f0))
                    if _vel_jump(v_prev, v_curr, cuts) >= 0.5:
                        disagree = True
                elif idx == 1 and idx + 1 < len(observed) and observed[idx + 1][0] - curr_f <= 2:
                    f2, p2 = observed[idx + 1]
                    v_next = _velocity(b, p2, float(f2 - curr_f))
                    if _vel_jump(v_curr, v_next, cuts) >= 0.5:
                        disagree = True
                elif idx == 1 or len(observed) == 2:
                    disagree = True
                if disagree:
                    why.append("parameter_jump")
        elif "unsupported_gap" not in why:
            # Across a short interior gap, extrapolate prior velocity when available so
            # smooth motion across blurred frames does not trigger a spurious cut.
            if idx >= 2 and observed[idx - 1][0] - observed[idx - 2][0] <= 2:
                f0, p0 = observed[idx - 2]
                v_prev = _velocity(p0, a, float(prev_f - f0))
                extrap = {
                    "x": a["x"] + v_prev[0] * dt,
                    "y": a["y"] + v_prev[1] * dt,
                    "rot": a["rot"] + v_prev[2] * dt,
                    "scale": a["scale"] * math.exp(max(-4.0, min(4.0, v_prev[3] * dt))),
                }
                if _step_motion(extrap, b, cuts) >= 1.0 + 0.25 * (dt - 1):
                    why.append("parameter_jump")
            elif raw_ratio / math.sqrt(dt) >= 1.0:
                why.append("parameter_jump")
        if why:
            events.append({"frame": int(curr_f), "reason": why})
    return events


def _robust_scale(residuals):
    arr = np.abs(np.asarray(residuals, dtype=float))
    if len(arr) < 3:
        return 0.0
    return float(np.median(arr) * 1.4826)


def predict_stream(tracks, side, element_names, cfg):
    """Fit per-element, per-channel curves and fill short interior gaps on one stream."""
    ordered, fps, origin = _normalize_stream(tracks, side)
    if not ordered:
        return {"fps": fps, "origin": origin, "range": [0, -1], "events": [], "elements": {}}
    first_frame = ordered[0][0]
    last_frame = ordered[-1][0]
    all_events = set()
    elements_out = {}

    for name in element_names:
        cuts = detect_events(ordered, name, cfg)
        cut_by_frame = {e["frame"]: e["reason"] for e in cuts}
        breaks = [first_frame] + [e["frame"] for e in cuts] + [last_frame + 1]
        all_events.update(breaks[1:-1])
        rows = [row_map.get(name) for _, row_map in ordered]
        parameters = {}

        for key in CHANNELS:
            tol = float(cfg["residual"][key])
            raw_values = [None if r is None else _finite(r[key]) for r in rows]
            samples = [
                {
                    "frame": int(f),
                    "t": _finite((f - origin) / fps),
                    "value": v,
                    "fitted": None,
                    "residual": None,
                    "spike": False,
                    "source": None if v is None else "measured",
                    "confidence": None if v is None else _finite(min(1.0, max(0.0, 1.0 if r.get("cc") is None else float(r["cc"])))),
                }
                for (f, _), r, v in zip(ordered, rows, raw_values)
            ]
            segments = []
            for seg_idx, (left, right) in enumerate(zip(breaks, breaks[1:])):
                observed_frames = [n for n in range(left, right) if raw_values[n - first_frame] is not None]
                if not observed_frames:
                    continue
                f_arr = np.asarray(observed_frames, dtype=int)
                y_raw = np.array([raw_values[n - first_frame] for n in f_arr], dtype=float)
                y_fit = np.rad2deg(np.unwrap(np.deg2rad(y_raw))) if key == "rot" else y_raw

                # Flag isolated 1-frame segments bounded on both sides by parameter_jump cuts.
                isolated_jump = (
                    len(observed_frames) == 1
                    and "parameter_jump" in cut_by_frame.get(left, ())
                    and "parameter_jump" in cut_by_frame.get(right, ())
                )

                for seg in _trend_segments(f_arr, y_fit, tol, float(cfg["trend_improvement"])):
                    if key == "rot":
                        seg["unwrapped"] = True
                    if isolated_jump:
                        seg["isolated_jump"] = True
                    segments.append(seg)
                    a, b = seg["start"], seg["end"]
                    seg_obs = [n for n in observed_frames if a <= n <= b]
                    seg_fitted = evaluate_segment(seg, seg_obs)

                    # Measured frames ALWAYS retain their original measured values;
                    # only residuals and spike flags are annotated.
                    seg_residuals = []
                    for n, fit_val in zip(seg_obs, seg_fitted):
                        idx = n - first_frame
                        meas_val = raw_values[idx]
                        res = wrap_deg(meas_val - fit_val) if key == "rot" else (meas_val - fit_val)
                        samples[idx]["fitted"] = _finite(wrap_deg(fit_val) if key == "rot" else fit_val)
                        samples[idx]["residual"] = _finite(res)
                        if isolated_jump:
                            samples[idx]["isolated_jump"] = True
                        seg_residuals.append(res)

                    spike_limit = max(float(cfg["spike_sigma"]) * tol, 4.0 * _robust_scale(seg_residuals))
                    for n, res in zip(seg_obs, seg_residuals):
                        if abs(res) > spike_limit:
                            samples[n - first_frame]["spike"] = True

                    # Interior missing frames strictly bounded on both sides inside [a, b].
                    missing = [n for n in range(a, b + 1) if raw_values[n - first_frame] is None]
                    if missing:
                        obs_np = np.asarray(seg_obs, dtype=int)
                        for n, pred_val in zip(missing, evaluate_segment(seg, missing)):
                            idx = n - first_frame
                            pos = int(np.searchsorted(obs_np, n))
                            left_obs = int(obs_np[max(0, pos - 1)])
                            right_obs = int(obs_np[min(len(obs_np) - 1, pos)])
                            distance = min(abs(n - left_obs), abs(right_obs - n))
                            cc_left = rows[left_obs - first_frame].get("cc")
                            cc_right = rows[right_obs - first_frame].get("cc")
                            cc_pair = min(
                                1.0 if cc_left is None else _finite(cc_left),
                                1.0 if cc_right is None else _finite(cc_right),
                            )
                            conf = cc_pair * math.exp(-distance / 8.0) / (1.0 + seg["rms"] / tol)
                            conf = round(min(0.95, max(0.0, conf)), 6)
                            val_out = _finite(wrap_deg(pred_val) if key == "rot" else pred_val)
                            samples[idx].update(
                                value=val_out,
                                fitted=val_out,
                                residual=None,
                                spike=False,
                                source="predicted",
                                confidence=_finite(conf),
                            )

            parameters[key] = {"segments": segments, "samples": samples}
        elements_out[name] = {"events": cuts, "parameters": parameters}

    return {
        "fps": _finite(fps),
        "origin": int(origin),
        "range": [int(first_frame), int(last_frame)],
        "events": sorted(int(x) for x in all_events),
        "elements": elements_out,
    }


def predict_curves(tracks, config=None):
    """Build deterministic, JSON-safe motion curves and interior predictions for all streams."""
    if isinstance(tracks, (str, Path)):
        tracks = json.loads(Path(tracks).read_text(encoding="utf8"))
    if not isinstance(tracks, dict) or "source" not in tracks or "streams" not in tracks:
        raise ValueError("predict_curves requires a tracks dictionary with 'source' and 'streams'")
    cfg = merge_curve_config(config)
    element_names = _infer_elements(tracks, config=config)
    streams = {}
    for side in ("source", "recreation"):
        if side in tracks:
            streams[side] = predict_stream(tracks, side, element_names, cfg)
    return {
        "version": 1,
        "anchor": tracks.get("anchor"),
        "config": cfg,
        "streams": streams,
    }


def export_keyframes(curves_data, element, parameter, *, stream="source", output=None):
    """Export fitted segments of one element parameter as a Blender F-curve keyframe descriptor."""
    if isinstance(curves_data, (str, Path)):
        curves_data = json.loads(Path(curves_data).read_text(encoding="utf8"))
    streams = curves_data.get("streams", {})
    if stream not in streams:
        raise ValueError(f"Unknown stream {stream!r}; expected one of {sorted(streams)}")
    stream_data = streams[stream]
    elements = stream_data.get("elements", {})
    if element not in elements:
        raise ValueError(f"Unknown element {element!r}; expected one of {sorted(elements)}")
    params = elements[element].get("parameters", {})
    if parameter not in params:
        raise ValueError(f"Unknown parameter {parameter!r}; expected one of {sorted(params)}")

    segments = params[parameter].get("segments", [])
    keys = []
    for seg in segments:
        if keys and seg.get("start_reason") == "trend_change":
            keys[-1]["interpolation"] = "LINEAR"
        a, b = int(seg["start"]), int(seg["end"])
        model = seg["model"]
        frame_list = sorted({a, b}) if model in ("hold", "linear", "bezier") else list(range(a, b + 1))
        part = []
        for n in frame_list:
            val = _finite(evaluate_segment(seg, n))
            part.append({
                "frame": int(n),
                "value": val,
                "interpolation": "CONSTANT",
                "handle_left": [float(n), val],
                "handle_right": [float(n), val],
            })
        for p, q in zip(part, part[1:]):
            if model == "hold":
                continue
            if model == "linear":
                p["interpolation"] = "LINEAR"
                continue
            p["interpolation"] = "BEZIER"
            dt = (q["frame"] - p["frame"]) / 3.0
            if model == "bezier":
                y1, y2 = float(seg["coefficients"][1]), float(seg["coefficients"][2])
            else:
                n, m = p["frame"], q["frame"]
                eps = 1e-3
                v = evaluate_segment(seg, [n - eps, n + eps, m - eps, m + eps])
                y1 = p["value"] + dt * (v[1] - v[0]) / (2.0 * eps)
                y2 = q["value"] - dt * (v[3] - v[2]) / (2.0 * eps)
            p["handle_right"] = [_finite(p["frame"] + dt), _finite(y1)]
            q["handle_left"] = [_finite(q["frame"] - dt), _finite(y2)]
        keys.extend(part)

    if not keys:
        raise ValueError(f"No fitted segments available to export for {stream}.{element}.{parameter}")

    descriptor = {
        "element": element,
        "parameter": parameter,
        "stream": stream,
        "fps": float(stream_data["fps"]),
        "origin": int(stream_data["origin"]),
        "spans": [[int(s["start"]), int(s["end"])] for s in segments],
        "keyframes": keys,
    }
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(descriptor, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    return descriptor
