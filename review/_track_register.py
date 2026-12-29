"""Proposal generation and independent full-resolution footprint verification."""
import math

import numpy as np

from ._cv import cv
from ._track_fit import (
    IDENTITY, STEP, Template, cached_features, compose, correlation, evaluate,
    features, flow_fit, footprint_cc, full_matrix, highpass, local_pose, mapped,
    observations, pose_row, refine, sample, sift_fit,
)
from ._track_masks import Rules

cv2 = cv()


class Frame:
    def __init__(self, image, specs, definitions):
        small = cv2.pyrDown(image)
        rules = Rules(small, definitions, STEP)
        full = Rules(image, definitions)
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.inside = np.ones_like(self.small_gray)
        self.inputs, self.signals, self.raw = {}, {}, {}
        self.fractions, self.interiors, self.paint = {}, {}, {}
        for name, e in specs.items():
            signal = self.small_gray
            valid = rules(e["visible"]).astype(np.uint8) if "visible" in e else self.inside
            self.signals[name] = self.gray
            if e["signal"] == "highpass":
                sigma = e["sigma"]
                self.signals[name] = highpass(self.gray, sigma)
                raw = highpass(signal.astype(np.float32), sigma/STEP)
                self.raw[name] = raw
                signal = np.clip(128 + 4*raw, 0, 255).astype(np.uint8)
                surface = e.get("surface", {"all": True})
                self.fractions[name] = rules(surface).mean()
                valid = valid & rules({"erode": [surface, 10]})
                self.interiors[name] = full({"erode": [surface, 15]}).astype(np.uint8)
                if "paint_channel" in e:
                    mask = rules({"erode": [surface, 18]}).astype(np.uint8)
                    tone = small[..., "bgr".index(e["paint_channel"])].astype(np.float32)
                    pixels = tone[mask.astype(bool)][::8]
                    if len(pixels) >= 10:
                        lo, hi = np.percentile(pixels, [10,90])
                        tone = np.clip(30 + 200*(tone-lo)/max(3.,hi-lo), 0, 255)
                    self.paint[name] = np.where(rules(surface),tone,128).astype(np.uint8), mask
            elif "highlight" in e:
                black, gain = e["highlight"]
                signal = np.clip(gain*(rules.minimum.astype(np.float32)-black), 0, 255).astype(np.uint8)
            self.inputs[name] = signal, valid


class AnchorCheck:
    def __init__(self, frame, masks, supports, specs):
        self.frame, self.specs = frame, specs
        self.masks = {k: v.astype(np.uint8) for k,v in masks.items()}
        self.supports = {k: v.astype(np.uint8) for k,v in supports.items()}

    def scores(self, name, row, centre, target):
        matrix = full_matrix(row, centre)
        size = target.gray.shape[::-1]
        current, original = target.signals[name], self.frame.signals[name]
        warped = cv2.warpAffine(original, matrix, size)
        def footprint(mask):
            return cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST)
        foot = footprint(self.masks[name])
        inner = cv2.erode(foot, np.ones((7,7), np.uint8))
        minimum = self.specs[name].get("min_pixels", 160)
        if name in target.interiors:
            inner &= target.interiors[name]
        audit = footprint_cc(warped, current, inner, minimum)
        if name in target.interiors:
            return audit, audit
        if "support" in self.specs[name]:
            foot = footprint(self.supports[name])
        return footprint_cc(warped, current, foot, minimum), audit

    def refine_in_frame(self, name, row, centre, target):
        # Work on observed-frame pixel centres, matching the direction of the
        # final warp. This matters for subpixel motion on sharp metal edges.
        mat = full_matrix(row,centre)
        mask = cv2.warpAffine(self.masks[name],mat,target.gray.shape[::-1],flags=cv2.INTER_NEAREST)
        mask = cv2.erode(mask,np.ones((7,7),np.uint8))
        if name in target.interiors:
            mask &= target.interiors[name]
        if cv2.countNonZero(mask) < self.specs[name].get("min_pixels", 160):
            return None
        tpl = Template(target.signals[name],mask,corners=False)
        inv,_ = refine(tpl,self.frame.signals[name],self.masks[name],
                       cv2.invertAffineTransform(mat),tpl.values)
        fine = cv2.invertAffineTransform(inv)
        # Subpixel polish only. Leave large motions to feature registration.
        bounds = np.float32([centre,[0,0],target.gray.shape[::-1]])
        if np.linalg.norm(mapped(fine,bounds)-mapped(mat,bounds),axis=1).max() > 6:
            return None
        fine[:,2] /= STEP
        return pose_row(fine,centre,"anchor-footprint")

    def polish_translation(self, name, row, centre, target, direct, audit):
        # Subpixel interpolation of narrow grey features can leave the
        # gradient estimate stationary. Search the original grayscale NCC
        # within one pixel of the independently estimated position.
        for step in (.5,.25):
            start = row
            for dx,dy in ((-step,0),(step,0),(0,-step),(0,step)):
                trial = dict(start,x=start["x"]+dx,y=start["y"]+dy)
                score,inside = self.scores(name,trial,centre,target)
                if score is not None and score > direct:
                    trial.update(method="anchor-subpixel",seed=start.get("seed", start["method"]))
                    row,direct,audit = trial,score,inside
        return row,direct,audit


class PaintCheck:
    """Corroborate a high-pass proposal using colour variation inside its surface."""
    def __init__(self, image, mask):
        self.tpl = Template(image,mask)
        self.comparable = None
        self.last = IDENTITY.copy()
        self.local = None

    def corroborate(self, context, image, valid, centre, previous):
        if self.comparable is False:
            return context
        context_cc = evaluate(self.tpl,image,valid,context)
        if self.comparable is None:
            self.comparable = context_cc >= .85
            if not self.comparable:
                return context
        seeds = [context, self.last]
        match = flow_fit(self.tpl,image,valid,self.last)
        if match:
            seeds.append(match[0])
        if self.local is not None:
            match = flow_fit(self.local,image,valid,IDENTITY)
            if match:
                seeds.append(compose(match[0], self.last))
        seed = max(seeds,key=lambda m:evaluate(self.tpl,image,valid,m))
        paint,cc = refine(self.tpl,image,valid,seed,self.tpl.values)
        if not local_pose(paint,previous,centre):
            # Reject a different-size instance even if its paint fits exactly.
            self.last = context
            self.local = None
            return context if context_cc >= .45 else None
        if cc >= .90:
            self.last = paint
            self.local = Template(image,valid)
            # Disagreement beyond a complete LK patch at the reported centre
            # is evidence for independent layer motion. Verify the paint pose
            # against the original full-resolution high-pass before emitting it.
            # An almost exact reconstruction of the two paint tones also
            # resolves smaller disagreements within a flow patch.
            if cc >= .99 or np.linalg.norm(mapped(paint,centre)-mapped(context,centre)) > 21:
                return paint
        return context if context_cc >= .45 else None


PREDICT_SPACING = 6  # max frame spacing between history exposures and to the target frame


class Element:
    def __init__(self, name, centre, template, spec):
        self.name, self.centre, self.tpl = name, centre, template
        self.last = IDENTITY.copy()
        self.link = None
        self.base = None
        self.spec = spec
        self.local_search = spec["signal"] == "highpass"
        # Distinct accepted exposures in the current walk direction: (frame, log_scale, rot, x, y).
        # walk() builds fresh Elements per direction, so history never crosses the anchor.
        self.history = []
        self.target_frame = None

    def gate(self):
        absolute = self.spec["absolute_cc"]
        return absolute if self.base is None else min(absolute, .8*self.base)

    def predicted(self):
        """Constant-velocity pose for target_frame from the last two accepted exposures, or None.

        Only a starting guess: callers must still pass every full-resolution acceptance check."""
        f = self.target_frame
        if f is None or len(self.history) < 2:
            return None
        (f1, s1, r1, x1, y1), (f2, s2, r2, x2, y2) = self.history[-2:]
        step, ahead = f2 - f1, f - f2
        if step == 0 or ahead == 0 or step * ahead < 0:
            return None
        if abs(step) > PREDICT_SPACING or abs(ahead) > PREDICT_SPACING:
            return None
        k = ahead / step
        row = dict(scale=math.exp(s2 + k*(s2-s1)), rot=r2 + k*(r2-r1),
                   x=x2 + k*(x2-x1), y=y2 + k*(y2-y1))
        mat = full_matrix(row, self.centre)
        mat[:, 2] /= STEP
        return mat

    def differs_from_last(self, mat, tolerance=.75):
        """True when mat moves a 200 px neighbourhood of the centre by more than tolerance full-res px."""
        c = self.centre/STEP
        probe = np.float32([c, c+[50, 0], c+[0, 50]])
        return float(np.linalg.norm(mapped(mat, probe)-mapped(self.last, probe), axis=1).max())*STEP > tolerance

    def propose(self, data, anchor_features, current_features):
        name, tpl = self.name, self.tpl
        target, valid = data.inputs[name]
        candidates = []

        def add(mat, method, n=0, via=None):
            scale = math.hypot(*mat[:,0])
            if not .3 < scale < 3.:
                return
            if self.local_search:
                # Local basin only. An isolated glyph at another size cannot
                # reinitialize the entire lettering across a cut or occlusion.
                if not local_pose(mat,self.last,self.centre/STEP):
                    return
            cc = (evaluate(tpl,data.raw[name],valid,mat,self.signal_values)
                  if self.local_search else evaluate(tpl,target,valid,mat))
            candidates.append((cc, mat, method, n, via))

        add(self.last, "anchor-ncc")
        if self.local_search:
            add(IDENTITY, "anchor-ncc")
            centre = tuple(self.centre/STEP)
            for ratio in (.96,1.04):
                add(compose(self.last,cv2.getRotationMatrix2D(centre,0,ratio)), "anchor-ncc")
        flow = flow_fit(tpl,target,valid,self.last)
        if flow:
            add(flow[0],"anchor-lk",flow[1])
        prediction = self.predicted()
        if prediction is not None and self.differs_from_last(prediction):
            # Velocity extrapolation only seeds the search. add() keeps the local basin
            # limit for high-pass elements and measurement() applies the same gates.
            add(prediction, "anchor-predict")
            flow = flow_fit(tpl,target,valid,prediction)
            if flow:
                add(flow[0],"anchor-predict-lk",flow[1])
        if not candidates:
            return None
        if not self.local_search and max(c[0] for c in candidates) < .96:
            sift = sift_fit(anchor_features,current_features(),tpl,valid)
            if sift:
                add(sift[0],"anchor-sift",sift[1])
        if self.link is not None and max(c[0] for c in candidates) < .94:
            local, previous_frame = self.link
            match = flow_fit(local,target,valid,IDENTITY)
            if match:
                add(compose(match[0],self.last),"chain-init",match[1],previous_frame)
        _, seed, method, n, via = max(candidates,key=lambda c:c[0])
        values = tpl.values
        if self.local_search:
            target = data.raw[name]
            values = self.signal_values
        elif method != "anchor-ncc":
            obs = observations(tpl,target,valid,seed)
            if obs is not None:
                _,ok,pixels = obs
                cc = correlation(values[ok],pixels[ok])
                if .15 < cc < .94:
                    quality,key = max((correlation(v[ok],pixels[ok]),k)
                                      for k,v in tpl.directional().items())
                    if quality > cc+.025:
                        seed,_ = refine(tpl,target,valid,seed,tpl.directional()[key])
                        method += "+blur-init"
        mat, _ = refine(tpl,target,valid,seed,values)
        if self.local_search and not local_pose(mat,self.last,self.centre/STEP):
            return None
        row = pose_row(mat,self.centre,method)
        row["n"] = n
        if via is not None:
            row["via"] = via
        return row

    def remember(self, row, data, f):
        self.last = full_matrix(row,self.centre)
        self.last[:,2] /= STEP
        if row.get("method") != "hold":
            # Repeated exposures carry no new motion; keep only distinct ones.
            rot = row["rot"]
            if self.history:
                prev = self.history[-1][2]
                rot = prev + (rot-prev+180) % 360 - 180
            self.history = (self.history + [(f, math.log(row["scale"]), rot, row["x"], row["y"])])[-3:]
        target, valid = data.inputs[self.name]
        mask = cv2.warpAffine(self.tpl.mask,self.last,target.shape[::-1],flags=cv2.INTER_NEAREST) & valid
        self.link = (Template(target,mask),f) if cv2.countNonZero(mask) >= 160 else None


def measurement(element, frame, check, paint, previous, last_exposure, anchor_features, current_features, first):
    """Score the proposed pose on observed-frame pixels before updating any local link."""
    name, spec = element.name, element.spec
    if frame.fractions.get(name, 1.) <= spec.get("min_surface_fraction", 0):
        return None
    if previous:
        estimate = dict(previous,method="hold",via=last_exposure)
    else:
        estimate = element.propose(frame,anchor_features,current_features)
    if estimate is None:
        return None
    if paint is not None and not previous:
        context = full_matrix(estimate,element.centre)
        context[:,2] /= STEP
        corroborated = paint.corroborate(context,*frame.paint[name],element.centre/STEP,element.last)
        if corroborated is None:
            return None
        if corroborated is not context:
            estimate = dict(pose_row(corroborated,element.centre,"anchor-paint"), seed=estimate["method"])
    direct,audit = check.scores(name,estimate,element.centre,frame)
    # When occluder-masked fitting fails on the original footprint,
    # try optimizing the unmasked, sharp anchor directly. Keep the
    # result only if the full-resolution direct measurement improves.
    if not element.local_search and not previous and (direct is None or direct < element.gate()):
        seed = full_matrix(estimate,element.centre)
        seed[:,2] /= STEP
        tpl = element.gray_tpl
        mat,_ = refine(tpl,frame.small_gray,frame.inside,seed,tpl.values)
        candidate = pose_row(mat,element.centre,"anchor-gray")
        score,inner = check.scores(name,candidate,element.centre,frame)
        if score is not None and (direct is None or score > direct):
            candidate["seed"] = estimate.get("seed", estimate["method"])
            estimate,direct,audit = candidate,score,inner
    if spec.get("refine_footprint", element.local_search) and not previous and estimate["method"] != "anchor-paint":
        candidate = check.refine_in_frame(name,estimate,element.centre,frame)
        if candidate is not None:
            score,inner = check.scores(name,candidate,element.centre,frame)
            if (score is not None and score >= element.gate() and inner is not None
                    and (audit is None or inner > audit)):
                candidate["seed"] = estimate.get("seed", estimate["method"])
                estimate,direct,audit = candidate,score,inner
    if direct is None or direct <= 0:
        return None
    if spec.get("polish_translation", False) and not previous and direct >= element.gate():
        estimate,direct,audit = check.polish_translation(name,estimate,element.centre,frame,direct,audit)
    if element.local_search:
        mat = full_matrix(estimate, element.centre)
        mat[:, 2] /= STEP
        if not local_pose(mat, element.last, element.centre / STEP):
            return None
    if first:
        element.base = direct
    if direct < element.gate():
        return None
    minimum = spec["audit_min"]
    if minimum is not None and (audit is None or audit < minimum):
        return None
    estimate.setdefault("seed", previous["method"] if previous else estimate["method"])
    estimate.update(cc=direct, audit_cc=audit)
    return estimate


def walk(order, read, anchor, masks, supports, specs, definitions):
    check = AnchorCheck(anchor, masks, supports, specs)
    elements, paints = {}, {}
    for name, spec in specs.items():
        centre = np.array(np.nonzero(masks[name])[::-1]).mean(axis=1)
        image, valid = anchor.inputs[name]
        support = supports[name][::STEP,::STEP]
        mask = support & valid.astype(bool)
        if mask.sum() < 160:
            raise ValueError(f"Element {name!r} has only {mask.sum()} usable proposal pixels; enlarge its mask or support (160 required)")
        tpl = Template(image, mask)
        element = Element(name, centre, tpl, spec)
        if element.local_search:
            element.signal_values = sample(anchor.raw[name], tpl.xy)
            if name in anchor.paint and cv2.countNonZero(anchor.paint[name][1]) >= 160:
                paints[name] = PaintCheck(*anchor.paint[name])
        else:
            element.gray_tpl = Template(anchor.small_gray, support)
        elements[name] = element
    anchor_features = features(anchor.small_gray)
    out = {}
    last_image = last_exposure = None
    for index, f in enumerate(order):
        im = read(f)
        if im.shape[:2] != anchor.gray.shape:
            raise ValueError(f"Frame {f} active picture {im.shape[:2]} differs from anchor {anchor.gray.shape}")
        data = Frame(im, specs, definitions)
        current_features = cached_features(data.small_gray)
        hold = last_image is not None and cv2.norm(im,last_image,cv2.NORM_INF) <= 1
        row = dict.fromkeys(specs)
        for name,element in elements.items():
            element.target_frame = f
            previous = out[last_exposure][name] if hold else None
            row[name] = measurement(element, data, check, paints.get(name), previous, last_exposure,
                                    anchor_features, current_features, index == 0)
            if row[name] is not None:
                element.remember(row[name], data, f)
        out[f] = row
        if not hold:
            last_image, last_exposure = im, f
    return out, {name: {"base_cc": e.base, "gate": e.gate()} for name,e in elements.items()}
