"""Similarity registration on a half-resolution pyramid. Only the caller's
full-resolution anchor checks decide whether a proposal is measurable.
"""
from functools import lru_cache
import math

import numpy as np

from ._cv import cv

cv2 = cv()
IDENTITY = np.eye(2, 3, dtype=np.float32)
STEP = 2

def compose(a, b):
    """Apply b, then a."""
    return (a @ np.vstack((b, [0, 0, 1]))).astype(np.float32)


def mapped(matrix, pts):
    return cv2.transform(pts.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def sample(im, pts, nearest=False):
    xy = pts.reshape(-1, 1, 2).astype(np.float32)
    return cv2.remap(im, xy, None, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR).ravel()


class Template:
    def __init__(self, image, mask, *, corners=True):
        self.image = image
        self.mask = mask.astype(np.uint8)
        self.points = (cv2.goodFeaturesToTrack(image, 420, 0.002, 5, mask=self.mask, blockSize=5)
                       if corners else None)
        if self.points is None:
            self.points = np.empty((0, 1, 2), np.float32)
        yy, xx = np.nonzero(mask)
        # Fixed, spatially uniform sample, including featureless interior.
        rng = np.random.default_rng(73)
        take = rng.choice(len(xx), min(6500, len(xx)), replace=False)
        self.xy = np.column_stack((xx[take], yy[take])).astype(np.float32)
        self.values = image[yy[take], xx[take]].astype(np.float32)
        self.variants = {}

    def directional(self):
        # Bank of centred line exposures, expressed in template coordinates.
        if not self.variants:
            for length in (5, 10, 15):
                for angle in (0, 45, 90, 135):
                    rad = np.deg2rad(angle)
                    d = np.rint((length / 2) * np.array([np.cos(rad), np.sin(rad)])).astype(int)
                    mid = length // 2 + 1
                    k = np.zeros((2*mid+1, 2*mid+1), np.uint8)
                    cv2.line(k, tuple(mid-d), tuple(mid+d), 255, 1, cv2.LINE_AA)
                    sm = cv2.filter2D(self.image, -1, k.astype(np.float32)/k.sum())
                    self.variants[(length, angle)] = sample(sm, self.xy)
        return self.variants


def flow_fit(tpl, target, valid, init):
    pts = tpl.points
    if len(pts) < 6:
        return None
    predicted = mapped(init, pts).reshape(-1, 1, 2)
    opts = dict(winSize=(21, 21), maxLevel=4, criteria=(3, 22, 0.025))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(tpl.image, target, pts, predicted,
                                           flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    back, bst, _ = cv2.calcOpticalFlowPyrLK(target, tpl.image, nxt, pts.copy(),
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    good = (st.ravel() & bst.ravel() & sample(valid, nxt, True)).astype(bool)
    good &= np.linalg.norm((pts-back).reshape(-1, 2), axis=1) < 1.8
    return fit(pts[good], nxt[good])


def fit(src, dst):
    if len(src) < 6:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.2,
                                                   maxIters=1500, confidence=0.995)
    if matrix is None:
        return None
    keep = inliers.ravel().astype(bool)
    points = src.reshape(-1, 2)[keep]
    if len(points) < 6 or np.linalg.eigvalsh(np.cov(points.T))[0] < 16:
        return None
    return matrix.astype(np.float32), int(keep.sum())


def features(image):
    kp, desc = cv2.SIFT_create(nfeatures=2400, contrastThreshold=.012).detectAndCompute(image, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), desc


def cached_features(image):
    @lru_cache(maxsize=1)
    def get():
        return features(image)
    return get


def sift_fit(base, curr, tpl, valid=None):
    pts, desc = base
    dst, other = curr
    if desc is None or other is None or len(other) < 2:
        return None
    mask = sample(tpl.mask, pts, True).astype(bool)
    if mask.sum() < 6:
        return None
    pairs = cv2.BFMatcher().knnMatch(desc[mask], other, k=2)
    matches = [a for a,b in pairs if a.distance < 0.8*b.distance]
    if len(matches) < 6:
        return None
    src, end = pts[mask][[m.queryIdx for m in matches]], dst[[m.trainIdx for m in matches]]
    keep = sample(valid, end, True).astype(bool) if valid is not None else slice(None)
    return fit(src[keep], end[keep])


def observations(tpl, target, valid, matrix):
    xy = mapped(matrix, tpl.xy)
    ok = sample(valid, xy, True).astype(bool)
    h, w = target.shape
    ok &= (xy[:,0] >= 1) & (xy[:,1] >= 1) & (xy[:,0] < w-2) & (xy[:,1] < h-2)
    if ok.sum() < max(160, len(ok)*0.08):
        return None
    return xy, ok, sample(target, xy).astype(np.float32)


def correlation(a, b):
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    denom = math.sqrt(float(a@a) * float(b@b))
    return float(a@b)/denom if denom > len(a)*1.5 else -1.


def evaluate(tpl, target, valid, mat, values=None):
    if not .3 < math.hypot(*mat[:,0]) < 3:
        return -1.
    obs = observations(tpl,target,valid,mat)
    if obs is None:
        return -1.
    _,ok,observed = obs
    return correlation((tpl.values if values is None else values)[ok], observed[ok])


def refine(tpl, target, valid, matrix, values):
    """Gauss-Newton maximization of masked normalized correlation, constrained
    to four similarity parameters. Evaluate the final warp on valid overlap."""
    current = matrix.copy()
    best = evaluate(tpl, target, valid, current, values)
    gx = cv2.Sobel(target, cv2.CV_32F, 1, 0, scale=1/8)
    gy = cv2.Sobel(target, cv2.CV_32F, 0, 1, scale=1/8)
    centre = tpl.xy.mean(axis=0)
    uv = (tpl.xy - centre) / 100
    for _ in range(12):
        obs = observations(tpl, target, valid, current)
        if obs is None:
            break
        xy, ok, img = obs
        u, v = uv[ok].T
        a, b = sample(gx, xy[ok]), sample(gy, xy[ok])
        val, im = values[ok].astype(np.float32), img[ok]
        val -= val.mean()
        im -= im.mean()
        residual = val * (np.linalg.norm(im) / max(1., np.linalg.norm(val))) - im
        jac = np.column_stack((a*u+b*v, -a*v+b*u, a, b))
        jac -= jac.mean(axis=0)
        # Project out the photometric gain direction in the normalized objective.
        jac -= np.outer(im, (im @ jac) / max(1., im @ im))
        try:
            delta = np.linalg.solve(jac.T@jac + np.eye(4)*0.01, jac.T@residual)
        except np.linalg.LinAlgError:
            break
        ds, dr, dx, dy = delta
        lin = np.array([[ds,-dr],[dr,ds]]) / 100
        step = np.column_stack((lin, [dx,dy] - lin@centre))
        proposal = (current + step).astype(np.float32)
        cc = evaluate(tpl, target, valid, proposal, values)
        if cc <= best + 1e-6:
            break
        current, best = proposal, cc
        if np.linalg.norm(delta) < 0.025:
            break
    return current, best

def highpass(gray, sigma):
    return gray - cv2.GaussianBlur(gray, (0, 0), sigma)


def full_matrix(row, centre):
    angle = math.radians(row["rot"])
    a, b = row["scale"] * np.array([math.cos(angle), math.sin(angle)])
    linear = np.array([[a, -b], [b, a]])
    delta = np.array([row["x"], row["y"]]) - linear @ centre
    return np.column_stack((linear, delta)).astype(np.float32)


def pose_row(matrix, centre, method):
    px, py = mapped(matrix,centre/STEP)[0]*STEP
    return dict(scale=math.hypot(*matrix[:,0]),
                rot=math.degrees(math.atan2(matrix[1,0],matrix[0,0])),
                x=float(px), y=float(py), method=method)


def footprint_cc(image, target, mask, minimum):
    if cv2.countNonZero(mask) < minimum:
        return None
    selected = mask.astype(bool)
    x, y = image[selected], target[selected]
    x -= x.mean()
    y -= y.mean()
    norm = math.sqrt(float((x*x).sum() * (y*y).sum()))
    return float((x*y).sum()/norm) if norm else None


def local_pose(mat, previous, centre):
    delta = compose(mat,cv2.invertAffineTransform(previous))
    scale = math.hypot(*delta[:,0])
    movement = mapped(mat,centre)-mapped(previous,centre)
    return (.80 < scale < 1.25 and abs(math.atan2(delta[1,0],delta[0,0])) < .25
            and np.linalg.norm(movement)*STEP <= 110)
