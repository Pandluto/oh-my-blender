"""Fit two different lenses, reserving eight known points for validation."""
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from IPM.algorithms.ipm_scene import Camera, fit_views, reprojection_errors, summarize


def camera(x, yaw, fov):
    return Camera.from_yxz((960, 540), [x, 0, 0, yaw, 0, 0, fov])


if __name__ == "__main__":
    main = camera(0, 0, 49)
    known = [main, camera(.74, 3, 55), camera(-.71, -4, 43)]
    rng = np.random.default_rng(17)
    world = rng.uniform([-1.4, -.9, -9], [1.4, .9, -5], (40, 3))
    uv = np.stack([c.project(world)[0] for c in known], axis=1)
    start = [main, camera(.68, 2, 49), camera(-.67, -3, 49)]
    fit = fit_views(start, uv[:32], -world[:32, 2], depth_sigma=.15,
                    pose_sigma=(.4, .4, .4, 2, 2, 2, .2))
    for j in (1, 2):
        c = fit.cameras[j]
        error = summarize(reprojection_errors(c, world[32:], uv[32:, j]))
        print(f"camera {j}, FOV={c.fov:.2f} deg, held out={error.valid}, p90={error.p90:.3f} px")
