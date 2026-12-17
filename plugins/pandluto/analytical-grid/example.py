from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/analytical-grid').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
pack.render_ortho_local_grid(image, (24, 18, 296, 162), cell=16, reveal=0.8)
print(image.shape, float(image.min()), float(image.max()))
