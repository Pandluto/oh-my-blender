from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/chromatic-studio').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
image = pack.draw_precision_1px_punct(image, crosshair_xy=(160, 90), arm=33, color=(1, 1, 1))
print(image.shape, float(image.min()), float(image.max()))
