from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/industrial-slice').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
row = pack.SliceSpec('A1', 'scan_blue', 24, 36, 256, 84)
image = pack.compose_data_slices(image, [row])
print(image.shape, float(image.min()), float(image.max()))
