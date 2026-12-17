from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/inspection-boxes').module)
import numpy as np

image = np.full((180, 320, 3), 0.16, dtype=np.float32)
box = pack.BoxSpec(1, 'scan', 80, 32, 160, 116)
image = pack.compose_inspection_boxes(image, [box], grain_strength=0)
print(image.shape, float(image.min()), float(image.max()))
