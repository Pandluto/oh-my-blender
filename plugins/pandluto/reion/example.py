from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/reion').module)
import bpy
from blender2dkits import core

if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
    raise RuntimeError('Run only in a fresh headless Blender process')
scene = core.new_scene('star_demo', 1, 30, 640, 360)
star = pack.acid_star_layer('star', (320, 180), size=72)
print(star.name)
