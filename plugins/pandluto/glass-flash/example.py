"""Minimal A/B transition in a fresh headless scene, no rendering."""
import bpy
from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)
from blender2dkits import core, plugins

if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
    raise RuntimeError("Use a fresh background Blender process")
pack = import_module(plugins.load("pandluto/glass-flash").module)
scene = core.new_scene("flash_cut", 1, 40, 640, 360, fps=30)
a = core.color_layer("outgoing", (0, 0, 640, 360), "#2B607A", z=1)
b = core.color_layer("incoming", (0, 0, 640, 360), "#DD7133", z=2)
cut = pack.ionization_transition(a, b, frame=10, duration=15, cut_at=0.45)
assert (cut["cut_frame"], cut["end_frame"]) == (17, 25)
