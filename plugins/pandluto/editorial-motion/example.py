from importlib import import_module
import os
import sys

if root := os.environ.get("BL_LAB_ROOT"):
    sys.path.insert(0, root)

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/editorial-motion').module)
print(pack.resolve_ink('orange', {'orange': '#FD7432'}))
