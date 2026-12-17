from importlib import import_module

from blender2dkits import plugins

pack = import_module(plugins.load('pandluto/editorial-motion').module)
print(pack.resolve_ink('orange', {'orange': '#FD7432'}))
