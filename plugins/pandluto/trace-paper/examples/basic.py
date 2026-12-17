# SPDX-License-Identifier: GPL-3.0-or-later
"""An optical study using six optional treatments. See README.md for the command."""
import os
from pathlib import Path
import sys

sys.path.insert(0, os.environ['BL_LAB_ROOT'])
from blender2dkits import core, fx, plugins

ID = 'pandluto/trace-paper'
WIDTH, HEIGHT = 512, 320


def artwork(effect):
    """Build a small print without external fonts, images or caches."""
    scene = core.new_scene('Print', 1, 3, WIDTH, HEIGHT)
    navy, cream, red, cyan = '#142d41', '#f1e6cc', '#ee5b3d', '#72c9be'
    card = effect in ('ink_extract', 'paper_edge')
    ink = effect == 'ink_bleed'
    background = cream if ink else navy
    core.color_layer('Desk', (0, 0, WIDTH, HEIGHT), background, z=0)
    paper = (66, 36, 380, 248) if card else (0, 0, WIDTH, HEIGHT)
    parts = [] if ink else [core.color_layer('Stock', paper, cream if card else navy)]
    line = navy if card or ink else cream
    parts.append(core.ring_layer('Sun', 288, 143, 47, 94, red, z=2))
    for i, radius in enumerate((67, 82, 97, 112)):
        parts.append(core.ring_layer(f'Orbit {i}', 213, 162, radius, 2, line, z=3))
    parts.append(core.line_layer('Axis', (84, 250), (420, 66), 4, line, z=4))
    parts.append(core.ring_layer('Moon', 172, 202, 19, 38, cyan if not ink else navy, z=5))
    parts.append(core.ring_layer('Satellite', 355, 102, 7, 14, line, z=5))
    for i in range(7):
        parts.append(core.line_layer(f'Rule {i}', (302, 206 + 7*i), (405, 206 + 7*i), 2, line, z=6))
    return scene, core.group('Print', parts, z=1)


def apply_print(group, effect, make):
    options = {
        'trace_paper': dict(box=(100, 38, 312, 244), angle=-7, corner_radius=6,
                            fiber_strength=.3, paper_color='#f5e9cc', scale=1),
        'ink_bleed': dict(bleed_radius=5, bleed_spread=1.2, bleed_opacity=.72, wicking=1.8, scale=1),
        'ink_extract': dict(mode='threshold', level=.6, ink_color='#90e0cf', scale=1),
        'paper_edge': dict(roughness=12, rim_strength=.65, shadow_opacity=.8, shadow_blur=6),
        'homogenize': dict(variant='high_contrast', grain_intensity=.9, vignette=.45),
        'sheet_clip': dict(box=(96, 42, 320, 236), angle=8, corner_radius=24, edge_roughness=4,
                           flip_x=True, scale=1),
    }
    handle = fx.add(group, make(effect, **options[effect]))[-1]
    if effect == 'trace_paper':
        handle.key('diffusion', 0, 1).key('diffusion', 7, 2)
        handle.key('paper_opacity', .14, 1).key('paper_opacity', .55, 3)
    return handle


def make_effect(effect, **params):
    return fx.make(f'{ID}#{effect}', **params)


if __name__ == '__main__':
    plugins.activate(ID)
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    name = args[0] if args else 'trace_paper'
    sc, target = artwork(name)
    apply_print(target, name, make_effect)
    out = Path(os.environ.get('B2D_RUN_DIR', 'out')) / name
    core.render(sc, [1, 2, 3] if name == 'trace_paper' else [1], out)
    core.save(out / 'print.blend')
