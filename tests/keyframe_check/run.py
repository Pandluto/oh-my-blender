"""blender2dkits.keyframe_check tests: real Blender F-Curve continuity audit, .blend subprocess, and hard-gate exit.

Run:  python tools/run.py tests/keyframe_check/run.py
"""
from __future__ import annotations

import os
import tempfile
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
LAB = Path(os.environ.get('BL_LAB_ROOT', REPO.parent))
sys.path.insert(0, str(LAB))
if REPO.name != 'blender2dkits':
    _spec = spec_from_file_location('blender2dkits', REPO / '__init__.py')
    _pkg = module_from_spec(_spec)
    sys.modules['blender2dkits'] = _pkg
    _spec.loader.exec_module(_pkg)

import bpy
from blender2dkits import anim, check, core, keyframe_check, curves, motionfx, readback
from blender2dkits.tools.run import find_blender, python_exe

HERE = Path(__file__).resolve().parent
_sandbox = tempfile.TemporaryDirectory(prefix='omb-keyframes-')
OUT = Path(_sandbox.name)

T = check.Report('keyframe_check tests', json=OUT / 'tests.json')


# ------------------------------------------------------------------------------------------------ 1. positive scene (PASS)
sc_ok = core.new_scene('audit_ok', 1, 160, width=1920, height=1080, fps=60)
core.color_layer('BG', (0, 0, 1920, 1080), '#101418', z=0)

# 1a. Single-segment cinema curve on .xform pivot
card_cin = core.color_layer('CardCinema', (100, 200, 120, 80), '#36c5f0', z=1)
anim.key_position(card_cin, 200.0, 240.0, 1, anchor=(160.0, 240.0), curve='cinema')
anim.key_position(card_cin, 900.0, 240.0, 61, anchor=(160.0, 240.0), curve='linear')

# 1b. Single-segment ease-out-expo landing to rest (v=0 stationary end)
card_expo = core.color_layer('CardExpoStop', (100, 400, 120, 80), '#ffcc00', z=2)
anim.key_position(card_expo, 200.0, 440.0, 1, anchor=(160.0, 440.0), curve='ease-out-expo')
anim.key_position(card_expo, 800.0, 440.0, 25, anchor=(160.0, 440.0), curve='linear')
anim.key_position(card_expo, 800.0, 440.0, 60, anchor=(160.0, 440.0), curve='linear')

# 1c. anim.in_hold_out (both gentle drift and stationary hold)
card_ioh = core.color_layer('CardIOH', (100, 600, 120, 80), '#ff6699', z=3)
anim.in_hold_out(card_ioh.obj, 'location', (1, 20, 140, 158),
                 ((-4.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (6.0, 0.0, 0.0)))
card_hold0 = core.color_layer('CardHoldZero', (100, 720, 120, 80), '#99ff66', z=3.5)
anim.in_hold_out(card_hold0.obj, 'location', (1, 20, 140, 158),
                 ((-4.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (5.0, 0.0, 0.0)))

# 1d. Deliberate >=8-frame pause followed by fast resume (PASS)
card_hold8 = core.color_layer('CardHoldEight', (100, 820, 80, 60), '#66ccff', z=3.7)
anim.key_position(card_hold8, 100.0, 840.0, 1, anchor=(140.0, 840.0), curve='ease-out-cubic')
anim.key_position(card_hold8, 400.0, 840.0, 15, anchor=(140.0, 840.0), curve='linear')
anim.key_position(card_hold8, 400.0, 840.0, 24, anchor=(140.0, 840.0), curve='ease-out-cubic')
anim.key_position(card_hold8, 700.0, 840.0, 39, anchor=(140.0, 840.0), curve='linear')

# 1e. Ultra-slow drift (< 0.5 px/frame absolute speed floor) and ultra-slow 0.26 px/f cruise drift after settle
card_slow = core.color_layer('CardSlowDrift', (100, 880, 60, 40), '#cc99ff', z=3.8)
for f, x in ((1, 100.0), (31, 104.0), (61, 108.0), (91, 112.0)):
    anim.key_position(card_slow, x, 900.0, f, anchor=(130.0, 900.0), curve='ease-out-cubic' if f != 31 else 'linear')
card_slow_cruise = core.color_layer('CardSlowCruise', (100, 940, 60, 40), '#bb88ee', z=3.9)
anim.key_position(card_slow_cruise, 100.0, 960.0, 1, anchor=(130.0, 960.0), curve='ease-out-cubic')
anim.key_position(card_slow_cruise, 300.0, 960.0, 20, anchor=(130.0, 960.0), curve='linear')
anim.key_position(card_slow_cruise, 313.0, 960.0, 70, anchor=(130.0, 960.0), curve='linear')

# 1f. Strict C2 ramp into LINEAR cruise
r_c2 = curves.ramp([(22, 86, (0.08, 0.92, 0.28, 0.941)), (45, 14, 'linear')])
keys_x, per_x = r_c2.keys(1, 68, 1200.0, 700.0)
card_c2 = core.color_layer('CardC2Ramp', (1200, 100, 80, 80), '#00e5ff', z=4)
for (fr, vx), cv in zip(keys_x, [*per_x, 'linear']):
    anim.key_position(card_c2, float(vx), 140.0, int(round(fr)), anchor=(1240.0, 140.0), curve=cv)

# 1g. Wiggle (NOISE) and posterize_time (STEPPED) modifiers do not trigger false kinks
card_mod = core.color_layer('CardModifiers', (400, 800, 80, 80), '#ffffff', z=4.5)
anim.key_position(card_mod, 400.0, 840.0, 1, anchor=(440.0, 840.0), curve='ease-out-expo')
anim.key_position(card_mod, 800.0, 840.0, 25, anchor=(440.0, 840.0), curve='linear')
motionfx.posterize_time(card_mod, 12, prop='rig.position')
card_wig = core.color_layer('CardWiggle', (500, 800, 80, 80), '#aaaaaa', z=4.6)
anim.wiggle(card_wig, 'position', (12, 6), 3, (1, 60))

# 1h. Visibility cut (core.show) with position jump while hidden + step hard cut + always-hidden layer skipped on whole-scene scan
card_vis = core.color_layer('CardVisCut', (100, 50, 60, 40), '#44dd88', z=5)
anim.key_position(card_vis, 100.0, 70.0, 1, anchor=(130.0, 70.0), curve='ease-out-cubic')
anim.key_position(card_vis, 400.0, 70.0, 20, anchor=(130.0, 70.0), curve='step')
anim.key_position(card_vis, 1200.0, 70.0, 30, anchor=(130.0, 70.0), curve='ease-out-cubic')
anim.key_position(card_vis, 1500.0, 70.0, 50, anchor=(130.0, 70.0), curve='linear')
core.show(card_vis, [(1, 20), (30, 50)], sc_ok)

card_step = core.color_layer('CardStepCut', (100, 900, 60, 40), '#dd8844', z=6)
anim.key_position(card_step, 100.0, 920.0, 1, anchor=(130.0, 920.0), curve='ease-out-cubic')
anim.key_position(card_step, 500.0, 920.0, 20, anchor=(130.0, 920.0), curve='step')
anim.key_position(card_step, 900.0, 920.0, 40, anchor=(130.0, 920.0), curve='ease-out-cubic')
anim.key_position(card_step, 1300.0, 920.0, 60, anchor=(130.0, 920.0), curve='linear')

hidden_global = core.color_layer('AlwaysHiddenGlobal', (0, 0, 40, 40), '#222222', z=7)
anim.key_position(hidden_global, 0.0, 20.0, 1, anchor=(20.0, 20.0), curve='ease-out-cubic')
anim.key_position(hidden_global, 100.0, 20.0, 10, anchor=(20.0, 20.0), curve='ease-out-cubic')
anim.key_position(hidden_global, 300.0, 20.0, 20, anchor=(20.0, 20.0), curve='linear')
hidden_global.obj.hide_render = True

# 1i. Camera data.lens clean animation
cam_ok_data = bpy.data.cameras.new('CleanCamData')
cam_ok = bpy.data.objects.new('CleanCam', cam_ok_data)
sc_ok.collection.objects.link(cam_ok)
anim.ease(cam_ok_data, 'lens', [(1, 35.0), (45, 70.0)], curve='cinema')

# 1j. Strobe overlay with constant per-frame key_scale loop (4 visible frames) emits warning only, never blocks PASS
strobe_ok = core.color_layer('StrobeScaleLoop', (200, 200, 120, 40), '#ffdd88', z=8)
for f in (10, 11, 12, 13):
    anim.key_scale(strobe_ok, 0.85, 0.85, f, anchor=(260.0, 220.0), curve='linear')
core.visible(strobe_ok, 10, 13, scene=sc_ok)

res_ok = keyframe_check.audit_scene(
    sc_ok,
    channels=('location', 'scale', 'rotation_euler', 'lens'),
    require_animated=[('CardCinema', 'location'), ('CardC2Ramp', 'location'), ('CleanCam', 'lens')],
)
T.expect('positive scene passes keyframe_check with 0 failures (incl. hold>=8, slow drift, Camera.lens, strobe constant keys)',
         res_ok.ok and len(res_ok['failures']) == 0 and len(res_ok['audited_channels']) >= 12
         and 'AlwaysHiddenGlobal' in res_ok['skipped_hidden_objects']
         and any(w['kind'] == 'dead_keys' and w['object'] == 'StrobeScaleLoop.xform' for w in res_ok['warnings']),
         got=(res_ok['failures'], res_ok['warnings']), detail=str(res_ok))
T.expect('audited_channels includes .xform pivot objects and Camera data source',
         'CardCinema.xform' in res_ok['audited_objects']
         and any(ch['object'] == 'CardC2Ramp.xform' and ch['data_path'] == 'location' and ch['status'] == 'PASS'
                 for ch in res_ok['audited_channels'])
         and any(ch['object'] == 'CleanCam' and ch['data_path'] == 'lens' and ch['source'] == 'data'
                 for ch in res_ok['audited_channels']))

good_blend = OUT / 'ok.blend'
core.save(good_blend)

res_typo = keyframe_check.audit_scene(sc_ok, objects=['CardCinema', 'CardCinem'])
T.expect('missing/typo object in objects= fails with missing_object',
         (not res_typo.ok) and len(res_typo['missing_objects']) == 1 and res_typo['missing_objects'][0]['object'] == 'CardCinem',
         got=res_typo['failures'])

res_exp_hidden = keyframe_check.audit_scene(sc_ok, objects=['AlwaysHiddenGlobal'])
T.expect('explicitly specified always-hidden object fails with never_visible',
         (not res_exp_hidden.ok) and any(f['kind'] == 'never_visible' and f['object'] == 'AlwaysHiddenGlobal' for f in res_exp_hidden['failures']),
         got=res_exp_hidden['failures'])

res_empty_ch = keyframe_check.audit_scene(sc_ok, channels=[])
res_empty_str_ch = keyframe_check.audit_scene(sc_ok, channels='')


# ------------------------------------------------------------------------------------------------ 2. negative cases (FAIL)
sc_bad = core.new_scene('audit_bad', 1, 80, width=1920, height=1080, fps=60)
arm = core.color_layer('ArmEarly', (800, 500, 200, 120), '#ff4444', z=1)
piv = (850.0, 520.0)
for f, ang in ((1, -20.0), (6, -18.0), (11, -12.0), (16, -6.0), (22, 0.0)):
    anim.key_rotation(arm, ang, f, anchor=piv, curve='ease-out-cubic' if f < 16 else ('ease-out-expo' if f == 16 else 'linear'))
for f, x, y in ((1, 1520.0, 1220.0), (6, 1340.0, 960.0), (11, 1260.0, 860.0), (16, 1015.0, 625.0), (21, 865.0, 525.0), (25, 850.0, 520.0)):
    anim.key_position(arm, x, y, f, anchor=piv, curve='ease-out-cubic' if f <= 16 else 'linear')
core.visible(arm, 1, 24, scene=sc_bad)

grp_body = core.color_layer('HeroBody', (1200, 400, 300, 500), '#44aaff', z=2)
grp = core.group('BodyGroup', [grp_body], z=2)
for f, sc_val in ((1, 1.90), (6, 1.78), (11, 1.64), (16, 1.425), (21, 1.15)):
    anim.key_scale(grp, sc_val, sc_val, f, anchor=(1410.0, 678.0), curve='ease-out-cubic' if f < 21 else 'linear')
core.visible(grp, 1, 68, scene=sc_bad)

# 2b. Deceleration stop into LINEAR cruise (cruise_join_dip), multi-LINEAR cruise join, + short 5-frame pause
cruise_bad = core.color_layer('CruiseDipLayer', (100, 100, 80, 80), '#ffaa00', z=3)
anim.key_position(cruise_bad, 100.0, 140.0, 1, anchor=(140.0, 140.0), curve='ease-out-cubic')
anim.key_position(cruise_bad, 500.0, 140.0, 20, anchor=(140.0, 140.0), curve='linear')
anim.key_position(cruise_bad, 900.0, 140.0, 60, anchor=(140.0, 140.0), curve='linear')

cruise_multi_lin = core.color_layer('MultiLinearLayer', (100, 220, 80, 80), '#ffcc44', z=3.2)
anim.key_position(cruise_multi_lin, 100.0, 260.0, 1, anchor=(140.0, 260.0), curve='ease-out-cubic')
anim.key_position(cruise_multi_lin, 200.0, 260.0, 10, anchor=(140.0, 260.0), curve='linear')
anim.key_position(cruise_multi_lin, 252.0, 260.0, 36, anchor=(140.0, 260.0), curve='linear')
anim.key_position(cruise_multi_lin, 320.0, 260.0, 40, anchor=(140.0, 260.0), curve='linear')

pause_short = core.color_layer('ShortPause5f', (100, 300, 80, 80), '#ff6600', z=3.5)
anim.key_position(pause_short, 100.0, 340.0, 1, anchor=(140.0, 340.0), curve='ease-out-cubic')
anim.key_position(pause_short, 400.0, 340.0, 15, anchor=(140.0, 340.0), curve='linear')
anim.key_position(pause_short, 400.0, 340.0, 20, anchor=(140.0, 340.0), curve='ease-out-cubic')
anim.key_position(pause_short, 700.0, 340.0, 35, anchor=(140.0, 340.0), curve='linear')

# 2c. Layer with location animation only (missing scale) + layer animated only while hidden + dead triple keys
title_only_pos = core.color_layer('TitleLayer', (800, 500, 200, 60), '#ffffff', z=4)
anim.key_position(title_only_pos, 870.0, 540.0, 1, anchor=(960.0, 540.0), curve='cinema')
anim.key_position(title_only_pos, 960.0, 540.0, 60, anchor=(960.0, 540.0), curve='linear')
core.visible(title_only_pos, 1, 68, scene=sc_bad)

hidden_anim = core.color_layer('HiddenAnim', (50, 50, 40, 40), '#8888ff', z=5)
anim.key_position(hidden_anim, 50.0, 70.0, 1, anchor=(70.0, 70.0), curve='linear')
anim.key_position(hidden_anim, 50.0, 70.0, 20, anchor=(70.0, 70.0), curve='ease-out-cubic')
anim.key_position(hidden_anim, 400.0, 70.0, 50, anchor=(70.0, 70.0), curve='linear')
core.visible(hidden_anim, 1, 20, scene=sc_bad)

dead_triple = core.color_layer('DeadTriple', (50, 200, 40, 40), '#88ff88', z=6)
for f in (1, 20, 40):
    anim.key_scale(dead_triple, 1.0, 1.0, f, anchor=(70.0, 220.0), curve='linear')

# 2d. Camera.lens and ShapeKey chained ease-out-cubic kinks
cam_bad_data = bpy.data.cameras.new('BadCamData')
cam_bad = bpy.data.objects.new('BadCam', cam_bad_data)
sc_bad.collection.objects.link(cam_bad)
anim.ease(cam_bad_data, 'lens', [(1, 24.0), (6, 32.0), (11, 40.0), (16, 52.0)], curve='ease-out-cubic')

sk_mesh = bpy.data.meshes.new('MorphMesh')
sk_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
sk_obj = bpy.data.objects.new('MorphLayer', sk_mesh)
sc_bad.collection.objects.link(sk_obj)
sk_obj.shape_key_add(name='Basis')
kb = sk_obj.shape_key_add(name='Open')
anim.ease(kb, 'value', [(1, 0.0), (6, 0.35), (11, 0.70), (16, 1.0)], curve='ease-out-cubic')

res_bad = keyframe_check.audit_scene(
    sc_bad,
    channels=('location', 'scale', 'rotation_euler', 'lens', 'shape_keys'),
    require_animated=[('TitleLayer', 'scale'), ('TitleLayer', 'location'), ('BadCam', 'lens')],
)
T.expect('negative scene fails keyframe_check', not res_bad.ok, got=res_bad['ok'], want=False, detail=str(res_bad))

arm_x_joins = [f['join_frame'] for f in res_bad['kinks']
               if f['object'] == 'ArmEarly.xform' and f['data_path'] == 'location' and f['array_index'] == 0]
T.expect('chained ease-out-cubic catches exact join frames [6, 11, 16] + cruise dip [21] on ArmEarly.xform.location[0]',
         arm_x_joins == [6.0, 11.0, 16.0, 21.0], got=arm_x_joins, want=[6.0, 11.0, 16.0, 21.0])

arm_rot_joins = [f['join_frame'] for f in res_bad['kinks']
                 if f['object'] == 'ArmEarly.xform' and f['data_path'] == 'rotation_euler' and f['array_index'] == 2]
T.expect('chained ease-out-cubic catches rotation kinks [6, 11, 16] on ArmEarly.xform',
         arm_rot_joins == [6.0, 11.0, 16.0], got=arm_rot_joins, want=[6.0, 11.0, 16.0])

grp_sc_joins = [f['join_frame'] for f in res_bad['kinks']
                if f['object'] == 'BodyGroup.xform' and f['data_path'] == 'scale' and f['array_index'] == 0]
T.expect('chained ease-out-cubic catches scale kinks [6, 11, 16] on BodyGroup.xform',
         grp_sc_joins == [6.0, 11.0, 16.0], got=grp_sc_joins, want=[6.0, 11.0, 16.0])

dip_hits = [f for f in res_bad['kinks'] if f['object'] == 'CruiseDipLayer.xform' and f['kind'] == 'cruise_join_dip']
multi_lin_hits = [f['join_frame'] for f in res_bad['kinks']
                  if f['object'] == 'MultiLinearLayer.xform' and f['kind'] == 'cruise_join_dip']
T.expect('ease-out into LINEAR cruise catches cruise_join_dip once and skips later LINEAR->LINEAR joins',
         len(dip_hits) == 1 and dip_hits[0]['join_frame'] == 20.0 and multi_lin_hits == [10.0],
         got=(dip_hits, multi_lin_hits))

pause5_hits = [f for f in res_bad['kinks'] if f['object'] == 'ShortPause5f.xform' and f['kind'] == 'chained_stop_reaccel']
T.expect('short 5-frame pause (<8) before same-direction reaccel fails as chained_stop_reaccel',
         len(pause5_hits) == 1, got=pause5_hits)

cam_hits = [f['join_frame'] for f in res_bad['kinks'] if f['object'] == 'BadCam' and f['data_path'] == 'lens']
sk_hits = [f['join_frame'] for f in res_bad['kinks'] if f['object'] == 'MorphLayer' and 'key_blocks' in f['data_path']]
T.expect('obj.data.lens and shape_keys chained ease-out kinks are detected',
         cam_hits == [6.0, 11.0] and sk_hits == [6.0, 11.0], got=(cam_hits, sk_hits))

T.expect('dead_keys and dead_in_visible default to non-blocking warnings (strict_dead_keys=True fails)',
         any(f['kind'] == 'dead_in_visible' and f['object'] == 'HiddenAnim.xform' for f in res_bad['dead_keys'])
         and any(f['kind'] == 'dead_keys' and f['object'] == 'DeadTriple.xform' for f in res_bad['dead_keys'])
         and any(f['kind'] == 'dead_keys' and f['object'] == 'DeadTriple.xform' for f in res_bad['warnings'])
         and not any(f['kind'] in ('dead_keys', 'dead_in_visible') for f in res_bad['failures']),
         got=(res_bad['dead_keys'], res_bad['warnings']))

T.expect('require_animated fails missing TitleLayer.scale and passes present TitleLayer.location + BadCam.lens',
         len(res_bad['missing_required']) == 1 and res_bad['missing_required'][0]['object'] == 'TitleLayer'
         and res_bad['missing_required'][0]['data_path'] == 'scale',
         got=res_bad['missing_required'])

# Default warns without failing on HiddenAnim / DeadTriple; strict_dead_keys=True fails; check_dead_keys=False suppresses warnings
res_dead_warn_only = keyframe_check.audit_scene(sc_bad, objects=['HiddenAnim', 'DeadTriple'])
res_dead_strict = keyframe_check.audit_scene(sc_bad, objects=['HiddenAnim', 'DeadTriple'], strict_dead_keys=True)
res_no_dead = keyframe_check.audit_scene(sc_bad, objects=['HiddenAnim', 'DeadTriple'], check_dead_keys=False)
T.expect('dead_keys non-blocking by default, fails with strict_dead_keys=True, suppressed with check_dead_keys=False',
         res_dead_warn_only.ok and len(res_dead_warn_only['warnings']) == 2
         and (not res_dead_strict.ok) and len(res_dead_strict['failures']) == 2
         and res_no_dead.ok and len(res_no_dead['warnings']) == 0 and len(res_no_dead['dead_keys']) == 0,
         got=(res_dead_warn_only.ok, len(res_dead_warn_only['warnings']), res_dead_strict.ok, res_no_dead['warnings']))

bad_blend = OUT / 'bad.blend'
core.save(bad_blend)

rep_gate = check.Report('audit_gate', json=OUT / 'gate_report.json', echo=False)
rep_gate.audit_scene(sc_bad, require_animated=[('TitleLayer', 'scale')])
try:
    rep_gate.exit()
    rep_code = 0
except SystemExit as e:
    rep_code = e.code


# ------------------------------------------------------------------------------------------------ 3. anti-bypass gates & Blender 5.x action_slot isolation
sc_empty = core.new_scene('audit_empty', 1, 30)
res_empty_sc = keyframe_check.audit_scene(sc_empty)
res_opt_out = keyframe_check.audit_scene(sc_empty, min_channels=0)
T.expect('0-channel audit fails by default (empty channels or empty scene) unless min_channels=0',
         (not res_empty_ch.ok) and res_empty_ch['failures'][0]['kind'] == 'insufficient_channels'
         and (not res_empty_str_ch.ok)
         and (not res_empty_sc.ok) and res_empty_sc['failures'][0]['kind'] == 'insufficient_channels'
         and res_opt_out.ok,
         got=(res_empty_ch.ok, res_empty_str_ch.ok, res_empty_sc.ok, res_opt_out.ok))

# Blender 5.x layered Action with two slots + one unbound action_slot=None object sharing the action
sc_slot = core.new_scene('audit_slots', 1, 30, width=1920, height=1080, fps=60)
obj_a = bpy.data.objects.new('SlotCleanA', None)
obj_b = bpy.data.objects.new('SlotBadB', None)
obj_c = bpy.data.objects.new('SlotUnboundC', None)
for o in (obj_a, obj_b, obj_c):
    sc_slot.collection.objects.link(o)
obj_a.location.x = 0.0
obj_a.keyframe_insert('location', index=0, frame=1)
obj_a.location.x = 1.0
obj_a.keyframe_insert('location', index=0, frame=20)
shared_act = obj_a.animation_data.action
for fc in readback._anim_fcurves(obj_a):
    for kp in fc.keyframe_points:
        kp.interpolation = 'LINEAR'
obj_b.animation_data_create()
obj_b.animation_data.action = shared_act
obj_b.animation_data.action_slot = shared_act.slots.new(id_type='OBJECT', name='SlotBadB')
anim.ease(obj_b, 'location', [(1, (0.0, 0.0, 0.0)), (6, (0.4, 0.0, 0.0)), (11, (0.8, 0.0, 0.0)), (16, (1.2, 0.0, 0.0))],
          curve='ease-out-cubic')
obj_c.animation_data_create()
obj_c.animation_data.action = shared_act
obj_c.animation_data.action_slot = None

fcs_a = list(readback._anim_fcurves(obj_a))
fcs_b = list(readback._anim_fcurves(obj_b))
fcs_c = list(readback._anim_fcurves(obj_c))
res_slot_a = keyframe_check.audit_scene(sc_slot, objects=['SlotCleanA'])
res_slot_b = keyframe_check.audit_scene(sc_slot, objects=['SlotBadB'])
res_slot_c = keyframe_check.audit_scene(sc_slot, objects=['SlotUnboundC'])
T.expect('layered Action slots are isolated and action_slot=None yields no cross-read curves',
         len(fcs_a) == 1 and len(fcs_b) == 3 and len(fcs_c) == 0
         and res_slot_a.ok and (not res_slot_b.ok)
         and (not res_slot_c.ok) and res_slot_c['failures'][0]['kind'] == 'insufficient_channels',
         got=(len(fcs_a), len(fcs_b), len(fcs_c), res_slot_a.ok, res_slot_b.ok, res_slot_c['failures']))


# ------------------------------------------------------------------------------------------------ 4. legacy action.fcurves compatibility
class _LegacyKP:
    def __init__(self, f, v, interp='BEZIER'):
        self.co = (float(f), float(v))
        self.interpolation = interp
        self.handle_left = (float(f) - 1.0, float(v))
        self.handle_right = (float(f) + 1.0, float(v))
        self.handle_left_type = 'AUTO'
        self.handle_right_type = 'AUTO'


class _LegacyFC:
    def __init__(self, path, idx, pts):
        self.data_path = path
        self.array_index = idx
        self.keyframe_points = pts
        self.modifiers = ()


_legacy_fc = _LegacyFC('location', 0, [_LegacyKP(1, 0.0), _LegacyKP(10, 1.0)])
_legacy_action = SimpleNamespace(layers=(), fcurves=[_legacy_fc])
_legacy_idb = SimpleNamespace(animation_data=SimpleNamespace(action=_legacy_action, action_slot=None))
T.expect('readback._anim_fcurves supports legacy action.fcurves fallback',
         list(readback._anim_fcurves(_legacy_idb)) == [_legacy_fc])


# ------------------------------------------------------------------------------------------------ 5. audit_blend + timeout + plain Python + Report exit
res_good_blend = keyframe_check.audit_blend(
    good_blend,
    channels=('location', 'scale', 'rotation_euler', 'lens'),
    require_animated=[('CardCinema', 'location'), ('CleanCam', 'lens')],
)
res_bad_blend = keyframe_check.audit_blend(
    bad_blend,
    channels=('location', 'scale', 'rotation_euler', 'lens', 'shape_keys'),
    require_animated=[('TitleLayer', 'scale'), ('BadCam', 'lens')],
)
T.expect('audit_blend matches audit_scene inside Blender (PASS / FAIL parity)',
         res_good_blend.ok and (not res_bad_blend.ok) and len(res_bad_blend['failures']) == len(res_bad['failures']),
         got=(res_good_blend.ok, res_bad_blend.ok, len(res_bad_blend['failures'])),
         want=(True, False, len(res_bad['failures'])))

try:
    keyframe_check.audit_blend(good_blend, timeout=0.001)
    timed_out = False
except TimeoutError as exc:
    timed_out = 'timed out' in str(exc)
T.expect('audit_blend raises TimeoutError when subprocess exceeds timeout', timed_out)

# Plain Python subprocess (bpy blocked / absent) calling audit_blend & CLI
py = python_exe()
blender = str(find_blender())
plain_code = (
    "import importlib.util, sys; "
    "sys.modules['bpy'] = None; "
    f"spec = importlib.util.spec_from_file_location('blender2dkits', {str(REPO / '__init__.py')!r}); "
    "pkg = importlib.util.module_from_spec(spec); sys.modules['blender2dkits'] = pkg; spec.loader.exec_module(pkg); "
    "from blender2dkits import keyframe_check; "
    f"g = keyframe_check.audit_blend({str(good_blend)!r}, blender_exe={blender!r}); "
    f"b = keyframe_check.audit_blend({str(bad_blend)!r}, blender_exe={blender!r}, require_animated=[('TitleLayer', 'scale')]); "
    "assert g.ok and (not b.ok) and any(f['kind'] == 'chained_stop_reaccel' for f in b['failures']), (g, b); "
    "print('PLAIN_OK', len(g['audited_channels']), len(b['failures']))"
)
pr_plain = subprocess.run([py, '-c', plain_code], capture_output=True, text=True, timeout=60)
T.expect('audit_blend runs cleanly in plain Python without bpy',
         pr_plain.returncode == 0 and 'PLAIN_OK' in pr_plain.stdout,
         got=(pr_plain.returncode, pr_plain.stdout.strip(), pr_plain.stderr[-400:]))

# CLI exit codes via subprocess (PASS -> 0, FAIL -> 1, empty channels -> 1, typo object -> 1)
cli_env = dict(os.environ, BLENDER=blender)
cli_site = OUT / 'cli_site'
cli_site.mkdir(exist_ok=True)
if REPO.name != 'blender2dkits':
    (cli_site / 'sitecustomize.py').write_text(
        f"import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('blender2dkits', {str(REPO / '__init__.py')!r})\n"
        f"pkg = importlib.util.module_from_spec(spec); sys.modules['blender2dkits'] = pkg; spec.loader.exec_module(pkg)\n",
        encoding='utf-8',
    )
    cli_env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(cli_site), cli_env.get('PYTHONPATH'))))
else:
    cli_env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(LAB), cli_env.get('PYTHONPATH'))))

pr_cli_ok = subprocess.run([py, '-m', 'blender2dkits.keyframe_check', str(good_blend)],
                           capture_output=True, text=True, env=cli_env, timeout=60)
pr_cli_strict_dead = subprocess.run([py, '-m', 'blender2dkits.keyframe_check', str(good_blend), '--strict-dead-keys'],
                                    capture_output=True, text=True, env=cli_env, timeout=60)
pr_cli_bad = subprocess.run([py, '-m', 'blender2dkits.keyframe_check', str(bad_blend), '--require', 'TitleLayer:scale'],
                            capture_output=True, text=True, env=cli_env, timeout=60)
pr_cli_empty_ch = subprocess.run([py, '-m', 'blender2dkits.keyframe_check', str(good_blend), '--channels', ''],
                                 capture_output=True, text=True, env=cli_env, timeout=60)
pr_cli_typo_obj = subprocess.run([py, '-m', 'blender2dkits.keyframe_check', str(good_blend), '--objects', 'CardCinem'],
                                 capture_output=True, text=True, env=cli_env, timeout=60)
T.expect('CLI exits 0 on PASS blend (even with strobe dead_keys warning) and 1 on FAIL / --strict-dead-keys / empty --channels / typo',
         pr_cli_ok.returncode == 0 and 'WARN [dead_keys]' in pr_cli_ok.stdout
         and pr_cli_strict_dead.returncode == 1 and 'FAIL [dead_keys]' in pr_cli_strict_dead.stdout
         and pr_cli_bad.returncode == 1 and 'chained_stop_reaccel' in pr_cli_bad.stdout
         and pr_cli_empty_ch.returncode == 1 and 'insufficient_channels' in pr_cli_empty_ch.stdout
         and pr_cli_typo_obj.returncode == 1 and 'missing_object' in pr_cli_typo_obj.stdout,
         got=(pr_cli_ok.returncode, pr_cli_strict_dead.returncode, pr_cli_bad.returncode,
              pr_cli_empty_ch.returncode, pr_cli_typo_obj.returncode),
         want=(0, 1, 1, 1, 1))

# check.Report integration & audit_report_exit
rep_blend_gate = check.Report('audit_blend_gate', json=OUT / 'blend_gate_report.json', echo=False)
rep_blend_gate.audit_blend(bad_blend, require_animated=[('TitleLayer', 'scale')])
try:
    rep_blend_gate.exit()
    rep_blend_code = 0
except SystemExit as e:
    rep_blend_code = e.code
try:
    keyframe_check.audit_report_exit(res_bad)
    exit_code_fn = 0
except SystemExit as e:
    exit_code_fn = e.code
T.expect('Report.audit_scene, Report.audit_blend and audit_report_exit exit 1 on FAIL',
         rep_code == 1 and rep_blend_code == 1 and exit_code_fn == 1,
         got=(rep_code, rep_blend_code, exit_code_fn), want=(1, 1, 1))

T.exit()
