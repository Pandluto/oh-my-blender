# SPDX-License-Identifier: GPL-3.0-or-later
"""A two-shot glass refraction and flash cut. Also exposed by the original REION kit."""
from blender2dkits import core, fx

PLUGIN = {"id": "glass_flash", "version": "1.0.0", "min_toolkit": "0.1.0",
          "doc": "Glass refraction and a two-shot flash cut."}


def ionization_transition(scene_a, scene_b, frame, *, duration=15, cut_at=0.45,
                          peak_intensity=1.40, chroma_shift=13.5, glass_translucent=0.78,
                          incoming_glass=None, relief=1.25, wobble=4.5, scan_shear=5.5,
                          smear=0.62, ghost_mix=0.35, invert_peak=True, seed=7,
                          evolution_step=180.0, clip_visibility=True, curve_in='ease-in', curve_out='ease-out'):
    """Translucent-glass + flash-cut transition between ``scene_a`` and ``scene_b``.

    Spends the majority of ``duration`` (default 15 frames, +50% over 10) in smooth translucent
    ``fx.photomosh`` refraction & wide rainbow dispersion across outgoing and incoming shots, while
    constraining the ``fx.ionization`` ``flash_invert`` peak strictly to 1-2 cut-boundary frames.
    ``curve_in`` eases the outgoing shot's build-up, ``curve_out`` the incoming shot's decay.
    """
    import bpy
    sc = bpy.context.scene
    f0 = int(frame)
    dur = max(6, int(duration))
    f_end = f0 + dur
    f_cut = f0 + max(2, min(dur - 2, int(round(dur * float(cut_at)))))
    peak = max(0.0, min(4.0, float(peak_intensity)))
    inv_val = 1.0 if invert_peak is True else (0.0 if not invert_peak else max(0.0, min(1.0, float(invert_peak))))
    glass_a = float(glass_translucent)
    glass_b = glass_a if incoming_glass is None else float(incoming_glass)

    if clip_visibility:
        if f_cut - 1 >= sc.frame_start:
            core.visible(scene_a, sc.frame_start, f_cut - 1, scene=sc, children='intersect')
        core.visible(scene_b, f_cut, max(sc.frame_end, f_end), scene=sc, children='intersect')

    def _pm(s_off, gl_val):
        return fx.photomosh(
            intensity=0.0, chroma_shift=float(chroma_shift), glass_translucent=float(gl_val),
            relief=float(relief), wobble=float(wobble), scan_shear=float(scan_shear),
            smear=float(smear), ghost_mix=float(ghost_mix),
            seed=float(seed) + s_off, evolution=0.0, mix=0.0,
        )

    def _ion(s_off):
        return fx.ionization(
            intensity=0.0, chroma_shift=float(chroma_shift) * 0.85, hollow=0.0,
            relief=float(relief), wobble=float(wobble) * 1.15, scan_shear=float(scan_shear) * 1.2,
            smear=float(smear), flash_invert=0.0, seed=float(seed) + s_off,
            evolution=0.0, mix=0.0,
        )

    eff_a = [_pm(0.0, glass_a)] + ([_ion(0.41)] if inv_val > 0.0 else [])
    fx.add(scene_a, eff_a)
    h_a = fx.of(scene_a)[-len(eff_a)]
    if f0 > 1:
        h_a.key('mix', 0.0, f0 - 1)
        h_a.key('intensity', 0.0, f0 - 1)
        h_a.key('evolution', 0.0, f0 - 1)
    h_a.key('mix', 1.0, f0)
    h_a.key('intensity', round(peak * 0.65, 4), f0, curve=curve_in)
    h_a.key('evolution', 0.0, f0, curve='linear')
    if f_cut - 1 > f0:
        h_a.key('intensity', round(peak * 0.95, 4), f_cut - 1)
        h_a.key('evolution', float(evolution_step) * 0.42, f_cut - 1)
    h_a.key('mix', 0.0, f_cut)
    h_a.key('intensity', 0.0, f_cut)

    if inv_val > 0.0:
        h_a_ion = fx.of(scene_a)[-1]
        if f0 > 1:
            h_a_ion.key('mix', 0.0, f0 - 1)
        h_a_ion.key('mix', 0.0, f0)
        h_a_ion.key('mix', 1.0, f_cut - 1)
        h_a_ion.key('intensity', peak, f_cut - 1)
        h_a_ion.key('flash_invert', inv_val, f_cut - 1)
        h_a_ion.key('evolution', float(evolution_step) * 0.45, f_cut - 1)
        h_a_ion.key('mix', 0.0, f_cut)
        h_a_ion.key('flash_invert', 0.0, f_cut)

    eff_b = [_pm(1.37, glass_b)] + ([_ion(1.89)] if inv_val > 0.0 else [])
    fx.add(scene_b, eff_b)
    h_b = fx.of(scene_b)[-len(eff_b)]
    f_b_pm = f_cut + 1 if (inv_val > 0.0 and (f_end - f_cut) >= 3) else f_cut
    if inv_val > 0.0 and f_b_pm > f_cut:
        h_b.key('mix', 0.0, f_cut)
        h_b.key('intensity', 0.0, f_cut)
        h_b_ion = fx.of(scene_b)[-1]
        h_b_ion.key('mix', 1.0, f_cut)
        h_b_ion.key('intensity', peak, f_cut)
        h_b_ion.key('flash_invert', inv_val, f_cut)
        h_b_ion.key('evolution', float(evolution_step) * 0.55, f_cut)
        h_b_ion.key('mix', 0.0, f_cut + 1)
        h_b_ion.key('flash_invert', 0.0, f_cut + 1)
    h_b.key('mix', 1.0, f_b_pm)
    h_b.key('intensity', round(peak * 0.85, 4), f_b_pm, curve=curve_out)
    h_b.key('evolution', float(evolution_step) * 0.58, f_b_pm, curve='linear')
    f_b_mid = f_b_pm + max(1, (f_end - f_b_pm) // 2)
    if f_b_mid > f_b_pm and f_b_mid < f_end:
        h_b.key('intensity', round(peak * 0.55, 4), f_b_mid, curve=curve_out)
        h_b.key('evolution', float(evolution_step) * 0.82, f_b_mid, curve='linear')
    h_b.key('mix', 0.0, f_end)
    h_b.key('intensity', 0.0, f_end)
    h_b.key('evolution', float(evolution_step), f_end)

    return {'cut_frame': f_cut, 'end_frame': f_end, 'outgoing': h_a, 'incoming': h_b}
