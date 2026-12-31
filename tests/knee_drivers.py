"""Read-only Blender 4.5 test of the saved corrective keys.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/knee_drivers.py
Append -- --rings for work/mmd/knee/ring{0,1,2}.blend or -- --trial
for the older work/mmd/knee/new{0,1,2}.blend files without twist keys.
"""
import json
import sys
from math import degrees, radians
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, MODELS, PRIVATE, ROOT, array, knee_summary
sys.path.insert(0, str(ROOT))
from character_fit.knee import KNOTS
from character_fit import costume, costume_infer, costume_skin, pipeline


OUT = PRIVATE / 'knee'
SIDES = ('.L', '.R')
ANGLES = np.asarray(KNOTS, dtype=float)
GAP = float(np.diff(ANGLES).min())
EPS = min(.01, GAP * .01)
EYE = np.eye(len(KNOTS))[1:]
WEIGHT_TOL = 1.e-4


def coordinates(body):
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return array(obj.data.vertices, 'co', 3).astype(float)


def flexion(rig, side, prefix='ORG-', rest=False):
    """Use the directions of actual bones, independent of the driver formula."""
    bones = rig.data.bones if rest else rig.pose.bones
    ends = [bones[prefix + k + side] for k in ('thigh', 'shin', 'foot')]
    a, b, c = np.array([rig.matrix_world @ (bone.head_local if rest else bone.head)
                        for bone in ends], dtype=float)
    upper, lower = b-a, c-b
    return degrees(np.arctan2(np.linalg.norm(np.cross(upper, lower)), upper @ lower))


def validate_keys(rig, body, side, legacy):
    keys = body.data.shape_keys
    assert keys and keys.use_relative and keys.animation_data
    assert rig.get("cf_knee" + side, 0) > 0
    name = "CF_Knee" + side + "."
    names = [name + f"{angle:03d}" for angle in KNOTS[1:]]
    assert sorted(k.name for k in keys.key_blocks if k.name.startswith(name)) == names, names
    blocks = [keys.key_blocks[n] for n in names]
    contact = keys.key_blocks.get('CF_Contact' + side)
    assert contact or legacy, ("Missing twist contact", side)
    curves = {f.data_path: f for f in keys.animation_data.drivers}
    basis = array(keys.reference_key.data, 'co', 3)
    support = np.zeros(len(basis), dtype=bool)
    twist_support = np.zeros_like(support)
    for key in blocks + ([contact] if contact else []):
        assert key.relative_key == keys.reference_key and not key.mute
        curve = curves[key.path_from_id("value")]
        driver = curve.driver
        assert not curve.mute and curve.is_valid and driver.is_valid and driver.is_simple_expression
        assert driver.type == 'SCRIPTED' and len(driver.variables) == (6 if key == contact else 3)
        for var, pair in zip("abc", (("thigh", "shin"), ("shin", "foot"), ("thigh", "foot"))):
            v = driver.variables[var]
            assert v.type == 'LOC_DIFF'
            assert all(t.id == rig and t.bone_target == "ORG-" + bone + side
                       and t.transform_space == 'WORLD_SPACE' for t, bone in zip(v.targets, pair))
        if key == contact:
            for var, bone, axis in (('r', 'DEF-shin'+side, 'Y'), ('s', 'DEF-shin'+side+'.001', 'Y'),
                                    ('f', 'DEF-foot'+side, 'X')):
                v = driver.variables[var]
                t = v.targets[0]
                assert v.type == 'TRANSFORMS' and t.id == rig
                assert t.bone_target == bone
                assert t.transform_space == 'LOCAL_SPACE' and t.transform_type == 'ROT_'+axis
                assert t.rotation_mode == 'SWING_TWIST_'+axis
        delta = array(key.data, 'co', 3) - basis
        assert np.isfinite(delta).all() and np.max(np.abs(delta)) > 1.e-7, key.name
        changed = np.max(np.abs(delta), axis=1) > 1.e-7
        if key == contact:
            twist_support |= changed
        else:
            support |= changed
    return blocks, support, contact, twist_support


def leg_masks(rig, body, support, twist_support):
    """Separate bilateral fabric from the legs using material slots and actual skin weights."""
    source = rig["cf_src_0"]
    materials = costume.names(source)
    if rig.get("cf_method") == "GROUPS":
        points, slots = pipeline._points(source), costume.labels(source.data)
        inferred = costume_infer.infer_materials(points, slots)
        joints = costume.landmarks(source, points, anonymous=True)
        materials = costume_infer.skin_layers(points, slots, inferred, joints, set())
    kinds = np.array([costume_skin._category(m) for m in materials])[costume.labels(body.data)]
    shared = support['.L'] & support['.R']
    # A common skirt can be lifted by both legs around the centre line.
    # Never exempt a vertex solely because both sets of keys touch it.
    assert np.all(kinds[shared] == "skirt"), np.unique(kinds[shared], return_counts=True)
    if shared.any():
        assert all(rig.get("cf_skirt" + side, 0) > 0 for side in SIDES)
    assert not (twist_support['.L'] & twist_support['.R']).any()
    owners = {}
    groups = body.vertex_groups.keys()
    mesh = body.data
    patch = mesh.attributes.get('CF_KneePatch')
    for number, side in enumerate(SIDES, 1):
        allowed = {i for i, name in enumerate(groups)
                   if name in {f"DEF-{part}{side}{end}" for part in ('thigh', 'shin')
                               for end in ('', '.001')}}
        pure = np.array([bool(len(v.groups)) and all(g.group in allowed for g in v.groups)
                         for v in mesh.vertices])
        # The oracle is independent of the shape-key support. It checks
        # even the uncorrected vertices bound solely to this leg.
        owners[side] = pure & ~np.isin(kinds, ("skirt", "sash"))
        if patch:
            labels = array(patch.data, "value", dtype=np.int32)
            corners = array(mesh.loops, "vertex_index", dtype=np.int32)
            sizes = array(mesh.polygons, "loop_total", dtype=np.int32)
            ring = np.unique(corners[np.repeat(labels == number, sizes)])
            assert owners[side][ring].all(), ("ring assigned to wrong leg", side)
        assert (owners[side] & support[side]).sum() > 20
        if twist_support[side].any():
            assert (owners[side] & twist_support[side]).sum() > 10
    for side, opposite in (SIDES, SIDES[::-1]):
        assert not np.any(owners[side] & (support[opposite] | twist_support[opposite]))
    return owners, shared


def check(path, legacy=False):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    ctx = bpy.context
    assert not ctx.preferences.filepaths.use_scripts_auto_execute
    rig, = [o for o in ctx.scene.objects if o.type == 'ARMATURE' and o.get('cf_body')]
    body = rig['cf_body']
    pose = rig.pose.bones

    def refresh():
        rig.update_tag()
        ctx.view_layer.update()

    refresh()
    keys, support, contact, twist_support = {}, {}, {}, {}
    summary = knee_summary(rig)
    assert summary['knee_flexion_keys'] == len(SIDES) * (len(KNOTS) - 1)
    assert summary['knee_contact_keys'] == 2 or (legacy and not summary['knee_contact_keys'])
    for side in SIDES:
        keys[side], support[side], contact[side], twist_support[side] = validate_keys(rig, body, side, legacy)
    core, shared = leg_masks(rig, body, support, twist_support)
    rest = coordinates(body)
    extent = np.ptp(rest[:, 2])
    assert extent > 0 and np.isfinite(rest).all()
    results = {}
    for side, opposite in (SIDES, SIDES[::-1]):
        neutral = flexion(rig, side, 'DEF-', rest=True)
        master = pose['thigh_parent' + side]
        thigh, shin, foot = [pose[k + side] for k in ('thigh_fk', 'shin_fk', 'foot_ik')]
        matrices = [pb.matrix_basis.copy() for pb in (thigh, shin, foot)]
        switch = master['IK_FK']
        metrics = dict(rest_angle_deg=neutral, keys=len(keys[side]),
                       contact_keys=int(contact[side] is not None),
                       total_keys=len(keys[side]) + int(contact[side] is not None),
                       contact_weights={}, max_other_contact=0., contact_correction_max_axis=0.,
                       layer_vertices=summary['knee_layer_vertices'][side],
                       shared_cloth_vertices=int(shared.sum()), core_vertices=int(core[side].sum()),
                       contact_vertices=int(twist_support[side].sum()),
                       max_shared_cloth_delta=0., max_untwisted_contact=0.,
                       vertices=int(support[side].sum()), samples=0, max_weight_error=0.,
                       max_other_weight=0., max_other_vertex_delta=0., max_peak_step=0.,
                       max_angle_error_deg=0., ik_deg=[])

        def sample(tag, target=None, mesh=False):
            refresh()
            measured = flexion(rig, side)
            error = abs(measured - flexion(rig, side, 'DEF-'))
            if target is not None:
                error = max(error, abs(measured - target))
            assert error < .005, (side, tag, measured, target, error)
            metrics['max_angle_error_deg'] = max(metrics['max_angle_error_deg'], error)
            # The first knot is the zero vector. All later knots are one-hot.
            # np.interp also handles clamping beyond the first and last angles.
            expected = np.array([np.interp(measured-neutral, ANGLES, row) for row in EYE])
            actual = np.array([k.value for k in keys[side]])
            weight_error = float(np.max(np.abs(expected - actual)))
            assert weight_error < WEIGHT_TOL, (side, tag, measured, expected, actual)
            assert actual.min() >= 0. and actual.sum() <= 1. + WEIGHT_TOL
            other = max(abs(k.value) for k in keys[opposite])
            assert other < 1.e-6, (tag, opposite, other)
            if contact[side]:
                current = contact[side].value
                stray_contact = abs(contact[opposite].value)
                assert 0. <= current <= 1. and stray_contact < 1.e-6, (tag, current, stray_contact)
                metrics['max_other_contact'] = max(metrics['max_other_contact'], stray_contact)
                # A hip rotation containing a Y roll can itself twist the
                # constrained DEF-shin chain, even without shin_fk rotation.
                if tag not in ('IK', 'hip', 'twist') or measured < 60.:
                    assert current < WEIGHT_TOL, (side, tag, measured, current)
                    metrics['max_untwisted_contact'] = max(metrics['max_untwisted_contact'], current)
            metrics['samples'] += 1
            metrics['max_weight_error'] = max(metrics['max_weight_error'], weight_error)
            metrics['max_other_weight'] = max(metrics['max_other_weight'], other)
            if mesh:
                diff = coordinates(body) - rest
                assert np.isfinite(diff).all()
                stray = float(np.max(np.abs(diff[core[opposite]])))
                assert stray < extent * 1.e-5, (side, tag, stray)
                metrics['max_other_vertex_delta'] = max(metrics['max_other_vertex_delta'], stray)
                metrics['max_shared_cloth_delta'] = max(metrics['max_shared_cloth_delta'],
                                                       float(np.abs(diff[shared]).max(initial=0.)))
            return actual

        def fk(extra, tag='FK', mesh=False):
            shin.matrix_basis = Matrix.Rotation(radians(extra), 4, 'X')
            return sample(tag, neutral + extra, mesh)

        sample("loaded", neutral)
        master['IK_FK'] = 1.
        for angle in (0., 90., 120.):
            fk(angle-neutral, "absolute FK", True)
        for left, right in zip(ANGLES, ANGLES[1:]):
            mid = fk((left+right)*.5, 'midpoint')
            assert abs(mid.max() - .5) < WEIGHT_TOL
        for i, peak in enumerate(ANGLES):
            before = fk(peak-EPS)
            value = fk(peak, "peak", True)
            after = fk(peak+EPS)
            assert np.max(np.abs(value - EYE[:, i])) < WEIGHT_TOL
            step = float(np.abs([value-before, after-value]).max())
            assert step <= EPS/GAP + 2.*WEIGHT_TOL, (side, peak, step)
            metrics['max_peak_step'] = max(metrics['max_peak_step'], step)
        fk(min(ANGLES[-1]+4., 179.-neutral), 'plateau')

        # Verify the shape actually affects the evaluated mesh, not just its slider.
        fk(ANGLES[-1])
        current = coordinates(body)
        keys[side][-1].mute = True
        body.data.shape_keys.update_tag()
        refresh()
        change = coordinates(body) - current
        peak_effect = float(np.max(np.abs(change[core[side]])))
        assert peak_effect > extent * 1.e-5
        assert np.max(np.abs(change[core[opposite]])) < extent * 1.e-5
        metrics['peak_correction_max_axis'] = peak_effect
        keys[side][-1].mute = False
        body.data.shape_keys.update_tag()
        refresh()
        assert np.max(np.abs(coordinates(body) - current)) < extent * 1.e-5

        base = fk(90.-neutral)
        thigh.matrix_basis = Matrix.Rotation(.8, 4, 'Z') @ Matrix.Rotation(-.53, 4, 'Y')
        hip = sample('hip', 90., True)
        if contact[side]:
            metrics['contact_weights']['hip90'] = contact[side].value
        shin.matrix_basis = shin.matrix_basis @ Matrix.Rotation(1.1, 4, 'Y')
        roll = sample('twist', 90., True)
        metrics['max_twist_weight_error'] = float(np.abs([hip-base, roll-base]).max())
        assert metrics['max_twist_weight_error'] < WEIGHT_TOL
        if contact[side]:
            block = contact[side]
            readings = metrics['contact_weights']
            readings['hip90_roll'] = block.value
            assert .1 < block.value < .99
            thigh.matrix_basis = matrices[0]
            for angle in (45., 120.):
                untwisted = fk(angle-neutral, 'straight roll')
                initial = shin.matrix_basis.copy()
                for turn in (1, 8, -8):
                    shin.matrix_basis = initial @ Matrix.Rotation(radians(turn), 4, 'Y')
                    values = sample('twist', angle, True)
                    assert np.max(np.abs(values - untwisted)) < WEIGHT_TOL
                    readings[f'{angle:g}_{turn:+}'] = block.value
                if angle == 120.:
                    assert 0.01 < readings['120_+1'] < readings['120_+8']
                    assert min(readings['120_+8'], readings['120_-8']) > .6
                    assert abs(readings['120_+8']-readings['120_-8']) < .01
                    curled = coordinates(body)
                    block.mute = True
                    body.data.shape_keys.update_tag()
                    refresh()
                    delta = np.abs(coordinates(body) - curled)
                    assert delta[core[opposite]].max() < extent * 1.e-5
                    metrics['contact_correction_max_axis'] = float(delta[core[side]].max())
                    assert metrics['contact_correction_max_axis'] > extent * 1.e-5
                    block.mute = False
                    body.data.shape_keys.update_tag()
                    refresh()
                    assert np.max(np.abs(coordinates(body) - curled)) < extent * 1.e-5
                shin.matrix_basis = initial
                sample('roll reset', angle, True)
                readings[f'{angle:g}_reset'] = block.value
                assert block.value < WEIGHT_TOL

        thigh.matrix_basis, shin.matrix_basis = matrices[:2]
        master['IK_FK'] = 0.
        sample('IK rest', neutral)
        start = foot.matrix.copy()
        length = (pose['ORG-thigh' + side].head - pose['ORG-foot' + side].head).length
        for forward, lift in ((.10, .18), (.25, .40), (.26, .62)):
            moved = start.copy()
            moved.translation += Vector((0., forward, lift)) * length
            foot.matrix = moved
            active = sample('IK', mesh=True)
            assert active.max() > .1
            metrics['ik_deg'].append(flexion(rig, side))
            if contact[side]:
                metrics['contact_weights'][f'IK{len(metrics["ik_deg"])}'] = contact[side].value
        assert np.ptp(metrics['ik_deg']) > 20.
        foot.matrix_basis = matrices[2]
        master['IK_FK'] = switch
        restored = sample("restored", neutral)
        metrics['reset_max_vertex_delta'] = float(np.max(np.abs(coordinates(body)-rest)))
        assert restored.max() < 1.e-6 and metrics['reset_max_vertex_delta'] < extent * 1.e-5
        results[side] = metrics
        print(path.name, side, metrics, flush=True)
    return results


if __name__ == '__main__':
    assert bpy.app.background and GAP > 0.
    args = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    rings, trial = '--rings' in args, '--trial' in args
    static = '--static' in args
    assert sum((rings, trial, static)) <= 1
    filename = 'driver-check-rings.json' if rings else 'driver-check.json'
    if static:
        filename = 'driver-check-static.json'
    report = {"blender": bpy.app.version_string, "trial": trial, "autoexec": False,
              "rings": rings, "knots": list(KNOTS), "epsilon_deg": EPS, "models": {}, "passed": False}
    try:
        for index, name in enumerate(MODELS):
            folder = DATA / ('静态服装' if static else '绑定结果')
            file = OUT / f"new{index}.blend" if trial else folder / (name + '.blend')
            if rings:
                file = OUT / f"ring{index}.blend"
            report["models"][name] = check(file, legacy=trial)
            if static:
                import hashlib
                report.setdefault("sha256", {})[name] = hashlib.sha256(file.read_bytes()).hexdigest()
        report["passed"] = True
    except Exception as exc:
        report["failure"] = f"{name}: {type(exc).__name__}: {exc}"
        raise
    finally:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / filename).write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
