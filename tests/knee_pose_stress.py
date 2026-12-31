"""Read-only checks of the evaluated knee surfaces in simultaneous leg poses.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/knee_pose_stress.py
Append -- --trial for work/mmd/knee/ring{0,1,2}.blend. Pass --dense to
include small shin torsion checks and a sequence of planted foot squats.
Use --static to check the 0.4 fixtures without replacing the 0.3 results.
"""
from itertools import combinations
import json
from math import degrees, radians
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, MODELS, PRIVATE, array


SIDES = ('.L', '.R')
SURFACES = {'少女': ('肌', '体'), '桑多涅': ('体2', '袜+'), '林尼': ('腿',)}
OUT = PRIVATE / 'pose_stress'


def snapshot(rig, body):
    rig.update_tag()
    bpy.context.view_layer.update()
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.data
    xyz = array(mesh.vertices, 'co', 3)
    mat = np.asarray(obj.matrix_world)
    xyz = xyz @ mat[:3, :3].T + mat[:3, 3]
    assert np.isfinite(xyz).all() and len(xyz) == len(body.data.vertices)
    assert len(mesh.polygons) == len(body.data.polygons)
    # A deformed quad can change diagonal. Always query Blender's current triangles.
    mesh.calc_loop_triangles()
    triangles = array(mesh.loop_triangles, 'vertices', 3, np.int32)
    faces = array(mesh.loop_triangles, 'polygon_index', dtype=np.int32)
    return xyz, triangles, faces


def surface(rest, triangles, faces, eligible, axial):
    """Find the connected shell spanning the joint, excluding detached trims."""
    ids, inv = np.unique(triangles[eligible], return_inverse=True)
    points, weld = np.unique(rest[ids], axis=0, return_inverse=True)
    local = weld.ravel()[inv.ravel()].reshape(-1, 3)
    labels = np.arange(len(points))
    while True:
        old = labels.copy()
        np.minimum.at(labels, local, old[local].min(axis=1)[:, None])
        if np.array_equal(old, labels):
            break
    core = labels[weld.ravel()[np.abs(axial[ids]) < .10]]
    assert len(core), 'Missing principal surface at knee'
    hub = np.bincount(core).argmax()
    keep = labels[local[:, 0]] == hub
    vertices = np.unique(triangles[eligible][keep])
    assert axial[vertices].min() < -.2 and axial[vertices].max() > .2
    return np.unique(faces[eligible][keep]), vertices


def seam_pairs(rest, layers):
    """Test every pair of distinct vertices authored at the same position."""
    ids = np.concatenate(layers)
    layer = np.repeat(np.arange(len(layers)), list(map(len, layers)))
    _, inv, counts = np.unique(rest[ids], axis=0, return_inverse=True, return_counts=True)
    pairs = [pair for k in np.flatnonzero(counts > 1)
             for pair in combinations(np.flatnonzero(inv.ravel() == k), 2)]
    pairs = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)
    same = layer[pairs[:, 0]] == layer[pairs[:, 1]]
    assert same.any() and (len(layers) == 1 or (~same).any())
    return {'uv': ids[pairs[same]], 'layers': ids[pairs[~same]]}


def crosses(a, b, eps):
    """Require a nonzero intersection segment straddling both triangle planes."""
    def normal(t):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        return n / max(np.linalg.norm(n), 1.e-20)

    na, nb = normal(a), normal(b)
    da, db = (a - b[0]) @ nb, (b - a[0]) @ na
    if min(da.max(), -da.min(), db.max(), -db.min()) <= eps:
        return False  # Coplanar layers, edge contact or a numerical near miss.
    line = np.cross(na, nb)
    line /= max(np.linalg.norm(line), 1.e-20)

    def interval(t, d):
        x = t @ line
        v = [x[i] + (x[i-1] - x[i]) * d[i] / (d[i] - d[i-1])
             for i in range(3) if d[i-1] * d[i] <= 0 and d[i-1] != d[i]]
        return min(v), max(v)

    lo, hi = interval(a, da)
    low, high = interval(b, db)
    return min(hi, high) - max(lo, low) > eps


def measure(state, selection, eps):
    """One material on both legs, including possible left-to-right collisions."""
    xyz, triangles, faces = state
    mask = selection[faces] != 0
    tri, poly = triangles[mask], faces[mask]
    ids, inv = np.unique(tri, return_inverse=True)
    tree = BVHTree.FromPolygons(xyz[ids].tolist(), inv.reshape(-1, 3).tolist(), all_triangles=True)
    hits = set()
    for i, j in tree.overlap(tree):
        if i < j and poly[i] != poly[j] and crosses(xyz[tri[i]], xyz[tri[j]], eps):
            hits.add(tuple(sorted((int(poly[i]), int(poly[j])))))
    a, b, c = xyz[tri].transpose(1, 0, 2)
    areas = np.bincount(poly, np.linalg.norm(np.cross(b-a, c-a), axis=1), minlength=len(selection))
    return hits, areas[selection != 0]


def joints(rig, side):
    return np.array([rig.matrix_world @ rig.pose.bones['DEF-' + part + side].head
                     for part in ('thigh', 'shin', 'foot')])


def angle(a, b):
    return degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))


def exercise(rig, neutral, dense=False):
    """Yield poses with both legs active. All offsets use hip-to-ankle lengths."""
    pose = rig.pose.bones
    parents = [pose['thigh_parent' + s] for s in SIDES]
    switches = [p['IK_FK'] for p in parents]
    shins = [pose['shin_fk' + s] for s in SIDES]
    feet = [pose['foot_ik' + s] for s in SIDES]
    torso = pose['torso']
    controls = shins + feet + [torso]
    basis = [c.matrix_basis.copy() for c in controls]
    starts = [c.matrix.copy() for c in feet + [torso]]
    lengths = [np.linalg.norm(p[2] - p[0]) for p in neutral]
    initial = [angle(b-a, c-b) for a, b, c in neutral]
    try:
        for p in parents:
            p['IK_FK'] = 1.
        angles = [45, 90, 115, 120, 125, 130, 135, 140]
        if dense:
            angles = sorted(set(angles).union(np.arange(120., 145.1, 2.5).tolist()))
        for left, right in [(a, a) for a in angles] + [(95, 130), (130, 95)]:
            rolls = (0, 8, -8) if left == right and left in (90, 120, 130) else (0,)
            if dense and left == right and left >= 120:
                rolls = (0, 1, -1, 3, -3, 5, -5, 8, -8)
            for twist in rolls:
                for bone, target, start, roll in zip(shins, (left, right), initial, (twist, -twist)):
                    bone.matrix_basis = (Matrix.Rotation(radians(target-start), 4, 'X') @
                                         Matrix.Rotation(radians(roll), 4, 'Y'))
                yield f'FK_{left}_{right}_roll{twist:+}', (left, right), twist, None

        for bone, start in zip(shins, basis):
            bone.matrix_basis = start
        for p in parents:
            p['IK_FK'] = 0.
        rig.update_tag()
        bpy.context.view_layer.update()
        cases = [
            ('squat', .30, ((0, 0, 0), (0, 0, 0))),
            ('deep_squat', .48, ((0, 0, 0), (0, 0, 0))),
            ('lift_L', 0., ((.04, -.20, .42), (-.02, .10, .18))),
            ('lift_R', 0., ((.02, .10, .18), (-.04, -.20, .42))),
            ('step_L', .08, ((.03, .22, .52), (-.02, -.12, .25))),
            ('step_R', .08, ((.02, -.12, .25), (-.03, .22, .52))),
        ]
        if dense:
            cases += [('fixed_' + str(d), d/100, ((0., 0., 0.),)*2) for d in range(50, 73, 2)]
            for d in (54, 60, 64, 68, 72):
                cases += [('feet_' + str(d), 0., ((0., 0., d/100),)*2),
                          ('wide_' + str(d), d/100, ((.045, .09, 0.), (-.045, .09, 0.)))]
        for tag, drop, offsets in cases:
            hip = starts[-1].copy()
            hip.translation.z -= drop * min(lengths)
            torso.matrix = hip
            rig.update_tag()
            bpy.context.view_layer.update()
            for foot, start, offset, length in zip(feet, starts, offsets, lengths):
                moved = start.copy()
                moved.translation += Vector(offset) * length
                foot.matrix = moved
            yield 'IK_' + tag, None, 0, (drop, offsets)
    finally:
        for control, start in zip(controls, basis):
            control.matrix_basis = start
        for parent, switch in zip(parents, switches):
            parent['IK_FK'] = switch


def check(path, name, failures, dense=False):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    ctx = bpy.context
    assert not ctx.preferences.filepaths.use_scripts_auto_execute
    rig, = [o for o in ctx.scene.objects if o.type == 'ARMATURE' and o.get('cf_body')]
    body = rig['cf_body']
    base = snapshot(rig, body)
    rest, triangles, faces = base
    neutral = [joints(rig, s) for s in SIDES]
    mid = np.mean([p[1, 0] for p in neutral])
    slots = array(body.data.polygons, 'material_index', dtype=np.int32)
    masks = {m: np.zeros(len(slots), np.int8) for m in SURFACES[name]}
    seams, lengths, samples = {}, [], {}
    for side, sign, (hip, knee, ankle) in zip(SIDES, (1, -1), neutral):
        length = min(np.linalg.norm(hip-knee), np.linalg.norm(ankle-knee))
        lengths.append(length)
        up = (hip-ankle) / np.linalg.norm(hip-ankle)
        axial = (rest-knee) @ up / length
        radial = np.linalg.norm(np.cross(rest-knee, up), axis=1) / length
        near = (np.abs(axial) <= .5) & (radial <= .34) & ((rest[:, 0] - mid)*sign > 0.)
        layers = []
        for material, selection in masks.items():
            slot = body.data.materials.find(material)
            eligible = (slots[faces] == slot) & near[triangles].any(1)
            polys, ids = surface(rest, triangles, faces, eligible, axial)
            assert not selection[polys].any()
            selection[polys] = sign
            layers.append(ids)
        seams[side] = seam_pairs(rest, layers)
        samples[side] = layers[0]

    eps = 1.e-6 * min(lengths)
    origin = {m: measure(base, mask, eps) for m, mask in masks.items()}
    assert all(a.min() > 0. for _, a in origin.values())
    report = dict(file=path.name, epsilon=eps,
                  faces={m: int(np.count_nonzero(v)) for m, v in masks.items()},
                  rest_pairs={m: sorted(v[0]) for m, v in origin.items()},
                  seam_pairs={s: {k: len(v) for k, v in pairs.items()} for s, pairs in seams.items()},
                  poses={})
    for tag, targets, twist, ik in exercise(rig, neutral, dense=dense):
        state = snapshot(rig, body)
        xyz = state[0]
        if targets and not twist:
            untwisted = xyz
        stats = report['poses'][tag] = dict(legs={}, new_pairs={}, cross_leg=0, min_area_ratio=1.)
        for i, side in enumerate(SIDES):
            hip, knee, ankle = joints(rig, side)
            h, k, a = neutral[i]
            flex = angle(knee-hip, ankle-knee)
            swing = angle(knee-hip, k-h)
            gaps = {key: float(np.linalg.norm(xyz[p[:, 0]]-xyz[p[:, 1]], axis=1).max(initial=0.))
                    for key, p in seams[side].items()}
            stats['legs'][side] = dict(flex_deg=flex, thigh_swing_deg=swing, max_gap=gaps)
            contact = body.data.shape_keys.key_blocks.get('CF_Contact' + side)
            if contact:
                stats['legs'][side]['contact'] = contact.value
            if max(gaps.values()) > eps:
                failures.append((name, tag, side, 'open seam', gaps))
            if targets and abs(flex - targets[i]) > .05:
                failures.append((name, tag, side, 'FK target', flex))
            if twist:
                ids = samples[side]
                displacement = float(np.linalg.norm(xyz[ids]-untwisted[ids], axis=1).max())
                stats['legs'][side]['roll_displacement'] = displacement
                if displacement <= eps:
                    failures.append((name, tag, side, 'ineffective twist'))
            if ik:
                drop, offsets = ik
                error = np.linalg.norm((ankle-a)/np.linalg.norm(a-h) - offsets[i])
                stats['legs'][side]['ankle_error_fraction'] = float(error)
                if error > .005 or flex < 20. or (drop and h[2]-hip[2] < drop*lengths[i]):
                    failures.append((name, tag, side, 'IK movement', flex, float(error)))
                if offsets[i][1] < -.15 and swing < 25.:
                    failures.append((name, tag, side, 'ineffective thigh lift', swing))
        for material, mask in masks.items():
            hits, areas = measure(state, mask, eps)
            old, rest_areas = origin[material]
            new = sorted(hits - old)
            stats['new_pairs'][material] = new
            stats['cross_leg'] += sum(int(mask[a] != mask[b]) for a, b in new)
            ratio = float((areas/rest_areas).min())
            stats['min_area_ratio'] = min(stats['min_area_ratio'], ratio)
            if new or ratio < 1.e-4:
                failures.append((name, tag, material, 'new pairs', len(new), 'min area ratio', ratio))
        print(name, tag, 'flex', [round(v['flex_deg'], 2) for v in stats['legs'].values()],
              'new', sum(map(len, stats['new_pairs'].values())), 'area', round(stats['min_area_ratio'], 4),
              flush=True)
    report['reset_max'] = float(np.abs(snapshot(rig, body)[0] - rest).max())
    if report['reset_max'] > eps:
        failures.append((name, 'reset', report['reset_max']))
    return report


if __name__ == '__main__':
    assert bpy.app.background and not bpy.context.preferences.filepaths.use_scripts_auto_execute
    trial = '--' in sys.argv and '--trial' in sys.argv[sys.argv.index('--')+1:]
    dense = '--' in sys.argv and '--dense' in sys.argv[sys.argv.index('--')+1:]
    static = '--' in sys.argv and '--static' in sys.argv[sys.argv.index('--')+1:]
    assert not (static and trial)
    result = dict(blender=bpy.app.version_string, autoexec=False, trial=trial, dense=dense,
                  static=static, models={}, failures=[])
    for index, name in enumerate(MODELS):
        folder = DATA / ('静态服装' if static else '绑定结果')
        file = PRIVATE / 'knee' / f'ring{index}.blend' if trial else folder / (name + '.blend')
        result['models'][name] = check(file, name, result['failures'], dense)
        if static:
            import hashlib
            result['models'][name]['sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    report_file = OUT / ('static.json' if static else 'trial.json' if trial else 'saved.json')
    report_file.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    print('REPORT', report_file, flush=True)
    assert not result['failures'], result['failures']
