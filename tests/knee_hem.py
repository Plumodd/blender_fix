"""Check the rear hem against both legs and their trim to 85% of shin length.

Use independent old and new scenes. Neither set is written by this test.
blender -b -t 4 --factory-startup --disable-autoexec --python-exit-code 1 \
    -P tests/knee_hem.py -- --before <old> --after <new> [--pattern "{name}.blend"]
"""
import argparse
from collections import Counter
import json
from math import degrees, radians
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import MODELS, PRIVATE, ROOT, array
from knee_pose_stress import SIDES, SURFACES, snapshot, surface, crosses

sys.path.insert(0, str(ROOT))
from character_fit.costume_skin import _islands

ANGLES = (90, 120, 130, 135, *range(137, 151))
POSES = [(0, 0), *((angle, 0) for angle in ANGLES), *((0, angle) for angle in ANGLES),
         *((angle, angle) for angle in ANGLES), (140, 150), (150, 140)]


def garment(body, rest, tri, face, labels):
    """Only the largest continuous skirt. Exclude trim sharing its atlas."""
    vertices = np.unique(tri[labels[face] == '裙'])
    mask = np.zeros(len(rest), bool)
    mask[vertices] = True
    _, first, inv = np.unique(np.round(rest[vertices], 6), axis=0, return_index=True,
                              return_inverse=True)
    seams = np.column_stack((vertices, vertices[first[inv.ravel()]]))
    edges = array(body.data.edges, "vertices", 2, np.int32)
    roots = _islands(mask, np.vstack((edges, seams)))
    main = roots == np.bincount(roots[vertices]).argmax()
    selected = np.zeros(len(labels), bool)
    selected[face[main[tri].all(1)]] = True
    selected &= labels == '裙'
    assert selected.sum() > 100
    return selected, main


def groups(name, rig, rest, tri, face, labels, skirt):
    """Classify the two coincident leg layers and separate pieces in bind space."""
    pose = rig.pose.bones
    pivot = [rig.matrix_world @ pose['DEF-shin'+side].head for side in SIDES]
    mid = .5 * (pivot[0].x + pivot[1].x)
    region = np.full(len(labels), '', dtype='<U24')
    axial_masks = []
    for side in SIDES:
        hip, knee, ankle = [np.asarray(rig.matrix_world @ pose['DEF-'+part+side].head)
                            for part in ('thigh', 'shin', 'foot')]
        length = min(np.linalg.norm(hip-knee), np.linalg.norm(knee-ankle))
        up = (hip-ankle)/np.linalg.norm(hip-ankle)
        d = (rest-knee)/length
        z = d @ up
        distance = np.linalg.norm(d - z[:, None]*up, axis=1)
        own = (rest[:, 0] >= mid) == (side == '.L')
        rear = np.cross(up, np.array([1., 0., 0.]))
        axial_masks.append((z, d @ rear))
        shell = (distance < .28) & (np.abs(z) <= .85) & own
        local = np.zeros(len(labels), bool)
        local[face[shell[tri].any(1)]] = True
        calf = np.zeros(len(labels), bool)
        calf[face[(z[tri].mean(1) < .0)]] = True
        code = side[-1]
        # Also include shin ornaments with a separate material, including
        # pieces on the skirt texture. Do not count any part of the skirt itself.
        region[local & calf & ~skirt] = code + '.trim'
        for mat in SURFACES[name]:
            eligible = (labels[face] == mat) & local[face] & own[tri].all(1)
            main, ids = surface(rest, tri, face, eligible, z)
            assert z[ids].min() < -.8
            region[main[calf[main]]] = code + '.shin.' + mat
            region[main[~calf[main]]] = code + '.thigh.' + mat
    region[skirt] = ''
    return region, mid, axial_masks


def tree(xyz, tris):
    ids, inverse = np.unique(tris, return_inverse=True)
    return BVHTree.FromPolygons(xyz[ids].tolist(), inverse.reshape(-1, 3).tolist(),
                                all_triangles=True)


def intersections(state, skirt, group):
    """Count strict polygon crossings. Shared seams and edge touches are excluded."""
    xyz, triangles, face = state
    using = skirt[face]
    hemi, part = triangles[using], face[using]
    other = group[face] != ''
    legs, poly = triangles[other], face[other]
    cloth = tree(xyz, hemi)
    hits = set()
    for i, j in cloth.overlap(tree(xyz, legs)):
        if crosses(xyz[hemi[i]], xyz[legs[j]], 1.e-7):
            hits.add((str(group[poly[j]]), int(part[i]), int(poly[j])))
    for i, j in cloth.overlap(cloth):
        if i < j and part[i] != part[j] and crosses(xyz[hemi[i]], xyz[hemi[j]], 1.e-7):
            hits.add(('self', int(part[i]), int(part[j])))
    return hits


def angle(pose, side):
    a, b, c = [pose['DEF-'+part+side].head for part in ('thigh', 'shin', 'foot')]
    return degrees((b-a).angle(c-b))


def read(name, path, previous=None):
    assert bpy.app.background and not bpy.context.preferences.filepaths.use_scripts_auto_execute
    assert bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False,
                                    use_scripts=False) == {'FINISHED'}
    rig, = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE' and o.get('cf_body')]
    pose, body = rig.pose.bones, rig['cf_body']
    rest, tri, face = snapshot(rig, body)
    mats = np.array([m.name if m else '?' for m in body.data.materials])
    labels = mats[array(body.data.polygons, 'material_index', dtype=np.int32)]
    skirt, panel = garment(body, rest, tri, face, labels)
    group, mid, axial = groups(name, rig, rest, tri, face, labels, skirt)
    targets = []
    for side in SIDES:
        master, ctrl = pose['thigh_parent'+side], pose['shin_fk'+side]
        targets.append((master, ctrl, master['IK_FK'], ctrl.matrix_basis.copy(), angle(pose, side)))
    stats = {'scene': path.name, 'variant': path.parent.name, 'hem_vertices': int(panel.sum()),
             'affected': [int(rig.get('cf_skirt'+side, 0)) for side in SIDES],
             'polygons': dict(Counter(str(v) for v in group if v)), 'poses': {}}
    cache = {}
    max_error = 0.
    upper = panel & np.all([z >= 1. for z, y in axial], axis=0)
    front = panel & np.all([y < 0. for z, y in axial], axis=0)
    for left, right in POSES:
        for (master, ctrl, switch, basis, initial), target in zip(targets, (left, right)):
            master['IK_FK'] = 1. if target else switch
            ctrl.matrix_basis = Matrix.Rotation(radians(target-initial), 4, 'X') if target else basis
        state = snapshot(rig, body)
        xyz = state[0]
        for side, target in zip(SIDES, (left, right)):
            if target:
                max_error = max(max_error, abs(angle(pose, side)-target))
        key = f'{left},{right}'
        hits = intersections(state, skirt, group)
        result = {'counts': dict(Counter(h[0] for h in hits)), 'pairs': sorted(hits)}
        if previous is None:
            cache[key] = (xyz.astype(np.float32), hits)
        else:
            old, prior = previous[key]
            assert xyz.shape == old.shape
            diff = np.linalg.norm(xyz-old, axis=1)*1000.
            opposite = panel & (((rest[:, 0] < mid-.04) & (right == 0))
                                | ((rest[:, 0] > mid+.04) & (left == 0)))
            result['new_crossings'] = sorted(hits-prior)
            result['mm'] = {k: round(float(diff[mask].max(initial=0.)), 5) for k, mask in
                            [('hem', panel), ('front', front), ('upper', upper),
                             ('opposite', opposite), ('outside', ~panel)]}
        stats['poses'][key] = result
    for master, ctrl, switch, basis, _ in targets:
        master['IK_FK'], ctrl.matrix_basis = switch, basis
    reset = float(np.abs(snapshot(rig, body)[0]-rest).max())
    assert reset < 1.e-5 and max_error < .05
    stats.update(reset_mm=reset*1000., max_angle_error=max_error)
    print(name, path.parent.name, stats['affected'], 'peak',
          max(sum(p['counts'].values()) for p in stats['poses'].values()), flush=True)
    return stats, cache


def run(opt):
    opt.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for index, name in enumerate(MODELS[:2]):
        file = opt.pattern.format(name=name, index=index)
        old, cache = read(name, (opt.before / file).resolve(strict=True))
        new, _ = read(name, (opt.after / file).resolve(strict=True), cache)
        del cache
        report = dict(before=old, after=new)
        (opt.output / f'hem{index}.json').write_text(json.dumps(report, ensure_ascii=False),
                                                   encoding='utf8')
        data = dict(pose_count=len(POSES), sample_angles=ANGLES, shin_length_fraction=.85,
                    pose_order=['left', 'right'], variants=[old['variant'], new['variant']])
        for label, record in report.items():
            peak = Counter()
            for state in record['poses'].values():
                peak |= Counter(state['counts'])
            data[label] = dict(peak=peak, by_pose={k: v['counts'] for k, v in record['poses'].items()
                                                  if k in ('150,0', '0,150', '150,150')})
        poses = new['poses']
        data['max_mm'] = {k: max(v['mm'][k] for v in poses.values()) for k in poses['0,0']['mm']}
        data['through_120_mm'] = max(p['mm']['hem'] for k,p in poses.items()
                                     if max(map(int, k.split(','))) <= 120)
        # Keep authored overlaps visible in the report. A self-crossing
        # only counts as inherited if the same face pair also intersects
        # in the original neutral mesh and in the matched original pose.
        inherited = {tuple(h) for h in old['poses']['0,0']['pairs'] if h[0] == 'self'}
        data['source_self_pairs'] = sorted(inherited)
        data['failures'] = []
        for key, value in poses.items():
            prior = {tuple(h) for h in old['poses'][key]['pairs']}
            if any(tuple(h) not in inherited & prior for h in value['pairs']):
                data['failures'].append(key)
        data['new_hits'] = sum(len(value['new_crossings']) for value in poses.values())
        summary[name] = data
        print('HEM RESULT', name, data, flush=True)
    (opt.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                              encoding='utf8')
    for name, record in summary.items():
        assert not record['failures'], (name, record['failures'])
        assert record['through_120_mm'] < .002
        for key in ('front', 'upper', 'opposite', 'outside'):
            assert record['max_mm'][key] < .002, (name, key, record['max_mm'])
    assert summary[MODELS[0]]['before']['peak'], 'Comparator has no skirt collisions'
    assert summary[MODELS[1]]['max_mm']['hem'] < .002, 'Lower hem changed'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, default=PRIVATE / 'skirt' / 'control')
    parser.add_argument('--after', type=Path, default=PRIVATE / 'skirt' / 'recheck')
    parser.add_argument('--output', type=Path, default=PRIVATE / 'hem')
    parser.add_argument('--pattern', default='{name}.blend')
    run(parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []))
