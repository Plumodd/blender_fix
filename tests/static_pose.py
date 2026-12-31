"""Read-only evaluation of the independent garments in saved 0.4 scenes.

blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 -P tests/static_pose.py
Append -- 桑多涅 to run just one fixture. Results go to work/mmd/static_pose/.
Body/garment crossings are reported separately. A stationary garment cannot
follow a displaced character, so these are diagnostics, not binding failures.
"""
from collections import Counter
from hashlib import sha256
import json
from math import degrees, radians
from pathlib import Path
import sys
import traceback

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, MODELS, PRIVATE, array
from knee_pose_stress import SIDES, angle, joints

SCENES = DATA / '静态服装'
OUT = PRIVATE / 'static_pose'
ROOT_OFFSET = (.25, -.08, .05)
IK_LIFTS = {'foot.L': .2, 'foot.R': .2, 'hand.L': .15}


def animation(owner):
    anim = owner.animation_data if owner else None
    return dict(drivers=[f.data_path for f in anim.drivers] if anim else [],
                action=anim.action.name if anim and anim.action else None,
                strips=sum(len(t.strips) for t in anim.nla_tracks) if anim else 0)


def snapshot(rig, body, cloth, geometry=True):
    rig.update_tag()
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    result = []
    proxy = rig['cf_pose_proxy']
    for source in (body, cloth, proxy):
        obj = source.evaluated_get(graph)
        mesh = obj.data
        mat = np.asarray(obj.matrix_world)
        xyz = array(mesh.vertices, 'co', 3) @ mat[:3, :3].T + mat[:3, 3]
        assert np.isfinite(xyz).all() and len(xyz) == len(source.data.vertices) > 0
        assert len(mesh.polygons) == len(source.data.polygons) > 0
        if geometry and source != proxy:
            mesh.calc_loop_triangles()
            tri = array(mesh.loop_triangles, 'vertices', 3, np.int32)
            owners = array(mesh.loop_triangles, 'polygon_index', dtype=np.int32)
            result.append((xyz, tri, owners))
        else:
            result.append(xyz)
    return result


def proper(a, b, eps):
    """Vectorized triangle test. Exclude coplanar layers and point/edge touches."""
    def unit(n):
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-20)

    def normal(t):
        return unit(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]))

    na, nb = normal(a), normal(b)
    da = ((a - b[:, :1]) * nb[:, None]).sum(2)
    db = ((b - a[:, :1]) * na[:, None]).sum(2)
    both = np.minimum.reduce([da.max(1), -da.min(1), db.max(1), -db.min(1)]) > eps
    line = unit(np.cross(na[both], nb[both]))

    def extent(t, d):
        x = (t[both] * line[:, None]).sum(2)
        d = d[both]
        e, y = np.roll(d, 1, axis=1), np.roll(x, 1, axis=1)
        hits = (d*e <= 0.) & (d != e)
        q = np.divide(e*x - d*y, e-d, out=np.zeros_like(x), where=hits)
        return np.where(hits, q, np.inf).min(1), np.where(hits, q, -np.inf).max(1)

    lo, hi = extent(a, da)
    low, high = extent(b, db)
    both[both] = np.minimum(hi, high) - np.maximum(lo, low) > eps
    return both


def crossings(body, cloth, eps):
    def tree(mesh):
        xyz, tri, _ = mesh
        return BVHTree.FromPolygons(xyz.tolist(), tri.tolist(), all_triangles=True)

    candidates = np.asarray(tree(body).overlap(tree(cloth)), dtype=np.intp).reshape(-1, 2)
    hits = set()
    for start in range(0, len(candidates), 16384):
        i, j = candidates[start:start+16384].T
        use = proper(body[0][body[1][i]], cloth[0][cloth[1][j]], eps)
        hits.update(zip(body[2][i[use]].tolist(), cloth[2][j[use]].tolist()))
    return hits


def material_names(obj):
    slots = array(obj.data.polygons, 'material_index', dtype=np.int32)
    return np.array([m.name if m else '?' for m in obj.data.materials] or ['?'])[slots]


def describe(hits, rest, body_names, cloth_names):
    new = sorted(hits - rest)
    labels = Counter((str(body_names[i]), str(cloth_names[j])) for i, j in new)
    return dict(total=len(hits), existing=len(hits & rest), new=len(new),
                new_by_material=[dict(body=b, cloth=c, count=n) for (b, c), n in labels.most_common()],
                example_polygon_pairs=new[:8])


def zones(rig, rest):
    """Choose by location, independent of whether a binding has any weights."""
    def head(key):
        return np.array(rig.matrix_world @ rig.pose.bones['DEF-' + key].head)

    regions = {}
    mid = (head('shin.L')[0] + head('shin.R')[0]) / 2
    for side, sign in zip(SIDES, (1, -1)):
        _, knee, ankle = joints(rig, side)
        length = np.linalg.norm(ankle-knee)
        same = (rest[:, 0]-mid)*sign > 0.
        # The heels and ornaments in both female fixtures cross the midline.
        # Use the outer half of the ankle for a clean opposite-side control.
        outer = (rest[:, 0]-ankle[0])*sign > 0.
        regions['foot'+side] = outer & (np.linalg.norm(rest-ankle, axis=1) < .56*length) & (
            rest[:, 2] < ankle[2]+.22*length)
        regions['knee'+side] = same & (np.linalg.norm(rest-knee, axis=1) < .25*length)
        wrist = head('hand'+side)
        forearm = np.linalg.norm(wrist-head('forearm'+side))
        regions['hand'+side] = np.linalg.norm(rest-wrist, axis=1) < .65*forearm
    chest, neck = head('spine.003'), head('spine.004')
    width = np.linalg.norm(head('upper_arm.L')-head('upper_arm.R'))
    radius = np.linalg.norm(rest[:, :2]-chest[:2], axis=1)
    regions['chest'] = (radius < .65*width) & (rest[:, 2] > chest[2]-.08*width) & (rest[:, 2] < neck[2])
    regions['neck'] = np.linalg.norm(rest-neck, axis=1) < .29*width
    regions['head'] = (radius < .95*width) & (rest[:, 2] > neck[2])
    return regions


def exercise(rig):
    """Change one control family at a time, restoring the exact loaded state."""
    pose = rig.pose.bones
    for tag in (*IK_LIFTS, 'chest', 'root', 'FK120', 'FK145', 'smile'):
        controls, props = [], []

        def control(name):
            bone = pose[name]
            controls.append((bone, bone.matrix_basis.copy()))
            return bone

        def setting(name, key, value):
            bone = pose[name]
            props.append((bone, key, bone[key]))
            bone[key] = value

        def translate(bone, delta):
            world = rig.matrix_world @ bone.matrix
            world.translation += Vector(delta)
            bone.matrix = rig.matrix_world.inverted() @ world

        try:
            if tag in IK_LIFTS:
                part, side = tag.split('.')
                master = 'thigh' if part == 'foot' else 'upper_arm'
                setting(master+'_parent.'+side, 'IK_FK', 0.)
                translate(control(part+'_ik.'+side), (0., 0., IK_LIFTS[tag]))
            elif tag == 'chest':
                bone = control('chest')
                bone.matrix_basis = bone.matrix_basis @ Matrix.Rotation(radians(20.), 4, 'X')
            elif tag == 'root':
                translate(control('root'), ROOT_OFFSET)
            elif tag.startswith('FK'):
                for side in SIDES:
                    a, b, c = joints(rig, side)
                    change = radians(float(tag[2:]) - angle(b-a, c-b))
                    setting('thigh_parent'+side, 'IK_FK', 1.)
                    control('shin_fk'+side).matrix_basis = Matrix.Rotation(change, 4, 'X')
            else:
                setting('CF-face', 'smile', 1.)
            yield tag, True
        finally:
            for bone, saved in controls:
                bone.matrix_basis = saved
            for bone, key, saved in props:
                bone[key] = saved
        yield tag, False


def check(path, result):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    rig = bpy.context.scene.objects['CF_Rig']
    # The mannequin is normally hidden. Make it evaluable in this background
    # process without changing render visibility or any saved scene.
    proxy = rig['cf_pose_proxy']
    hidden = proxy.hide_get()
    proxy.hide_set(False)
    try:
        inspect_rig(path, rig, result)
    finally:
        proxy.hide_set(hidden)


def inspect_rig(path, rig, result):
    body, cloth = rig['cf_body'], rig['cf_cloth_0']
    assert body.type == cloth.type == 'MESH' and body.data != cloth.data
    assert all(bpy.context.scene.objects.get(o.name) == o for o in (body, cloth))
    pose = rig.pose.bones
    failures = result['failures']
    settings = dict(parent=cloth.parent.name if cloth.parent else None,
                    modifier_types=[m.type for m in cloth.modifiers],
                    static=bool(cloth.get('cf_static')), cloth_count=int(rig.get('cf_cloth_count', 0)),
                    shape_keys=len(cloth.data.shape_keys.key_blocks) if cloth.data.shape_keys else 0,
                    armatures=[m.name for m in cloth.modifiers if m.type == 'ARMATURE'],
                    constraints=[c.name for c in cloth.constraints], groups=len(cloth.vertex_groups),
                    object_animation=animation(cloth), mesh_animation=animation(cloth.data),
                    shape_animation=animation(cloth.data.shape_keys))
    result.update(version=rig.get('cf_version'), body=body.name, cloth=cloth.name, settings=settings)
    if not settings['static'] or settings['cloth_count'] != 1:
        failures.append('Expected one independent garment in this fixture')
    source = rig.get('cf_src_0')
    if source and (cloth.data == source.data or
                   (cloth.data.shape_keys and cloth.data.shape_keys == source.data.shape_keys)):
        failures.append('Cloth and input share geometry or shape keys')
    if cloth.parent or cloth.find_armature() or settings['armatures'] or cloth.constraints:
        failures.append('Cloth has a parent, armature or constraint')
    if any(any(v.values()) for k, v in settings.items() if k.endswith('_animation')):
        failures.append('Cloth has drivers, actions or NLA strips')
    if not any(m.type == 'ARMATURE' and m.object == rig and m.show_viewport for m in body.modifiers):
        failures.append('Body is not bound to CF_Rig')
    if abs(pose['CF-face']['smile']) > 1.e-6:
        failures.append('Smile is not neutral on load')

    base, garment, proxy = snapshot(rig, body, cloth)
    rest, frozen = base[0], garment[0]
    masks = zones(rig, rest)
    key = rig.get('cf_face_keys', {}).get('smile')
    if key:
        block = body.data.shape_keys.key_blocks[key]
        local = array(block.data, 'co', 3) - array(block.relative_key.data, 'co', 3)
        expected = local @ np.asarray(body.matrix_world)[:3, :3].T
        masks['mouth'] = np.linalg.norm(expected, axis=1) > 1.e-6
    mannequin = zones(rig, proxy)
    counts = {k: int(v.sum()) for k, v in masks.items()}
    for region, count in counts.items():
        if count < 3 and region not in ('chest', 'neck'):
            failures.append(f'Missing body surface at {region} ({count} vertices)')
    baseline = {s: np.array(rig.matrix_world @ pose['DEF-'+s].head) for s in IK_LIFTS}
    spine = pose['DEF-spine.003']
    upright = spine.matrix.to_quaternion()
    material = material_names(body), material_names(cloth)
    eps = 1.e-6 * float(np.ptp(rest[:, 2]))
    origin = crossings(base, garment, eps)
    result.update(body_vertices=len(rest), cloth_vertices=len(frozen), regions=counts,
                  proxy_vertices=len(proxy), proxy_regions={k: int(v.sum()) for k, v in mannequin.items()},
                  crossing_epsilon=eps, rest_crossings=len(origin), poses={})
    for tag, active in exercise(rig):
        record = result['poses'].setdefault(tag, {})
        if not active:
            xyz, fabric, dummy = snapshot(rig, body, cloth, False)
            record['reset_body'] = float(np.linalg.norm(xyz-rest, axis=1).max())
            record['reset_cloth'] = float(np.linalg.norm(fabric-frozen, axis=1).max())
            record['reset_proxy'] = float(np.linalg.norm(dummy-proxy, axis=1).max())
            if max(record['reset_body'], record['reset_proxy']) > 1.e-5 or record['reset_cloth'] != 0.:
                failures.append(tag + ': failed to restore neutral coordinates')
            continue

        moved, shell, dummy = snapshot(rig, body, cloth)
        delta = moved[0] - rest
        motion = np.linalg.norm(delta, axis=1)
        proxy_motion = np.linalg.norm(dummy-proxy, axis=1)
        drift = np.linalg.norm(shell[0]-frozen, axis=1)
        median = {k: float(np.median(motion[v])) if v.any() else 0. for k, v in masks.items()}
        follow = {k: float(np.median(proxy_motion[v])) if v.any() else 0. for k, v in mannequin.items()}
        record.update(cloth_max=float(drift.max()), cloth_moved=int(np.count_nonzero(drift)),
                      body_max=float(motion.max()), median_motion=median, proxy_median_motion=follow,
                      crossings=describe(crossings(moved, shell, eps), origin, *material))
        if drift.max() != 0.:
            record['worst_cloth_vertex'] = int(drift.argmax())
            failures.append(tag + ': garment moved in world space')
        if tag in IK_LIFTS:
            dz = IK_LIFTS[tag]
            change = np.array(rig.matrix_world @ pose['DEF-'+tag].head) - baseline[tag]
            other = tag[:-1]+('R' if tag.endswith('L') else 'L')
            lift = float(np.median(delta[masks[tag], 2])) if counts[tag] else 0.
            stray = float(motion[masks[other]].max(initial=0.))
            record.update(target_z=dz, joint_delta=change.tolist(), median_lift=lift, opposite_max=stray)
            if np.linalg.norm(change-[0.,0.,dz]) > .003 or lift < .65*dz or stray > .0003:
                failures.append(tag + ': check IK, distal skin or opposite side')
            if tag.startswith('foot') and median['knee'+tag[-2:]] < .03:
                failures.append(tag + ': knee did not follow foot')
            if follow[tag] < .5*dz:
                failures.append(tag + ': mannequin limb did not respond')
        elif tag == 'chest':
            turn = degrees(upright.rotation_difference(spine.matrix.to_quaternion()).angle)
            turn = min(turn, 360.-turn)
            record.update(chest_turn_deg=turn)
            # A source character can have no torso underneath a vest.
            present = [k for k in ('chest', 'neck', 'head', 'mouth') if counts.get(k, 0) >= 3]
            if turn < 5. or follow['chest'] < .002 or any(median[k] < .002 for k in present):
                failures.append('chest: upper body did not follow chest rotation')
        elif tag == 'root':
            error = np.linalg.norm(delta-ROOT_OFFSET, axis=1)
            record.update(target=ROOT_OFFSET, translation_error_max=float(error.max()),
                          proxy_error_max=float(np.linalg.norm(dummy-proxy-ROOT_OFFSET, axis=1).max()),
                          stationary_body_vertices=int((motion < .001).sum()))
            if max(error.max(), record['proxy_error_max']) > .003:
                failures.append('root: body did not translate uniformly')
        elif tag.startswith('FK'):
            record['angles'] = {}
            for side in SIDES:
                h, k, a = joints(rig, side)
                flex = record['angles'][side] = angle(k-h, a-k)
                if (abs(flex-float(tag[2:])) > .05 or median['foot'+side] < .30
                        or median['knee'+side] < .003 or follow['foot'+side] < .30):
                    failures.append(tag+side+': check knee flexion and lower-leg deformation')
        else:
            head = masks['head']
            record.update(smile_z=float(delta[head, 2].max(initial=0.)),
                          smile_vertices=int((motion[head] > 1.e-5).sum()),
                          outside_head_max=float(motion[~head].max(initial=0.)))
            if record['smile_z'] < .001 or record['smile_vertices'] < 3 or record['outside_head_max'] > .0003:
                failures.append('smile: check mouth motion and stray deformation')
            if key:
                error = float(np.linalg.norm(delta-expected, axis=1).max())
                record.update(native_key=key, native_smile_error=error)
                if error > 1.e-5:
                    failures.append('smile: shape differs from native smile key')
        print(path.stem, tag, 'cloth', record['cloth_max'], 'body', round(record['body_max'], 5),
              'new body/cloth pairs', record['crossings']['new'], flush=True)


if __name__ == '__main__':
    assert bpy.app.background and not bpy.context.preferences.filepaths.use_scripts_auto_execute
    args = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    names = list(dict.fromkeys(x.removesuffix('.blend') for x in args)) or list(MODELS)
    assert all(name in MODELS for name in names), (names, MODELS)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / ((names[0] if len(names) == 1 else 'report') + '.json')
    report = dict(blender=bpy.app.version_string, autoexec=False, models={}, passed=False)
    for name in names:
        path = SCENES / (name+'.blend')
        record = report['models'][name] = dict(file=path.name, failures=[])
        try:
            record['sha256'] = sha256(path.read_bytes()).hexdigest()
            check(path, record)
            if record['sha256'] != sha256(path.read_bytes()).hexdigest():
                record['failures'].append('Input changed during evaluation')
        except Exception as exc:
            traceback.print_exc()
            record['failures'].append(f'{type(exc).__name__}: {exc}')
    problems = {n: r['failures'] for n, r in report['models'].items() if r['failures']}
    report['passed'] = not problems
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print('REPORT', target, flush=True)
    assert not problems, problems
