"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/costume_hands.py"""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from character_fit import bend, costume_hands, costume_skin, details, fitting, pipeline, rig, skin
from character_fit.costume_landmarks import detect_costume


def artist_error(path, bones):
    # Only this measurement reads ground truth. The algorithm receives GLB geometry.
    reference = ROOT / "work/mmd/reference" / (path.stem + ".npz")
    if not reference.exists():
        return
    with np.load(reference) as data:
        expected = dict(zip(data["names"], data["bones"]))
    errors = []
    for side, prefix in ((".L", "左"), (".R", "右")):
        for i, key in enumerate("親人中薬小", 1):
            for j, number in enumerate("０１２先" if i == 1 else "１２３先", 1):
                point = bones[f"finger{i}-{min(j, 3)}" + side][int(j == 4)]
                errors.append(np.linalg.norm(np.array(point) - expected[prefix + key + "指" + number]))
    return np.array(errors) * 1000


def sample(obj):
    bpy.context.view_layer.update()
    return pipeline._points(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))


def check(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    ctx = bpy.context
    source, = [o for o in ctx.scene.objects if o.type == 'MESH']
    assert not source.vertex_groups and not source.find_armature()
    points = pipeline._points(source)
    mesh = source.data
    faces = [poly.vertices[:] for poly in mesh.polygons]
    materials = [slot.name for slot in source.material_slots]
    labels = np.zeros(len(points), dtype=np.int32)
    labels[np.array(faces)] = np.array([p.material_index for p in mesh.polygons])[:, None]
    edges = np.array([e.vertices[:] for e in mesh.edges])
    joints = detect_costume(points, materials, labels)
    template = fitting.load_template()
    fitted, bones, _ = fitting.fit(template, points, faces, joints, 4)
    initial = artist_error(path, bones)
    hands = costume_hands.refine(points, materials, labels, joints, bones, faces)
    assert len(hands) == 2
    final = artist_error(path, bones)
    print("HANDS", path.name, "vertices", [len(hand[0]) for hand in hands.values()])
    if initial is not None:
        print("40 joint and tip errors (mm): before/after", initial.mean(), final.mean(),
              "p95", np.percentile(final, 95), "worst", final.max())
        assert final.mean() < initial.mean() and final.mean() < 10
    target, _ = rig.generate(ctx, joints, ctx.collection)
    extra = details.add_details(ctx, target, joints, bones, ctx.collection)
    rows = bend.adjust(fitted, skin.weights(template, fitted, target, extra), target)
    rows = skin.transfer(fitted, template["faces"], rows, points)
    costume_skin.adjust(points, materials, labels, joints, rows, target, native_face=True, edges=edges)
    costume_hands.adjust(points, rows, hands)
    assert all(min(r.values()) > 0. and abs(sum(r.values()) - 1.) < 1.e-6 for r in rows)
    skin.bind(source, target, rows)
    rest = sample(source)
    external = np.ones(len(points), dtype=bool)
    for ids, *_ in hands.values():
        external[ids] = False
    for side, (ids, owners, chains, _, _) in hands.items():
        mask = np.zeros(len(rest), dtype=bool)
        mask[ids] = True
        a, b = edges[mask[edges].all(axis=1)].T
        lengths = np.linalg.norm(rest[a] - rest[b], axis=1)
        valid = lengths > .0005
        for digit, name in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            keys = [f"CF-{name}.{k:02}" + side for k in range(1, 4)]
            for key in keys:
                assert any(rows[i].get(key, 0.) > .5 for i in ids[owners == digit]), key
            controls = [target.pose.bones[k] for k in keys]
            for pb in controls:
                pb.matrix_basis = Matrix.Rotation(.45, 4, "X")
            posed = sample(source)
            delta = np.linalg.norm(posed - rest, axis=1)
            stretch = np.linalg.norm(posed[a] - posed[b], axis=1)[valid] / lengths[valid]
            assert stretch.min() > .25 and stretch.max() < 2., (path, name, side)
            own = delta[ids[owners == digit]].max()
            stray = delta[ids[(owners >= 0) & (owners != digit)]].max()
            print("CURL", name+side, "own/others/outside (mm)", *(round(x*1000, 3)
                  for x in (own, stray, delta[external].max())))
            assert own > .01 and stray < .0001 and delta[external].max() < .0001
            for pb in controls:
                pb.matrix_basis = Matrix.Identity(4)
        assert np.abs(sample(source) - rest).max() < 1.e-4


assert bpy.app.background
fixtures = sorted((ROOT / "MMD实测/GLB").glob("*.glb"))
assert fixtures
for path in fixtures:
    check(path)
print("COSTUME HANDS OK", len(fixtures))
