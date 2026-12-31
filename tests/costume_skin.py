"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/costume_skin.py"""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from character_fit import bend, costume, costume_skin, details, fitting, pipeline, rig, skin
from character_fit.costume_landmarks import detect_costume


def ids(mesh, attr, count):
    a = np.empty(count, dtype=np.int32)
    mesh.foreach_get(attr, a)
    return a


def coordinates(obj):
    bpy.context.view_layer.update()
    return pipeline._points(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))


def check(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    source, = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    mesh = source.data
    assert not source.vertex_groups and not source.find_armature()
    points = pipeline._points(source)
    edges = ids(mesh.edges, 'vertices', 2 * len(mesh.edges)).reshape(-1, 2)
    faces = [poly.vertices[:] for poly in mesh.polygons]
    materials = [mat.name for mat in mesh.materials]
    labels = np.zeros(len(points), dtype=int)
    loops = ids(mesh.loops, 'vertex_index', len(mesh.loops))
    labels[loops] = np.repeat(ids(mesh.polygons, "material_index", len(faces)),
                              ids(mesh.polygons, "loop_total", len(faces)))
    joints = detect_costume(points, materials, labels)
    template = fitting.load_template()
    fitted, bones, _ = fitting.fit(template, points, faces, joints, 4)
    profile = costume.Profile.prepare(source, points, faces, joints, bones)
    assert profile.face
    context = bpy.context
    target, _ = rig.generate(context, joints, context.collection)
    extra = details.add_details(context, target, joints, bones, context.collection)
    rows = bend.adjust(fitted, skin.weights(template, fitted, target, extra), target)
    projected = skin.transfer(fitted, template["faces"], rows, points)
    categories = np.array([costume_skin._category(name) for name in materials])[labels]
    fixed = np.isin(categories, ("head", "face", "cape", "eye"))
    before = sum(any(s.startswith(("DEF-hand", "DEF-forearm", "DEF-upper_arm", "DEF-thigh",
                                   "DEF-shin", "DEF-foot", "DEF-toe")) for s in projected[i])
                 for i in np.flatnonzero(fixed))
    result = profile.apply(source, points, projected, target)
    assert all(row and min(row.values()) >= 0 and abs(sum(row.values()) - 1.) < 1e-6 for row in result)
    for i in np.flatnonzero(fixed):
        kind = categories[i]
        name = ("DEF-CF-eye" + (".L" if points[i, 0] >= joints["head"][0] else ".R")
                if kind == "eye" else "DEF-spine.003" if kind == "cape" else "DEF-spine.006")
        assert result[i] == {name: 1.}
    for i in np.flatnonzero(categories == "shoe"):
        assert all(k.startswith(("DEF-shin", "DEF-foot", "DEF-toe")) for k in result[i])
    shoes = categories == "shoe"
    a, b = edges[shoes[edges].all(axis=1)].T
    wrong = sum(next(iter(result[i])).split(".")[1] != next(iter(result[j])).split(".")[1]
                for i, j in zip(a, b))
    assert not wrong, (path, wrong)
    skin.bind(source, target, result)
    rest = coordinates(source)
    pose = target.pose.bones
    print("COSTUME", path.stem, len(points), "fixed", fixed.sum(), "cross before", before)
    for control, translation in (("hand_ik.L", (-.08, -.13, .12)), ("foot_ik.R", (0., .14, .30)),
                                 ("head", None)):
        pb = pose[control]
        transform = pb.matrix.copy()
        if translation:
            transform.translation += Vector(translation)
        else:
            transform = transform @ Matrix.Rotation(.58, 4, 'Y')
        pb.matrix = transform
        deformed = coordinates(source)
        shift = np.linalg.norm(deformed - rest, axis=1)
        if translation:
            assert shift[fixed].max() < .0002, (control, shift[fixed].max())
        else:
            assert shift[categories == "head"].max() > .025
            assert shift[categories == "cape"].max(initial=0.) < .0002
        if control == "foot_ik.R":
            below = points[:, 2] < joints["knee.R"][2]
            lower = below & np.isin(categories, ("leg", "body", "shoe"))
            assert shift[lower].max() > .12
        edge_jump = np.linalg.norm((deformed - rest)[edges[:, 0]] -
                                   (deformed - rest)[edges[:, 1]], axis=1)
        edge_delta = edge_jump - np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
        labels_per_edge = labels[edges[:, 0]]
        worst = [(materials[i], round(float(edge_delta[labels_per_edge == i].max()), 3))
                 for i in np.unique(labels_per_edge)]
        print("POSE", control, "max movement", round(shift.max(), 4),
              "max excess edge jump", sorted(worst, key=lambda a: -a[1])[:7])
        for label in np.unique(labels_per_edge[edge_delta > .015]):
            ta = np.flatnonzero(labels_per_edge == label)
            ix = ta[edge_delta[ta].argmax()]
            print("WORST", materials[label], np.round(edge_delta[ix], 4), [
                (points[i].round(3).tolist(), {k: round(v, 3) for k, v in result[i].items() if v > .01})
                for i in edges[ix]])
        pb.matrix_basis = Matrix.Identity(4)
        context.view_layer.update()


samples = sorted((ROOT / "MMD实测/GLB").glob("*.glb"))
assert samples, "Provide GLB samples in MMD实测/GLB"
for sample in samples:
    check(sample)
print("COSTUME SKIN OK", len(samples))
