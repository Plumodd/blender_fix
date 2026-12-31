"""blender -b --factory-startup --disable-autoexec -t 1 --python-exit-code 1 -P tests/static_marks.py"""
from collections import Counter
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector
import numpy as np


sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import ROOT, array

sys.path.insert(0, str(ROOT))
import character_fit as cf


CTX = bpy.context
TAG = "CF_Garment"


def mark(source, chosen):
    """Use the actual operator on a face selection, including both cut boundaries."""
    assert CTX.active_object == source and CTX.mode == 'OBJECT'
    assert bpy.ops.object.mode_set(mode='EDIT') == {'FINISHED'}
    bpy.ops.mesh.select_mode(type='FACE')
    bpy.ops.mesh.select_all(action='DESELECT')
    bm = bmesh.from_edit_mesh(source.data)
    for i, face in enumerate(bm.faces):
        if chosen[i]:
            face.select_set(True)
    bmesh.update_edit_mesh(source.data, loop_triangles=False, destructive=False)
    assert bpy.ops.character_fit.garment_mark(action='STATIC') == {'FINISHED'}
    assert bpy.ops.object.mode_set(mode='OBJECT') == {'FINISHED'}
    layer = source.data.attributes[TAG]
    assert (layer.domain, layer.data_type) == ('FACE', 'INT')
    np.testing.assert_array_equal(array(layer.data, "value", dtype=np.int32), chosen.astype(np.int32))


def snapshot(obj):
    mesh = obj.data
    return (mesh, tuple(mesh.materials), obj.matrix_world.copy(), obj.parent,
            tuple(mesh.attributes.keys()), tuple(obj.vertex_groups.keys()), tuple(obj.modifiers.keys()),
            array(mesh.vertices, 'co', 3).tobytes(),
            array(mesh.edges, 'vertices', 2, np.int32).tobytes(),
            array(mesh.loops, 'vertex_index', dtype=np.int32).tobytes(),
            array(mesh.polygons, 'loop_total', dtype=np.int32).tobytes(),
            array(mesh.polygons, 'material_index', dtype=np.int32).tobytes(),
            tuple(array(mesh.attributes[name].data, 'value', dtype=np.int32).tobytes()
                  for name in (TAG, "CF_SourceIndex") if name in mesh.attributes))


def check_part(source, part, chosen):
    """Match oriented face loops, including duplicates, without assuming output order."""
    mesh = part.data
    assert mesh != source.data and TAG not in mesh.attributes
    assert tuple(mesh.materials) == tuple(source.data.materials)
    mapping = mesh.attributes["CF_SourceIndex"]
    assert (mapping.domain, mapping.data_type) == ('POINT', 'INT')
    ids = array(mapping.data, "value", dtype=np.int32)
    assert len(ids) == len(np.unique(ids)) == len(mesh.vertices)
    assert ids.min() >= 0 and ids.max() < len(source.data.vertices)
    np.testing.assert_array_equal(array(mesh.vertices, 'co', 3), array(source.data.vertices, 'co', 3)[ids])
    expected = Counter(tuple(p.vertices) for p in source.data.polygons if chosen[p.index])
    actual = Counter(tuple(ids[v] for v in p.vertices) for p in mesh.polygons)
    assert actual == expected, (part.name, len(actual), len(expected))
    assert set(ids) == {v for face in expected for v in face}
    return set(ids)


def world(obj):
    evaluated = obj.evaluated_get(CTX.evaluated_depsgraph_get())
    matrix = np.asarray(evaluated.matrix_world)
    return array(evaluated.data.vertices, 'co', 3) @ matrix[:3, :3].T + matrix[:3, 3]


def check_motion(rig, body, cloth):
    assert body.parent == rig
    mod, = [m for m in body.modifiers if m.type == 'ARMATURE']
    assert mod.object == rig and mod.show_viewport and mod.use_vertex_groups
    deform = {bone.name for bone in rig.data.bones if bone.use_deform}
    groups = {g.index for g in body.vertex_groups if g.name in deform}
    mass = [sum(g.weight for g in v.groups if g.group in groups) for v in body.data.vertices]
    np.testing.assert_allclose(mass, 1., rtol=0., atol=1.e-6)
    assert not cloth.parent and not cloth.modifiers and not cloth.constraints and not cloth.vertex_groups
    rest, still = world(body), world(cloth)
    root = rig.pose.bones["root"]
    start = root.location.copy()
    root.location += Vector((.031, -.022, .042))
    rig.update_tag()
    CTX.view_layer.update()
    travel = np.linalg.norm(world(body) - rest, axis=1)
    drift = np.linalg.norm(world(cloth) - still, axis=1)
    assert np.median(travel) > .03 and drift.max() < 1.e-6
    root.location = start
    rig.update_tag()
    CTX.view_layer.update()
    np.testing.assert_allclose(world(body), rest, atol=1.e-5, rtol=0.)
    print("ROOT motion (mm): body median", np.median(travel)*1000, "cloth max", drift.max()*1000)


def scene_state():
    stores = ("objects", "collections", "armatures", "meshes", "materials", "texts", "shape_keys")
    return (CTX.mode, CTX.active_object, CTX.scene.cf_settings.last_rig,
            tuple(frozenset(x.as_pointer() for x in getattr(bpy.data, k)) for k in stores),
            {o.name: (o.hide_get(), o.hide_render, o.select_get()) for o in CTX.view_layer.objects})


def check():
    settings = CTX.scene.cf_settings
    assert settings.mode == 'AUTO' and settings.static_clothes and not settings.include_selected
    source = CTX.active_object
    assert source.name == "studio_A" and not source.vertex_groups and not source.modifiers
    if not source.material_slots:
        source.data.materials.append(bpy.data.materials.new("Studio single material"))
    assert len(source.material_slots) == 1 and TAG not in source.data.attributes
    n = len(source.data.polygons)
    marked = np.zeros(n, dtype=bool)
    marked[[0, 1, 2, n // 2, n // 2 + 1, n - 1]] = True
    mark(source, marked)
    original = snapshot(source)
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    CTX.view_layer.update()
    rig = CTX.active_object
    assert rig == settings.last_rig and rig["cf_src_0"] == source and rig["cf_static_clothes"]
    assert rig["cf_mode"] == 'KEEP' and rig["cf_cloth_count"] == 1
    assert rig["cf_cloth_faces"] == marked.sum() and not rig.get("cf_cloth_1")
    body, cloth = rig["cf_body"], rig["cf_cloth_0"]
    assert cloth["cf_static"] and cloth["cf_original"] == source and body.data != cloth.data
    body_ids = check_part(source, body, ~marked)
    cloth_ids = check_part(source, cloth, marked)
    assert body_ids & cloth_ids, "The test needs vertices shared across the cut"
    print("SPLIT", n, "source faces,", len(body.data.polygons), "body,", len(cloth.data.polygons),
          "cloth,", len(body_ids & cloth_ids), "shared source vertices", flush=True)
    check_motion(rig, body, cloth)
    assert snapshot(source) == original
    assert bpy.ops.character_fit.show() == {'FINISHED'}
    CTX.view_layer.update()
    assert CTX.active_object == source and source.visible_get() and not rig["cf_visible"]

    # A rejected second build must leave both the source and the prior complete result intact.
    mark(source, np.ones(n, dtype=bool))
    watched = (source, body, cloth)
    before = scene_state(), tuple(map(snapshot, watched))
    try:
        status = bpy.ops.character_fit.build()
    except RuntimeError as exc:
        assert "所有面都标成了服装" in str(exc), str(exc)
    else:
        assert status == {'CANCELLED'}, status
    CTX.view_layer.update()
    assert (scene_state(), tuple(map(snapshot, watched))) == before
    assert bpy.ops.character_fit.show() == {'FINISHED'}
    CTX.view_layer.update()
    assert CTX.active_object == rig and rig.visible_get() and body.visible_get() and cloth.visible_get()
    check_motion(rig, body, cloth)
    print("STATIC MARKS PASSED: manual split, source correspondence, pose, all-face rollback and reuse.")


if __name__ == "__main__":
    assert bpy.app.background and "--factory-startup" in sys.argv and "--disable-autoexec" in sys.argv
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "work/external/studio_A.blend"),
                             load_ui=False, use_scripts=False)
    cf.register()
    try:
        check()
    finally:
        cf.unregister()
