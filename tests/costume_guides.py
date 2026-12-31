"""blender -b -t 3 --factory-startup --disable-autoexec --python-exit-code 1 -P tests/costume_guides.py"""
from math import radians
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import ROOT, array, load
from knee_audit import Geometry
from knee_drivers import coordinates, flexion, validate_keys
from mmd_acceptance import verify_mesh

sys.path.insert(0, str(ROOT))
import character_fit as cf


def snapshot(source):
    """Keep an independent in-memory copy of artist data, including every morph."""
    mesh = source.data
    assert not source.parent and not source.vertex_groups and not source.modifiers
    assert not source.animation_data and not mesh.shape_keys.animation_data
    return (mesh, mesh.shape_keys, source.matrix_world.copy(), tuple(mesh.materials),
            array(mesh.vertices, "co", 3).tobytes(),
            array(mesh.loops, "vertex_index", dtype=np.int32).tobytes(),
            array(mesh.polygons, "loop_total", dtype=np.int32).tobytes(),
            array(mesh.polygons, "material_index", dtype=np.int32).tobytes(),
            tuple((uv.name, array(uv.data, "uv", 2).tobytes()) for uv in mesh.uv_layers),
            tuple((key.name, key.value, array(key.data, "co", 3).tobytes())
                  for key in mesh.shape_keys.key_blocks))


def exercise(rig, body, geometry):
    """Verify the edited knees still drive the rebuilt surfaces independently."""
    def evaluate():
        rig.update_tag()
        bpy.context.view_layer.update()
        return coordinates(body)

    rest = evaluate()
    keys = {s: validate_keys(rig, body, s, legacy=False) for s in (".L", ".R")}
    for side, other in ((".L", ".R"), (".R", ".L")):
        blocks, _, contact, _ = keys[side]
        opposite, _, other_contact, _ = keys[other]
        master = rig.pose.bones["thigh_parent" + side]
        shin = rig.pose.bones["shin_fk" + side]
        switch, original = master["IK_FK"], shin.matrix_basis.copy()
        neutral = flexion(rig, side, "DEF-", rest=True)
        master["IK_FK"] = 1.
        shin.matrix_basis = Matrix.Rotation(radians(120. - neutral), 4, 'X')
        moved = evaluate()
        assert abs(flexion(rig, side) - 120.) < .005
        assert abs(sum(k.value for k in blocks) - 1.) < 1e-4 and contact.value < 1e-4
        shin.matrix_basis = shin.matrix_basis @ Matrix.Rotation(radians(8.), 4, 'Y')
        twisted = evaluate()
        assert contact.value > .6 and abs(sum(k.value for k in blocks) - 1.) < 1e-4
        assert max(k.value for k in opposite + [other_contact]) < 1e-6
        for points in (moved, twisted):
            delta = np.linalg.norm(points - rest, axis=1)
            assert delta[geometry.patch_vertices[side] & ~geometry.kept].max() > .002
            assert delta[geometry.patch_vertices[other]].max() < 1e-5
        print(side, "120 deg FK, 8 deg twist, contact", contact.value, flush=True)
        master["IK_FK"], shin.matrix_basis = switch, original
        assert np.max(np.abs(evaluate() - rest)) < 1e-5


def check():
    ctx = bpy.context
    source = load("桑多涅")
    settings = ctx.scene.cf_settings
    assert settings.mode == 'AUTO' and settings.knee_rings and source.visible_get()
    settings.static_clothes = False
    before = snapshot(source)
    assert bpy.ops.character_fit.guides() == {'FINISHED'}
    group = settings.guides
    assert group["cf_source"] == source and group["cf_method"] == 'LABELS'
    assert len(group.objects) == 25 and not source.select_get()
    guides = {o["cf_key"]: o for o in group.objects}
    assert set(guides) == set(cf.pipeline.KEYS)
    assert all(o.type == 'EMPTY' and o.hide_render for o in group.objects)
    session = group["cf_session"]
    # Opposite directions catch mistaken mirroring or reuse of the automatic fit.
    targets = {}
    for side, dz in ((".L", .003), (".R", -.003)):
        marker = guides["knee" + side]
        targets[side] = marker.matrix_world.translation + Vector((0., 0., dz))
        marker.location.z += dz
        marker.select_set(True)
        ctx.view_layer.objects.active = marker
    ctx.view_layer.update()
    assert bpy.ops.character_fit.build(manual=True) == {'FINISHED'}
    ctx.view_layer.update()
    rig = settings.last_rig
    assert rig == ctx.active_object and rig.type == 'ARMATURE' and rig["cf_manual"]
    assert rig["cf_method"] == 'LABELS' and rig["cf_mode"] == 'COSTUME'
    assert rig["cf_src_0"] == source and source.hide_get() and source.hide_render
    assert not settings.guides and not any(o.get("cf_session") == session
                                           for store in (bpy.data.collections, bpy.data.objects)
                                           for o in store)
    for side, target in targets.items():
        for prefix in ("DEF-", "ORG-"):
            actual = rig.matrix_world @ rig.data.bones[prefix + "shin" + side].head_local
            error = (actual - target).length
            print(prefix + "shin" + side, "target Z (mm)", target.z * 1000,
                  "3D error (mm)", error * 1000, flush=True)
            assert error < 1e-5, (side, target, actual)

    body = rig["cf_body"]
    assert body.parent == rig and body.data != source.data
    assert any(m.type == 'ARMATURE' and m.object == rig for m in body.modifiers)
    geometry = Geometry(source, body, rig)
    stats = verify_mesh(source, body, rig, geometry)
    assert stats["cf_knee_strips"] == 4 and all(stats["sampled_knee_vertices"].values())
    print("Manual costume mesh", stats, flush=True)
    exercise(rig, body, geometry)
    for show_result in (False, True, False):
        assert bpy.ops.character_fit.show() == {'FINISHED'}
        ctx.view_layer.update()
        assert ctx.active_object == (rig if show_result else source)
        assert rig.visible_get() == body.visible_get() == bool(rig["cf_visible"]) == show_result
        assert source.visible_get() == body.hide_render == (not show_result)
        assert source.hide_render == show_result
    assert snapshot(source) == before


if __name__ == "__main__":
    assert bpy.app.background and "--factory-startup" in sys.argv and "--disable-autoexec" in sys.argv
    cf.register()
    try:
        check()
    finally:
        cf.unregister()
    print("COSTUME GUIDES PASSED", flush=True)
