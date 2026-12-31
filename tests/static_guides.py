"""blender -b -t 2 --factory-startup --disable-autoexec --python-exit-code 1 -P tests/static_guides.py"""
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import ROOT, array, load

sys.path.insert(0, str(ROOT))
import character_fit as cf


def make_panel():
    """A separate, selected garment with its own origin, orientation, scale and UVs."""
    mesh = bpy.data.meshes.new("Separate panel")
    mesh.from_pydata([(-.02, 0., 0.), (.03, 0., 0.), (.025, .005, .09), (-.03, .004, .08)],
                     [], [(0, 1, 2), (0, 2, 3)])
    mesh.materials.append(bpy.data.materials.new("Separate fabric"))
    uv = mesh.uv_layers.new(name="Fabric UV")
    uv.data.foreach_set("uv", np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], dtype=np.float32))
    mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = (.064, -.09, .625)
    obj.rotation_euler = (.16, -.07, .2)
    obj.scale = (.8, 1.3, 1.1)
    obj.shape_key_add(name="Basis")
    pleat = obj.shape_key_add(name="Pleat", from_mix=False)
    pleat.data[2].co.y += .012
    pleat.value = .4
    # A live driver must survive on the panel but disappear from its copy.
    pleat.driver_add("value").driver.expression = "0.4"
    obj.select_set(True)
    bpy.context.view_layer.update()
    return obj


def snapshot(obj):
    mesh = obj.data
    assert not obj.parent and not obj.constraints and not obj.modifiers and not obj.vertex_groups
    assert not obj.animation_data and not mesh.animation_data
    keys = mesh.shape_keys.key_blocks
    anim = mesh.shape_keys.animation_data
    drivers = tuple((f.data_path, f.driver.expression, f.driver.is_valid)
                    for f in anim.drivers) if anim else ()
    return (mesh, mesh.shape_keys, drivers, obj.matrix_world.copy(), tuple(mesh.materials),
            array(mesh.vertices, "co", 3).tobytes(),
            array(mesh.loops, "vertex_index", dtype=np.int32).tobytes(),
            array(mesh.polygons, "loop_total", dtype=np.int32).tobytes(),
            array(mesh.polygons, "material_index", dtype=np.int32).tobytes(),
            tuple((uv.name, array(uv.data, "uv", 2).tobytes()) for uv in mesh.uv_layers),
            tuple((key.name, key.value, array(key.data, "co", 3).tobytes()) for key in keys))


def world(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    matrix = np.array(evaluated.matrix_world)
    return array(evaluated.data.vertices, "co", 3) @ matrix[:3, :3].T + matrix[:3, 3]


def exercise(rig, body, stationary):
    """Check both the root control and the entire armature in evaluated world space."""
    rest = {obj: world(obj) for obj in (body, *stationary)}
    for target in (rig.pose.bones["root"], rig):
        start = target.location.copy()
        target.location += Vector((.037, -.023, .049))
        rig.update_tag()
        bpy.context.view_layer.update()
        moved = np.linalg.norm(world(body) - rest[body], axis=1)
        assert np.median(moved) > .03, (target.name, moved.max())
        drift = [np.linalg.norm(world(obj) - rest[obj], axis=1).max() for obj in stationary]
        print(target.name, "body median mm", np.median(moved) * 1000,
              "max cloth drift mm", max(drift) * 1000, flush=True)
        assert max(drift) < 1e-6, (target.name, drift)
        target.location = start
        rig.update_tag()
        bpy.context.view_layer.update()
        np.testing.assert_allclose(world(body), rest[body], atol=1e-5, rtol=0)


def check(include):
    ctx = bpy.context
    source = load("桑多涅")
    panel = make_panel()
    settings = ctx.scene.cf_settings
    assert settings.mode == 'AUTO' and settings.static_clothes and not settings.include_selected
    if include:
        settings.include_selected = True
    assert ctx.active_object == source and set(ctx.selected_objects) == {source, panel}
    driver, = panel.data.shape_keys.animation_data.drivers
    assert driver.driver.is_valid
    before = snapshot(source), snapshot(panel)
    panel_world = world(panel)
    assert bpy.ops.character_fit.guides() == {'FINISHED'}
    group = settings.guides
    assert group["cf_source"] == source and len(group.objects) == 25
    guides = {o["cf_key"]: o for o in group.objects}
    assert set(guides) == set(cf.pipeline.KEYS)
    assert not source.select_get() and not panel.select_get()
    # Only the marker remains selected. Manual generation must remember the
    # original selection and the include_selected setting from calibration.
    marker = guides["knee.L"]
    marker.location.z += .003
    marker.select_set(True)
    ctx.view_layer.objects.active = marker
    ctx.view_layer.update()
    goal = marker.matrix_world.translation.copy()
    assert bpy.ops.character_fit.build(manual=True) == {'FINISHED'}
    ctx.view_layer.update()
    rig = settings.last_rig
    assert rig == ctx.active_object and rig["cf_manual"] and not settings.guides
    assert rig["cf_src_0"] == source and rig.get("cf_src_1") == (panel if include else None)
    actual = rig.matrix_world @ rig.data.bones["DEF-shin.L"].head_local
    assert (actual - goal).length < 1e-5, (actual, goal)
    body, garment = rig["cf_body"], rig["cf_cloth_0"]
    assert body.parent == rig and body.data != source.data
    assert any(m.type == 'ARMATURE' and m.object == rig for m in body.modifiers)
    # The retained indices refer to the original GLB, not the compacted skin.
    ids = array(body.data.attributes["CF_SourceIndex"].data, "value", dtype=np.int32)
    kept = ids >= 0
    assert ids.min() >= -1 and ids.max() < len(source.data.vertices) and kept.any()
    np.testing.assert_array_equal(array(body.data.vertices, "co", 3)[kept],
                                  array(source.data.vertices, "co", 3)[ids[kept]])
    assert garment.data not in (body.data, source.data)
    garment_ids = array(garment.data.attributes["CF_SourceIndex"].data, "value", dtype=np.int32)
    assert garment_ids.min() >= 0 and garment_ids.max() < len(source.data.vertices)
    np.testing.assert_array_equal(array(garment.data.vertices, "co", 3),
                                  array(source.data.vertices, "co", 3)[garment_ids])
    cloth = [garment]
    if include:
        copy = rig["cf_cloth_1"]
        assert copy != panel and copy.data != panel.data
        assert "CF_SourceIndex" not in copy.data.attributes
        np.testing.assert_allclose(world(copy), panel_world, atol=1e-6, rtol=0)
        assert tuple(copy.data.materials) == tuple(panel.data.materials)
        np.testing.assert_array_equal(array(copy.data.uv_layers[0].data, "uv", 2),
                                      array(panel.data.uv_layers[0].data, "uv", 2))
        cloth.append(copy)
    assert rig["cf_cloth_count"] == len(cloth) and not rig.get("cf_cloth_" + str(len(cloth)))
    for obj, original in zip(cloth, (source, panel)):
        assert obj.type == 'MESH' and len(obj.data.polygons)
        assert not obj.parent and not obj.constraints and not obj.modifiers and not obj.vertex_groups
        assert not obj.animation_data and not obj.data.animation_data
        keys = obj.data.shape_keys
        assert keys and keys != original.data.shape_keys and keys != body.data.shape_keys
        assert keys.key_blocks.keys() == original.data.shape_keys.key_blocks.keys()
        assert not keys.animation_data
    exercise(rig, body, cloth if include else [garment, panel])
    for iteration, visible in enumerate((True, False, True, False)):
        if iteration:
            assert bpy.ops.character_fit.show() == {'FINISHED'}
            ctx.view_layer.update()
        assert ctx.active_object == (rig if visible else source)
        assert rig.visible_get() == bool(rig["cf_visible"]) == visible
        for obj in (body, *cloth):
            assert obj.visible_get() == visible and obj.hide_render != visible, obj.name
        for obj, hidden in ((source, visible), (panel, include and visible)):
            assert obj.visible_get() != hidden and obj.hide_render == hidden, obj.name
    assert (snapshot(source), snapshot(panel)) == before
    print("STATIC GUIDES OK", "include_selected", include,
          "stationary vertices", [len(obj.data.vertices) for obj in cloth], flush=True)


if __name__ == "__main__":
    assert bpy.app.background and "--factory-startup" in sys.argv and "--disable-autoexec" in sys.argv
    cf.register()
    try:
        for include in (False, True):
            check(include)
    finally:
        cf.unregister()
    print("STATIC GUIDES PASSED", flush=True)
