"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/keep_check.py"""

from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
bpy.ops.wm.open_mainfile(filepath=str(root / "work/external/studio_A.blend"),
                         load_ui=False, use_scripts=False)
import character_fit as cf

cf.register()
ctx = bpy.context
settings = ctx.scene.cf_settings
settings.mode = 'KEEP'
settings.static_clothes = False
settings.include_selected = True
source = ctx.active_object
assert source.name == "studio_A"
source.location = (1.2, -.5, .11)


def array(data, attribute, width, dtype=np.float32):
    result = np.empty(width * len(data), dtype=dtype)
    data.foreach_get(attribute, result)
    return result.reshape(-1, width)


def fixture(obj):
    # The external studio mesh has no UVs, materials or shape keys.
    # Add distinctive, nonconstant test data only in memory.
    mesh = obj.data
    for name in ("Base", "Detail"):
        mesh.materials.append(bpy.data.materials.new(obj.name + name))
        uv = mesh.uv_layers.new(name=name)
        data = np.linspace(0., 1., len(mesh.loops) * 2, dtype=np.float32)
        uv.data.foreach_set("uv", data if name == "Base" else 1. - data)
    mesh.polygons.foreach_set("material_index", np.arange(len(mesh.polygons), dtype=np.int32) % 2)
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Offset")
    key.data[0].co.y -= .002
    key.value = .25
    obj.vertex_groups.new(name="Mask").add([0], .41, 'REPLACE')
    mesh.update()


def snapshot(obj):
    mesh = obj.data
    return (array(mesh.vertices, "co", 3).tobytes(),
            array(mesh.loops, "vertex_index", 1, np.int32).tobytes(),
            array(mesh.polygons, "loop_total", 1, np.int32).tobytes(),
            array(mesh.polygons, "material_index", 1, np.int32).tobytes(),
            tuple(mesh.materials),
            tuple((layer.name, array(layer.data, "uv", 2).tobytes()) for layer in mesh.uv_layers),
            tuple((key.name, key.value, array(key.data, "co", 3).tobytes())
                  for key in mesh.shape_keys.key_blocks),
            obj.vertex_groups["Mask"].weight(0))


def weight_check(obj, rig):
    names = {b.name for b in rig.data.bones if b.use_deform}
    deform = {g.index for g in obj.vertex_groups if g.name in names}
    mass = [sum(g.weight for g in v.groups if g.group in deform) for v in obj.data.vertices]
    assert np.allclose(mass, 1., atol=1e-6, rtol=0.)
    assert obj.parent == rig and len(obj.modifiers) == 1
    assert obj.modifiers[0].object == rig and obj.modifiers[0].use_deform_preserve_volume


def evaluated(obj):
    ctx.view_layer.update()
    return array(obj.evaluated_get(ctx.evaluated_depsgraph_get()).data.vertices, "co", 3)


# Small independent patch near the left hand, with a different object origin.
fixture(source)
mesh = bpy.data.meshes.new("Patch")
mesh.from_pydata([(-.004, 0., 0.), (.004, 0., 0.), (.004, 0., .008), (-.004, 0., .008)],
                 [], [(0, 1, 2), (0, 2, 3)])
part = bpy.data.objects.new("Glove", mesh)
ctx.collection.objects.link(part)
part.location = source.location + max(source.data.vertices, key=lambda v: v.co.x).co
fixture(part)
ctx.view_layer.update()
originals = [source, part]
baseline = [snapshot(o) for o in originals]
prior = None
for repetition in range(2):
    for obj in ctx.selected_objects:
        obj.select_set(False)
    for obj in originals:
        obj.select_set(True)
    ctx.view_layer.objects.active = source
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    rig = ctx.active_object
    assert rig == settings.last_rig and rig["cf_mode"] == 'KEEP'
    body = rig["cf_body"]
    glove, = [o for o in rig.children if o.get("cf_result") and o != body]
    if prior:
        assert rig != prior and body.data != prior["cf_body"].data
        assert prior["cf_body"].hide_get() and not prior["cf_visible"]
    prior = rig
    results = [body, glove]
    for index, (src, dup) in enumerate(zip(originals, results)):
        assert src.data != dup.data and src.data.shape_keys != dup.data.shape_keys
        assert snapshot(src) == baseline[index] == snapshot(dup)
        assert len(src.modifiers) == 0 and len(src.vertex_groups) == 1
        assert src.parent is None and src.hide_get() and src.hide_render
        assert not dup.hide_get() and not dup.hide_render
        np.testing.assert_allclose(src.matrix_world, dup.matrix_world, atol=1e-6)
        weight_check(dup, rig)

    # Verify transferred accessory weights affect the evaluated geometry.
    rest = evaluated(glove)
    ik = rig.pose.bones["hand_ik.L"]
    goal = ik.matrix.copy()
    goal.translation += Vector((-.023, 0., .035))
    ik.matrix = goal
    move = np.linalg.norm(evaluated(glove) - rest, axis=1)
    assert move.min() > .01, move
    for on in (False, True, False):
        assert bpy.ops.character_fit.show() == {'FINISHED'}
        ctx.view_layer.update()
        assert bool(rig["cf_visible"]) == on
        assert all(o.hide_get() == on and o.hide_render == on for o in originals)
        assert all(o.hide_get() != on and o.hide_render != on for o in results)
        assert rig.visible_get() == on
    print("KEEP OK", repetition, rig.name, len(body.data.vertices), move.tolist())

cf.unregister()
