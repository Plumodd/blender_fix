"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/native_face.py

Pass -- --fixtures-only to skip optional local MMD GLB integration tests.
"""
from pathlib import Path
import sys

import bpy
import numpy as np


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from character_fit.native_face import connect, plan

ctx = bpy.context
props = ("blink.L", "blink.R", "smile", "jaw_open")


def new_rig():
    rig = bpy.data.objects.new("Face test", bpy.data.armatures.new("Face test"))
    ctx.scene.collection.objects.link(rig)
    ctx.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    head = rig.data.edit_bones.new("DEF-spine.006")
    head.tail = (0, 0, 1)
    control = rig.data.edit_bones.new("CF-face")
    control.parent, control.tail = head, (0, 1, 0)
    control.use_deform = False
    bpy.ops.object.mode_set(mode='OBJECT')
    for prop in props:
        rig.pose.bones["CF-face"][prop] = 0.
    return rig


def duplicate(src, rig):
    dup = src.copy()
    dup.data = src.data.copy()
    ctx.scene.collection.objects.link(dup)
    assert dup.data.shape_keys != src.data.shape_keys
    world = src.matrix_world.copy()
    dup.parent, dup.matrix_world = rig, world
    group = dup.vertex_groups.new(name="DEF-spine.006")
    group.add(list(range(len(dup.data.vertices))), 1., 'REPLACE')
    mod = dup.modifiers.new("Skin", 'ARMATURE')
    mod.object = rig
    mod.use_deform_preserve_volume = True
    ctx.view_layer.update()
    return dup


def fixture():
    mesh = bpy.data.meshes.new("Face fixture")
    mesh.from_pydata([(-1, 0, 1), (1, 0, 1), (0, 0, 0)], [], [(0, 1, 2)])
    src = bpy.data.objects.new(mesh.name, mesh)
    ctx.scene.collection.objects.link(src)
    src.shape_key_add(name="Basis")
    for name, vertex in (("にやり", 2), ("まばたき", 0), ("あ", 2), ("無関係", 2)):
        src.shape_key_add(name=name, from_mix=False).data[vertex].co.z += .2
    return src


def conflicts():
    rig, src = new_rig(), fixture()
    mapping = plan(src)
    assert mapping["blink.L"] == mapping["blink.R"] == "まばたき"
    keys = src.data.shape_keys
    keys.key_blocks["無関係"].keyframe_insert(data_path="value", frame=1)
    assert plan(src) == mapping
    body = duplicate(src, rig)
    assert connect(body, rig, mapping) == mapping
    out = body.data.shape_keys
    assert out.animation_data.action == keys.animation_data.action
    assert len(out.animation_data.drivers) == 3 and not keys.animation_data.drivers
    face = rig.pose.bones["CF-face"]
    face["blink.L"], face["blink.R"] = .2, .7
    rig.update_tag()
    ctx.view_layer.update()
    assert abs(out.key_blocks["まばたき"].value - .7) < 1e-5
    assert keys.key_blocks["まばたき"].value == 0.
    assert not plan(body)
    try:
        connect(body, rig, mapping)
    except ValueError:
        assert len(out.animation_data.drivers) == 3
    else:
        raise AssertionError("Existing drivers must not be replaced")
    jaw = keys.key_blocks["あ"]
    jaw.value = .55
    assert not plan(src)
    jaw.value = 0.
    jaw.keyframe_insert(data_path="value", frame=1)
    anim = keys.animation_data
    assert not plan(src)
    anim.nla_tracks.new().strips.new("Pose", 5, anim.action)
    anim.action = None
    assert not plan(src)
    assert not plan(fixture_without_jaw())


def fixture_without_jaw():
    obj = fixture()
    obj.shape_key_remove(obj.data.shape_keys.key_blocks["あ"])
    return obj


def coords(data, obj):
    raw = np.empty(len(data) * 3, dtype=np.float32)
    data.foreach_get("co", raw)
    matrix = np.array(obj.matrix_world)
    return raw.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def check(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert bpy.ops.import_scene.gltf(filepath=str(path)) == {'FINISHED'}
    src = max((o for o in ctx.scene.objects if o.type == 'MESH'), key=lambda o: len(o.data.vertices))
    assert not src.vertex_groups and not any(o.type == 'ARMATURE' for o in ctx.scene.objects)
    keys = src.data.shape_keys
    mapping = plan(src)
    print(path.stem, len(keys.key_blocks) - 1, "morphs", mapping)
    assert mapping == dict(zip(props, ("ウィンク２", "ウィンク２右", "にやり", "あ")))
    rig = new_rig()
    body = duplicate(src, rig)
    assert body.data.shape_keys.key_blocks.keys() == keys.key_blocks.keys()
    assert connect(body, rig, mapping) == mapping
    face = rig.pose.bones["CF-face"]

    def sample(prop=None):
        for key in props:
            face[key] = float(prop == key)
        rig.update_tag()
        ctx.view_layer.update()
        result = body.evaluated_get(ctx.evaluated_depsgraph_get())
        return coords(result.data.vertices, result)

    neutral = sample()
    assert np.max(abs(neutral - coords(keys.reference_key.data, src))) < 2e-6
    for prop, name in mapping.items():
        shaped = sample(prop)
        delta = shaped - neutral
        expected = coords(keys.key_blocks[name].data, src)
        err = np.max(abs(shaped - expected))
        assert err < 2e-6, (name, err)
        mag = np.linalg.norm(delta, axis=1)
        assert mag.max() > .001
        side = float(mag[neutral[:, 0] > 0].sum()/mag.sum())
        if prop.startswith("blink."):
            assert side > .99 if prop.endswith(".L") else side < .01
        elif prop == "smile":
            assert delta[:, 2].max() > .002
        elif prop == "jaw_open":
            assert delta[:, 2].min() < -.005
        print(prop, "max mm", round(1000*mag.max(), 3), "left fraction", round(side, 4),
              "max vertex error", err)
        assert all(block.value == 0. for block in keys.key_blocks)
    assert np.max(abs(sample() - neutral)) < 2e-6
    assert not keys.animation_data or not keys.animation_data.drivers
    assert all(f.driver.is_valid for f in body.data.shape_keys.animation_data.drivers)
    src.scale.x *= -1
    ctx.view_layer.update()
    assert plan(src)["blink.L"] == mapping["blink.R"]


conflicts()
if "--fixtures-only" not in sys.argv:
    for name in ("少女", "桑多涅", "林尼"):
        check(root / "MMD实测" / "GLB" / (name + ".glb"))
print("Native MMD expression checks passed.")
