"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/rig_smoke.py."""

from pathlib import Path
import runpy
from unittest.mock import patch

import addon_utils
import bpy
from mathutils import Matrix, Vector


generate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "character_fit" / "rig.py"))["generate"]


def example(arm_drop, scale):
    p = dict(pelvis=(0, 0, 1), chest=(0, 0, 1.43), neck=(0, 0, 1.61),
             head=(0, -.02, 1.74), top=(0, -.02, 1.97))
    for side, s in ((".L", 1), (".R", -1)):
        for key, (x, y, z) in dict(
            shoulder=(.2, 0, 1.57), elbow=(.49, 0, 1.57-arm_drop*.5),
            wrist=(.78, 0, 1.57-arm_drop), hand=(.9, 0, 1.57-arm_drop*1.2),
            hip=(.09, 0, 1), knee=(.09, 0, .54), ankle=(.09, 0, .08),
            ball=(.09, -.12, .02), toe=(.09, -.19, .02), heel=(.09, .04, 0)
        ).items():
            p[key + side] = (x * s, y, z)
    return {k: Vector(v) * scale + Vector((2, -3, .61)) for k, v in p.items()}


def test_ik_fk(rig, scale):
    pose = rig.pose.bones
    layer = bpy.context.view_layer
    for side, sign in ((".L", 1), (".R", -1)):
        for control, master, hinge, inward, direction in (
            ("hand_ik", "upper_arm_parent", "DEF-forearm", (-sign, 0, 0), 1),
            ("foot_ik", "thigh_parent", "DEF-shin", (0, 0, 1), -1)
        ):
            prop = pose[master + side]
            ctrl = pose[control + side]
            joint = pose[hinge + side]
            assert prop["IK_FK"] == 0
            base = joint.head.copy()
            mat = ctrl.matrix.copy()
            mat.translation += Vector(inward) * (.095 * scale)
            ctrl.matrix = mat
            layer.update()
            change = (joint.head - base).y * direction / scale
            print(side, control, "IK bend", change)
            assert change > .04
            prop["IK_FK"] = 1.0
            rig.update_tag()
            layer.update()
            assert (joint.head - base).length / scale < .001
            ctrl.matrix_basis = Matrix.Identity(4)
            prop["IK_FK"] = 0.0
            rig.update_tag()
            layer.update()


ctx = bpy.context
collection = bpy.data.collections.new("Rig test")
ctx.scene.collection.children.link(collection)
original = bpy.data.objects.new("WGT-CF_Rig_root", None)
collection.objects.link(original)
before = addon_utils.check("rigify")
dirty = ctx.preferences.is_dirty
for drop, scale in ((0, 1), (.28, 100)):
    joints = example(drop, scale)
    rig, meta = generate(ctx, joints, collection)
    print("Output:", rig.name, meta.name, len(rig.data.bones))
    print("Deform:", [b.name for b in rig.data.bones if b.use_deform])
    print("Controls:", [b.name for b in rig.pose.bones if b.custom_shape])
    assert rig.name != "CF_Rig" and original.location.length == 0
    assert ctx.mode == 'OBJECT' and ctx.active_object == rig and meta.hide_get()
    assert addon_utils.check("rigify") == before and ctx.preferences.is_dirty == dirty
    assert collection in rig.users_collection and collection in meta.users_collection
    assert all(arm.users for arm in bpy.data.armatures if arm.name.startswith("CF_Metarig"))
    for key, bone_name in (("wrist.L", "DEF-hand.L"), ("wrist.R", "DEF-hand.R"),
                           ("head", "DEF-spine.006"), ("ankle.L", "DEF-foot.L")):
        pos = rig.matrix_world @ rig.pose.bones[bone_name].head
        assert (pos - joints[key]).length / scale < .001, (key, pos, joints[key])
    test_ik_fk(rig, scale)

if not before[1]:
    assert addon_utils.enable("rigify", default_set=True)
from rigify.generate import generate_rig


def interrupted(context, meta):
    generate_rig(context, meta)
    raise RuntimeError("Simulated late failure")


def snapshot():
    return [set(data.keys()) for data in (bpy.data.objects, bpy.data.armatures,
                                         bpy.data.meshes, bpy.data.texts, bpy.data.collections)]


expected = snapshot()
with patch("rigify.generate.generate_rig", interrupted):
    try:
        generate(ctx, joints, collection)
    except RuntimeError as exc:
        assert str(exc) == "Simulated late failure", exc
    else:
        raise AssertionError("Expected generated test error")
assert expected == snapshot()
assert ctx.mode == 'OBJECT' and ctx.active_object == rig
assert addon_utils.check("rigify")[1]
if not before[1]:
    addon_utils.disable("rigify", default_set=True)

print("Rig test passed.")
