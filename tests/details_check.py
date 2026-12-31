"""blender -b --factory-startup --python-exit-code 1 -P tests/details_check.py"""

from pathlib import Path
import runpy

import bpy
import numpy as np
from mathutils import Vector


source = Path(__file__).resolve().parents[1] / "character_fit"
generate = runpy.run_path(str(source / "rig.py"))["generate"]
detect = runpy.run_path(str(source / "landmarks.py"))["detect"]
add_details = runpy.run_path(str(source / "details.py"))["add_details"]
ctx = bpy.context
group = bpy.data.collections.new("CF details test")
ctx.scene.collection.children.link(group)
offset = np.array([1.3, -.54, 1.1])
with np.load(source / "hm08.npz") as data:
    coords = data["coords"] + offset
    joints = detect(coords)
    bones = {str(k): tuple(map(Vector, b + offset))
             for k, b in zip(data["names"], data["bones"])}
    # Four actual body vertices under the eyelids and corner of the mouth.
    indices = [6785, 6828, 7162, 6820]
    weights = [(indices.index(i), str(data["names"][b]), float(w))
               for i, b, w in zip(data["wi"], data["wb"], data["wv"]) if i in indices]
rig, meta = generate(ctx, joints, group)
mapping = add_details(ctx, rig, joints, bones, group)
pose = rig.pose.bones
assert ctx.mode == 'OBJECT' and ctx.active_object == rig
assert all(rig.data.bones[name].use_deform for name in mapping.values())
assert all(any(group.is_visible_effectively for group in rig.data.bones[name].collections)
           for name in mapping.values() if name.startswith("CF-"))
assert len([name for name in mapping if name.startswith("finger")]) == 30
for src, name in mapping.items():
    if src.startswith(("finger", "eye")):
        assert (rig.matrix_world @ pose[name].head - bones[src][0]).length < 1e-4

test_mesh = bpy.data.meshes.new("CF details landmarks")
test_mesh.from_pydata(coords[indices].tolist(), [], [])
skin = bpy.data.objects.new(test_mesh.name, test_mesh)
group.objects.link(skin)
for i, src, amount in weights:
    name = "DEF-spine.006" if src == "head" else mapping[src]
    vg = skin.vertex_groups.get(name) or skin.vertex_groups.new(name=name)
    vg.add([i], amount, 'REPLACE')
skin.modifiers.new("Test", 'ARMATURE').object = rig


def sample():
    rig.update_tag()
    ctx.view_layer.update()
    return [v.co.copy() for v in skin.evaluated_get(ctx.evaluated_depsgraph_get()).data.vertices]


neutral = sample()
assert all((v - Vector(coords[idx])).length < 1e-4 for v, idx in zip(neutral, indices))
ctrl = pose["CF-face"]
ctrl.keyframe_insert(data_path='["blink.L"]', frame=1)
ctrl["blink.L"] = 1.
ctrl.keyframe_insert(data_path='["blink.L"]', frame=11)
ctx.scene.frame_set(11)
closed = sample()
print("Eyelid gap", neutral[0].z - neutral[1].z, "->", closed[0].z - closed[1].z)
assert abs(closed[0].z - closed[1].z) < .001
assert abs(pose["MCH-CF-lid.upper.R"].rotation_euler.x) < 1e-5
ctx.scene.frame_set(1)
assert (sample()[0] - neutral[0]).length < 1e-4
ctrl["smile"] = 1.
happy = sample()
assert happy[2].x > neutral[2].x and happy[2].z > neutral[2].z + .003
before = pose["CF-jaw"].tail.copy()
ctrl["jaw_open"] = 1.
sample()
assert pose["CF-jaw"].tail.z < before.z - .005
eye = pose["DEF-CF-eye.L"]
assert eye.vector.normalized().y < -.999
pose["CF-gaze"].location.z += .12
sample()
assert eye.vector.normalized().z > .3
other = pose["CF-middle.03.L"].tail.copy()
tip = pose["CF-index.03.L"].tail.copy()
pose["CF-index.01.L"].rotation_euler.x = 1.
sample()
assert (pose["CF-middle.03.L"].tail - other).length < 1e-5
assert (pose["CF-index.03.L"].tail - tip).length > .02
assert all(c.driver.is_valid for c in rig.animation_data.drivers if 'MCH-CF-' in c.data_path)
print("CF hand FK and expressions passed.")
