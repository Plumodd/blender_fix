"""blender -b --factory-startup --python-exit-code 1 -P tests/skin_check.py"""
from pathlib import Path
import runpy

import bpy
from mathutils import Matrix, Vector
import numpy as np


base = Path(__file__).resolve().parents[1] / "character_fit"
skin = runpy.run_path(str(base / "skin.py"))
generate = runpy.run_path(str(base / "rig.py"))["generate"]
add_details = runpy.run_path(str(base / "details.py"))["add_details"]
detect = runpy.run_path(str(base / "landmarks.py"))["detect"]

quad = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
quad_rows = [{"a": 1.}, {"b": 1.}, {"b": 1.}, {"a": 1.}]
samples = skin["transfer"](quad, [[0, 1, 2, 3]], quad_rows,
                           [[.25, .75, 2], [.5, .4, -3], [1.5, 0, 0]])
np.testing.assert_allclose([r["b"] for r in samples], [.25, .5, 1.], atol=1e-6)
assert samples[-1] == {"b": 1.}

ctx = bpy.context
with np.load(base / "hm08.npz") as data:
    template = dict(data)
offset = np.array([3., -7., 2.])
coords = template["coords"].astype(float) + offset
joints = detect(coords)
coll = ctx.collection
rig, _ = generate(ctx, joints, coll)
bones = dict(zip(template["names"], template["bones"] + offset))
extra = add_details(ctx, rig, joints, bones, coll)
rows = skin["weights"](template, coords, rig, extra)
assert all(r and min(r.values()) > 0 and abs(sum(r.values())-1.) < 1e-6 for r in rows)
used = set().union(*rows)
active = {b.name for b in rig.data.bones if b.use_deform}
assert used == active - {"DEF-CF-eye.L", "DEF-CF-eye.R"}, active - used
projected = skin["transfer"](coords, template["faces"], rows, coords)
total_error = sum(sum(abs(v-q.get(k, 0.)) for k, v in r.items())
                  for r, q in zip(rows, projected)) / len(rows)
assert total_error < .001, total_error

mesh = bpy.data.meshes.new("Skin test")
mesh.from_pydata(template["coords"].tolist(), [], template["faces"].tolist())
mesh.update()
source = bpy.data.objects.new("Skin test", mesh)
coll.objects.link(source)
source.location = offset
source.vertex_groups.new(name="Paint").add([0], .42, 'REPLACE')
source.vertex_groups.new(name="DEF-spine").add([0], 1., 'REPLACE')
source.modifiers.new("Old", 'ARMATURE')
source.modifiers.new("Old 2", 'ARMATURE')
source.modifiers.new("Normals", 'WEIGHTED_NORMAL')
copy = source.copy()
coll.objects.link(copy)
ctx.view_layer.update()
world = copy.matrix_world.copy()
mod = skin["bind"](copy, rig, rows)
ctx.view_layer.update()
assert copy.data != mesh and copy.matrix_world == world
assert copy.modifiers[0] == mod and len(copy.modifiers) == 2
assert mod.object == rig and mod.use_deform_preserve_volume
assert len(source.modifiers) == 3 and len(source.vertex_groups) == 2
assert abs(copy.vertex_groups["Paint"].weight(0) - .42) < 1e-6
assert source.vertex_groups["DEF-spine"].weight(0) == 1.
for vertex in copy.data.vertices:
    assigned = sum(g.weight for g in vertex.groups
                   if copy.vertex_groups[g.group].name in active)
    assert abs(assigned - 1.) < 1e-6, (vertex.index, assigned)


def evaluated():
    ctx.view_layer.update()
    obj = copy.evaluated_get(ctx.evaluated_depsgraph_get())
    out = np.empty_like(coords, dtype=np.float32)
    obj.data.vertices.foreach_get('co', out.ravel())
    return out


rest = evaluated()
pose = rig.pose.bones
ik = pose["hand_ik.L"]
mat = ik.matrix.copy()
mat.translation += Vector((-.03, 0., .04))
ik.matrix = mat
delta = np.linalg.norm(evaluated() - rest, axis=1)
hand = np.array([r.get("DEF-hand.L", 0.) > .5 for r in rows])
opposite = np.array([r.get("DEF-hand.R", 0.) > .5 for r in rows])
assert delta[hand].mean() > .01 and delta[opposite].max() < 1e-4
ik.matrix_basis = Matrix.Identity(4)
pose["CF-face"]["smile"] = 1.
rig.update_tag()
delta = np.linalg.norm(evaluated() - rest, axis=1)
assert delta.max() > .001 and delta[hand].max() < 1e-4
print("SKIN OK", len(rows), len(used), total_error)
