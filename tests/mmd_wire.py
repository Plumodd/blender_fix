"""Render actual source, output and posed knee geometry side by side."""
from pathlib import Path
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, PRIVATE, ROOT
sys.path.insert(0, str(ROOT))
from character_fit.pipeline import _points

assert bpy.app.background
ctx = bpy.context
bpy.ops.wm.open_mainfile(filepath=str(DATA / "绑定结果" / "桑多涅.blend"), use_scripts=False)
rig = bpy.data.objects["CF_Rig"]
body, src = rig["cf_body"], rig["cf_src_0"]
pose = rig.pose.bones
pa = pose["thigh_parent.L"]
pa["IK_FK"] = 1.
rig.update_tag()
ctx.view_layer.update()
original_points, pts = _points(src), _points(body)
if not rig.get("cf_knee_strips"):
    assert np.array_equal(original_points, pts)
thigh, shin, foot = [pose["DEF-" + k + ".L"] for k in ("thigh", "shin", "foot")]
origin = rig.matrix_world @ shin.head
angle = (shin.head - thigh.head).angle(foot.head - shin.head)
pose["shin_fk.L"].matrix_basis = Matrix.Rotation(math.radians(90)-angle, 4, 'X')
rig.update_tag()
ctx.view_layer.update()
angle = (shin.head - thigh.head).angle(foot.head - shin.head)
assert abs(math.degrees(angle)-90) < 1.
target = _points(body.evaluated_get(ctx.evaluated_depsgraph_get()))
assert np.linalg.norm(pts-target, axis=1).max() > .3
# Keep the same two cut rings as the original user-facing screenshot.
# The new hinge is slightly higher and would select half of another row.
with np.load(PRIVATE / "knee" / "before.npz") as original:
    slice_z = original["rest_joints"][1, 2]
def extract(obj):
    # Isolate a single outer layer. Keep polygons intact, without subdividing
    # edges or filling the crop boundary.
    layer = obj.data.materials.find("袜+")
    points = _points(obj)
    select = (points[:, 0] > 0.) & (abs(points[:, 2] - slice_z) < .255)
    polys = [tuple(f.vertices) for f in obj.data.polygons if f.material_index == layer]
    polys = [f for f in polys if all(select[list(f)])]
    assert polys
    print(obj.name, "tri/quad", sum(len(k) == 3 for k in polys), sum(len(k) == 4 for k in polys))
    return polys

before, after = extract(src), extract(body)
X = np.array([.24, .97077, 0.])
to_camera = np.array([.97077, -.24, 0.])
world = np.array([X, -to_camera, [0., 0., 1.]])
origin = np.array(origin)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = ctx.scene
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Lens"))
sc.collection.objects.link(cam)
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 1.16
cam.location = (0, -2, 0)
cam.rotation_euler = (math.pi/2, 0, 0)
sc.camera = cam
sc.render.engine = 'BLENDER_WORKBENCH'
display = sc.display.shading
display.light = 'STUDIO'
display.studio_light = 'paint.sl'
display.show_specular_highlight = False
display.color_type = 'MATERIAL'
display.background_type = 'WORLD'
sc.world = bpy.data.worlds.new('Neutral')
sc.world.color = (.046, .056, .080)
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x = 1560
sc.render.resolution_y = 550
sc.render.resolution_percentage = 100
for i, (poly, coords, color) in enumerate([(before, original_points, (.61, .66, .73)),
                                        (after, pts, (.40, .82, .77)),
                                        (after, target, (.40, .82, .77))]):
    active = sorted(set(i for face in poly for i in face))
    mapping = {i: k for k, i in enumerate(active)}
    xyz = (coords[active] - origin) @ world.T
    xyz -= .5 * (xyz.max(0) + xyz.min(0))
    xyz[:, 0] += (i-1)*.37
    mesh = bpy.data.meshes.new("sample")
    mesh.from_pydata(xyz.tolist(), [], [[mapping[j] for j in f] for f in poly])
    obj = bpy.data.objects.new("knee", mesh)
    sc.collection.objects.link(obj)
    for rgb in (color, (.012, .03, .05)):
        mat = bpy.data.materials.new("clay")
        mat.diffuse_color = (*rgb, 1.)
        mesh.materials.append(mat)
    wire = obj.modifiers.new("mesh edges", 'WIREFRAME')
    wire.use_replace = False
    wire.use_even_offset = False
    wire.use_boundary = True
    wire.offset = .9
    wire.thickness = .00125
    wire.material_offset = 1
sc.render.filepath = str(PRIVATE / "knee.png")
bpy.ops.render.render(write_still=True)
