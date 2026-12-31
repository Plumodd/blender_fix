"""Read only. Capture Blender's evaluated right leg at multiple FK angles."""
import sys
from pathlib import Path
import math

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, ROOT, PRIVATE, array
sys.path.insert(0, str(ROOT))
from character_fit.pipeline import _points

OUT = PRIVATE / "knee"
SAMPLES = sorted(list(range(0, 151, 5)) + [118, 122, 128, 134, 138]
                 + [v + 2.5614 for v in (90, 100, 105, 110, 115, 118, 120, 122, 125, 128, 130, 134, 138)])


def capture(rig, tag, layer="袜+", side=".R"):
    ctx = bpy.context
    body = rig["cf_body"]
    pose = rig.pose.bones
    def sample():
        rig.update_tag()
        ctx.view_layer.update()
        obj = body.evaluated_get(ctx.evaluated_depsgraph_get())
        joints = np.array([rig.matrix_world @ pose["DEF-"+k+side].head
                           for k in ("thigh", "shin", "foot")])
        return _points(obj), joints

    rest, origin = sample()
    mesh = body.data
    material = mesh.materials.find(layer)
    length = min(np.linalg.norm(origin[0]-origin[1]), np.linalg.norm(origin[2]-origin[1]))
    near = np.linalg.norm(rest - origin[1], axis=1) < .71 * length
    one_leg = (rest[:,0] > 0) == (side == ".L")
    loops = array(mesh.loops, "vertex_index", dtype=np.int32)
    first = array(mesh.polygons, "loop_start", dtype=np.int32)
    active = (array(mesh.polygons, "material_index", dtype=np.int32) == material)
    active &= np.logical_or.reduceat((near & one_leg)[loops], first)

    def tessellated():
        # Blender may flip a quad's diagonal during a deep bend. Record
        # the evaluated triangles of the same polygon patch on every pose.
        current = body.evaluated_get(ctx.evaluated_depsgraph_get()).data
        current.calc_loop_triangles()
        faces = array(current.loop_triangles, "polygon_index", dtype=np.int32)
        tri = array(current.loop_triangles, "vertices", 3, dtype=np.int32)
        return tri[active[faces]]

    tri = tessellated()
    assert len(tri) > 50
    # Preserve polygon edges separately. Triangulation is only for raster
    # shading and silhouette measurement, never for the displayed wire.
    used = np.zeros(len(rest), dtype=bool)
    used[tri] = True
    edges = array(mesh.edges, "vertices", 2, dtype=np.int32)
    edges = edges[used[edges].all(axis=1)]
    master = pose["thigh_parent" + side]
    ctrl = pose["shin_fk" + side]
    master["IK_FK"] = 1.
    sample()
    def flex():
        a, b, c = [pose["DEF-" + k + side].head for k in ("thigh", "shin", "foot")]
        return (b - a).angle(c - b)
    initial = flex()
    print(tag, "bone heads", origin.round(6), "rest angle", math.degrees(initial))
    for stem in ("DEF-thigh" + side, "DEF-thigh" + side + ".001",
                 "DEF-shin" + side, "DEF-shin" + side + ".001"):
        print(stem, rig.data.bones[stem].bbone_segments)
    vertices, locations, pose_tri = [], [], []
    for angle in SAMPLES:
        ctrl.matrix_basis = Matrix.Rotation(math.radians(angle) - initial, 4, 'X')
        pts, j = sample()
        assert abs(math.degrees(flex())-angle) < .15
        vertices.append(pts)
        locations.append(j)
        pose_tri.append(tessellated())
        if angle == 90:
            for k in ("DEF-thigh" + side + ".001", "DEF-shin" + side):
                pb = pose[k]
                m = pb.matrix @ pb.bone.matrix_local.inverted()
                print(k, "axis", tuple(round(c, 5) for c in m.to_quaternion().axis),
                      "rotation", round(math.degrees(m.to_quaternion().angle), 5),
                      "scale", list(m.to_scale()))
    ctrl.matrix_basis = Matrix.Identity(4)
    master["IK_FK"] = 0.
    assert np.abs(rest - sample()[0]).max() < 1.e-5
    OUT.mkdir(exist_ok=True)
    temp = OUT / (tag + ".saving.npz")
    np.savez(temp, rest=rest, tri=tri, edges=edges, rest_joints=origin,
             angles=SAMPLES, vertices=np.stack(vertices), joints=np.stack(locations),
             pose_tri=np.stack(pose_tri))
    temp.replace(OUT / (tag + ".npz"))


if __name__ == "__main__":
    assert bpy.app.background
    tag = sys.argv[-1] if "--" in sys.argv else "candidate"
    folder = {"before": DATA / "0.2.0原版/绑定结果",
              "keep": PRIVATE / "test_keep"}.get(tag, DATA / "绑定结果")
    bpy.ops.wm.open_mainfile(filepath=str(folder / "桑多涅.blend"), load_ui=False, use_scripts=False)
    capture(bpy.data.objects["CF_Rig"], tag)
