"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/face_studio.py"""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import character_fit as cf


def check(posture):
    path = root / "work" / "external" / f"studio_{posture}.blend"
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    rig = bpy.context.active_object
    body = rig["cf_body"]
    pose = rig.pose.bones
    face = pose["CF-face"]
    assert any(m.type == 'ARMATURE' and m.use_deform_preserve_volume for m in body.modifiers)

    def sample(blink=0., smile=0., jaw=0.):
        face["blink.L"] = face["blink.R"] = blink
        face["smile"], face["jaw_open"] = smile, jaw
        rig.update_tag()
        bpy.context.view_layer.update()
        output = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        coords = np.empty(len(output.data.vertices) * 3, dtype='f')
        output.data.vertices.foreach_get('co', coords)
        return coords.reshape(-1, 3).astype(float)

    def gaps(coords):
        return np.array([coords[a, 2] - coords[b, 2] for a, b in
                         [(6785, 6828), (1, 44), (6838, 6831), (6790, 6820), (474, 493)]])

    open_eyes = sample()
    shut = sample(blink=1.)
    smile = sample(smile=1.)
    jaw = sample(jaw=1.)
    mm = 1000.
    print(posture, "lid gaps L/R/inner.L/outer.L and lips [mm], neutral, shut",
          (mm*gaps(open_eyes)).round(3), (mm*gaps(shut)).round(3))
    print(posture, "smile rise L/R [mm]", (mm*(smile-open_eyes)[[7162, 402], 2]).round(3),
          "open jaw gap [mm]", round(mm*gaps(jaw)[-1], 3))
    eye = np.array(rig.matrix_world @ pose["DEF-CF-eye.L"].head)
    globe = next(child for child in rig.children if len(child.vertex_groups) == 1
                 and "DEF-CF-eye.L" in child.vertex_groups)
    radius = np.linalg.norm(np.array(globe.matrix_world @ globe.data.vertices[0].co) - eye)

    def visible_fraction(coords):
        tree = BVHTree.FromPolygons(coords.tolist(), [p.vertices[:] for p in body.data.polygons])
        visible = total = 0
        for x in np.linspace(-.99, .99, 71):
            for z in np.linspace(-.99, .99, 71):
                d = 1 - x*x - z*z
                if d < 0:
                    continue
                ray = eye + radius * np.array([x, -4., z])
                pt = tree.ray_cast(ray, (0., 1., 0.))[0]
                if pt is not None and pt.y > eye[1] - radius * np.sqrt(d):
                    visible += 1
                total += 1
        return visible/total

    opened, closed = visible_fraction(open_eyes), visible_fraction(shut)
    print(posture, "globe radius [mm], visible fraction from front, open and shut",
          mm * radius, opened, closed)
    assert closed < .01 < opened
    assert np.all(gaps(open_eyes)[:2] > .002)
    assert np.all((smile-open_eyes)[[7162, 402], 2] > .002)
    assert gaps(jaw)[-1] - gaps(open_eyes)[-1] > .01
    assert np.allclose(sample(), open_eyes, atol=1e-5)
    pose["CF-gaze"].location.z += .12
    sample()
    aimed = globe.evaluated_get(bpy.context.evaluated_depsgraph_get())
    radii = [np.linalg.norm(np.array(aimed.matrix_world @ pt.co) - eye) for pt in aimed.data.vertices]
    assert max(abs(r-radius) for r in radii) < 1e-5
    return gaps(shut)[:2]


cf.register()
try:
    errors = [check(pose) for pose in ("A", "T")]
    assert np.max(np.abs(errors)) < .001, errors
finally:
    cf.unregister()
