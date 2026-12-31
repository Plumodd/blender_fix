"""blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/verify_pose.py

Read the external A-pose fixture, or append -- T to test its T pose.
No scene is rendered or saved.
"""
from math import degrees, radians
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
assert bpy.app.background, "Run in an isolated background Blender process"
fixture = "studio_T.blend" if sys.argv[-2:] == ["--", "T"] else "studio_A.blend"
bpy.ops.wm.open_mainfile(filepath=str(ROOT / "work/external" / fixture),
                         load_ui=False, use_scripts=False)
sys.path.insert(0, str(ROOT))
import character_fit as cf

cf.register()
ctx = bpy.context
source = ctx.active_object
assert bpy.ops.character_fit.build() == {'FINISHED'}
rig = ctx.active_object
body = rig["cf_body"]
pose = rig.pose.bones
assert rig.type == "ARMATURE" and body.parent == rig and body != source
assert any(m.type == 'ARMATURE' and m.object == rig and m.use_deform_preserve_volume
           for m in body.modifiers)


def sample():
    rig.update_tag()
    ctx.view_layer.update()
    obj = body.evaluated_get(ctx.evaluated_depsgraph_get())
    xyz = cf.pipeline._points(obj)
    assert np.isfinite(xyz).all()
    return xyz


def areas(xyz, region):
    a, b, c, d = xyz[region].transpose(1, 0, 2)
    return (np.linalg.norm(np.cross(b-a, c-a), axis=1)
            + np.linalg.norm(np.cross(c-a, d-a), axis=1)) * .5


def flexion(upper, lower, distal):
    return degrees((lower.head - upper.head).angle(distal.head - lower.head))


rest = sample()
height = np.ptp(rest[:, 2])
faces = np.asarray([f.vertices[:] for f in body.data.polygons])
assert faces.shape == (13378, 4)
groups = [g.name for g in body.vertex_groups]
weights = np.zeros((len(rest), len(groups)))
for v in body.data.vertices:
    for g in v.groups:
        weights[v.index, g.group] = g.weight
norm_error = np.max(np.abs(weights.sum(axis=1)-1))
assert norm_error < 1e-6
initial = cf.pipeline.fitting.intersections(rest, faces)
crossings = {}
print(f"BASE vertices={len(rest)} height={height:.6f} norm_error={norm_error:.3g}"
      f" overlap_pairs={len(initial)}")
assert not initial


def exercise(arm, side):
    upper, lower, end = ("upper_arm", "forearm", "hand") if arm else ("thigh", "shin", "foot")
    other = ".R" if side == ".L" else ".L"
    label = ("elbow" if arm else "knee") + side
    master = pose[upper + "_parent" + side]
    ik, fk = pose[end + "_ik" + side], pose[lower + "_fk" + side]
    chain = [pose["DEF-" + name + side] for name in (upper, lower, end)]
    hinge = np.array(rig.matrix_world @ chain[1].head)
    centers = rest[faces].mean(axis=1)
    near = np.linalg.norm(centers - hinge, axis=1) < height * (.052 if arm else .068)
    baseline = areas(rest, faces[near])
    assert len(baseline) > 20 and baseline.min() > 0
    distal = weights[:, groups.index("DEF-" + end + side)] > .6
    contralateral = weights[:, groups.index("DEF-" + end + other)] > .6
    assert distal.any() and contralateral.any()
    opposite = [i for i, name in enumerate(groups) if other in name]
    leak = weights[distal][:, opposite].sum(axis=1).max()
    assert leak < 1e-6

    def metrics(tag):
        xyz = sample()
        delta = np.linalg.norm(xyz-rest, axis=1) / height
        moved, stray = delta[distal].mean(), delta[contralateral].max()
        ratio = areas(xyz, faces[near]) / baseline
        collisions = cf.pipeline.fitting.intersections(xyz, faces)
        if collisions:
            crossings[label + " " + tag] = len(collisions)
        local = sum(near[i] and near[j] for i, j in collisions)
        angle = flexion(*chain)
        print(f"{label} {tag} angle={angle:.2f} distal_mean_H={moved:.6f}"
              f" opposite_max_H={stray:.3g} opposite_weight={leak:.3g}"
              f" faces={near.sum()} area_min={ratio.min():.3f}"
              f" area_p05={np.percentile(ratio, 5):.3f} area_median={np.median(ratio):.3f}"
              f" below_10pct={(ratio < .1).sum()} local_pairs={local} all_pairs={len(collisions)}")
        assert moved > .008 and stray < 1e-5
        if tag == "IK":
            assert not collisions
        assert ratio.min() > 1e-5 and np.median(ratio) > .5
        return angle

    assert master["IK_FK"] == 0
    mat = ik.matrix.copy()
    # Move the target towards its shoulder/hip to flex the limb.
    mat.translation += (chain[0].head - chain[2].head).normalized() * (.04 * height)
    ik.matrix = mat
    metrics("IK")
    ik.matrix_basis = Matrix.Identity(4)
    master["IK_FK"] = 1.
    sample()
    angle0 = flexion(*chain)
    for target in (90, 120):
        fk.matrix_basis = Matrix.Rotation(radians(target - angle0), 4, 'X')
        actual = metrics(f"FK{target}")
        assert abs(actual-target) < 1., (label, target, actual)
    fk.matrix_basis = Matrix.Identity(4)
    master["IK_FK"] = 0.
    assert np.linalg.norm(sample() - rest, axis=1).max() < 1e-5 * height


for suffix in (".L", ".R"):
    for arm in (True, False):
        exercise(arm, suffix)
assert not crossings, ("Non-adjacent faces intersect during flexion", crossings)
if fixture == "studio_A.blend":
    hand = pose["hand_ik.L"]
    neutral = hand.matrix.copy()
    for goal in ((.035, -.23, .146), (.035, -.19, .115)):
        for factor in np.linspace(0, 1, 15):
            mat = neutral.copy()
            mat.translation += Vector(goal) * factor
            hand.matrix = mat
            assert not cf.pipeline.fitting.intersections(sample(), faces), (goal, factor)
    hand.matrix_basis = Matrix.Identity(4)
    print("30 wrist IK samples passed.")
print(f"{fixture}: pose controls, weights, intersections and reset checks passed.")
