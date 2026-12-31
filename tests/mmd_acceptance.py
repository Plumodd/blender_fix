"""Full end-to-end exercise on imported GLB, including reload and poses.

Run in Blender background with --factory-startup --disable-autoexec.
Append -- --keep-indices for a separate preserved-index reload test.
--anonymous tests material inference without writing a scene.
Reference PMX data is used only after the add-on operator returns.
"""
from pathlib import Path
from math import radians
import json
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import ROOT, PRIVATE, DATA, MODELS, load, array, reference, joint_errors, check_glb
from mmd_oracle import regions
from knee_audit import Geometry, capture_weights, verify_weights

sys.path.insert(0, str(ROOT))
import character_fit as cf
from tools.local_session import shade_example

DEST = DATA / "绑定结果"
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
CTX = bpy.context


def verify_mesh(source, body, rig, geometry=None):
    a, b = source.data, body.data
    geometry = geometry or Geometry(source, body, rig)
    assert a.shape_keys != b.shape_keys and not a.shape_keys.animation_data
    assert not source.vertex_groups and not source.modifiers
    assert rig["cf_digit_hands"] == 2 and len(rig["cf_face_keys"]) == 4
    original, output = a.shape_keys.key_blocks.keys(), b.shape_keys.key_blocks.keys()
    assert original == output[:len(original)]
    corrective = output[len(original):]
    expected = [f"CF_Knee{side}.{angle:03d}" for side in (".L", ".R")
                for angle in cf.pipeline.knee.KNOTS[1:]]
    expected += ["CF_Contact.L", "CF_Contact.R"]
    assert corrective == expected
    for key in corrective:
        curve = b.shape_keys.animation_data.drivers.find(b.shape_keys.key_blocks[key].path_from_id("value"))
        assert curve and not curve.mute and curve.driver.is_simple_expression and curve.driver.is_valid
    for side in (".L", ".R"):
        assert rig["cf_knee" + side] > 20
    keep, removed = geometry.kept, geometry.removed
    old_base = array(a.vertices, "co", 3)
    new_base = array(b.vertices, "co", 3)
    for before, after in zip(a.shape_keys.key_blocks, b.shape_keys.key_blocks):
        lhs, rhs = array(before.data, 'co', 3), array(after.data, 'co', 3)
        assert np.array_equal(lhs[geometry.src[keep]], rhs[keep]), before.name
        assert np.array_equal(lhs[removed], old_base[removed]), before.name
        assert np.array_equal(rhs[~keep], new_base[~keep]), after.name
    deform = {bone.name for bone in rig.data.bones if bone.use_deform}
    assert set(body.vertex_groups.keys()) <= deform
    assert all(g.weight > 0 for v in b.vertices for g in v.groups)
    norm = np.array([sum(g.weight for g in vertex.groups) for vertex in b.vertices])
    assert np.max(abs(norm - 1.)) < 1e-6
    assert rig["cf_intersections"] == 0
    return dict(**geometry.stats, preserved_source_keys=len(original),
                sampled_knee_vertices={s: int((mask & ~keep).sum())
                                       for s, mask in geometry.patch_vertices.items()},
                version=rig["cf_version"], knee_correctives=len(corrective),
                knee_vertices={s: rig["cf_knee" + s] for s in (".L", ".R")},
                output_groups=len(body.vertex_groups), vertices=len(b.vertices),
                output_faces=len(b.polygons), max_mass_error=float(np.max(abs(norm - 1.))),
                native_keys=dict(rig["cf_face_keys"]), template_p95=float(rig["cf_p95"]),
                template_overlaps=int(rig["cf_intersections"]))


def sample(body, rig):
    rig.update_tag()
    CTX.view_layer.update()
    return cf.pipeline._points(body.evaluated_get(CTX.evaluated_depsgraph_get()))


def exercise(name, body, rig, geometry=None):
    r = reference(name)
    geometry = geometry or Geometry(rig["cf_src_0"], body, rig)
    original_masks = regions(r)
    masks = geometry.regions(original_masks)
    # Both named and anonymous assets use GLB vertex order and material
    # slots. The patch tag extends the knee oracle beyond its source radius.
    sampled = {}
    for side, patch in geometry.patch_vertices.items():
        selected = patch & ~geometry.kept
        assert masks["knee" + side][selected].all()
        if selected.any():
            masks["sampled_knee" + side] = selected
            sampled[side] = int(selected.sum())
    assert sum(sampled.values()) == int((~geometry.kept).sum())
    for key, source_mask in original_masks.items():
        assert masks[key][source_mask[geometry.nearest]].all(), key
    pose = rig.pose.bones
    rest = sample(body, rig)
    baseline = cf.pipeline._points(body)
    keep = geometry.kept
    baseline[keep] = r["points"][r["order"][geometry.src[keep]]]
    rest_error = float(np.linalg.norm(rest - baseline, axis=1).max())
    assert rest_error < .00001
    edges = array(body.data.edges, "vertices", 2, dtype=np.int32)
    i, j = edges.T
    lengths = np.linalg.norm(rest[i] - rest[j], axis=1)
    long = lengths > .0005
    labels = cf.pipeline.costume.labels(body.data)
    names = [m.name for m in body.data.materials]
    output = {"rest_error": rest_error}

    def changes(tag, expected, avoid):
        coords = sample(body, rig)
        assert np.isfinite(coords).all()
        motion = np.linalg.norm(coords - rest, axis=1)
        delta = np.linalg.norm(coords[i] - coords[j], axis=1)
        stretch = delta[long] / lengths[long]
        worst = (delta - lengths).argmax()
        signal = {k: float(np.max(motion[masks[k]], initial=0.)) for k in expected + avoid}
        output[tag] = dict(max_move=signal, stretch_p999=float(np.percentile(stretch, 99.9)),
                           stretch_max=float(stretch.max()), edge_increase=float((delta - lengths)[worst]),
                           worst_material=names[labels[i[worst]]])
        print(name, tag, "mm", {k: round(v*1000, 3) for k, v in signal.items()},
              "stretch", np.percentile(stretch, [99.9, 100]).round(2),
              "increase(mm)", round(1000 * (delta - lengths)[worst], 2),
              names[labels[i[worst]]], flush=True)
        for k in expected:
            assert signal[k] > .002, (name, tag, k, signal[k])
        for k in avoid:
            assert signal[k] < .0002, (name, tag, k, signal[k])
        return motion

    for side, sign, other in ((".L", 1, ".R"), (".R", -1, ".L")):
        near = ["sampled_knee" + side] if side in sampled else []
        far = ["sampled_knee" + other] if other in sampled else []
        for kind, vec in (("hand", (-.075 * sign, -.155, .13)),
                          ("foot", (.04 * sign, .12, .22))):
            ctrl = pose[kind + "_ik" + side]
            matrix = ctrl.matrix.copy()
            matrix.translation += Vector(vec)
            ctrl.matrix = matrix
            changes(kind + "_IK" + side, [kind + side] + (near if kind == "foot" else []),
                    [kind + other, "hair", "cape", "face"] + far + (near if kind == "hand" else []))
            ctrl.matrix_basis = Matrix.Identity(4)
            assert np.max(abs(sample(body, rig) - rest)) < 1e-5
        for digit in DIGITS:
            targets = [pose[f"CF-{digit}.{k:02}{side}"] for k in (1, 2, 3)]
            for bone in targets:
                bone.rotation_euler.x = .45
            others = [key + side for key in DIGITS if key != digit] + ["hand" + other]
            changes("finger_" + digit + side, [digit + side], others)
            for bone in targets:
                bone.matrix_basis = Matrix.Identity(4)
        for upper, lower, end in (("upper_arm", "forearm", "hand"), ("thigh", "shin", "foot")):
            master = pose[upper + "_parent" + side]
            fk = pose[lower + "_fk" + side]
            master["IK_FK"] = 1.
            sample(body, rig)
            a, b, c = (pose["DEF-" + k + side] for k in (upper, lower, end))
            initial = (b.head - a.head).angle(c.head - b.head)
            for angle in (90, 120):
                fk.matrix_basis = Matrix.Rotation(radians(angle) - initial, 4, "X")
                changes(end + "_FK" + str(angle) + side,
                        [end + side] + (near if end == "foot" else []),
                        [end + other, "hair", "cape", "face"] + far + (near if end == "hand" else []))
                actual = (b.head - a.head).angle(c.head - b.head)
                assert abs(actual - radians(angle)) < radians(1.)
            fk.matrix_basis = Matrix.Identity(4)
            master["IK_FK"] = 0.
            assert np.max(abs(sample(body, rig) - rest)) < 1e-5

    head = pose["head"]
    head.matrix = head.matrix @ Matrix.Rotation(.52, 4, 'Y')
    changes("head", ["face", "hair"], ["cape", "foot.L", "foot.R"])
    head.matrix_basis = Matrix.Identity(4)
    eyes = pose["CF-gaze"]
    eyes.location.x = .07
    changes("look", ["eye.L", "eye.R"], ["face", "hair", "mouth"])
    eyes.location.x = 0.
    face = pose["CF-face"]
    shape_matches = {}
    for prop, key in rig["cf_face_keys"].items():
        face[prop] = 1.
        applied = sample(body, rig)
        ref = np.zeros_like(rest)
        ref[keep] = r["delta"][list(r["targets"]).index(key)][r["order"][geometry.src[keep]]]
        error = np.linalg.norm(applied - rest - ref, axis=1)
        shape_matches[prop] = dict(max_err=float(error.max()),
                                   peak=float(np.linalg.norm(applied - rest, axis=1).max()))
        assert error.max() < 1.e-5, (prop, error.max())
        face[prop] = 0.
    output["shapes"] = shape_matches
    assert np.max(abs(sample(body, rig) - rest)) < 1e-5
    return output


def scene_setup(name, body, rig, destination=None):
    for text in bpy.data.texts:
        if text.name == rig.name + "_ui.py":
            text.use_module = False
    for mat in body.data.materials:
        if mat.use_nodes:
            tex = next((n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE'), None)
            if tex:
                mat.node_tree.nodes.active = tex
    scene = CTX.scene
    shade_example(body)
    scene.view_settings.view_transform = 'Standard'
    scene.name = name + " · Character Fit"
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, 120
    for area in CTX.screen.areas:
        if area.type == 'VIEW_3D':
            view = area.spaces.active
            view.overlay.show_floor = view.overlay.show_axis_x = view.overlay.show_axis_y = False
            view.overlay.show_relationship_lines = view.overlay.show_cursor = False
            view.show_region_ui = True
            view.shading.type = 'MATERIAL'
            view.shading.studio_light = 'studio.exr'
            view.shading.studiolight_background_alpha = 0.
            view.region_3d.view_perspective = 'ORTHO'
            view.region_3d.view_rotation = (.70710678, .70710678, 0., 0.)
            view.region_3d.view_location = (.36, 0., 1.1)
            view.region_3d.view_distance = 3.12
    assert bpy.ops.character_fit.pose() == {'FINISHED'}
    bpy.ops.pose.select_all(action='DESELECT')
    destination = DEST if destination is None else destination
    destination.mkdir(exist_ok=True, parents=True)
    CTX.preferences.filepaths.save_version = 0
    path = destination / f"{name}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    rig = bpy.data.objects["CF_Rig"]
    body = rig["cf_body"]
    assert not rig.animation_data.action
    assert all(f.driver.is_valid for f in body.data.shape_keys.animation_data.drivers)
    assert all(img.packed_file for img in bpy.data.images if img.type == 'IMAGE' and img.source == 'FILE')
    before = sample(body, rig)
    rig.pose.bones["CF-face"]["smile"] = .8
    assert np.linalg.norm(sample(body, rig) - before, axis=1).max() > .002
    print(name, "RELOAD OK", path, flush=True)


if __name__ == "__main__":
    assert bpy.app.background
    cf.register()
    anonymous = "--anonymous" in sys.argv
    keep_indices = "--keep-indices" in sys.argv
    requested = [x for x in sys.argv[sys.argv.index("--")+1:] if not x.startswith("--")] if "--" in sys.argv else []
    for name in MODELS:
        if requested and name not in requested:
            continue
        source = load(name)
        if anonymous:
            for k, mat in enumerate(source.data.materials):
                mat.name = f"Material.{k:03d}"
            source.name = source.data.name = "Anonymous"
            for k, img in enumerate(bpy.data.images):
                img.name = f"Image.{k:03d}"
            CTX.view_layer.update()
        assert CTX.scene.cf_settings.mode == 'AUTO'
        CTX.scene.cf_settings.static_clothes = False
        CTX.scene.cf_settings.knee_rings = not keep_indices
        with capture_weights() as captured:
            t0 = time.perf_counter()
            assert bpy.ops.character_fit.build() == {'FINISHED'}
            elapsed = time.perf_counter() - t0 - captured["overhead"]
        rig = CTX.active_object
        assert rig["cf_method"] == ("GROUPS" if anonymous else "LABELS")
        body = rig["cf_body"]
        geometry = Geometry(source, body, rig)
        assert bool(geometry.stats["cf_knee_strips"]) != keep_indices
        stats = dict(source=check_glb(name, source), result=verify_mesh(source, body, rig, geometry),
                     seconds=round(elapsed, 3), joints=joint_errors(rig, name))
        stats["result"].update(verify_weights(body, geometry, captured))
        del captured
        stats["tests"] = exercise(name, body, rig, geometry)
        out = PRIVATE / (("anonymous" if anonymous else "test") + ("_keep" if keep_indices else ""))
        if not anonymous:
            scene_setup(name, body, rig, destination=out if keep_indices else DEST)
        out.mkdir(exist_ok=True, parents=True)
        (out / (name + ".json")).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
