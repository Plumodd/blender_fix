"""Test Blender's real ZIP install in fresh, isolated script and config dirs.

Set BLENDER_USER_SCRIPTS and BLENDER_USER_CONFIG to separate new directories
under this repo's work/ before running Blender:
blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
    -P tests/archive_install.py -- releases/0.4.0/CharacterFit-0.4.0.zip
"""
from math import radians
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import bpy
import numpy as np
from mathutils import Matrix


def source_state(obj):
    """Record artist data, allowing the build to change object visibility."""
    mesh = obj.data
    assert not obj.vertex_groups and not obj.modifiers and not mesh.shape_keys.animation_data
    assert "CF_SourceIndex" not in mesh.attributes and "CF_KneePatch" not in mesh.attributes
    return (
        mesh, mesh.shape_keys, tuple(mesh.materials),
        array(mesh.vertices, "co", 3).tobytes(),
        array(mesh.edges, "vertices", 2, np.int32).tobytes(),
        array(mesh.loops, "vertex_index", dtype=np.int32).tobytes(),
        array(mesh.polygons, "loop_total", dtype=np.int32).tobytes(),
        array(mesh.polygons, "material_index", dtype=np.int32).tobytes(),
        tuple((uv.name, array(uv.data, "uv", 2).tobytes()) for uv in mesh.uv_layers),
        tuple((key.name, key.value, array(key.data, "co", 3).tobytes())
              for key in mesh.shape_keys.key_blocks),
    )


def check_correctives(rig, body, original):
    keys = body.data.shape_keys
    assert keys != original and keys.use_relative and keys.animation_data
    angles = character_fit.pipeline.knee.KNOTS[1:]
    assert len(angles) == 13
    sides = (".L", ".R")
    knees = {s: [f"CF_Knee{s}.{angle:03d}" for angle in angles] for s in sides}
    expected = knees[".L"] + knees[".R"] + ["CF_Contact" + s for s in sides]
    assert keys.key_blocks.keys() == original.key_blocks.keys() + expected
    for name in expected:
        key = keys.key_blocks[name]
        curve = keys.animation_data.drivers.find(key.path_from_id("value"))
        assert not key.mute and curve and not curve.mute and curve.is_valid, name
        assert curve.driver.is_simple_expression and curve.driver.is_valid, name

    # Exercise both the bend and twist terms without enabling Python auto-execution.
    for side, other in (sides, sides[::-1]):
        assert rig["cf_knee" + side] > 20
        master = rig.pose.bones["thigh_parent" + side]
        shin = rig.pose.bones["shin_fk" + side]
        switch, basis = master["IK_FK"], shin.matrix_basis.copy()
        try:
            master["IK_FK"] = 1.
            shin.matrix_basis = Matrix.Rotation(radians(120), 4, "X") @ Matrix.Rotation(radians(8), 4, "Y")
            rig.update_tag()
            bpy.context.view_layer.update()
            assert abs(sum(keys.key_blocks[k].value for k in knees[side]) - 1.) < 1.e-4, side
            assert keys.key_blocks["CF_Contact" + side].value > 0., side
            assert all(abs(keys.key_blocks[k].value) < 1.e-6
                       for k in knees[other] + ["CF_Contact" + other]), other
        finally:
            master["IK_FK"], shin.matrix_basis = switch, basis
            rig.update_tag()
            bpy.context.view_layer.update()
    assert all(abs(keys.key_blocks[k].value) < 1.e-6 for k in expected)


root = Path(__file__).resolve().parents[1]
archive = Path(sys.argv[sys.argv.index("--") + 1]).resolve(strict=True)
flags = sys.argv[:sys.argv.index("--")]
if (not bpy.app.background or "--factory-startup" not in flags or "--disable-autoexec" not in flags
        or bpy.context.preferences.filepaths.use_scripts_auto_execute):
    raise RuntimeError("Use Blender -b --factory-startup --disable-autoexec.")
for name in ("SCRIPTS", "CONFIG"):
    expected = Path(os.environ["BLENDER_USER_" + name]).resolve(strict=True)
    actual = Path(bpy.utils.user_resource(name)).resolve(strict=True)
    if expected != actual or (root / "work").resolve() not in actual.parents:
        raise RuntimeError(f"Refusing non-isolated {name} path: {actual}")
scripts = Path(bpy.utils.user_resource('SCRIPTS'))
config = Path(bpy.utils.user_resource('CONFIG'))
dest = scripts / "addons" / "character_fit"
if scripts == config or (config / "userpref.blend").exists() or dest.exists():
    raise RuntimeError("Use separate fresh SCRIPTS and CONFIG folders.")

with ZipFile(archive) as bundle:
    assert bundle.testzip() is None
    for name in bundle.namelist():
        path = Path(name)
        assert path.parent.as_posix() == "character_fit"
        assert path.suffix == ".py" or path.name in {"CREDITS.txt", "hm08.npz"}
    assert bpy.ops.preferences.addon_install(
        filepath=str(archive), overwrite=False, enable_on_install=False) == {'FINISHED'}
    for name in bundle.namelist():
        assert (scripts / "addons" / name).read_bytes() == bundle.read(name)

assert bpy.ops.preferences.addon_enable(module="character_fit") == {'FINISHED'}
import character_fit

assert Path(character_fit.__file__).resolve() == (dest / "__init__.py").resolve()
version = ".".join(map(str, character_fit.bl_info["version"]))
assert archive.name == f"CharacterFit-{version}.zip"
assert bpy.context.scene.cf_settings.mode == 'AUTO'
assert bpy.context.scene.cf_settings.knee_rings
assert bpy.context.scene.cf_settings.static_clothes
assert bpy.ops.character_fit.build.poll()
assert len(character_fit.pipeline.fitting.load_template()["coords"]) == 13380
sample = root / "MMD实测" / "GLB" / "桑多涅.glb"
if sample.exists():
    # Only test helpers go on the path. The add-on must come from the installed ZIP.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from knee_audit import Geometry
        from mmd_io import array
    finally:
        sys.path.pop(0)
    assert bpy.ops.import_scene.gltf(filepath=str(sample), import_pack_images=True,
                                     merge_vertices=False) == {'FINISHED'}
    source = bpy.context.active_object
    assert source.type == 'MESH' and not source.vertex_groups
    before = source_state(source)
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    rig = bpy.context.active_object
    assert rig["cf_version"] == version and rig["cf_mode"] == "COSTUME"
    body = rig["cf_body"]
    garment = rig["cf_cloth_0"]
    assert garment.get("cf_original") == source and len(garment.data.polygons)
    assert not garment.modifiers and not garment.parent and not garment.constraints
    assert not garment.data.shape_keys.animation_data and garment.data != source.data
    assert rig["cf_src_0"] == source and body != source and body.data != source.data
    assert source_state(source) == before
    geometry = Geometry(source, body, rig)
    assert geometry.stats["cf_knee_strips"] >= 2 and geometry.stats["cf_knee_quads"] > 0
    assert all((patch & ~geometry.kept).any() for patch in geometry.patch_vertices.values())
    check_correctives(rig, body, source.data.shape_keys)
    assert source_state(source) == before
    assert rig["cf_digit_hands"] == 2 and len(rig["cf_face_keys"]) == 4
    assert bpy.ops.character_fit.pose() == {'FINISHED'}
    assert bpy.ops.character_fit.select_control(part='FOOT_L') == {'FINISHED'}
    assert bpy.context.active_pose_bone.name == 'foot_ik.L'
    assert bpy.ops.character_fit.preview(mode='PROXY') == {'FINISHED'}
    assert rig["cf_pose_proxy"].visible_get() and not garment.visible_get()
    assert bpy.ops.character_fit.preview(mode='ALL') == {'FINISHED'}
    assert not rig["cf_pose_proxy"].visible_get() and garment.visible_get()
    assert bpy.ops.character_fit.select_clothes() == {'FINISHED'}
    assert bpy.context.mode == 'OBJECT' and bpy.context.active_object == garment
    assert not body.visible_get() and not garment.hide_render
    assert bpy.ops.character_fit.preview(mode='ALL') == {'FINISHED'}
    assert body.visible_get() and bpy.context.active_object == rig
    print("Installed ZIP built and entered pose mode, 28 native knee drivers passed", geometry.stats)
    assert bpy.ops.character_fit.show() == {'FINISHED'}
    assert bpy.context.active_object == source
    bpy.context.scene.cf_settings.static_clothes = False
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    combined = bpy.context.active_object
    assert not combined.get("cf_cloth_count") and combined != rig
    check_correctives(combined, combined["cf_body"], source.data.shape_keys)
    assert Geometry(source, combined["cf_body"], combined).stats["cf_knee_strips"] >= 2
    assert source_state(source) == before
    print("Combined skinning compatibility path passed")
else:
    print("Skipping costume build and knee checks, missing sample", sample)
assert bpy.ops.preferences.addon_disable(module="character_fit") == {'FINISHED'}
assert not hasattr(bpy.types.Scene, "cf_settings")
assert not (config / "userpref.blend").exists()
print("ZIP install, load, registration and disable passed", version, dest)
