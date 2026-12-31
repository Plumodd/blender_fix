"""Create and independently reload the static-clothes fixtures in background.

Run with -- 桑多涅 or with no names to build all three. --check-only
tests the copy in memory. --anonymous never writes a sample scene.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_acceptance import cf, scene_setup
from mmd_io import MODELS, PRIVATE, DATA, array, load, check_glb, joint_errors
from knee_audit import Geometry


OUT = PRIVATE / "stationary"
SCENES = DATA / "静态服装"


def ints(collection, key="value"):
    return array(collection, key, dtype=np.int32)


def check_garment(source, obj):
    assert obj.get("cf_static") and obj.get("cf_original") == source
    assert not obj.parent and not obj.constraints and not obj.modifiers
    assert not obj.animation_data and not obj.data.animation_data
    assert not obj.vertex_groups and not obj.data.shape_keys.animation_data
    a, b = source.data, obj.data
    assert a != b and a.shape_keys != b.shape_keys
    assert list(a.materials) == list(b.materials) and a.uv_layers.keys() == b.uv_layers.keys()
    assert np.array_equal(np.asarray(source.matrix_world), np.asarray(obj.matrix_world))
    ids = ints(b.attributes["CF_SourceIndex"].data)
    assert len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < len(a.vertices)
    assert np.array_equal(array(a.vertices, 'co', 3)[ids], array(b.vertices, 'co', 3))
    # Verify every corner of every retained triangle against the source.
    triangles = ints(a.loops, 'vertex_index').reshape(-1, 3)
    output = ids[ints(b.loops, 'vertex_index')].reshape(-1, 3)
    lookup = {tuple(row): i for i, row in enumerate(triangles.tolist())}
    src_face = np.array([lookup[tuple(row)] for row in output.tolist()])
    assert np.unique(src_face).size == len(output)
    assert np.array_equal(ints(a.polygons, 'material_index')[src_face], ints(b.polygons, 'material_index'))
    for x, y in zip(a.uv_layers, b.uv_layers):
        reference = array(x.data, "uv", 2).reshape(-1, 3, 2)[src_face].reshape(-1, 2)
        assert np.array_equal(reference, array(y.data, "uv", 2))
    assert a.shape_keys.key_blocks.keys() == b.shape_keys.key_blocks.keys()
    for src, copied in zip(a.shape_keys.key_blocks, b.shape_keys.key_blocks):
        assert np.array_equal(array(src.data, "co", 3)[ids], array(copied.data, "co", 3))
    return ids, src_face


def check_view(rig, body, cloth):
    proxy = rig["cf_pose_proxy"]
    assert proxy.parent == rig and len(proxy.data.polygons) == 13378
    assert bpy.ops.character_fit.pose() == {'FINISHED'}
    assert bpy.ops.character_fit.select_control(part="FOOT_L") == {'FINISHED'}
    assert bpy.context.active_pose_bone.name == "foot_ik.L"
    for mode in ("BODY", "PROXY", "CLOTH", "ALL"):
        assert bpy.ops.character_fit.preview(mode=mode) == {'FINISHED'}
        bpy.context.view_layer.update()
        assert body.visible_get() == (mode in ('ALL', 'BODY'))
        assert cloth.visible_get() == (mode in ('ALL', 'CLOTH'))
        assert proxy.visible_get() == (mode == 'PROXY')
        assert proxy.hide_render and not body.hide_render and not cloth.hide_render
    bpy.ops.pose.select_all(action='DESELECT')
    assert bpy.ops.character_fit.select_clothes() == {'FINISHED'}
    assert bpy.context.active_object == cloth and bpy.context.mode == 'OBJECT'
    assert bpy.context.selected_objects == [cloth] and not body.visible_get()
    assert bpy.ops.character_fit.preview(mode='ALL') == {'FINISHED'}
    cloth.hide_render = True
    assert bpy.ops.character_fit.show() == {'FINISHED'}
    assert not proxy.visible_get() and not body.visible_get() and not cloth.visible_get()
    assert bpy.ops.character_fit.show() == {'FINISHED'}
    assert not proxy.visible_get() and body.visible_get() and cloth.visible_get() and proxy.hide_render
    assert cloth.hide_render
    cloth.hide_render = False


def build(name, anonymous=False, check_only=False):
    source = load(name)
    if anonymous:
        for k, mat in enumerate(source.data.materials):
            mat.name = f"Material.{k:03d}"
        source.name = source.data.name = "Anonymous"
        for k, img in enumerate(bpy.data.images):
            img.name = f"Image.{k:03d}"
        bpy.context.view_layer.update()
    cfg = bpy.context.scene.cf_settings
    assert cfg.static_clothes and cfg.mode == 'AUTO'
    start = time.perf_counter()
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    elapsed = time.perf_counter() - start
    rig = bpy.context.active_object
    body, cloth = rig["cf_body"], rig["cf_cloth_0"]
    assert rig['cf_static_clothes'] and rig['cf_cloth_count'] == 1
    assert rig['cf_method'] == ('GROUPS' if anonymous else 'LABELS')
    assert rig['cf_digit_hands'] == 2 and len(rig['cf_face_keys']) == 4
    assert rig.get('cf_knee_strips', 0) > 0
    assert not source.data.shape_keys.animation_data and not source.vertex_groups
    assert not source.modifiers and source.hide_get()
    if not anonymous:
        check_glb(name, source)
    ids, faces = check_garment(source, cloth)
    geometry = Geometry(source, body, rig)
    src_indices = geometry.src[geometry.kept]
    for src, new in zip(source.data.shape_keys.key_blocks, body.data.shape_keys.key_blocks):
        assert src.name == new.name
        assert np.array_equal(array(src.data, "co", 3)[src_indices], array(new.data, "co", 3)[geometry.kept])
    assert len(body.data.shape_keys.key_blocks) == len(source.data.shape_keys.key_blocks) + 28
    norm = np.array([sum(g.weight for g in v.groups) for v in body.data.vertices])
    assert np.max(abs(norm - 1.)) < 1e-6 and body.parent == rig
    assert body.find_armature() == rig
    assert not any(rig.get("cf_" + layer + s) for layer in ("sash", "skirt", "band", "cuff")
                   for s in (".L", ".R")), "Cloth corrective still attached to body"
    check_view(rig, body, cloth)
    mats = ints(source.data.polygons, "material_index")
    stats = dict(name=name, method=rig["cf_method"], version=rig["cf_version"],
                 seconds=round(elapsed, 3), source_faces=len(mats), stationary_faces=len(faces),
                 stationary_vertices=len(ids), body_vertices=len(body.data.vertices),
                 body_faces=len(body.data.polygons), original_keys=len(source.data.shape_keys.key_blocks)-1,
                 max_weight_error=float(np.max(abs(norm - 1.))), body=geometry.stats,
                 mean_mm=float(1000*np.mean(list(joint_errors(rig, name).values()))),
                 slots=[dict(name=m.name, total=int(np.sum(mats == k)),
                             static=int(np.sum(mats[faces] == k))) for k, m in enumerate(source.material_slots)])
    print("SPLIT OK", name, stats["stationary_faces"], stats["body_vertices"],
          rig.get("cf_knee_quads"), "knee faces", flush=True)
    if not anonymous and not check_only:
        scene_setup(name, body, rig, destination=SCENES)
        path = SCENES / (name + ".blend")
        stats["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        reloaded = bpy.data.objects["CF_Rig"]
        check_garment(reloaded['cf_src_0'], reloaded['cf_cloth_0'])
    dest = OUT / ("anonymous" if anonymous else "check" if check_only else "default")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / (name + ".json")).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    assert bpy.app.background and '--factory-startup' in sys.argv and '--disable-autoexec' in sys.argv
    cf.register()
    args = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    names = [x for x in args if not x.startswith("--")] or MODELS
    assert set(names) <= set(MODELS)
    for name in names:
        build(name, "--anonymous" in args, "--check-only" in args)
