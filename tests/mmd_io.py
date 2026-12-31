"""Read-only evaluation of the artist data. Never imported by Character Fit."""
from pathlib import Path
import json
import sys
import time

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MMD实测"
PRIVATE = ROOT / "work/mmd"
MODELS = ("少女", "桑多涅", "林尼")


def reference(name):
    ref = PRIVATE / "reference" / name
    with np.load(ref.with_suffix(".npz"), allow_pickle=False) as arrays:
        record = dict(arrays)
    record.update(json.loads(ref.with_suffix(".json").read_text(encoding="utf8")))
    return record


def array(collection, key, width=1, dtype=np.float32):
    data = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(key, data)
    return data.reshape((-1, width)) if width > 1 else data


def knee_summary(rig):
    """Count actual keys and follower layers, including files predating contact keys."""
    keys = rig["cf_body"].data.shape_keys
    names = keys.key_blocks.keys() if keys else []
    flexion = sum(k.startswith("CF_Knee.") for k in names)
    contact = sum(k.startswith("CF_Contact.") for k in names)
    layers = {side: {layer: int(rig.get("cf_" + layer + side, 0))
                     for layer in ("knee", "band", "cuff", "sash", "skirt")}
              for side in (".L", ".R")}
    return dict(knee_correctives=flexion + contact, knee_flexion_keys=flexion,
                knee_contact_keys=contact, knee_layer_vertices=layers)


def load(name):
    assert bpy.app.background, "Run in a separate factory-startup Blender process"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = DATA / "GLB" / (name + ".glb")
    assert bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False,
                                     import_pack_images=True) == {'FINISHED'}
    source, = list(bpy.context.scene.objects)
    assert source.type == 'MESH' and not source.vertex_groups
    assert not bpy.data.armatures and not source.modifiers and not source.parent
    assert not source.animation_data and not source.data.shape_keys.animation_data
    bpy.context.view_layer.objects.active = source
    source.select_set(True)
    bpy.context.view_layer.update()
    return source


def check_glb(name, obj):
    r = reference(name)
    v = obj.data.vertices
    assert len(v) == r["glb_vertices"] == r["pmx_vertices"]
    order = r["order"]
    assert len(np.unique(order)) == len(order)
    rest = array(v, "co", 3).astype(float)
    assert np.allclose(np.array(obj.matrix_world), np.eye(4), atol=1e-6)
    p_err = np.max(np.abs(rest - r["points"][order]))
    assert p_err < 2e-6, p_err
    loops = array(obj.data.loops, "vertex_index", dtype=np.int32)
    triangles = order[loops].reshape((-1, 3))
    assert np.array_equal(triangles, r["faces"]), (triangles.shape, r["faces"].shape)
    assert len(obj.data.uv_layers) == 1
    uv = array(obj.data.uv_layers[0].data, "uv", 2).astype(float)
    uv[:, 1] = 1 - uv[:, 1]
    uv_err = np.max(np.abs(uv - r["uv"][order[loops]]))
    assert uv_err < 1e-6
    assert len(obj.material_slots) == r["materials"]
    images = {n.image for mat in obj.data.materials for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"}
    assert len(images) == r["images"] and all(img and img.packed_file for img in images)
    targets = obj.data.shape_keys.key_blocks
    assert len(targets) == len(r["targets"]) + 1
    delta_error = 0.
    for label, expected in zip(r["targets"], r["delta"]):
        actual = array(targets[str(label)].data, "co", 3) - rest
        delta_error = max(delta_error, np.max(np.abs(actual - expected[order])))
    assert delta_error < 2e-6
    result = dict(vertices=len(v), triangles=len(triangles), materials=len(obj.material_slots),
                  images=len(images), morphs=len(targets) - 1, weight_groups=0,
                  p_err=float(p_err), uv_err=float(uv_err), morph_err=float(delta_error))
    print("GLB OK", name, result, flush=True)
    return result


def joint_errors(rig, name):
    r = reference(name)
    source = dict(zip(r["names"], r["bones"]))
    result = {}
    for suffix, prefix in ((".L", "左"), (".R", "右")):
        for cf, pmx in (("upper_arm", "腕"), ("forearm", "ひじ"), ("hand", "手首"),
                        ("thigh", "足"), ("shin", "ひざ"), ("foot", "足首")):
            bone = rig.data.bones["DEF-" + cf + suffix]
            actual = np.array(rig.matrix_world @ bone.head_local)
            result[cf + suffix] = float(np.linalg.norm(actual - source[prefix + pmx]))
    return result


def evaluate(cf, name, mode, check=False):
    obj = load(name)
    result = check_glb(name, obj) if check else {}
    bpy.context.scene.cf_settings.mode = mode
    start = time.perf_counter()
    try:
        status = bpy.ops.character_fit.build()
        assert status == {'FINISHED'}
    except RuntimeError as exc:
        result.update(status="failed", error=str(exc).strip())
        assert len(bpy.context.scene.objects) == 1
        return result
    seconds = time.perf_counter() - start
    rig = bpy.context.active_object
    body = rig["cf_body"]
    errors = joint_errors(rig, name)
    result.update(status="built", seconds=round(seconds, 3), joints=errors,
                  mean_mm=round(float(np.mean(list(errors.values()))) * 1000, 2),
                  worst_mm=round(max(errors.values()) * 1000, 2), template_p95=rig["cf_p95"],
                  template_overlaps=rig["cf_intersections"], output_vertices=len(body.data.vertices),
                  output_faces=len(body.data.polygons), output_groups=len(body.vertex_groups),
                  output_materials=len(body.data.materials),
                  output_shapes=len(body.data.shape_keys.key_blocks) - 1 if body.data.shape_keys else 0,
                  **knee_summary(rig))
    assert obj.hide_get() and not obj.vertex_groups
    return result


if __name__ == "__main__":
    base = "--baseline" in sys.argv
    sys.path.insert(0, str(ROOT / "dist/local" if base else ROOT))
    import character_fit as cf
    cf.register()
    print("TESTING", cf.__file__, cf.bl_info["version"])
    report = {}
    for name in MODELS:
        report[name] = {}
        for mode in ("KEEP", "RETOPO"):
            out = evaluate(cf, name, mode, mode == "KEEP")
            print("RESULT", name, mode, out, flush=True)
            report[name][mode] = out
        path = PRIVATE / ("baseline.json" if base else "current.json")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
