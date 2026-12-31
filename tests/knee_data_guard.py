"""Run with Blender 4.5 -b -t 2 --factory-startup --disable-autoexec
--python-exit-code 1 -P tests/knee_data_guard.py. No scenes are saved.
"""
from contextlib import contextmanager
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import ROOT, array, load
from knee_audit import Geometry

sys.path.insert(0, str(ROOT))
import character_fit as cf
from character_fit import costume, knee_rebuild


def ints(data, field, width=1):
    return array(data, field, width, np.int32)


def snapshot(mesh, key_count=None):
    """Compare all source topology, UVs and morphs, ignoring appended rig keys."""
    keys = list(mesh.shape_keys.key_blocks)[:key_count]
    return (array(mesh.vertices, "co", 3).tobytes(),
            ints(mesh.edges, "vertices", 2).tobytes(),
            array(mesh.edges, "use_seam", dtype=bool).tobytes(),
            array(mesh.edges, "use_edge_sharp", dtype=bool).tobytes(),
            ints(mesh.loops, "vertex_index").tobytes(),
            ints(mesh.polygons, "loop_total").tobytes(),
            ints(mesh.polygons, "material_index").tobytes(), tuple(mesh.materials),
            tuple((layer.name, array(layer.data, "uv", 2).tobytes()) for layer in mesh.uv_layers),
            tuple((key.name, array(key.data, "co", 3).tobytes()) for key in keys))


@contextmanager
def trial(source, joints):
    obj = source.copy()
    obj.data = source.data.copy()
    bpy.context.collection.objects.link(obj)
    try:
        yield obj, costume.Profile(costume.names(obj), costume.labels(obj.data), joints, {}, {})
    finally:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def edge_keys(mesh):
    a, b = np.sort(ints(mesh.edges, "vertices", 2).astype(np.int64), axis=1).T
    return a * len(mesh.vertices) + b


def baseline(source, joints, points, rows):
    # Use real, normally removed knee diagonals so a no-op cannot pass as protection.
    with trial(source, joints) as (obj, profile):
        rig = {}
        xyz, weights = knee_rebuild.rebuild(obj, points, rows, profile, rig)
        assert rig["cf_knee_strips"] == 4 and len(xyz) == len(weights)
        rig["cf_joined"] = costume.quadrangulate(obj, xyz, profile)
        geometry = Geometry(source, obj, rig)
        removed = geometry.removed
        print("Two UV layers", geometry.stats, flush=True)
    with trial(source, joints) as (obj, profile):
        assert costume.quadrangulate(obj, points, profile) > 0
        edges = ints(source.data.edges, "vertices", 2)
        lost = ~np.isin(edge_keys(source.data), edge_keys(obj.data))
        candidates = np.flatnonzero(lost & removed[edges].all(axis=1))
        assert len(candidates)
        return removed, int(candidates[0])


def rejected(obj, profile, points, rows):
    mesh, labels, rig = obj.data, profile.labels.copy(), {}
    before = snapshot(mesh)
    count = len(bpy.data.meshes)
    xyz, weights = knee_rebuild.rebuild(obj, points, rows, profile, rig)
    assert xyz is points and weights is rows and obj.data == mesh and not rig
    assert np.array_equal(profile.labels, labels) and not hasattr(profile, "knee_reference")
    assert len(bpy.data.meshes) == count and snapshot(mesh) == before


def guard_cases(source, joints, points, rows):
    removed, index = baseline(source, joints, points, rows)
    for flag in ("use_seam", "use_edge_sharp"):
        with trial(source, joints) as (obj, profile):
            mesh = obj.data
            key = edge_keys(mesh)[index]
            setattr(mesh.edges[index], flag, True)
            assert costume.safe_attributes(mesh)
            rejected(obj, profile, points, rows)
            assert costume.quadrangulate(obj, points, profile) > 0
            saved, = np.flatnonzero(edge_keys(mesh) == key)
            assert getattr(mesh.edges[int(saved)], flag)
            print("Protected diagonal", index, flag, flush=True)

    with trial(source, joints) as (obj, profile):
        # A split only in the second layer must veto every affected strip.
        mesh = obj.data
        corners = ints(mesh.loops, "vertex_index")
        ids, first, counts = np.unique(corners, return_index=True, return_counts=True)
        selected = first[removed[ids] & (counts > 1)]
        assert len(selected)
        detail = mesh.uv_layers[1]
        uv = array(detail.data, "uv", 2)
        uv[selected, 1] += .25
        detail.data.foreach_set("uv", uv.ravel())
        assert costume.safe_attributes(mesh)
        rejected(obj, profile, points, rows)
        assert costume.quadrangulate(obj, points, profile) > 0
        after = array(mesh.uv_layers[1].data, "uv", 2)
        loops = ints(mesh.loops, "vertex_index")
        for corner in selected:
            v = corners[corner]
            assert np.array_equal(np.unique(uv[corners == v], axis=0),
                                  np.unique(after[loops == v], axis=0)), v
        print("Secondary UV splits preserved", len(selected), flush=True)

    for domain in ("POINT", "FACE", "CORNER", "EDGE"):
        with trial(source, joints) as (obj, profile):
            attr = obj.data.attributes.new("ArtistMask", "INT", domain)
            values = np.arange(len(attr.data), dtype=np.int32) + 7
            attr.data.foreach_set("value", values)
            assert not costume.safe_attributes(obj.data)
            rejected(obj, profile, points, rows)
            assert costume.quadrangulate(obj, points, profile) == 0
            assert np.array_equal(ints(obj.data.attributes["ArtistMask"].data, "value"), values)
            print("Artist attribute preserved", domain, len(values), flush=True)

    with trial(source, joints) as (obj, profile):
        obj.vertex_groups.new(name="Mask").add([index % len(points)], .375, 'REPLACE')
        rejected(obj, profile, points, rows)
    with trial(source, joints) as (obj, profile):
        obj.modifiers.new("Artist smooth", "SMOOTH")
        rejected(obj, profile, points, rows)


def bind_guard(source):
    ctx = bpy.context
    mesh = source.data
    keys = mesh.shape_keys
    before = snapshot(mesh)
    attr = mesh.attributes.new("ArtistID", "INT", "FACE")
    ids = np.arange(len(attr.data), dtype=np.int32) + 17
    attr.data.foreach_set("value", ids)
    source.vertex_groups.new(name="Mask").add([0], .375, 'REPLACE')
    old = bpy.data.objects.new("Original", bpy.data.armatures.new("Original"))
    ctx.collection.objects.link(old)
    mod = source.modifiers.new("Original", 'ARMATURE')
    mod.object = old
    ctx.view_layer.update()
    try:
        cf.pipeline._source(ctx, source)
    except ValueError as error:
        assert "已有骨架" in str(error), error
    else:
        raise AssertionError("A live armature must block rebuilding")
    mod.show_viewport = False
    ctx.scene.cf_settings.mode = 'AUTO'
    ctx.scene.cf_settings.static_clothes = False
    ctx.scene.cf_settings.knee_rings = True
    assert bpy.ops.character_fit.build() == {'FINISHED'}
    rig = ctx.active_object
    body = rig["cf_body"]
    assert rig["cf_mode"] == "COSTUME" and rig["cf_src_0"] == source
    assert not rig.get("cf_knee_strips") and rig["cf_joined"] == 0
    assert source.data == mesh and mesh.shape_keys == keys and not keys.animation_data
    assert not source.parent and source.modifiers[0] == mod and mod.object == old
    assert not mod.show_viewport and source.vertex_groups.keys() == ["Mask"]
    assert body.data != mesh and body.data.shape_keys != keys and body.parent == rig
    assert len(body.modifiers) == 1 and body.modifiers[0].object == rig
    assert snapshot(mesh) == before == snapshot(body.data, len(keys.key_blocks))
    for obj in (source, body):
        assert obj.vertex_groups["Mask"].weight(0) == .375
        assert np.array_equal(ints(obj.data.attributes["ArtistID"].data, "value"), ids)
    deform = {b.name for b in rig.data.bones if b.use_deform}
    groups = {g.index for g in body.vertex_groups if g.name in deform}
    mass = [sum(g.weight for g in v.groups if g.group in groups) for v in body.data.vertices]
    err = np.max(np.abs(np.asarray(mass) - 1.))
    assert err < 1.e-6 and source.hide_get()
    assert bpy.ops.character_fit.show() == {'FINISHED'} and not source.hide_get()
    print("Original binding intact", len(mass), "vertices, max mass error", err, flush=True)


def main():
    assert bpy.app.background
    cf.register()
    try:
        source = load("桑多涅")
        mesh = source.data
        uv = array(mesh.uv_layers[0].data, "uv", 2)
        uv[:, 0] *= -1.
        mesh.uv_layers.new(name="Detail").data.foreach_set("uv", uv.ravel())
        points = cf.pipeline._points(source)
        joints = costume.landmarks(source, points)
        guard_cases(source, joints, points, [{"test": 1.}] * len(points))
        bind_guard(source)
        print("KNEE DATA GUARDS PASSED", bpy.app.version_string, flush=True)
    finally:
        cf.unregister()


if __name__ == "__main__":
    main()
