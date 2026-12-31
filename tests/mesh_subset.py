"""blender -b -t 1 --factory-startup --disable-autoexec --python-exit-code 1 -P tests/mesh_subset.py"""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from character_fit.mesh_subset import retain


def fixture():
    mesh = bpy.data.meshes.new("Split")
    # Faces 0 and 1 share an edge and material. Vertices 4 and 6 deliberately
    # coincide, but have independent normals, UVs and shape-key values.
    xyz = [(0, 0, 0), (1, 0, 0), (2, 0, .2), (0, 1, 0), (1, 1, 0), (2, 1, .2),
           (1, 1, 0), (1, 2, 0), (2, 2, .2), (3, 0, 0), (4, 0, 0), (5, 0, 0)]
    # The first three loose edges join panels. The other two run to loose
    # vertices and must not survive, even when every face is retained.
    wires = [(4, 6), (3, 8), (2, 7), (5, 9), (9, 10)]
    mesh.from_pydata(xyz, wires, [(0, 1, 4, 3), (1, 2, 5, 4), (6, 5, 8), (6, 8, 7)])
    for name in ("Coat", "Body", "Unused"):
        mesh.materials.append(bpy.data.materials.new(name))
    for f in mesh.polygons:
        f.material_index = f.index // 2
        f.use_smooth = True
    for edge in mesh.edges:
        if edge.key in ((1, 4), (4, 6), (3, 8)):
            edge.use_seam = True
            edge.use_edge_sharp = True
    for name in ("Base", "Detail"):
        uv = mesh.uv_layers.new(name=name)
        for i, x in enumerate(uv.data):
            x.uv = (.02 * i, .03 * i + (name == "Detail"))
    mesh.uv_layers[0].data[0].pin_uv = True
    mesh.uv_layers[1].active = True
    mesh.uv_layers[1].active_render = True
    for domain in ("POINT", "EDGE", "FACE", "CORNER"):
        tag = mesh.attributes.new("cf_subset_" + domain.lower(), "INT", domain)
        tag.data.foreach_set("value", np.arange(len(tag.data), dtype=np.int32) + 10)
    for kind in ("FLOAT", "INT8", "BOOLEAN", "INT16_2D", "INT32_2D", "QUATERNION",
                 "FLOAT4X4", "FLOAT_VECTOR", "STRING"):
        field = mesh.attributes.new("Artist_" + kind, kind, "POINT")
        if kind == "STRING":
            for i, x in enumerate(field.data):
                x.value = f"v{i}".encode()
    attr = mesh.color_attributes.new(name="Paint", type="BYTE_COLOR", domain="CORNER")
    for i, x in enumerate(attr.data):
        x.color = (i / 20, .2, .8, 1.)
    mesh.attributes.active = mesh.attributes["cf_subset_face"]
    mesh.normals_split_custom_set([(0., .6, .8) if i < 8 else (.6, 0., .8)
                                   for i in range(len(mesh.loops))])
    obj = bpy.data.objects.new("Source", mesh)
    bpy.context.collection.objects.link(obj)
    group = obj.vertex_groups.new(name="Artist")
    for v in mesh.vertices:
        group.add([v.index], (v.index + 1) / 16., "REPLACE")
    obj.shape_key_add(name="Basis")
    first = obj.shape_key_add(name="Smile")
    second = obj.shape_key_add(name="Cheek")
    for i in range(len(xyz)):
        first.data[i].co.y += .025 * i
        second.data[i].co.z += .05 * i
    second.relative_key = first
    controller = bpy.data.objects.new("Controller", None)
    bpy.context.collection.objects.link(controller)
    controller["slider"] = .375
    driver = second.driver_add("value").driver
    driver.type = 'AVERAGE'
    var = driver.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id = controller
    var.targets[0].data_path = '["slider"]'
    bpy.context.view_layer.update()
    return obj


def test(source, mask):
    obj = source.copy()
    obj.data = source.data.copy()
    bpy.context.collection.objects.link(obj)
    old, mesh = source.data, obj.data
    keys = mesh.shape_keys
    names = set(mesh.attributes.keys())
    counts = len(bpy.data.meshes), len(bpy.data.shape_keys)
    ids = retain(obj, mask)
    assert counts == (len(bpy.data.meshes), len(bpy.data.shape_keys))
    assert mesh == obj.data and keys == mesh.shape_keys and ids.dtype == np.int32
    assert set(mesh.attributes.keys()) == names, (names, mesh.attributes.keys())
    faces = [f for f, selected in zip(old.polygons, mask) if selected]
    assert len(mesh.polygons) == len(faces)
    assert ids.tolist() == sorted({v for f in faces for v in f.vertices})
    surface = {key for f in faces for key in f.edge_keys}
    sewing = {key for key in ((4, 6), (3, 8), (2, 7)) if set(key) <= set(ids)}
    actual = {tuple(sorted(int(ids[i]) for i in edge.vertices)) for edge in mesh.edges}
    assert actual == surface | sewing, (actual, surface, sewing)
    assert list(mesh.materials) == list(old.materials)
    assert mesh.attributes.active.name == old.attributes.active.name
    assert mesh.uv_layers.active.name == "Detail" and mesh.uv_layers["Detail"].active_render
    old_edges = {edge.key: edge for edge in old.edges}
    for edge in mesh.edges:
        key = tuple(sorted(int(ids[i]) for i in edge.vertices))
        original = old_edges[key]
        assert edge.use_seam == original.use_seam and edge.use_edge_sharp == original.use_edge_sharp
        if key in ((4, 6), (3, 8)):
            assert edge.use_seam and edge.use_edge_sharp
        assert mesh.attributes["cf_subset_edge"].data[edge.index].value == original.index + 10
    for f, g in zip(faces, mesh.polygons):
        assert f.material_index == g.material_index
        assert mesh.attributes["cf_subset_face"].data[g.index].value == f.index + 10
        assert list(f.vertices) == [int(ids[i]) for i in g.vertices]
        for i, j in zip(f.loop_indices, g.loop_indices):
            assert mesh.attributes["cf_subset_corner"].data[j].value == i + 10
            assert (old.corner_normals[i].vector - mesh.corner_normals[j].vector).length < .0002
            for layer in old.uv_layers:
                expected, actual = layer.data[i], mesh.uv_layers[layer.name].data[j]
                assert expected.uv == actual.uv and expected.pin_uv == actual.pin_uv
            assert old.attributes["Paint"].data[i].color[:] == mesh.attributes["Paint"].data[j].color[:]
    for new, old_id in enumerate(ids.tolist()):
        assert mesh.attributes["cf_subset_point"].data[new].value == old_id + 10
        assert mesh.attributes["Artist_STRING"].data[new].value == f"v{old_id}".encode()
        assert obj.vertex_groups[0].weight(new) == source.vertex_groups[0].weight(old_id)
        for a, b in zip(keys.key_blocks, old.shape_keys.key_blocks):
            assert a.data[new].co == b.data[old_id].co
    assert keys.key_blocks["Cheek"].relative_key == keys.key_blocks["Smile"]
    assert len(keys.animation_data.drivers) == 1
    controller = keys.animation_data.drivers[0].driver.variables[0].targets[0].id
    controller["slider"] = 1. - controller["slider"]
    controller.update_tag()
    bpy.context.view_layer.update()
    assert abs(keys.key_blocks["Cheek"].value - controller["slider"]) < 1.e-6
    assert len(old.vertices) == 12 and len(old.polygons) == 4
    print("Retained", ids.tolist(), "sewing", sorted(sewing), "from", mask, flush=True)


def check_cut_normals():
    # The retained triangle's reference axes differ from those of the
    # two-face smooth fan. A small azimuth must not snap to zero at the cut.
    for normal in ((.6, .003, .8), (.003, .6, .8)):
        mesh = bpy.data.meshes.new("Fold")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -.7, .5)], [],
                         [(0, 1, 2), (1, 0, 3)])
        for face in mesh.polygons:
            face.use_smooth = True
        direction = np.asarray(normal) / np.linalg.norm(normal)
        mesh.normals_split_custom_set([direction.tolist()] * 6)
        old = [mesh.corner_normals[i].vector.copy() for i in range(3)]
        obj = bpy.data.objects.new("Fold", mesh)
        assert retain(obj, [True, False]).tolist() == [0, 1, 2]
        error = max((a - b.vector).length for a, b in zip(old, mesh.corner_normals))
        assert error < .00015, (normal, error)
        print("Split normal error", error, flush=True)


def main():
    assert bpy.app.background
    obj = fixture()
    for mask in ([False] * 4, [True], [1, 0, 0, 1], np.ones((4, 1), dtype=bool)):
        try:
            retain(obj, mask)
        except ValueError:
            assert len(obj.data.vertices) == 12 and len(obj.data.polygons) == 4
        else:
            raise AssertionError("Invalid face mask accepted")
    linked = obj.copy()
    try:
        retain(linked, [True, False, False, True])
    except ValueError:
        assert linked.data == obj.data and len(obj.data.polygons) == 4
    else:
        raise AssertionError("Shared mesh accepted")
    finally:
        bpy.data.objects.remove(linked)
    # The third mask leaves both ends of (4, 5) on retained faces but drops
    # its sole incident face. That original surface edge must disappear.
    for mask in ([False, True, True, False], [True, False, False, True],
                 [True, False, True, False], [True] * 4):
        test(obj, mask)
    plain = bpy.data.meshes.new("Plain")
    plain.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                      [(0, 1, 2), (0, 2, 3)])
    detached = bpy.data.objects.new("Plain", plain)
    plain.use_fake_user = True
    assert retain(detached, [False, True]).tolist() == [0, 2, 3]
    assert not plain.has_custom_normals and not plain.shape_keys and len(plain.edges) == 3
    check_cut_normals()
    print("MESH SUBSET PASSED", bpy.app.version_string, flush=True)


if __name__ == "__main__":
    main()
