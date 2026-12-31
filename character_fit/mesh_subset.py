"""Keep a face subset on an independent object copy, without welding its seams."""
import bmesh
import bpy
import numpy as np

from .costume import _read


def _cut(source, mesh, keep):
    # Add the transfer indices on the temporary mesh only. Blender disambiguates
    # their names if an artist has already used one of them.
    names = {}
    bm = bmesh.new()
    try:
        for domain in ("POINT", "EDGE", "FACE", "CORNER"):
            tag = source.attributes.new("cf_subset_" + domain.lower(), 'INT', domain)
            tag.data.foreach_set("value", np.arange(len(tag.data), dtype=np.int32))
            names[domain] = tag.name
        bm.from_mesh(source)
        original_wires = {edge for edge in bm.edges if edge.is_wire}
        discard = [face for face in bm.faces if not keep[face.index]]
        if discard:
            bmesh.ops.delete(bm, geom=discard, context='FACES')
        # A pre-existing wire can be a cloth sewing spring. Keep it only
        # when both ends still belong to the retained surface. Edges made
        # loose by the cut itself must never become new sewing springs.
        wires = [edge for edge in bm.edges if edge.is_wire and
                 (edge not in original_wires or any(not v.link_faces for v in edge.verts))]
        if wires:
            bmesh.ops.delete(bm, geom=wires, context='EDGES')
        isolated = [v for v in bm.verts if not v.link_edges]
        if isolated:
            bmesh.ops.delete(bm, geom=isolated, context='VERTS')
        bm.normal_update()
        bm.to_mesh(mesh)
        return {domain: _read(mesh.attributes[name].data, "value")
                for domain, name in names.items()}
    finally:
        bm.free()
        for name in names.values():
            for data in (mesh, source):
                if name in data.attributes:
                    data.attributes.remove(data.attributes[name])


def _check_topology(source, mesh, keep, maps):
    counts = _read(source.polygons, "loop_total")
    loops = np.flatnonzero(np.repeat(keep, counts))
    corners = _read(source.loops, "vertex_index")
    edges = _read(source.loops, "edge_index")
    ends = _read(source.edges, "vertices", 2)
    used = np.zeros(len(source.vertices), dtype=bool)
    used[corners[loops]] = True
    # Derive the expected wire set independently from the source loop table.
    retained = np.ones(len(ends), dtype=bool)
    retained[edges] = False
    retained &= used[ends].all(axis=1)
    retained[edges[loops]] = True
    expected = dict(POINT=np.flatnonzero(used), EDGE=np.flatnonzero(retained),
                    FACE=np.flatnonzero(keep), CORNER=loops)
    for domain, ids in maps.items():
        if not np.array_equal(np.sort(ids), expected[domain]):
            raise ValueError(f"拆分网格时 {domain} 索引异常。")
    v, e, f, c = (maps[k] for k in ("POINT", "EDGE", "FACE", "CORNER"))
    # Check ordered face corners as well as their incident vertices and edges.
    offsets = _read(source.polygons, "loop_start")[f] - _read(mesh.polygons, "loop_start")
    if (not np.array_equal(counts[f], _read(mesh.polygons, "loop_total"))
            or not np.array_equal(c, np.arange(len(c)) + np.repeat(offsets, counts[f]))
            or not np.array_equal(corners[c], v[_read(mesh.loops, "vertex_index")])
            or not np.array_equal(edges[c], e[_read(mesh.loops, "edge_index")])
            or not np.array_equal(np.sort(ends[e], axis=1),
                                  np.sort(v[_read(mesh.edges, "vertices", 2)], axis=1))
            or not np.array_equal(_read(source.vertices, "co", 3, np.float32)[v],
                                  _read(mesh.vertices, "co", 3, np.float32))):
        raise ValueError("拆分网格时顶点或面角发生变化。")


def _refine_normals(mesh, expected):
    """Recover angles that Blender 4.5 rounds to zero near a fan axis."""
    layer = mesh.attributes.get("custom_normal")
    if not layer or layer.data_type != 'INT16_2D':
        return
    current = _read(mesh.corner_normals, "vector", 3, np.float32)
    error = np.linalg.norm(current - expected, axis=1)
    bad = error > .0001
    if not bad.any():
        return
    values = _read(layer.data, "value", 2)
    best = values[bad].copy()

    def decode(code):
        values[bad] = code
        layer.data.foreach_set("value", values.ravel())
        mesh.update()
        return _read(mesh.corner_normals, "vector", 3, np.float32)[bad].astype(float)

    def dot(a, b):
        return (a * b).sum(axis=1)

    try:
        # Measure each new fan's polar axis, reference tangent and angular
        # ranges using Blender's decoder. A signed short covers each arc.
        n = decode((0, 0))
        a = decode((16384, 0))
        b = decode((16384, 8192))
        x = a - dot(n, a)[:, None] * n
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)
        y = np.cross(n, x)

        def angles(v):
            u, w = dot(x, v), dot(y, v)
            return np.arctan2(np.hypot(u, w), dot(n, v)), np.mod(np.arctan2(w, u), 2.*np.pi)

        limits = np.column_stack((angles(a)[0], angles(b)[1])) * [32767./16384, 32767./8192]
        target = np.column_stack(angles(expected[bad]))
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(target <= limits, target/limits, (target-2.*np.pi)/(2.*np.pi-limits))
        code = np.rint(np.clip(np.nan_to_num(ratio), -1., 1.) * 32767).astype(np.int32)
        improved = np.linalg.norm(decode(code) - expected[bad], axis=1) < error[bad]
        best[improved] = code[improved]
    finally:
        values[bad] = best
        layer.data.foreach_set("value", values.ravel())
        mesh.update()


def _restore_normals(source, mesh, corners):
    # The packed normal is relative to its smooth fan. Reusing it is lossless
    # on uncut islands but can point the wrong way at a newly exposed boundary.
    expected = _read(source.corner_normals, "vector", 3, np.float32)[corners]
    current = _read(mesh.corner_normals, "vector", 3, np.float32)
    changed = np.any(current != expected, axis=1)
    if not changed.any() and mesh.has_custom_normals:
        return
    vertices = _read(mesh.loops, "vertex_index")
    untouched = np.ones(len(mesh.vertices), dtype=bool)
    untouched[vertices[changed]] = False
    mesh.normals_split_custom_set(expected.tolist())
    if untouched.any():
        layer = mesh.attributes["custom_normal"]
        values = _read(layer.data, "value", 2)
        original = _read(source.attributes["custom_normal"].data, "value", 2)
        keep = untouched[vertices]
        values[keep] = original[corners[keep]]
        layer.data.foreach_set("value", values.ravel())
    mesh.update()
    _refine_normals(mesh, expected)


def _restore_layers(source, mesh, maps):
    # BMesh can drop all-false flags, e.g. a UV pin layer when the last pin
    # was on a discarded island. Preserve even these empty named layers.
    for attr in source.attributes:
        if attr.is_required or (attr.name == "custom_normal" and source.has_custom_normals):
            continue
        layer = mesh.attributes.get(attr.name)
        if layer is None:
            layer = mesh.attributes.new(attr.name, attr.data_type, attr.domain)
        if (layer.domain, layer.data_type) != (attr.domain, attr.data_type):
            raise ValueError(f"拆分后属性类型发生变化：{attr.name}")
        ids = maps[attr.domain]
        if attr.data_type == 'STRING':
            for entry, index in zip(layer.data, ids):
                entry.value = attr.data[int(index)].value
            continue
        prop = next(p for p in attr.data[0].bl_rna.properties if p.identifier != 'rna_type')
        dtype = {'FLOAT': np.float32, 'INT': np.int32, 'BOOLEAN': bool}[prop.type]
        field, width = prop.identifier, max(1, prop.array_length)
        values = _read(attr.data, field, width, dtype)[ids]
        if not np.array_equal(values, _read(layer.data, field, width, dtype), equal_nan=True):
            layer.data.foreach_set(field, values.ravel())
            if not np.array_equal(values, _read(layer.data, field, width, dtype), equal_nan=True):
                raise ValueError(f"拆分后属性数据发生变化：{attr.name}")
    if source.uv_layers.keys() != mesh.uv_layers.keys() or list(source.materials) != list(mesh.materials):
        raise ValueError("拆分网格时 UV 图层或材质槽发生变化。")
    if source.attributes.active:
        mesh.attributes.active = mesh.attributes[source.attributes.active.name]
    mesh.update()
    if source.has_custom_normals:
        _restore_normals(source, mesh, maps["CORNER"])


def _check_deform(source, mesh, ids, groups):
    if source.shape_keys:
        original = source.shape_keys.key_blocks
        if not mesh.shape_keys or original.keys() != mesh.shape_keys.key_blocks.keys():
            raise ValueError("拆分网格时形态键发生变化。")
        for a, b in zip(original, mesh.shape_keys.key_blocks):
            if (a.relative_key.name != b.relative_key.name
                    or not np.array_equal(_read(a.data, "co", 3, np.float32)[ids],
                                          _read(b.data, "co", 3, np.float32))):
                raise ValueError(f"拆分后形态键坐标或相对引用发生变化：{a.name}")
    if groups:
        for vertex, index in zip(mesh.vertices, ids):
            old = source.vertices[int(index)]
            if {w.group: w.weight for w in vertex.groups} != {w.group: w.weight for w in old.groups}:
                raise ValueError("拆分网格时原始顶点组权重发生变化。")


def retain(obj, keep_faces):
    """Restrict a disposable mesh copy in place. Return new-to-old vertex indices.

    Keep the existing Mesh and Key IDs so external drivers remain connected.
    Retain original sewing edges whose endpoints both belong to kept faces.
    The caller must supply a local single-user copy and a boolean face mask.
    """
    if (obj.type != 'MESH' or obj.mode != 'OBJECT' or obj.library or obj.data.library
            or obj.data.users - int(obj.data.use_fake_user) > 1 or obj.data.is_editmode):
        raise ValueError("拆分需要物体模式下独立的本地网格副本。")
    mesh = obj.data
    keep = np.asarray(keep_faces)
    if keep.dtype != bool or keep.shape != (len(mesh.polygons),) or not keep.any():
        raise ValueError("需要与原面数一致且至少保留一个面的布尔数组。")
    source = mesh.copy()
    try:
        maps = _cut(source, mesh, keep)
        _check_topology(source, mesh, keep, maps)
        _restore_layers(source, mesh, maps)
        _check_deform(source, mesh, maps["POINT"], obj.vertex_groups)
        return maps["POINT"]
    finally:
        bpy.data.meshes.remove(source)
