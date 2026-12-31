"""MakeHuman weights → fitted Rigify bones, in world coordinates."""

from math import isfinite

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


_CENTRE = {
    "root": "spine", "spine05": "spine", "spine04": "spine",
    "spine03": "spine.001", "spine02": "spine.002", "spine01": "spine.003",
    "neck01": "spine.004", "neck03": "spine.005", "head": "spine.006",
}
_SIDE = {"clavicle": "shoulder", "shoulder01": "shoulder",
         "wrist": "hand", "foot": "foot", "breast": "breast", "pelvis": "pelvis"}
_LIMB = {"upperarm": "upper_arm", "lowerarm": "forearm",
         "upperleg": "thigh", "lowerleg": "shin"}
_HEAD = "DEF-spine.006"


def _targets(name, extra):
    # The base body's 'eye' weights are small contributions on the socket.
    # Actual eyeballs get their own rigid groups outside this function.
    if name.startswith("eye."):
        return ((_HEAD, 1.0),)
    if name in extra:
        return ((extra[name], 1.0),)
    if name == "neck02":
        return (("DEF-spine.004", .5), ("DEF-spine.005", .5))
    if name in _CENTRE:
        return (("DEF-" + _CENTRE[name], 1.0),)
    part, side = name[:-2], name[-2:]
    if side in (".L", ".R"):
        if part in _SIDE:
            return (("DEF-" + _SIDE[part] + side, 1.0),)
        if part.startswith(("finger", "metacarpal")):
            return (("DEF-hand" + side, 1.0),)
        if part.startswith("toe"):
            return (("DEF-toe" + side, 1.0),)
        if part[:-2] in _LIMB:
            return (("DEF-" + _LIMB[part[:-2]] + side, 1.0),)
    # Face and tongue when the user generates only the body controls.
    return ((_HEAD, 1.0),)


def _split_twist(groups, coords, rig):
    """Repartition *total* segment mass, preserving elbow/knee envelopes.

    The source upper leg/arm split is near the proximal joint. Rigify's
    subdivision is near the middle of the limb. Reusing the original split
    would transfer twist to the wrong location.
    """
    for part in _LIMB.values():
        for side in (".L", ".R"):
            key = "DEF-" + part + side
            second = key + ".001"
            if key not in groups or second not in rig.data.bones:
                continue
            first_bone, second_bone = rig.data.bones[key], rig.data.bones[second]
            a = np.array(rig.matrix_world @ first_bone.head_local)
            b = np.array(rig.matrix_world @ first_bone.tail_local)
            end = np.array(rig.matrix_world @ second_bone.tail_local)
            axis = end - a
            length2 = axis @ axis
            if length2 <= 1e-16:
                raise ValueError(f"{key} 骨段长度过小。")
            t = ((coords - b) @ axis) / length2
            ramp = np.clip(.5 + t / .42, 0.0, 1.0)
            ramp = ramp * ramp * (3.0 - 2.0 * ramp)
            groups[second] = groups[key] * ramp
            groups[key] -= groups[second]


def _normalize(row):
    total = sum(row.values())
    if total <= 0.0 or not isfinite(total):
        raise ValueError("遇到空权重或无效权重。")
    for name in row:
        row[name] /= total


def weights(template, coords, rig, extra):
    """Return one normalized deform group dictionary per fitted vertex."""
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("拟合网格坐标无效。")
    indices = np.asarray(template["wi"], dtype=np.intp)
    labels = np.asarray(template["wb"], dtype=np.intp)
    values = np.asarray(template["wv"], dtype=np.float64)
    valid = (indices >= 0) & (indices < len(xyz)) & (values > 0.0) & np.isfinite(values)
    groups = {}
    for label, name in enumerate(template["names"]):
        mask = valid & (labels == label)
        if not mask.any():
            continue
        channel = np.bincount(indices[mask], weights=values[mask], minlength=len(xyz))
        for bone, scale in _targets(str(name), extra):
            if bone in groups:
                groups[bone] += scale * channel
            else:
                groups[bone] = scale * channel
    _split_twist(groups, xyz, rig)
    rows = [{} for _ in xyz]
    for name, channel in groups.items():
        bone = rig.data.bones.get(name)
        if not bone or not bone.use_deform:
            raise ValueError(f"找不到可变形骨骼 {name}。")
        for index in np.flatnonzero(channel > 1e-8):
            rows[index][name] = float(channel[index])
    if not any(rows):
        raise ValueError("模板未提供可用的蒙皮权重。")
    if not all(rows):
        # A partial custom weight map may leave isolated vertices unassigned.
        tree = KDTree(len(rows))
        for i, row in enumerate(rows):
            if row:
                tree.insert(xyz[i], i)
        tree.balance()
        for i, row in enumerate(rows):
            if not row:
                row.update(rows[tree.find(xyz[i])[1]])
    for row in rows:
        _normalize(row)
    return rows


def _triangulate(xyz, faces):
    """Avoid an exterior diagonal on concave quads and discard zero-area tris."""
    faces = np.asarray(faces, dtype=np.intp)
    if faces.ndim != 2 or faces.shape[1] not in (3, 4):
        raise ValueError("权重源需要三角面或四边面。")
    if faces.shape[1] == 4:
        a, b, c, d = xyz[faces].transpose(1, 0, 2)
        # Compare normal agreement on both diagonals.
        ac = (np.cross(b - a, c - a) * np.cross(c - a, d - a)).sum(axis=1)
        bd = (np.cross(c - b, d - b) * np.cross(d - b, a - b)).sum(axis=1)
        faces = np.where((ac >= bd)[:, None, None],
                         faces[:, [[0, 1, 2], [0, 2, 3]]],
                         faces[:, [[1, 2, 3], [1, 3, 0]]]).reshape(-1, 3)
    a, b, c = xyz[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    faces = faces[(normal * normal).sum(axis=1) > 0.0]
    if not len(faces):
        raise ValueError("权重源没有有效三角面。")
    return faces


def transfer(coords, faces, rows, points):
    """Project target vertices onto a template and interpolate sparse weights."""
    xyz = np.asarray(coords, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if len(xyz) != len(rows) or not np.isfinite(points).all():
        raise ValueError("源权重数量或目标顶点坐标无效。")
    triangles = _triangulate(xyz, faces)
    # Shift near the origin before sending coordinates to Blender's float BVH.
    origin = xyz.mean(axis=0)
    xyz = xyz - origin
    tree = BVHTree.FromPolygons(xyz.tolist(), triangles.tolist(), all_triangles=True)
    result = []
    for start in range(0, len(points), 16384):
        batch = points[start:start + 16384] - origin
        hit = np.empty_like(batch)
        indices = np.empty(len(batch), dtype=np.intp)
        for i, point in enumerate(batch.tolist()):
            location, _, face, _ = tree.find_nearest(point)
            if location is None:
                raise ValueError("权重投射失败，请检查网格尺度。")
            hit[i], indices[i] = location, face
        source = triangles[indices]
        a, b, c = xyz[source].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n /= (n * n).sum(axis=1, keepdims=True)
        u = (np.cross(b - hit, c - hit) * n).sum(axis=1)
        v = (np.cross(c - hit, a - hit) * n).sum(axis=1)
        barycentric = np.clip(np.column_stack((u, v, 1.0 - u - v)), 0.0, 1.0)
        for corners, factors in zip(source.tolist(), barycentric.tolist()):
            row = {}
            for index, factor in zip(corners, factors):
                if factor <= 1e-6:
                    continue
                for name, weight in rows[index].items():
                    row[name] = row.get(name, 0.0) + weight * factor
            _normalize(row)
            result.append(row)
    return result


def bind(obj, rig, rows):
    """Bind a copy of a mesh to the rig. Leave unrelated groups and masks alone."""
    if obj.type != 'MESH' or obj.mode != 'OBJECT' or len(rows) != len(obj.data.vertices):
        raise ValueError("需要物体模式下与权重数量一致的网格副本。")
    deform = {bone.name for bone in rig.data.bones if bone.use_deform}
    needed = {name for row in rows for name in row}
    if not all(rows) or not needed.issubset(deform):
        raise ValueError("蒙皮存在空权重或未匹配的变形骨。")
    world = obj.matrix_world.copy()
    if obj.data.users > 1 or obj.data.library:
        obj.data = obj.data.copy()
    for group in list(obj.vertex_groups):
        if group.name in deform:
            obj.vertex_groups.remove(group)
    groups = {name: obj.vertex_groups.new(name=name) for name in sorted(needed)}
    for i, row in enumerate(rows):
        for name, weight in row.items():
            groups[name].add([i], weight, 'REPLACE')

    position = None
    for index, modifier in enumerate(list(obj.modifiers)):
        if modifier.type == 'ARMATURE':
            if position is None:
                position = index
            obj.modifiers.remove(modifier)
    mod = obj.modifiers.new("CF · 蒙皮", 'ARMATURE')
    mod.object = rig
    mod.use_bone_envelopes = False
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True
    if position is not None and position < len(obj.modifiers) - 1:
        obj.modifiers.move(len(obj.modifiers) - 1, position)
    obj.parent = rig
    obj.parent_type = 'OBJECT'
    obj.parent_bone = ""
    obj.matrix_parent_inverse = rig.matrix_world.inverted() @ world @ obj.matrix_basis.inverted_safe()
    return mod
