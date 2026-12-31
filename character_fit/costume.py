"""Keep the visible costume separate from the internal skinning surface."""
from dataclasses import dataclass

import bmesh
from mathutils import Vector
import numpy as np

from . import costume_infer, costume_landmarks, costume_hands, costume_skin, knee_topology, native_face


def _read(collection, attr, size=1, dtype=np.int32):
    out = np.empty(len(collection) * size, dtype=dtype)
    collection.foreach_get(attr, out)
    return out.reshape(-1, size) if size > 1 else out


def names(obj):
    return [slot.name for slot in obj.material_slots]


def supported(obj):
    if not obj or obj.type != 'MESH' or len(obj.material_slots) < 3:
        return False
    kinds = {costume_landmarks._material(name) for name in names(obj)}
    return ("face" in kinds and bool(kinds & {"body", "skin"})
            and bool(kinds & {"extra", "shoe", "leg", "sleeve", "coat", "pants"}))


def layered(obj):
    return bool(obj and obj.type == 'MESH' and len(obj.material_slots) >= 3)


def prefer_copy(obj):
    """Do not replace a multi-material or expressive character with plain clay."""
    return layered(obj) or bool(obj and obj.type == 'MESH' and obj.data.shape_keys)


def labels(mesh):
    mat = _read(mesh.polygons, "material_index")
    verts = _read(mesh.loops, "vertex_index")
    idx = np.zeros(len(mesh.vertices), dtype=np.int32)
    # The imported glTF primitives have separate vertices at material seams.
    # On a mesh sharing vertices, the first incident face breaks ties.
    faces = np.repeat(mat, _read(mesh.polygons, "loop_total"))
    idx[verts[::-1]] = faces[::-1]
    return idx


def landmarks(obj, points, anonymous=False):
    ids = labels(obj.data)
    materials = costume_infer.infer_materials(points, ids) if anonymous else names(obj)
    return costume_landmarks.detect_costume(points, materials, ids)


def _eyes(points, materials, indices, joints, bones):
    """Place pivots behind the pupil surfaces instead of using human eye spacing."""
    mask = np.array([costume_skin._category(n) == "eye" for n in materials])[indices]
    centers = {}
    for side, sign in ((".L", 1), (".R", -1)):
        region = points[mask & ((points[:, 0] - joints["head"][0]) * sign > 0)]
        if len(region) < 8:
            return
        centers[side] = .5 * np.percentile(region, [3, 97], axis=0).sum(axis=0)
    span = centers[".L"][0] - centers[".R"][0]
    height = np.ptp(points[:, 2])
    if .014 * height < span < .13 * height:
        for side, center in centers.items():
            center[1] += .48 * span
            bones["eye" + side] = Vector(center), Vector(center - [0., .5 * span, 0.])


@dataclass
class Profile:
    materials: list
    labels: np.ndarray
    joints: dict
    face: dict
    hands: dict

    @classmethod
    def prepare(cls, source, points, faces, joints, bones, anonymous=False):
        materials = names(source)
        indices = labels(source.data)
        face = native_face.plan(source)
        if anonymous:
            inferred = costume_infer.infer_materials(points, indices)
            animated = set()
            if face:
                keys = source.data.shape_keys
                base = _read(keys.reference_key.data, "co", 3, np.float32)
                usage = np.zeros(len(materials), dtype=int)
                for block in keys.key_blocks:
                    if block == keys.reference_key:
                        continue
                    moved = _read(block.data, "co", 3, np.float32) != base
                    slots = np.unique(indices[moved.any(axis=1)])
                    usage[slots] += 1
                    if block.name in face.values():
                        animated.update(slots)
                # Brows may have their own poses but never participate in
                # the blink. Exclude these layers from iris motion, too.
                animated.update(np.flatnonzero(usage >= 3))
            materials = costume_infer.skin_layers(points, indices, inferred, joints, animated)
        _eyes(points, materials, indices, joints, bones)
        hands = costume_hands.refine(points, materials, indices, joints, bones, faces)
        return cls(materials, indices, joints, face, hands)

    def apply(self, dup, points, rows, rig):
        edges = _read(dup.data.edges, "vertices", 2)
        rows = costume_skin.adjust(points, self.materials, self.labels, self.joints,
                                   rows, rig, native_face=bool(self.face), edges=edges)
        rows = costume_hands.adjust(points, rows, self.hands)
        if self.face:
            native_face.connect(dup, rig, self.face)
            rig["cf_face_keys"] = self.face
            # With PMX morphs the facial sliders are live, but the individual
            # facial deform bones would be inert. Keep gaze and the slider badge.
            for bone in rig.data.collections_all["CF · 表情"].bones:
                if bone.name != "CF-face":
                    bone.hide = True
        rig["cf_digit_hands"] = len(self.hands)
        return rows


def _protected_vertices(mesh, vertices):
    """Do not alter surfaces influenced by any artist-authored shape key."""
    protected = np.zeros(len(vertices), dtype=bool)
    if mesh.shape_keys:
        for block in mesh.shape_keys.key_blocks:
            if block != mesh.shape_keys.reference_key:
                data = _read(block.data, "co", 3, np.float32)
                protected |= np.any(data != vertices, axis=1)
    return protected


def safe_attributes(mesh, after_rebuild=False):
    """Leave unsupported artist-authored attributes on their existing faces."""
    names = {"sharp_edge", "sharp_face", "material_index", "custom_normal",
             ".select_vert", ".select_edge", ".select_poly", "uv_seam"}
    names.update(mesh.uv_layers.keys())
    if after_rebuild:
        names.update(("CF_SourceIndex", "CF_KneePatch"))
    return all(a.is_required or a.name in names for a in mesh.attributes)


def _knee_pairs(bm, points, profile, include, corners, offsets, uv):
    """Reserve pairs that follow knee rings before the general BMesh pass."""
    kinds = np.array([costume_skin._category(n) for n in profile.materials])
    limb = np.isin(kinds[profile.labels], ("leg", "body"))
    safe = np.ones(len(points), dtype=bool)
    for values in uv:
        sample = np.empty((len(points), 2), dtype=values.dtype)
        sample[corners] = values
        safe[corners[np.any(sample[corners] != values, axis=1)]] = False
    candidates = np.flatnonzero(include & np.logical_and.reduceat(limb[corners], offsets))
    faces = corners[offsets[candidates, None] + np.arange(3)]
    centres = points[faces].mean(axis=1)
    bm.verts.ensure_lookup_table()
    chosen = []
    for suffix in (".L", ".R"):
        hip, knee, ankle = [profile.joints[k + suffix] for k in ("hip", "knee", "ankle")]
        axis = hip - ankle
        axis = axis / max(np.linalg.norm(axis), 1.e-8)
        length = min(np.linalg.norm(hip - knee), np.linalg.norm(knee - ankle))
        relative = centres - knee
        z = relative @ axis
        radial = np.linalg.norm(relative - z[:, None]*axis, axis=1)
        same_side = (centres[:, 0] - profile.joints["pelvis"][0]) * (1 if suffix == ".L" else -1)
        mask = ((np.abs(z) < .38 * length) & (radial < .22 * length)
                & (same_side > 0.) & include[candidates])
        edges = {}
        for i in candidates[mask].tolist():
            for e in bm.faces[i].edges:
                if not e.is_manifold or e.seam or not e.smooth:
                    continue
                a, b = e.link_faces
                if a.material_index != b.material_index or a.smooth != b.smooth:
                    continue
                v, w = sorted(p.index for p in e.verts)
                if safe[v] and safe[w]:
                    edges[v, w] = e
        for pair in knee_topology.diagonals(points, faces[mask], axis, edges.keys()):
            e = edges[pair]
            chosen.append(e)
            for f in e.link_faces:
                include[f.index] = False
    return chosen


def quadrangulate(dup, points=None, profile=None):
    """Remove only eligible interior diagonals. Keep source attributes by corner."""
    mesh = dup.data
    if not safe_attributes(mesh, hasattr(profile, "knee_reference")):
        return 0
    count = len(mesh.polygons)
    verts = _read(mesh.vertices, "co", 3, np.float32)
    protected = _protected_vertices(mesh, verts)
    corners = _read(mesh.loops, "vertex_index")
    offsets = _read(mesh.polygons, "loop_start")
    include = (_read(mesh.polygons, "loop_total") == 3)
    include &= ~np.logical_or.reduceat(protected[corners], offsets)
    if not include.any():
        return 0
    normals = None
    if mesh.has_custom_normals:
        normals = _read(mesh.corner_normals, "vector", 3, np.float32)
        # A custom normal discontinuity is just as important as a sharp edge.
        representative = np.zeros_like(verts)
        representative[corners] = normals
        split = np.linalg.norm(normals - representative[corners], axis=1) > 1.e-3
        protected[corners[split]] = True
        include &= ~np.logical_or.reduceat(protected[corners], offsets)
    uv_names = mesh.uv_layers.keys()
    original_uv = [_read(u.data, "uv", 2, np.float32) for u in mesh.uv_layers]
    attr = mesh.attributes.new("cf_original_loop", 'INT', 'CORNER')
    key = attr.name
    attr.data.foreach_set("value", np.arange(len(corners), dtype=np.int32))
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        pairs = []
        # The general operator knows all corner-colour formats. Leave
        # coloured meshes to that implementation until they can be matched.
        if profile is not None and points is not None and not len(mesh.color_attributes):
            pairs = _knee_pairs(bm, points, profile, include, corners, offsets, original_uv)
        smooth = _read(mesh.polygons, "use_smooth", dtype=bool)
        groups = [[bm.faces[i] for i in np.flatnonzero(include & mask).tolist()]
                  for mask in (smooth, ~smooth)]
        for faces in groups:
            if faces:
                bmesh.ops.join_triangles(
                    bm, faces=faces, cmp_seam=True, cmp_sharp=True, cmp_uvs=True,
                    cmp_materials=True, cmp_vcols=True, angle_face_threshold=.50,
                    angle_shape_threshold=.80)
        if pairs:
            bmesh.ops.dissolve_edges(bm, edges=pairs, use_verts=False, use_face_split=False)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    loop_id = _read(mesh.attributes[key].data, "value")
    mesh.attributes.remove(mesh.attributes[key])
    if (not np.array_equal(verts, _read(mesh.vertices, "co", 3, np.float32))
            or not np.array_equal(corners[loop_id], _read(mesh.loops, "vertex_index"))):
        raise ValueError("合并三角面时顶点顺序发生变化，请用保留原网格模式。")
    if mesh.uv_layers.keys() != uv_names:
        raise ValueError("UV 图层发生变化，请用保留原网格模式。")
    for uv, values in zip(mesh.uv_layers, original_uv):
        if not np.allclose(_read(uv.data, "uv", 2, np.float32), values[loop_id], atol=1e-6):
            raise ValueError("UV 接缝异常，请用保留原网格模式。")
    if normals is not None:
        mesh.normals_split_custom_set(normals[loop_id].tolist())
    mesh.update()
    return count - len(mesh.polygons)
