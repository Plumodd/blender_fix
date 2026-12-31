"""Replace simple open-seam knee tubes on a disposable mesh copy only."""
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np

from . import costume, costume_skin, knee_rings

_SOURCE = "CF_SourceIndex"
_PATCH = "CF_KneePatch"


@dataclass
class Strip:
    side: str
    material: int
    polygons: np.ndarray
    grid: knee_rings.Grid
    smooth: bool


def _clean(grid, points):
    coords = np.vstack((points[grid.old], grid.interpolate(points)))
    quads = coords[grid.faces]
    edge = np.roll(quads, -1, axis=1) - quads
    lengths = np.linalg.norm(edge, axis=2)
    if not np.all(np.isfinite(lengths)) or np.min(lengths) < 1.e-6:
        return False
    directions = edge / lengths[:, :, None]
    normals = np.cross(directions, np.roll(directions, 1, axis=1))
    size = np.linalg.norm(normals, axis=2)
    if np.min(size) < .39:
        return False
    normals /= size[:, :, None]
    return np.min((normals * np.roll(normals, 2, axis=1)).sum(2)) > .3


def _uv_safe(grid, old_triangles, values):
    """Respect mirrored islands. Reject even a single inverted UV corner."""
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data[grid.old]).all():
        return False
    if np.ptp(data[grid.old], axis=0).max() < 1.e-12:
        return True
    a, b, c = data[old_triangles].transpose(1, 0, 2)
    old = knee_rings._cross(b-a, c-a)
    sign = np.sign(old[0])
    if np.min(old * sign) <= 0.:
        return False
    # Evaluate the UV corners after rounding to Blender's storage precision.
    q = np.vstack((data[grid.old], grid.interpolate(data).astype(np.float32)))[grid.faces]
    e = np.roll(q, -1, axis=1) - q
    return bool(np.min(sign * knee_rings._cross(e, np.roll(e, -1, axis=1))) > 0.)


def _find(mesh, points, profile, protected, corners, uv):
    offsets = costume._read(mesh.polygons, "loop_start")
    sizes = costume._read(mesh.polygons, "loop_total")
    slots = costume._read(mesh.polygons, "material_index")
    smooth = costume._read(mesh.polygons, "use_smooth", dtype=bool)
    material = np.asarray([costume_skin._category(n) for n in profile.materials])
    layers = np.flatnonzero(np.isin(material, ("leg", "body")))
    candidates = np.flatnonzero((sizes == 3) & np.isin(slots, layers))
    triangles = corners[offsets[candidates, None] + np.arange(3)]
    centers = points[triangles].mean(axis=1)
    incidence = np.bincount(corners, minlength=len(points))
    occupied = set()
    patches = []
    for side in (".L", ".R"):
        hip, knee, ankle = (profile.joints[k+side] for k in ("hip", "knee", "ankle"))
        length = min(np.linalg.norm(knee-hip), np.linalg.norm(knee-ankle))
        half = (centers[:, 0] - profile.joints["pelvis"][0]) * (1 if side == ".L" else -1)
        nearby = (np.linalg.norm(centers-knee, axis=1) < .59*length) & (half > 0.)
        for mat in np.unique(slots[candidates][nearby]):
            mask = nearby & (slots[candidates] == mat)
            tris = triangles[mask]
            strip = knee_rings.find_patch(points, tris, hip, knee, ankle)
            if strip is None:
                continue
            ids, *paths = strip
            affected = candidates[mask][ids]
            vertices, counts = np.unique(tris[ids], return_counts=True)
            interior = ~np.isin(vertices, np.r_[paths[0], paths[1]])
            if (protected[vertices].any() or occupied.intersection(vertices)
                    or np.any(counts[interior] != incidence[vertices[interior]])
                    or np.any(smooth[affected] != smooth[affected[0]])):
                continue
            try:
                grid = knee_rings.make_grid(points, tris[ids], paths, hip, knee, ankle)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if _clean(grid, points) and all(_uv_safe(grid, tris[ids], v) for v in uv.values()):
                occupied.update(vertices)
                patches.append(Strip(side, int(mat), affected, grid, bool(smooth[affected[0]])))
    return patches


def _blend(rows, ids, weights):
    result = {}
    for index, mass in zip(ids, weights):
        for name, value in rows[index].items():
            result[name] = result.get(name, 0.) + value*mass
    return {name: float(value) for name, value in result.items() if value > 0.}


def _edit(mesh, patches, base, uv, normals, old_normals):
    """Leave the outer rings in place. Add shape coordinates for every key."""
    count = len(base)
    positions = [base]
    custom = [] if normals is None else [normals]
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        source = bm.verts.layers.int.new(_SOURCE)
        label = bm.faces.layers.int.new(_PATCH)
        original_corner = bm.loops.layers.int.new("cf_corner")
        texcoords = [(bm.loops.layers.uv[name], table) for name, table in uv.items()]
        shape_layers = list(bm.verts.layers.shape.values())
        old = list(bm.verts)
        for i, v in enumerate(old):
            v[source] = i
        for i, face in enumerate(bm.faces):
            start = mesh.polygons[i].loop_start
            for j, loop in enumerate(face.loops):
                loop[original_corner] = start + j
        remove_faces, remove_verts, remove_edges = [], [], set()
        for plan in patches:
            f = [bm.faces[i] for i in plan.polygons.tolist()]
            remove_faces.extend(f)
            remove_edges.update(e for face in f for e in face.edges)
            for index in np.setdiff1d(plan.grid.old, plan.grid.keep).tolist():
                v = old[index]
                if any(e.is_wire or e.seam or not e.smooth for e in v.link_edges):
                    raise ValueError("Protected edge inside the knee")
                remove_verts.append(v)
        bmesh.ops.delete(bm, geom=remove_faces, context='FACES_ONLY')
        wires = [e for e in remove_edges if e.is_valid and e.is_wire]
        if any(e.seam or not e.smooth for e in wires):
            raise ValueError("Protected edge spanning the knee")
        if wires:
            bmesh.ops.delete(bm, geom=wires, context='EDGES_FACES')
        unused = [v for v in remove_verts if v.is_valid and not v.link_edges]
        if unused:
            bmesh.ops.delete(bm, geom=unused, context='VERTS')
        if any(v.is_valid for v in remove_verts):
            raise ValueError("Unexpected connection inside the knee")
        next_id = count
        for plan in patches:
            grid = plan.grid
            vertices = [old[i] for i in grid.old]
            coords = grid.interpolate(base).astype(np.float32)
            coords[grid.seam[:, 1]] = coords[grid.seam[:, 0]]
            q = np.vstack((base[grid.old], coords))[grid.faces].astype(float)
            edges = np.roll(q, -1, axis=1) - q
            if (not np.isfinite(q).all()
                    or not np.all(np.linalg.norm(np.cross(edges, np.roll(edges, 1, axis=1)), axis=2) > 0)):
                raise ValueError("Knee patch collapses at mesh storage precision")
            positions.append(coords)
            if normals is not None:
                custom.append(grid.interpolate(normals))
            for j, co in enumerate(coords.tolist()):
                v = bm.verts.new(co)
                v[source] = next_id+j
                for layer in shape_layers:
                    v[layer] = co
                vertices.append(v)
            channels = [(layer, np.vstack((data[grid.old], grid.interpolate(data))))
                        for layer, data in texcoords]
            for indices in grid.faces.tolist():
                face = bm.faces.new([vertices[i] for i in indices])
                face.material_index = plan.material
                face.smooth = plan.smooth
                face[label] = 1 if plan.side == ".L" else 2
                for loop, i in zip(face.loops, indices):
                    loop[original_corner] = -1
                    for layer, tex in channels:
                        loop[layer].uv = tex[i]
            next_id += len(coords)
        bm.normal_update()
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    mapping = costume._read(mesh.attributes[_SOURCE].data, "value")
    if not np.array_equal(np.vstack(positions)[mapping].astype(np.float32),
                          costume._read(mesh.vertices, "co", 3, np.float32)):
        raise ValueError("Unexpected shape coordinates after the remesh")
    ids = costume._read(mesh.loops, "vertex_index")
    original = costume._read(mesh.attributes["cf_corner"].data, "value")
    mesh.attributes.remove(mesh.attributes["cf_corner"])
    if normals is not None:
        restored = np.vstack(custom)[mapping[ids]]
        outside = original >= 0
        restored[outside] = old_normals[original[outside]]
        restored /= np.maximum(np.linalg.norm(restored, axis=1, keepdims=True), 1.e-10)
        mesh.normals_split_custom_set(restored.tolist())
    return mapping


def rebuild(body, points, rows, profile, rig):
    """Use a fresh datablock so a rejected strip cannot damage existing UVs."""
    mesh = body.data
    if (not costume.safe_attributes(mesh) or len(mesh.color_attributes)
            or body.vertex_groups or body.modifiers
            or any(s in mesh.attributes for s in (_SOURCE, _PATCH, "cf_corner"))
            or mesh.shape_keys and not mesh.shape_keys.use_relative):
        return points, rows
    base = costume._read(mesh.vertices, "co", 3, np.float32)
    protected = costume._protected_vertices(mesh, base)
    corners = costume._read(mesh.loops, "vertex_index")
    uv = {}
    for layer in mesh.uv_layers:
        data = costume._read(layer.data, "uv", 2, np.float32)
        values = np.zeros((len(points), 2), dtype=np.float32)
        values[corners] = data
        protected[corners[np.any(data != values[corners], axis=1)]] = True
        uv[layer.name] = values
    normals = normal_data = None
    if mesh.has_custom_normals:
        normal_data = costume._read(mesh.corner_normals, "vector", 3, np.float32)
        normals = np.zeros_like(base)
        normals[corners] = normal_data
        protected[corners[np.linalg.norm(normal_data-normals[corners], axis=1) > 1.e-3]] = True
    patches = _find(mesh, points, profile, protected, corners, uv)
    if not patches:
        return points, rows
    trial = mesh.copy()
    try:
        indexes = _edit(trial, patches, base, uv, normals, normal_data)
        extra = [_blend(rows, ids, w) for p in patches
                 for ids, w in zip(p.grid.donors, p.grid.weights)]
        added = [np.full(len(p.grid.donors), p.material) for p in patches]
        labels = np.concatenate([profile.labels] + added)[indexes]
        lookup = rows + extra
        result = [lookup[i] for i in indexes.tolist()]
        if ((mesh.shape_keys.key_blocks.keys() if mesh.shape_keys else []) !=
                (trial.shape_keys.key_blocks.keys() if trial.shape_keys else [])):
            raise ValueError("Artist key names or order changed")
        if trial.uv_layers.keys() != mesh.uv_layers.keys():
            raise ValueError("UV layers changed")
        if trial.shape_keys:
            unchanged = indexes < len(points)
            kept = indexes[unchanged]
            for src, dst in zip(mesh.shape_keys.key_blocks, trial.shape_keys.key_blocks):
                before = costume._read(src.data, "co", 3, np.float32)
                after = costume._read(dst.data, "co", 3, np.float32)
                if (not np.array_equal(before[kept], after[unchanged])
                        or not np.array_equal(after[~unchanged],
                                              costume._read(trial.vertices, "co", 3, np.float32)[~unchanged])):
                    raise ValueError("Artist key mismatch")
        xyz = costume._read(trial.vertices, "co", 3, np.float32).astype(float)
        world = np.asarray(body.matrix_world)
        xyz = xyz @ world[:3, :3].T + world[:3, 3]
        trial.attributes[_SOURCE].data.foreach_set("value", np.where(indexes < len(points), indexes, -1))
    except (ValueError, KeyError, RuntimeError) as exc:
        print("Character Fit: retaining original knee vertices:", exc)
        bpy.data.meshes.remove(trial)
        return points, rows
    body.data = trial
    profile.knee_reference = {p.side: points[p.grid.old] for p in patches}
    # Each interior row ends at two copies of the opened seam. Their
    # index difference gives the number of sectors around the joint.
    profile.knee_sectors = {
        s: min(int(p.grid.seam[-1, 1] - p.grid.seam[-1, 0])
               for p in patches if p.side == s)
        for s in profile.knee_reference
    }
    profile.labels = labels
    if not mesh.users:
        bpy.data.meshes.remove(mesh)
    rig["cf_knee_strips"] = len(patches)
    rig["cf_knee_quads"] = sum(len(p.grid.faces) for p in patches)
    rig["cf_knee_layers"] = {p.side+str(p.material): [int(len(p.polygons)), int(len(p.grid.faces)),
                                                     int(p.grid.rings)] for p in patches}
    return xyz, result
