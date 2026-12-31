"""Independent topology, UV and weight checks for the unrigged GLB fixtures."""
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
from mathutils.bvhtree import BVHTree

from mmd_io import array


def _ints(data, field='value'):
    return array(data, field, dtype=np.int32)


def _corners(mesh):
    degree = _ints(mesh.polygons, 'loop_total')
    mats = _ints(mesh.polygons, 'material_index')
    return _ints(mesh.loops, 'vertex_index'), np.repeat(mats, degree)


def _check_tube(faces, xyz):
    """The UV cut is open, but after welding its two lips we expect a cylinder."""
    ids, local = np.unique(faces, return_inverse=True)
    points, weld = np.unique(xyz[ids], axis=0, return_inverse=True)
    joined = weld.ravel()[local.ravel()].reshape(-1, 4)
    assert np.all(np.diff(np.sort(joined, axis=1), axis=1) > 0)
    a, b, c, d = points[joined].transpose(1, 0, 2)
    assert np.all(np.linalg.norm(np.cross(c-a, d-b), axis=1) > 1.e-12)
    raw = np.stack((joined, np.roll(joined, -1, axis=1)), axis=2).reshape(-1, 2)
    edges, count = np.unique(np.sort(raw, axis=1), axis=0, return_counts=True)
    assert count.max() == 2 and len(points) - len(edges) + len(faces) == 0

    def components(pairs):
        adjacent = {}
        for x, y in pairs.tolist():
            adjacent.setdefault(x, set()).add(y)
            adjacent.setdefault(y, set()).add(x)
        pending = set(adjacent)
        total = 0
        while pending:
            todo = [pending.pop()]
            total += 1
            while todo:
                others = adjacent[todo.pop()] & pending
                pending -= others
                todo.extend(others)
        return total

    rim = edges[count == 1]
    assert components(edges) == 1 and components(rim) == 2
    assert np.all(np.unique(rim, return_counts=True)[1] == 2)


def _donors(source, mesh, src, xyz, original, mapped, patch):
    """Check every retained corner and every new loop against its material's triangles."""
    source_ids, source_mat = _corners(source)
    ids, mat = _corners(mesh)
    assert np.unique(ids).size == len(mesh.vertices)
    old = src[ids] >= 0
    # GLB primitives have disjoint vertices across material and UV splits.
    slots = np.full(len(original), -1, dtype=np.int32)
    slots[source_ids] = source_mat
    assert np.array_equal(slots[source_ids], source_mat)
    assert np.array_equal(slots[src[ids[old]]], mat[old])
    assert source.uv_layers.keys() == mesh.uv_layers.keys() and len(source.uv_layers)
    source_uv = np.hstack([array(layer.data, 'uv', 2) for layer in source.uv_layers])
    target_uv = np.hstack([array(layer.data, 'uv', 2) for layer in mesh.uv_layers])
    uv = np.empty((len(original), source_uv.shape[1]), dtype=float)
    uv[source_ids] = source_uv
    assert np.array_equal(uv[source_ids], source_uv)
    assert np.array_equal(uv[src[ids[old]]], target_uv[old])
    if old.all():
        return 0., 0., 0
    assert np.array_equal(~old, np.isin(ids, np.flatnonzero(src < 0)))
    assert np.all(np.repeat(patch, _ints(mesh.polygons, 'loop_total'))[~old] > 0)
    max_distance = max_uv = 0.
    multiple = 0
    tol = 2.e-6 * np.ptp(original[:, 2])
    triangles = source_ids.reshape(-1, 3)
    vertices = original.tolist()
    for slot in np.unique(mat[~old]):
        faces = triangles[source_mat[::3] == slot]
        tree = BVHTree.FromPolygons(vertices, faces.tolist(), all_triangles=True)
        loops = np.flatnonzero(~old & (mat == slot))
        unique, first = np.unique(ids[loops], return_index=True)
        # Each new vertex is on only one lip of a potential UV seam.
        assert np.array_equal(target_uv[loops], target_uv[loops[first[np.searchsorted(unique, ids[loops])]]])
        for index, corner in zip(unique, loops[first]):
            assert mapped[index] == -1
            point = xyz[index]
            candidates = []
            # Nearest-only queries can return the other lip, at exactly the
            # same XYZ but with a different UV. Test every incident triangle.
            for _, _, f, _ in tree.find_nearest_range(point, tol):
                donor = faces[f]
                a, b, c = original[donor]
                normal = np.cross(b-a, c-a)
                area2 = normal @ normal
                if area2 <= 1.e-28:
                    continue
                v = np.cross(point-a, c-a) @ normal / area2
                w = np.cross(b-a, point-a) @ normal / area2
                weights = np.maximum([1.-v-w, v, w], 0.)
                weights /= weights.sum()
                distance = np.linalg.norm(point - weights @ original[donor])
                if distance <= tol:
                    err = np.max(np.abs(target_uv[corner] - weights @ uv[donor]))
                    nearest = donor[np.argmin(np.linalg.norm(point - original[donor], axis=1))]
                    candidates.append((float(err), float(distance), int(nearest)))
            assert candidates, ("sample outside source material", slot, index, point)
            error, distance, mapped[index] = min(candidates)
            assert error < 5.e-6, ("sample UV", index, slot, error)
            max_uv, max_distance = max(max_uv, error), max(max_distance, distance)
            multiple += len(candidates) > 1
    assert np.all(mapped >= 0)
    return max_distance, max_uv, multiple


class Geometry:
    def __init__(self, source, body, rig):
        a, b = source.data, body.data
        assert list(a.materials) == list(b.materials)
        xyz = array(b.vertices, "co", 3).astype(float)
        original = array(a.vertices, "co", 3).astype(float)
        assert np.all(_ints(a.polygons, "loop_total") == 3)
        n = len(original)
        tags, strips = b.attributes.get("CF_SourceIndex"), b.attributes.get("CF_KneePatch")
        plans = rig.get("cf_knee_layers", {})
        count, rebuilt = int(rig.get("cf_knee_strips", 0)), int(rig.get("cf_knee_quads", 0))
        assert count == len(plans)
        cloth = rig.get("cf_cloth_0")
        split = cloth is not None and cloth.get("cf_original") == source
        if tags is None:
            assert strips is None and not count and not rebuilt and len(xyz) == n
            src = np.arange(n)
            patch_ids = np.zeros(len(b.polygons), dtype=int)
        elif not strips and split:
            assert tags.domain == 'POINT' and tags.data_type == 'INT' and count == rebuilt == 0
            src = _ints(tags.data)
            assert src.min() >= 0 and src.max() < n
            patch_ids = np.zeros(len(b.polygons), dtype=int)
        else:
            assert strips and count > 0 and rebuilt > 0
            assert tags.domain == 'POINT' and tags.data_type == 'INT'
            assert strips.domain == 'FACE' and strips.data_type == 'INT'
            src = _ints(tags.data)
            patch_ids = _ints(strips.data)
            assert np.isin(patch_ids, (0, 1, 2)).all() and np.count_nonzero(patch_ids) == rebuilt
            assert src.min() == -1 and src.max() < n
        kept = src >= 0
        assert len(np.unique(src[kept])) == kept.sum()
        assert np.array_equal(xyz[kept], original[src[kept]])
        removed = np.ones(n, dtype=bool)
        removed[src[kept]] = False
        assert np.isfinite(xyz).all()
        degree = _ints(b.polygons, "loop_total")
        assert np.isin(degree, (3, 4)).all() and (degree[patch_ids > 0] == 4).all()
        slots = _ints(b.polygons, "material_index")
        offsets = _ints(b.polygons, "loop_start")
        corners = _ints(b.loops, "vertex_index")
        self.patch_vertices = {s: np.zeros(len(src), dtype=bool) for s in ('.L', '.R')}
        replaced = np.zeros(len(b.materials), dtype=int)
        for key, plan in plans.items():
            side, slot = key[:2], int(key[2:])
            mask = (patch_ids == {'.L': 1, '.R': 2}[side]) & (slots == slot)
            assert mask.sum() == int(plan[1]) and int(plan[2]) > 0
            faces = corners[offsets[mask, None] + np.arange(4)]
            _check_tube(faces, xyz)
            self.patch_vertices[side][faces] = True
            replaced[slot] += int(plan[0])
        assert sum(int(p[1]) for p in plans.values()) == rebuilt
        assert not np.any(self.patch_vertices['.L'] & self.patch_vertices['.R'])
        # Compare the triangle-equivalent face budget per material, excluding
        # only the triangles actually replaced by a cylindrical patch.
        before = np.bincount(_ints(a.polygons, "material_index"), minlength=len(b.materials))
        if split:
            # Detached polygons are unchanged. Count them separately from
            # the remeshed animation strips, retaining the full face budget.
            assert np.all(_ints(cloth.data.polygons, "loop_total") == 3)
            before -= np.bincount(_ints(cloth.data.polygons, "material_index"),
                                  minlength=len(b.materials))
        outside = patch_ids == 0
        after = np.bincount(slots[outside], weights=degree[outside]-2, minlength=len(b.materials))
        assert np.array_equal(before - replaced, after)
        quads = int(np.count_nonzero(degree == 4))
        assert quads == int(rig["cf_joined"]) + rebuilt and rig["cf_joined"] > 0
        self.src, self.kept, self.removed, self.nearest = src, kept, removed, src.copy()
        distance, uv, multi = _donors(a, b, src, xyz, original, self.nearest, patch_ids)
        self.stats = dict(quads=quads, triangles=int(len(degree)-quads),
                          quad_percent=round(quads / len(degree)*100, 2),
                          cf_knee_strips=count, cf_knee_quads=rebuilt,
                          retained_vertices=int(kept.sum()), removed_vertices=int(removed.sum()),
                          sampled_vertices=int((~kept).sum()), sampled_uv_error=uv,
                          sampled_surface_error=distance, multi_triangle_samples=multi)

    def regions(self, masks):
        result = {key: mask[self.nearest] for key, mask in masks.items()}
        # Include the entire rebuilt strip, including boundary vertices that
        # lie outside the radius of the original artist-weight test region.
        for side, selected in self.patch_vertices.items():
            result["knee" + side] |= selected
        return result


@contextmanager
def capture_weights():
    """Observe the two relevant operations without changing the input or output."""
    from character_fit import knee_rebuild, skin
    rebuild, bind = knee_rebuild.rebuild, skin.bind
    captured = {"overhead": 0.}

    def snapshot(name, rows):
        t = perf_counter()
        captured[name] = [r.copy() for r in rows]
        captured["overhead"] += perf_counter() - t

    def remesh(body, points, rows, profile, rig):
        snapshot("before", rows)
        result = rebuild(body, points, rows, profile, rig)
        snapshot("after", result[1])
        return result

    def binding(obj, rig, rows):
        snapshot("final", rows)
        return bind(obj, rig, rows)

    with patch.object(knee_rebuild, "rebuild", remesh), patch.object(skin, "bind", binding):
        yield captured


def verify_weights(body, geometry, captured):
    if "before" in captured:
        assert len(captured["after"]) == len(geometry.src)
        for index in np.flatnonzero(geometry.kept):
            assert captured["after"][index] == captured["before"][geometry.src[index]], index
    else:
        assert geometry.kept.all()
    # The subsequent knee corrective solver intentionally recalculates local
    # influences. Check Blender's actual assignments against the final rows.
    groups = body.vertex_groups.keys()
    expected = captured["final"]
    assert len(expected) == len(body.data.vertices)
    for v in body.data.vertices:
        row = expected[v.index]
        assert len(row) == len(v.groups)
        assert all(g.weight == float(np.float32(row[groups[g.group]])) for g in v.groups), v.index
    return dict(retained_weight_rows_checked=int(geometry.kept.sum()) if "before" in captured else 0,
                bound_weight_rows_checked=len(expected))
