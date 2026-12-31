"""Independent knee-patch regression checks. Run py -3 -B tests/knee_rings.py.

Requires NumPy and the three local uncompressed GLBs. Pass --synthetic for
standalone checks without any models. No Blender or original rig data needed.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
from runpy import run_path
import struct
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL = run_path(str(ROOT / "character_fit/knee_rings.py"))
find_patch, make_grid = MODEL["find_patch"], MODEL["make_grid"]
FIXTURES = run_path(str(ROOT / "tests/costume_landmarks.py"))
# Material layers, lower/upper edge counts, inserted rows, uninterrupted
# transverse loops through four-valent vertices, quads per material per side.
EXPECTED = {
    "少女": (("体", "肌"), 24, 16, 13, 11, 236),
    "桑多涅": (("体2", "袜+"), 12, 16, 13, 11, 218),
    "林尼": (("腿",), 11, 11, 14, 14, 165),
}


def fixture(name):
    path = ROOT / "MMD实测" / "GLB" / (name + ".glb")
    points, materials, labels = FIXTURES["read_geometry"](path)
    joints = FIXTURES["detect"](points, materials, labels)
    raw = path.read_bytes()
    size, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20+size])

    def array(index, dtype, columns):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        start = 28 + size + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        assert acc["componentType"] == {"<u4": 5125, "<f4": 5126}[dtype]
        assert view.get("byteStride", 4*columns) == 4*columns
        width = 1 if dtype == "<u4" else columns
        return np.frombuffer(raw, dtype, width*acc["count"], start).reshape(-1, columns)

    uv, faces, offset = [], [], 0
    for primitive in doc["meshes"][0]["primitives"]:
        values = array(primitive["attributes"]["TEXCOORD_0"], "<f4", 2)
        uv.append(values)
        faces.append(array(primitive["indices"], "<u4", 3).astype(int) + offset)
        offset += len(values)
    assert offset == len(points)
    return points, np.vstack(faces), np.vstack(uv), materials, labels, joints


def boundary(faces):
    """Directed boundary, checking manifold incidence and local winding."""
    directed = Counter((a, b) for f in faces.tolist() for a, b in zip(f, f[1:]+f[:1]))
    assert all(a != b and n == 1 for (a, b), n in directed.items())
    return {(a, b) for a, b in directed if (b, a) not in directed}


def loops_and_poles(grid, lower, upper, xyz, axis, knee, length):
    offset = len(grid.old)
    bottom, top = (np.searchsorted(grid.old, row) for row in (lower, upper))
    seam = np.vstack(([bottom[0], bottom[-1]], offset + grid.seam, [top[0], top[-1]]))
    assert np.all(seam[:, 0] != seam[:, 1])
    np.testing.assert_allclose(xyz[seam[:, 0]], xyz[seam[:, 1]], atol=1.e-9, rtol=0)
    # Join coincident positions only in the test graph. Preserve the actual
    # UV split and never merge vertices from another material or leg.
    remap = np.arange(len(xyz))
    remap[seam[:, 1]] = seam[:, 0]
    faces = remap[grid.faces]
    terminals = {(remap[a], remap[b]) for row in (bottom, top[::-1])
                 for a, b in zip(row, row[1:])}
    assert boundary(faces) == terminals
    neighbors, around = defaultdict(set), defaultdict(set)
    for face in faces.tolist():
        assert len(set(face)) == 4
        for a, b, c in zip(face[-1:]+face[:-1], face, face[1:]+face[:1]):
            neighbors[b].update((a, c))
            around[b, a].add(c)
            around[b, c].add(a)
    # A cylinder has Euler characteristic zero. Original terminal edges
    # remain its only boundaries.
    assert len(neighbors) + len(faces) == sum(map(len, neighbors.values())) // 2
    degrees = Counter(len(n) for v, n in neighbors.items() if v >= offset)
    poles = [v for v, n in neighbors.items() if v >= offset and len(n) != 4]
    target = abs(len(lower)-len(upper)) // 2
    assert set(degrees) <= {3, 4, 5} and degrees[3] == degrees[5] == target
    assert np.all((xyz[poles]-knee) @ axis < -.12*length)

    def trace(prev, start, nxt):
        # A regular loop continues through the opposite edge at a vertex.
        across = neighbors[start] - {prev, nxt}
        assert len(across) == 2
        path = [start, min(across)]
        while True:
            a, b = path[-2:]
            if len(neighbors[b]) != 4:
                assert b in poles
                return []
            step, = neighbors[b] - around[b, a] - {a}
            if step == start:
                return path
            assert step not in path
            path.append(step)

    paths = [trace(a, b, c) for a, b, c in zip(seam[:, 0], seam[1:, 0], seam[2:, 0])]
    closed = [row for row in paths if row]
    assert len(paths) == grid.rings and all(len(row) == len(upper)-1 for row in closed)
    assert len(set(v for row in closed for v in row)) == sum(map(len, closed))
    heights = np.array([np.median((xyz[row]-knee) @ axis) for row in closed])
    assert np.all(np.diff(heights) > 0) and heights[0] < 0 < heights[-1]
    assert np.min(np.abs(heights)) < .015*length
    return len(closed), target


def orientation(uv):
    edges = np.roll(uv, -1, axis=1) - uv
    nxt = np.roll(edges, -1, axis=1)
    return edges[..., 0]*nxt[..., 1] - edges[..., 1]*nxt[..., 0]


def quality(points, uv, faces, paths, joints, grid):
    hip, knee, ankle = joints
    axis = (hip-ankle)/np.linalg.norm(hip-ankle)
    length = min(np.linalg.norm(hip-knee), np.linalg.norm(ankle-knee))
    lower, upper, left, right = paths
    assert np.array_equal(points[left], points[right])
    assert np.array_equal(grid.keep, np.r_[lower, upper])
    assert np.array_equal(grid.old, np.unique(faces))
    assert set(grid.old[grid.faces[grid.faces < len(grid.old)]]) == set(grid.keep)
    ends = {(a, b) for row in (lower, upper[::-1]) for a, b in zip(row, row[1:])}
    original = boundary(faces)
    rebuilt = {(grid.old[a], grid.old[b]) for a, b in boundary(grid.faces)
               if max(a, b) < len(grid.old)}
    assert rebuilt == ends and ends <= original
    donors = set(map(tuple, faces.tolist()))
    assert all(tuple(row) in donors for row in grid.donors)
    assert grid.weights.min() >= 0 and grid.weights.max() <= 1
    np.testing.assert_allclose(grid.weights.sum(1), 1., atol=1.e-12)
    xyz = np.vstack((points[grid.old], grid.interpolate(points)))
    assert np.isfinite(xyz).all() and grid.faces.shape[1] == 4
    assert grid.faces.min() >= 0 and grid.faces.max() < len(xyz)
    tex = np.vstack((uv[grid.old], grid.interpolate(uv)))
    seam = tex[grid.seam+len(grid.old)]
    assert np.min(np.linalg.norm(seam[:, 0]-seam[:, 1], axis=1)) > .1
    # Mirrored UV islands have opposite winding. Compare to the same source.
    sign = np.sign(orientation(uv[faces])[0, 0])
    assert np.min(sign*orientation(uv[faces])) > 0
    assert np.min(sign*orientation(tex[grid.faces])) > 1.e-9
    quads = xyz[grid.faces]
    edges = np.roll(quads, -1, axis=1)-quads
    lengths = np.linalg.norm(edges, axis=2)
    assert lengths.min() > .008*length and np.max(lengths.max(1)/lengths.min(1)) < 5.
    unit = edges/lengths[..., None]
    following = np.roll(unit, -1, axis=1)
    normals = np.cross(unit, following)
    sine = np.linalg.norm(normals, axis=2)
    assert np.min(sine) > .5
    angles = np.degrees(np.arctan2(sine, -(unit*following).sum(2)))
    normals /= sine[..., None]
    flat = (normals*np.roll(normals, 2, axis=1)).sum(2).min()
    assert flat > .30, flat
    radial = quads.mean(1)-knee
    radial -= (radial @ axis)[:, None]*axis
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    assert np.min((normals*radial[:, None, :]).sum(2)) > .50
    loops, poles = loops_and_poles(grid, lower, upper, xyz, axis, knee, length)
    return loops, poles, angles.min(), angles.max(), flat


def check_winding(points, triangles, joints, ids, grid):
    """A global flip must preserve the surface and reverse every face and rim."""
    inward = triangles[:, ::-1]
    other_ids, *paths = find_patch(points, inward, *joints)
    assert set(ids) == set(other_ids)
    reverse = make_grid(points, inward[other_ids], paths, *joints)
    np.testing.assert_array_equal(reverse.old, grid.old)
    np.testing.assert_array_equal(reverse.keep, grid.keep)
    np.testing.assert_allclose(reverse.interpolate(points), grid.interpolate(points),
                               atol=1.e-9, rtol=0)
    # Cyclically rotating the starting corner preserves orientation.
    def canonical(faces):
        start = faces.argmin(axis=1)
        indices = (start[:, None] + np.arange(4)) % 4
        return sorted(map(tuple, np.take_along_axis(faces, indices, axis=1)))

    assert canonical(reverse.faces) == canonical(grid.faces[:, ::-1])
    assert boundary(reverse.faces) == {(b, a) for a, b in boundary(grid.faces)}

    # A single reversed triangle at the hinge is inconsistent in either
    # winding. Never accept that mixed patch as a coherent chart.
    center = points[triangles[ids]].mean(axis=1)
    mid = ids[np.argmin(np.abs((center-joints[1]) @ (joints[0]-joints[2])))]
    for source in (triangles, inward):
        mixed = source.copy()
        mixed[mid] = source[mid, ::-1]
        patch = find_patch(points, mixed, *joints)
        if patch is not None:
            affected, *paths = patch
            assert mid in affected
            with np.testing.assert_raises(ValueError):
                make_grid(points, mixed[affected], paths, *joints)


def check_model(name):
    p, faces, uv, materials, labels, joints = fixture(name)
    layers, n, m, rows, continuous, count = EXPECTED[name]
    rng = np.random.default_rng(42)
    checked = 0
    for side, sign in ((".L", 1), (".R", -1)):
        landmarks = np.stack([joints[k+side] for k in ("hip", "knee", "ankle")])
        same = (p[faces, 0].mean(axis=1)-joints["pelvis"][0])*sign > 0
        previous = None
        for layer in layers:
            tri = faces[same & (labels[faces[:, 0]] == materials.index(layer))]
            ids, *paths = find_patch(p, tri, *landmarks)
            grid = make_grid(p, tri[ids], paths, *landmarks)
            check_winding(p, tri, landmarks, ids, grid)
            loops, poles, amin, amax, flat = quality(p, uv, tri[ids], paths, landmarks, grid)
            assert (len(paths[0])-1, len(paths[1])-1, grid.rings, loops, len(grid.faces)) == (
                n, m, rows, continuous, count)
            # Compare actual vertices in corresponding quads, not source IDs.
            surface = np.vstack((p[grid.old], grid.interpolate(p)))[grid.faces]
            if previous is not None:
                np.testing.assert_allclose(surface, previous, atol=1.e-8, rtol=0)
            previous = surface
            order = rng.permutation(len(tri))
            factor, offset = 4.132, np.array([3., -4., 1.2])
            moved, targets = p*factor+offset, landmarks*factor+offset
            ix, *bounds = find_patch(moved, tri[order], *targets)
            assert set(order[ix]) == set(ids)
            assert all(np.array_equal(a, b) for a, b in zip(bounds, paths))
            shifted = make_grid(moved, tri[order[ix]], bounds, *targets)
            assert np.array_equal(shifted.faces, grid.faces)
            np.testing.assert_allclose(shifted.interpolate(moved), grid.interpolate(p)*factor+offset,
                                       atol=1.e-8, rtol=0)
            print(name, side, layer, f"{count} quads, {loops}/{rows} regular loops,"
                  f" {poles} pole pairs, angles {amin:.2f}°–{amax:.2f}°, normal dot {flat:.3f}")
            checked += 1
    return checked


def tube(lower=12, upper=12):
    """Triangulated cylinder with one split seam and an optional count change."""
    rows, faces = [], []
    for z in (-.21, -.145, -.10, -.055, 0., .04, .065, .15):
        n = lower if z <= 0 else upper
        angle = np.linspace(0., 2*np.pi, n+1)
        xyz = np.column_stack((.055*np.cos(angle), .055*np.sin(angle), np.full(n+1, z)))
        xyz[-1] = xyz[0]
        cur = sum(map(len, rows))
        if rows:
            m = len(rows[-1])-1
            prev = cur-m-1
            a = b = 0
            while a < m or b < n:
                if a < m and (a+1)*n <= (b+1)*m:
                    faces.append((prev+a, prev+a+1, cur+b))
                    a += 1
                else:
                    faces.append((prev+a, cur+b+1, cur+b))
                    b += 1
        rows.append(xyz)
    return np.vstack(rows), np.array(faces), np.array([[0., 0., .5], [0., 0., 0.], [0., 0., -.5]])


def check_fallbacks():
    def reject(p, faces, joints):
        patch = find_patch(p, faces, *joints)
        if patch is None:
            return
        ids, *paths = patch
        try:
            make_grid(p, faces[ids], paths, *joints)
        except (ValueError, np.linalg.LinAlgError):
            return
        raise AssertionError("Expected unsupported patch to fall back")

    p, f, joints = tube()
    ids, *bounds = find_patch(p, f, *joints)
    grid = make_grid(p, f[ids], bounds, *joints)
    assert grid.rings == 13
    check_winding(p, f, joints, ids, grid)
    assert find_patch(p, f[:0], *joints) is None
    assert find_patch(p, f, *np.zeros_like(joints)) is None
    assert find_patch(p, f, *joints, require_equal=True) is not None
    for a, b in ((11, 12), (12, 11), (10, 16), (12, 20)):
        reject(*tube(a, b))
    reject(p, np.delete(f, len(f)//2+3, axis=0), joints)  # hole in the hinge
    reject(p, np.vstack((f, f[len(f)//2+3])), joints)     # duplicate triangle
    reject(p, np.repeat([[1, 1, 1]], 30, axis=0), joints)
    split = p.copy()
    split[bounds[2][2], 0] += .005
    reject(split, f, joints)                             # separated seam
    collapsed = p.copy()
    collapsed[42] = collapsed[43]
    reject(collapsed, f, joints)
    print("Synthetic tubes, winding preservation and safe fallback checks passed.")


if __name__ == "__main__":
    check_fallbacks()
    if "--synthetic" not in sys.argv:
        assert sum(check_model(name) for name in EXPECTED) == 10
        print("All 10 knee layers passed.")
