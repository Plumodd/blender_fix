"""Independent knee-ring regression. Run with Python + NumPy, without Blender.

    py -3.12 -B tests/knee_synthetic.py [--stress 256]

No character assets, rig, landmark detector or Blender mesh editing are used.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from runpy import run_path

import numpy as np

# Bypass the add-on's __init__.py and the same-named test module.
SOLVER = run_path(str(Path(__file__).resolve().parents[1] / "character_fit/knee_rings.py"))
find_patch, make_grid = SOLVER["find_patch"], SOLVER["make_grid"]


Z = np.array([-.53, -.43, -.29, -.20, -.12, -.035, .045, .13, .222, .34, .41])


def cylinder(sides, seed, defect=None, heights=Z):
    """Triangulate two open polylines by merging their angular samples."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi)
    xyz, uv, rows, triangles = [], [], [], []
    for z in heights:
        n = sides[0] if z < -.07 else sides[1]
        if len(sides) == 3 and z < -.4:
            n = sides[2]
        u = np.linspace(0., 1., n + 1)
        theta = phase + 2. * np.pi * u
        ring = np.column_stack((.115*np.cos(theta), .115*np.sin(theta), np.full_like(u, z)))
        ring[-1] = ring[0]
        if defect == "gap" and z == -.035:
            ring[-1, 0] += .003
        rows.append(np.arange(len(xyz), len(xyz) + len(ring)))
        xyz.extend(ring)
        uv.extend(zip(u, np.full_like(u, z + .55)))

    for a, b in zip(rows, rows[1:]):
        i = j = 0
        while i < len(a)-1 or j < len(b)-1:
            # Ties choose a random diagonal, including every equal-count cell.
            d = (i+1)*(len(b)-1) - (j+1)*(len(a)-1)
            if d < 0 or (d == 0 and rng.integers(2)):
                triangles.append((a[i], a[i+1], b[j]))
                i += 1
            else:
                triangles.append((a[i], b[j+1], b[j]))
                j += 1
    xyz, uv, triangles = map(np.asarray, (xyz, uv, triangles))
    if defect == "welded":
        lookup = np.arange(len(xyz))
        for row in rows:
            lookup[row[-1]] = row[0]
        triangles = lookup[triangles]
    if defect in ("hole", "flipped"):
        distance = np.linalg.norm(uv[triangles].mean(axis=1) - [.5, .55], axis=1)
        i = np.argmin(distance)
        if defect == "hole":
            triangles = np.delete(triangles, i, axis=0)
        else:
            triangles[i] = triangles[i, ::-1]
    order = rng.permutation(len(xyz))
    remap = np.argsort(order)
    faces = rng.permutation(remap[triangles])
    return xyz[order], uv[order], faces, [remap[row] for row in rows]


def frames():
    angle = .74
    c, s = np.cos(angle), np.sin(angle)
    tilt = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ np.array(
        [[1., 0., 0.], [0., c, -s], [0., s, c]])
    # Include the axis parallel to the solver's usual transverse reference.
    along_y = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    yield 1., np.eye(3), np.zeros(3)
    yield .003, tilt, np.array([2.7, -6.5, .19])
    yield 125., along_y, np.array([-53., 23., 752.])


def solve(xyz, faces, joints, strict=False):
    before = [a.copy() for a in (xyz, faces, joints)]
    try:
        strip = find_patch(xyz, faces, *joints, require_equal=strict)
        if strip is None:
            return None, "no strip"
        ids, *paths = strip
        try:
            grid = make_grid(xyz, faces[ids], paths, *joints)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return None, str(exc)
        return (ids, paths, grid), None
    finally:
        for original, current in zip(before, (xyz, faces, joints)):
            np.testing.assert_array_equal(current, original)


def check_mesh(result, points, faces, uv, expected, mirror, frame, inverted=False):
    ids, paths, grid = result
    scale, transform, offset = frame
    if mirror:
        expected = [row[::-1] for row in expected]
    lower, upper = expected[0], expected[-1]
    for found, wanted in zip(paths, (lower, upper, [r[0] for r in expected],
                                     [r[-1] for r in expected])):
        np.testing.assert_array_equal(found, wanted)
    use = np.isin(faces, np.concatenate(expected)).all(axis=1)
    np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(use))
    np.testing.assert_array_equal(np.sort(grid.keep), np.sort(np.r_[lower, upper]))
    np.testing.assert_array_equal(np.sort(grid.old), np.unique(faces[ids]))
    assert grid.faces.ndim == 2 and grid.faces.shape[1] == 4
    assert len(grid.seam) == grid.rings and grid.rings >= 3

    # Verify the entire directed perimeter against known input vertices. Each
    # non-perimeter edge must have exactly one oppositely oriented neighbor.
    new = len(points) + np.arange(len(grid.donors))
    lookup = np.r_[grid.old, new]
    assert grid.faces.min() >= 0 and grid.faces.max() < len(lookup)
    quads = lookup[grid.faces]
    np.testing.assert_array_equal(np.unique(quads), np.sort(np.r_[grid.keep, new]))
    assert np.all(np.diff(np.sort(quads, axis=1), axis=1) > 0)
    outgoing = Counter(zip(quads.ravel().tolist(), np.roll(quads, -1, axis=1).ravel().tolist()))
    assert max(outgoing.values()) == 1
    rim = {(a, b) for a, b in outgoing if (b, a) not in outgoing}
    left, right = new[grid.seam].T
    cycle = np.r_[lower, right, upper[::-1], left[::-1]]
    if inverted:
        cycle = cycle[::-1]
    assert len(np.unique(cycle)) == len(cycle)
    assert rim == set(zip(cycle, np.roll(cycle, -1)))
    assert len(np.unique(quads)) - (len(outgoing) + len(rim))//2 + len(quads) == 1

    # No sampling across a seam or from triangles outside the selected strip.
    source = set(map(tuple, np.sort(faces[ids], axis=1)))
    assert all(tuple(row) in source for row in np.sort(grid.donors, axis=1))
    assert np.all(grid.weights >= 0.) and np.isfinite(grid.weights).all()
    np.testing.assert_allclose(grid.weights.sum(axis=1), 1., rtol=0., atol=1.e-12)
    coordinates = (np.vstack((points, grid.interpolate(points))) - offset) @ transform / scale
    texture = np.vstack((uv, grid.interpolate(uv)))
    expected_xyz = (coordinates[grid.donors]*grid.weights[..., None]).sum(axis=1)
    np.testing.assert_allclose(coordinates[new], expected_xyz, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(texture[new], (uv[grid.donors]*grid.weights[..., None]).sum(axis=1),
                               rtol=0., atol=1.e-12)
    np.testing.assert_allclose(coordinates[left], coordinates[right], rtol=0., atol=1.e-10)
    np.testing.assert_allclose(texture[left, 1], texture[right, 1], rtol=0., atol=1.e-10)
    np.testing.assert_allclose(texture[left, 0], float(mirror), rtol=0., atol=1.e-10)
    np.testing.assert_allclose(texture[right, 0], float(not mirror), rtol=0., atol=1.e-10)

    # Every quad corner must retain the source winding and UV orientation,
    # including the poles where the circumferential count changes.
    q = coordinates[quads]
    delta = np.roll(q, -1, axis=1) - q
    length = np.linalg.norm(delta, axis=2)
    assert scale*length.min() >= 1.e-6
    unit = delta / length[..., None]
    normals = np.cross(np.roll(unit, 1, axis=1), unit)
    sign = -1 if mirror != inverted else 1
    assert np.all(sign * (normals[..., :2]*q[..., :2]).sum(axis=2) > 0.)
    edge = np.roll(texture[quads], -1, axis=1) - texture[quads]
    prev = np.roll(edge, 1, axis=1)
    assert np.all(sign * (prev[..., 0]*edge[..., 1] - prev[..., 1]*edge[..., 0]) > 0.)
    sine = np.linalg.norm(normals, axis=2)
    normals /= sine[..., None]
    opposite = (normals*np.roll(normals, 2, axis=1)).sum(axis=2)
    return quads, np.column_stack((coordinates[new], texture[new])), sine.min(), opposite.min()


def stress(count):
    """Randomized taper, twist, oval cross-sections and nonplanar boundaries."""
    outcomes = Counter()
    fallbacks = []
    joints = np.array([[0., 0., 1.], [0., 0., 0.], [0., 0., -1.]])
    for seed in range(count):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(12, 38))
        m = n + 2*int(rng.integers(0, 1 + n//4))
        sides = (m, n) if rng.integers(2) else (n, m)
        local, uv, faces, rows = cylinder(sides, seed)
        z = local[:, 2]
        radius, phase = rng.uniform(.09, .17), rng.uniform(-np.pi, np.pi)
        twist, taper = rng.uniform(-.4, .4), rng.uniform(-.26, .26)
        wave = rng.uniform(-.007, .007)
        theta = np.arctan2(local[:, 1], local[:, 0]) + z*twist
        rx, ry = radius*rng.uniform(.94, 1.06), radius*rng.uniform(.88, 1.10)
        factor = (1. + z*taper)*(1. + .03*np.cos(3.*theta))
        points = np.column_stack((factor*rx*np.cos(theta), factor*ry*np.sin(theta),
                                  z + wave*np.cos(2.*theta + phase)))
        for row in rows:
            points[row[-1]] = points[row[0]]
        result, reason = solve(points, faces, joints)
        if result is None:
            outcomes[reason] += 1
            fallbacks.append(dict(seed=seed, edges=sides, reason=reason))
            continue
        try:
            _, _, sine, cosine = check_mesh(result, points, faces, uv, rows[2:8], False,
                                            (1., np.eye(3), np.zeros(3)))
        except AssertionError as exc:
            raise AssertionError(("stress seed", seed, sides)) from exc
        if sine >= .39 and cosine > .3:
            outcomes["quality pass"] += 1
        else:
            outcomes["angle fallback"] += 1
            fallbacks.append(dict(seed=seed, edges=sides, min_corner_sine=float(sine),
                                  min_opposite_normal_dot=float(cosine)))
    return outcomes, fallbacks


def dense_rows():
    """Prefer a narrower legal patch when the requested chart exceeds the budget."""
    joints = np.array([[0., 0., 1.], [0., 0., 0.], [0., 0., -1.]])
    for sectors, levels in ((16, 120), (16, 160), (50, 40), (50, 50), (16, 200)):
        p, uv, f, rows = cylinder((sectors, sectors), 19, heights=np.linspace(-.53, .41, levels))
        result, why = solve(p, f, joints)
        if levels == 200:
            assert result is None
            continue
        assert result is not None, why
        ids, bounds, grid = result
        assert len(grid.old) < 800
        lo, hi = [next(i for i, row in enumerate(rows) if np.array_equal(row, b)) for b in bounds[:2]]
        _, _, sine, cosine = check_mesh(result, p, f, uv, rows[lo:hi+1], False,
                                        (1., np.eye(3), np.zeros(3)))
        assert sine >= .39 and cosine > .3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", type=int, default=0, help="additional randomized tube count")
    args = parser.parse_args()
    dense_rows()
    positive = [(6, 6), (13, 13), (24, 24), (40, 40), (55, 55), (16, 18),
                (18, 16), (21, 25), (26, 20), (24, 36), (36, 24)]
    negative = {"welded": (20, 20), "gap": (20, 20), "hole": (20, 20),
                "flipped": (20, 20), "too few": (5, 5), "too many": (56, 56),
                "odd difference": (18, 19), "too different": (14, 26),
                "equal only": (18, 20), "zero length": (20, 20)}
    # Each nearest pair below is unusable, but a neighboring row can be joined.
    # The expected source ranges are fixed by construction of the input tube.
    sparse = np.array([-.53, -.435, -.165, -.14, -.1, -.035, .045, .13, .222, .34, .41])
    dense = np.r_[-.53, -.43, -.29, -.271, np.linspace(-.235, .13, 14), .22, .34, .41]
    # Both row counts are exactly halfway between consecutive integers.
    half = np.array([-.53, -.43, -.3135, -.14, -.1, -.035, .045, .2025, .222, .34, .41])
    cases = [(None, p, Z, slice(2, 8)) for p in positive]
    cases += [(None, (18, 28, 20), Z, slice(1, 8)),      # count mismatch too large
              (None, (56, 54, 50), Z, slice(1, 8)),      # lower ring too large
              (None, (20, 20), sparse, slice(1, 8)),     # insufficient shin support
              (None, (50, 50), dense, slice(3, 18)),     # patch vertex budget
              (None, (20, 20), half, slice(2, 8))]       # rounding invariance
    cases += [(defect, sides, Z, None) for defect, sides in negative.items()]
    skipped, missed, changed = Counter(), Counter(), Counter()
    rebuilt = boundary_edges = quad_count = 0
    min_sine = min_cos = 1.
    max_error = 0.
    seeds = (19, 739)
    for seed in seeds:
        for defect, sides, heights, cut in cases:
            local, uv, triangles, rows = cylinder(sides, seed, defect, heights)
            # Mirroring an object transform can also preserve triangle order,
            # producing a globally inverted chart without any local folds.
            for mirror, inverted in ((False, False), (True, False), (True, True)):
                reference = None
                faces = triangles[:, ::-1] if mirror != inverted else triangles
                for scale, rotation, offset in frames():
                    transform = rotation @ np.diag([-1. if mirror else 1., 1., 1.])
                    points = scale * (local @ transform.T) + offset
                    joints = offset + np.outer([scale, 0., -scale], transform[:, 2])
                    if defect == "zero length":
                        joints[0] = joints[1]
                    key = (seed, sides, defect, mirror, inverted, scale)
                    result, reason = solve(points, faces, joints, strict=defect == "equal only")
                    if defect:
                        assert result is None, ("unsafe input accepted", key)
                        skipped[reason] += 1
                        continue
                    if result is None:
                        missed[f"{sides} {reason}"] += 1
                        continue
                    frame = (scale, transform, offset)
                    quads, sample, sine, cosine = check_mesh(
                        result, points, faces, uv, rows[cut], mirror, frame, inverted)
                    # The Blender integration also rejects poor corner angles.
                    assert sine >= .39 and cosine > .3, (key, sine, cosine)
                    if reference is None:
                        reference = quads, sample
                    elif not np.array_equal(quads, reference[0]):
                        changed[f"{sides} {len(reference[0])} to {len(quads)} quads"] += 1
                    else:
                        error = np.max(np.abs(sample-reference[1]))
                        assert error < 1.e-9, (key, error)
                        max_error = max(max_error, error)
                    min_sine, min_cos = min(min_sine, sine), min(min_cos, cosine)
                    rebuilt += 1
                    boundary_edges += len(result[2].keep)-2
                    quad_count += len(quads)
    summary = dict(seeds=seeds, rebuilt=rebuilt, missed=missed, topology_changes=changed,
                   safe_skips=sum(skipped.values()),
                   reasons=skipped, quads=quad_count, preserved_boundary_edges=boundary_edges,
                   min_corner_sine=float(min_sine), min_opposite_normal_dot=float(min_cos),
                   max_transform_error=float(max_error))
    if args.stress:
        summary["stress"], summary["stress_fallbacks"] = stress(args.stress)
    print(json.dumps(summary, indent=2))
    assert not missed, ("usable strips rejected", missed)
    assert not changed, ("topology changed after a similarity transform", changed)


if __name__ == "__main__":
    main()
