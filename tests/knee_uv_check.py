"""Blender background regression for UV-preserving knee reconstruction."""
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from character_fit import knee_rebuild, knee_rings


def area(a, b, c):
    # Independent signed area check for each possible triangle in a UV quad.
    u, v = b - a, c - a
    return u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]


def fixture(n=16, m=22):
    theta = np.tile(np.linspace(0., 2.*np.pi, n+1), m+1)
    z = np.repeat(np.linspace(-.45, .32, m+1), n+1)
    points = np.c_[.12*np.cos(theta), .12*np.sin(theta), z]
    uv = np.c_[theta/(2.*np.pi), (z+.45)/.77]
    ids = np.arange(len(points)).reshape(m+1, n+1)
    a, b, c, d = (x.ravel() for x in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]))
    faces = np.r_[np.c_[a, b, c], np.c_[c, d, a]]
    # Three perturbation passes preserve every source triangle's winding.
    rng = np.random.default_rng(11)
    warped = uv.copy()
    for _ in range(3):
        for i in rng.permutation(len(points)):
            row, col = divmod(int(i), n+1)
            if 0 < col < n and 0 < row < m:
                previous = warped[i].copy()
                warped[i] += rng.uniform(-.5, .5, 2)/[n, m]
                adjacent = faces[(faces == i).any(axis=1)]
                if area(*warped[adjacent].transpose(1, 0, 2)).min() < .0002:
                    warped[i] = previous
    return points, faces, uv.astype(np.float32), warped.astype(np.float32)


def main():
    assert bpy.app.background
    points, faces, uv, warped = fixture()
    joints = np.array([[0., 0., 1.], [0., 0., 0.], [0., 0., -1.]])
    ids, *paths = knee_rings.find_patch(points, faces, *joints)
    source = faces[ids]
    grid = knee_rings.make_grid(points, source, paths, *joints)
    assert knee_rebuild._clean(grid, points)
    assert area(*warped[faces].transpose(1, 0, 2)).min() > 0.
    quads = np.vstack((warped[grid.old], grid.interpolate(warped)))[grid.faces]
    a, b, c, d = quads.transpose(1, 0, 2)
    ac = np.minimum(area(a, b, c), area(c, d, a)) <= 0.
    bd = np.minimum(area(b, c, d), area(d, a, b)) <= 0.
    observed = (len(quads), np.count_nonzero(ac | bd), np.count_nonzero(ac & bd))
    assert observed == (208, 12, 1), observed

    # Exercise the real selector with a valid first layer and a second layer
    # that independently passes or vetoes the geometry, in both UV windings.
    landmarks = {"pelvis": np.array([-.5, 0., 1.])}
    for side, x in ((".L", 0.), (".R", -1.)):
        for name, joint in zip(("hip", "knee", "ankle"), joints):
            landmarks[name+side] = joint + [x, 0., 0.]
    profile = SimpleNamespace(materials=["leg"], joints=landmarks)
    mesh = bpy.data.meshes.new("UV regression")
    try:
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        corners = np.array([loop.vertex_index for loop in mesh.loops])
        protected = np.zeros(len(points), dtype=bool)
        for sign in (1., -1.):
            for layer, safe in ((uv, True), (warped, False)):
                values = layer * np.array([sign, 1.], dtype=np.float32)
                assert knee_rebuild._uv_safe(grid, source, values) == safe
                plans = knee_rebuild._find(mesh, points, profile, protected, corners,
                                           {"base": uv, "detail": values})
                assert len(plans) == int(safe), (sign, safe, len(plans))
    finally:
        bpy.data.meshes.remove(mesh)
    print("UV regression passed. %d quads, %d non-convex, %d invalid on both diagonals." % observed)


if __name__ == "__main__":
    main()
