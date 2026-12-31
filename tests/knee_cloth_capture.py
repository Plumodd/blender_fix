"""Capture evaluated triangles in a separate background Blender process.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
    -P tests/knee_cloth_capture.py -- [--directory <scenes>] [--output <snapshots>]

Input scenes use their Chinese filenames. For numbered trials pass, for
example, --pattern "ring{index}.blend". No .blend file is saved.
"""
import argparse
from math import degrees, radians
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, MODELS, PRIVATE, array

ANGLES = (5, 8, 10, 12, *range(15, 151, 5))


def snapshot(body, rig):
    rig.update_tag()
    bpy.context.view_layer.update()
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.data
    assert (len(mesh.vertices), len(mesh.polygons)) == (len(body.data.vertices), len(body.data.polygons))
    xyz = array(mesh.vertices, 'co', 3)
    world = np.asarray(obj.matrix_world)
    xyz = xyz @ world[:3, :3].T + world[:3, 3]
    assert np.isfinite(xyz).all()
    # Blender can change the diagonal of a non-planar quad as it bends.
    mesh.calc_loop_triangles()
    tri = array(mesh.loop_triangles, 'vertices', 3, np.int32)
    face = array(mesh.loop_triangles, 'polygon_index', dtype=np.int32)
    return xyz, tri, face


def candidates(xyz, tri, face, keep):
    """Query the local leg against the whole mesh, including remote cloth."""
    bounds = xyz[tri[keep]]
    lo, hi = bounds.min(axis=(0, 1)), bounds.max(axis=(0, 1))
    all_tri = xyz[tri]
    wide = np.flatnonzero(((all_tri.max(axis=1) >= lo) & (all_tri.min(axis=1) <= hi)).all(axis=1))
    pts = xyz.tolist()
    probe = BVHTree.FromPolygons(pts, tri[keep].tolist(), all_triangles=True)
    check = BVHTree.FromPolygons(pts, tri[wide].tolist(), all_triangles=True)
    hits = np.asarray(probe.overlap(check), dtype=np.intp).reshape(-1, 2)
    pairs = np.column_stack((keep[hits[:, 0]], wide[hits[:, 1]]))
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    return pairs[face[pairs[:, 0]] != face[pairs[:, 1]]]


def capture(index, filename, output):
    assert bpy.app.background and not bpy.context.preferences.filepaths.use_scripts_auto_execute
    result = bpy.ops.wm.open_mainfile(filepath=str(filename), load_ui=False, use_scripts=False)
    assert result == {'FINISHED'}
    rig, = [a for a in bpy.context.scene.objects if a.type == 'ARMATURE' and a.get('cf_body')]
    body = rig['cf_body']
    pose = rig.pose.bones
    rest, triangles, polygons = snapshot(body, rig)
    mat = array(body.data.polygons, 'material_index', dtype=np.int32)
    names = np.asarray([m.name if m else '?' for m in body.data.materials])
    edges = array(body.data.edges, 'vertices', 2, np.int32)
    print("SOURCE", filename.name, body.name, len(rest), len(triangles), flush=True)
    for side in 'LR':
        suffix = '.' + side
        master, ctrl = pose['thigh_parent' + suffix], pose['shin_fk' + suffix]
        basis, switch = ctrl.matrix_basis.copy(), float(master['IK_FK'])
        bones = [pose['DEF-' + k + suffix] for k in ('thigh', 'shin', 'foot')]

        def angle():
            a, b, c = [bone.head for bone in bones]
            return degrees((b - a).angle(c - b))

        hip, knee, ankle = np.array([rig.matrix_world @ b.head for b in bones])
        other = rig.matrix_world @ pose['DEF-shin.' + ('R' if side == 'L' else 'L')].head
        up = hip - ankle
        up /= np.linalg.norm(up)
        length = min(np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee))
        axial = (rest - knee) @ up
        rho = np.linalg.norm(rest - knee - axial[:, None] * up, axis=1)
        # Keep a wider area than the analysis mask, including every corner
        # of touched polygons even when the evaluated diagonal changes.
        region = (np.abs(axial) <= .58 * length) & (rho <= .39 * length)
        local = np.zeros(len(mat), dtype=bool)
        local[polygons[region[triangles].any(1)]] = True
        ids = np.unique(triangles[local[polygons]])
        initial = angle()
        stats = dict(names=names, mat=mat, edges=edges, rest=rest, triangles=triangles,
                     polygons=polygons, axial=axial, rho=rho, length=length, knee=knee,
                     hip=hip, ankle=ankle, ids=ids, angles=np.asarray(ANGLES), initial=initial,
                     mid_x=.5 * (knee[0]+other[0]), source=filename.name, side=side,
                     model=MODELS[index])
        try:
            for target in (0, *ANGLES):
                if target:
                    master['IK_FK'] = 1.
                    ctrl.matrix_basis = Matrix.Rotation(radians(target - initial), 4, 'X')
                    xyz, tri, face = snapshot(body, rig)
                else:
                    xyz, tri, face = rest, triangles, polygons
                tag = str(target)  # 0 means the saved neutral pose, not forced extension.
                measured = angle()
                assert not target or abs(measured-target) < .05, (filename, side, measured, target)
                keep = np.flatnonzero(local[face])
                pairs = candidates(xyz, tri, face, keep)
                key = np.unique(tri[pairs])
                stats['xyz' + tag] = xyz[key].astype(np.float32)
                stats['index' + tag] = key
                stats['pair' + tag] = tri[pairs]
                stats['poly' + tag] = face[pairs]
                stats['pose' + tag] = xyz[ids].astype(np.float32)
                stats['local_tri' + tag] = tri[keep]
                stats['local_poly' + tag] = face[keep]
                stats['measured' + tag] = measured
        finally:
            ctrl.matrix_basis = basis
            master['IK_FK'] = switch
            check_rest, _, _ = snapshot(body, rig)
        stats['reset'] = float(np.abs(check_rest - rest).max())
        assert stats['reset'] < 1.e-5, (filename, side, stats['reset'])
        np.savez_compressed(output / f'volume{index}{side}.npz', **stats)
        print("CAPTURED", MODELS[index], side, len(ANGLES), len(ids), stats['reset'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DATA / '绑定结果')
    parser.add_argument('--output', type=Path, default=PRIVATE / 'cloth')
    parser.add_argument('--pattern', default='{name}.blend')
    opts = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    opts.output.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(MODELS):
        path = opts.directory / opts.pattern.format(name=name, index=i)
        capture(i, path.resolve(strict=True), opts.output.resolve())
