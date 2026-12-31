"""Compare local single-layer mesh self-intersections in actual reloaded files."""
import json
import sys
from math import radians, degrees
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import DATA, MODELS, PRIVATE, ROOT, reference, array
from mmd_oracle import regions
from knee_audit import Geometry
sys.path.insert(0, str(ROOT))
from character_fit.pipeline import _points


def patch(mesh, rest, mask):
    # Each material can carry a deliberately coincident layer of clothing.
    # Inspect layers independently and treat split UV seams as neighbours.
    ids = array(mesh.loops, "vertex_index", dtype=np.int32)
    active = np.logical_or.reduceat(mask[ids], array(mesh.polygons, "loop_start", dtype=np.int32))
    material = array(mesh.polygons, "material_index", dtype=np.int32)
    data = {}
    for k in np.unique(material[active]):
        faces = [tuple(mesh.polygons[i].vertices) for i in np.flatnonzero(active & (material == k))]
        unique, inv = np.unique(np.concatenate(faces), return_inverse=True)
        _, local = np.unique(np.rint(rest[unique] * 1.e6), axis=0, return_inverse=True)
        faces = [tuple(f.tolist()) for f in np.split(inv.ravel(), np.cumsum(list(map(len, faces)))[:-1])]
        ids_per_face = [set(local.ravel()[list(f)].tolist()) for f in faces]
        data[mesh.materials[k].name] = unique, faces, ids_per_face
    return data


def overlap(coords, layer):
    ids, faces, local = layer
    tree = BVHTree.FromPolygons(coords[ids].tolist(), faces)
    return {(i, j) for i, j in tree.overlap(tree)
            if i < j and not (local[i] & local[j])}


def inspect(name, path=None, angles=None):
    bpy.ops.wm.open_mainfile(filepath=str(path or DATA / "绑定结果" / (name + ".blend")),
                             load_ui=False, use_scripts=False)
    ctx = bpy.context
    rig = bpy.data.objects["CF_Rig"]
    body = rig["cf_body"]
    pose = rig.pose.bones
    geometry = Geometry(rig["cf_src_0"], body, rig)
    masks = geometry.regions(regions(reference(name)))
    data = {}

    def sample():
        rig.update_tag()
        ctx.view_layer.update()
        return _points(body.evaluated_get(ctx.evaluated_depsgraph_get()))

    rest = sample()
    for side in (".L", ".R"):
        for region, upper, lower, end in (("knee", "thigh", "shin", "foot"),
                                         ("elbow", "upper_arm", "forearm", "hand")):
            fmt = region + side
            source = patch(body.data, rest, masks[fmt])
            assert source
            neutral = {k: overlap(rest, layer) for k, layer in source.items()}
            master = pose[upper + "_parent" + side]
            ctrl = pose[lower + "_fk" + side]
            master["IK_FK"] = 1.
            sample()
            a, b, c = [pose["DEF-" + k + side] for k in (upper, lower, end)]
            initial = (b.head-a.head).angle(c.head-b.head)
            sweep = range(5, 151, 5) if region == "knee" else range(15, 121, 15)
            for degrees_target in (sweep if angles is None else angles):
                if degrees_target > 120 and region == "elbow":
                    continue
                ctrl.matrix_basis = Matrix.Rotation(radians(degrees_target)-initial, 4, 'X')
                xyz = sample()
                angle = degrees((b.head-a.head).angle(c.head-b.head))
                assert abs(angle-degrees_target) < 1.
                counts = {}
                for k, layer in source.items():
                    pairs = overlap(xyz, layer)
                    counts[k] = dict(faces=len(layer[1]), neutral=len(neutral[k]),
                                     bent=len(pairs), new=len(pairs-neutral[k]),
                                     existing=len(pairs & neutral[k]),
                                     sampled_vertices=int((~geometry.kept[layer[0]]).sum()))
                label = fmt + str(degrees_target)
                data[label] = counts
                print(name, label, {k:(c["faces"], c["neutral"], c["new"]) for k,c in counts.items()},
                      flush=True)
            ctrl.matrix_basis = Matrix.Identity(4)
            master["IK_FK"] = 0.
            assert abs(sample() - rest).max() < .00001
    return data


if __name__ == '__main__':
    assert bpy.app.background
    results = {name: inspect(name) for name in MODELS}
    (PRIVATE / "bends.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
    assert all(stats["new"] == 0 for samples in results.values() for layers in samples.values()
               for stats in layers.values()), "New local intersection; inspect bends.json"
