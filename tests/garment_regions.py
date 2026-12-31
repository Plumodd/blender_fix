"""Check static garment selection against independent artist-weight regions.

blender -b -t 2 --factory-startup --disable-autoexec --python-exit-code 1 \
    -P tests/garment_regions.py

No registration, scene saving or source edits. The PMX references are
used only for assertions, never passed to the classifier.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_io import MODELS, ROOT, array, load, reference
from mmd_oracle import regions

sys.path.insert(0, str(ROOT))
from character_fit import costume, costume_infer
from character_fit.garment_regions import classify
from character_fit.pipeline import _points


# Expected static triangle counts for the mixed atlases in the original
# unmerged GLBs. Facial accessories and ankle bows are kept with the body.
MIXED = {
    "少女": {"体": 2940, "裙": 3602},
    "桑多涅": {"体": 13536, "体2": 738, "裙2": 900, "裙内": 900, "饰": 5360},
    "林尼": {},
}
STATIC = set(("袖饰 袖 披肩 披肩饰 披风 披风饰 带 裙 裙3 裙饰 饰内 裙饰内 披肩背 后披风 "
              "肩披 猫 马甲 裤 外套 外套侧 外套蝴蝶结 外套绳 腿带 花边 配件2 新規 金属扣 "
              "胸口结 手环 腿带2 披风2 披风3 金属链 外套扣 披风背").split())


class Collection:
    """Array-backed stand-in for a reordered mesh, leaving Blender untouched."""
    def __init__(self, **fields):
        self.fields = fields

    def __len__(self):
        return len(next(iter(self.fields.values())))

    def foreach_get(self, field, out):
        out[:] = self.fields[field]


def mesh_view(points, faces, materials, slots):
    degree = np.array([len(f) for f in faces])
    polygons = Collection(loop_start=np.cumsum(degree)-degree, loop_total=degree,
                          material_index=slots)
    mesh = SimpleNamespace(vertices=points, polygons=polygons,
                           loops=Collection(vertex_index=np.concatenate(faces)))
    return SimpleNamespace(data=mesh, material_slots=[SimpleNamespace(name=n) for n in materials])


def reordered(points, triangles, materials, slots, joints):
    rng = np.random.default_rng(607)
    vertex = rng.permutation(len(points))
    face = rng.permutation(len(triangles))
    slot = rng.permutation(len(materials))
    tri = np.argsort(vertex)[triangles[face, ::-1]]
    offset = np.array([11., -8., 13.])
    xyz = 3.7 * points[vertex] + offset
    markers = {k: 3.7 * p + offset for k, p in joints.items()}
    obj = mesh_view(xyz, tri, np.array(materials)[slot], np.argsort(slot)[slots[face]])
    return classify(obj, xyz, markers)[np.argsort(face)]


def named_examples(points, joints):
    # Mixed polygons and shared borders. Include a disconnected low skirt
    # panel without a shoe attachment, and an ambiguous user-defined slot.
    labels = ["Skin", "Tight_Shirt", "Skirt.Lining", "Stocking", "Leg Strap", "袖口",
              "Glove", "鞋饰", "Jacket", "Custom.001", "Hair", "Hoodie", "Hand"]
    expected = [False, True, True, False, True, True, False, False, True, False, False, True, False]
    v = points[:3*len(labels)].copy()
    v[:] = np.random.default_rng(923).normal(joints["chest"], .015, size=v.shape)
    v[:5] = joints["ankle.L"] + np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.],
                                         [.01, .01, 0.], [.02, 0., 0.]])
    v[21:24] += joints["toe.L"]-joints["chest"]
    faces = [[0, 1, 2], [1, 3, 2, 0], [1, 4, 3]]
    faces.extend(np.arange(3*i, 3*i+3) for i in range(3, len(labels)))
    obj = mesh_view(v, faces, labels, np.arange(len(labels)))
    assert classify(obj, v, joints).tolist() == expected


def check(name):
    obj = load(name)
    points = _points(obj)
    materials = costume.names(obj)
    labels = costume.labels(obj.data)
    slots = array(obj.data.polygons, "material_index", dtype=np.int32)
    triangles = array(obj.data.loops, "vertex_index", dtype=np.int32).reshape(-1, 3)
    assert len(triangles) == len(slots)
    joints = costume.landmarks(obj, points)
    mask = classify(obj, points, joints)
    assert mask.dtype == np.bool_ and mask.shape == slots.shape
    assert np.array_equal(mask, classify(obj, points, joints, materials))
    for i, material in enumerate(materials):
        count = int((slots == i).sum())
        expected = MIXED[name].get(material, count if material in STATIC else 0)
        actual = int(mask[slots == i].sum())
        assert actual == expected, (name, material, actual, expected)
    assert np.array_equal(mask, reordered(points, triangles, materials, slots, joints))
    anonymous = SimpleNamespace(data=obj.data, material_slots=[
        SimpleNamespace(name=f"Material.{i:03d}") for i in range(len(materials))])
    markers = costume.landmarks(obj, points, anonymous=True)
    broad = costume_infer.infer_materials(points, labels)
    hints = costume_infer.skin_layers(points, labels, broad, markers)
    inferred = classify(anonymous, points, markers, hints)
    assert np.array_equal(mask, inferred), (name, int((mask != inferred).sum()))
    garment = np.zeros(len(points), dtype=bool)
    garment[triangles[mask]] = True
    assert not garment[triangles[~mask]].any()
    for label, selected in regions(reference(name)).items():
        part = label.split(".")[0]
        if part in ("skirt", "cape", "shawl", "coattail", "ribbon", "sleeve"):
            assert garment[selected].all(), (name, label)
        if part in ("hair", "hat", "face", "teeth", "tongue", "mouth", "lid", "eye",
                    "foot", "thumb", "index", "middle", "ring", "pinky"):
            assert not garment[selected].any(), (name, label)
    assert np.array_equal(points, _points(obj)) and materials == costume.names(obj)
    assert not obj.vertex_groups and not obj.modifiers and not bpy.data.armatures
    named_examples(points, joints)
    print("GARMENT OK", name, int(mask.sum()), "static faces,", int(garment.sum()),
          "vertices, identical with reordered and anonymous slots", flush=True)


if __name__ == "__main__":
    assert bpy.app.background
    for model in MODELS:
        check(model)
