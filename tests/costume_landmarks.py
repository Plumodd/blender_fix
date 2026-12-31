"""Evaluate unrigged GLB fixtures. Only tests have access to artist landmarks.

Run with py -3 -B tests/costume_landmarks.py after tools/pmx_fixture.py.
"""
import json
from pathlib import Path
from runpy import run_path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = run_path(str(ROOT / "character_fit" / "costume_landmarks.py"))
detect = CODE["detect_costume"]


def read_geometry(path):
    """Read the uncompressed, identity-transform fixtures from pmx_fixture."""
    raw = path.read_bytes()
    length, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20 + length])
    assert not doc.get("skins")
    materials = [item["name"] for item in doc["materials"]]
    points, labels = [], []
    for primitive in doc["meshes"][0]["primitives"]:
        attrs = primitive["attributes"]
        assert not any(k.startswith(("JOINTS", "WEIGHTS")) for k in attrs)
        pos = doc["accessors"][attrs["POSITION"]]
        assert pos["componentType"] == 5126 and pos["type"] == "VEC3"
        view = doc["bufferViews"][pos["bufferView"]]
        assert view.get("byteStride", 12) == 12
        start = 28 + length + view.get("byteOffset", 0) + pos.get("byteOffset", 0)
        xyz = np.frombuffer(raw, "<f4", pos["count"] * 3, start).reshape(-1, 3)
        points.append(xyz[:, [0, 2, 1]] * [1., -1., 1.])
        labels.append(np.full(len(xyz), primitive["material"]))
    return np.vstack(points), materials, np.concatenate(labels)


def check_robustness(p, materials, labels, joints):
    # A shuffled material table with a different object translation and scale.
    offset = np.array([11.2, 1.5, -5.1])
    transformed = detect(p * 3.7 + offset, materials[::-1], len(materials) - 1 - labels)
    for key in joints:
        np.testing.assert_allclose(transformed[key], joints[key] * 3.7 + offset, atol=1.e-5)

    # Cuffs above a different arm angle and a floor-length outer garment
    # should not change the inferred scale or the leg centres.
    shell = p[::9].copy()
    shell[:, 0] *= 2.5
    shell[:, 1] += .45
    shell[:, 2] *= .7
    covered = detect(np.vstack((p, shell)), materials + ["Long skirt"],
                     np.r_[labels, np.full(len(shell), len(materials))])
    for key in joints:
        np.testing.assert_allclose(covered[key], joints[key], atol=1.e-5)

    for angle in (-9., 35.):
        pose = p.copy()
        goals = {}
        for side, sign in ((".L", 1.), (".R", -1.)):
            pivot = joints["shoulder" + side]
            wrist = joints["wrist" + side]
            a = np.radians(angle * sign)
            c, s = np.cos(a), np.sin(a)
            rotation = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
            w = np.clip((p[:, 0] - pivot[0]) / (.2 * (wrist[0] - pivot[0])), 0., 1.)
            w[(p[:, 2] < pivot[2] * .64) | (p[:, 2] > pivot[2] * 1.05)] = 0.
            pose += w[:, None] * ((p - pivot) @ rotation.T + pivot - p)
            goals["wrist" + side] = rotation @ (wrist - pivot) + pivot
        changed = detect(pose, materials, labels)
        for key in goals:
            assert np.linalg.norm(changed[key] - goals[key]) < .015


def evaluate(path):
    p, materials, labels = read_geometry(path)
    joints = detect(p, materials, labels)
    assert len(joints) == 25 and np.isfinite(list(joints.values())).all()
    check_robustness(p, materials, labels, joints)

    with np.load(ROOT / "work" / "mmd" / "reference" / (path.stem + ".npz")) as ref:
        artist = dict(zip(ref["names"], ref["bones"]))
    errors = {}
    keymap = {"shoulder": "腕", "elbow": "ひじ", "wrist": "手首",
              "hip": "足", "knee": "ひざ", "ankle": "足首"}
    for key, bone in keymap.items():
        errors[key] = [np.linalg.norm(joints[key + side] - artist[lr + bone]) * 1000.
                       for side, lr in ((".L", "左"), (".R", "右"))]
    err = np.array(list(errors.values()))
    print(path.name, "12 limb joints mm (L/R)", {k: np.round(d, 1).tolist()
                                                 for k, d in errors.items()})
    print("mean %.2f, max %.2f, normalized %.3f%% of mesh height" %
          (err.mean(), err.max(), err.mean() / (10. * np.ptp(p[:, 2]))))
    print("Additional guides mm", {k: round(float(np.linalg.norm(joints[k] - artist[b])) * 1000., 1)
                                  for k, b in (("head", "頭"), ("neck", "首"),
                                               ("chest", "上半身2"), ("pelvis", "下半身"))})
    return err


if __name__ == "__main__":
    paths = sorted((ROOT / "MMD实测" / "GLB").glob("*.glb"))
    assert paths, "Generate local GLB evaluation fixtures first"
    results = np.stack([evaluate(p) for p in paths])
    assert results.max() < 45. and results.mean() < 20.
