"""py -3 -B tests/mmd_ablation.py. Compares landmarks, not a generated rig."""
from pathlib import Path
from runpy import run_path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
read_geometry = run_path(str(ROOT / "tests" / "costume_landmarks.py"))["read_geometry"]
detect = run_path(str(ROOT / "character_fit" / "landmarks.py"))["detect"]
costume = run_path(str(ROOT / "character_fit" / "costume_landmarks.py"))
detect_costume = costume["detect_costume"]
category = costume["_material"]
infer = run_path(str(ROOT / "character_fit" / "costume_infer.py"))["infer_materials"]
KEYS = {"shoulder": "腕", "elbow": "ひじ", "wrist": "手首",
        "hip": "足", "knee": "ひざ", "ankle": "足首"}


def predict(points, materials, labels):
    # Reproduce the name-based detector without the new geometry fallback.
    kinds = {category(name) for name in materials}
    supported = (len(materials) >= 3 and "face" in kinds and bool(kinds & {"body", "skin"})
                 and bool(kinds & {"extra", "shoe", "leg", "sleeve", "coat", "pants"}))
    result = {"supports_costume": supported, "detector": "geometry"}
    if supported:
        try:
            p = detect_costume(points, materials, labels)
        except ValueError as exc:
            result["costume_error"] = str(exc)
        else:
            result["detector"] = "costume"
            return result, p
    try:
        return result, detect(points)
    except ValueError as exc:
        result.update(status="rejected", reason=str(exc), n=0, mean_mm=None, max_mm=None)
        return result, None


def infer_groups(points, slots):
    rng = np.random.default_rng(59031)
    trials = []
    for scale in (1., .023, 12.5):
        order = rng.permutation(len(points))
        labels = rng.permutation(slots.max() + 1)[slots[order]]
        offset = rng.uniform(-1., 1., 3)
        p = points[order] * scale + offset
        names = infer(p, labels)
        out = detect_costume(p, names, labels)
        trials.append({k: (v - offset) / scale for k, v in out.items()})
    for trial in trials[1:]:
        for key, value in trials[0].items():
            np.testing.assert_allclose(value, trial[key], atol=.001)
    return {"supports_costume": True, "detector": "group_geometry"}, trials[0]


def evaluate(path):
    points, materials, labels = read_geometry(path)
    # All geometry and per-vertex slot IDs remain identical between trials.
    variants = {"original": materials,
                "anonymous": [f"Material.{i:03d}" for i in range(len(materials))]}
    trials = {key: predict(points, names, labels) for key, names in variants.items()}
    trials["anonymous_recovered"] = infer_groups(points, labels)
    with np.load(ROOT / "work" / "mmd" / "reference" / (path.stem + ".npz")) as ref:
        artist = dict(zip(ref["names"], ref["bones"]))
    for status, joints in trials.values():
        if joints is None:
            continue
        errors = {key + side: float(np.linalg.norm(joints[key + side] - artist[lr + bone]) * 1000.)
                  for key, bone in KEYS.items() for side, lr in ((".L", "左"), (".R", "右"))}
        assert len(errors) == 12 and np.isfinite(list(errors.values())).all()
        status.update(status="predicted", n=len(errors), mean_mm=float(np.mean(list(errors.values()))),
                      max_mm=max(errors.values()), worst_joint=max(errors, key=errors.get),
                      errors_mm=errors)
    return {key: result for key, (result, _) in trials.items()}


if __name__ == "__main__":
    paths = sorted((ROOT / "MMD实测" / "GLB").glob("*.glb"))
    assert paths, "Run tools/pmx_fixture.py first."
    report = {"metric": "Euclidean landmark errors in mm vs artist bone starts, before Rigify",
              "joint_count": 12, "missing": "Rejected input is not assigned a numerical error",
              "cases": {path.name: evaluate(path) for path in paths}}
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (ROOT / "work" / "mmd" / "ablation.json").write_text(text + "\n", encoding="utf-8")
    print(text)
