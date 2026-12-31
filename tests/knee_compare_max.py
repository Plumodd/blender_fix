"""Compare the measured right knee to mmd2max v5deep without running either DCC.

    py -3 -B tests/knee_compare_max.py --tag before

The Max filenames denote *additional* rotation, whereas knee_sample.py measures
the final flexion of the hip/knee/ankle chain. Only actual matching captures are
compared. No interpolation or geometric smoothing is applied to either mesh.
Distances are reported in equivalent mm at the Max tibia length.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parent / "mmd2max" / "outputs" / "knee-lab"
WORK = ROOT / "work" / "mmd"
OUT = WORK / "maxeval"
sys.dont_write_bytecode = True
sys.path.insert(0, str(LAB / "viewer"))
import render_side as side  # noqa: E402

DEGREES = (90, 100, 105, 110, 115, 118, 120, 122, 125, 128, 130, 134, 138)
SOCK = 29  # Max 1-based material ID of 桑多涅's 袜+ layer.
PATELLA = np.linspace(-.09, .09, 37)  # signed bend tangent, hip to ankle
GAPS = np.linspace(.10, .20, 11)       # distance into the posterior crease
CALF = np.linspace(.14, .52, 39)       # along the shin, knee to ankle


def unit(v):
    size = np.linalg.norm(v)
    if size < 1e-9:
        raise ValueError("Degenerate knee joint frame")
    return v / size


def flexion(joints):
    hip, knee, ankle = joints
    dot = unit(knee - hip) @ unit(ankle - knee)
    return float(np.degrees(np.arccos(np.clip(dot, -1., 1.))))


def from_probe(state):
    return np.array([state[k] for k in ("proximal", "hinge", "distal")], dtype=float)


def scan(pos, tri, samples, gap=False):
    """Intersect projected triangle edges with scanlines x = sample.

    With gap=True, merge all occupied intervals before measuring background.
    Otherwise take the exterior of the union, independent of wire density.
    All input coordinates here are in units of one rest shin length.
    """
    xy = pos[tri]
    x, y = xy[:, :, 0], xy[:, :, 1]
    xx, yy = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    results = []
    for at in samples:
        cross = (x > at) != (xx > at)
        if not np.any(cross):
            raise ValueError(f"Projected material missing at section {at:.4f}")
        t = np.divide(at - x, xx - x, out=np.zeros_like(x), where=cross)
        hit = y + t * (yy - y)
        if not gap:
            values = hit[cross]
            results.append((values.min(), values.max()))
            continue
        valid = cross.sum(axis=1) == 2
        lo = np.where(cross, hit, np.inf).min(axis=1)[valid]
        hi = np.where(cross, hit, -np.inf).max(axis=1)[valid]
        if not len(lo) or lo.min() > 0 or hi.max() < 0:
            raise ValueError(f"Only one leg surface at section {at:.4f}")
        order = np.argsort(lo)
        lo, hi = lo[order], np.maximum.accumulate(hi[order])
        widths = lo[1:] - hi[:-1]
        mid = (lo[1:] + hi[:-1]) * .5
        results.append(max(0., widths[np.abs(mid) < .20].max(initial=0.)))
    return np.asarray(results)


def profiles(rest, tri, initial, points, joints, mm, *, measure_gap=True):
    """Measure the same orthographic view relative to each posed joint plane."""
    ids, local = np.unique(tri, return_inverse=True)
    tri = local.reshape(-1, 3)
    length = np.linalg.norm(initial[2] - initial[1])
    q = (points[ids] - joints[1]) / length
    thigh = unit(joints[0] - joints[1])
    shin = unit(joints[2] - joints[1])
    inside = unit(thigh + shin)
    tangent = unit(shin - thigh)
    # The camera normal is parallel to cross(shin, thigh). Center on the
    # actual hinge and point X into the knee cavity, Y toward the shin.
    xy = q @ np.array([inside, tangent]).T
    outer = -scan(xy[:, ::-1], tri, PATELLA)[:, 0]
    measured = {"patella": outer * mm}
    if measure_gap:
        gaps = scan(xy, tri, GAPS, gap=True)
        # Cross-check the three historical apertures with the Max viewer itself.
        joints2 = (joints[[0, 2]] - joints[1]) @ np.array([inside, tangent]).T
        original = side.projected_gap((xy * (mm / 10), tri), joints2, mm / 10)
        for i, pct in enumerate((10, 15, 20)):
            reference = original[f"open_{pct}pct_mm"]
            if reference == "" or abs(reference - mm * gaps[i * 5]) > .0011:
                raise ValueError(f"Gap scan differs from Max viewer at {pct}%")
        measured["gap"] = gaps * mm

    # Isolate the anatomical shin on the *rest* sock. A whole-leg silhouette
    # can trace the opposite thigh when the knee is deeply folded.
    shaft = unit(initial[2] - initial[1])
    rest_t = (rest[ids] - initial[1]) @ shaft / length
    lower = tri[rest_t[tri].mean(axis=1) > .025]
    posterior = unit(thigh - shin * (shin @ thigh))
    calf = scan(q @ np.array([shin, posterior]).T, lower, CALF)
    measured.update(calf=calf[:, 1] * mm, shin=-calf[:, 0] * mm,
                    thickness=np.diff(calf, axis=1)[:, 0] * mm)
    return measured


def describe(prof, scale):
    patella = prof["patella"]
    # Tangent change at the most pronounced corner over a .05L window.
    slope = np.degrees(np.arctan((patella[5:] - patella[:-5]) / (.025 * scale)))
    calf = prof["calf"]
    peak = np.argmax(calf)
    calf_slope = np.degrees(np.arctan((calf[3:] - calf[:-3]) / (.03 * scale)))
    turns = np.abs(calf_slope[3:] - calf_slope[:-3])
    return {
        "patella_center_mm": patella[18],
        "patella_dome_mm": patella[18] - (patella[6] + patella[30]) / 2,
        "patella_max_turn_deg": np.abs(slope[5:] - slope[:-5]).max(),
        "gap10_mm": prof["gap"][0], "gap15_mm": prof["gap"][5],
        "gap20_mm": prof["gap"][10],
        "calf_peak_mm": calf[peak], "calf_peak_pct": CALF[peak] * 100,
        "calf_bulge_mm": (calf - np.linspace(calf[0], calf[-1], len(calf))).max(),
        "calf_max_turn_deg": turns.max(), "calf_turn_pct": CALF[3 + np.argmax(turns)] * 100,
    }


def compare(tag):
    if not re.fullmatch(r"[\w.-]+", tag):
        raise ValueError("Use a single sample tag")
    source = side.Source(LAB / "v5deep" / "桑多涅")
    with np.load(WORK / "knee" / f"{tag}.npz", allow_pickle=False) as capture:
        rest, tri, initial = (capture[k] for k in ("rest", "tri", "rest_joints"))
        vertices, joints = (capture[k] for k in ("vertices", "joints"))
        poses = capture.get("pose_tri")
        angles = np.asarray([flexion(p) for p in joints])
        if not np.allclose(capture["angles"], angles, atol=.15):
            raise ValueError("Blender capture does not match its actual joint angles")
    records, curves, skipped, baseline = [], {}, [], {}
    for angle in DEGREES:
        stem = source.folder / f"R_knee_{angle}"
        if not stem.with_suffix(".bin").exists() or not stem.with_suffix(".joint").exists():
            skipped.append(f"Max {angle} missing")
            continue
        _, r, posed, _ = source.shot("R", angle)
        _, _, state, _ = side.core.probe.state(stem.with_suffix(".joint"))
        j0, j1 = from_probe(r), from_probe(state)
        actual = flexion(j1)
        i = int(np.argmin(abs(angles - actual)))
        if abs(angles[i] - actual) > .05:
            skipped.append(f"Missing Blender capture at actual {actual:.4f} deg")
            continue
        mm = np.linalg.norm(j0[2] - j0[1]) * 10.
        subset = source.local_faces("R", angle, r, SOCK, coverage=.70)
        ref_tri = source.faces[subset, :3]
        # Each application fitted its knee pivot independently. An existing
        # offset at rest must not be attributed entirely to the bend solver.
        if not records and min(flexion(initial), flexion(j0)) > .1:
            reference_rest = profiles(source.rest, ref_tri, j0, source.rest, j0, mm,
                                      measure_gap=False)
            tested_rest = profiles(rest, tri, initial, rest, initial, mm, measure_gap=False)
            baseline = {k: tested_rest[k] - reference_rest[k] for k in tested_rest}
        src = profiles(source.rest, ref_tri, j0, posed, j1, mm)
        dst = profiles(rest, poses[i] if poses is not None else tri,
                       initial, vertices[i], joints[i], mm)
        row = dict(max_rotation_deg=angle, max_flex_deg=actual, blender_flex_deg=angles[i],
                   max_shin_mm=mm, blender_shin_mm=1000 * np.linalg.norm(initial[2] - initial[1]),
                   max_faces=len(ref_tri), blender_faces=len(tri))
        for key in src:
            diff = dst[key] - src[key]
            row[f"{key}_mae_mm"] = np.mean(np.abs(diff))
            row[f"{key}_bias_mm"] = np.mean(diff)
            row[f"{key}_p95_mm"] = np.percentile(np.abs(diff), 95)
            row[f"{key}_shape_mae_mm"] = np.mean(np.abs(diff - diff.mean()))
            if key in baseline:
                row[f"{key}_motion_mae_mm"] = np.mean(np.abs(diff - baseline[key]))
        for name, prof in (("max", src), ("blender", dst)):
            row.update({f"{name}_{key}": value for key, value in describe(prof, mm).items()})
        records.append({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})
        curves[angle] = {name: {k: v.round(6).tolist() for k, v in prof.items()}
                         for name, prof in (("max", src), ("blender", dst))}
    if skipped or len(records) != len(DEGREES):
        raise RuntimeError("No matched joint angles. " + ", ".join(skipped))
    summary = {k: round(float(np.mean([row[k] for row in records])), 5)
               for k in records[0] if k.endswith(("_mae_mm", "_bias_mm"))}
    report = dict(tag=tag, skipped=skipped, mean=summary, rows=records,
                  rest_bias_mm={k: round(float(v.mean()), 6) for k, v in baseline.items()},
                  stations=dict(patella=PATELLA.tolist(), gap=GAPS.tolist(), calf=CALF.tolist()),
                  profiles_mm=curves,
                  notes=["Max-equivalent millimeters, scaled by each rest shin length.",
                         "Orthographic posed hip-knee-ankle plane, right sock only.",
                         "Gap is visible background, not clearance or a collision test.",
                         "Positive bias means more prominent contour or larger opening in Blender.",
                         "Motion MAE subtracts the rest-profile difference at each station first.",
                         "Patella tangent stations run from thigh to shin. Calf uses the posterior edge."])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding="utf8")
    with (OUT / f"{tag}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    data = compare(ap.parse_args().tag)
    print("Max-rotation actual | patella/gap/calf MAE mm | opening 10/15/20% Max -> Blender mm")
    for row in data["rows"]:
        print(f"{row['max_rotation_deg']:3d} {row['max_flex_deg']:8.4f} |",
              *(f"{row[key + '_mae_mm']:6.3f}" for key in ("patella", "gap", "calf")), "|",
              " -> ".join("/".join(f"{row[f'{name}_gap{p}_mm']:.3f}" for p in (10, 15, 20))
                          for name in ("max", "blender")))
    print("Averages", data["mean"])
    for warning in data["skipped"]:
        print("SKIP", warning)
    print(OUT / (data["tag"] + ".csv"))
