"""Measure the two-way distance between captured right-knee surfaces.

Run with py -3 -B -X utf8 tests/knee_surface.py. No DCC or 2D measurement
report is needed. The inputs are the 49-frame Blender captures and Max V5
probe files. Only the 13 directly matched poses enter the distance statistics.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np

from knee_compare_max import DEGREES, LAB, SOCK, WORK, flexion, from_probe, side, unit

OUT = WORK / "metric-review" / "surface.json"
TAGS = ("before", "candidate", "keep")
RADIUS = .45
MATCH_TOLERANCE = .01


def quadrature():
    """Three symmetric barycentric samples in each of four equal-area children."""
    vertices = np.eye(3)
    mids = (1. - vertices) / 2.
    children = [np.vstack((vertices[i], np.delete(mids, i, axis=0))) for i in range(3)]
    children.append(mids)
    rule = vertices / 2. + 1. / 6.
    return np.vstack([rule @ triangle for triangle in children])


RULE = quadrature()


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def segment_sq(v, edge):
    t = np.clip(dot(v, edge) / np.maximum(1e-30, dot(edge, edge)), 0., 1.)
    residual = v - t[..., None] * edge
    return dot(residual, residual)


def point_triangle_dist(points, triangles):
    """Minimum unsigned distance to any target triangle, including its edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac, bc = b - a, c - a, c - b
    normal = np.cross(ab, ac)
    n2 = np.maximum(1e-24, dot(normal, normal))
    g1, g2 = np.cross(ac, normal), np.cross(normal, ab)
    result = np.empty(len(points))
    # Bound temporary arrays while checking every target triangle.
    for begin in range(0, len(points), 256):
        chunk = slice(begin, begin + 256)
        v = points[chunk, None] - a
        p, q = dot(v, g1), dot(v, g2)
        interior = (p >= 0.) & (q >= 0.) & (p + q <= n2) & (n2 > 1e-24)
        plane_sq = dot(normal, v)**2 / n2
        edge_sq = np.minimum(np.minimum(segment_sq(v, ab), segment_sq(v, ac)),
                             segment_sq(v - ab, bc))
        result[chunk] = np.sqrt(np.min(np.where(interior, plane_sq, edge_sq), axis=1))
    return result


def local_frame(rest, tri, initial, xyz, pose, mm):
    """Align hinge, bend bisector, shin-facing tangent and lateral axis."""
    thigh, calf = unit(pose[0] - pose[1]), unit(pose[2] - pose[1])
    axes = np.array([unit(thigh + calf), unit(calf - thigh), unit(np.cross(calf, thigh))])
    if axes[2, 0] <= 0 or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6):
        raise ValueError("Unexpected knee orientation")
    length = np.linalg.norm(initial[2] - initial[1])
    if length < 1e-9 or tri.min() < 0 or tri.max() >= len(rest):
        raise ValueError("Invalid shin length or vertex index")
    centroids = (rest[tri].mean(axis=1) - initial[1]) / length
    active = np.linalg.norm(centroids, axis=1) <= RADIUS
    return active, (xyz[tri] - pose[1]) @ axes.T * (mm / length)


def directed(source, target):
    active, posed = source
    chosen = posed[active]
    a, b, c = chosen.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.
    if not len(areas) or np.any(areas <= 0.):
        raise ValueError("Missing or collapsed source triangles in sampled region")
    points = (RULE @ chosen).reshape(-1, 3)
    distances = point_triangle_dist(points, target[1])
    weights = np.repeat(areas / (areas.sum() * len(RULE)), len(RULE))
    return distances, weights


def statistics(distances, weights):
    """A weighted empirical percentile, without averaging per-pose percentiles."""
    if not np.isfinite(distances).all() or not np.isclose(weights.sum(), 1.):
        raise ValueError("Invalid distances or area weights")
    order = np.argsort(distances)
    i = np.searchsorted(np.cumsum(weights[order]), .95)
    return dict(samples=len(distances), mean_mm=float(distances @ weights),
                p95_mm=float(distances[order[i]]), min_mm=float(distances.min()),
                max_mm=float(distances.max()))


def check_algorithm():
    if (RULE.shape != (12, 3) or len(np.unique(RULE, axis=0)) != 12
            or np.min(RULE) <= 0. or not np.allclose(RULE.sum(axis=1), 1.)
            or not np.allclose(RULE.mean(axis=0), 1. / 3.)):
        raise AssertionError("Invalid area quadrature")
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    points = np.array([[.3, .2, 0.], [.4, .2, 4.], [1., 1., 0.], [1., 0., 0.], [5., 0., 0.]])
    for refs in (tri, tri[:, ::-1], np.concatenate((tri, tri*0.))):
        expected = [0., 4., np.sqrt(.5), 0., 4.]
        if not np.allclose(point_triangle_dist(points, refs), expected):
            raise AssertionError("Point, edge or face projection failed")
    surface = np.concatenate((tri, tri * .5))
    active = np.array([True, True])
    d, w = directed((active, surface), (active, surface + [0., 0., .5]))
    if not np.allclose(d, .5) or not np.allclose(w.reshape(2, -1).sum(axis=1), [.8, .2]):
        raise AssertionError("Area weighting or parallel-plane distance failed")


def reference_poses():
    source = side.Source(LAB / "v5deep" / "桑多涅")
    log = (source.folder / "probe.log").read_text(encoding="utf-8-sig").splitlines()
    if log[-2:] != ["failures=0", "COMPLETE"]:
        raise ValueError("The Max probe run is incomplete")
    reference = {}
    for deg in DEGREES:
        _, rest, xyz, added = source.shot("R", deg)
        _, _, pose, _ = side.core.probe.state(source.folder / f"R_knee_{deg}.joint")
        j0, j1 = from_probe(rest), from_probe(pose)
        actual = flexion(j1)
        if abs(actual - added - flexion(j0)) > MATCH_TOLERANCE:
            raise ValueError(f"Max joint angle disagrees with recorded rotation at +{deg}")
        mm = float(10. * np.linalg.norm(j0[2] - j0[1]))
        tri = source.faces[source.local_faces("R", deg, rest, SOCK, coverage=.70), :3]
        reference[deg] = (actual, mm, local_frame(source.rest, tri, j0, xyz, j1, mm))
    return reference


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(tag, reference):
    path = WORK / "knee" / f"{tag}.npz"
    digest = file_hash(path)
    with np.load(path, allow_pickle=False) as capture:
        labels, joints = capture["angles"], capture["joints"]
        initial, rest = capture["rest_joints"], capture["rest"]
        vertices, triangles = capture["vertices"], capture["pose_tri"]
    angles = np.asarray([flexion(j) for j in joints])
    if (len(labels) != 49 or len(vertices) != len(labels) or len(triangles) != len(labels)
            or not (np.diff(labels) > 0.).all() or not np.allclose(labels, angles, rtol=0., atol=.05)
            or not np.isfinite(vertices).all() or not np.isfinite(rest).all()):
        raise ValueError(f"Invalid capture or angle sequence for {tag}")
    rows, distances, weights = [], [], []
    for deg, (actual, mm, ref) in reference.items():
        matches = np.flatnonzero(np.abs(angles - actual) <= MATCH_TOLERANCE)
        if len(matches) != 1:
            raise ValueError(f"{tag} needs one exact pose match for Max +{deg}")
        i = int(matches[0])
        tested = local_frame(rest, triangles[i], initial, vertices[i], joints[i], mm)
        da, wa = directed(ref, tested)
        db, wb = directed(tested, ref)
        d, w = np.r_[da, db], np.r_[wa, wb] / 2.
        row = dict(max_rotation_deg=deg, max_flex_deg=actual, blender_flex_deg=float(angles[i]),
                   blender_frame_index=i, max_shin_mm=mm,
                   max_to_blender=statistics(da, wa), blender_to_max=statistics(db, wb),
                   **statistics(d, w))
        rows.append(row)
        distances.append(d)
        weights.append(w / len(reference))
        print(f"{tag:9} +{deg}  {actual:.5f} deg  mean {row['mean_mm']:.4f} mm"
              f"  max {row['max_mm']:.4f} mm", flush=True)
    summary = statistics(np.concatenate(distances), np.concatenate(weights))
    worst = max(rows, key=lambda row: row["max_mm"])
    summary.update(max_rotation_at_peak_deg=worst["max_rotation_deg"],
                   actual_flex_at_peak_deg=worst["max_flex_deg"],
                   peak_direction=max(("max_to_blender", "blender_to_max"),
                                      key=lambda name: worst[name]["max_mm"]),
                   min_pose_mean_mm=min(row["mean_mm"] for row in rows),
                   max_pose_mean_mm=max(row["mean_mm"] for row in rows),
                   max_angle_error_deg=max(abs(row["max_flex_deg"] - row["blender_flex_deg"])
                                           for row in rows))
    if digest != file_hash(path) or not np.isclose(summary["mean_mm"], np.mean([r["mean_mm"] for r in rows])):
        raise RuntimeError(f"Capture changed or inconsistent weighting for {tag}")
    return dict(sha256=digest, frames=len(labels), matched_poses=len(rows),
                rest_flex_deg=flexion(initial), summary=summary, rows=rows), labels


def main():
    check_algorithm()
    reference = reference_poses()
    results, labels = {}, None
    for tag in TAGS:
        results[tag], current = measure(tag, reference)
        if labels is not None and not np.array_equal(labels, current):
            raise ValueError("All three captures must use the same FK poses")
        labels = current
    report = dict(
        model="桑多涅", side="R", material="袜+", max_material_id=SOCK,
        reference="mmd2max v5deep / contact5-export", units="Max-equivalent millimeters",
        sampling=dict(
            blender_fk_labels_deg=labels.tolist(), max_added_rotations_deg=list(reference),
            matched_flexion_deg=[v[0] for v in reference.values()],
            match_tolerance_deg=MATCH_TOLERANCE, samples_per_triangle=len(RULE),
            source_centroid_radius_in_rest_shin_lengths=RADIUS,
            target="All captured triangles of the same sock patch, including the outer margin.",
            quadrature="Four equal-area subtriangles, three symmetric interior points each.",
            frame="Hip-knee-ankle plane centered at the hinge, scaled by each rest shin length.",
            weighting="Posed triangle area within each direction. Equal directions and equal poses.",
            p95="Weighted empirical percentile pooled over samples, including all matched poses in summaries.",
            limitation="Sampled extrema, not continuous extrema. Nearest triangles may lie on the opposite"
                       " wall of a fold. The distances do not establish correspondence or collision status."),
        results=results)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    if json.loads(OUT.read_text(encoding="utf8")) != report:
        raise RuntimeError("JSON readback failed")
    for tag, result in results.items():
        print(tag, result["summary"])
    print(OUT)


if __name__ == "__main__":
    main()
