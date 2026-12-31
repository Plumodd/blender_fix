"""Audit evaluated right-knee captures without Blender or image processing.

Run py -3 -B tests/knee_motion.py [before keep candidate]. All three are
included by default. Statistics are computed on each mesh's own topology.
The input contains discrete poses only, so a step is per 5 degrees of flexion,
not per unit of time. Only the sampled sock surface can be tested here.
Every available pose is checked for crossings, including the 13 Max targets.
Legacy captures without pose_tri are explicitly labelled as fixed splits.
"""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


WORK = Path(__file__).resolve().parents[1] / "work" / "mmd"
OUT = WORK / "motion"
GRID = np.arange(0, 151, 5)
MAX_ADDED = np.array([90, 100, 105, 110, 115, 118, 120, 122, 125, 128, 130, 134, 138])
MAX_TARGETS = MAX_ADDED + 2.5614
CAPTURE_ANGLES = np.sort(np.concatenate((GRID, [118, 122, 128, 134, 138], MAX_TARGETS)))


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    n = norm(v)
    if np.any(n <= 1.e-15):
        raise ValueError("Degenerate axis or face")
    return v / n[..., None]


def joint_frames(joints):
    hip, knee, ankle = joints.transpose(1, 0, 2)
    thigh, shin = unit(knee - hip), unit(ankle - knee)
    axis = np.cross(thigh, shin)
    angle = np.degrees(np.arctan2(norm(axis), (thigh * shin).sum(axis=1)))
    # At extension the cross product is ill-conditioned. Use the hinge
    # direction observed near 90 degrees, projected off the thigh axis.
    axis[angle < .5] = axis[norm(axis).argmax()]

    def frame(down):
        back = unit(np.cross(axis, down))
        return np.stack((np.cross(back, -down), back, -down), axis=2)

    return angle, frame(unit(thigh + shin)), frame(thigh), frame(shin)


def rigid_fit(p):
    """Fit one proper rigid motion to all sampled vertices of each step."""
    q = p - p.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(q[:-1].transpose(0, 2, 1) @ q[1:])
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rot = u @ vt
    return rot, norm(q[:-1] @ rot - q[1:])


def adjacency(rest, tri):
    # Reconnect the two lips of UV seams for dihedrals only. Do not weld
    # positions for the edge, displacement, area or intersection statistics.
    _, weld = np.unique(np.rint(rest * 1.e6), axis=0, return_inverse=True)
    raw = np.stack((tri, np.roll(tri, -1, axis=1)), axis=2).reshape(-1, 2)
    _, inv, count = np.unique(np.sort(weld.ravel()[raw], axis=1), axis=0,
                              return_inverse=True, return_counts=True)
    if count.max() > 2:
        raise ValueError("Non-manifold edge after joining UV seams")
    end = np.cumsum(count)[count == 2]
    pairs = np.argsort(inv.ravel(), kind="stable")[end[:, None] + [-2, -1]]
    return pairs // 3, raw[pairs[:, 0]]


def quad_pairs(tri, edges, pairs, shared):
    # Each internal diagonal joins two triangles of a single original quad.
    # A UV seam is a real boundary on each side before welding.
    wire = set(map(tuple, np.sort(edges, axis=1)))
    internal = np.array([tuple(sorted(e)) not in wire for e in shared])
    diagonals = shared[internal]
    faces = pairs[internal]
    if len(np.unique(faces)) != faces.size:
        raise ValueError("Triangulation contains a polygon larger than a quad")
    opposite = tri[faces].sum(axis=2) - diagonals.sum(axis=1, keepdims=True)
    quads = np.column_stack((diagonals[:, 0], opposite[:, 1],
                             diagonals[:, 1], opposite[:, 0]))
    return internal, quads


def topology(rest, edges, meshes):
    """Match polygons and boundary sectors across evaluated diagonal flips.

    Each rest triangle in a quad touches two directed perimeter edges. Match
    the current triangle owning each of these edges, even when they now lie
    in different triangles. This covers all four sectors of either split.
    """
    wire = set(map(tuple, np.sort(edges, axis=1)))
    cache, frames = {}, []
    for tri in meshes:
        key = tri.tobytes()
        if key not in cache:
            pairs, shared = adjacency(rest, tri)
            internal, quads = quad_pairs(tri, edges, pairs, shared)
            order = np.lexsort(np.sort(quads, axis=1).T[::-1])
            quads = quads[order]
            boundary = {}
            for i, (a, b, c) in enumerate(tri):
                for edge in ((a, b), (b, c), (c, a)):
                    if tuple(sorted(edge)) in wire:
                        if edge in boundary:
                            raise ValueError("Repeated directed polygon edge")
                        boundary[edge] = i
            if not cache:
                corners = [[] for _ in tri]
                for edge, owner in boundary.items():
                    corners[owner].append(edge)
                if any(len(row) < 2 for row in corners):
                    raise ValueError("Expected only triangles and quads")
                reference = boundary.keys()
                polygon_ids = np.sort(quads, axis=1)
            if boundary.keys() != reference or not np.array_equal(np.sort(quads, axis=1), polygon_ids):
                raise ValueError("Polygon patch changed between poses")
            sectors = np.array([[boundary[e] for e in row[:2]] for row in corners])
            cache[key] = (pairs[~internal], shared[~internal], pairs[internal][order],
                          quads, sectors)
        frames.append(cache[key])
    return tuple(np.stack(items) for items in zip(*frames))


def area_vector(faces):
    return np.cross(faces[..., 1, :] - faces[..., 0, :], faces[..., 2, :] - faces[..., 0, :])


def degrees(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1., 1.)))


def intersections(triangles, normals, eps=1.e-8):
    """Strict noncoplanar triangle crossings. Exclude tangency and edge contact.

    Both faces must straddle the other's plane. The two intervals cut from
    their common line must overlap by more than eps metres. No topological
    filter is required, including for encounters near a shared vertex.
    """
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    box = np.ones((len(lo), len(lo)), dtype=bool)
    for k in range(3):
        box &= lo[:, None, k] <= hi[None, :, k] + eps
    i, j = np.where(np.triu(box & box.T, 1))
    a, b = triangles[i], triangles[j]
    da = np.einsum("ijk,ik->ij", a - b[:, :1], normals[j])
    db = np.einsum("ijk,ik->ij", b - a[:, :1], normals[i])
    ok = ((da.min(axis=1) < -eps) & (da.max(axis=1) > eps) &
          (db.min(axis=1) < -eps) & (db.max(axis=1) > eps))
    i, j = i[ok], j[ok]
    line = unit(np.cross(normals[i], normals[j]))

    def interval(points, d):
        t = np.einsum("ijk,ik->ij", points, line)
        other = np.roll(d, -1, axis=1)
        hit = (d < 0) != (other < 0)
        shift = np.divide(d * (np.roll(t, -1, axis=1) - t), d - other,
                          where=hit, out=np.zeros_like(t))
        return (np.where(hit, t + shift, np.inf).min(axis=1),
                np.where(hit, t + shift, -np.inf).max(axis=1))

    a0, a1 = interval(triangles[i], da[ok])
    b0, b1 = interval(triangles[j], db[ok])
    overlap = np.minimum(a1, b1) - np.maximum(a0, b0)
    keep = overlap > eps
    return np.column_stack((i[keep], j[keep])), overlap[keep] * 1000.


def analyze(tag):
    if not re.fullmatch(r"[\w.-]+", tag):
        raise ValueError("Use a capture name, without directory or extension")
    path = WORK / "knee" / f"{tag}.npz"
    stamp = path.stat().st_mtime_ns
    with np.load(path, allow_pickle=False) as z:
        ids, inv = np.unique(z["tri"], return_inverse=True)
        tri = inv.reshape(-1, 3)
        edges = np.searchsorted(ids, z["edges"])
        if edges.max() >= len(ids) or not np.array_equal(ids[edges], z["edges"]):
            raise ValueError("Edge outside the captured patch")
        rest, pose = z["rest"][ids], z["vertices"][:, ids]
        joints = np.concatenate((z["rest_joints"][None], z["joints"]))
        angles = z["angles"]
        evaluated = "pose_tri" in z
        if evaluated:
            captured = z["pose_tri"]
            posed_tri = np.searchsorted(ids, captured)
            if (posed_tri.shape != (len(angles), *tri.shape) or posed_tri.max() >= len(ids)
                    or not np.array_equal(ids[posed_tri], captured)):
                raise ValueError("Invalid pose_tri dimensions or vertex IDs")
        else:
            posed_tri = np.broadcast_to(tri, (len(angles), *tri.shape))
    if stamp != path.stat().st_mtime_ns:
        raise ValueError("Capture changed during read, rerun once it is complete")
    actual, middle, thigh, shin = joint_frames(joints)
    if (not np.isfinite(pose).all() or not np.isfinite(rest).all()
            or not np.allclose(actual[1:], angles, atol=.15)
            or not np.all(np.diff(angles) > 0) or not np.isin(GRID, angles).all()):
        raise ValueError("Invalid capture, angle order or missing 5-degree sample")
    grid = np.searchsorted(angles, GRID)
    points = np.concatenate((rest[None], pose))
    centered = points - joints[:, 1, None]
    xyz = centered @ middle * 1000.
    local = np.where(xyz[0, :, 2][None, :, None] >= 0,
                     centered @ thigh, centered @ shin)
    rot, residual = rigid_fit(pose[grid])
    segment = local[1:][grid] * 1000.
    lengths = norm(points[:, edges[:, 0]] - points[:, edges[:, 1]]) * 1000.
    if lengths.min() <= 0:
        raise ValueError("Collapsed edge")
    selected = lengths[1:][grid]
    change = (selected[1:] / selected[:-1] - 1.) * 100.

    meshes = np.concatenate((tri[None], posed_tri))
    wire_pairs, shared, quad_faces, quads, sectors = topology(rest, edges, meshes)
    frame = np.arange(len(points))[:, None, None]
    faces = points[frame, meshes]
    surface = area_vector(faces)
    normals = unit(surface)
    area = norm(surface) * 5.e5  # mm squared
    # Compare a sampled triangle with the very same vertices at rest. For
    # full quads compare the sum on the actual split of each configuration.
    reference_area = norm(area_vector(rest[posed_tri])) * 5.e5
    if reference_area.min() <= 0:
        raise ValueError("Degenerate rest triangle under sampled split")
    area_ratio = area[1:] / reference_area
    quad_area = area[frame, quad_faces].sum(axis=2)
    quad_ratio = quad_area[1:] / quad_area[0]
    split = np.sort(quads[:, :, [0, 2]], axis=2)
    flips = np.any(split[1:] != split[0], axis=2)
    grid_flips = np.any(np.diff(split[grid + 1], axis=0) != 0, axis=2)

    def dihedrals(pairs):
        n = normals[frame, pairs][1:]
        return degrees(n[:, :, 0], n[:, :, 1])

    folded, diagonal = dihedrals(wire_pairs), dihedrals(quad_faces)
    ng = normals[frame, sectors][grid + 1]
    sector_turn = degrees(ng[:-1] @ rot[:, None], ng[1:])
    turn = sector_turn.max(axis=2)
    crossings = []
    for mesh, q, n in zip(meshes, faces, normals):
        hit, mm = intersections(q, n)
        crossings.append([dict(triangles=ids[mesh[hit[k]]].tolist(), line_mm=float(mm[k]))
                          for k in np.argsort(-mm)])

    def site(vertices, indices):
        coords = xyz[:, vertices].mean(axis=1)
        return dict(ids=ids[vertices].tolist(),
                    region="posterior" if coords[0, 1] >= 0 else "anterior",
                    rest_mm=coords[0].tolist(), posed_mm=coords[indices].tolist())

    def extreme(values, elements, mode="max", step=False):
        k = np.argmin(values) if mode == "min" else np.argmax(values)
        i, j = np.unravel_index(k, values.shape)
        frames = grid[i:i + 2] if step else np.array([i])
        vertices = elements[i, j] if elements.ndim == 3 else elements[j]
        row = dict(value=float(values[i, j]), degrees=angles[frames].tolist(),
                   **site(vertices, frames + 1))
        if elements is edges:
            row["lengths_mm"] = lengths[frames + 1, j].tolist()
            row["rest_length_mm"] = float(lengths[0, j])
        if values is turn:
            sector = sector_turn[i, j].argmax()
            owners = sectors[frames + 1, j, sector]
            row["sampled_triangles"] = ids[posed_tri[frames, owners]].tolist()
        return row

    # The same rest material points remain in each region as the knee folds.
    # Use edge midpoint or face centroid to assign elements spanning the split.
    measures = {
        "edge_abs_pct": (np.abs(change), edges),
        "edge_abs_mm": (np.abs(np.diff(selected, axis=0)), edges),
        "edge_extension_pct": (np.maximum(change, 0.), edges),
        "edge_shortening_pct": (np.maximum(-change, 0.), edges),
        "rigid_step_mm": (residual * 1000., np.arange(len(ids))[:, None]),
        "segment_step_mm": (norm(np.diff(segment, axis=0)), np.arange(len(ids))[:, None]),
        "face_turn_deg": (turn, tri),
    }
    summary, steps = {}, []
    for region in ("all", "anterior", "posterior"):
        stats = {}
        rows = [dict(tag=tag, region=region, start=int(a), end=int(b),
                     patch_diagonal_switches=int(switched.sum()) if evaluated else None)
                for a, b, switched in zip(GRID, GRID[1:], grid_flips)]
        for key, (value, elements) in measures.items():
            rear = xyz[0, elements, 1].mean(axis=1) >= 0
            mask = np.ones_like(rear) if region == "all" else rear == (region == "posterior")
            v = value[:, mask]
            stats[key] = dict(count=int(mask.sum()), p99=float(np.percentile(v, 99)),
                              maximum=float(v.max()))
            for row, peak, p99 in zip(rows, v.max(axis=1), np.percentile(v, 99, axis=1)):
                row[key + "_max"] = float(peak)
                row[key + "_p99"] = float(p99)
        summary[region] = stats
        steps.extend(rows)

    poses = []
    has_quads = quads.shape[1] > 0
    max_added = {float(a): int(v) for a, v in zip(MAX_TARGETS, MAX_ADDED)}
    for i, angle in enumerate(angles):
        poses.append(dict(tag=tag, degrees=float(angle), actual=float(actual[i + 1]),
                          max_added_deg=max_added.get(float(angle)),
                          splits_changed_from_rest=int(flips[i].sum()) if evaluated else None,
                          min_area_ratio=float(area_ratio[i].min()),
                          area_under_10pct=int((area_ratio[i] < .10).sum()),
                          min_quad_area_ratio=float(quad_ratio[i].min()) if has_quads else None,
                          max_diagonal_deg=float(diagonal[i].max()) if has_quads else None,
                          diagonal_over_90=int((diagonal[i] > 90.).sum()),
                          max_dihedral_deg=float(folded[i].max()),
                          dihedral_over_150=int((folded[i] > 150.).sum()),
                          strict_crossings=len(crossings[i + 1])))
    ratio = lengths[1:] / lengths[0]
    worst = {key: extreme(v, elements, step=True) for key, (v, elements) in measures.items()}
    worst.update(area_ratio=extreme(area_ratio, posed_tri, "min"),
                 dihedral_deg=extreme(folded, shared[1:]),
                 min_length_ratio=extreme(ratio, edges, "min"),
                 max_length_ratio=extreme(ratio, edges))
    if has_quads:
        worst["quad_area_ratio"] = extreme(quad_ratio, quads[1:], "min")
        worst["quad_diagonal_deg"] = extreme(diagonal, quads[1:])
        # A near-collinear triangle need not mean the entire quad collapsed.
        # Re-evaluate that same quad using the other split for diagnosis only.
        i, j = np.unravel_index(np.argmin(area_ratio), area_ratio.shape)
        match = np.flatnonzero((quad_faces[i + 1] == j).any(axis=1))
        if match.size:
            k = match.item()
            quad = quads[i + 1, k]
            a, b, c, d = points[[0, i + 1]][:, quad].transpose(1, 0, 2)
            alt = np.stack((norm(np.cross(a - b, d - b)),
                            norm(np.cross(c - b, d - b))), axis=1)
            worst["area_ratio"].update(
                rest_area_mm2=float(reference_area[i, j]), posed_area_mm2=float(area[i + 1, j]),
                whole_quad=ids[quad].tolist(), whole_quad_ratio=float(quad_ratio[i, k]),
                alternate_triangle_ratios=(alt[1] / alt[0]).tolist())
    return dict(tag=tag, source_mtime_ns=stamp, vertices=len(ids), edges=len(edges),
                triangles=len(tri), complete_quads=quads.shape[1], sample_count=len(angles),
                triangulation="pose_tri" if evaluated else "legacy_fixed_tri",
                missing_samples_deg=np.setdiff1d(CAPTURE_ANGLES, angles).tolist(),
                max_samples=int(np.isin(MAX_TARGETS, angles).sum()),
                missing_max_added_deg=MAX_ADDED[~np.isin(MAX_TARGETS, angles)].tolist(),
                grid_diagonal_switches=int(grid_flips.sum()) if evaluated else None,
                grid=GRID.tolist(), rest_flexion=float(actual[0]),
                metrics=summary, worst=worst, steps=steps, poses=poses,
                temporal_turns_over_90=int((turn > 90.).sum()),
                rest_crossings=crossings[0],
                crossings={str(a): c for a, c in zip(angles, crossings[1:]) if c})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", default=["before", "keep", "candidate"])
    results = [analyze(tag) for tag in parser.parse_args().tags]
    OUT.mkdir(exist_ok=True, parents=True)
    notes = [
        "Right sock patch, Blender world metres converted to mm. Capture vertex IDs are zero-based.",
        "Steps use 0 to 150 deg in increments of 5. P99 pools all element-step pairs within a region.",
        "Edge change uses actual polygon edges and previous length as denominator, including UV splits.",
        "Absolute changes in mm are reported separately because the meshes have different edge lengths.",
        "Rigid step removes a single best-fit proper rigid transform from the whole patch.",
        "Segment step follows the measured thigh or shin frame, chosen by rest proximal sign.",
        "Site axes are hinge, posterior, proximal around the knee, using the posed bisector.",
        "Regions use the rest posterior sign. Positive proximal means toward the thigh.",
        "All poses are checked. Max labels are added rotations, sampled at that rotation plus 2.5614 deg.",
        "Legacy captures use fixed rest triangles and report unknown switch counts as null.",
        "Area ratios use each evaluated triangle's vertex triple at rest. Lengths reference rest edges.",
        "Dihedrals use original polygon edges with UV seams reconnected. Quad diagonals are separate.",
        "Quad area sums both triangles of the actual split in each pose. Alternate ratios are diagnostic.",
        "Each rest triangle tracks both boundary sectors. Turn is their larger rigid-aligned normal change.",
        "Diagonal switches count the whole patch between exact 5-degree endpoints, repeated for each region.",
        "Large dihedrals indicate sharp folds, not necessarily crossings. Temporal turns use rigid alignment.",
        "Crossings require strict noncoplanar overlap over 1e-8 m. Contact and coplanar overlap are excluded.",
    ]
    for data in results:
        tag = data["tag"]
        for key in ("steps", "poses"):
            rows = data[key]
            with (OUT / f"{tag}_{key}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        report = dict(data, notes=notes)
        del report["steps"]
        (OUT / f"{tag}.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf8")
        print(tag, data["triangulation"], data["sample_count"], "poses,",
              data["max_samples"], "Max targets, P99 / maximum")
        if data["missing_samples_deg"]:
            print("  missing poses", data["missing_samples_deg"])
        for key, stat in data["metrics"]["all"].items():
            print(f"  {key:22s} {stat['p99']:7.3f} / {stat['maximum']:7.3f}")
        print("  strict crossings", {k: len(v) for k, v in data["crossings"].items()})
    print(OUT)


if __name__ == "__main__":
    main()
