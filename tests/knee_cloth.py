"""Measure knee self-intersections and cross-material collisions offline.

py -3 tests/knee_cloth.py [--directory <snapshots>] [--output <reports>]

Requires NumPy and SciPy in the host Python, no Blender. Run
knee_cloth_capture.py first. Both stages default to work/mmd/cloth.
0 is the saved neutral pose. Distances assume one Blender unit per metre.
Each count is a unique polygon pair. A new pair can be a moving edge of an
existing overlap. Visibility requires a separate visual check.
"""
from collections import defaultdict
from itertools import combinations_with_replacement
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

DEFAULT = Path(__file__).resolve().parents[1] / 'work/mmd/cloth'
SAMPLES = ("少女", "桑多涅", "林尼")
PRINCIPAL = (("肌", "体"), ("体2", "袜+"), ("腿",))
TRIMS = (("带",), ("裙",), ("腿带", "腿带2", "裤"))
REQUIRED_ANGLES = (5, 8, 10, 12, *range(15, 151, 5))


def unit(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 1.e-14)


def proper_intersection(xyz, eps, axial):
    """Requires a positive intersection segment and straddling of both planes.

    Ignore coplanar overlays, UV seams, mere touches and float32 residue.
    """
    if len(xyz) == 0:
        return np.empty(0, bool), np.empty(0), np.empty(0), np.empty((0, 2))
    a, b = xyz.transpose(1, 0, 2, 3)

    def normal(t):
        return unit(np.cross(t[:, 2] - t[:, 0], t[:, 1] - t[:, 0]))

    na, nb = normal(a), normal(b)
    da, db = ((a - b[:, :1]) * nb[:, None]).sum(2), ((b - a[:, :1]) * na[:, None]).sum(2)
    depth = np.minimum.reduce([da.max(1), -da.min(1), db.max(1), -db.min(1)])
    use = depth > eps
    direction = unit(np.cross(na[use], nb[use]))

    def interval(triangles, distances, z):
        v, d = (triangles[use] * direction[:, None]).sum(2), distances[use]
        w, e = np.roll(v, 1, axis=1), np.roll(d, 1, axis=1)
        q = np.divide(e*v - d*w, e-d, out=np.zeros_like(d), where=e != d)
        mask = (d*e <= 0.) & (e != d)
        zi = np.divide(e*z - d*np.roll(z, 1, axis=1), e-d, out=np.zeros_like(d), where=e != d)
        index = np.arange(len(d))
        lo = np.argmin(np.where(mask, q, np.inf), axis=1)
        hi = np.argmax(np.where(mask, q, -np.inf), axis=1)
        return q[index, lo], q[index, hi], zi[index, lo], zi[index, hi]

    a1, a2, za1, za2 = interval(a, da, axial[use, 0])
    b1, b2, zb1, zb2 = interval(b, db, axial[use, 1])
    length = np.zeros(len(a))
    length[use] = np.maximum(0., np.minimum(a2, b2) - np.maximum(a1, b1))
    # Project the centre of the actual intersection segment to each triangle's
    # own rest coordinates so long garment faces are localized accurately.
    midpoint = .5*(np.minimum(a2, b2)+np.maximum(a1, b1))
    at = np.zeros((len(a), 2))
    for j, (q1, q2, z1, z2) in enumerate(((a1, a2, za1, za2), (b1, b2, zb1, zb2))):
        t = np.divide(midpoint-q1, q2-q1, out=np.zeros_like(q1), where=q1 != q2)
        at[use, j] = z1 + t*(z2-z1)
    return (length > eps), length, depth, at


def signed_gaps(layer, points):
    """Distances to the shin only. The input triangles have outward winding."""
    a, b, c = layer.transpose(1, 0, 2)
    normals = unit(np.cross(b-a, c-a))
    # Orthogonal distance if inside the face; otherwise use clamped edges.
    plane = ((points[:, None]-a)*normals).sum(-1)
    inside = np.ones_like(plane, dtype=bool)
    nearest = np.full_like(plane, np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        diff = points[:, None]-u
        edge = v-u
        inside &= (diff*np.cross(normals, edge)).sum(-1) >= -1.e-14
        t = np.clip((diff*edge).sum(-1) / np.maximum((edge*edge).sum(-1), 1.e-20), 0., 1.)
        nearest = np.minimum(nearest, np.linalg.norm(diff-t[:, :, None]*edge, axis=-1))
    nearest[inside] = np.abs(plane[inside])
    nearest[:, ~normals.any(axis=1)] = np.inf
    sel = np.arange(len(points)), np.argmin(nearest, axis=1)
    assert np.isfinite(nearest[sel]).all()
    return nearest[sel]*np.sign(plane[sel])


def group(a, b):
    return "×".join(sorted((a, b)))


def region(name, z):
    # z is the rest position of the actual intersection on this layer in
    # units of the shorter bone, positive towards the hip.
    if not name.endswith(".主层"):
        return name
    label = "小腿" if z < -.10 else "大腿" if z > .10 else "膝区"
    return f"{name}[{label}]"


def classify(poly, pairs, vertices, axial, face_types, eps):
    """Combine intersecting subtriangles without counting a quad twice."""
    proper, lengths, depths, at = proper_intersection(vertices[pairs], eps, axial[pairs])
    hits = defaultdict(dict)
    for i in np.flatnonzero(proper):
        a, b = face_types[poly[i]]
        indices = tuple(sorted(map(int, poly[i])))
        entry = hits[group(a, b)].setdefault(indices, dict(
            length=0., margin=0., ids=[], centres=defaultdict(list), parts=defaultdict(float)))
        entry['length'] += float(lengths[i])
        entry['margin'] = max(entry['margin'], float(depths[i]))
        entry['ids'].extend(pairs[i].ravel().tolist())
        entry['centres'][a].append(at[i, 0])
        entry['centres'][b].append(at[i, 1])
        part = group(region(a, at[i, 0]), region(b, at[i, 1]))
        entry['parts'][part] += float(lengths[i])
    return hits


def describe(items, old, axial):
    new = set(items).difference(old)
    result = dict(total=len(items), new=len(new), rest=len(old), existing=len(items)-len(new),
                  polygons=sorted(items), new_polygons=sorted(new))
    # For pairs spanning two zones, assign the longer segment. The sum over
    # parts is then the exact number of distinct pairs, including at seams.
    by_part = defaultdict(lambda: dict(total=0, new=0, existing=0))
    for pair, entry in items.items():
        parts = entry['parts']
        part = max(sorted(parts), key=parts.get)
        by_part[part]['total'] += 1
        by_part[part]['new' if pair in new else 'existing'] += 1
    result['parts'] = dict(by_part)
    # Retain the historical ranges for new pairs, or all when none are new.
    use = sorted(new or items)
    indices = np.concatenate([items[p]['ids'] for p in use])
    centres = defaultdict(list)
    for pair in use:
        for category, zs in items[pair]['centres'].items():
            centres[category].extend(zs)
    result.update(centres_L={k: np.round([min(v), max(v)], 4).tolist() for k, v in centres.items()},
                  overlap_mm=round(1000*sum(e['length'] for e in items.values()), 3),
                  new_overlap_mm=round(1000*sum(items[p]['length'] for p in sorted(new)), 3),
                  plane_margin_mm=round(1000*max(items[p]['margin'] for p in use), 4),
                  rest_z_L=np.round([axial[indices].min(), axial[indices].max()], 3).tolist())
    return result


def check(path, model, side):
    if isinstance(path, dict):
        d = path
    else:
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
    assert str(d.get('model', SAMPLES[model])) == SAMPLES[model] and str(d.get('side', side)) == side
    points, tri, polygons = d['rest'], d['triangles'], d['polygons']
    materials = d['names'][d['mat']]
    missing = set(PRINCIPAL[model] + TRIMS[model]).difference(materials)
    if missing:
        raise ValueError(f"{SAMPLES[model]} 缺少测试材质 {sorted(missing)}")
    per_vertex = np.zeros(len(points), dtype=materials.dtype)
    per_vertex[tri.ravel()] = np.repeat(materials[polygons], 3)
    # The input GLBs split the vertex array at material boundaries.
    assert np.all(per_vertex[tri] == materials[polygons, None])
    sign = 1 if side == 'L' else -1
    # Stitch splits only for classification. The intersections use the
    # original triangles and actual evaluated vertex positions.
    _, inv = np.unique(np.rint(points * 1e6), axis=0, return_inverse=True)
    inv = inv.ravel()
    edges = inv[d['edges']]
    graph = csr_matrix((np.ones(len(edges)), edges.T), shape=(inv.max()+1,)*2)
    roots = connected_components(graph, directed=False)[1][inv]
    length = float(d['length'])
    axial = d['axial'] / length
    close = (d['rho'] <= .34 * length) & ((points[:, 0]-float(d['mid_x']))*sign >= 0.)
    main = close & np.isin(per_vertex, PRINCIPAL[model]) & (abs(axial) < .10)
    if not main.any():
        raise ValueError("膝部主材质不匹配，请检查 PRINCIPAL 和材质命名。")
    hub = np.bincount(roots[main]).argmax()
    types = per_vertex.astype('U32')
    for label in PRINCIPAL[model]:
        types[(per_vertex == label) & (roots == hub)] = label + ".主层"
        types[(per_vertex == label) & (roots != hub)] = label + ".分件"
        assert np.any((types == label + ".主层") & main), (model, side, label)
    if model == 0 and side == "R":
        orphan = (per_vertex == "体") & (roots != hub) & close & (axial < -.07) & (axial > -.4)
        if orphan.any():
            types[np.isin(roots, np.unique(roots[orphan]))] = "右后饰件"
    # Include an entire polygon if any corner is in the knee cylinder.
    # The other polygon can be anywhere on the character.
    focus = close & (abs(axial) <= .5)
    face_types = np.empty(len(materials), dtype=types.dtype)
    face_types[polygons] = types[tri[:, 0]]
    mask = np.zeros(len(materials), dtype=bool)
    mask[polygons[focus[tri].any(1)]] = True
    known = np.zeros(len(points), bool)
    known[d["ids"]] = True
    active = known & close & (np.abs(axial) < .5)
    ii = np.flatnonzero(active)
    _, first, iinv = np.unique(points[ii], axis=0, return_index=True, return_inverse=True)
    same = ii[first[iinv.ravel()]]
    q = np.flatnonzero(ii != same)
    angles = list(map(int, d['angles']))
    assert angles and sorted(set(angles)) == angles and angles[0] > 0
    info = dict(source=str(d["source"]), neutral_angle=float(d["initial"]), L=length,
                max_angle_error=max(abs(float(d['measured'+str(i)])-i) for i in angles),
                reset=float(d['reset']), n_vertices=int(len(ii)), angles=angles,
                coincident_vertices=int(len(q)), max_separation=0.,
                faces_by_type={k: int(np.count_nonzero(mask & (face_types == k)))
                               for k in np.unique(face_types[mask])}, poses={}, clearance={},
                clearance_triangles='evaluated' if 'local_tri0' in d else 'neutral')
    assert info['max_angle_error'] < .05 and info['reset'] < .00001, "FK 角度或回正误差异常"
    # Check for wholly embedded trims, which may not cut through any face.
    # Compare to one shin only, avoiding the approaching thigh in deep bends.
    skin = ("肌", "袜+", "腿")[model] + ".主层"
    trims = {k: np.flatnonzero((types == k) & active)
             for k in ("右后饰件", "腿带", "腿带2") if ((types == k) & active).any()}
    if model == 2:
        assert {"腿带", "腿带2"}.issubset(trims), (side, "missing local band vertices")
    if model == 0 and side == "R":
        assert "右后饰件" in trims, "missing right ornament"
    origin, embedded = {}, {}
    for angle in (0, *angles):
        key = str(angle)
        v = points.copy()
        v[d['index'+key]] = d['xyz'+key]
        v[d['ids']] = d['pose'+key]
        if len(q):
            info['max_separation'] = max(info['max_separation'],
                float(np.linalg.norm(v[ii[q]] - v[same[q]], axis=1).max()))
        poly = d['poly'+key]
        pairs = d['pair'+key]
        choose = mask[poly].any(axis=1)
        hits = classify(poly[choose], pairs[choose], v, axial, face_types, 1.e-6 * length)
        if angle == 0:
            origin = hits
        info['poses'][key] = {label: describe(items, origin.get(label, {}), axial)
                              for label, items in sorted(hits.items())}
        if not trims:
            continue
        # Legacy captures only contain the neutral tessellation for distance
        # probes. Collision pairs always carry the evaluated tessellation.
        if info['clearance_triangles'] == 'evaluated':
            local, faces = d['local_tri'+key], d['local_poly'+key]
        else:
            local, faces = tri, polygons
        z = axial[local].mean(axis=1)
        shin = local[(face_types[faces] == skin) & close[local].all(1) & (z < .025) & (z > -.535)]
        assert len(shin) and known[shin].all(), (model, side, angle, "incomplete shin")
        for label, trim in trims.items():
            dist = signed_gaps(v[shin], v[trim])
            inside = dist < -.00001
            if angle == 0:
                embedded[label] = inside
            info['clearance'].setdefault(label, {})[key] = dict(
                vertices=len(trim), inside=int(inside.sum()),
                new_inside=int((inside & ~embedded[label]).sum()),
                existing_inside=int((inside & embedded[label]).sum()),
                min_mm=round(float(1000*dist.min()), 3),
                median_mm=round(float(1000*np.median(dist)), 3))
    return info


def counts(poses, label):
    total = {int(a): rows.get(label, {}).get('total', 0) for a, rows in poses.items()}
    new = {int(a): rows.get(label, {}).get('new', 0) for a, rows in poses.items()}
    peak = max(new, key=new.get)
    return dict(rest=total[0], peak_total=max(total.values()), peak_new=new[peak],
                first_new_deg=next((a for a in new if new[a]), None),
                peak_new_deg=peak if new[peak] else None,
                new_at={a: new[a] for a in (120, 125, 130, 135, 140, 145, 150) if a in new})


def summarize(info, model, side):
    layers = [m + '.主层' for m in PRINCIPAL[model]]
    trims = list(TRIMS[model])
    if model == 0 and side == 'R':
        trims.append('右后饰件')
    poses = info['poses']
    # List zeroes explicitly for the expected contacts so a fixed collision
    # is distinguishable from a missing material or an unmeasured angle.
    body = [group(a, b) for a, b in combinations_with_replacement(layers, 2)]
    labels = {group(a, b) for a in layers for b in trims}
    labels.update(k for rows in poses.values() for k in rows if k not in body)
    if model == 2:
        labels.update((group("腿带", "裤"), group("腿带2", "裤")))
    parts = {a: {k: count for row in rows.values() for k, count in row['parts'].items()}
             for a, rows in poses.items()}
    zones = {k for rows in parts.values() for k in rows if '[' in k}
    if model == 2:
        # The thigh lining already intersects the trousers in neutral.
        # Isolate actual cuff-to-shin collisions from the moving thigh seam.
        zones.update(group(f"腿.主层[{part}]", "裤") for part in ("大腿", "膝区", "小腿"))
    gaps = {}
    for label, rows in info['clearance'].items():
        gaps[label] = dict(vertices=rows['0']['vertices'], rest_inside=rows['0']['inside'],
                           peak_inside=max(r['inside'] for r in rows.values()),
                           peak_new_inside=max(r['new_inside'] for r in rows.values()),
                           rest_min_mm=rows['0']['min_mm'], min_mm=min(r['min_mm'] for r in rows.values()))
    return dict(source=info['source'], bare_layer=layers[0],
                separation_mm=round(1000*info['max_separation'], 6),
                main={k: counts(poses, k) for k in body},
                materials={k: counts(poses, k) for k in sorted(labels)},
                regions={k: counts(parts, k) for k in sorted(zones)}, clearance=gaps)


def summary_json(value, level=0):
    """Keep all angles for one material pair together on one line."""
    if not isinstance(value, dict) or not value or 'peak_new' in value or 'peak_inside' in value:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    pad = '  ' * level
    lines = [pad + '  ' + json.dumps(k, ensure_ascii=False) + ': ' + summary_json(v, level+1)
             for k, v in value.items()]
    return '{\n' + ',\n'.join(lines) + '\n' + pad + '}'


def run(directory, output):
    results, summary = {}, {}
    for model, name in enumerate(SAMPLES):
        for side in 'LR':
            label = name + '.' + side
            stats = check(directory / f'volume{model}{side}.npz', model, side)
            results[label] = stats
            brief = summarize(stats, model, side)
            summary[label] = brief
            print(label, stats['source'], 'main peak new',
                  max(r['peak_new'] for r in brief['main'].values()),
                  'separation mm', brief['separation_mm'], flush=True)
            for k, row in {**brief['materials'], **brief['regions']}.items():
                print(" ", k, "rest", row['rest'], "peak", row['peak_total'],
                      "peak new", row['peak_new'], "first new", row['first_new_deg'])
            for k, row in brief['clearance'].items():
                print(" ", k, "clearance", row)
    first = next(iter(results.values()))
    assert all(v['angles'] == first['angles'] for v in results.values()), "各侧采样角度不一致"
    assert all(v['clearance_triangles'] == first['clearance_triangles'] for v in results.values())
    assert all(results[n+'.L']['source'] == results[n+'.R']['source'] for n in SAMPLES)
    missing = sorted(set(REQUIRED_ANGLES).difference(first['angles']))
    if missing:
        print("WARNING: missing FK samples", missing)
    report = dict(angles=first['angles'], missing_angles=missing,
                  clearance_triangles=first['clearance_triangles'], samples=summary)
    output.mkdir(parents=True, exist_ok=True)
    detail = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    (output / 'volume_report.json').write_text(detail + '\n', encoding='utf8')
    (output / 'summary.json').write_text(summary_json(report) + '\n', encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, help='snapshot directory (defaults to --output)')
    parser.add_argument('--output', type=Path, default=DEFAULT)
    opts = parser.parse_args()
    run(opts.directory or opts.output, opts.output)
