"""Angle-driven local knee corrections for a standing Rigify leg.

All input is derived from the mesh copy and the rig we just built. We never
use an existing PMX skeleton or copy reference poses. The source mesh and
all of its keys are read-only. Correctives run as native Blender drivers.
"""
from dataclasses import dataclass
import math

from mathutils.bvhtree import BVHTree
import numpy as np

from . import costume_skin, knee_band, knee_cuff, knee_sash, knee_skirt
from .knee_math import KNOTS, _fit, _goal, _transform, _smooth


@dataclass
class Patch:
    side: str
    radius: float
    length: float
    root: float
    rest_angle: float
    frame: np.ndarray
    ids: np.ndarray
    pos: np.ndarray
    weights: np.ndarray
    mix: np.ndarray
    trim: np.ndarray
    surface: list
    band: object = None
    layers: tuple = ()
    fairing: tuple = ()
    reserve_band: bool = False
    compress_calf: bool = False


def _unit(x):
    return x / max(1.e-10, np.linalg.norm(x))


def _fold_sides(pos, trim, root):
    """Rest-space stencil for the two ends of the new posterior crease.

    Do not smooth across coincident seams twice or borrow a detached trim.
    Only the displacement is filtered, so the unposed silhouette stays intact.
    """
    x, y, z = pos.T
    falloff = (costume_skin._smooth((np.abs(x)-.20)/.42)
               * costume_skin._smooth((y+.15)/.39)
               * costume_skin._smooth((1.10-np.abs(z-root))/.61))
    sites = np.flatnonzero((falloff > 0.) & ~trim)
    domain = np.flatnonzero((np.abs(z-root) < 2.2) & ~trim)
    if not len(sites) or len(sites)*len(domain) > 1500000:
        return ()
    domain = domain[np.unique(np.rint(pos[domain]*1.e5), axis=0, return_index=True)[1]]
    delta = pos[sites, None] - pos[domain]
    d2 = np.einsum('ijk,ijk->ij', delta, delta)
    mass = np.exp(-d2/(2*.42**2))
    mass[d2 > (2.6*.42)**2] = 0.
    mass /= np.maximum(mass.sum(1, keepdims=True), 1.e-12)
    return sites, domain, mass, falloff[sites, None]*np.array([.90, .90, .75])


def _frame(rig, side):
    hip, knee, ankle = [np.array(rig.matrix_world @ rig.data.bones["DEF-" + k + side].head_local)
                        for k in ("thigh", "shin", "foot")]
    thigh, shin = knee - hip, ankle - knee
    length = min(np.linalg.norm(thigh), np.linalg.norm(shin))
    front = _unit(np.cross(thigh, shin))
    up = _unit(hip - ankle)
    rear = np.cross(up, front)
    angle = math.acos(np.clip(_unit(thigh) @ _unit(shin), -1., 1.))
    return knee, np.stack([front, rear, up]), length, angle


def _region(body, rig, xyz, rows, kinds, side, reference=None, sectors=0,
            clearance=(False, False)):
    pivot, frame, length, rest_angle = _frame(rig, side)
    if (length < 1.e-5 or frame[0, 0] < .75 or frame[2, 2] < .88
            or rest_angle > math.radians(20.)):
        return None
    names = [f"DEF-{part}{side}{extra}" for part in ("thigh", "shin") for extra in ("", ".001")]
    allowed = set(names)
    local = (xyz-pivot) @ frame.T
    x, y, z = local.T
    rho = np.hypot(x, y)
    near = (z > -length*.73) & (z < length*.63) & (rho < length*.245) & np.isin(kinds, ("body", "leg"))
    ids = np.array([i for i in np.flatnonzero(near) if rows[i] and allowed.issuperset(rows[i])],
                   dtype=np.intp)
    if len(ids) < 40:
        return None
    # Stitch UV splits and coincident fabric layers for connectivity only.
    # Detached knee ornaments must not determine the section radius.
    edges = np.empty(len(body.data.edges)*2, dtype=np.int32)
    body.data.edges.foreach_get("vertices", edges)
    unique, inverse = np.unique(xyz[ids], axis=0, return_inverse=True)
    inverse = inverse.ravel()
    reindex = np.full(len(xyz), -1, dtype=np.intp)
    reindex[ids] = inverse
    pairs = reindex[edges.reshape(-1, 2)]
    graph = costume_skin._islands(np.ones(len(unique), dtype=bool), pairs[(pairs >= 0).all(1)])
    roots = graph[inverse]
    lo, hi = np.full(len(unique), np.inf), np.full(len(unique), -np.inf)
    np.minimum.at(lo, roots, z[ids])
    np.maximum.at(hi, roots, z[ids])
    through = (lo[roots] < -.17 * length) & (hi[roots] > .17 * length)
    core = ids[through & (np.abs(z[ids]) < .075 * length)]
    if len(core) < 8:
        return None
    _, ix = np.unique(xyz[core], axis=0, return_index=True)
    core = core[ix]
    radius = float(np.median(rho[core]))
    preferred = 0.
    if reference is not None:
        # The remesher distributes rows more evenly than the source.
        # Measure the anatomical support width before this density change.
        rx, ry, rz = ((np.unique(reference, axis=0)-pivot) @ frame.T).T
        original = np.hypot(rx, ry)[np.abs(rz) < .075*length]
        if len(original) > 7 and .85*radius < np.median(original) < 1.15*radius:
            radius = float(np.median(original))
            rear = (ry > .48*radius) & (np.abs(rx) < .55*radius) & (np.abs(rz) < .50*radius)
            if rear.any():
                levels = rz[rear]/radius
                nearest = levels[np.argmin(np.abs(levels))]
                preferred = np.median(levels[np.abs(levels-nearest) < .16])
    if not .055 * length < radius < .18 * length:
        return None
    # Require a full ring of skin on the front, back and both sides.
    angles = np.sort(np.arctan2(y[core], x[core]))
    if np.diff(np.r_[angles, angles[0] + math.tau]).max() > math.pi * .51:
        return None
    near_back = core[(y[core] > .48*radius) & (np.abs(x[core]) < .55*radius)
                     & (np.abs(z[core]) < .50*radius)]
    if not len(near_back):
        return None
    levels = z[near_back]/radius
    closest = levels[np.argmin(np.abs(levels-preferred))]
    root = float(np.median(levels[np.abs(levels-closest) < (.085 if reference is not None else .16)]))
    ids = ids[through & (rho[ids] < 2.45*radius)]
    # Extreme flexion with a trouser cuff can put the lower calf in contact
    # beyond mid-shin. Keep the smaller skin patch on all other profiles.
    if not clearance[1] and knee_cuff.prepare(
            body, xyz, rows, kinds, side, pivot, frame, length, radius, ids) is None:
        ids = ids[np.abs(z[ids]) < .5*length]
    if not len(ids):
        return None
    # An attached ribbon can span several materials. Only carry complete,
    # small islands behind this calf. Partial selections tear their seams.
    region = ((z > -.49*length) & (z < -.40*radius)
              & (y > .4*radius) & (rho < 2.38*radius))
    add = np.flatnonzero(region)
    n_surface = len(ids)
    if len(add):
        mesh_edges = edges.reshape(-1, 2)
        _, same, group = np.unique(np.rint(xyz[add] / (length * 2.e-6)),
                                    axis=0, return_index=True, return_inverse=True)
        shared = np.column_stack((add, add[same[group.ravel()]]))
        graph = costume_skin._islands(region, np.vstack((mesh_edges, shared)))
        exits = mesh_edges[region[mesh_edges].sum(1) == 1].ravel()
        invalid = np.zeros(len(xyz), dtype=bool)
        invalid[graph[exits]] = True
        roots = graph[add]
        ok = np.zeros(len(xyz), dtype=bool)
        close = (rho[add] < 1.64*radius) & (z[add] > -2.7*radius) & near[add]
        ok[roots[close]] = True
        add = add[ok[roots] & ~invalid[roots] & ~np.isin(roots, graph[ids])]
        if len(add):
            ids = np.r_[ids, add]
    pos = local[ids] / radius
    trim = np.arange(len(ids)) >= n_surface
    surface = []
    if trim.any():
        # Only the shin side may anchor a trim. The thigh will pass very
        # close to it in a squat and must not pick up the attachment.
        reindex.fill(-1)
        reindex[ids[~trim]] = np.arange(n_surface)
        tris = np.empty(len(body.data.loop_triangles)*3, dtype=np.int32)
        body.data.loop_triangles.foreach_get("vertices", tris)
        tris = reindex[tris.reshape(-1, 3)]
        tris = tris[tris.min(axis=1) >= 0]
        surface = tris[(pos[tris, 2].mean(1) < -.12) & (pos[tris, 1].mean(1) > .0)].tolist()
    weights, mix = [], []
    for j, i in enumerate(ids):
        old = rows[i]
        original = old.get(names[2], 0.) + old.get(names[3], 0.)
        if abs(z[i]) >= .5*length:
            weights.append(original)
            mix.append(1.)
            continue
        # The generic transfer gradient extends beyond the measured knee.
        # Fading back into its residual 5–10% thigh weight would bend a
        # second shelf into the tibia at the end of the patella support.
        shaft = _smooth(.5 - z[i] / (.4 * length))
        w, q = _fit(y[i], z[i], radius, length, shaft, 0.)
        weights.append(w)
        mix.append(q)
        thigh_base = old.get(names[0], 0.) / max(1.-original, 1.e-9)
        calf_tip = old.get(names[3], 0.) / max(original, 1.e-9)
        if trim[j]:
            thigh_base = 0.
            calf_tip = _smooth((-z[i]/length - .29)/.42)
        mass = ((1-w)*thigh_base, (1-w)*(1-thigh_base), w*(1-calf_tip), w*calf_tip)
        rows[i] = {k: float(v) for k, v in zip(names, mass) if v > 0.}
    args = (body, xyz, rows, kinds, side, pivot, frame, length, radius, ids)
    band = knee_band.prepare(*args)
    layers = tuple((name, follower) for name, module in
                   (("cuff", knee_cuff), ("sash", knee_sash), ("skirt", knee_skirt))
                   if (follower := module.prepare(*args)) is not None)
    # Below three sectors per quadrant the stencil can bridge both walls.
    fairing = _fold_sides(pos, trim, root) if sectors >= 12 else ()
    return Patch(side, radius, length/radius, root, rest_angle, frame, ids,
                 pos, np.asarray(weights), np.asarray(mix), trim, surface, band, layers, fairing,
                 *clearance)


def preserve_clearance(body, rig, xyz, rows, profile, detached):
    """Measure rest-space clearance before taking off a band or rolled hem.

    The shin may touch the thigh far beyond the knee itself. Keep the body
    side of that modelling decision after splitting the fabric. No cloth
    vertices, live references or animation channels are retained.
    """
    kinds = np.array([costume_skin._category(n) for n in profile.materials])[profile.labels]
    if not np.any(detached & np.isin(kinds, ("leg", "accessory", "body"))):
        return
    profile.clearance = {}
    for side in (".L", ".R"):
        # _region replaces rows while fitting the hinge. Never write those
        # provisional weights back into the final body.
        patch = _region(body, rig, xyz, list(rows), kinds, side)
        if patch is None:
            continue
        band = patch.band is not None and np.any(detached[patch.band.ids])
        cuff = any(name == "cuff" and np.any(detached[part.ids]) for name, part in patch.layers)
        if band or cuff:
            profile.clearance[side] = bool(band), bool(cuff)


def _offsets(patch, angle):
    """Convert target positions in the half-angle frame to pre-skin offsets."""
    target = np.empty_like(patch.pos)
    transform = np.empty(len(target), dtype=complex)
    # Reserve space only where a detached trim lies between the two walls.
    pressure = _smooth((angle-68.)/36.) if patch.trim.any() else 0.
    for j, (point, w, q) in enumerate(zip(patch.pos, patch.weights, patch.mix)):
        x, y, z = point
        p = complex(y, z)
        transform[j] = _transform(angle, w, 0., 1.)
        goal = _transform(angle, w, 0., q) * p
        lateral, folded = _goal(angle, point, goal, patch.root, patch.length)
        if patch.band is not None or patch.reserve_band:
            reserve = (_smooth((angle-114.)/21.) * _smooth((y-.03)/.67)
                       * _smooth((abs(z)-1.47)/.85) * _smooth((.50*patch.length-abs(z))/.84))
            folded += 1j*math.copysign(.09*reserve, z)
        if pressure:
            if patch.trim[j]:
                a = math.radians(.5 * angle)
                along = math.cos(a)*y - math.sin(a)*z
                mid = .042*(along-.7) + .0095*((along-1.45)**2 - 1.4)
                height = mid + .16*(y-1.53)
                folded += (complex(along, height) - folded)*pressure
                lateral += (x*1.045 - lateral)*pressure
            else:
                spread = (_smooth((y-.04)/.63) * _smooth((abs(z)-.18)/.71)
                          * _smooth((.50*patch.length - abs(z))/1.22))
                folded += 1j*math.copysign(.15*pressure*spread, z-patch.root)
        target[j] = lateral, folded.real, folded.imag
    if patch.fairing:
        sites, domain, mass, strength = patch.fairing
        motion = target - patch.pos
        offset = (mass @ motion[domain] - motion[sites]) * strength * _smooth((angle-25.)/55.)
        target[sites] += offset / np.sqrt(1. + (np.linalg.norm(offset, axis=1, keepdims=True)/.28)**2)
    if patch.compress_calf or any(name == "cuff" for name, _ in patch.layers):
        target[:, 2] += knee_cuff.compression(angle, patch.pos, patch.length)
    if pressure and patch.surface:
        skin = BVHTree.FromPolygons(target.tolist(), patch.surface, all_triangles=True)
        # Slide the whole trim as one piece until its first contact with
        # the calf. Per-vertex projection would flatten the ribbon.
        gaps = (skin.ray_cast(v, (0., 0., -1.), 1.)[3] for v in target[patch.trim].tolist())
        gap = min((v for v in gaps if v is not None), default=0.)
        target[patch.trim, 2] -= max(0., gap - .023) * _smooth((angle-66.)/17.)
    unfolded = (target[:, 1] + 1j*target[:, 2]) / transform
    delta = np.column_stack((target[:, 0], unfolded.real, unfolded.imag)) - patch.pos
    return (delta * patch.radius) @ patch.frame


def _driver(block, rig, side):
    driver = block.driver_add("value").driver
    driver.type = 'SCRIPTED'
    # The triangle formed by hip, knee and ankle gives flexion independent
    # of thigh orientation and shin twist. All lengths use one coordinate space.
    for name, pair in zip("abc", (("thigh", "shin"), ("shin", "foot"), ("thigh", "foot"))):
        var = driver.variables.new()
        var.type, var.name = 'LOC_DIFF', name
        for target, part in zip(var.targets, pair):
            target.id = rig
            target.bone_target = "ORG-" + part + side
            target.transform_space = 'WORLD_SPACE'
    return driver, "acos(max(-1,min(1,(c*c-a*a-b*b)/max(2*a*b,1e-12))))"


def _drive(block, rig, side, left, peak, right):
    driver, a = _driver(block, rig, side)
    rise = f"({a}-{left:.10f})/{peak-left:.10f}"
    fall = "1" if peak == right else f"({right:.10f}-{a})/{right-peak:.10f}"
    driver.expression = f"max(0,min({rise},{fall}))"
    if not driver.is_simple_expression:
        raise ValueError("当前 Blender 不支持安全的屈膝驱动表达式。")


def _twist(patch):
    # Roll about the leg can push the two near-contact surfaces through
    # one another. Offset both sides away from the bisector only when the
    # actual deform bones twist. The sagittal reference pose stays intact.
    delta = np.zeros_like(patch.pos)
    for j, ((x, y, z), w) in enumerate(zip(patch.pos, patch.weights)):
        strength = (_smooth((y+.06)/.56) * _smooth((.5*patch.length-abs(z))/.95)
                    * math.tanh((z-patch.root)/.20))
        if patch.trim[j]:
            strength = -1.
        change = .11j*strength / _transform(120., w, 0., 1.)
        delta[j, 1:] = change.real, change.imag
    return (delta * patch.radius) @ patch.frame


def _contact(body, base, patch, rig, local):
    out = base.copy()
    delta = _twist(patch)
    out[patch.ids] += delta @ local
    if patch.band is not None:
        base_pose = _offsets(patch, 120)
        band = patch.band
        out[band.ids] += (band.offsets(120, base_pose + delta)
                          - band.offsets(120, base_pose)) @ local
    block = body.shape_key_add(name="CF_Contact"+patch.side, from_mix=False)
    block.data.foreach_set("co", out.ravel())
    driver, a = _driver(block, rig, patch.side)
    for name, bone, axis in (("r", "DEF-shin" + patch.side, "Y"),
                             ("s", "DEF-shin" + patch.side + ".001", "Y"),
                             ("f", "DEF-foot" + patch.side, "X")):
        variable = driver.variables.new()
        variable.type, variable.name = 'TRANSFORMS', name
        target = variable.targets[0]
        target.id = rig
        target.bone_target = bone
        target.transform_space = 'LOCAL_SPACE'
        target.rotation_mode = 'SWING_TWIST_' + axis
        target.transform_type = 'ROT_' + axis
    # Radians. A planted foot also bends the segmented lower shin during
    # dorsiflexion even if its axial twist is tiny. Use the larger response,
    # leaving untwisted free-ankle poses at zero.
    driver.expression = (f"max(0,min(1,({a}-1.13)/.60))"
                         "*max(0,min(1,max((sqrt(abs(r)+.6*abs(s)+.0001)-.012)/.175,(-f-.28)/.70)))")
    if not driver.is_simple_expression:
        raise ValueError("当前 Blender 不支持扭转接触修形。")


def correct(body, rig, xyz, rows, profile):
    """Install independent left and right corrective shapes on a local copy."""
    keys = body.data.shape_keys
    if (keys and (not keys.use_relative or keys.library)) or body.show_only_shape_key:
        return
    kinds = np.array([costume_skin._category(n) for n in profile.materials])[profile.labels]
    references = getattr(profile, "knee_reference", {})
    sectors = getattr(profile, "knee_sectors", {})
    clearance = getattr(profile, "clearance", {})
    patches = [_region(body, rig, xyz, rows, kinds, side, references.get(side), sectors.get(side, 0),
                       clearance.get(side, (False, False)))
               for side in (".L", ".R")]
    if not any(patches):
        return
    if not keys:
        body.shape_key_add(name="Basis", from_mix=False)
        keys = body.data.shape_keys
    base = np.empty((len(xyz), 3), dtype=np.float32)
    keys.reference_key.data.foreach_get("co", base.ravel())
    local = np.linalg.inv(np.array(body.matrix_world)[:3, :3]).T
    for patch in patches:
        if patch is None:
            continue
        # A segmented B-Bone pre-bends the entire limb and breaks the
        # analytical inverse. Only the two segments at the hinge are rigid.
        for k in ("DEF-thigh"+patch.side+".001", "DEF-shin"+patch.side):
            rig.data.bones[k].bbone_segments = 1
        for j, angle in enumerate(KNOTS[1:], 1):
            out = base.copy()
            correction = _offsets(patch, angle)
            out[patch.ids] += correction @ local
            if patch.band is not None:
                out[patch.band.ids] += patch.band.offsets(angle, correction) @ local
            for name, layer in patch.layers:
                out[layer.ids] += layer.offsets(angle, correction) @ local
            block = body.shape_key_add(name=f"CF_Knee{patch.side}.{angle:03d}", from_mix=False)
            block.data.foreach_set("co", out.ravel())
            degrees = (KNOTS[j-1], angle, KNOTS[min(j+1, len(KNOTS)-1)])
            _drive(block, rig, patch.side, *(patch.rest_angle + math.radians(v) for v in degrees))
        rig["cf_knee"+patch.side] = int(len(patch.ids))
        if patch.band is not None:
            rig["cf_band"+patch.side] = int(len(patch.band.ids))
        for name, layer in patch.layers:
            rig["cf_"+name+patch.side] = int(len(layer.ids))
    for patch in patches:
        if patch is not None:
            _contact(body, base, patch, rig, local)
    keys.update_tag()
    rig.data.update_tag()
