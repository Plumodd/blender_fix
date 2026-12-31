"""Connect a copied MMD face to the four Character Fit controls in KEEP mode."""

from unicodedata import normalize

import numpy as np


# The unnumbered wink pair in many PMX models produces smiling eyes (笑い).
# The second pair more closely matches the ordinary bilateral blink (まばたき).
_WINKS = (("ウィンク2", "ウィンク2右"), ("ウィンク2左", "ウィンク2右"),
          ("ウィンク", "ウィンク右"), ("ウィンク左", "ウィンク右"))
_BOTH = ("まばたき", "瞬き")
_SMILE = ("にやり", "口角上げ", "微笑み")
_OPEN = ("あ", "あ2")
_CHANNELS = ("blink.L", "blink.R", "smile", "jaw_open")


def _animated(keys):
    """Read-only scan of drivers, active action and NLA, including layered actions."""
    anim = keys.animation_data
    if not anim:
        return set()
    paths = {curve.data_path for curve in anim.drivers}
    actions = {anim.action}
    strips = [strip for track in anim.nla_tracks for strip in track.strips]
    while strips:
        strip = strips.pop()
        actions.add(strip.action)
        strips.extend(strip.strips)
    for action in actions:
        if action is None:
            continue
        if getattr(action, "is_action_layered", False):
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        paths.update(curve.data_path for curve in bag.fcurves)
        else:
            paths.update(curve.data_path for curve in action.fcurves)
    return paths


def _coords(block):
    coords = np.empty((len(block.data), 3), dtype=np.float32)
    block.data.foreach_get("co", coords.ravel())
    return coords


def plan(obj):
    """Return all four property-to-key assignments, or {} for bone fallback.

    A face uses only one deformation path. Leave a visibly posed or animated
    expression untouched, even if an alternate name could also make it move.
    """
    if not obj or obj.type != 'MESH' or obj.show_only_shape_key:
        return {}
    keys = obj.data.shape_keys
    if not keys or not keys.use_relative:
        return {}
    blocks = {normalize("NFKC", block.name).strip(): block
              for block in keys.key_blocks if block != keys.reference_key}
    if not any(name in blocks for name in _OPEN):
        return {}
    paths = _animated(keys)
    names = {name for pair in _WINKS for name in pair} | set(_BOTH + _SMILE + _OPEN)
    for name in names.intersection(blocks):
        block = blocks[name]
        if block.path_from_id("value") in paths or abs(block.value) > 1e-6:
            return {}

    # Compare displacement-weighted X centres, not object origins. This also
    # works for mirrored imports and translated characters carrying props.
    basis = _coords(keys.reference_key)
    x = basis @ np.array(obj.matrix_world[0][:3], dtype=np.float32)
    centers = {}

    def usable(name):
        block = blocks.get(name)
        if (not block or block.mute or block.relative_key != keys.reference_key
                or block.slider_min > 0. or block.slider_max < 1.):
            return False
        if name not in centers:
            motion = np.linalg.norm(_coords(block) - basis, axis=1)
            total = float(motion.sum())
            centers[name] = float(x @ motion / total) if total > 0 else None
        return centers[name] is not None and np.isfinite(centers[name])

    def first(options):
        return next((name for name in options if usable(name)), None)

    smile, jaw = first(_SMILE), first(_OPEN)
    if not smile or not jaw:
        return {}
    for left, right in _WINKS:
        if usable(left) and usable(right) and centers[left] != centers[right]:
            if centers[left] < centers[right]:
                left, right = right, left
            break
    else:
        left = right = first(_BOTH)
        if not left:
            return {}
    return {prop: blocks[name].name
            for prop, name in zip(_CHANNELS, (left, right, smile, jaw))}


def connect(body, rig, plan):
    """Install native AVERAGE/MAX drivers on an independent copy, never the source."""
    if not plan:
        return {}
    keys = body.data.shape_keys
    face = rig.pose.bones.get("CF-face")
    if not keys or body.data.users > 1 or keys.library or body.data.library:
        raise ValueError("表情需要独立的本地网格副本。")
    if not face or set(plan) != set(_CHANNELS) or not all(p in face for p in plan):
        raise ValueError("缺少 CF-face 表情通道。")
    targets = {}
    paths = _animated(keys)
    for prop, name in plan.items():
        block = keys.key_blocks.get(name)
        if (not block or block.path_from_id("value") in paths
                or abs(block.value) > 1e-6 or block.mute):
            raise ValueError(f"形态键 {name} 不可用或已有动画，已保留原设置。")
        targets.setdefault(name, []).append(prop)

    added = []
    try:
        for name, props in targets.items():
            block = keys.key_blocks[name]
            driver = block.driver_add("value").driver
            added.append(block)
            driver.type = 'MAX' if len(props) == 2 else 'AVERAGE'
            for prop in props:
                var = driver.variables.new()
                var.name = prop.replace(".", "_")
                var.type = 'SINGLE_PROP'
                var.targets[0].id = rig
                var.targets[0].data_path = face.path_from_id() + f'["{prop}"]'
        keys.update_tag()
    except Exception:
        for block in added:
            block.driver_remove("value")
        raise
    return dict(plan)
