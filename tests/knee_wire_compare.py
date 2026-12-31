"""Render the measured right knee with original polygon edges and depth testing.

    py -3 -B -X utf8 tests/knee_wire_compare.py

The standing column uses the actual rest mesh. The other columns use the
captured FK meshes, including pose-specific tessellation when available.
"""
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parents[1] / "work" / "mmd" / "knee"
ANGLES = (None, 90, 130)
WIDTH, HEIGHT, SS = 544, 622, 3
PAD, LABEL, TOP = 42, 188, 188
BG, RULE, WHITE = "#3c4250", "#57606e", "#f3f7fa"
OLD, NEW = (193, 203, 217), (160, 224, 216)
# Same oblique side view for all six cells. The right leg mirrors the left.
COS = np.sqrt(1 - .24**2)
VIEW = np.array([[-.24, COS, 0.], [0., 0., -1.], [-COS, -.24, 0.]])


def capture(tag, cut_height):
    with np.load(HERE / f"{tag}.npz", allow_pickle=False) as data:
        rest, edges = data["rest"], data["edges"]
        angles, joints, poses = data["angles"], data["joints"], data["vertices"]
        triangles = data["tri"]
        pose_tri = data.get("pose_tri")
    # Use both original cut rings in every pose, including the raised hinge.
    inside = (np.abs(rest[:, 2] - cut_height) < .255) & (rest[:, 0] < 0)
    real = {tuple(sorted(edge)) for edge in edges}
    result = []
    for angle in ANGLES:
        if angle is None:
            xyz, faces = rest, triangles
        else:
            i, = np.flatnonzero(np.isclose(angles, angle))
            limbs = np.diff(joints[i], axis=0)
            a, b = limbs / np.linalg.norm(limbs, axis=1, keepdims=True)
            measured = np.degrees(np.arccos(np.clip(a @ b, -1., 1.)))
            if abs(angle - measured) > .05:
                raise ValueError(f"{tag}: expected {angle}°, measured {measured}°")
            xyz = poses[i]
            faces = triangles if pose_tri is None else pose_tri[i]
        faces = faces[inside[faces].all(axis=1)]
        # For barycentric coordinate k, use the side opposite vertex k.
        sides = np.sort(faces[:, [[1, 2], [2, 0], [0, 1]]], axis=-1)
        wire = np.array([[tuple(edge) in real for edge in row] for row in sides])
        # Reunite each pair only for flat polygon lighting. Keep the two
        # measured triangles intact for projection, occlusion and outlines.
        diagonals, pair, counts = np.unique(
            sides[~wire], axis=0, return_inverse=True, return_counts=True)
        if np.any(counts != 2) or np.any(wire.sum(axis=1) < 2):
            raise ValueError(f"{tag}: a crop boundary splits a polygon")
        points = xyz[faces] @ VIEW.T
        a, b, c = points.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        quad = np.zeros((len(diagonals), 3))
        halves = np.flatnonzero((~wire).any(axis=1))
        np.add.at(quad, pair.ravel(), normals[halves])
        normals[halves] = quad[pair.ravel()]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        normals[normals[:, 2] < 0] *= -1
        result.append((points, wire, normals))
        print(tag, angle or "rest", len(faces), "triangles,",
              len(np.unique(sides[wire], axis=0)), "mesh edges")
    return result


def render(geometry, center, scale, tone):
    """Z-test each subpixel, measuring wire coverage only on its nearest face."""
    points, wire, normals = geometry
    width, height = WIDTH * SS, HEIGHT * SS
    screen = points * (scale * SS)
    screen[:, :, :2] += np.array([width, height]) / 2 - .5 - center * (scale * SS)
    image = Image.new("RGB", (width, height), BG)
    rgb = np.array(image)
    depth = np.full((height, width), -np.inf)
    for (a, b, c), visible, (nx, ny, nz) in zip(screen, wire, normals):
        x0, y0 = np.ceil(np.minimum(np.minimum(a, b), c)[:2]).astype(int)
        x1, y1 = np.floor(np.maximum(np.maximum(a, b), c)[:2]).astype(int) + 1
        if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
            raise ValueError("Camera would clip a face")
        ux, uy, uz = u = b - a
        vx, vy, vz = v = c - a
        det = ux * vy - uy * vx
        if abs(det) < 1e-9:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        s = ((x - a[0]) * vy - (y - a[1]) * vx) / det
        t = ((y - a[1]) * ux - (x - a[0]) * uy) / det
        r = 1 - s - t
        z = a[2] + s * uz + t * vz
        roi = np.s_[y0:y1, x0:x1]
        keep = (r >= -1.e-9) & (s >= -1.e-9) & (t >= -1.e-9) & (z > depth[roi])
        if not keep.any():
            continue
        depth[roi][keep] = z[keep]
        diffuse = max(0., -.28 * nx - .46 * ny + .84 * nz)
        value = .60 + .40 * diffuse + .07 * nz - .06 * ny
        colors = np.asarray(tone) * value
        # Signed distance to a projected edge is barycentric weight × altitude.
        # Tessellation diagonals take part in occlusion but never in the ink.
        lengths = np.hypot([ux - vx, vx, ux], [uy - vy, vy, uy])
        distance = np.full(keep.sum(), np.inf)
        for weight, length, enabled in zip((r, s, t), lengths, visible):
            if enabled:
                distance = np.minimum(distance, weight[keep] * (abs(det) / length))
        ink = np.clip(.76 * SS + .5 - distance, 0, 1)[:, None]
        rgb[roi][keep] = np.rint(colors * (1 - ink) + (22, 39, 49) * ink)
    return Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def main():
    with np.load(HERE / "before.npz", allow_pickle=False) as old:
        cut_height = old["rest_joints"][1, 2]
    rows = [capture(name, cut_height) for name in ("before", "candidate")]
    # Preserve world scale and translation between versions. Center each
    # column on the union of both captures, never on individual silhouettes.
    bounds = []
    for col in zip(*rows):
        xy = np.concatenate([points[:, :, :2] for points, _, _ in col]).reshape(-1, 2)
        bounds.append((xy.min(axis=0), xy.max(axis=0)))
    scale = min(np.min(([WIDTH, HEIGHT] - np.array([64, 64])) / (hi - lo))
                for lo, hi in bounds)
    w, h = PAD * 2 + LABEL + WIDTH * 3, TOP + 2 * HEIGHT + 20
    page = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(page)
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

    def text(x, y, msg, size, color=WHITE, anchor="lm", bold=False):
        path = fonts / ("msyhbd.ttc" if bold else "msyh.ttc")
        face = ImageFont.truetype(str(path), size)
        draw.text((x, y), msg, font=face, fill=color, anchor=anchor)

    text(PAD, 55, "右膝线框对照", 43, bold=True)
    text(w - PAD, 57, "桑多涅  /  袜层    ·    同机位等比例", 26, OLD, "rm")
    draw.line((PAD, 108, w - PAD, 108), RULE, 2)
    for j, label in enumerate(("站姿", "90°", "130°")):
        x = PAD + LABEL + j * WIDTH
        text(x + WIDTH // 2, 160, label, 35, anchor="mm", bold=True)
        lo, hi = bounds[j]
        for i, color in enumerate((OLD, NEW)):
            panel = render(rows[i][j], (lo + hi) / 2, scale, color)
            page.paste(panel, (x, TOP + i * HEIGHT))
    for i, (version, label, color) in enumerate((("0.2", "旧版", OLD), ("0.3", "新环线", NEW))):
        center = TOP + (i + .5) * HEIGHT
        text(PAD, center - 28, version, 45, color, bold=True)
        text(PAD, center + 33, label, 31, WHITE, bold=True)
    draw.line((PAD, TOP + HEIGHT, w - PAD, TOP + HEIGHT), RULE, 2)
    path = HERE / "wire_compare.png"
    page.save(path)
    print(path, page.size)


if __name__ == "__main__":
    main()
