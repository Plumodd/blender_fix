"""Render measured knee samples with the Max viewer's original software rasterizer.

Run from the project with py -3 -B -X utf8 tests/knee_panels.py.
No image inputs, interpolation between poses, or mesh smoothing are used.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from knee_compare_max import LAB, SOCK, WORK, flexion, from_probe, side, unit  # noqa: E402

HERE = WORK / "knee"
ADDED = (90, 115, 120, 130)
WIDTH, HEIGHT = 532, 506
SPAN, CX, CY = .735, .18, -.018  # In units of a rest shin length.
SS = 2
TILT = 25.
PAD, LABEL, GAP = 50, 261, 10
TOP, FOOT = 236, 102
INK, SOFT, ACCENT = "#132f38", "#486069", "#007168"


def orthographic(rest, tri, initial, pose, joints, cm):
    """Use the same camera relative to the actual hip-knee-ankle plane."""
    ids, inverse = np.unique(tri, return_inverse=True)
    tri = inverse.reshape(-1, 3)
    vertices = pose[ids]
    thigh = unit(joints[0] - joints[1])
    shin = unit(joints[2] - joints[1])
    axis = unit(np.cross(shin, thigh))
    if axis[0] <= 0:
        raise ValueError("Unexpected knee orientation in right leg capture")
    pivot, frame = side.camera(axis, {"hinge": joints[1], "proximal": joints[0]}, TILT, 0., "R")
    factor = cm / np.linalg.norm(initial[2] - initial[1])
    xyz = (vertices - pivot) @ frame.T * factor
    normals = side.core.smooth_normals(rest[ids], vertices, tri) @ frame.T
    a, b, c = xyz[tri].transpose(1, 0, 2)
    flat = side.core.normalized(np.cross(b - a, c - a))
    geometry = xyz, tri, normals, flat
    scale = WIDTH * SS / (SPAN * cm)
    pixels = side.raster(geometry, WIDTH * SS, HEIGHT * SS, scale, CX * cm, CY * cm)
    return side.shade(geometry, pixels, SS, False, scale)


def read_blender(tag):
    with np.load(HERE / f"{tag}.npz", allow_pickle=False) as sample:
        data = dict(sample)
    data["measured"] = np.array([flexion(j) for j in data["joints"]])
    if not np.allclose(data["measured"], data["angles"], atol=.05):
        raise ValueError(f"{tag}: measured joint angles do not match capture labels")
    return data


def column(source, captures, added):
    _, r, pose, rotation = source.shot("R", added)
    _, _, state, _ = side.core.probe.state(source.folder / f"R_knee_{added}.joint")
    initial, joints = from_probe(r), from_probe(state)
    measured = flexion(joints)
    if abs(measured - rotation - flexion(initial)) > .01:
        raise ValueError("Max bone rotation and measured hip/knee/ankle angle disagree")
    subset = source.local_faces("R", added, r, SOCK, coverage=.70)
    cm = np.linalg.norm(initial[2] - initial[1])
    panels = []
    for capture in captures:
        index = int(np.argmin(np.abs(capture["measured"] - measured)))
        if abs(capture["measured"][index] - measured) > .01:
            raise ValueError(f"Missing directly measured Blender capture at {measured:.4f}°")
        triangles = capture["pose_tri"][index] if "pose_tri" in capture else capture["tri"]
        panels.append(orthographic(capture["rest"], triangles, capture["rest_joints"],
                                   capture["vertices"][index], capture["joints"][index], cm))
    panels.append(orthographic(source.rest, source.faces[subset, :3], initial, pose, joints, cm))
    print(f"3ds Max +{added}°   实际屈膝 {measured:.5f}°   两个 Blender 样本匹配", flush=True)
    return panels, measured, cm


def main():
    source = side.Source(LAB / "v5deep" / "桑多涅")
    captures = [read_blender(tag) for tag in ("before", "candidate")]
    w = 2 * PAD + LABEL + WIDTH * len(ADDED) + GAP * (len(ADDED) - 1)
    h = TOP + HEIGHT * 3 + 2 * GAP + FOOT
    page = Image.new("RGB", (w, h), "#f2f5f4")
    draw = ImageDraw.Draw(page)

    def text(x, y, msg, size, color=INK, anchor="lm", bold=False):
        draw.text((x, y), msg, font=side.font(size, bold), fill=color, anchor=anchor)

    text(PAD, 55, "右膝屈曲对照", 49, bold=True)
    text(w-PAD, 58, "桑多涅   /   袜层   ·   正交侧视", 31, SOFT, "rm")
    draw.line((PAD, 111, w-PAD, 111), "#b7cbc9", 2)
    text(PAD, 151, "实际屈膝", 29, bold=True)
    text(PAD, 200, "Max 附加旋转", 25, SOFT)
    labels = (("插件 0.2.0", "原版"), ("插件 0.3.0", "新版"), ("Max 修形 V5", "参考"))
    for i, (version, desc) in enumerate(labels):
        center = TOP + (HEIGHT + GAP) * i + HEIGHT // 2
        if i:
            draw.line((PAD, center-HEIGHT//2-GAP//2, PAD+LABEL-35, center-HEIGHT//2-GAP//2),
                      "#cadad7", 2)
        text(PAD, center-28, desc, 38, ACCENT if i == 1 else INK, bold=True)
        text(PAD, center+30, version, 30, SOFT)
    for j, added in enumerate(ADDED):
        images, angle, cm = column(source, captures, added)
        x = PAD + LABEL + j * (WIDTH + GAP)
        text(x + WIDTH // 2, 151, f"{angle:.2f}°", 42, INK, "mm", True)
        text(x + WIDTH // 2, 201, f"+{added}°", 28, SOFT, "mm")
        for i, image in enumerate(images):
            page.paste(image, (x, TOP + i * (HEIGHT + GAP)))
    text(PAD, h-53, "按各自髋膝踝平面正交侧视，统一静止胫骨长度。白模光照使用实测三角面重算法线。", 26, SOFT)
    end = w - PAD - 111
    start = end - round(WIDTH * 5. / (SPAN * cm))
    draw.line((start, h-61, start, h-48, end, h-48, end, h-61), INK, 3)
    text(start-24, h-54, "Max 标尺", 24, SOFT, "rm")
    text(end+16, h-54, "5 cm", 27)
    path = HERE / "side.png"
    page.save(path)
    print(path, page.size)


if __name__ == "__main__":
    main()
