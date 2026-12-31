"""Produce a local, fully unrigged GLB fixture. Run with system Python + NumPy/Pillow.

The GLB contains positions, normals, base-colour maps, UVs and vertex morphs.
Only the evaluation sidecar under work/ can see the artist's skeleton and skin.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SIBLING = ROOT.parent / "mmd2max"
OUT = ROOT / "MMD实测" / "GLB"
REF = ROOT / "work" / "mmd" / "reference"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SIBLING))
from mmd2max.pmx import load_pmx


class Glb:
    def __init__(self):
        self.bin = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "Character Fit local evaluation"},
            "buffers": [], "bufferViews": [], "accessors": [],
            "textures": [], "images": [], "materials": [], "meshes": [],
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [],
        }

    def view(self, raw, target=None):
        self.bin += bytes(-len(self.bin) % 4)
        item = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw))
        if target:
            item["target"] = target
        self.bin.extend(raw)
        self.doc["bufferViews"].append(item)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, array, kind, position=False, sparse=False):
        indices = kind == "SCALAR"
        a = np.ascontiguousarray(array, dtype="<u4" if indices else "<f4")
        record = dict(componentType=5125 if indices else 5126, count=len(a), type=kind)
        if position:
            record.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        if sparse:
            used = np.flatnonzero(np.any(a != 0., axis=1)).astype("<u4")
            if len(used):
                record["sparse"] = dict(count=len(used),
                    indices=dict(bufferView=self.view(used.tobytes()), componentType=5125),
                    values=dict(bufferView=self.view(a[used].tobytes())))
        else:
            record["bufferView"] = self.view(a.tobytes(), 34963 if indices else 34962)
        self.doc["accessors"].append(record)
        return len(self.doc["accessors"]) - 1

    def image(self, path):
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            alpha = im.getchannel("A").getextrema() if "A" in im.mode else (255, 255)
            if im.format not in ("PNG", "JPEG"):
                stream = io.BytesIO()
                im.save(stream, format="PNG")
                raw = stream.getvalue()
            mime = "image/jpeg" if im.format == "JPEG" else "image/png"
        self.doc["images"].append(dict(name=path.stem, bufferView=self.view(raw), mimeType=mime))
        slot = len(self.doc["textures"])
        self.doc["textures"].append(dict(source=slot))
        return slot, alpha

    def encode(self):
        self.doc["buffers"] = [dict(byteLength=len(self.bin))]
        self.bin.extend(bytes(-len(self.bin) % 4))
        data = json.dumps(self.doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        data += b" " * (-len(data) % 4)
        return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(self.bin), len(data), b"JSON")
                + data + struct.pack("<I4s", len(self.bin), b"BIN\0") + self.bin)


def convert(src, output, overwrite=False):
    src = src.resolve()
    model = load_pmx(src)
    path = output / (src.stem + ".glb")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    REF.mkdir(parents=True, exist_ok=True)
    vertices = model.vertices
    # Blender's glTF importer applies x, -z, y. Reversing triangle order accounts
    # for the reflection converting the PMX left-handed coordinate system.
    scale = np.array([.1, .1, -.1])
    coord = np.array([v.position for v in vertices]) * scale
    normal = np.array([v.normal for v in vertices]) * np.sign(scale)
    normal[np.linalg.norm(normal, axis=1) < 1.e-8] = [0., 1., 0.]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    uv = np.array([v.uv for v in vertices])
    faces = np.asarray(model.faces, dtype=np.uint32)[:, [0, 2, 1]]
    shapes = [mo for mo in model.morphs if mo.morph_type == 1 and mo.items]
    deltas = np.zeros((len(shapes), len(coord), 3), dtype=np.float32)
    for i, shape in enumerate(shapes):
        rows, offsets = zip(*shape.items)
        np.add.at(deltas[i], list(rows), np.array(offsets) * scale)
    glb = Glb()
    doc = glb.doc
    primitives = []
    mat_names, seen_images, order = [], {}, []
    offset = 0
    for m in model.materials:
        count = m.index_count // 3
        if count == 0:
            continue
        subset = faces[offset:offset + count]
        offset += count
        ids, local = np.unique(subset.ravel(), return_inverse=True)
        order.append(ids)
        pbr = dict(baseColorFactor=np.clip(m.diffuse, 0., 1.).tolist(),
                   metallicFactor=0., roughnessFactor=.83)
        material = dict(name=m.name, pbrMetallicRoughness=pbr,
                        doubleSided=bool(m.draw_flags & 1))
        alpha = (255, 255)
        if m.texture_index >= 0:
            file = (src.parent / model.textures[m.texture_index].replace(chr(92), "/")).resolve()
            if not file.is_relative_to(src.parent) or not file.is_file():
                raise ValueError(f"Invalid model-local texture: {file.name}")
            if file not in seen_images:
                seen_images[file] = glb.image(file)
            image, alpha = seen_images[file]
            pbr["baseColorTexture"] = dict(index=image)
        if m.diffuse[3] < .999 or alpha[0] != 255:
            material["alphaMode"] = "BLEND"
        attributes = dict(POSITION=glb.accessor(coord[ids], "VEC3", position=True),
                          NORMAL=glb.accessor(normal[ids], "VEC3"),
                          TEXCOORD_0=glb.accessor(uv[ids], "VEC2"))
        primitive = dict(attributes=attributes, indices=glb.accessor(local, "SCALAR"),
                         material=len(doc["materials"]), mode=4)
        if shapes:
            primitive["targets"] = [
                {"POSITION": glb.accessor(delta[ids], "VEC3", position=True, sparse=True)}
                for delta in deltas]
        primitives.append(primitive)
        doc["materials"].append(material)
        mat_names.append(m.name)
    assert offset == len(faces)
    mesh = dict(name=src.stem, primitives=primitives)
    if shapes:
        mesh.update(weights=[0.] * len(shapes), extras=dict(targetNames=[s.name for s in shapes]))
    doc["meshes"].append(mesh)
    doc["nodes"].append(dict(mesh=0, name=src.stem))
    assert "skins" not in doc and "animations" not in doc
    encoded = glb.encode()
    path.write_bytes(encoded)
    order = np.concatenate(order)
    # Only evaluation scripts use the following reference data. Material splits
    # duplicate shared vertices exactly as in Blender's unmerged glTF import.
    indices = np.full((len(vertices), 4), -1, dtype=np.int32)
    masses = np.zeros((len(vertices), 4), dtype=np.float32)
    for i, vertex in enumerate(vertices):
        for j, (bone, weight) in enumerate(vertex.weights):
            indices[i, j], masses[i, j] = bone, weight
    ref = dict(points=np.array([v.position for v in vertices])[:, [0, 2, 1]] * .1,
               uv=uv, order=order, faces=faces, delta=deltas[:, :, [0, 2, 1]] * [1., -1., 1.],
               targets=[s.name for s in shapes], names=[b.name for b in model.bones],
               bones=np.array([b.position for b in model.bones])[:, [0, 2, 1]] * .1,
               parent=[b.parent_index for b in model.bones], indices=indices, weights=masses)
    np.savez_compressed(REF / f"{src.stem}.npz", **ref)
    info = dict(name=src.stem, pmx_vertices=len(vertices), glb_vertices=len(order),
                triangles=len(faces), materials=len(mat_names), images=len(seen_images),
                morphs=len(shapes), skipped_nonvertex_morphs=len(model.morphs) - len(shapes),
                pmx_bones=len(model.bones), rigid_bodies=len(model.rigid_bodies), joints=len(model.joints),
                glb_bones=0, glb_size=len(encoded), sha256=hashlib.sha256(encoded).hexdigest(),
                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    (REF / f"{src.stem}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for source in args.sources:
        convert(source, args.output, args.overwrite)
