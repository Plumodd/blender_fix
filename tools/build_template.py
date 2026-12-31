"""Build the offline HM08 template. This maintenance script is never run by the add-on."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVISION = "a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
ORIGIN = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{REVISION}/makehuman/data/"
HASHES = {
    "3dobjs/base.obj": "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
    "rigs/default.mhskel": "99f179bce0aa850b45d4191a1d0d234c5851f881c057439470ded3bddf729a24",
    "rigs/default_weights.mhw": "0f3641d651ae3d00ad6b4ccee43142edb109d3bd909d27d9e4139ef1beed8625",
}


def read(name):
    cached = ROOT / "work" / Path(name).name
    data = cached.read_bytes() if cached.exists() else urlopen(ORIGIN + name, timeout=40).read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected contents for {name}")
    return data.decode("utf8")


def build():
    obj, skel, skin = map(read, HASHES)
    skel, skin = json.loads(skel), json.loads(skin)
    assert skel["license"] == skin["license"] == "CC0" and "CC0" in obj[:200]
    v, uv, f, u = [], [], [], []
    group = None
    for line in obj.splitlines():
        if line.startswith("v "):
            x, y, z = map(float, line.split()[1:])
            v.append((x, -z, y))
        elif line.startswith("vt "):
            uv.append(tuple(map(float, line.split()[1:3])))
        elif line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("f ") and group == "body":
            face, tex = zip(*(tuple(int(i) - 1 for i in s.split("/")[:2]) for s in line.split()[1:]))
            f.append(face)
            u.extend(tex)
    n = max(max(face) for face in f) + 1
    assert n == 13380 and np.shape(f) == (13378, 4)
    v = np.array(v)
    v[:, 2] -= v[:n, 2].min()
    v *= 1.7 / v[:n, 2].max()
    names = list(skel["bones"])
    bones, weights = [], []
    for k, b in skel["bones"].items():
        bones.append([v[skel["joints"][b[end]]].mean(axis=0) for end in ("head", "tail")])
        weights.extend((i, names.index(k), w) for i, w in skin["weights"].get(k, []) if i < n and w > 0)
    wi, wb, wv = np.asarray(weights).T
    assert len(set(wi)) == n
    file = ROOT / "character_fit" / "hm08.npz"
    np.savez_compressed(file, coords=v[:n].astype("f4"), faces=np.array(f, "i4"),
                        uv=np.array(uv, "f4")[u], names=names, bones=np.array(bones, "f4"),
                        wi=wi.astype("i4"), wb=wb.astype("i4"), wv=wv.astype("f4"))
    print(file, file.stat().st_size)


if __name__ == "__main__":
    build()
