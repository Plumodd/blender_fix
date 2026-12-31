"""Read-only release audit. Run with py -3 tests/release_check.py [--version 0.4.0].

No Blender, add-on import, extraction, launcher execution, or network access.
The offline check examines static references and the report's gallery convention.
"""
import argparse
import ast
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "MMD实测"
REFERENCE = ROOT / "work/mmd/reference"
PLUGIN = ROOT / "character_fit"
LOCAL = SAMPLES / "local"
RESOURCES = {"CREDITS.txt", "hm08.npz"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(label, actual, expected):
    actual = list(actual)
    names = set(actual)
    require(len(names) == len(actual), f"{label}: duplicate entries")
    require(names == expected, f"{label}: missing {sorted(expected - names)}, "
                               f"unexpected {sorted(names - expected)}")


def source_files():
    # Derive the manifest independently of the packager's import traversal.
    names = {p.name for p in PLUGIN.glob("*.py")} | RESOURCES
    return {f"character_fit/{name}": PLUGIN / name for name in names}


def check_zip(version):
    dest = ROOT / "releases" / version / f"CharacterFit-{version}.zip"
    files = source_files()
    with ZipFile(dest) as archive:
        inventory(dest.name, archive.namelist(), set(files))
        for name, source in sorted(files.items()):
            # Reading every member also verifies its ZIP CRC.
            require(archive.read(name) == source.read_bytes(), f"ZIP differs from source: {name}")
        tree = ast.parse(archive.read("character_fit/__init__.py"))
        metadata = [ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "bl_info" for t in node.targets)]
        require(len(metadata) == 1 and tuple(map(int, version.split("."))) == metadata[0]["version"],
                f"bl_info version differs from {version}")
    return f"{dest.name}, {len(files)} source files, only generic template and credits as resources"


def check_local():
    files = source_files()
    files["session.py"] = ROOT / "tools/local_session.py"
    inventory("local", (p.relative_to(LOCAL).as_posix() for p in LOCAL.rglob("*")
                        if p.is_file() and not (p.parent.name == "__pycache__" and p.suffix == ".pyc")),
              set(files))
    different = [name for name, src in sorted(files.items())
                 if (LOCAL / name).read_bytes() != src.read_bytes()]
    require(not different, f"local differs from source: {different}")
    return f"{len(files) - 1} add-on files and session.py match"


def check_glbs():
    refs = sorted(REFERENCE.glob("*.json"))
    require(len(refs) == 3, f"Expected 3 reference records, found {len(refs)}")
    inventory("GLB", (p.stem for p in (SAMPLES / "GLB").glob("*.glb")), {p.stem for p in refs})
    for path in refs:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        glb = SAMPLES / "GLB" / (path.stem + ".glb")
        require(record["name"] == path.stem and record["glb_size"] == glb.stat().st_size
                and record["sha256"] == hashlib.sha256(glb.read_bytes()).hexdigest(),
                f"GLB identity, size or SHA-256 mismatch: {glb.name}")
    return "3 original GLBs match reference sizes and SHA-256"


def check_launchers():
    names = {p.stem for p in REFERENCE.glob("*.json")}
    require(len(names) == 3, "Expected three sample names")
    require((LOCAL / "session.py").is_file(), "Missing local/session.py")
    # Compare the entire command, including argument order and quoting. Never run it.
    header = ["@echo off", "setlocal DisableDelayedExpansion",
              r'set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 4.5\blender.exe"',
              'if not exist "%BLENDER%" set "BLENDER=blender.exe"']
    start = 'start "" "%BLENDER%" --factory-startup --disable-autoexec '
    session = r'--python "%~dp0..\local\session.py"'
    for group, suffix, args in (
        ("GLB", ".glb", session + ' -- --cf-import-glb "%~dpn0.glb"'),
        ("绑定结果", ".blend", '"%~dpn0.blend" ' + session),
        ("静态服装", ".blend", '"%~dpn0.blend" ' + session),
    ):
        folder = SAMPLES / group
        inventory(group, (p.stem for p in folder.glob("*.cmd")), names)
        for name in sorted(names):
            cmd = folder / (name + ".cmd")
            sample = cmd.with_suffix(suffix)
            require(sample.is_file() and sample.stat().st_size, f"Missing or empty: {sample}")
            require(cmd.read_text(encoding="ascii").splitlines() == header + [start + args],
                    f"Unexpected launcher command: {cmd}")
    return "9 launchers target sibling assets and local/session.py"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = set()
        self.ids = set()
        self.gallery_button = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        require(tag != "base" and (attr.get("http-equiv") or "").lower() != "refresh",
                "Offline pages must not redirect or override their base URL")
        if "id" in attr:
            self.ids.add(attr["id"])
        for key, value in attrs:
            if key in {"href", "xlink:href", "src", "poster", "action", "data", "background"}:
                self.urls.add(value or "")
            if key == "srcset" and value:
                self.urls.update(item.strip().split()[0] for item in value.split(",") if item.strip())
        if tag == "button" and "data-text" in attr:
            self.gallery_button = True

    def handle_data(self, data):
        if self.gallery_button and data.strip():
            self.urls.add(f"对照图/{data.strip()}.png")

    def handle_endtag(self, tag):
        if tag == "button":
            self.gallery_button = False


def check_html(version):
    report = SAMPLES / "实测报告.html"
    stationary = SAMPLES / "静态服装实测.html"
    queue = set(SAMPLES.glob("*.html")) | {report, stationary}
    pages, fragments, linked = {}, [], set()
    while queue:
        page = queue.pop()
        source = page.read_text(encoding="utf-8-sig")
        require(source.strip(), f"Empty file: {page}")
        require(not re.search(r"(?i)(?:https?|wss?|ftp)://|['\"]//[a-z0-9.-]+\."
                              r"|\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|"
                              r"importScripts|import)\s*\(|@import\b", source),
                f"Remote URL or external loader in {page}")
        links = Links()
        if page.suffix.lower() in {".html", ".htm"}:
            links.feed(source)
            links.close()
        pages[page] = links.ids
        for value in re.findall(r"(?i)\burl\(\s*([^)]*?)\s*\)", source):
            links.urls.add(value.strip("'\""))
        if page == stationary:
            require(f"Character Fit {version}" in source, f"Stale report, expected {version}")
            require({"静态服装数据.json", "静态版双腿测试.json", "实测报告.html"} <= links.urls,
                    "Missing static data or baseline")
        if page == report:
            require("Character Fit 0.3.0" in source, "The earlier knee benchmark must be labelled 0.3.0")
            require({"膝盖互动对照.html", "实测数据.json"} <= links.urls,
                    "Report missing interactive comparison or data link")
        for url in sorted(links.urls):
            ref = urlsplit(url.strip())
            path = unquote(ref.path).replace("\\", "/")
            require(url.strip() and not (ref.scheme or ref.netloc or path.startswith("/") or ":" in path),
                    f"Non-relative link in {page.name}: {url}")
            dest = (page.parent / path).resolve() if path else page
            require(SAMPLES in dest.parents and dest.is_file() and dest.stat().st_size,
                    f"Broken or out-of-folder link in {page.name}: {url}")
            linked.add(dest)
            if dest.suffix.lower() in {".html", ".htm", ".css", ".js", ".mjs"} and dest not in pages:
                queue.add(dest)
            if ref.fragment and dest.suffix.lower() in {".html", ".htm"}:
                fragments.append((dest, unquote(ref.fragment)))
    for page, anchor in fragments:
        require(anchor in pages[page], f"Missing anchor {page.name}#{anchor}")
    return f"{len(pages)} offline pages/scripts/styles, {len(linked)} linked files"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="0.4.0")
    version = parser.parse_args().version
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        parser.error("Expected --version X.Y.Z")
    failed = False
    for label, check in [("ZIP", lambda: check_zip(version)), ("local", check_local),
                         ("GLB", check_glbs), ("CMD", check_launchers),
                         ("HTML", lambda: check_html(version))]:
        try:
            print(f"[OK] {label}: {check()}")
        except (OSError, BadZipFile, KeyError, ValueError, SyntaxError, TypeError, RuntimeError) as exc:
            print(f"[FAIL] {label}: {exc}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
