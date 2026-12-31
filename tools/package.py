"""Build a versioned plug-in release and launchers for available local samples."""
import ast
from pathlib import Path
import shutil
import zipfile


def _plugin_files(plugin):
    """Follow package-local imports, leaving fixtures and scratch files out."""
    files = {plugin / "hm08.npz", plugin / "CREDITS.txt"}
    pending = [plugin / "__init__.py"]
    while pending:
        path = pending.pop()
        if path in files:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = [node.module] if node.module else [alias.name for alias in node.names]
                pending.extend(plugin / (name + ".py") for name in names if name != "bl_info")
        files.add(path)
    return sorted(files)


def _version(plugin):
    tree = ast.parse((plugin / "__init__.py").read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(key, ast.Name) and key.id == "bl_info" for key in node.targets):
            parts = ast.literal_eval(node.value)["version"]
            if len(parts) == 3 and all(type(v) is int and v >= 0 for v in parts):
                return ".".join(map(str, parts))
    raise ValueError("Missing three-part bl_info version")


def _launcher(sample):
    args = r'--python "%~dp0..\local\session.py"'
    if sample.suffix.lower() == ".glb":
        args += r' -- --cf-import-glb "%~dpn0.glb"'
    else:
        args = r'"%~dpn0.blend" ' + args
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        r'set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 4.5\blender.exe"',
        'if not exist "%BLENDER%" set "BLENDER=blender.exe"',
        'start "" "%BLENDER%" --factory-startup --disable-autoexec ' + args,
    ]
    sample.with_suffix(".cmd").write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))


def package(root):
    plugin = root / "character_fit"
    version = _version(plugin)
    files = _plugin_files(plugin)
    release = root / "releases" / version
    release.mkdir(parents=True, exist_ok=True)
    dest = release / f"CharacterFit-{version}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    shutil.copyfile(root / "README.md", release / "README.md")
    samples = root / "MMD实测"
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() or archive.namelist() != [f.relative_to(root).as_posix() for f in files]:
            raise ValueError(f"Failed archive check: {dest}")
        if samples.is_dir():
            archive.extractall(samples / "local")
            shutil.copyfile(root / "tools/local_session.py", samples / "local/session.py")
            for group, pattern in (("GLB", "*.glb"), ("绑定结果", "*.blend"), ("静态服装", "*.blend")):
                for sample in (samples / group).glob(pattern):
                    if sample.is_file():
                        _launcher(sample)
    print(f"Packaged {len(files)} add-on files in {dest}")
    return dest


if __name__ == "__main__":
    package(Path(__file__).resolve().parents[1])
