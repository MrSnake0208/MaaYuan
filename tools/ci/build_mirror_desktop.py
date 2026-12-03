"""Build the full, safe-to-overlay payload for the old desktop Mirror updater."""

import argparse
import json
import os
import stat
import sys
import tarfile
import unicodedata
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci.release_meta import SEMVER_TAG
from upgrade_desktop import UpgradeError, archive_path, user_file, walk_error

MAC = "macos-aarch64"
WIN = "win-x86_64"
MARKER = "MaaYuan.MirrorBootstrap"
FIRST_UPGRADE_TOOLS = {"maayuan 升级助手.app", "maayuan 升级助手.exe"}


def key(path):
    return unicodedata.normalize("NFC", path.as_posix()).casefold()


def retained(relative):
    # Leave the old interpreter and installed wheels intact; the new Agent never uses them.
    return user_file(relative) or relative.parts[0].casefold() in FIRST_UPGRADE_TOOLS | {"python"}


def platform_files(platform):
    host, interpreter, rid, native = (
        ("MaaYuan", "python-runtime/bin/python3", "osx-arm64", "libMaaFramework.dylib") if platform == MAC else
        ("MaaYuan.exe", "python-runtime/python.exe", "win-x64", "MaaFramework.dll")
    )
    required = {"interface.json", "MFAAvalonia.dll", "MFAAvalonia.deps.json", "libs/MFAAvalonia.Core.dll",
                host, interpreter, f"runtimes/{rid}/native/{native}", "agent/main.py", "requirements.txt",
                "resource/base/model/ocr/rec.onnx", "resource/zh_tw/model/ocr/rec.onnx"}
    if platform == MAC:
        required.add("MFAUpdater")
    return rid, required


def describe(interface, deps, platform):
    version = interface["version"]
    rid, _ = platform_files(platform)
    if (not isinstance(version, str) or not SEMVER_TAG.fullmatch(version)
            or deps["runtimeTarget"]["name"].rsplit("/", 1)[-1] != rid):
        raise ValueError("interface 版本或 GUI 平台不匹配。")
    return version


def index(paths):
    result = {}
    for path in paths:
        normalized = key(path)
        if normalized in result:
            raise ValueError(f"包内存在同名路径：{path}")
        result[normalized] = path
    return result


def prior_snapshot(path, platform):
    with (zipfile.ZipFile(path) if platform == WIN else tarfile.open(path, "r:gz")) as archive:
        if platform == WIN:
            files = index(archive_path(item.filename) for item in archive.infolist() if not item.is_dir())
            read = lambda name: json.loads(archive.read(files[name].as_posix()))
        else:
            names = {archive_path(item.name): item for item in archive if not item.isdir()}
            files = index(names)
            read = lambda name: json.load(archive.extractfile(names[files[name]]))
        version = describe(read("interface.json"), read("mfaavalonia.deps.json"), platform)
    return version, files


def payload_paths(install):
    for parent, dirs, files in os.walk(install, onerror=walk_error):
        parent = Path(parent)
        for name in dirs + files:
            path = parent / name
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"Mirror 包内只允许普通文件：{path.relative_to(install)}")
            if name in files:
                relative = archive_path(path.relative_to(install).as_posix())
                if not retained(relative):
                    if not path.is_file():
                        raise ValueError(f"Mirror 包内只允许普通文件：{relative}")
                    yield relative


def build(install, baselines, platform, output):
    files = index(payload_paths(install))
    version = describe(json.loads((install / "interface.json").read_bytes()),
                       json.loads((install / "MFAAvalonia.deps.json").read_bytes()), platform)
    _, required = platform_files(platform)
    if required - {path.as_posix() for path in files.values()}:
        raise ValueError("Mirror 更新包缺少完整 GUI、Python、Agent 或资源。")
    if {"changes.json", MARKER.casefold()}.intersection(files):
        raise ValueError("请从未运行过的整包组装目录构建 Mirror 包。")
    paths_to_remove = {}
    for old in baselines:
        old_version, old_files = prior_snapshot(old, platform)
        if old_version == version:
            raise ValueError("Mirror 迁移包需要新的版本号。")
        for normalized, path in old_files.items():
            if normalized not in files and not retained(path):
                paths_to_remove[normalized] = path
        print(f"旧版快照 {old_version}：{len(old_files)} 个已发行文件")
    # The old client copies the entire payload; the manifest only removes obsolete files.
    changes = {"deleted": sorted(path.as_posix() for path in paths_to_remove.values())}
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for relative in sorted(files.values()):
            archive.write(install / relative, relative.as_posix())
        archive.writestr("changes.json", json.dumps(changes, ensure_ascii=False))
        if platform == MAC:
            archive.writestr(MARKER, "1\n")
    print(f"{platform} {version}：覆盖 {len(files)} 个发行文件，移除 {len(changes['deleted'])} 个已知旧发行文件")


def verify(package, platform, version):
    with zipfile.ZipFile(package) as archive:
        items = archive.infolist()
        if any(not item.is_dir() and stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG) for item in items):
            raise ValueError("Mirror 更新归档含非普通文件。")
        files = index(archive_path(item.filename) for item in items if not item.is_dir())
        _, required = platform_files(platform)
        required |= {"changes.json"}
        if platform == MAC:
            required.add(MARKER)
        if required - {path.as_posix() for path in files.values()} or any(retained(path) for path in files.values()):
            raise ValueError("Mirror 更新归档缺失必需文件或包含用户路径。")
        actual = describe(json.loads(archive.read("interface.json")), json.loads(archive.read("MFAAvalonia.deps.json")), platform)
        changes = json.loads(archive.read("changes.json"))
        if actual != version or set(changes) != {"deleted"} or not isinstance(changes["deleted"], list):
            raise ValueError("Mirror 更新归档的版本或删除清单不符。")
        for name in changes["deleted"]:
            path = archive_path(name)
            if not path.parts or retained(path) or key(path) in files:
                raise ValueError("Mirror 更新删除清单与用户或新版文件冲突。")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=[MAC, WIN])
    parser.add_argument("package", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--install", type=Path)
    parser.add_argument("--baseline", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.install:
        if not args.baseline:
            parser.error("--install requires at least one --baseline")
        build(args.install, args.baseline, args.platform, args.package)
    tag = verify(args.package, args.platform, args.version)
    if "GITHUB_OUTPUT" in os.environ:
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
            stream.write(f"tag={tag}\n")
    print(f"已校验 Mirror 更新包：{args.platform} {tag}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, UpgradeError, KeyError) as error:
        raise SystemExit(str(error)) from None
