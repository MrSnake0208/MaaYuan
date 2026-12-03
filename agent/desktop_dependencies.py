"""Check the bundled desktop engine and Agent before connecting them."""

import ctypes
import importlib
import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path


class DesktopDependencyError(RuntimeError):
    pass


def desktop_layout(root):
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "osx-arm64", root / "python-runtime/bin/python3", "libMaaFramework.dylib"
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "win-x64", root / "python-runtime/python.exe", "MaaFramework.dll"
    raise DesktopDependencyError("桌面整包仅支持 win-x64 / osx-arm64。")


def require_embedded_python(root):
    _, python, _ = desktop_layout(root)
    if not python.is_file() or python.resolve() != Path(sys.executable).resolve():
        raise DesktopDependencyError("请使用 MaaYuan 整包内置的 Python。")


def read_requirements(root):
    try:
        lines = (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise DesktopDependencyError(f"无法读取整包 requirements.txt（{type(exc).__name__}）。") from None
    requirements = [line.split("#", 1)[0].strip() for line in lines]
    requirements = [line for line in requirements if line]
    pins = [line for line in requirements if line.lower().startswith("maafw==")]
    if len(pins) != 1 or not re.fullmatch(r"maafw==\d+\.\d+\.\d+", pins[0], re.IGNORECASE):
        raise DesktopDependencyError("整包 requirements.txt 必须指定唯一的 MaaFW 版本（maafw==X.Y.Z）。")
    return pins[0].split("==")[1], requirements


def probe_gui(root):
    rid, _, name = desktop_layout(root)
    expected, _ = read_requirements(root)
    try:
        deps = json.loads((root / "MFAAvalonia.deps.json").read_text(encoding="utf-8"))
        actual_rid = deps["runtimeTarget"]["name"].rsplit("/", 1)[-1]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DesktopDependencyError(f"无法读取 GUI 的 MFAAvalonia.deps.json（{type(exc).__name__}）。") from None
    if actual_rid != rid:
        raise DesktopDependencyError(f"GUI 的运行目标不是 {rid}。")

    # The Maa.Framework.Native entry in .deps.json versions the C# binding, not this engine.
    relative = Path("runtimes") / rid / "native" / name
    native = root / relative
    if not native.is_file():
        raise DesktopDependencyError(f"GUI 缺少 {relative}。")
    try:
        library = ctypes.CDLL(str(native))
        library.MaaVersion.restype = ctypes.c_char_p
        library.MaaVersion.argtypes = []
        version = library.MaaVersion().decode().removeprefix("v")
    except (OSError, AttributeError, UnicodeError) as exc:
        raise DesktopDependencyError(f"无法读取 GUI {relative} 的 MaaVersion（{type(exc).__name__}）。") from None
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise DesktopDependencyError("GUI 返回了无法识别的 MaaFramework 版本。")
    if version != expected:
        raise DesktopDependencyError(f"GUI MaaFramework {version} 与整包所需的 maafw=={expected} 不匹配。")
    return version


def check_gui(root):
    # Load the GUI's library in a separate process from Python MaaFW and cv2.
    windows = sys.platform == "win32"
    flags = ["-I", "-B", "-Xutf8"] if windows else ["-I", "-B"]
    try:
        result = subprocess.run(
            [sys.executable, *flags, str(Path(__file__).resolve()), str(root)],
            check=False, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DesktopDependencyError(f"GUI 原生依赖校验未完成（{type(exc).__name__}）。") from None
    if result.returncode:
        raise DesktopDependencyError("GUI 原生依赖校验失败，请参阅前一条 GUI 校验错误。")


def check_agent(root):
    require_embedded_python(root)
    expected, requirements = read_requirements(root)
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version
    except ImportError:
        raise DesktopDependencyError("整包 Python 缺少 packaging。") from None

    for line in requirements:
        try:
            requirement = Requirement(line)
        except ValueError:
            raise DesktopDependencyError("整包 requirements.txt 中含有无效依赖。") from None
        if requirement.url:
            raise DesktopDependencyError("整包 requirements.txt 不支持直接依赖 URL。")
        if requirement.marker and not requirement.marker.evaluate():
            continue
        try:
            installed = Version(metadata.version(requirement.name))
        except metadata.PackageNotFoundError:
            raise DesktopDependencyError(f"整包 Python 缺少 {requirement.name}。") from None
        except ValueError:
            raise DesktopDependencyError(f"整包 Python 的 {requirement.name} 版本无法识别。") from None
        if installed not in requirement.specifier:
            raise DesktopDependencyError(
                f"整包 Python 的 {requirement.name} {installed} 不符合 {requirement.specifier}。"
            )

    for module in ("loguru", "pandas", "openpyxl", "PIL.Image", "zhconv", "jsonschema", "cv2"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            raise DesktopDependencyError(f"整包 Python 无法导入 {module}（{type(exc).__name__}）。") from None

    try:
        import maa.agent.agent_server  # Select the same native AgentServer used by main.py.
        from maa.library import Library

        native = Version(Library.version())
    except Exception as exc:
        raise DesktopDependencyError(f"整包 Python 无法加载 MaaFW AgentServer（{type(exc).__name__}）。") from None
    if native != Version(expected):
        raise DesktopDependencyError(f"Python AgentServer {native} 与整包所需的 maafw=={expected} 不匹配。")
    return f"Python maafw {Version(metadata.version('maafw'))} / AgentServer {native}"


def check_image_api():
    import cv2
    import numpy as np

    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image[0, 1] = (3, 17, 233)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, png = cv2.imencode(".png", image)
    if gray.shape != image.shape[:2] or not ok or not np.array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR), image):
        raise DesktopDependencyError("整包 Python 的 OpenCV 图像转换或 PNG 往返失败。")
    return f"OpenCV {cv2.__version__}：灰度转换和 PNG 往返通过"


if __name__ == "__main__":
    try:
        version = probe_gui(Path(sys.argv[1]).resolve())
    except DesktopDependencyError as exc:
        raise SystemExit(str(exc)) from None
    print(f"GUI MaaFramework {version}")
