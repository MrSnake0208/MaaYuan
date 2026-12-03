import argparse
import json
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

working_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(working_dir))
from configure import configure_ocr_model

install_path = working_dir / Path("install")


def install_resource(version):

    configure_ocr_model()

    shutil.copytree(
        working_dir / "assets" / "resource",
        install_path / "resource",
        dirs_exist_ok=True,
    )
    shutil.copy2(
        working_dir / "assets" / "interface.json",
        install_path,
    )

    with open(install_path / "interface.json", "r", encoding="utf-8") as f:
        interface = json.load(f)

    interface["version"] = version

    with open(install_path / "interface.json", "w", encoding="utf-8") as f:
        json.dump(interface, f, ensure_ascii=False, indent=4)


def install_chores(desktop):
    for file in [
        "README.md",
        "LICENSE",
        "自定义派遣脚本修改说明.md",
    ]:
        shutil.copy2(
            working_dir / file,
            install_path,
        )
    requirements = "requirements-desktop.txt" if desktop else "requirements.txt"
    shutil.copy2(working_dir / requirements, install_path / "requirements.txt")
    if desktop:
        shutil.copy2(working_dir / "upgrade_desktop.py", install_path)
        (install_path / "docs").mkdir(exist_ok=True)
        shutil.copy2(working_dir / "docs/桌面整包构建.md", install_path / "docs")

    # (install_path / "config").mkdir(parents=True, exist_ok=True)

    # shutil.copy2(
    #     working_dir / "assets" / "presets" / "mfa_新版全部功能.json",
    #     install_path / "config" / "config.json",
    # )
    # shutil.copytree(
    #     working_dir / "assets" / "presets", install_path / "config", dirs_exist_ok=True
    # )


def install_agent(desktop):
    installed_agent_path = install_path / "agent"
    installed_tests_path = installed_agent_path / "tests"
    if installed_tests_path.exists():
        shutil.rmtree(installed_tests_path)

    ignored = ["tests"]
    if desktop:
        ignored.extend(["__pycache__", "debug", "xinzhi-cache", "*.sync.meta", "operators.remote.json"])
    shutil.copytree(
        working_dir / "agent",
        installed_agent_path,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*ignored),
    )

    with open(install_path / "interface.json", "r", encoding="utf-8") as f:
        interface = json.load(f)

    if desktop:
        from upgrade_desktop import PYTHON

        interface["agent"]["child_exec"] = "{PROJECT_DIR}/" + PYTHON.as_posix()
    elif sys.platform.startswith("win"):
        interface["agent"]["child_exec"] = r"{PROJECT_DIR}/python/python.exe"
    elif sys.platform.startswith("darwin"):
        interface["agent"]["child_exec"] = r"{PROJECT_DIR}/python/bin/python3"
    elif sys.platform.startswith("linux"):
        interface["agent"]["child_exec"] = r"python3"

    interface["agent"]["child_args"] = ["-u", r"{PROJECT_DIR}/agent/main.py"]
    if desktop:
        flags = ["-I", "-B", "-Xutf8"] if sys.platform == "win32" else ["-I", "-B"]
        interface["agent"]["child_args"] = [*flags, *interface["agent"]["child_args"], "--bundled-desktop"]

    with open(install_path / "interface.json", "w", encoding="utf-8") as f:
        json.dump(interface, f, ensure_ascii=False, indent=4)


def install_desktop_dependencies():
    from agent.desktop_dependencies import check_agent, check_gui, check_image_api, require_embedded_python
    from upgrade_desktop import check_application

    require_embedded_python(install_path)
    check_gui(install_path)
    check_application(install_path, assistant=True)
    pip = [sys.executable, "-I", "-B", "-m", "pip", "--disable-pip-version-check"]
    requirements = ["-r", str(install_path / "requirements.txt")]
    binary = ["--only-binary=:all:", "--timeout", "30", "--retries", "2"]
    with tempfile.TemporaryDirectory(prefix="desktop-wheels-", dir=working_dir) as wheels:
        # Download for .NET 10's macOS floor, not the newer CI runner's wheel tags.
        target = ["--platform", "macosx_14_0_arm64"] if sys.platform == "darwin" else []
        subprocess.run([*pip, "download", "--dest", wheels, *target, *binary, *requirements], check=True)
        subprocess.run([*pip, "install", "--no-index", "--find-links", wheels, "--force-reinstall",
                        *binary, *requirements], check=True)
    subprocess.run([*pip, "check"], check=True)
    print(check_agent(install_path))
    print(check_image_api())


def install_upgrade_assistant():
    if sys.platform == "win32":
        shutil.copy2(install_path / "MaaYuan.exe", install_path / "MaaYuan 升级助手.exe")
        return

    from PIL import Image

    app = install_path / "MaaYuan 升级助手.app"
    contents = app / "Contents"
    launcher = contents / "MacOS/upgrade-assistant"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(working_dir / "tools/ci/macos-upgrade-launcher", launcher)
    launcher.chmod(0o755)
    icon = contents / "Resources/AppIcon.icns"
    icon.parent.mkdir(exist_ok=True)
    with Image.open(working_dir / "logo.png") as logo:
        logo.save(icon)
    with (contents / "Info.plist").open("wb") as info:
        plistlib.dump({
            "CFBundleIdentifier": "com.maayuan.UpgradeAssistant",
            "CFBundleName": "MaaYuan 升级助手",
            "CFBundlePackageType": "APPL",
            "CFBundleExecutable": launcher.name,
            "CFBundleIconFile": icon.name,
            "CFBundleVersion": "1",
            "LSMinimumSystemVersion": "14.0",
            "NSHighResolutionCapable": True,
        }, info)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(app)], check=True)


def materialize_mac_python_links(root):
    # The desktop updater's archive reader does not recreate symbolic links.
    for path in root.rglob("*"):
        if not path.is_symlink():
            continue
        target = path.resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"Unexpected Python link: {path.relative_to(root)}")
        with tempfile.TemporaryDirectory(dir=path.parent) as output:
            temp = Path(output) / path.name
            shutil.copy2(target, temp)
            temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="v0.0.1")
    parser.add_argument("--desktop", action="store_true", help="complete an assembled win-x64/osx-arm64 GUI bundle")
    args = parser.parse_args()
    install_resource(args.version)
    install_chores(args.desktop)
    install_agent(args.desktop)
    if args.desktop:
        from agent.desktop_dependencies import DesktopDependencyError
        from upgrade_desktop import UpgradeError

        try:
            install_desktop_dependencies()
        except (DesktopDependencyError, UpgradeError) as exc:
            raise SystemExit(str(exc)) from None
        if sys.platform == "darwin":
            updater = install_path / "MFAUpdater"
            shutil.copy2(working_dir / updater.name, updater)
            updater.chmod(0o755)
            materialize_mac_python_links(install_path / "python-runtime")
        install_upgrade_assistant()

    print(f"Install to {install_path} successfully.")
