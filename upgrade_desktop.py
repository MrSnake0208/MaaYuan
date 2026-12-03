"""Replace a legacy desktop installation without running its resource updater."""

import argparse
import ctypes
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path, PurePosixPath


class UpgradeError(RuntimeError):
    pass


WINDOWS = sys.platform == "win32"
GUI = "MaaYuan.exe" if WINDOWS else "MaaYuan"
LEGACY_GUI = "MFAAvalonia.exe" if WINDOWS else "MFAAvalonia"
PYTHON = Path("python-runtime/python.exe" if WINDOWS else "python-runtime/bin/python3")
SCRIPT = Path(__file__).resolve()
NO_CONSOLE = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}


def linked(path):
    return path.is_symlink() or path.is_junction()


def within(path, root):
    return path == root or root in path.parents


def possibly_within(path, root):
    # Be conservative when checking overlap and running processes on case-insensitive volumes.
    return within(Path(str(path).casefold()), Path(str(root).casefold()))


def walk_error(error):
    raise error


def check_tree(root):
    for parent, dirs, files in os.walk(root, onerror=walk_error):
        for name in dirs + files:
            path = Path(parent) / name
            if path.is_junction() or path.is_symlink() and not within(path.resolve(strict=True), root):
                raise UpgradeError(f"新整包含越界链接：{path.relative_to(root)}")
            if not (path.is_file() or path.is_dir()):
                raise UpgradeError(f"新整包含非普通文件：{path.relative_to(root)}")


def archive_path(name):
    path = PurePosixPath(name)
    reserved = {"con", "prn", "aux", "nul", "conin$", "conout$"}
    reserved.update(f"{prefix}{i}" for prefix in ("com", "lpt") for i in "123456789¹²³")
    if path.is_absolute() or ".." in path.parts or any(
        any(c in part for c in '\\:\x00') or WINDOWS and (
            part.rstrip(" .") != part or part.split(".")[0].rstrip(" ").lower() in reserved
            or any(c in part for c in '<>"|?*') or any(ord(c) < 32 for c in part)
        )
        for part in path.parts
    ):
        raise UpgradeError("整包归档含越界或无效路径。")
    return Path(*path.parts)


def unpack(package, stage):
    stage.mkdir()
    links = []
    if package.name.lower().endswith(".zip"):
        with zipfile.ZipFile(package) as archive:
            for entry in archive.infolist():
                mode = stat.S_IFMT(entry.external_attr >> 16)
                if mode not in (0, stat.S_IFDIR, stat.S_IFREG):
                    raise UpgradeError("ZIP 整包含链接或非普通文件。")
                path = stage / archive_path(entry.filename)
                if entry.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as source, path.open("xb") as output:
                        shutil.copyfileobj(source, output)
    elif package.name.lower().endswith(".tar.gz"):
        with tarfile.open(package, "r:gz") as archive:
            for entry in archive:
                path = stage / archive_path(entry.name)
                if entry.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                elif entry.isfile():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(entry) as source, path.open("xb") as output:
                        shutil.copyfileobj(source, output)
                    path.chmod(entry.mode & 0o777)
                elif entry.issym() and not WINDOWS:
                    target = PurePosixPath(entry.linkname)
                    # Do not create links while there are still regular files to extract.
                    if target.is_absolute() or not within((path.parent / target).resolve(), stage):
                        raise UpgradeError("整包归档含越界链接。")
                    links.append((path, entry.linkname))
                else:
                    raise UpgradeError("TAR 整包含不支持的文件类型。")
        for path, target in links:
            # A previously created link must not be an ancestor of a later link.
            if path.parent.resolve() != path.parent:
                raise UpgradeError("整包归档试图在链接下创建文件。")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target)
    else:
        raise UpgradeError("请选择新整包目录、ZIP 或 tar.gz。")


def user_file(relative):
    parts = tuple(part.lower() for part in relative.parts)
    root, name = parts[0], parts[-1]
    if root == "config":
        return parts != ("config", "config.template.json")
    if (root in ("logs", "debug", "backup") or name == "mfa_layout.json"
            or root.startswith(("agentnameocrcomparison-", "agentdiscocrcomparison-"))):
        return True
    if len(parts) == 1:
        return (name in ("appsettings.json", "copilot_restart_report.txt")
                or (name.startswith(("dailyrewards", "stockreport")) and name.endswith(".txt"))
                or (name.startswith(("agentinforeport", "yuanhubmybox")) and name.endswith(".json")))
    if root == "resource":
        return parts in (("resource", "data", "monopoly_base.json"),
                         ("resource", "data", "monopoly_zh_tw.json")) or "copilot-cache" in parts or "recordings" in parts or (
            name != "copilot_config.json" and any(pair == ("pipeline", "copilot") for pair in zip(parts, parts[1:]))
        )
    return root == "agent" and (
        "debug" in parts or "xinzhi-cache" in parts or name == "operators.remote.json" or name.endswith(".sync.meta")
    )


def restore_user_files(old, stage):
    for parent, dirs, files in os.walk(old, onerror=walk_error):
        parent = Path(parent)
        if parent == old:
            dirs[:] = [d for d in dirs if d.lower() not in ("libs", "python", "runtimes", "temp")]
        for name in dirs + files:
            path = parent / name
            relative = path.relative_to(old)
            preserve = user_file(relative)
            if linked(path):
                if name in dirs:
                    dirs.remove(name)
                if preserve or relative.parts[0].lower() in ("config", "resource", "agent"):
                    raise UpgradeError(f"用户数据路径是链接，请保留旧目录并检查：{relative}")
                continue
            if not preserve:
                continue
            target = stage / relative
            for component in (target, *target.parents):
                if component == stage:
                    break
                if linked(component):
                    raise UpgradeError(f"新整包不能通过链接写入用户数据：{relative}")
            if name in dirs:
                target.mkdir(parents=True, exist_ok=True)
            else:
                if not path.is_file():
                    raise UpgradeError(f"用户数据不是普通文件：{relative}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)


def process_images():
    if WINDOWS:
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        query = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                 "ConvertTo-Json -Compress -InputObject "
                 "@(Get-CimInstance Win32_Process | Select-Object Name,ProcessId,ExecutablePath)")
        result = subprocess.check_output([str(powershell), "-NoProfile", "-NonInteractive", "-Command", query],
                                         encoding="utf-8-sig", timeout=25, **NO_CONSOLE)
        for process in json.loads(result):
            image = process["ExecutablePath"]
            if not image and process["Name"].lower() in (GUI.lower(), LEGACY_GUI.lower(), "mfaupdater.exe"):
                raise UpgradeError(f"无法确认 MaaYuan 进程位置（PID {process['ProcessId']}），请先退出。")
            if image:
                yield process["ProcessId"], Path(image)
    else:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        libproc.proc_listallpids.argtypes = (ctypes.c_void_p, ctypes.c_int)
        libproc.proc_pidpath.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        pids = (ctypes.c_int * (libproc.proc_listallpids(None, 0) + 128))()
        count = libproc.proc_listallpids(pids, ctypes.sizeof(pids))
        if not 0 < count < len(pids):
            raise UpgradeError("无法确认 MaaYuan 和 Agent 已退出。")
        buffer = ctypes.create_string_buffer(4096)
        for pid in pids[:count]:
            if libproc.proc_pidpath(pid, buffer, len(buffer)) > 0:
                yield pid, Path(os.fsdecode(buffer.value))


def ensure_closed(*roots):
    for pid, image in process_images():
        if any(possibly_within(image.resolve(), root) for root in roots):
            raise UpgradeError(f"请先退出旧安装中的 MaaYuan、更新器和 Agent（PID {pid}）。")


@contextmanager
def upgrade_lock(path):
    if linked(path):
        raise UpgradeError("升级锁文件不能是链接。")
    with path.open("a+b") as lock:
        try:
            if WINDOWS:
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise UpgradeError("该目录已有升级在进行。") from None
        yield


def checked_run(command, root, log, timeout, operation):
    try:
        with log.open("ab") as output:
            result = subprocess.run(command, cwd=root, timeout=timeout, stdout=output, stderr=subprocess.STDOUT,
                                    **NO_CONSOLE)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UpgradeError(f"{operation}未完成（{type(exc).__name__}）。") from None
    if result.returncode:
        raise UpgradeError(f"{operation}失败（退出码 {result.returncode}）。")


def check_application(root, *, assistant=False):
    checks = [("--desktop-upgrade", b"MFAAvalonia-desktop-upgrade-1")]
    if assistant:
        checks.append(("--desktop-upgrade-assistant", b"MaaYuan-upgrade-assistant-1"))
    for option, expected in checks:
        try:
            result = subprocess.run([str(root / GUI), "--identify", option], cwd=root, timeout=20,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **NO_CONSOLE)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise UpgradeError(f"无法启动此架构的 GUI（{type(exc).__name__}）。") from None
        if result.returncode or result.stdout.strip() != expected:
            raise UpgradeError("此 GUI 无法运行或缺少升级助手支持；请使用匹配的整包及 .NET 10 Runtime。")


def check_bundle(root, resources_only):
    from agent.desktop_dependencies import check_agent, check_gui, check_image_api, desktop_layout

    if resources_only:
        from maa.resource import Resource
        from maa.tasker import Tasker

        log_dir = root.parent / "validation-maa"
        log_dir.mkdir(exist_ok=True)
        if not Tasker.set_log_dir(log_dir):
            raise UpgradeError("无法设置新整包的资源校验日志目录。")
        for label in ("base", "zh_tw"):
            path = root / "resource" / label
            if not (path / "model/ocr/rec.onnx").is_file():
                raise UpgradeError(f"新整包缺少 OCR 模型：{label}。")
            bundle = Resource()
            if not bundle.post_bundle(path).wait().status.succeeded or not bundle.loaded or not bundle.node_list:
                raise UpgradeError(f"新整包资源无法加载：{label}。")
            print(f"{label}: {len(bundle.node_list)} 个资源节点")
        return

    desktop_layout(root)
    with (root / "interface.json").open(encoding="utf-8-sig") as stream:
        interface = json.load(stream)
    agent = interface["agent"]
    args = ["-I", "-B", "-Xutf8"] if WINDOWS else ["-I", "-B"]
    if agent["child_exec"] != "{PROJECT_DIR}/" + PYTHON.as_posix() or agent["child_args"] != [
        *args, "-u", "{PROJECT_DIR}/agent/main.py", "--bundled-desktop"
    ]:
        raise UpgradeError("新整包未指定包内 Agent 解释器或依赖校验入口。")
    if {tuple(Path(path) for path in item["path"]) for item in interface["resource"]} != {
        (Path("resource") / locale,) for locale in ("base", "zh_tw")
    }:
        raise UpgradeError("新整包缺少简繁资源入口。")
    check_gui(root)
    print(check_agent(root))
    print(check_image_api())
    check_application(root)


def archive_attempt(history, pending, outcome):
    saved = history / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{outcome}"
    pending.rename(saved)
    return saved


def finish(old, pending, history):
    original = pending / "original"
    if linked(old) or linked(original):
        raise UpgradeError("安装或原件变成了链接，未自动覆盖；请保留升级记录。")
    if (pending / "complete").is_file():
        if not old.is_dir() or not original.is_dir():
            raise UpgradeError("已完成记录与安装目录不符，未移动任何文件。")
        return "completed", archive_attempt(history, pending, "completed")
    outcome = "failed"
    if original.is_dir():
        if old.exists():
            old.rename(pending / "failed-install")
        original.rename(old)
        outcome = "restored"
    return outcome, archive_attempt(history, pending, outcome)


def console_status(state, message, path=None):
    print(f"{message} {path}" if path else message,
          file=sys.stderr if state == "error" else sys.stdout, flush=True)


def gui_status(state, message, path=None):
    print(json.dumps({"state": state, "message": message, "path": str(path) if path else None}), flush=True)


def upgrade(old, package, emit=console_status):
    if linked(old) or linked(package):
        raise UpgradeError("请选择实际的旧安装和新整包路径，不使用链接。")
    old, package = old.resolve(), package.resolve()
    if old == old.parent or not old.parent.is_dir():
        raise UpgradeError("请选择 MaaYuan 的实际安装目录。")
    history = old.with_name(old.name + ".maayuan-upgrade")
    for path in (package, SCRIPT, Path(sys.executable).resolve()):
        if any(possibly_within(path, tree) or possibly_within(tree, path) for tree in (history, old)):
            raise UpgradeError("新整包必须位于旧安装和备份目录之外。请另选旧安装，或把新整包移到另一个目录。")
    if linked(history):
        raise UpgradeError("升级记录目录不能是链接。")
    os.chdir(old.parent)
    history.mkdir(mode=0o700, exist_ok=True)
    with upgrade_lock(history / "lock"):
        pending = history / "pending"
        if linked(pending):
            raise UpgradeError("待恢复记录不能是链接。")
        if pending.is_dir():
            if not (pending / "transaction").is_file() and any(pending.iterdir()):
                raise UpgradeError(f"无法识别待恢复记录；未移动任何文件：{pending}。")
            ensure_closed(old, pending)
            outcome, saved = finish(old, pending, history)
            if outcome == "completed":
                emit("success", "升级已完成。完整旧版备份：", saved / "original")
                return 0
            state = "已恢复旧安装" if outcome == "restored" else "旧安装未被替换"
            emit("error", f"上次升级未完成，{state}。请重试升级。记录位置：", saved)
            return 1
        if not (old / "interface.json").is_file() or not any((old / exe).is_file() for exe in (GUI, LEGACY_GUI)):
            raise UpgradeError("旧目录中找不到 MaaYuan 程序和 interface.json。")
        ensure_closed(old)
        pending.mkdir(mode=0o700)
        (pending / "transaction").touch()
        stage, log = pending / "new", pending / "upgrade.log"
        try:
            emit("progress", "正在检查新整包及简繁资源。")
            if package.is_dir():
                check_tree(package)
                shutil.copytree(package, stage, symlinks=True)
            else:
                unpack(package, stage)
            check_tree(stage)
            for mode in ("--check-package", "--check-resources"):
                checked_run([str(stage / PYTHON), "-I", "-B", "-Xutf8", str(SCRIPT), mode, str(stage)],
                            stage, log, 150, "新整包依赖校验" if mode == "--check-package" else "新整包资源校验")
            emit("progress", "正在保留原有配置、作业、录制和其他本地数据。")
            restore_user_files(old, stage)
            ensure_closed(old)
            emit("progress", "正在备份完整旧版并迁移配置。")
            # Both renames are on the same volume; the original is the complete untouched backup.
            old.rename(pending / "original")
            stage.rename(old)
            checked_run([str(old / GUI), "--apply-desktop-upgrade"], old, log, 120, "旧配置迁移")
            (pending / "complete").touch(exist_ok=False)
        except (Exception, KeyboardInterrupt) as exc:
            try:
                ensure_closed(old, pending)
                outcome, saved = finish(old, pending, history)
            except (Exception, KeyboardInterrupt) as recovery:
                emit("error", f"自动恢复尚未完成（{type(recovery).__name__}）。请退出 MaaYuan 后重试。请保留此目录：", pending)
                return 1
            if outcome == "completed":
                emit("success", "升级已完成。完整旧版备份：", saved / "original")
                return 0
            detail = str(exc).rstrip("。") if isinstance(exc, UpgradeError) else type(exc).__name__
            if isinstance(exc, PermissionError):
                detail = "系统拒绝访问。请退出旧程序，确认旧安装所在文件夹可写后再试"
            emit("error", f"{detail}。旧安装{'已恢复' if outcome == 'restored' else '未替换'}。记录位置：", saved)
            return 1
        _, saved = finish(old, pending, history)
        emit("success", "升级完成。可从原目录打开 MaaYuan。完整旧版备份：", saved / "original")
        return 0


def main():
    if len(sys.argv) == 3 and sys.argv[1] in ("--check-package", "--check-resources"):
        root = Path(sys.argv[2])
        sys.path.insert(0, str(root))
        from agent.desktop_dependencies import DesktopDependencyError

        try:
            check_bundle(root, sys.argv[1] == "--check-resources")
        except (UpgradeError, DesktopDependencyError) as exc:
            print(exc, file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"整包文件读取或加载失败（{type(exc).__name__}）。", file=sys.stderr)
            return 1
        return 0
    parser = argparse.ArgumentParser(description="从本地完整桌面包升级 MaaYuan，保留完整旧安装。")
    parser.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("old", type=Path, help="已退出的旧版安装目录")
    parser.add_argument("package", type=Path, nargs="?", default=SCRIPT.parent, help="新整包目录或归档；默认为本工具所在整包")
    args = parser.parse_args()
    if not (WINDOWS or sys.platform == "darwin"):
        raise UpgradeError("此工具仅支持 win-x64 / osx-arm64 桌面整包。")
    if not (SCRIPT.parent / PYTHON).is_file() or not Path(sys.executable).samefile(SCRIPT.parent / PYTHON):
        raise UpgradeError("请使用新整包内置的 Python 启动升级工具。")
    return upgrade(args.old, args.package, gui_status if args.gui else console_status)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (UpgradeError, OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        emit = gui_status if sys.argv[1:2] == ["--gui"] else console_status
        if isinstance(exc, PermissionError):
            message = "无法访问所选目录。请检查写入权限，或选择正确的旧安装目录后重试。"
        else:
            message = str(exc) if isinstance(exc, UpgradeError) else f"无法开始升级（{type(exc).__name__}）。请检查旧安装和备份位置后重试。"
        emit("error", message)
        raise SystemExit(1) from None
