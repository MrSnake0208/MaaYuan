import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.ci.build_mirror_desktop import WIN, build, platform_files, verify


class MirrorDesktopOverlayTests(unittest.TestCase):
    def test_overlay_does_not_copy_or_delete_user_files_present_in_the_old_distribution(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        install = root / "install"
        rid, files = platform_files(WIN)
        deps = json.dumps({"runtimeTarget": {"name": f".NETCoreApp,Version=v10.0/{rid}"}})
        user_state = ("resource/data/monopoly_base.json", "resource/data/monopoly_zh_tw.json",
                      "resource/base/pipeline/copilot/user-job.json", "agent/operators.sync.meta",
                      "config/instances/default.json", "resource/mfa_layout.json", "python/python.exe",
                      "python/Lib/site-packages/maafw-5.6.0.dist-info/METADATA")
        obsolete = "resource/base/pipeline/old-release.json"
        for name in (*files, *user_state):
            path = install / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("candidate", encoding="utf-8")
        (install / "interface.json").write_text('{"version":"v2.4.0-beta.2"}')
        (install / "MFAAvalonia.deps.json").write_text(deps)
        baseline = root / "previous.zip"
        with zipfile.ZipFile(baseline, "w") as archive:
            archive.writestr("interface.json", '{"version":"v2.4.0-beta.1"}')
            archive.writestr("MFAAvalonia.deps.json", deps)
            for name in (*user_state, obsolete):
                archive.writestr(name, "previous")
        output = root / "mirror.zip"
        build(install, [baseline], WIN, output)
        self.assertEqual("v2.4.0-beta.2", verify(output, WIN, "v2.4.0-beta.2"))
        with zipfile.ZipFile(output) as archive:
            self.assertFalse(set(user_state).intersection(archive.namelist()))
            self.assertEqual({"deleted": [obsolete]}, json.loads(archive.read("changes.json")))
            payload = {name: archive.read(name) for name in archive.namelist()}

        for dangerous in ("resource/data/monopoly_zh_tw.json", "agent/main.py", "../outside"):
            with self.subTest(path=dangerous):
                tampered = root / "tampered.zip"
                with zipfile.ZipFile(tampered, "w") as archive:
                    for name, data in payload.items():
                        if name == "changes.json":
                            data = json.dumps({"deleted": [dangerous]})
                        archive.writestr(name, data)
                with self.assertRaisesRegex(RuntimeError if dangerous.startswith("..") else ValueError, "越界|冲突"):
                    verify(tampered, WIN, "v2.4.0-beta.2")
