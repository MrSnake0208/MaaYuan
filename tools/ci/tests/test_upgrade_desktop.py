import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from upgrade_desktop import UpgradeError, restore_user_files, unpack, user_file


class DesktopUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_archives_cannot_write_to_the_parent_directory(self):
        with zipfile.ZipFile(self.root / "test.zip", "w") as archive:
            archive.writestr("../outside", "unexpected")
        with self.assertRaisesRegex(UpgradeError, "越界"):
            unpack(self.root / "test.zip", self.root / "zip")
        self.assertFalse((self.root / "outside").exists())

    def test_runtime_reports_and_monopoly_state_survive_replacement(self):
        old, new = self.root / "old", self.root / "new"
        old.mkdir()
        new.mkdir()
        records = ("copilot_restart_report.txt", "AgentNameOcrComparison-fixture/report.json",
                   "AgentDiscOcrComparison-fixture/images/frame.png", "resource/data/monopoly_base.json",
                   "resource/data/monopoly_zh_tw.json")
        for relative in (*records, "agent/main.py"):
            for root, content in ((old, b"player-state"), (new, b"new-distribution")):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        restore_user_files(old, new)
        for relative in records:
            self.assertEqual((new / relative).read_bytes(), b"player-state")
            self.assertEqual((old / relative).read_bytes(), b"player-state")
        self.assertEqual((new / "agent/main.py").read_bytes(), b"new-distribution")

    def test_tar_links_cannot_write_to_the_parent_directory(self):
        with tarfile.open(self.root / "test.tar.gz", "w:gz") as archive:
            link = tarfile.TarInfo("link")
            link.type = tarfile.SYMTYPE
            link.linkname = ".."
            archive.addfile(link)
            payload = tarfile.TarInfo("link/outside")
            payload.size = 1
            archive.addfile(payload, io.BytesIO(b"x"))
        with self.assertRaises(UpgradeError):
            unpack(self.root / "test.tar.gz", self.root / "tar")
        self.assertFalse((self.root / "outside").exists())

    def test_only_player_files_displace_new_distribution_files(self):
        for relative in ("config/mfa_Work.json", "resource/copilot-cache/work.json",
                         "resource/base/pipeline/copilot/work.json", "resource/recordings/work.json",
                         "resource/mfa_layout.json", "agent/xinzhi-cache/Operators.json",
                         "agent/debug/report.json", "agent/operators.sync.meta", "DailyRewards-1.txt"):
            with self.subTest(relative=relative):
                self.assertTrue(user_file(Path(relative)))
        for relative in ("config/config.template.json", "resource/base/pipeline/copilot/copilot_config.json",
                         "requirements.txt", "agent/main.py", "python-runtime/python.exe", "libs/MFAAvalonia.Core.dll"):
            with self.subTest(relative=relative):
                self.assertFalse(user_file(Path(relative)))
