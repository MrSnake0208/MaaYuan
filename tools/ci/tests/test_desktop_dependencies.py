import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.desktop_dependencies import DesktopDependencyError, probe_gui, read_requirements


class DesktopDependencyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "requirements.txt").write_text("maafw==5.14.3\njsonschema>=4.0\n")

    def test_requires_one_exact_framework_pin(self):
        self.assertEqual(read_requirements(self.root)[0], "5.14.3")
        for requirements in ("maafw>=5.14.3", "maafw==5.14.3\nmaafw==5.6.0"):
            with self.subTest(requirements=requirements):
                (self.root / "requirements.txt").write_text(requirements)
                with self.assertRaisesRegex(DesktopDependencyError, "唯一的 MaaFW 版本"):
                    read_requirements(self.root)

    def test_csharp_binding_version_cannot_substitute_for_native_binary(self):
        (self.root / "MFAAvalonia.deps.json").write_text(json.dumps({
            "runtimeTarget": {"name": ".NETCoreApp,Version=v10.0/osx-arm64"},
            "libraries": {"Maa.Framework.Native/5.10.0": {}},
        }))
        layout = ("osx-arm64", self.root / "python-runtime/bin/python3", "libMaaFramework.dylib")
        with patch("agent.desktop_dependencies.desktop_layout", return_value=layout):
            with self.assertRaisesRegex(DesktopDependencyError, "缺少 .*libMaaFramework"):
                probe_gui(self.root)
