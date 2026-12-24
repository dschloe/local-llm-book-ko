"""휠 METADATA 라이선스 표기를 확인함"""

import io
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from airgap_tools.cli import main
from airgap_tools.licenses import NEED_CHECK, collect_licenses, read_wheel_metadata

try:
    from tests.helpers import write_wheel
except ImportError:
    from helpers import write_wheel


class LicenseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.wheels = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_name_version_license(self):
        write_wheel(self.wheels / "demo_pkg-0.0.1-py3-none-any.whl", "demo-pkg", "0.0.1", "License: MIT")
        rows = collect_licenses(self.wheels)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "demo-pkg")
        self.assertEqual(rows[0]["version"], "0.0.1")
        self.assertEqual(rows[0]["license"], "MIT")

    def test_missing_license_needs_check(self):
        write_wheel(self.wheels / "plain_pkg-0.0.2-py3-none-any.whl", "plain-pkg", "0.0.2", None)
        rows = collect_licenses(self.wheels)
        self.assertEqual(rows[0]["license"], NEED_CHECK)

    def test_licenses_cli_ok(self):
        write_wheel(self.wheels / "demo_pkg-0.0.1-py3-none-any.whl", "demo-pkg", "0.0.1", "License-Expression: MIT")
        code = main(["licenses", "--wheels", str(self.wheels)])
        self.assertEqual(code, 0)

    def test_vendor_metadata_ignored(self):
        # 휠 안에 먼저 들어 있는 다른 패키지 METADATA는 쓰지 않음
        path = self.wheels / "demo_pkg-0.0.1-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "_vendor/other-9.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: other\nVersion: 9\nLicense: GPL-3.0\n",
            )
            archive.writestr("demo_pkg/__init__.py", "VALUE = 1\n")
            archive.writestr(
                "demo_pkg-0.0.1.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: demo-pkg\nVersion: 0.0.1\nLicense: MIT\n",
            )
        row = read_wheel_metadata(path)
        self.assertEqual(row["name"], "demo-pkg")
        self.assertEqual(row["version"], "0.0.1")
        self.assertEqual(row["license"], "MIT")

    def test_multiline_license_uses_first_line(self):
        path = self.wheels / "multi_pkg-0.0.1-py3-none-any.whl"
        metadata = (
            "Metadata-Version: 2.1\n"
            "Name: multi-pkg\n"
            "Version: 0.0.1\n"
            "License: MIT\n"
            "        Apache License\n"
            "        Version 2.0\n"
        )
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("multi_pkg-0.0.1.dist-info/METADATA", metadata)
        row = read_wheel_metadata(path)
        self.assertEqual(row["license"], "MIT (전문 있음, 원문 확인)")
        self.assertNotIn("\n", row["license"])
        self.assertNotIn("\t", row["license"])

    def test_license_tab_removed(self):
        path = self.wheels / "tab_pkg-0.0.1-py3-none-any.whl"
        metadata = (
            "Metadata-Version: 2.1\n"
            "Name: tab-pkg\n"
            "Version: 0.0.1\n"
            "License: MIT\tLicense\n"
        )
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("tab_pkg-0.0.1.dist-info/METADATA", metadata)
        row = read_wheel_metadata(path)
        self.assertNotIn("\t", row["license"])
        self.assertEqual(row["license"], "MIT License")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["licenses", "--wheels", str(self.wheels)])
        self.assertEqual(code, 0)
        table = buf.getvalue().splitlines()[1]
        self.assertEqual(table.count("\t"), 3)


if __name__ == "__main__":
    unittest.main()
