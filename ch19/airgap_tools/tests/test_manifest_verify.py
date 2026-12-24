"""목록 작성과 검증의 정상, 바뀜, 빠짐, 추가됨, 폴더 밖 경로를 확인함"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from airgap_tools.cli import main
from airgap_tools.hashutil import sha256_file
from airgap_tools.manifest import load_manifest, write_manifest
from airgap_tools.paths import PathEscapeError, resolve_inside
from airgap_tools.verify import verify_manifest


class ManifestVerifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.bundle = self.base / "bundle"
        self.bundle.mkdir()
        (self.bundle / "docs").mkdir()
        (self.bundle / "docs" / "a.txt").write_text("안녕\n", encoding="utf-8")
        (self.bundle / "model.bin").write_bytes(b"0123456789" * 3000)
        self.manifest = self.base / "manifest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_normal_match(self):
        data = write_manifest(self.bundle, self.manifest)
        self.assertEqual(data["file_count"], 2)
        report = verify_manifest(self.bundle, self.manifest)
        self.assertTrue(report["ok"])
        self.assertEqual(main(["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)]), 0)

    def test_chunked_hash_matches(self):
        target = self.bundle / "model.bin"
        whole = sha256_file(target, chunk_size=1024 * 1024)
        small = sha256_file(target, chunk_size=64)
        self.assertEqual(whole, small)

    def test_changed_file(self):
        write_manifest(self.bundle, self.manifest)
        (self.bundle / "docs" / "a.txt").write_text("바뀜\n", encoding="utf-8")
        report = verify_manifest(self.bundle, self.manifest)
        self.assertFalse(report["ok"])
        self.assertIn("docs/a.txt", report["changed"])
        code = main(["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)])
        self.assertEqual(code, 1)

    def test_missing_file(self):
        write_manifest(self.bundle, self.manifest)
        (self.bundle / "docs" / "a.txt").unlink()
        report = verify_manifest(self.bundle, self.manifest)
        self.assertFalse(report["ok"])
        self.assertIn("docs/a.txt", report["missing"])
        code = main(["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)])
        self.assertEqual(code, 1)

    def test_added_file(self):
        write_manifest(self.bundle, self.manifest)
        (self.bundle / "extra.txt").write_text("추가\n", encoding="utf-8")
        report = verify_manifest(self.bundle, self.manifest)
        self.assertFalse(report["ok"])
        self.assertIn("extra.txt", report["added"])
        code = main(["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)])
        self.assertEqual(code, 1)

    def test_path_outside_rejected(self):
        secret = self.base / "secret.txt"
        secret.write_text("비밀\n", encoding="utf-8")
        write_manifest(self.bundle, self.manifest)
        data = load_manifest(self.manifest)
        data["files"].append(
            {
                "path": "../secret.txt",
                "size": secret.stat().st_size,
                "sha256": sha256_file(secret),
            }
        )
        self.manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        report = verify_manifest(self.bundle, self.manifest)
        self.assertFalse(report["ok"])
        self.assertIn("../secret.txt", report["escaped"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)])
        self.assertEqual(code, 1)
        text = buf.getvalue()
        self.assertIn("폴더 밖", text)
        self.assertNotIn("PathEscapeError", text)
        self.assertNotIn("ValueError", text)

    def test_absolute_path_rejected(self):
        with self.assertRaises(PathEscapeError):
            resolve_inside(self.bundle, str(self.base / "secret.txt"))

    def test_manifest_cli_writes_json(self):
        code = main(["manifest", "--root", str(self.bundle), "--out", str(self.manifest)])
        self.assertEqual(code, 0)
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(data["algorithm"], "sha256")
        self.assertEqual(data["file_count"], 2)

    def _cli_error(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_cli_missing_file_message(self):
        code, text = self._cli_error(
            ["verify", "--root", str(self.bundle), "--manifest", str(self.base / "none.json")]
        )
        self.assertEqual(code, 1)
        self.assertIn("파일이 없음", text)
        self.assertNotIn("FileNotFoundError", text)

    def test_cli_broken_json_message(self):
        self.manifest.write_text("{broken", encoding="utf-8")
        code, text = self._cli_error(
            ["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)]
        )
        self.assertEqual(code, 1)
        self.assertIn("목록 JSON이 깨짐", text)
        self.assertNotIn("JSONDecodeError", text)

    def test_cli_path_escape_message(self):
        buf = io.StringIO()
        with patch("airgap_tools.cli.verify_manifest", side_effect=PathEscapeError("폴더 밖")):
            with redirect_stdout(buf):
                code = main(["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)])
        self.assertEqual(code, 1)
        text = buf.getvalue()
        self.assertIn("폴더 밖 경로", text)
        self.assertNotIn("PathEscapeError", text)
        self.assertNotIn("ValueError", text)

    def test_missing_files_key_is_error(self):
        empty = self.base / "empty"
        empty.mkdir()
        self.manifest.write_text(
            json.dumps({"algorithm": "sha256", "file_count": 0}, ensure_ascii=False),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            verify_manifest(empty, self.manifest)
        with self.assertRaises(ValueError):
            load_manifest(self.manifest)
        code, text = self._cli_error(
            ["verify", "--root", str(empty), "--manifest", str(self.manifest)]
        )
        self.assertEqual(code, 1)
        self.assertIn("목록에 files 항목이 없음", text)

    def test_wrong_files_format_is_error(self):
        self.manifest.write_text(
            json.dumps({"algorithm": "sha256", "files": {"path": "docs/a.txt"}}, ensure_ascii=False),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            verify_manifest(self.bundle, self.manifest)
        code, text = self._cli_error(
            ["verify", "--root", str(self.bundle), "--manifest", str(self.manifest)]
        )
        self.assertEqual(code, 1)
        self.assertIn("목록 files 형식이 맞지 않음", text)

        self.manifest.write_text(
            json.dumps(
                {"algorithm": "sha256", "files": [{"path": "docs/a.txt"}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            load_manifest(self.manifest)


if __name__ == "__main__":
    unittest.main()
