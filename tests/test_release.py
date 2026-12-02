"""发布脚本回归：构建清单、哈希复核、篡改检测与打 tag 门槛。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts import release
from tests._tmp import temp_dir

ROOT = Path(__file__).resolve().parents[1]


class ReleaseBuildTests(unittest.TestCase):
    """覆盖 ReleaseBuildTests 相关行为。"""
    def test_build_writes_verifiable_manifest(self) -> None:
        """用 fake 构建命令生成产物，校验 manifest/SHA256SUMS 与 --check。"""
        created: list[list[str]] = []

        def fake_run(command: list[str], cwd: Path) -> None:
            created.append(command)
            out_dir = Path(command[-1])
            out_dir.mkdir(parents=True, exist_ok=True)
            if command[1:3] == ["-m", "pip"]:
                (out_dir / "minigpt-9.9.9-py3-none-any.whl").write_bytes(b"wheel-bytes")
            else:
                (out_dir / "minigpt-9.9.9.tar.gz").write_bytes(b"sdist-bytes")

        original = release._run
        release._run = fake_run
        try:
            with temp_dir(prefix="minigpt-release-") as tmp:
                out_dir = Path(tmp)
                manifest = release.build("9.9.9", out_dir)
                self.assertEqual(manifest["format"], "minigpt-release-v1")
                self.assertEqual(manifest["version"], "9.9.9")
                names = {item["name"] for item in manifest["files"]}
                self.assertEqual(names, {"minigpt-9.9.9-py3-none-any.whl", "minigpt-9.9.9.tar.gz"})
                for item in manifest["files"]:
                    self.assertEqual(len(item["sha256"]), 64)
                    self.assertEqual((out_dir / item["name"]).stat().st_size, item["bytes"])
                checksums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(checksums), 2)
                self.assertIn(manifest["files"][0]["sha256"], checksums[0])
                checked = release.check(out_dir)
                self.assertEqual(checked["version"], "9.9.9")
        finally:
            release._run = original

    def test_check_detects_tamper_missing_and_unexpected(self) -> None:
        """任何字节改动、缺失或多余文件都必须让 --check 失败。"""
        with temp_dir(prefix="minigpt-release-check-") as tmp:
            out_dir = Path(tmp)
            manifest = {
                "format": "minigpt-release-v1",
                "version": "1.0.0",
                "files": [
                    {"name": "a.whl", "sha256": release._sha256(self._write(out_dir / "a.whl", b"a")), "bytes": 1}
                ],
            }
            self._write(out_dir / "release_manifest.json", json.dumps(manifest).encode("utf-8"))
            self._write(out_dir / "SHA256SUMS", b"x  a.whl\n")
            release.check(out_dir)

            self._write(out_dir / "a.whl", b"b")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                release.check(out_dir)

            self._write(out_dir / "a.whl", b"a")
            (out_dir / "extra.txt").write_text("unexpected", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected: extra.txt"):
                release.check(out_dir)

            (out_dir / "extra.txt").unlink()
            (out_dir / "a.whl").unlink()
            with self.assertRaisesRegex(ValueError, "missing: a.whl"):
                release.check(out_dir)

    def test_sdist_manifest_includes_contract_docs(self) -> None:
        """sdist 必须带上合同文档与变更日志，否则离线包无法自解释。"""
        text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        for name in ("README.md", "MANUAL.md", "CONSTRUCTION.md", "CHANGELOG.md"):
            self.assertIn(f"include {name}", text)

    def test_check_requires_manifest(self) -> None:
        """没有 release_manifest.json 时给出明确错误。"""
        with temp_dir(prefix="minigpt-release-nomanifest-") as tmp:
            with self.assertRaises(FileNotFoundError):
                release.check(Path(tmp))

    def test_tag_requires_yes_and_clean_worktree(self) -> None:
        """打 tag 必须 --yes，且工作区不能有未提交改动。"""
        original_git = release._git
        original_run = release._run
        calls: list[list[str]] = []
        try:
            release._git = lambda *args: ""
            with self.assertRaisesRegex(ValueError, "--yes"):
                release.tag("1.0.0", confirmed=False)

            release._git = lambda *args: " M changed.py" if args[:2] == ("status", "--porcelain") else ""
            with self.assertRaisesRegex(ValueError, "未提交改动"):
                release.tag("1.0.0", confirmed=True)

            release._git = lambda *args: ""
            release._run = lambda command, cwd: calls.append(command)
            self.assertIn("created tag v1.0.0", release.tag("1.0.0", confirmed=True))
            self.assertEqual(calls, [["git", "tag", "-a", "v1.0.0", "-m", "MiniGPT 1.0.0"]])
        finally:
            release._git = original_git
            release._run = original_run

    def test_main_check_failure_exit_code(self) -> None:
        """--check 失败必须非零退出，而不是静默成功。"""
        with temp_dir(prefix="minigpt-release-main-") as tmp:
            self.assertEqual(release.main(["--check", "--out-dir", tmp]), 1)

    @staticmethod
    def _write(path: Path, data: bytes) -> Path:
        path.write_bytes(data)
        return path


if __name__ == "__main__":
    unittest.main()
