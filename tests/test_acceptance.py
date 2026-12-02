"""验收执行器回归：检查编排、失败记录与报告产物。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts import acceptance
from tests._tmp import temp_dir


class AcceptanceTests(unittest.TestCase):
    """覆盖 AcceptanceTests 相关行为。"""
    def test_version_and_docs_checks_pass(self) -> None:
        """当前仓库的版本与文档必须满足验收前置条件。"""
        self.assertEqual(acceptance._check_version()[0], "pass")
        self.assertEqual(acceptance._check_docs()[0], "pass")

    def test_run_acceptance_records_failure_without_crashing(self) -> None:
        """单项抛异常时报告应记 fail，其余检查继续执行。"""
        originals = {
            name: getattr(acceptance, name)
            for name in (
                "_check_version",
                "_check_docs",
                "_check_tests",
                "_check_ruff",
                "_check_frontend_runtime",
            )
        }
        try:
            acceptance._check_version = lambda: (_ for _ in ()).throw(AssertionError("boom"))
            acceptance._check_docs = lambda: ("pass", "docs ok")
            acceptance._check_tests = lambda fast: ("pass", "Ran 1 test")
            acceptance._check_ruff = lambda: ("skip", "ruff 未安装")
            acceptance._check_frontend_runtime = lambda: ("pass", "jsdom ok")
            report = acceptance.run_acceptance(fast=True)
        finally:
            for name, func in originals.items():
                setattr(acceptance, name, func)

        self.assertFalse(report["passed"])
        self.assertTrue(report["fast"])
        statuses = {item["name"]: item["status"] for item in report["checks"]}
        self.assertEqual(statuses["version"], "fail")
        self.assertEqual(statuses["docs"], "pass")
        self.assertEqual(statuses["ruff"], "skip")
        failure = next(item for item in report["checks"] if item["name"] == "version")
        self.assertIn("AssertionError: boom", failure["detail"])
        self.assertGreaterEqual(failure["duration_s"], 0.0)

    def test_backup_restore_drill(self) -> None:
        """验收里的备份演练必须真实走完 backup/verify/restore 并比对字节。"""
        status, detail = acceptance._check_backup_restore()
        self.assertEqual(status, "pass")
        self.assertIn("backup/verify/restore", detail)

    def test_render_markdown_is_single_row_per_check(self) -> None:
        """报告里的换行与竖线不能破坏 Markdown 表格。"""
        report = {
            "created_at": "2026-12-02T00:00:00+0800",
            "passed": False,
            "environment": {
                "version": "1.0.0",
                "git_commit": "",
                "python": "3.14.5",
                "torch": None,
                "platform": "test",
            },
            "checks": [
                {"name": "tests", "status": "fail", "duration_s": 1.2, "detail": "line1\nline2 | pipe"}
            ],
        }
        rendered = acceptance.render_markdown(report)
        self.assertIn("未通过", rendered)
        row = next(line for line in rendered.splitlines() if line.startswith("| tests |"))
        self.assertIn(r"line1 line2 \| pipe", row)

    def test_main_writes_json_and_markdown(self) -> None:
        """CLI 必须落两份报告，并用退出码表达结论。"""
        original = acceptance.run_acceptance
        try:
            acceptance.run_acceptance = lambda fast=False, with_wheel=False: {
                "format": "minigpt-acceptance-v1",
                "created_at": "2026-12-02T00:00:00+0800",
                "environment": {
                    "version": "1.0.0",
                    "git_commit": "",
                    "python": "3.14.5",
                    "torch": None,
                    "platform": "test",
                },
                "fast": fast,
                "with_wheel": with_wheel,
                "passed": True,
                "checks": [{"name": "docs", "status": "pass", "duration_s": 0.0, "detail": "ok"}],
            }
            with temp_dir(prefix="minigpt-accept-") as tmp:
                self.assertEqual(acceptance.main(["--fast", "--out-dir", tmp]), 0)
                reports = sorted(Path(tmp).glob("acceptance-*.json"))
                marks = sorted(Path(tmp).glob("acceptance-*.md"))
                self.assertEqual(len(reports), 1)
                self.assertEqual(len(marks), 1)
                payload = json.loads(reports[0].read_text(encoding="utf-8"))
                self.assertTrue(payload["passed"])
                self.assertIn("MiniGPT 验收报告", marks[0].read_text(encoding="utf-8"))

            acceptance.run_acceptance = lambda fast=False, with_wheel=False: {
                "format": "minigpt-acceptance-v1",
                "created_at": "2026-12-02T00:00:00+0800",
                "environment": {
                    "version": "1.0.0",
                    "git_commit": "",
                    "python": "3.14.5",
                    "torch": None,
                    "platform": "test",
                },
                "fast": fast,
                "with_wheel": with_wheel,
                "passed": False,
                "checks": [{"name": "tests", "status": "fail", "duration_s": 0.0, "detail": "boom"}],
            }
            with temp_dir(prefix="minigpt-accept-fail-") as tmp:
                self.assertEqual(acceptance.main(["--out-dir", tmp]), 1)
        finally:
            acceptance.run_acceptance = original


if __name__ == "__main__":
    unittest.main()
