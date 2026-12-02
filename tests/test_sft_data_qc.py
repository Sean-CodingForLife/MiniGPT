"""SFT 数据质检回归：空值、重复、切分泄漏、覆盖率与 CLI。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from minigpt.tokenization.char import CharTokenizer
from scripts import sft_data_qc
from tests._tmp import temp_dir


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def _row(q: str, a: str, group: str | None = None, category: str = "test") -> dict:
    payload = {"q": q, "a": a, "category": category, "source": "unit"}
    if group is not None:
        payload["group"] = group
    return payload


class SftDataQcTests(unittest.TestCase):
    """覆盖 SftDataQcTests 相关行为。"""
    def test_clean_input_passes_and_reports_stats(self) -> None:
        """正常数据的统计口径：条数、长度、唯一值与重复答案比。"""
        with temp_dir(prefix="minigpt-qc-ok-") as tmp:
            path = _write_jsonl(
                Path(tmp) / "data.jsonl",
                [
                    _row("What is 1 + 1?", "2"),
                    _row("What is 2 + 2?", "4"),
                    _row("Say hi.", "hello"),
                ],
            )
            report = sft_data_qc.audit(input_path=path, min_answer_chars=1)
            self.assertTrue(report["passed"])
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["total_records"], 3)
            summary = report["splits"]["input"]
            self.assertEqual(summary["unique_questions"], 3)
            self.assertEqual(summary["unique_answers"], 3)
            self.assertEqual(summary["answer_chars"]["min"], 1.0)
            self.assertEqual(summary["answer_chars"]["max"], 5.0)

    def test_empty_duplicate_and_malformed_are_errors(self) -> None:
        """空答案、重复问题与坏 JSON 行都必须让质检失败。"""
        with temp_dir(prefix="minigpt-qc-bad-") as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(_row("Q1", "")),
                        json.dumps(_row("Q2", "ok")),
                        json.dumps(_row("q2", "dup")),
                        "{not-json",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = sft_data_qc.audit(input_path=path, min_answer_chars=1)
            self.assertFalse(report["passed"])
            joined = "\n".join(report["errors"])
            self.assertIn("为空的答案 a", joined)
            self.assertIn("问题重复", joined)
            self.assertIn("JSON 解析失败", joined)
            self.assertIn("data.jsonl:4", joined)
            self.assertEqual(sft_data_qc.main(["--input", str(path), "--min-answer-chars", "1"]), 1)

    def test_split_group_leakage_is_error(self) -> None:
        """同一 group 跨 train/val 即视为泄漏。"""
        with temp_dir(prefix="minigpt-qc-leak-") as tmp:
            data_dir = Path(tmp)
            _write_jsonl(data_dir / "train.jsonl", [_row("Q1", "A1", group="same")])
            _write_jsonl(data_dir / "val.jsonl", [_row("Q2", "A2", group="same")])
            _write_jsonl(data_dir / "test.jsonl", [_row("Q3", "A3", group="other")])
            report = sft_data_qc.audit(data_dir=data_dir)
            self.assertFalse(report["passed"])
            self.assertIn("group 泄漏", "\n".join(report["errors"]))
            self.assertEqual(report["group_leakage"]["overlap"], ["same"])

    def test_missing_test_split_is_error(self) -> None:
        """三份切分缺一不可。"""
        with temp_dir(prefix="minigpt-qc-missing-") as tmp:
            data_dir = Path(tmp)
            _write_jsonl(data_dir / "train.jsonl", [_row("Q1", "A1")])
            _write_jsonl(data_dir / "val.jsonl", [_row("Q2", "A2")])
            report = sft_data_qc.audit(data_dir=data_dir)
            self.assertFalse(report["passed"])
            self.assertIn("test.jsonl", "\n".join(report["errors"]))

    def test_tokenizer_coverage_warns_without_failing(self) -> None:
        """未登录字符只产生 warning；覆盖率写入报告。"""
        with temp_dir(prefix="minigpt-qc-tokenizer-") as tmp:
            base = Path(tmp)
            tokenizer = CharTokenizer.build("abc ")
            tokenizer.save(base / "tok")
            path = _write_jsonl(base / "data.jsonl", [_row("abc", "abc"), _row("abc z", "z")])
            report = sft_data_qc.audit(input_path=path, tokenizer_dir=base / "tok", min_answer_chars=1)
            self.assertTrue(report["passed"])
            self.assertLess(report["tokenizer"]["coverage"], 1.0)
            self.assertIn("z", report["tokenizer"]["unknown_chars"])
            self.assertTrue(any("覆盖率" in warning for warning in report["warnings"]))

    def test_cli_writes_json_report_and_exit_codes(self) -> None:
        """--json --output 落盘；输入不存在返回 2。"""
        with temp_dir(prefix="minigpt-qc-cli-") as tmp:
            base = Path(tmp)
            path = _write_jsonl(base / "data.jsonl", [_row("Q", "A")])
            output = base / "out" / "report.json"
            self.assertEqual(
                sft_data_qc.main(
                    ["--input", str(path), "--json", "--output", str(output), "--min-answer-chars", "1"]
                ),
                0,
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], "minigpt-sft-data-qc-v1")
            self.assertTrue(payload["passed"])
            self.assertEqual(sft_data_qc.main(["--input", str(base / "missing.jsonl")]), 2)


if __name__ == "__main__":
    unittest.main()
