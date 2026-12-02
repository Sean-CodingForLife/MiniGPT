"""SFT 数据质检：在训练前把空答案、重复、切分泄漏和长度异常挡在门外。

用法::

    python scripts/sft_data_qc.py --input data/demo_sft_en.jsonl
    python scripts/sft_data_qc.py --data-dir data/sft_demo_en --tokenizer-dir data/shakespeare_en
    python scripts/sft_data_qc.py --data-dir data/sft_demo_zh --json --output runs/_data-qc/zh.json

检查分两级：

* **error（退出码 1）**：JSON 解析失败、缺 ``q``/``a``、空问题/空答案、重复问题、
  train/val/test 的 group 交叉、空切分。
* **warn（退出码仍为 0）**：答案过短、答案重复率过高、类别过少、tokenizer 未覆盖。

只读，不修改数据；报告可写入 ``--output``。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPLITS = ("train", "val", "test")
DEFAULT_MIN_ANSWER_CHARS = 2


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """读取 JSONL；返回记录与逐行错误（不因单行坏掉而中止）。"""
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{lineno}: JSON 解析失败: {exc}")
                continue
            if not isinstance(value, dict):
                errors.append(f"{path.name}:{lineno}: 不是 JSON 对象")
                continue
            records.append(value)
    return records, errors


def _percentile(values: list[int], fraction: float) -> float:
    """线性插值分位数（空列表返回 0）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _length_stats(values: list[int]) -> dict[str, float]:
    """长度统计：min/p50/p90/max/mean。"""
    if not values:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": float(min(values)),
        "p50": round(_percentile(values, 0.5), 2),
        "p90": round(_percentile(values, 0.9), 2),
        "max": float(max(values)),
        "mean": round(sum(values) / len(values), 2),
    }


def _check_records(
    records: list[dict[str, Any]],
    name: str,
    errors: list[str],
    warnings: list[str],
    seen_questions: dict[str, str],
    min_answer_chars: int,
) -> None:
    """逐条检查必填字段、空值、重复与长度。"""
    for index, record in enumerate(records, 1):
        question = record.get("q")
        answer = record.get("a")
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{name}#{index}: 缺少或为空的问题 q")
            continue
        if not isinstance(answer, str) or not answer.strip():
            errors.append(f"{name}#{index}: 缺少或为空的答案 a（问题: {question[:40]!r}）")
            continue
        key = " ".join(question.casefold().split())
        if key in seen_questions:
            errors.append(f"{name}#{index}: 问题重复（首次出现于 {seen_questions[key]}）: {question[:60]!r}")
        else:
            seen_questions[key] = f"{name}#{index}"
        if len(answer.strip()) < min_answer_chars:
            warnings.append(f"{name}#{index}: 答案过短（{len(answer.strip())} 字符）: {question[:40]!r}")


def _group_of(record: dict[str, Any]) -> str:
    """取 group；缺省退化为归一化问题。"""
    group = record.get("group")
    if isinstance(group, str) and group.strip():
        return group.strip()
    question = str(record.get("q", ""))
    return " ".join(question.casefold().split())


def _summary(records: list[dict[str, Any]], min_answer_chars: int) -> dict[str, Any]:
    """数据分布摘要：条数、类别、来源、长度、答案多样性。"""
    answers = [str(record.get("a", "")).strip() for record in records]
    questions = [str(record.get("q", "")).strip() for record in records]
    answer_lengths = [len(answer) for answer in answers]
    question_lengths = [len(question) for question in questions]
    answer_counts = Counter(answers)
    repeated = sum(count - 1 for count in answer_counts.values() if count > 1)
    return {
        "count": len(records),
        "categories": dict(sorted(Counter(str(r.get("category", "unknown")) for r in records).items())),
        "sources": dict(sorted(Counter(str(r.get("source", "unknown")) for r in records).items())),
        "question_chars": _length_stats(question_lengths),
        "answer_chars": _length_stats(answer_lengths),
        "unique_questions": len({q.casefold() for q in questions}),
        "unique_answers": len(answer_counts),
        "duplicate_answer_ratio": round(repeated / max(1, len(records)), 4),
        "short_answers": sum(1 for length in answer_lengths if length < min_answer_chars),
        "empty_answers": sum(1 for answer in answers if not answer),
    }


def audit(
    input_path: Path | None = None,
    data_dir: Path | None = None,
    tokenizer_dir: Path | None = None,
    min_answer_chars: int = DEFAULT_MIN_ANSWER_CHARS,
) -> dict[str, Any]:
    """执行质检并返回报告字典（不抛业务异常，错误写进报告）。"""
    errors: list[str] = []
    warnings: list[str] = []
    seen: dict[str, str] = {}
    splits: dict[str, list[dict[str, Any]]] = {}
    files: list[str] = []

    if input_path is not None:
        records, read_errors = _read_jsonl(input_path)
        errors.extend(read_errors)
        files.append(str(input_path))
        splits["input"] = records
    elif data_dir is not None:
        for split in SPLITS:
            path = data_dir / f"{split}.jsonl"
            if not path.is_file():
                errors.append(f"缺少切分文件: {path}")
                continue
            records, read_errors = _read_jsonl(path)
            errors.extend(read_errors)
            files.append(str(path))
            splits[split] = records
            if not records:
                errors.append(f"切分为空: {path}")
    else:
        raise ValueError("必须提供 input_path 或 data_dir")

    for name, records in splits.items():
        _check_records(records, name, errors, warnings, seen, min_answer_chars)

    group_sets: dict[str, set[str]] = {}
    if all(split in splits for split in SPLITS):
        for split in SPLITS:
            group_sets[split] = {_group_of(record) for record in splits[split]}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                preview = sorted(overlap)[:5]
                errors.append(f"group 泄漏：{left} 与 {right} 共享 {len(overlap)} 组，例如 {preview}")

    tokenizer_report = None
    if tokenizer_dir is not None:
        try:
            from minigpt.tokenization.char import CharTokenizer

            tokenizer = CharTokenizer.load(tokenizer_dir)
            all_text = "".join(str(record.get("q", "")) + str(record.get("a", "")) for records in splits.values() for record in records)
            unknown = sorted({char for char in all_text if tokenizer.encode(char)[0] == tokenizer.unk_id})
            coverage = 1.0 if not all_text else 1.0 - sum(all_text.count(char) for char in unknown) / len(all_text)
            tokenizer_report = {
                "dir": str(tokenizer_dir),
                "vocab_size": tokenizer.vocab_size,
                "coverage": round(coverage, 6),
                "unknown_chars": unknown[:50],
                "unknown_char_count": len(unknown),
            }
            if coverage < 0.99:
                warnings.append(f"tokenizer 覆盖率偏低: {coverage:.4f}")
        except Exception as exc:  # noqa: BLE001 - 质检不应因 tokenizer 失败而崩溃
            errors.append(f"tokenizer 检查失败: {type(exc).__name__}: {exc}")

    summaries = {name: _summary(records, min_answer_chars) for name, records in splits.items()}
    total_records = sum(summary["count"] for summary in summaries.values())
    for name, summary in summaries.items():
        if summary["duplicate_answer_ratio"] >= 0.5 and summary["count"] >= 20:
            warnings.append(f"{name}: 重复答案比例过高（{summary['duplicate_answer_ratio']:.2%}）")
        if len(summary["categories"]) < 3 and summary["count"] >= 50:
            warnings.append(f"{name}: 类别过少（{len(summary['categories'])}）")

    return {
        "format": "minigpt-sft-data-qc-v1",
        "files": files,
        "total_records": total_records,
        "min_answer_chars": min_answer_chars,
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "splits": summaries,
        "group_leakage": {
            "checked": bool(group_sets),
            "overlap": sorted((group_sets.get("train", set()) & group_sets.get("val", set())) |
                              (group_sets.get("train", set()) & group_sets.get("test", set())) |
                              (group_sets.get("val", set()) & group_sets.get("test", set())))[:20],
        },
        "tokenizer": tokenizer_report,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """把报告渲染成 Markdown。"""
    lines = [
        "# SFT 数据质检报告",
        "",
        f"- 结论：{'通过' if report['passed'] else '未通过'}",
        f"- 总条数：{report['total_records']}",
        f"- 错误：{len(report['errors'])}；警告：{len(report['warnings'])}",
        "",
        "| 切分 | 条数 | 问长 p50/p90 | 答长 p50/p90 | 唯一问题 | 唯一答案 | 重复答案比 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, summary in report["splits"].items():
        lines.append(
            f"| {name} | {summary['count']} | {summary['question_chars']['p50']}/{summary['question_chars']['p90']} "
            f"| {summary['answer_chars']['p50']}/{summary['answer_chars']['p90']} "
            f"| {summary['unique_questions']} | {summary['unique_answers']} | {summary['duplicate_answer_ratio']:.2%} |"
        )
    if report["tokenizer"]:
        tokenizer = report["tokenizer"]
        lines.append("")
        lines.append(f"Tokenizer 覆盖率：{tokenizer['coverage']:.4%}（V={tokenizer['vocab_size']}，未登录字符 {tokenizer['unknown_char_count']}）")
    for title, items in (("错误", report["errors"]), ("警告", report["warnings"])):
        if items:
            lines.append("")
            lines.append(f"## {title}")
            lines.extend(f"- {item}" for item in items)
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """命令行入口：0 通过（含警告），1 有错误，2 参数错误。"""
    parser = argparse.ArgumentParser(description="Audit SFT JSONL data before training")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="单个 JSONL 文件")
    source.add_argument("--data-dir", help="含 train/val/test.jsonl 的目录")
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--min-answer-chars", type=int, default=DEFAULT_MIN_ANSWER_CHARS)
    parser.add_argument("--json", action="store_true", help="输出 JSON 而不是 Markdown 摘要")
    parser.add_argument("--output", default=None, help="把报告写入文件")
    args = parser.parse_args(argv)

    input_path = Path(args.input).expanduser().resolve() if args.input else None
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else None
    tokenizer_dir = Path(args.tokenizer_dir).expanduser().resolve() if args.tokenizer_dir else None
    if input_path is not None and not input_path.is_file():
        print(f"error: 文件不存在: {input_path}", file=sys.stderr)
        return 2
    if data_dir is not None and not data_dir.is_dir():
        print(f"error: 目录不存在: {data_dir}", file=sys.stderr)
        return 2
    try:
        report = audit(input_path, data_dir, tokenizer_dir, args.min_answer_chars)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(report, ensure_ascii=False, indent=2) if args.json else render_markdown(report)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        print(json.dumps({"report": str(output), "passed": report["passed"]}, ensure_ascii=False))
    else:
        print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
