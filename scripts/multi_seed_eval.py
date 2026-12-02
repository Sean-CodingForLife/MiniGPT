"""多 seed 评估：同一 checkpoint 用多个随机种子评估，给出均值/标准差/极值。

为什么需要
----------
单次评估的生成指标（EM、空回答率、重复率）受采样随机性影响很大，单点数字
容易误导。本脚本固定数据与 batch 选择，只改变 ``--seed``，把结果聚合成
``mean ± std``，并保留每个 seed 的原始报告。

用法::

    python scripts/multi_seed_eval.py --checkpoint runs/demo-en-sft/best.pt --split test
    python scripts/multi_seed_eval.py --checkpoint ... --seeds 1,2,3,4,5 --stage sft --data_dir data/sft_demo_en

输出：``<checkpoint 目录>/eval_<split>_multiseed/evaluation_multi_seed.json``
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if ROOT not in sys.path:
    sys.path.insert(0, str(ROOT))

TOP_FIELDS = ("loss", "answer_loss", "perplexity", "bpc", "tokens")
METRIC_FIELDS = (
    "count",
    "empty_rate",
    "exact_match",
    "char_f1",
    "repetition_rate",
    "eos_rate",
    "truncated_rate",
)


def _numbers(reports: list[dict]) -> dict[str, list[float]]:
    """把每份报告里的数值字段收集成 ``{field: [values]}``。"""
    collected: dict[str, list[float]] = {}
    for report in reports:
        for field in TOP_FIELDS:
            value = report.get(field)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                collected.setdefault(field, []).append(float(value))
        metrics = report.get("metrics")
        if isinstance(metrics, dict):
            for field in METRIC_FIELDS:
                value = metrics.get(field)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    collected.setdefault(f"metrics.{field}", []).append(float(value))
    return collected


def aggregate(reports: list[dict]) -> dict[str, dict]:
    """聚合多份评估报告：``{field: {mean, std, min, max, n}}``。"""
    result: dict[str, dict] = {}
    for field, values in _numbers(reports).items():
        result[field] = {
            "mean": round(statistics.fmean(values), 6),
            "std": round(statistics.pstdev(values), 6) if len(values) > 1 else 0.0,
            "min": round(min(values), 6),
            "max": round(max(values), 6),
            "n": len(values),
        }
    return result


def _run_seed(checkpoint: Path, seed: int, seed_dir: Path, args: argparse.Namespace) -> dict:
    """用子进程跑一次 evaluate.py（隔离 RNG/全局状态），返回报告。"""
    command = [
        sys.executable,
        str(ROOT / "evaluate.py"),
        "--checkpoint", str(checkpoint),
        "--split", args.split,
        "--seed", str(seed),
        "--output_dir", str(seed_dir),
        "--num_batches", str(args.num_batches),
        "--max_samples", str(args.max_samples),
        "--max_new_tokens", str(args.max_new_tokens),
        "--device", args.device,
    ]
    if args.stage:
        command.extend(["--stage", args.stage])
    if args.data_dir:
        command.extend(["--data_dir", args.data_dir])
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"seed {seed} 评估失败（exit={completed.returncode}）\n"
            f"--- stdout ---\n{completed.stdout[-2000:]}\n--- stderr ---\n{completed.stderr[-2000:]}"
        )
    path = seed_dir / "evaluation.json"
    if not path.is_file():
        raise FileNotFoundError(f"seed {seed} 没有生成 {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """命令行入口：逐 seed 评估并聚合。"""
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint across multiple seeds")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage", choices=["pretrain", "sft"], default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--num_batches", type=int, default=20)
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 2
    seeds = []
    for item in args.seeds.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            seeds.append(int(item))
        except ValueError:
            print(f"非法 seed: {item}", file=sys.stderr)
            return 2
    if not seeds:
        print("至少需要一个 seed", file=sys.stderr)
        return 2

    out_dir = Path(args.output).expanduser().resolve() if args.output else (
        checkpoint.parent / f"eval_{args.split}_multiseed"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    summary = []
    for seed in seeds:
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        report = _run_seed(checkpoint, seed, seed_dir, args)
        reports.append(report)
        summary.append(
            {
                "seed": seed,
                "loss": report.get("loss", report.get("answer_loss")),
                "perplexity": report.get("perplexity"),
                "metrics": {key: (report.get("metrics") or {}).get(key) for key in METRIC_FIELDS},
            }
        )
    aggregated = {
        "format": "minigpt-multi-seed-eval-v1",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": reports[0].get("checkpoint_sha256"),
        "split": args.split,
        "seeds": seeds,
        "per_seed": summary,
        "aggregate": aggregate(reports),
    }
    path = out_dir / "evaluation_multi_seed.json"
    path.write_text(json.dumps(aggregated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(path), "aggregate": aggregated["aggregate"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
