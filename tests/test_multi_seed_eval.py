"""多 seed 评估回归：聚合口径、子进程编排与输出格式。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts import multi_seed_eval
from tests._tmp import temp_dir


class AggregateTests(unittest.TestCase):
    """覆盖 AggregateTests 相关行为。"""
    def test_aggregate_mean_std_and_ranges(self) -> None:
        """聚合必须给出 mean/std/min/max/n，并跳过缺失与非法数值。"""
        reports = [
            {"loss": 2.0, "perplexity": 7.0, "metrics": {"exact_match": 0.0, "empty_rate": 0.5}},
            {"loss": 4.0, "perplexity": 9.0, "metrics": {"exact_match": 1.0, "empty_rate": 0.1}},
            {"loss": float("nan"), "metrics": {"exact_match": 0.5, "empty_rate": None}},
            {"metrics": {}},
        ]
        result = multi_seed_eval.aggregate(reports)
        self.assertEqual(result["loss"]["mean"], 3.0)
        self.assertEqual(result["loss"]["std"], 1.0)
        self.assertEqual(result["loss"]["min"], 2.0)
        self.assertEqual(result["loss"]["max"], 4.0)
        self.assertEqual(result["loss"]["n"], 2)
        self.assertEqual(result["metrics.exact_match"]["mean"], 0.5)
        self.assertEqual(result["metrics.empty_rate"]["n"], 2)
        self.assertEqual(result["metrics.empty_rate"]["min"], 0.1)
        self.assertNotIn("tokens", result)

    def test_single_report_has_zero_std(self) -> None:
        """单份报告的标准差固定为 0，避免 pstdev 空集错误。"""
        result = multi_seed_eval.aggregate([{"loss": 1.25}])
        self.assertEqual(result["loss"], {"mean": 1.25, "std": 0.0, "min": 1.25, "max": 1.25, "n": 1})


class MultiSeedMainTests(unittest.TestCase):
    """覆盖 MultiSeedMainTests 相关行为。"""
    def test_main_runs_each_seed_and_writes_report(self) -> None:
        """每个 seed 调一次评估，最终 JSON 保留逐 seed 摘要与 checkpoint 哈希。"""
        calls: list[tuple[int, Path]] = []
        original = multi_seed_eval._run_seed

        def fake_run(checkpoint: Path, seed: int, seed_dir: Path, args) -> dict:
            calls.append((seed, seed_dir))
            report = {
                "loss": 1.0 + seed / 10,
                "perplexity": 2.0 + seed,
                "checkpoint_sha256": "abc123",
                "metrics": {"exact_match": seed / 10, "empty_rate": 0.0},
            }
            (seed_dir / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
            return report

        multi_seed_eval._run_seed = fake_run
        try:
            with temp_dir(prefix="minigpt-multiseed-") as tmp:
                base = Path(tmp)
                checkpoint = base / "best.pt"
                checkpoint.write_bytes(b"fake-checkpoint")
                out_dir = base / "out"
                code = multi_seed_eval.main(
                    [
                        "--checkpoint", str(checkpoint),
                        "--seeds", "1,3",
                        "--split", "val",
                        "--output", str(out_dir),
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual([seed for seed, _ in calls], [1, 3])
                report = json.loads((out_dir / "evaluation_multi_seed.json").read_text(encoding="utf-8"))
                self.assertEqual(report["format"], "minigpt-multi-seed-eval-v1")
                self.assertEqual(report["checkpoint_sha256"], "abc123")
                self.assertEqual(report["seeds"], [1, 3])
                self.assertEqual(len(report["per_seed"]), 2)
                self.assertEqual(report["aggregate"]["loss"]["mean"], 1.2)
                self.assertTrue((out_dir / "seed_1" / "evaluation.json").is_file())
                self.assertTrue((out_dir / "seed_3" / "evaluation.json").is_file())
        finally:
            multi_seed_eval._run_seed = original

    def test_missing_checkpoint_and_bad_seed_exit_two(self) -> None:
        """输入错误用退出码 2，不启动任何评估。"""
        with temp_dir(prefix="minigpt-multiseed-bad-") as tmp:
            base = Path(tmp)
            self.assertEqual(multi_seed_eval.main(["--checkpoint", str(base / "nope.pt")]), 2)
            checkpoint = base / "best.pt"
            checkpoint.write_bytes(b"x")
            self.assertEqual(multi_seed_eval.main(["--checkpoint", str(checkpoint), "--seeds", "1,x"]), 2)
            self.assertEqual(multi_seed_eval.main(["--checkpoint", str(checkpoint), "--seeds", " , "]), 2)


if __name__ == "__main__":
    unittest.main()
