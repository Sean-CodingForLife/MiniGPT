"""运维脚本回归：巡检告警口径与备份/校验/恢复闭环。"""

from __future__ import annotations

import json
import os
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import unittest

from scripts import backup_runs, benchmark, healthcheck
from tests._tmp import temp_dir

try:
    import torch
except ImportError:  # pragma: no cover - 无 torch 的看板环境
    torch = None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _make_run(runs_dir: Path, run_id: str, *, status: str = "completed", **extra) -> Path:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    payload = {"status": status, "step": 3, "updated_at": datetime.now(timezone.utc).isoformat()}
    payload.update(extra)
    _write_json(run_dir / "status.json", payload)
    (run_dir / "metrics.csv").write_text("step,train_loss\n1,2.0\n", encoding="utf-8")
    (run_dir / "training_report.json").write_text('{"status": "completed"}', encoding="utf-8")
    (run_dir / "last.pt").write_bytes(b"checkpoint-bytes")
    return run_dir


class HealthcheckTests(unittest.TestCase):
    """巡检脚本的告警码与退出码。"""

    def test_healthy_run_has_no_alerts(self) -> None:
        with temp_dir(prefix="minigpt-health-") as tmp:
            runs_dir = Path(tmp) / "runs"
            _make_run(runs_dir, "healthy-run")
            report = healthcheck.scan(runs_dir, min_free_gb=0)
            self.assertEqual(report["alerts"], [])
            self.assertEqual(healthcheck.main(["--runs-dir", str(runs_dir), "--min-free-gb", "0"]), 0)

    def test_running_with_dead_pid_is_critical(self) -> None:
        with temp_dir(prefix="minigpt-health-pid-") as tmp:
            runs_dir = Path(tmp) / "runs"
            _make_run(runs_dir, "dead-run", status="running", pid=999_999_999)
            codes = [alert["code"] for alert in healthcheck.scan(runs_dir, min_free_gb=0)["alerts"]]
            self.assertIn("stale_pid", codes)
            self.assertEqual(healthcheck.main(["--runs-dir", str(runs_dir), "--min-free-gb", "0"]), 1)

    def test_running_with_old_heartbeat_is_critical(self) -> None:
        with temp_dir(prefix="minigpt-health-hb-") as tmp:
            runs_dir = Path(tmp) / "runs"
            old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
            _make_run(runs_dir, "slow-run", status="running", pid=os.getpid(), updated_at=old)
            codes = [alert["code"] for alert in healthcheck.scan(runs_dir, stale_seconds=60, min_free_gb=0)["alerts"]]
            self.assertIn("stale_heartbeat", codes)

    def test_failed_and_incomplete_runs_are_reported(self) -> None:
        with temp_dir(prefix="minigpt-health-bad-") as tmp:
            runs_dir = Path(tmp) / "runs"
            _make_run(runs_dir, "failed-run", status="failed", error="boom")
            incomplete = runs_dir / "incomplete-run"
            incomplete.mkdir()
            _write_json(incomplete / "status.json", {"status": "completed"})
            codes = [alert["code"] for alert in healthcheck.scan(runs_dir, min_free_gb=0)["alerts"]]
            self.assertIn("failed", codes)
            self.assertIn("missing_checkpoint", codes)
            self.assertIn("missing_report", codes)

    def test_underscore_aux_dirs_are_skipped(self) -> None:
        """``runs/_reports`` 等辅助目录不是 run，不能被巡检误报。"""
        with temp_dir(prefix="minigpt-health-aux-") as tmp:
            runs_dir = Path(tmp) / "runs"
            _make_run(runs_dir, "healthy-run")
            (runs_dir / "_reports").mkdir()
            (runs_dir / "_reports" / "acceptance.json").write_text("{}", encoding="utf-8")
            report = healthcheck.scan(runs_dir, min_free_gb=0)
            self.assertEqual(report["alerts"], [])
            self.assertEqual(report["runs"], ["healthy-run"])

    def test_missing_status_is_reported(self) -> None:
        with temp_dir(prefix="minigpt-health-nostatus-") as tmp:
            runs_dir = Path(tmp) / "runs"
            (runs_dir / "draft-run").mkdir(parents=True)
            codes = [alert["code"] for alert in healthcheck.scan(runs_dir, min_free_gb=0)["alerts"]]
            self.assertIn("missing_status", codes)


class BackupRestoreTests(unittest.TestCase):
    """备份 → 校验 → 恢复；篡改必须被发现。"""

    def test_backup_verify_restore_roundtrip(self) -> None:
        with temp_dir(prefix="minigpt-backup-") as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            run_dir = _make_run(runs_dir, "run-a")
            (run_dir / "eval_test").mkdir()
            (run_dir / "eval_test" / "evaluation.json").write_text('{"loss": 1.0}', encoding="utf-8")
            archive = base / "backup.zip"

            manifest = backup_runs.backup(runs_dir, archive)
            self.assertIn("run-a", manifest["runs"])
            self.assertTrue(archive.is_file())
            backup_runs.verify(archive)

            restored_dir = base / "restored"
            restored = backup_runs.restore(archive, restored_dir)
            self.assertEqual(restored, ["run-a"])
            self.assertEqual(
                (restored_dir / "run-a" / "eval_test" / "evaluation.json").read_text(encoding="utf-8"),
                '{"loss": 1.0}',
            )
            self.assertEqual((restored_dir / "run-a" / "last.pt").read_bytes(), b"checkpoint-bytes")

    def test_tampered_member_is_detected(self) -> None:
        with temp_dir(prefix="minigpt-backup-tamper-") as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            _make_run(runs_dir, "run-a")
            archive = base / "backup.zip"
            backup_runs.backup(runs_dir, archive)

            broken = base / "broken.zip"
            with zipfile.ZipFile(archive) as source, zipfile.ZipFile(broken, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name.endswith("metrics.csv"):
                        data = b"step,train_loss\n1,9.9\n"
                    target.writestr(name, data)
            with self.assertRaises(ValueError) as ctx:
                backup_runs.verify(broken)
            self.assertIn("hash mismatch", str(ctx.exception))

    def test_restore_refuses_to_overwrite_without_force(self) -> None:
        with temp_dir(prefix="minigpt-backup-force-") as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            _make_run(runs_dir, "run-a")
            archive = base / "backup.zip"
            backup_runs.backup(runs_dir, archive)
            with self.assertRaises(FileExistsError):
                backup_runs.restore(archive, runs_dir)
            restored = backup_runs.restore(archive, runs_dir, force=True)
            self.assertEqual(restored, ["run-a"])

    def test_backup_rejects_unknown_run(self) -> None:
        with temp_dir(prefix="minigpt-backup-missing-") as tmp:
            base = Path(tmp)
            (base / "runs").mkdir()
            with self.assertRaises(FileNotFoundError):
                backup_runs.backup(base / "runs", base / "x.zip", ["nope"])

    def test_cli_exit_codes(self) -> None:
        with temp_dir(prefix="minigpt-backup-cli-") as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            _make_run(runs_dir, "run-a")
            archive = base / "backup.zip"
            self.assertEqual(
                backup_runs.main(["backup", "--runs-dir", str(runs_dir), "--output", str(archive)]),
                0,
            )
            self.assertEqual(backup_runs.main(["verify", str(archive)]), 0)
            self.assertEqual(backup_runs.main(["verify", str(base / "missing.zip")]), 1)


class BenchmarkTests(unittest.TestCase):
    """性能基线的数据构造、计时与报告落盘。"""

    def test_measure_returns_median_and_bounds(self) -> None:
        """计时结果必须包含 median/min/max，且 min <= median <= max。"""
        ticks = iter([0.0, 0.1, 0.2, 0.4, 0.5, 0.9])
        original = benchmark.time.perf_counter
        benchmark.time.perf_counter = lambda: next(ticks)
        try:
            result = benchmark._measure(lambda: None, 3)
        finally:
            benchmark.time.perf_counter = original
        self.assertEqual(result["min_ms"], 100.0)
        self.assertEqual(result["max_ms"], 400.0)
        self.assertEqual(result["median_ms"], 200.0)
        self.assertLessEqual(result["min_ms"], result["median_ms"])
        self.assertLessEqual(result["median_ms"], result["max_ms"])

    def test_make_data_matches_pretrain_source_contract(self) -> None:
        """临时数据必须带 meta/sha256，并能被 PretrainSource 正常加载。"""
        from minigpt.data.sources import PretrainSource

        with temp_dir(prefix="minigpt-bench-data-") as tmp:
            data_dir = benchmark._make_data(Path(tmp), "hello benchmark " * 40)
            meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(set(meta["splits"]), {"train", "val", "test"})
            for split in meta["splits"].values():
                self.assertEqual(len(split["sha256"]), 64)
                self.assertGreater(split["bytes"], 0)
            source = PretrainSource(data_dir)
            batch = source.train_batch(batch_size=2, block_size=8)
            self.assertEqual(len(batch["x"]), 2)
            self.assertEqual(len(batch["x"][0]), 8)

    def test_main_writes_baseline_report(self) -> None:
        """CLI 必须把结果写入 baseline-*.json，并保留 quick/iterations 标记。"""
        original = benchmark.benchmark
        benchmark.benchmark = lambda base, iterations, quick: {
            "created_at": "2026-12-02T00:00:00+0800",
            "python": "3.14.5",
            "torch": "2.15.0",
            "platform": "test",
            "cpu_count": 4,
            "data_dir": str(base),
            "iterations": iterations,
            "quick": quick,
            "results": {"api_health": {"median_ms": 1.0, "min_ms": 0.9, "max_ms": 1.1}},
        }
        try:
            with temp_dir(prefix="minigpt-bench-main-") as tmp:
                self.assertEqual(benchmark.main(["--quick", "--iterations", "2", "--out-dir", tmp]), 0)
                reports = sorted(Path(tmp).glob("baseline-*.json"))
                self.assertEqual(len(reports), 1)
                report = json.loads(reports[0].read_text(encoding="utf-8"))
                self.assertTrue(report["quick"])
                self.assertEqual(report["iterations"], 2)
                self.assertIn("api_health", report["results"])
        finally:
            benchmark.benchmark = original


@unittest.skipIf(torch is None, "torch not installed")
class BenchmarkSmokeTests(unittest.TestCase):
    """真实跑一遍 quick 基准，防止张量/接口回归。"""

    def test_quick_benchmark_runs_core_paths(self) -> None:
        with temp_dir(prefix="minigpt-bench-smoke-") as tmp:
            report = benchmark.benchmark(Path(tmp), iterations=1, quick=True)
        self.assertEqual(report["quick"], True)
        for key in (
            "data_batch",
            "torch_train_step",
            "pure_forward",
            "pure_generate_8",
            "torch_generate_8",
            "api_health",
            "api_list_runs",
        ):
            self.assertIn(key, report["results"])
            self.assertIn("median_ms", report["results"][key])


if __name__ == "__main__":
    unittest.main()
