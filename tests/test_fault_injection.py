"""故障注入：进程被强杀、checkpoint 损坏、写盘失败、评估进程消失。

这些场景的共同要求是**失败闭锁**：不能静默把失败当成功，也不能破坏已有产物。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

from minigpt.config import Config
from minigpt.data import download
from minigpt.pure.backend import PureBackend
from minigpt.pure.checkpoint import load_pure_checkpoint
from minigpt.training.trainer import Trainer
from minigpt.web.server import DashboardApp
from scripts import healthcheck
from tests._tmp import make_pretrain_data, temp_dir

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _pretrain_cmd(base: Path, data_dir: Path, run_name: str, max_steps: int, *extra: str) -> list[str]:
    """构造一个最小的 pure 后端预训练命令（秒级/步，适合故障注入）。"""
    return [
        PYTHON, str(ROOT / "pretrain.py"),
        "--project_root", str(base),
        "--data_dir", str(data_dir),
        "--runs_dir", str(base / "runs"),
        "--run_name", run_name,
        "--backend_type", "pure",
        "--device", "cpu",
        "--n_layer", "1", "--n_head", "1", "--n_embd", "8",
        "--block_size", "8", "--batch_size", "2",
        "--dropout", "0", "--max_steps", str(max_steps),
        "--warmup_steps", "0", "--eval_interval", "5", "--eval_iters", "1",
        "--save_interval", "5", "--log_interval", "5", "--patience", "0",
        *extra,
    ]


class HardKillRecoveryTests(unittest.TestCase):
    """训练进程被强杀后：磁盘档案可被巡检发现，且能续训。"""

    def test_killed_training_is_detected_and_resumable(self) -> None:
        env = os.environ.copy()
        env.setdefault("PYTHONHASHSEED", "0")
        with temp_dir(prefix="minigpt-fault-kill-") as tmp:
            base = Path(tmp)
            data_dir = make_pretrain_data(base)
            run_dir = base / "runs" / "crash-run"
            process = subprocess.Popen(
                _pretrain_cmd(base, data_dir, "crash-run", 500),
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                checkpoint = run_dir / "last.mgckpt"
                status_file = run_dir / "status.json"
                deadline = time.time() + 120
                # 等到“checkpoint + status”都落盘再杀：只等 checkpoint 可能在
                # 状态文件初始化前就命中，导致测试得到 missing_status 而不是 stale_pid。
                while time.time() < deadline and not (checkpoint.is_file() and status_file.is_file()):
                    if process.poll() is not None:
                        self.fail(f"训练进程提前退出（exit={process.returncode}）")
                    time.sleep(0.1)
                self.assertTrue(checkpoint.is_file(), "训练未产出 last.mgckpt")
                self.assertTrue(status_file.is_file(), "训练未写出 status.json")
                # 让刚完成的原子替换落稳，避免在 replace 中间被强杀导致
                # status.json 处于 Windows 的短暂时序状态。
                time.sleep(0.2)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=30)

            # 硬杀不会给训练器收尾机会：status 仍是 running，巡检必须报出来。
            alerts = healthcheck.scan(base / "runs", min_free_gb=0)["alerts"]
            codes = {alert["code"] for alert in alerts}
            self.assertIn("stale_pid", codes)

            saved = load_pure_checkpoint(checkpoint)
            start_step = int(saved["iter_num"])
            self.assertGreaterEqual(start_step, 5)

            # 续训：从 last 接着跑，退出码 0，步数前进。
            resume = subprocess.run(
                _pretrain_cmd(
                    base, data_dir, "crash-run", start_step + 3,
                    "--resume", "auto",
                ),
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            self.assertEqual(resume.returncode, 0, resume.stdout[-2000:] + resume.stderr[-2000:])
            payload = load_pure_checkpoint(checkpoint)
            self.assertEqual(int(payload["iter_num"]), start_step + 3)
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "completed")


class CorruptArtifactTests(unittest.TestCase):
    """损坏的 checkpoint 必须明确失败，且不改写已有运行配置。"""

    def test_resume_with_corrupt_checkpoint_keeps_metadata(self) -> None:
        with temp_dir(prefix="minigpt-fault-corrupt-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "broken-run"
            run_dir.mkdir(parents=True)
            (run_dir / "run_config.json").write_text('{"frozen": true}', encoding="utf-8")
            (run_dir / "status.json").write_text('{"status": "stopped"}', encoding="utf-8")
            (run_dir / "last.mgckpt").write_bytes(b"not a pure checkpoint")
            config = Config(
                project_root=str(base),
                data_dir=str(make_pretrain_data(base)),
                runs_dir=str(base / "runs"),
                run_name="broken-run",
                resume="auto",
                backend_type="pure",
                n_layer=1, n_head=1, n_embd=8, block_size=8, dropout=0.0,
                batch_size=2, max_steps=3, patience=0, callbacks="",
            )
            config.resolve_paths()
            backend = PureBackend(config)
            model = backend.build_model(config, 20)
            optimizer = backend.build_optimizer(model, config)
            tokenizer = mock.Mock()
            tokenizer.state_dict.return_value = {"vocab_size": 20}
            tokenizer.vocab_size = 20
            with self.assertRaises(Exception):
                Trainer(
                    config=config,
                    backend=backend,
                    model=model,
                    optimizer=optimizer,
                    tokenizer=tokenizer,
                    data_source=mock.Mock(metadata={}),
                    resume=True,
                )
            self.assertEqual(
                (run_dir / "run_config.json").read_text(encoding="utf-8"),
                '{"frozen": true}',
                "续训失败不能覆盖原始 run_config.json",
            )

    def test_write_failure_is_not_swallowed(self) -> None:
        with temp_dir(prefix="minigpt-fault-disk-") as tmp:
            base = Path(tmp)
            config = Config(
                project_root=str(base),
                data_dir=str(base),
                runs_dir=str(base / "runs"),
                run_name="disk-run",
                backend_type="pure",
                n_layer=1, n_head=1, n_embd=8, block_size=8, dropout=0.0,
                batch_size=2, max_steps=1, patience=0, callbacks="",
            )
            config.resolve_paths()
            backend = PureBackend(config)
            model = backend.build_model(config, 20)
            optimizer = backend.build_optimizer(model, config)
            tokenizer = mock.Mock()
            tokenizer.state_dict.return_value = {"vocab_size": 20}
            tokenizer.vocab_size = 20
            with mock.patch(
                "minigpt.training.trainer.atomic_write_json",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    Trainer(
                        config=config,
                        backend=backend,
                        model=model,
                        optimizer=optimizer,
                        tokenizer=tokenizer,
                        data_source=mock.Mock(metadata={}),
                    )

    def test_interrupted_evaluation_is_reported_failed(self) -> None:
        with temp_dir(prefix="minigpt-fault-eval-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "eval-run"
            run_dir.mkdir(parents=True)
            (run_dir / "eval_status.json").write_text(
                json.dumps(
                    {
                        "kind": "evaluation",
                        "status": "running",
                        "pid": 999_999_999,
                        "eval_dir": "eval_test",
                    }
                ),
                encoding="utf-8",
            )
            app = DashboardApp(project_root=base, runs_dir=base / "runs", web_dir=ROOT / "web")
            try:
                status = app.evaluate_status("eval-run")
            finally:
                app.close()
            self.assertEqual(status["status"], "failed")
            self.assertFalse(status["active"])
            self.assertIn("评估进程已不在运行", status["error"])


class StaleStatusTests(unittest.TestCase):
    """服务重启后：磁盘上的 running 状态不能挡住续训判定。"""

    def test_record_from_disk_downgrades_dead_running_status(self) -> None:
        with temp_dir(prefix="minigpt-fault-restart-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "restart-run"
            run_dir.mkdir(parents=True)
            (run_dir / "resolved_config.json").write_text(
                json.dumps({"stage": "pretrain", "max_steps": 5}), encoding="utf-8"
            )
            (run_dir / "status.json").write_text(
                json.dumps({"status": "running", "pid": 999_999_999}), encoding="utf-8"
            )
            app = DashboardApp(
                project_root=base,
                runs_dir=base / "runs",
                web_dir=ROOT / "web",
                command_builder=lambda config, root, path: [sys.executable, "-c", "pass"],
            )
            try:
                record = app.job_manager._record_from_disk("restart-run")
            finally:
                app.close()
            self.assertEqual(record.status, "stopped")


class NetworkFailureTests(unittest.TestCase):
    """断网/截断：必须重试、回退，且不留下半个缓存文件。"""

    class _Response:
        def __init__(self, data: bytes, length: int | None = None):
            self.data = data
            self.length = len(data) if length is None else length
            self.headers = {"Content-Length": str(self.length)}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, limit: int) -> bytes:
            return self.data[:limit]

    def test_fetch_retries_on_network_error(self) -> None:
        calls: list[str] = []

        def fail(url: str, timeout: float):
            calls.append(url)
            raise URLError("network unreachable")

        with mock.patch.object(download, "_urlopen", side_effect=fail):
            with self.assertRaises(download.DownloadError) as ctx:
                download.fetch_bytes("https://example.invalid/data", retries=3, backoff=0)
        self.assertEqual(len(calls), 3)
        self.assertIn("已重试 3 次", str(ctx.exception))

    def test_truncated_response_is_rejected(self) -> None:
        with mock.patch.object(download, "_urlopen", return_value=self._Response(b"short", length=10)):
            with self.assertRaises(download.DownloadError) as ctx:
                download.fetch_bytes("https://example.invalid/data", retries=1)
        self.assertIn("响应被截断", str(ctx.exception))

    def test_shakespeare_falls_back_to_second_url_and_writes_cache(self) -> None:
        body = b"hello shakespeare " * 10
        expected = hashlib.sha256(body).hexdigest()
        calls: list[str] = []

        def opener(url: str, timeout: float):
            calls.append(url)
            if "primary" in url:
                raise URLError("primary down")
            return self._Response(body)

        with temp_dir(prefix="minigpt-net-fallback-") as tmp:
            with mock.patch.object(download, "_urlopen", side_effect=opener):
                path = download.download_shakespeare(
                    tmp,
                    urls=("https://primary.invalid/x", "https://mirror.invalid/x"),
                    expected_sha256=expected,
                    retries=1,
                )
            self.assertEqual(calls, ["https://primary.invalid/x", "https://mirror.invalid/x"])
            self.assertEqual(path.read_bytes(), body)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)

    def test_all_sources_failure_leaves_no_cache(self) -> None:
        def fail(url: str, timeout: float):
            raise URLError("offline")

        with temp_dir(prefix="minigpt-net-fail-") as tmp:
            with mock.patch.object(download, "_urlopen", side_effect=fail):
                with self.assertRaises(download.DownloadError):
                    download.download_shakespeare(
                        tmp,
                        urls=("https://a.invalid/x", "https://b.invalid/x"),
                        expected_sha256="0" * 64,
                        retries=1,
                    )
            self.assertFalse((Path(tmp) / "shakespeare_en.txt").exists())


if __name__ == "__main__":
    unittest.main()
