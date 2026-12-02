"""审计修复回归：把 R01–R19 中最容易复发的行为固化成测试。

按审计报告编号组织；每个用例只验证一条“以前会错、现在必须正确”的契约，
避免把多个修复耦合在同一个断言里。
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:  # pragma: no cover - 无 torch 的看板环境
    torch = None

from minigpt.bundle import _evaluation_for, export_bundle, verify_bundle
from minigpt.config import Config
from minigpt.data.binary import sha256_file, write_uint16
from minigpt.data.sources import PretrainSource
from minigpt.pure.backend import PureBackend
from minigpt.pure.gpt import PureGPT, PureGPTConfig
from minigpt.sampling import sample_from_logits, sample_with_trace
from minigpt.tokenization.char import CharTokenizer
from minigpt.web.server import ApiError, DashboardApp, _derive_allowed_hosts
from tests._tmp import temp_dir

ROOT = Path(__file__).resolve().parents[1]


def _make_pretrain_dir(base: Path, text: str = "hello world mini gpt " * 12) -> Path:
    """构造一个带 meta/sha256 的最小预训练数据目录。"""
    data_dir = base / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CharTokenizer.build(text)
    tokenizer.save(data_dir)
    splits = {"train": text, "val": text[: len(text) // 4], "test": text[: len(text) // 5]}
    meta_splits = {}
    for split, content in splits.items():
        ids = tokenizer.encode(content)
        path = data_dir / f"{split}.bin"
        size = write_uint16(path, ids)
        meta_splits[split] = {"tokens": len(ids), "bytes": size, "sha256": sha256_file(path)}
    (data_dir / "meta.json").write_text(
        json.dumps({"vocab_size": tokenizer.vocab_size, "splits": meta_splits}, ensure_ascii=False),
        encoding="utf-8",
    )
    return data_dir


class SamplingTopKTests(unittest.TestCase):
    """R03：top-k 必须按 logit 排名过滤，再重归一。"""

    def test_top_k_one_keeps_only_argmax(self) -> None:
        token_id, probs = sample_from_logits([3.0, 2.0, 1.0], 1.0, 1, 1.0, 0.1)
        self.assertEqual(token_id, 0)
        self.assertAlmostEqual(probs[0], 1.0, places=9)
        self.assertEqual(probs[1:], [0.0, 0.0])

    def test_top_k_two_renormalises(self) -> None:
        _token_id, probs = sample_from_logits([3.0, 2.0, 1.0], 1.0, 2, 1.0, 0.9)
        self.assertGreater(probs[0], 0.0)
        self.assertGreater(probs[1], 0.0)
        self.assertEqual(probs[2], 0.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_trace_matches_sampling_distribution(self) -> None:
        token_id, final_probs, trace = sample_with_trace([0.5, 0.4, 0.3], 1.0, 1, 1.0, 0.5, trace_candidates=3)
        self.assertEqual(token_id, 0)
        self.assertEqual(final_probs.count(0.0), 2)
        self.assertTrue(trace["filters_applied"])
        self.assertEqual(trace["chosen_id"], 0)


class ExportSafetyTests(unittest.TestCase):
    """R01：导出先构建后替换；失败不得破坏旧产物。"""

    def test_failed_force_export_keeps_previous_bundle(self) -> None:
        from tests.test_bundle import make_checkpoint

        with temp_dir(prefix="minigpt-r01-") as tmp:
            base = Path(tmp)
            checkpoint = make_checkpoint(base)
            bundle = base / "bundle"
            export_bundle(checkpoint, bundle, create_zip=False, force=True)
            verify_bundle(bundle)
            marker = bundle / "MODEL_CARD.md"
            original = marker.read_text(encoding="utf-8")

            broken = base / "broken.pt"
            broken.write_bytes(b"this is not a checkpoint")
            with self.assertRaises(Exception):
                export_bundle(broken, bundle, create_zip=False, force=True)

            # 旧产物必须原封不动且仍能通过完整性校验。
            self.assertTrue((bundle / "run.py").is_file())
            self.assertEqual(marker.read_text(encoding="utf-8"), original)
            verify_bundle(bundle)

    def test_refuses_to_export_into_runs_dir(self) -> None:
        from tests.test_bundle import make_checkpoint

        with temp_dir(prefix="minigpt-r01-guard-") as tmp:
            base = Path(tmp)
            checkpoint = make_checkpoint(base)
            with self.assertRaises(ValueError):
                export_bundle(checkpoint, ROOT / "runs" / "should-never-exist")
            self.assertFalse((ROOT / "runs" / "should-never-exist").exists())

    def test_refuses_to_replace_checkpoint_directory(self) -> None:
        from tests.test_bundle import make_checkpoint

        with temp_dir(prefix="minigpt-r01-src-") as tmp:
            base = Path(tmp)
            checkpoint = make_checkpoint(base)
            with self.assertRaises(ValueError):
                export_bundle(checkpoint, base, create_zip=False, force=True)
            self.assertTrue(checkpoint.is_file())


class BundleVerificationTests(unittest.TestCase):
    """R02：未登记文件与任何字节码都必须让 --verify 失败。"""

    def _bundle(self, base: Path) -> Path:
        from tests.test_bundle import make_checkpoint

        checkpoint = make_checkpoint(base)
        bundle = base / "bundle"
        export_bundle(checkpoint, bundle, create_zip=False, force=True)
        return bundle

    def test_rejects_unregistered_file(self) -> None:
        with temp_dir(prefix="minigpt-r02-") as tmp:
            bundle = self._bundle(Path(tmp))
            (bundle / "planted.py").write_text("print('pwned')\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                verify_bundle(bundle)
            self.assertIn("unregistered file", str(ctx.exception))

    def test_rejects_pyc_even_if_registered(self) -> None:
        with temp_dir(prefix="minigpt-r02-pyc-") as tmp:
            bundle = self._bundle(Path(tmp))
            cache = bundle / "__pycache__"
            cache.mkdir()
            payload = cache / "torch.cpython-312.pyc"
            payload.write_bytes(b"bytecode")
            # 即便攻击者把 .pyc 也写进 MANIFEST 并重算哈希，校验也必须拒绝。
            manifest_path = bundle / "MANIFEST.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["__pycache__/torch.cpython-312.pyc"] = {
                "sha256": sha256_file(payload),
                "bytes": payload.stat().st_size,
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                verify_bundle(bundle)
            self.assertIn("bytecode", str(ctx.exception))

    def test_rejects_manifest_path_traversal(self) -> None:
        with temp_dir(prefix="minigpt-r02-trav-") as tmp:
            bundle = self._bundle(Path(tmp))
            manifest_path = bundle / "MANIFEST.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["../escape.txt"] = {"sha256": "0" * 64, "bytes": 1}
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                verify_bundle(bundle)
            self.assertIn("illegal manifest path", str(ctx.exception))


class EvaluationProvenanceTests(unittest.TestCase):
    """R07/R08/R17：评估指标必须能追溯到具体 checkpoint，且不静默丢 batch。"""

    def test_sft_tokenizer_mismatch_is_detected(self) -> None:
        import evaluate

        class FakeTokenizer:
            def state_dict(self):
                return {"fake": True}

        class DifferentSource:
            def __init__(self, data_dir, tokenizer=None, block_size=128):
                self.tokenizer = FakeTokenizer()

            def eval_batches(self, **kwargs):
                return []

        class FakeModel:
            def num_parameters(self):
                return 1

        bundle = types.SimpleNamespace(
            payload={"stage": "sft", "model_config": {}},
            config=types.SimpleNamespace(batch_size=1, block_size=8, data_dir=""),
            backend=types.SimpleNamespace(),
            model=FakeModel(),
            tokenizer=types.SimpleNamespace(state_dict=lambda: {"real": True}),
        )

        with temp_dir(prefix="minigpt-r07-") as tmp:
            base = Path(tmp)
            checkpoint = base / "fake.pt"
            checkpoint.write_bytes(b"fake")
            data_dir = base / "data"
            data_dir.mkdir()
            for split in ("train", "val", "test"):
                (data_dir / f"{split}.jsonl").write_text('{"q": "a", "a": "b"}\n', encoding="utf-8")
            argv = [
                "--checkpoint", str(checkpoint),
                "--stage", "sft",
                "--data_dir", str(data_dir),
                "--output_dir", str(base / "out"),
            ]
            with mock.patch.object(evaluate, "_load_bundle", return_value=bundle), \
                 mock.patch.object(evaluate, "SFTJsonlSource", DifferentSource):
                with self.assertRaises(ValueError) as ctx:
                    evaluate.main(argv)
            self.assertIn("tokenizer does not match", str(ctx.exception))

    def test_nonfinite_batches_are_reported(self) -> None:
        import evaluate

        calls = {"n": 0}

        class FakeBackend:
            def eval_step(self, model, batch):
                calls["n"] += 1
                loss = float("nan") if calls["n"] == 1 else 1.0
                return types.SimpleNamespace(loss=loss, tokens=8)

        class FakeSource:
            def __init__(self, data_dir, tokenizer=None, block_size=128):
                self.tokenizer = types.SimpleNamespace(state_dict=lambda: {"same": True})

            def eval_batches(self, **kwargs):
                return [{"x": [[1]], "y": [[1]]}, {"x": [[2]], "y": [[2]]}]

        class FakeModel:
            def num_parameters(self):
                return 1

        bundle = types.SimpleNamespace(
            payload={"stage": "pretrain", "model_config": {}},
            config=types.SimpleNamespace(batch_size=1, block_size=8, data_dir="", sample_prompt=""),
            backend=FakeBackend(),
            model=FakeModel(),
            tokenizer=types.SimpleNamespace(
                state_dict=lambda: {"same": True}, encode=lambda t: [1], vocab_size=8
            ),
        )

        with temp_dir(prefix="minigpt-r08-") as tmp:
            base = Path(tmp)
            data_dir = base / "data"
            data_dir.mkdir()
            (data_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            checkpoint = base / "fake.pt"
            checkpoint.write_bytes(b"fake")
            out = base / "out"
            argv = [
                "--checkpoint", str(checkpoint),
                "--stage", "pretrain",
                "--data_dir", str(data_dir),
                "--output_dir", str(out),
                "--split", "val",
                "--num_batches", "2",
            ]
            with mock.patch.object(evaluate, "_load_bundle", return_value=bundle), \
                 mock.patch.object(evaluate, "PretrainSource", FakeSource), \
                 mock.patch.object(evaluate, "_sample", return_value=""):
                self.assertEqual(evaluate.main(argv), 0)
            report = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(report["batches_total"], 2)
            self.assertEqual(report["nonfinite_batches"], 1)
            self.assertEqual(report["loss"], 1.0)

    def test_model_card_only_uses_matching_checkpoint_metrics(self) -> None:
        with temp_dir(prefix="minigpt-r17-") as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "best.pt").write_bytes(b"best-weights")
            (run_dir / "last.pt").write_bytes(b"last-weights")
            best_sha = sha256_file(run_dir / "best.pt")
            eval_dir = run_dir / "eval_test"
            eval_dir.mkdir()
            (eval_dir / "evaluation.json").write_text(
                json.dumps(
                    {
                        "checkpoint": str(run_dir / "last.pt"),
                        "checkpoint_sha256": sha256_file(run_dir / "last.pt"),
                        "loss": 9.9,
                    }
                ),
                encoding="utf-8",
            )
            # 现有报告属于 last.pt：导出 best.pt 时不能拿它的指标。
            self.assertEqual(_evaluation_for(run_dir, run_dir / "best.pt"), {})
            (eval_dir / "evaluation.json").write_text(
                json.dumps(
                    {
                        "checkpoint": str(run_dir / "best.pt"),
                        "checkpoint_sha256": best_sha,
                        "loss": 1.25,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(_evaluation_for(run_dir, run_dir / "best.pt")["loss"], 1.25)


class DataIntegrityTests(unittest.TestCase):
    """R15：分片哈希/大小不一致必须在加载时失败。"""

    def test_corrupted_shard_is_rejected(self) -> None:
        with temp_dir(prefix="minigpt-r15-") as tmp:
            data_dir = _make_pretrain_dir(Path(tmp))
            path = data_dir / "train.bin"
            payload = bytearray(path.read_bytes())
            payload[0] = (payload[0] + 1) % 256  # 大小不变，内容变了
            path.write_bytes(bytes(payload))
            with self.assertRaises(ValueError) as ctx:
                PretrainSource(data_dir)
            self.assertIn("sha256", str(ctx.exception))

    def test_truncated_shard_is_rejected(self) -> None:
        with temp_dir(prefix="minigpt-r15-size-") as tmp:
            data_dir = _make_pretrain_dir(Path(tmp))
            path = data_dir / "val.bin"
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaises(ValueError) as ctx:
                PretrainSource(data_dir)
            self.assertIn("大小", str(ctx.exception))

    def test_intact_shards_load(self) -> None:
        with temp_dir(prefix="minigpt-r15-ok-") as tmp:
            data_dir = _make_pretrain_dir(Path(tmp))
            source = PretrainSource(data_dir)
            self.assertGreater(source.split_tokens("train"), 0)


class ConfigBoundaryTests(unittest.TestCase):
    """R16：NaN/Inf 配置必须被拒绝；显式 project_root 参与路径解析。"""

    def test_nonfinite_config_values_are_rejected(self) -> None:
        for field, value in (("lr", float("nan")), ("grad_clip", float("inf")), ("temperature", float("nan")), ("top_p", math.inf)):
            with self.subTest(field=field):
                config = Config(**{field: value, "data_dir": ".", "runs_dir": "."})
                with self.assertRaises(ValueError) as ctx:
                    config.validate()
                self.assertIn("finite", str(ctx.exception))

    def test_evaluate_resolves_paths_against_explicit_project_root(self) -> None:
        import evaluate

        resolved = evaluate._resolve_path("runs/demo", "C:/tmp/project-root")
        self.assertEqual(str(resolved).replace("\\", "/").lower(), "c:/tmp/project-root/runs/demo")

    def test_export_cli_accepts_project_root_flag(self) -> None:
        import export as export_cli

        args = export_cli.build_parser().parse_args([])
        # overlay_config 注入了 --project_root；build_parser 本身不必声明它。
        parsed = export_cli.overlay_config(
            export_cli.build_parser(), ["--project_root", "C:/tmp/project-root"], stage="pretrain"
        )
        self.assertEqual(parsed.project_root, "C:/tmp/project-root")
        self.assertFalse(hasattr(args, "checkpoint_required"))


class PureBackendProtocolTests(unittest.TestCase):
    """R12：pure 后端必须与协议同签名，并显式拒绝未实现的 dropout。"""

    def test_build_model_rejects_nonzero_dropout(self) -> None:
        config = Config(backend_type="pure", dropout=0.1)
        with self.assertRaises(ValueError) as ctx:
            PureBackend(config).build_model(config, vocab_size=16)
        self.assertIn("dropout", str(ctx.exception))

    def test_generate_accepts_repetition_and_ngram_controls(self) -> None:
        model = PureGPT(PureGPTConfig(block_size=8, vocab_size=12, n_layer=1, n_head=2, n_embd=8))
        output = model.generate(
            [1],
            max_new_tokens=3,
            temperature=0,
            repetition_penalty=1.2,
            no_repeat_ngram_size=2,
        )
        self.assertEqual(output[0], 1)
        self.assertLessEqual(len(output), 4)

    def test_stop_sequence_rolls_back_its_prefix(self) -> None:
        model = PureGPT(PureGPTConfig(block_size=8, vocab_size=12, n_layer=1, n_head=2, n_embd=8))
        calls = {"n": 0}

        def fake_logits(prompt_ids):
            calls["n"] += 1
            values = [0.0] * 12
            values[5 if calls["n"] == 1 else 6] = 10.0
            return values

        model._last_logits = fake_logits
        output = model.generate([1], max_new_tokens=4, temperature=0, stop_sequences=[[5, 6]])
        self.assertEqual(output, [1], "停止序列的前缀 5 不应泄漏到输出")


class InferenceLifecycleTests(unittest.TestCase):
    """R18：槽位释放、对比取消、EOS 原因。"""

    def _app(self, root: Path) -> DashboardApp:
        (root / "runs" / "demo").mkdir(parents=True, exist_ok=True)
        (root / "runs" / "demo" / "best.pt").write_bytes(b"fake")
        return DashboardApp(project_root=root, runs_dir=root / "runs", web_dir=ROOT / "web", python_executable=sys.executable)

    def test_slot_is_released_when_spawn_fails_for_any_reason(self) -> None:
        with temp_dir(prefix="minigpt-r18-slot-") as tmp:
            app = self._app(Path(tmp))
            try:
                bad = Path(tmp) / "not-an-executable.txt"
                bad.write_text("hello", encoding="utf-8")
                app._inference_command = lambda: [str(bad)]  # type: ignore[method-assign]
                with self.assertRaises(ApiError):
                    app.start_inference_process({"stream": False})
                # 槽位未泄漏：第二次仍然是“启动失败”，而不是 429 并发上限。
                with self.assertRaises(ApiError) as ctx:
                    app.start_inference_process({"stream": False})
                self.assertNotEqual(ctx.exception.status, 429)
            finally:
                app.close()

    def test_compare_cancel_skips_remaining_variants(self) -> None:
        with temp_dir(prefix="minigpt-r18-cmp-") as tmp:
            app = self._app(Path(tmp))
            request_id = "cmp-test"
            try:
                def fake_worker(request):
                    app.cancel_inference_compare({"request_id": request_id})
                    return {"steps": [], "final": {"continuation": "ok"}}

                app._run_inference_worker = fake_worker  # type: ignore[method-assign]
                result = app.inference_compare(
                    {
                        "run_id": "demo",
                        "prompt": "x",
                        "request_id": request_id,
                        "variants": [{}, {}, {}],
                    }
                )
            finally:
                app.close()
            self.assertTrue(result["cancelled"])
            self.assertEqual(len(result["results"]), 3)
            self.assertEqual(sum(1 for entry in result["results"] if entry["ok"]), 1)
            self.assertTrue(all(entry["cancelled"] for entry in result["results"][1:]))

    def test_worker_reports_eos_reason_from_stream(self) -> None:
        from minigpt.web import inference_worker

        class FakeTokenizer:
            eos_id = 1
            vocab_size = 8

            def encode(self, text):
                return [3, 4]

            def decode(self, ids, skip_special=True):
                return "".join(str(i) for i in ids)

            def token_repr(self, token_id):
                return str(token_id)

        class FakeBackend:
            def generate_stream(self, model, prompt_ids, max_new_tokens, eos_id=None, **kwargs):
                yield {"step": 1, "token_id": 5, "prob": 1.0, "finished": False}
                yield {"step": 2, "token_id": eos_id, "prob": 1.0, "finished": True}

        bundle = types.SimpleNamespace(
            payload={"stage": "pretrain"}, tokenizer=FakeTokenizer(), backend=FakeBackend(), model=object()
        )
        data = inference_worker._generate_with_controls(bundle, {"prompt": "x", "max_new_tokens": 4}, [])
        self.assertEqual(data["final"]["reason"], "eos")
        self.assertEqual(data["final"]["continuation"], "5")


class WebRobustnessTests(unittest.TestCase):
    """R10/R19：强制删除校验 PID；坏产物不拖垮列表。"""

    def _app(self, root: Path) -> DashboardApp:
        return DashboardApp(project_root=root, runs_dir=root / "runs", web_dir=ROOT / "web", python_executable=sys.executable)

    def test_force_delete_refuses_live_pid(self) -> None:
        from datetime import datetime, timedelta, timezone

        with temp_dir(prefix="minigpt-r10-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "busy-run"
            run_dir.mkdir(parents=True)
            old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
            (run_dir / "status.json").write_text(
                json.dumps({"status": "running", "updated_at": old, "pid": os.getpid()}),
                encoding="utf-8",
            )
            app = self._app(base)
            try:
                with self.assertRaises(ApiError) as ctx:
                    app.delete_run("busy-run", force=True)
                self.assertEqual(ctx.exception.status, 409)
                self.assertIn("PID", ctx.exception.message)
                self.assertTrue(run_dir.is_dir())
            finally:
                app.close()

    def test_non_object_run_config_does_not_break_listing(self) -> None:
        with temp_dir(prefix="minigpt-r19-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "bad-artifact"
            run_dir.mkdir(parents=True)
            (run_dir / "run_config.json").write_text("[]", encoding="utf-8")
            (run_dir / "resolved_config.json").write_text('"not-an-object"', encoding="utf-8")
            (run_dir / "status.json").write_text('{"status": "completed"}', encoding="utf-8")
            app = self._app(base)
            try:
                listing = app.list_runs()
                summary = app.run_summary("bad-artifact")
            finally:
                app.close()
            self.assertEqual(listing["count"], 1)
            self.assertIsNone(summary["run_config"])
            self.assertEqual(summary["config"], {})


class HostPolicyTests(unittest.TestCase):
    """R09：监听 0.0.0.0 时局域网 IP 可用，但域名必须显式加白。"""

    def test_wildcard_host_allows_ip_literals_but_not_domains(self) -> None:
        allowed, any_ip = _derive_allowed_hosts("0.0.0.0")
        self.assertTrue(any_ip)
        from minigpt.web.server import DashboardHandler

        self.assertTrue(DashboardHandler._host_allowed("192.168.1.5", allowed, any_ip))
        self.assertFalse(DashboardHandler._host_allowed("evil.example", allowed, any_ip))
        self.assertTrue(DashboardHandler._host_allowed("localhost", allowed, any_ip))

    def test_explicit_allow_host(self) -> None:
        allowed, any_ip = _derive_allowed_hosts("127.0.0.1", ["minigpt.internal"])
        self.assertFalse(any_ip)
        from minigpt.web.server import DashboardHandler

        self.assertTrue(DashboardHandler._host_allowed("minigpt.internal", allowed, any_ip))
        self.assertFalse(DashboardHandler._host_allowed("192.168.1.5", allowed, any_ip))


class BundleServeGuardTests(unittest.TestCase):
    """R18：Bundle 自带 serve.py 必须校验 Host/Origin/Content-Type。"""

    def test_serve_rejects_untrusted_host_and_content_type(self) -> None:
        from tests.test_bundle import make_checkpoint

        with temp_dir(prefix="minigpt-serve-") as tmp:
            base = Path(tmp)
            checkpoint = make_checkpoint(base)
            bundle = base / "bundle"
            export_bundle(checkpoint, bundle, create_zip=False, force=True)
            process = subprocess.Popen(
                [sys.executable, str(bundle / "serve.py"), "--port", "0"],
                cwd=str(base),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                first = process.stdout.readline() if process.stdout else ""
                match = re.search(r":(\d+)/", first)
                self.assertIsNotNone(match, f"serve.py 没有打印端口：{first!r}")
                port = int(match.group(1))

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)

                def call(method, path, body=None, headers=None):
                    conn.request(method, path, body=body, headers=headers or {})
                    response = conn.getresponse()
                    payload = response.read().decode("utf-8")
                    return response.status, payload

                status, _ = call("GET", "/health", headers={"Host": "evil.example"})
                self.assertEqual(status, 403)

                body = json.dumps({"prompt": "h", "max_new_tokens": 1})
                status, _ = call(
                    "POST", "/api/generate", body=body,
                    headers={"Host": "127.0.0.1", "Content-Type": "text/plain"},
                )
                self.assertEqual(status, 415)

                status, payload = call(
                    "POST", "/api/generate", body=body,
                    headers={"Host": "127.0.0.1", "Content-Type": "application/json"},
                )
                self.assertEqual(status, 200)
                self.assertIn("text", json.loads(payload))
                conn.close()
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()


@unittest.skipIf(torch is None, "torch not installed")
class SftResumeTests(unittest.TestCase):
    """R13：SFT 续训必须只依赖 run 目录里的 last，而不是原始 init_from。"""

    def test_resume_works_after_init_from_is_removed(self) -> None:
        import sft
        from minigpt.models.gpt import GPT, GPTConfig
        from minigpt.training.checkpoint import CHECKPOINT_VERSION, save_checkpoint

        with temp_dir(prefix="minigpt-r13-") as tmp:
            base = Path(tmp)
            data_dir = base / "sft_data"
            data_dir.mkdir()
            tokenizer = CharTokenizer.build("Q: hello\nA: world\n" * 6)
            tokenizer.save(data_dir)
            records = [{"q": "hello", "a": "world", "category": "c"} for _ in range(6)]
            for split in ("train", "val", "test"):
                (data_dir / f"{split}.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
                )

            model_config = GPTConfig(
                block_size=8, vocab_size=tokenizer.vocab_size, n_layer=1, n_head=2, n_embd=16, dropout=0.0
            )
            model = GPT(model_config)
            pretrain_dir = base / "runs" / "pretrain-src"
            pretrain_dir.mkdir(parents=True)
            init_from = pretrain_dir / "best.pt"
            save_checkpoint(
                init_from,
                {
                    "format_version": CHECKPOINT_VERSION,
                    "backend": "torch",
                    "backend_version": "1",
                    "stage": "pretrain",
                    "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "optimizer": {},
                    "iter_num": 1,
                    "best_val_loss": 1.0,
                    "config": {"tokenizer_type": "char"},
                    "model_config": model_config.to_dict(),
                    "tokenizer_state": tokenizer.state_dict(),
                    "data_meta": {},
                    "rng": {},
                    "early_stopping": {},
                    "run_id": "pretrain-src",
                },
            )

            common = [
                "--project_root", str(base),
                "--data_dir", str(data_dir),
                "--run_name", "sft-run",
                "--n_layer", "1", "--n_head", "2", "--n_embd", "16", "--block_size", "8",
                "--dropout", "0", "--batch_size", "2", "--pretrain_mix_ratio", "0",
                "--device", "cpu", "--eval_interval", "1", "--eval_iters", "1",
                "--save_interval", "1", "--log_interval", "1", "--patience", "0",
            ]
            first = sft.main(common + ["--init_from", str(init_from), "--max_steps", "1"])
            self.assertEqual(first, 0)

            # 原始预训练权重被移走：旧实现会在 _build_trainer 里直接失败。
            init_from.unlink()
            second = sft.main(common + ["--resume", "--max_steps", "2"])
            self.assertEqual(second, 0)

            status = json.loads((base / "runs" / "sft-run" / "status.json").read_text(encoding="utf-8"))
            self.assertIn(status["status"], {"completed", "stopped"})
            self.assertEqual(status["step"], 2)


class JobManagerResumeTests(unittest.TestCase):
    """R14：历史运行的包装配置要物化为扁平配置；同一 run 可再次续训。"""

    def _manager(self, base: Path):
        from minigpt.training.job_manager import JobManager

        return JobManager(
            project_root=base,
            runs_dir=base / "runs",
            max_jobs=2,
            command_builder=lambda config, root, path: [sys.executable, "-c", "pass"],
            poll_interval=0.02,
        )

    def test_historical_run_config_is_materialised_flat(self) -> None:
        with temp_dir(prefix="minigpt-r14-cfg-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "hist"
            run_dir.mkdir(parents=True)
            (run_dir / "run_config.json").write_text(
                json.dumps(
                    {
                        "argv": ["pretrain.py", "--max_steps", "7"],
                        "preset": None,
                        "config": {"stage": "pretrain", "max_steps": 7, "run_name": "hist"},
                        "created_at": "2026-01-01T00:00:00+00:00",
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "status.json").write_text('{"status": "completed"}', encoding="utf-8")
            manager = self._manager(base)
            try:
                record = manager._record_from_disk("hist")
            finally:
                manager.shutdown()
            resolved = run_dir / "resolved_config.json"
            self.assertTrue(resolved.is_file(), "历史运行必须物化扁平配置")
            data = json.loads(resolved.read_text(encoding="utf-8"))
            self.assertEqual(data["max_steps"], 7)
            self.assertNotIn("argv", data, "包装字段不能出现在 --config 目标文件里")
            self.assertEqual(Path(record.config_path).name, "resolved_config.json")

    def test_same_run_can_be_resumed_again_after_process_exits(self) -> None:
        with temp_dir(prefix="minigpt-r14-resume-") as tmp:
            base = Path(tmp)
            run_dir = base / "runs" / "again"
            run_dir.mkdir(parents=True)
            (run_dir / "last.pt").write_bytes(b"placeholder")
            (run_dir / "resolved_config.json").write_text(
                json.dumps({"stage": "pretrain", "max_steps": 1}), encoding="utf-8"
            )
            manager = self._manager(base)
            try:
                manager.resume_job("again")
                manager.wait_for("again", timeout=20)
                second = manager.resume_job("again")
                manager.wait_for("again", timeout=20)
            finally:
                manager.shutdown()
            self.assertEqual(second.run_id, "again")


@unittest.skipIf(torch is None, "torch not installed")
class TorchStopSequenceTests(unittest.TestCase):
    """R11：torch 后端命中多 token 停止序列时也必须回退已输出的前缀。"""

    def test_generate_rolls_back_the_whole_stop_sequence(self) -> None:
        from minigpt.models.gpt import GPT, GPTConfig

        model = GPT(GPTConfig(block_size=8, vocab_size=12, n_layer=1, n_head=2, n_embd=8))
        events = iter(
            [
                {"step": 1, "token_id": 5, "prob": 1.0, "finished": False},
                {"step": 2, "token_id": 7, "prob": 1.0, "finished": False},
                {"step": 3, "token_id": 6, "prob": 1.0, "finished": True, "stop_sequence_ids": [7, 6]},
            ]
        )
        model.generate_stream = lambda *args, **kwargs: events  # type: ignore[method-assign]
        output = model.generate([1], max_new_tokens=3, temperature=0, stop_sequences=[[7, 6]])
        self.assertEqual(output, [1, 5], "停止序列的前缀 7 不应留在输出里")


class CompareCancelKillsWorkerTests(unittest.TestCase):
    """R18（补强）：取消对比必须停掉正在跑的那一组，而不只是跳过后续组。"""

    def test_cancel_kills_inflight_worker(self) -> None:
        with temp_dir(prefix="minigpt-r18-kill-") as tmp:
            base = Path(tmp)
            (base / "runs" / "demo").mkdir(parents=True, exist_ok=True)
            (base / "runs" / "demo" / "best.pt").write_bytes(b"fake")
            app = DashboardApp(
                project_root=base,
                runs_dir=base / "runs",
                web_dir=ROOT / "web",
                python_executable=sys.executable,
            )
            request_id = "cmp-kill"
            box: dict[str, object] = {}
            try:
                # 一个永远不会自己结束的 worker：只有 kill 才能停。
                app._inference_command = lambda: [  # type: ignore[method-assign]
                    sys.executable, "-c", "import time; time.sleep(30)"
                ]

                def run_compare() -> None:
                    box["result"] = app.inference_compare(
                        {
                            "run_id": "demo",
                            "prompt": "x",
                            "request_id": request_id,
                            "variants": [{}, {}],
                        }
                    )

                thread = threading.Thread(target=run_compare, daemon=True)
                thread.start()
                deadline = time.time() + 15
                while time.time() < deadline:
                    with app._compare_lock:
                        if app._compare_active_processes.get(request_id) is not None:
                            break
                    time.sleep(0.05)
                started = time.perf_counter()
                app.cancel_inference_compare({"request_id": request_id})
                thread.join(timeout=10)
                elapsed = time.perf_counter() - started
            finally:
                app.close()
            self.assertFalse(thread.is_alive(), "取消后对比线程应立即结束")
            self.assertLess(elapsed, 5.0, "取消应立即杀掉在跑的 worker")
            result = box.get("result") or {}
            self.assertTrue(result.get("cancelled"))
            self.assertTrue(all(entry["cancelled"] for entry in result.get("results", [])))


if __name__ == "__main__":
    unittest.main()
