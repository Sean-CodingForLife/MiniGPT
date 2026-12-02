"""F09: 发布包资源同步守卫——不依赖被 .gitignore 排除的 ``dist/``。

干净克隆里没有 ``dist/``（发布产物不入库），因此“全量测试必须全绿”不能
建立在真实 dist 副本上。本模块改为：

* **核心用例**：在临时目录导出一个最小 Bundle，逐一核对 ``RUNTIME_FILES``、
  ``run.py`` / ``serve.py`` 模板与 ``requirements.txt`` 是否与根源码逐字节
  一致——这正是 ``scripts/build_dist.py`` 同步的同一份清单；
* **可选用例**：真实 ``dist/`` 存在时才执行漂移检查（本地发布前仍有守卫）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

from minigpt.bundle import export_bundle
from minigpt.tokenization.char import CharTokenizer
from minigpt.training.checkpoint import CHECKPOINT_VERSION, save_checkpoint
from tests._tmp import temp_dir

try:
    import torch
except ImportError:  # pragma: no cover - 无 torch 的看板环境
    torch = None

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("build_dist", ROOT / "scripts" / "build_dist.py")
build_dist = importlib.util.module_from_spec(_SPEC)
sys.modules["build_dist"] = build_dist
_SPEC.loader.exec_module(build_dist)

EXPECTED_BUNDLES = ("minigpt-en-sft", "minigpt-zh-pretrain", "minigpt-zh-sft")


def _make_checkpoint(directory: Path) -> Path:
    """构造一个最小 torch checkpoint（vocab 很小，导出只需秒级）。"""
    from minigpt.models.gpt import GPT, GPTConfig

    text = "hello mini gpt world\n" * 5
    tokenizer = CharTokenizer.build(text)
    model_config = GPTConfig(
        block_size=8,
        vocab_size=tokenizer.vocab_size,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    model = GPT(model_config)
    payload = {
        "format_version": CHECKPOINT_VERSION,
        "backend": "torch",
        "backend_version": "1",
        "stage": "pretrain",
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer": {},
        "iter_num": 1,
        "best_val_loss": 1.0,
        "config": {"max_new_tokens": 2, "temperature": 0.8, "top_k": 10, "top_p": 1.0},
        "model_config": model_config.to_dict(),
        "tokenizer_state": tokenizer.state_dict(),
        "data_meta": {"dataset": "dist-sync"},
        "rng": {},
        "early_stopping": {},
        "run_id": "dist-sync",
    }
    path = directory / "best.pt"
    save_checkpoint(path, payload)
    return path


class BundleSourceSyncTests(unittest.TestCase):
    """导出包必须包含且只包含根源码的当前版本（无需 dist/ 也能验证）。"""

    @unittest.skipIf(torch is None, "torch not installed")
    def test_exported_bundle_matches_root_source(self) -> None:
        """新建 Bundle 中的运行时源码/模板/requirements 与根源码 sha256 一致。"""
        with temp_dir(prefix="minigpt-dist-") as tmp:
            base = Path(tmp)
            checkpoint = _make_checkpoint(base)
            bundle = base / "bundle"
            export_bundle(checkpoint, bundle, create_zip=False, force=True)
            for relative, source_relative in build_dist.synced_files():
                source = ROOT / source_relative
                target = bundle / relative
                self.assertTrue(source.is_file(), f"根源码缺失: {source_relative}")
                self.assertTrue(target.is_file(), f"Bundle 缺少: {relative}")
                self.assertEqual(
                    build_dist._sha256(source),
                    build_dist._sha256(target),
                    f"Bundle 内 {relative} 与根源码不一致",
                )
            manifest = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
            for relative, _ in build_dist.synced_files():
                self.assertIn(relative, manifest.get("files", {}), f"MANIFEST 缺少 {relative}")


class RealDistSyncGuardTests(unittest.TestCase):
    """真实 dist/ 的漂移检查：只在存在发布产物的机器上执行。"""

    @unittest.skipUnless((ROOT / "dist").is_dir(), "dist/ 未构建（干净克隆的正常状态）")
    def test_real_dist_matches_root_source(self) -> None:
        """dist 副本与根目录白名单源码必须零漂移，否则说明忘记重新构建发布包。"""
        if not build_dist.discover_bundles(ROOT / "dist"):
            self.skipTest("dist/ 下没有带 MANIFEST.json 的发布包")
        drift = build_dist.check_dist(root=ROOT, dist_dir=ROOT / "dist")
        self.assertEqual(
            drift,
            [],
            "dist 与根源码漂移；请运行 python scripts/build_dist.py 同步：\n" + "\n".join(drift),
        )

    @unittest.skipUnless((ROOT / "dist").is_dir(), "dist/ 未构建（干净克隆的正常状态）")
    def test_expected_bundles_when_present(self) -> None:
        """一旦 dist/ 存在，三个语言/阶段组合都应完整（发布前检查）。"""
        found = {path.name for path in build_dist.discover_bundles(ROOT / "dist")}
        if not found:
            self.skipTest("dist/ 下没有带 MANIFEST.json 的发布包")
        for name in EXPECTED_BUNDLES:
            self.assertIn(name, found, f"dist/{name} 缺失或没有 MANIFEST.json")


if __name__ == "__main__":
    unittest.main()
