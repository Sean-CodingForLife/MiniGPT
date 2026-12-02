"""R06: wheel 安装冒烟——安装后的包必须自带模板、requirements 与前端资源。

只跑 unittest 不够：``pip install minigpt`` 之后用户没有仓库目录，
``minigpt-export`` 需要的 ``bundle_templates/`` 与 ``minigpt-dashboard`` 需要的
``web/`` 必须随 wheel 分发。本用例：

1. 在临时目录构建 wheel（``pip wheel . --no-deps --no-build-isolation``）；
2. 安装到临时 ``--target`` 目录（不污染当前解释器）；
3. 在**仓库之外**的 cwd 用子进程导入该安装，验证：
   * ``minigpt.resources`` 能定位包内模板/前端；
   * ``export_bundle`` 能导出完整 Bundle（run.py / serve.py / requirements）；
   * ``DashboardApp`` 默认前端目录指向包内 ``_data/web``。

构建工具缺失（无 setuptools/wheel）时跳过，不把环境问题当成产品缺陷。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from tests._tmp import temp_dir

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json
from pathlib import Path

from minigpt import resources
from minigpt.bundle import export_bundle, verify_bundle
from minigpt.pure.checkpoint import save_pure_checkpoint
from minigpt.pure.gpt import PureGPT, PureGPTConfig
from minigpt.tokenization.char import CharTokenizer
from minigpt.training.checkpoint import CHECKPOINT_VERSION
from minigpt.web.server import DashboardApp

work = Path.cwd()
tokenizer = CharTokenizer.build("hello world mini gpt")
model = PureGPT(PureGPTConfig(block_size=8, vocab_size=tokenizer.vocab_size, n_layer=1, n_head=2, n_embd=8))
run_dir = work / "runs" / "wheel-run"
run_dir.mkdir(parents=True)
checkpoint = run_dir / "best.mgckpt"
save_pure_checkpoint(
    checkpoint,
    {
        "format_version": CHECKPOINT_VERSION,
        "backend": "pure",
        "backend_version": "1",
        "stage": "pretrain",
        "model": model.state_dict(),
        "optimizer": {},
        "iter_num": 1,
        "best_val_loss": 1.0,
        "config": {"max_new_tokens": 2, "temperature": 0.8, "top_k": 5, "top_p": 1.0},
        "model_config": model.config.to_dict(),
        "tokenizer_state": tokenizer.state_dict(),
        "data_meta": {"dataset": "wheel"},
        "rng": {},
        "early_stopping": {},
        "run_id": "wheel-run",
    },
)
bundle = work / "dist" / "wheel-bundle"
result = export_bundle(checkpoint, bundle, create_zip=False, force=True)
verify_bundle(bundle)
app = DashboardApp(project_root=work)
try:
    web_index = app.web_dir / "index.html"
    payload = {
        "version": __import__("minigpt").__version__,
        "templates": str(resources.bundle_templates_dir()),
        "web_dir": str(app.web_dir),
        "web_index": web_index.is_file(),
        "bundle": str(bundle),
        "run_py": (bundle / "run.py").is_file(),
        "serve_py": (bundle / "serve.py").is_file(),
        "requirements": (bundle / "requirements.txt").is_file(),
        "verified": bool(result["manifest"]["files"]),
    }
finally:
    app.close()
print("PROBE=" + json.dumps(payload, ensure_ascii=False))
"""


class WheelInstallSmokeTests(unittest.TestCase):
    """构建 → 安装 → 在仓库外运行，验证安装包自包含。"""

    def test_wheel_is_self_contained(self) -> None:
        """wheel 安装后 export 与 dashboard 的资源都必须存在。"""
        try:
            import setuptools  # noqa: F401
            import wheel  # noqa: F401
        except ImportError:
            self.skipTest("setuptools/wheel 不可用，跳过 wheel 冒烟")

        with temp_dir(prefix="minigpt-wheel-") as tmp:
            base = Path(tmp)
            wheelhouse = base / "wheelhouse"
            wheelhouse.mkdir()
            build = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    str(ROOT),
                    "--no-deps",
                    "--no-build-isolation",
                    "-w",
                    str(wheelhouse),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=900,
            )
            self.assertEqual(build.returncode, 0, f"wheel 构建失败：\n{build.stdout}\n{build.stderr}")
            wheels = sorted(wheelhouse.glob("minigpt-*.whl"))
            self.assertTrue(wheels, "没有生成 wheel")

            target = base / "site"
            install = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--no-index",
                    "--target",
                    str(target),
                    str(wheels[-1]),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=900,
            )
            self.assertEqual(install.returncode, 0, f"wheel 安装失败：\n{install.stdout}\n{install.stderr}")

            workdir = base / "work"
            workdir.mkdir()
            env = os.environ.copy()
            env["PYTHONPATH"] = str(target)
            env.pop("MINIGPT_ROOT", None)
            env.pop("MINIGPT_WEB_DIR", None)
            probe = subprocess.run(
                [sys.executable, "-c", _PROBE],
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            self.assertEqual(probe.returncode, 0, f"安装后自检失败：\n{probe.stdout}\n{probe.stderr}")
            line = next((row for row in probe.stdout.splitlines() if row.startswith("PROBE=")), "")
            self.assertTrue(line, f"自检没有输出结果：\n{probe.stdout}")
            payload = json.loads(line[len("PROBE=") :])
            self.assertIn("_data", payload["templates"], payload["templates"])
            self.assertIn("_data", payload["web_dir"], payload["web_dir"])
            self.assertTrue(payload["web_index"])
            self.assertTrue(payload["run_py"])
            self.assertTrue(payload["serve_py"])
            self.assertTrue(payload["requirements"])
            self.assertTrue(payload["verified"])


if __name__ == "__main__":
    unittest.main()
