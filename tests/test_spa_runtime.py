"""SPA 运行时冒烟：用 jsdom 真正装载页面，验证模块拆分没有破坏启动。

静态检查能发现未定义名与错误 import，但发现不了“模块求值就抛异常”“路由切换
后崩溃”这类问题。本用例在 Node + jsdom 可用时运行 ``tests/spa_smoke.mjs``：
装载真实 ``index.html``、导入 ``web/app.js``、依次切换八个视图，任何未捕获
异常都会让测试失败。

依赖：Node 18+ 与 jsdom（仅测试用，``npm install --no-save jsdom``）。
缺失时跳过，不把环境问题当成产品缺陷。
"""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _jsdom_available() -> bool:
    """Node 能解析 jsdom 才算可用（避免每个环境都装一遍前端工具）。"""
    node = shutil.which("node")
    if not node:
        return False
    probe = subprocess.run(
        [node, "-e", "import('jsdom').then(()=>process.exit(0)).catch(()=>process.exit(1))"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    return probe.returncode == 0


@unittest.skipUnless(shutil.which("node"), "node 不可用")
class SpaRuntimeTests(unittest.TestCase):
    """真实装载 SPA 并切换全部路由。"""

    def test_spa_boots_and_all_routes_switch(self) -> None:
        """导入 app.js 后切换 8 个路由，不应出现任何未捕获异常。"""
        if not _jsdom_available():
            self.skipTest("jsdom 未安装（npm install --no-save jsdom）")
        result = subprocess.run(
            [shutil.which("node") or "node", str(ROOT / "tests" / "spa_smoke.mjs")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, f"SPA 冒烟失败：\n{result.stdout}\n{result.stderr}")
        self.assertIn("ERRORS=[]", result.stdout, result.stdout)
        self.assertIn("FINAL_ROUTE=#/projects", result.stdout, result.stdout)


if __name__ == "__main__":
    unittest.main()
