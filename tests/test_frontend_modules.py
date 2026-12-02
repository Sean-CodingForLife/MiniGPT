"""前端模块结构守卫：拆分后的文件必须可解析、可定位、且不再超大。

审计 P2-3 要求拆分 `server.py` / `dashboard.js` / `generation.js` / `style.css`。
本测试把“拆分结果”固化成契约：

* 任何前端 JS/CSS 文件不超过 2000 行（防止再次膨胀）；
* 所有相对 import / @import 的目标文件真实存在（防止改名漏改）；
* `style.css` 只做入口（只有注释与 @import，不直接写规则）；
* 视图入口仍然导出 `init*View`（SPA 启动契约）。
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MAX_LINES = 2000


def iter_frontend_files() -> list[Path]:
    """返回所有前端源码文件（JS/CSS）。"""
    files = sorted((WEB / "js").rglob("*.js"))
    files += sorted((WEB / "css").rglob("*.css"))
    files.append(WEB / "app.js")
    files.append(WEB / "style.css")
    return files


class FrontendModuleTests(unittest.TestCase):
    """前端拆分后的结构约束。"""

    def test_no_frontend_file_exceeds_2000_lines(self) -> None:
        """拆分后的每个 JS/CSS 文件都必须低于 2000 行。"""
        oversized = []
        for path in iter_frontend_files():
            count = len(path.read_text(encoding="utf-8").splitlines())
            if count > MAX_LINES:
                oversized.append(f"{path.relative_to(ROOT)}: {count} 行")
        self.assertEqual(oversized, [], "以下前端文件仍然超大：\n" + "\n".join(oversized))

    def test_relative_imports_resolve(self) -> None:
        """所有相对 import 都能落到真实文件（ESM 无构建链，路径错就是运行时崩）。"""
        pattern = re.compile(r'(?:from|import)\s*\(?\s*"(\.{1,2}/[^"]+)"')
        missing = []
        for path in iter_frontend_files():
            if path.suffix != ".js":
                continue
            text = path.read_text(encoding="utf-8")
            for match in pattern.finditer(text):
                target = (path.parent / match.group(1)).resolve()
                if not target.is_file():
                    missing.append(f"{path.relative_to(ROOT)} -> {match.group(1)}")
        self.assertEqual(missing, [], "以下 import 指向不存在的文件：\n" + "\n".join(missing))

    def test_css_entry_only_imports(self) -> None:
        """`style.css` 只做入口：除注释与 @import 外不得写规则（否则又变成大文件）。"""
        entry = WEB / "style.css"
        text = entry.read_text(encoding="utf-8")
        rules = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("/*", "*", "*/")) or stripped.startswith("@import"):
                continue
            rules.append(stripped)
        self.assertEqual(rules, [], "style.css 只应包含注释与 @import")

    def test_css_imports_resolve(self) -> None:
        """`style.css` 的每个 @import 都必须存在。"""
        text = (WEB / "style.css").read_text(encoding="utf-8")
        missing = [
            name
            for name in re.findall(r'@import\s+url\("\./css/([^"]+)"\);', text)
            if not (WEB / "css" / name).is_file()
        ]
        self.assertEqual(missing, [], f"style.css 引用了不存在的样式：{missing}")

    def test_view_entries_still_export_init(self) -> None:
        """拆分不得破坏 SPA 启动契约：视图入口仍导出 init*View（训练工作区自启动）。"""
        expected = {
            "generation.js": "initGenerationView",
            "data.js": "initDataView",
            "eval.js": "initEvalView",
            "export.js": "initExportView",
            "projects.js": "initProjectsView",
            "compare.js": "initCompareView",
        }
        for name, function in expected.items():
            text = (WEB / "js" / name).read_text(encoding="utf-8")
            self.assertIsNotNone(
                re.search(rf"export\s+(?:async\s+)?function\s+{function}\b", text),
                f"{name} 未导出 {function}",
            )
        # 训练工作区没有 init 钩子：导入即 bootstrap（app.js 依赖这个时序）。
        dashboard = (WEB / "js" / "dashboard.js").read_text(encoding="utf-8")
        self.assertIn("bootstrap();", dashboard)
        app = (WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn('import "./js/dashboard.js";', app)


if __name__ == "__main__":
    unittest.main()
