"""前端静态资源的读取助手：拆分后的文件按入口顺序拼回一份文本。

样式与部分脚本已按视图拆分（`web/css/*.css`、`web/js/train/*.js` 等），
静态契约测试不应逐个文件写死路径，否则一拆分就要改一堆断言。这里统一：

* :func:`read_css` —— 按 `style.css` 的 `@import` 顺序拼接所有样式；
* :func:`read_js_entry` —— 读取入口模块并递归拼接它 import 的本地子模块；
* :func:`read_js_view` —— 读取某个视图入口（如 `dashboard`）的完整源码。
"""

from __future__ import annotations

import re
from pathlib import Path

_LOCAL_IMPORT = re.compile(r'from\s+"(\.{1,2}/[^"]+)"')


def read_css(root: Path) -> str:
    """读取 `web/style.css` 及其 @import 的所有模块，保持原顺序。"""
    entry = root / "web" / "style.css"
    text = entry.read_text(encoding="utf-8")
    chunks = [text]
    imported = set()
    for match in re.finditer(r'@import\s+url\("\./css/([^"]+)"\);', text):
        name = match.group(1)
        imported.add(name)
        path = root / "web" / "css" / name
        chunks.append(path.read_text(encoding="utf-8"))
    # 未被入口引用的样式文件也要纳入（防止漏 import 时测试仍然通过）。
    for path in sorted((root / "web" / "css").glob("*.css")):
        if path.name not in imported:
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def read_js_entry(entry: Path, *, seen: set[Path] | None = None) -> str:
    """递归拼接入口 JS 与其相对 import 的子模块（只处理本地文件）。"""
    seen = seen if seen is not None else set()
    resolved = entry.resolve()
    if resolved in seen or not resolved.is_file():
        return ""
    seen.add(resolved)
    text = resolved.read_text(encoding="utf-8")
    chunks = [text]
    for match in _LOCAL_IMPORT.finditer(text):
        target = (resolved.parent / match.group(1)).resolve()
        chunks.append(read_js_entry(target, seen=seen))
    return "\n".join(chunk for chunk in chunks if chunk)


def read_js_view(root: Path, name: str) -> str:
    """读取 `web/js/<name>.js` 及其本地依赖树（视图级静态断言用）。"""
    return read_js_entry(root / "web" / "js" / f"{name}.js")
