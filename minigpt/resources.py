"""运行时资源定位：同时支持“源码检出”和“wheel 安装”两种布局。

源码检出::

    <repo>/bundle_templates/run.py
    <repo>/web/index.html
    <repo>/requirements.txt

wheel 安装（``minigpt/_data`` 是构建时复制进去的副本）::

    site-packages/minigpt/_data/bundle_templates/run.py
    site-packages/minigpt/_data/web/index.html
    site-packages/minigpt/_data/requirements.txt

导出 Bundle 与启动看板都必须能在“只有 wheel、没有仓库”的环境里找到这些
资源，否则 ``pip install minigpt`` 之后 ``minigpt-export`` / ``minigpt-dashboard``
会在运行期才报文件缺失。
"""

from __future__ import annotations

import os
from pathlib import Path

#: 仓库根（源码检出）或 site-packages 的父目录（wheel 安装）。
ROOT = Path(__file__).resolve().parents[1]
#: 构建时随包复制的资源副本目录。
DATA = Path(__file__).resolve().parent / "_data"


def _env_path(name: str) -> Path | None:
    """读取可选的环境变量覆盖（测试/特殊部署用）。"""
    value = os.environ.get(name)
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path)


def bundle_templates_dir() -> Path:
    """返回 ``run.py`` / ``serve.py`` 模板所在目录。

    异常:
        FileNotFoundError: 两种布局都找不到模板（安装损坏）。
    """
    candidates = [ROOT / "bundle_templates", DATA / "bundle_templates"]
    for path in candidates:
        if (path / "run.py").is_file():
            return path
    raise FileNotFoundError(
        "bundle templates not found; reinstall minigpt or run from the repository root"
    )


def web_dir() -> Path:
    """返回前端静态资源目录（``index.html`` 所在目录）。"""
    override = _env_path("MINIGPT_WEB_DIR")
    candidates = [override] if override is not None else []
    candidates.extend([ROOT / "web", DATA / "web"])
    for path in candidates:
        if path is not None and (path / "index.html").is_file():
            return path
    raise FileNotFoundError(
        "web assets not found; reinstall minigpt or run from the repository root"
    )


def requirements_file() -> Path | None:
    """返回 ``requirements.txt``（导出 Bundle 时随包复制）；缺失返回 None。"""
    for path in (ROOT / "requirements.txt", DATA / "requirements.txt"):
        if path.is_file():
            return path
    return None


def license_file() -> Path | None:
    """返回 ``LICENSE``；缺失返回 None（不阻止导出，只是包内没有许可文本）。"""
    for path in (ROOT / "LICENSE", DATA / "LICENSE"):
        if path.is_file():
            return path
    return None


__all__ = [
    "ROOT",
    "DATA",
    "bundle_templates_dir",
    "web_dir",
    "requirements_file",
    "license_file",
]
