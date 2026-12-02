"""生成带哈希的依赖锁文件（``requirements.lock.txt``）。

用法::

    python scripts/lock_requirements.py                 # 从 requirements.txt 解析
    python scripts/lock_requirements.py -r requirements.txt -o requirements.lock.txt

原理
----
``pip install --dry-run --ignore-installed --report`` 只做依赖解析、不真正下载，
报告里的 ``download_info.archive_info.hashes`` 就是每个 wheel/sdist 的 sha256。
把解析结果写成 ``--require-hashes`` 兼容格式后，安装时可以校验传递依赖的
字节内容，而不只是版本号：

    python -m pip install --require-hashes -r requirements.lock.txt

哈希是**按平台**的（Windows/macOS/Linux 的 wheel 不同），因此在目标平台上
重新生成即可；文件头会记录生成时的平台与 Python 版本。
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "requirements.txt"
DEFAULT_OUTPUT = ROOT / "requirements.lock.txt"


def _resolve_report(requirements: Path, constraints: Path | None = None) -> list[dict[str, object]]:
    """跑一次 pip 解析（不下载），返回报告里的依赖与哈希。"""
    with tempfile.TemporaryDirectory(prefix="minigpt-lock-") as tmp:
        report = Path(tmp) / "report.json"
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--ignore-installed",
            "--quiet",
            "--report",
            str(report),
            "-r",
            str(requirements),
        ]
        if constraints is not None:
            command.extend(["-c", str(constraints)])
        subprocess.run(command, check=True, cwd=str(ROOT))
        data = json.loads(report.read_text(encoding="utf-8"))
    resolved: list[dict[str, object]] = []
    for item in data.get("install", []):
        metadata = item.get("metadata", {})
        name = str(metadata.get("name", "")).strip()
        version = str(metadata.get("version", "")).strip()
        archive = (item.get("download_info") or {}).get("archive_info") or {}
        hashes = archive.get("hashes") or {}
        sha256 = hashes.get("sha256")
        if not name or not version or not sha256:
            continue
        resolved.append({"name": name, "version": version, "sha256": sha256})
    resolved.sort(key=lambda entry: str(entry["name"]).lower())
    return resolved


def resolve_hashes(requirements: Path) -> list[dict[str, object]]:
    """解析依赖并返回 ``[{name, version, sha256}]``。

    先做一次无约束解析拿到依赖集合，再用**当前已安装版本**作为约束重新解析：
    锁文件应当描述“已经验证过的环境”，而不是恰好最新的版本。未安装的包
    （例如换平台后）保持解析器选定的版本。
    """
    import importlib.metadata as metadata

    first = _resolve_report(requirements)
    if not first:
        return []
    pins: list[str] = []
    for entry in first:
        try:
            installed = metadata.version(str(entry["name"]))
        except metadata.PackageNotFoundError:
            continue
        pins.append(f"{entry['name']}=={installed}")
    if not pins:
        return first
    with tempfile.TemporaryDirectory(prefix="minigpt-lock-c-") as tmp:
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")
        return _resolve_report(requirements, constraints) or first


def render_lock(entries: list[dict[str, object]]) -> str:
    """把解析结果渲染为 ``--require-hashes`` 兼容文本。"""
    lines = [
        "# 自动生成：scripts/lock_requirements.py（请勿手改）。",
        "# 安装：python -m pip install --require-hashes -r requirements.lock.txt",
        f"# 生成平台：{platform.system()} {platform.machine()} / Python {platform.python_version()}",
        "# 哈希按平台生成；换平台请重新运行生成脚本。",
        "",
    ]
    for entry in entries:
        lines.append(f"{entry['name']}=={entry['version']} \\")
        lines.append(f"    --hash=sha256:{entry['sha256']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """命令行入口：解析 → 渲染 → 写入锁文件。"""
    parser = argparse.ArgumentParser(description="Generate a hash-pinned requirements lock")
    parser.add_argument("-r", "--requirements", default=str(DEFAULT_INPUT))
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    requirements = Path(args.requirements).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not requirements.is_file():
        print(f"requirements file not found: {requirements}", file=sys.stderr)
        return 2
    entries = resolve_hashes(requirements)
    if not entries:
        print("pip returned no hashed distributions", file=sys.stderr)
        return 1
    output.write_text(render_lock(entries), encoding="utf-8")
    print(f"wrote {len(entries)} pinned requirement(s) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
