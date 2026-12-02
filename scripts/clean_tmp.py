"""回收仓库内的临时产物：测试临时目录、字节码缓存与执行环境探针文件。

用法::

    python scripts/clean_tmp.py                     # 默认 dry-run：只列出
    python scripts/clean_tmp.py --yes               # 执行删除
    python scripts/clean_tmp.py --yes --junk-files  # 同时清理 8 字符随机名垃圾文件

清理范围（仅限仓库根的直接子项）::

    .tmp/  tmp*/  minigpt-*/  torchinductor_*/  build/  *.egg-info/
    任意层级的 __pycache__/（排除 .git/ 与 .venv/）
    可选：根目录下 8 字符随机名、≤64 字节、且未被 Git 跟踪的文件

安全约束：

* 只处理解析后仍位于仓库根之内的路径；
* 任何候选若包含受版本控制的文件则跳过，并在报告中说明原因；
* 默认 dry-run，必须显式 ``--yes`` 才真正删除；
* 删除逐项捕获异常，单个失败不影响其余项。
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 绝不能触碰的目录：版本库与虚拟环境。
PROTECTED_DIRS = {".git", ".venv", ".hg", ".svn"}

# 仓库根下的临时目录 / 构建产物目录模式。
# build/ 与 *.egg-info/ 是 setuptools 构建 wheel/sdist 的中间产物（已在 .gitignore）。
ROOT_DIR_PATTERNS = (".tmp", "tmp*", "minigpt-*", "torchinductor_*", "build", "*.egg-info")

# 执行环境写探针：8 字符随机名 + 极小体积（实测内容为 4 字节）。
JUNK_FILE_NAME = r"^[A-Za-z0-9_-]{8}$"
JUNK_FILE_MAX_BYTES = 64


def human_size(size: int) -> str:
    """把字节数格式化成便于阅读的单位。"""

    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"


def tracked_paths(root: Path) -> set[str]:
    """返回仓库中受版本控制的相对路径集合（Git 不可用时返回空集）。"""

    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=str(root),
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {
        item.replace("\\", "/")
        for item in completed.stdout.decode("utf-8", "replace").split("\0")
        if item
    }


def _relative(root: Path, path: Path) -> str:
    """返回相对仓库根的 POSIX 风格路径（失败时返回空串）。"""

    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return ""


def contains_tracked(root: Path, path: Path, tracked: set[str]) -> bool:
    """判断路径本身或其子项是否受版本控制。"""

    relative = _relative(root, path)
    if not relative:
        return True  # 不在仓库内：一律视为不可删
    prefix = relative + "/"
    return any(item == relative or item.startswith(prefix) for item in tracked)


def collect_targets(root: Path, junk_files: bool = False) -> list[Path]:
    """按白名单收集候选路径（不做受控文件过滤）。"""

    targets: list[Path] = []
    for entry in sorted(root.iterdir()):
        name = entry.name
        if name in PROTECTED_DIRS:
            continue
        if entry.is_dir():
            if name == "__pycache__" or any(
                fnmatch.fnmatch(name, pattern) for pattern in ROOT_DIR_PATTERNS
            ):
                targets.append(entry)
        elif junk_files and entry.is_file():
            if (
                re.fullmatch(JUNK_FILE_NAME, name)
                and entry.stat().st_size <= JUNK_FILE_MAX_BYTES
            ):
                targets.append(entry)

    for path in root.rglob("__pycache__"):
        if any(part in PROTECTED_DIRS for part in path.parts):
            continue
        if path.is_dir():
            targets.append(path)

    # 去重并剔除嵌套项：父目录被整体删除后，子项无需再单独处理。
    unique = sorted({path.resolve() for path in targets}, key=lambda item: len(item.parts))
    result: list[Path] = []
    for path in unique:
        if any(parent == path or parent in path.parents for parent in result):
            continue
        result.append(path)
    return result


def plan(
    root: Path, tracked: set[str], junk_files: bool = False
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """返回 (可删除项, 被跳过项及原因)。"""

    deletable: list[Path] = []
    skipped: list[tuple[Path, str]] = []
    for path in collect_targets(root, junk_files=junk_files):
        if contains_tracked(root, path, tracked):
            skipped.append((path, "包含受版本控制的文件"))
            continue
        if path.is_dir() and any(part in PROTECTED_DIRS for part in path.parts):
            skipped.append((path, "位于受保护目录内"))
            continue
        deletable.append(path)
    return deletable, skipped


def total_size(paths: list[Path]) -> int:
    """统计若干文件/目录的总字节数（不可读项按 0 计）。"""

    size = 0
    for path in paths:
        try:
            if path.is_file():
                size += path.stat().st_size
                continue
            for child in path.rglob("*"):
                if child.is_file():
                    size += child.stat().st_size
        except OSError:
            continue
    return size


def remove(paths: list[Path]) -> tuple[list[Path], list[tuple[Path, str]]]:
    """执行删除；返回 (成功项, 失败项及原因)。"""

    removed: list[Path] = []
    failures: list[tuple[Path, str]] = []
    for path in paths:
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed.append(path)
        except OSError as exc:
            failures.append((path, str(exc)))
    return removed, failures


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数。"""

    parser = argparse.ArgumentParser(
        description="回收仓库内的临时产物（默认 dry-run，需 --yes 才删除）"
    )
    parser.add_argument("--yes", action="store_true", help="真正执行删除（默认只列出）")
    parser.add_argument(
        "--junk-files",
        action="store_true",
        help="同时清理根目录下 8 字符随机名、≤64 字节且未被跟踪的探针文件",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="仓库根目录（默认取本脚本的上上级目录，供测试注入）",
    )
    return parser


def main(argv: list[str] | None = None, root: Path | str | None = None) -> int:
    """列出或执行清理，返回进程退出码（0 正常、1 有删除失败）。"""

    args = build_parser().parse_args(argv)
    base = Path(args.root or root or ROOT).expanduser().resolve()
    if not base.is_dir():
        print(f"仓库根不存在: {base}")
        return 2

    tracked = tracked_paths(base)
    deletable, skipped = plan(base, tracked, junk_files=args.junk_files)
    print(f"仓库根: {base}")
    print(f"受版本控制文件: {len(tracked)}")
    print(f"可清理项: {len(deletable)}（{human_size(total_size(deletable))}）")
    for path in deletable:
        print(f"  - {_relative(base, path)}")
    if skipped:
        print(f"跳过: {len(skipped)}")
        for path, reason in skipped:
            print(f"  ! {_relative(base, path)}：{reason}")

    if not args.yes:
        print("\n这是 dry-run；确认后加 --yes 执行删除。")
        return 0

    removed, failures = remove(deletable)
    print(f"\n已删除: {len(removed)} 项")
    for path in removed:
        print(f"  ✓ {_relative(base, path)}")
    if failures:
        print(f"删除失败: {len(failures)} 项")
        for path, reason in failures:
            print(f"  ✗ {_relative(base, path)}：{reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
