"""发布构建：sdist + wheel + ``SHA256SUMS`` + ``release_manifest.json``。

设计原则
--------
* **可重复**：产物名、哈希与 git 提交都写进 manifest，之后可用 ``--check`` 复核；
* **不自动发布**：只构建本地产物；打 tag 必须显式 ``--tag --yes`` 且工作区干净；
* **失败即停**：任何一步失败都以非零码退出，不留下“看起来成功”的半个产物。

用法::

    python scripts/release.py                       # 构建到 dist/release-<version>/
    python scripts/release.py --check               # 校验已有产物与 manifest
    python scripts/release.py --tag --yes           # 额外创建本地 annotated tag v<version>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minigpt import __version__  # noqa: E402

MANIFEST = "release_manifest.json"
CHECKSUMS = "SHA256SUMS"


def _run(command: list[str], cwd: Path) -> None:
    """执行外部命令；失败时带上输出抛错。"""
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"命令失败（exit={completed.returncode}）: {' '.join(command)}\n"
            f"--- stdout ---\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
        )


def _sha256(path: Path) -> str:
    """分块计算 sha256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    """读取 git 信息；不在仓库/命令失败时返回空串。"""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def build(version: str, out_dir: Path) -> dict:
    """构建 sdist 与 wheel，写 manifest 与 SHA256SUMS。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", str(out_dir)],
        ROOT,
    )
    wheels = sorted(out_dir.glob("minigpt-*.whl"))
    if not wheels:
        raise RuntimeError("没有生成 wheel")
    wheel = wheels[-1]

    sdist: Path | None = None
    try:
        _run([sys.executable, "-m", "build", "--sdist", "--outdir", str(out_dir)], ROOT)
    except (RuntimeError, FileNotFoundError):
        # `build` 不是运行时依赖：退回到 setuptools 自带的 sdist 命令。
        _run([sys.executable, "setup.py", "sdist", "--dist-dir", str(out_dir)], ROOT)
    candidates = sorted(out_dir.glob("minigpt-*.tar.gz"))
    sdist = candidates[-1] if candidates else None
    if sdist is None:
        raise RuntimeError("没有生成 sdist")

    artifacts = [wheel, sdist]
    files = [
        {"name": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}
        for path in sorted(artifacts)
    ]
    manifest = {
        "format": "minigpt-release-v1",
        "version": version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git("rev-parse", "HEAD"),
        "python": sys.version.split()[0],
        "files": files,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"{item['sha256']}  {item['name']}" for item in files]
    (out_dir / CHECKSUMS).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def check(out_dir: Path) -> dict:
    """校验目录里的产物与 manifest 完全一致。"""
    manifest_path = out_dir / MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 {MANIFEST}: {out_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {item["name"]: item for item in manifest.get("files", [])}
    actual = {path.name for path in out_dir.iterdir() if path.is_file()}
    errors: list[str] = []
    for name, item in expected.items():
        path = out_dir / name
        if not path.is_file():
            errors.append(f"missing: {name}")
            continue
        if _sha256(path) != item.get("sha256"):
            errors.append(f"hash mismatch: {name}")
        if path.stat().st_size != int(item.get("bytes", -1)):
            errors.append(f"size mismatch: {name}")
    for name in sorted(actual - set(expected) - {MANIFEST, CHECKSUMS}):
        errors.append(f"unexpected: {name}")
    if errors:
        raise ValueError("发布产物校验失败:\n" + "\n".join(errors))
    return manifest


def tag(version: str, confirmed: bool) -> str:
    """创建工作区无改动时的 annotated tag（必须显式确认）。"""
    if not confirmed:
        raise ValueError("打 tag 需要显式 --yes")
    if _git("status", "--porcelain"):
        raise ValueError("工作区有未提交改动，拒绝打 tag")
    name = f"v{version}"
    if _git("tag", "--list", name):
        return f"tag {name} 已存在"
    _run(["git", "tag", "-a", name, "-m", f"MiniGPT {version}"], ROOT)
    return f"created tag {name}"


def main(argv: list[str] | None = None) -> int:
    """命令行入口：默认构建；``--check`` 只校验。"""
    parser = argparse.ArgumentParser(description="Build verifiable MiniGPT release artifacts")
    parser.add_argument("--version", default=__version__)
    parser.add_argument("--out-dir", default=None, help="默认 dist/release-<version>")
    parser.add_argument("--check", action="store_true", help="只校验已有产物")
    parser.add_argument("--tag", action="store_true", help="创建本地 annotated tag（需要 --yes）")
    parser.add_argument("--yes", action="store_true", help="确认打 tag")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else ROOT / "dist" / f"release-{args.version}"
    try:
        if args.check:
            manifest = check(out_dir)
            print(json.dumps({"checked": str(out_dir), "version": manifest.get("version"), "files": [f["name"] for f in manifest.get("files", [])]}, ensure_ascii=False))
            return 0
        manifest = build(args.version, out_dir)
        message = {"release": str(out_dir), "version": args.version, "files": [item["name"] for item in manifest["files"]]}
        if args.tag:
            message["tag"] = tag(args.version, args.yes)
        print(json.dumps(message, ensure_ascii=False))
        return 0
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
