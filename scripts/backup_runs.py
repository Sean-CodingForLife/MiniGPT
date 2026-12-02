"""运行产物备份 / 校验 / 恢复（``runs/`` 的可验证快照）。

为什么需要
----------
``runs/`` 是训练的唯一档案（配置、指标、事件、checkpoint、报告），但它是
运行产物、不进 git。误删或换机时需要一份**可验证**的备份，而不是随手压缩。

功能
----
* ``backup`` —— 把选定的运行目录打成 zip，并写入 ``MANIFEST.json``（逐文件
  sha256/字节数）；先写临时文件再原子替换，失败不会毁掉旧备份；
* ``verify`` —— 重算每个成员的 sha256，检测缺失/多余/被篡改的成员；
* ``restore`` —— 先校验，再逐 run 解压到临时目录后原子替换；目标已存在时
  必须显式 ``--force``，且旧目录会先改名为 ``.bak-*``（失败可回滚）；
* ``list`` —— 列出目录下的备份及大小。

用法::

    python scripts/backup_runs.py backup --runs-dir runs --output backups/runs-20261202.zip
    python scripts/backup_runs.py backup --runs-dir runs --runs demo-en-sft,pure-pre
    python scripts/backup_runs.py verify backups/runs-20261202.zip
    python scripts/backup_runs.py restore backups/runs-20261202.zip --runs-dir runs --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minigpt.training.job_manager import validate_run_id  # noqa: E402

FORMAT = "minigpt-runs-backup-v1"
MANIFEST_NAME = "MANIFEST.json"
SKIP_NAMES = {"__pycache__", ".DS_Store"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    """分块计算 sha256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _now() -> str:
    """UTC ISO 时间戳（秒级）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iter_files(run_dir: Path):
    """遍历 run 目录下的文件，跳过字节码与系统噪音。"""
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_NAMES for part in path.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        yield path


def _replace(src: Path, dst: Path) -> None:
    """Windows 上 os.replace 可能被扫描/索引短暂占用；重试几次再失败。"""
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def discover_runs(runs_dir: Path, selected: list[str] | None = None) -> list[Path]:
    """返回要备份的 run 目录（校验名字，拒绝路径穿越）。"""
    if selected:
        runs = []
        for name in selected:
            validate_run_id(name)
            path = runs_dir / name
            if not path.is_dir():
                raise FileNotFoundError(f"run 不存在: {path}")
            runs.append(path)
        return runs
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"runs 目录不存在: {runs_dir}")
    runs = []
    for entry in sorted(runs_dir.iterdir()):
        if not entry.is_dir():
            continue
        try:
            validate_run_id(entry.name)
        except Exception:  # noqa: BLE001 - 非运行目录跳过
            continue
        runs.append(entry)
    return runs


def backup(runs_dir: Path, output: Path, selected: list[str] | None = None) -> dict:
    """创建可验证备份，返回 manifest。"""
    runs = discover_runs(runs_dir, selected)
    if not runs:
        raise FileNotFoundError(f"没有可备份的运行: {runs_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    manifest: dict = {"format": FORMAT, "created_at": _now(), "source": str(runs_dir), "runs": {}}
    try:
        with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for run_dir in runs:
                files = {}
                for path in _iter_files(run_dir):
                    relative = path.relative_to(run_dir).as_posix()
                    files[relative] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
                    archive.write(path, arcname=f"runs/{run_dir.name}/{relative}")
                manifest["runs"][run_dir.name] = {"files": files}
        with zipfile.ZipFile(staging, "a", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        os.replace(staging, output)
    finally:
        if staging.exists():
            staging.unlink()
    return manifest


def verify(archive_path: Path) -> dict:
    """校验备份完整性，返回 manifest；不通过时抛 ValueError。"""
    if not archive_path.is_file():
        raise FileNotFoundError(f"备份不存在: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        try:
            manifest = json.loads(archive.read(MANIFEST_NAME).decode("utf-8"))
        except KeyError as exc:
            raise ValueError("备份缺少 MANIFEST.json") from exc
        if manifest.get("format") != FORMAT:
            raise ValueError(f"不支持的备份格式: {manifest.get('format')!r}")
        expected: dict[str, dict] = {}
        for run_id, entry in manifest.get("runs", {}).items():
            for relative, info in (entry.get("files") or {}).items():
                expected[f"runs/{run_id}/{relative}"] = info
        actual = {name for name in archive.namelist() if name != MANIFEST_NAME}
        errors: list[str] = []
        for name in sorted(set(expected) - actual):
            errors.append(f"missing: {name}")
        for name in sorted(actual - set(expected)):
            errors.append(f"unexpected: {name}")
        for name in sorted(set(expected) & actual):
            digest = hashlib.sha256(archive.read(name)).hexdigest()
            if digest != expected[name].get("sha256"):
                errors.append(f"hash mismatch: {name}")
            elif len(archive.read(name)) != int(expected[name].get("bytes", -1)):
                errors.append(f"size mismatch: {name}")
        if errors:
            raise ValueError("备份校验失败:\n" + "\n".join(errors))
    return manifest


def restore(archive_path: Path, runs_dir: Path, selected: list[str] | None = None, force: bool = False) -> list[str]:
    """校验后恢复备份；返回恢复的 run_id 列表。"""
    manifest = verify(archive_path)
    run_ids = [run_id for run_id in manifest.get("runs", {}) if not selected or run_id in selected]
    if selected:
        missing = set(selected) - set(run_ids)
        if missing:
            raise FileNotFoundError(f"备份里没有这些运行: {sorted(missing)}")
    runs_dir.mkdir(parents=True, exist_ok=True)
    restored: list[str] = []
    with zipfile.ZipFile(archive_path) as archive:
        for run_id in run_ids:
            target = runs_dir / run_id
            if target.exists() and not force:
                raise FileExistsError(f"目标已存在: {target}（用 --force 覆盖）")
            staging = runs_dir / f".{run_id}.restore-{os.getpid()}"
            if staging.exists():
                shutil.rmtree(staging)
            archive.extractall(staging, members=[n for n in archive.namelist() if n.startswith(f"runs/{run_id}/")])
            source = staging / "runs" / run_id
            backup = None
            try:
                if target.exists():
                    backup = target.with_name(f".{run_id}.bak-{os.getpid()}")
                    _replace(target, backup)
                _replace(source, target)
                restored.append(run_id)
            except OSError:
                if backup is not None and backup.exists() and not target.exists():
                    _replace(backup, target)
                raise
            finally:
                shutil.rmtree(staging, ignore_errors=True)
                if backup is not None and backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
    return restored


def main(argv: list[str] | None = None) -> int:
    """命令行入口：backup / verify / restore / list。"""
    parser = argparse.ArgumentParser(description="Backup, verify and restore MiniGPT runs")
    sub = parser.add_subparsers(dest="command", required=True)

    backup_parser = sub.add_parser("backup", help="创建可验证备份")
    backup_parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    backup_parser.add_argument("--output", default=None, help="输出 zip（默认 backups/runs-<时间>.zip）")
    backup_parser.add_argument("--runs", default=None, help="只备份这些 run（逗号分隔）")

    verify_parser = sub.add_parser("verify", help="校验备份")
    verify_parser.add_argument("archive")

    restore_parser = sub.add_parser("restore", help="恢复备份")
    restore_parser.add_argument("archive")
    restore_parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    restore_parser.add_argument("--runs", default=None)
    restore_parser.add_argument("--force", action="store_true", help="覆盖已存在的 run 目录")

    list_parser = sub.add_parser("list", help="列出目录下的备份")
    list_parser.add_argument("--dir", default=str(ROOT / "backups"))

    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            runs_dir = Path(args.runs_dir).expanduser().resolve()
            selected = [item.strip() for item in (args.runs or "").split(",") if item.strip()] or None
            output = Path(args.output).expanduser().resolve() if args.output else (
                ROOT / "backups" / f"runs-{datetime.now().strftime('%Y%m%d-%H%M%S')}.zip"
            )
            manifest = backup(runs_dir, output, selected)
            print(json.dumps({"backup": str(output), "runs": sorted(manifest["runs"]), "files": sum(len(v["files"]) for v in manifest["runs"].values())}, ensure_ascii=False))
            return 0
        if args.command == "verify":
            manifest = verify(Path(args.archive).expanduser().resolve())
            print(json.dumps({"verified": True, "runs": sorted(manifest["runs"]), "format": manifest["format"]}, ensure_ascii=False))
            return 0
        if args.command == "restore":
            selected = [item.strip() for item in (args.runs or "").split(",") if item.strip()] or None
            restored = restore(
                Path(args.archive).expanduser().resolve(),
                Path(args.runs_dir).expanduser().resolve(),
                selected,
                force=args.force,
            )
            print(json.dumps({"restored": restored}, ensure_ascii=False))
            return 0
        if args.command == "list":
            directory = Path(args.dir).expanduser().resolve()
            items = [
                {"name": path.name, "bytes": path.stat().st_size}
                for path in sorted(directory.glob("*.zip"))
            ] if directory.is_dir() else []
            print(json.dumps({"dir": str(directory), "backups": items}, ensure_ascii=False))
            return 0
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
