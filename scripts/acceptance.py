"""验收执行器：把 S10/S11 的验收项跑一遍并生成可归档的报告。

每一步都产出 ``pass / fail / skip`` 与耗时，报告同时写 JSON（机器读）和
Markdown（人读），默认落在 ``runs/_acceptance/``（下划线前缀不是合法 run id，巡检会跳过）。

用法::

    python scripts/acceptance.py                 # 默认跑全量测试 + 静态检查
    python scripts/acceptance.py --fast          # 只跑关键守卫（CI 快速反馈）
    python scripts/acceptance.py --with-wheel    # 额外构建 wheel 并安装冒烟
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minigpt import __version__  # noqa: E402


def _run(command: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    """运行子进程（统一 UTF-8 与超时）。"""
    return subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _check_version() -> tuple[str, str]:
    """包版本与 pyproject 必须一致。"""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    if not match:
        raise AssertionError("pyproject.toml 缺少 version")
    if match.group(1) != __version__:
        raise AssertionError(f"版本不一致: pyproject={match.group(1)} package={__version__}")
    return "pass", f"version={__version__}"


def _check_docs() -> tuple[str, str]:
    """三份合同文档 + 变更日志齐备，README 保持入口页长度。"""
    required = ["README.md", "MANUAL.md", "CONSTRUCTION.md", "CHANGELOG.md", "SECURITY.md"]
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise AssertionError(f"缺少文档: {missing}")
    lines = len((ROOT / "README.md").read_text(encoding="utf-8").splitlines())
    if lines > 120:
        raise AssertionError(f"README 超过 120 行: {lines}")
    return "pass", f"docs ok; README {lines} 行"


def _check_tests(fast: bool) -> tuple[str, str]:
    """全量或关键守卫测试。"""
    if fast:
        command = [
            sys.executable, "-m", "unittest",
            "tests.test_dependencies", "tests.test_docs", "tests.test_frontend_modules",
            "tests.test_ops_scripts",
        ]
    else:
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
    completed = _run(command, timeout=3600)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout)[-4000:]
        raise AssertionError(f"测试失败:\n{tail}")
    summary = next(
        (line for line in (completed.stderr or "").splitlines() if line.startswith("Ran ")),
        "tests ok",
    )
    return "pass", summary


def _check_ruff() -> tuple[str, str]:
    """装了 ruff 就检查；没装记为 skip（不引入运行时依赖）。"""
    executable = shutil.which("ruff")
    if not executable:
        return "skip", "ruff 未安装（CI 会安装）"
    completed = _run(
        [executable, "check", "--select", "E9,F63,F7,F82", "--exclude", ".venv,.tmp,dist,runs,data", "."],
        timeout=600,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stdout[-4000:] or completed.stderr[-4000:])
    return "pass", "ruff: no undefined names / syntax errors"


def _check_frontend_runtime() -> tuple[str, str]:
    """Node + jsdom 可用时跑 SPA 运行时冒烟。"""
    node = shutil.which("node")
    if not node:
        return "skip", "node 未安装"
    probe = _run([node, "-e", "import('jsdom').then(()=>process.exit(0)).catch(()=>process.exit(1))"], timeout=60)
    if probe.returncode != 0:
        return "skip", "jsdom 未安装（npm install --no-save jsdom）"
    completed = _run([node, str(ROOT / "tests" / "spa_smoke.mjs")], timeout=300)
    if completed.returncode != 0:
        raise AssertionError((completed.stdout or "")[-4000:] + (completed.stderr or "")[-2000:])
    return "pass", "jsdom: 8 个路由零未捕获异常"


def _run_unittest_modules(modules: list[str], label: str) -> tuple[str, str]:
    """运行指定测试模块，作为可命名的专项检查。"""
    completed = _run([sys.executable, "-m", "unittest", *modules], timeout=1200)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout)[-4000:]
        raise AssertionError(f"{label}失败:" + chr(10) + tail)
    summary = next(
        (line for line in (completed.stderr or "").splitlines() if line.startswith("Ran ")),
        f"{label} ok",
    )
    return "pass", summary


def _check_security() -> tuple[str, str]:
    """安全回归：审计修复、依赖策略、Bundle 守卫、Web 边界。"""
    return _run_unittest_modules(
        ["tests.test_audit_fixes", "tests.test_dependencies", "tests.test_bundle_guard", "tests.test_web"],
        "安全回归",
    )


def _check_fault_injection() -> tuple[str, str]:
    """故障注入：卡死/失败/损坏产物/磁盘/进程终止。"""
    return _run_unittest_modules(["tests.test_fault_injection"], "故障注入")


def _check_backup_restore() -> tuple[str, str]:
    """真实备份 → 校验 → 恢复演练，并逐字节比对。"""
    import tempfile

    from scripts import backup_runs

    with tempfile.TemporaryDirectory(prefix="minigpt-accept-backup-") as tmp:
        base = Path(tmp)
        runs_dir = base / "runs"
        run_dir = runs_dir / "drill-run"
        run_dir.mkdir(parents=True)
        (run_dir / "status.json").write_text('{"status": "completed"}' + chr(10), encoding="utf-8")
        (run_dir / "metrics.csv").write_text("step,train_loss" + chr(10) + "1,2.0" + chr(10), encoding="utf-8")
        (run_dir / "training_report.json").write_text('{"status": "completed"}' + chr(10), encoding="utf-8")
        (run_dir / "last.pt").write_bytes(b"drill-checkpoint")
        archive = base / "backup.zip"
        backup_runs.backup(runs_dir, archive)
        backup_runs.verify(archive)
        restored_dir = base / "restored"
        restored = backup_runs.restore(archive, restored_dir)
        if restored != ["drill-run"]:
            raise AssertionError(f"恢复结果异常: {restored}")
        if (restored_dir / "drill-run" / "last.pt").read_bytes() != b"drill-checkpoint":
            raise AssertionError("恢复后的 checkpoint 字节不一致")
    return "pass", "backup/verify/restore 演练通过"


def _check_wheel() -> tuple[str, str]:
    """构建 wheel 并校验包内自带模板/前端资源。"""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="minigpt-accept-") as tmp:
        completed = _run(
            [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", tmp],
            timeout=1800,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr[-4000:])
        wheels = sorted(Path(tmp).glob("minigpt-*.whl"))
        if not wheels:
            raise AssertionError("没有生成 wheel")
        import zipfile

        with zipfile.ZipFile(wheels[-1]) as archive:
            names = archive.namelist()
        required = [
            "minigpt/_data/bundle_templates/run.py",
            "minigpt/_data/web/index.html",
            "minigpt/_data/requirements.txt",
        ]
        missing = [name for name in required if name not in names]
        if missing:
            raise AssertionError(f"wheel 缺少资源: {missing}")
    return "pass", f"wheel 自包含（{wheels[-1].name}）"


def _environment() -> dict:
    """记录验收环境（可追溯到机器与提交）。"""
    try:
        import torch

        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch_version,
        "git_commit": commit,
        "version": __version__,
    }


def run_acceptance(fast: bool = False, with_wheel: bool = False) -> dict:
    """依次执行验收项，返回报告。"""
    checks = [
        ("version", lambda: _check_version()),
        ("docs", lambda: _check_docs()),
        ("tests", lambda: _check_tests(fast)),
        ("ruff", lambda: _check_ruff()),
        ("frontend_runtime", lambda: _check_frontend_runtime()),
    ]
    if not fast:
        checks.extend(
            [
                ("security", lambda: _check_security()),
                ("fault_injection", lambda: _check_fault_injection()),
                ("backup_restore", lambda: _check_backup_restore()),
            ]
        )
    if with_wheel:
        checks.append(("wheel", lambda: _check_wheel()))

    results = []
    for name, func in checks:
        started = time.perf_counter()
        try:
            status, detail = func()
        except Exception as exc:  # noqa: BLE001 - 报告要记录失败而不是崩溃
            status, detail = "fail", f"{type(exc).__name__}: {exc}"
        results.append(
            {
                "name": name,
                "status": status,
                "detail": detail,
                "duration_s": round(time.perf_counter() - started, 2),
            }
        )
    failed = [item for item in results if item["status"] == "fail"]
    return {
        "format": "minigpt-acceptance-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": _environment(),
        "fast": fast,
        "with_wheel": with_wheel,
        "passed": not failed,
        "checks": results,
    }


def render_markdown(report: dict) -> str:
    """把报告渲染成可归档的 Markdown。"""
    env = report["environment"]
    lines = [
        "# MiniGPT 验收报告",
        "",
        f"- 时间：{report['created_at']}",
        f"- 版本：{env['version']}（commit `{env['git_commit'] or 'unknown'}`）",
        f"- 环境：Python {env['python']} / torch {env['torch'] or '未安装'} / {env['platform']}",
        f"- 结论：{'通过' if report['passed'] else '未通过'}",
        "",
        "| 检查 | 结果 | 耗时 | 说明 |",
        "|---|---|---|---|",
    ]
    for item in report["checks"]:
        detail = str(item["detail"]).replace("|", "\\|").replace("\n", " ")[:200]
        lines.append(f"| {item['name']} | {item['status']} | {item['duration_s']}s | {detail} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """命令行入口：0 全部通过（含 skip），1 有失败。"""
    parser = argparse.ArgumentParser(description="Run MiniGPT acceptance checks and write a report")
    parser.add_argument("--fast", action="store_true", help="只跑关键守卫")
    parser.add_argument("--with-wheel", action="store_true", help="额外构建 wheel")
    parser.add_argument("--out-dir", default=str(ROOT / "runs" / "_acceptance"))
    args = parser.parse_args(argv)

    report = run_acceptance(fast=args.fast, with_wheel=args.with_wheel)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"acceptance-{stamp}.json"
    md_path = out_dir / f"acceptance-{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "report": str(json_path), "markdown": str(md_path)}, ensure_ascii=False))
    for item in report["checks"]:
        print(f"[{item['status']}] {item['name']}: {item['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
