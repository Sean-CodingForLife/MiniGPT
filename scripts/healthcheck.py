"""运维巡检：扫描 ``runs/``，报告卡死、失败、缺产物与磁盘不足。

设计目标
--------
* **无依赖**：只用标准库 + 项目内模块，可放进 cron / Windows 任务计划；
* **只读**：不修改任何运行产物；
* **可机读**：``--json`` 输出稳定结构，便于接告警系统；
* **退出码即告警**：0 = 正常，1 = 有告警，2 = 参数/目录错误。

检查项
------
``missing_status``      运行目录没有 status.json（草稿或产物被删）
``stale_pid``           status=running 但记录的 PID 已不存在
``stale_heartbeat``     status=running 且心跳超过 ``--stale-seconds``
``failed``              status=failed（附带 error）
``missing_checkpoint``  终态但没有 last/best 检查点
``missing_report``      终态但没有 training_report.json
``low_disk``            runs 所在磁盘剩余空间低于 ``--min-free-gb``

用法::

    python scripts/healthcheck.py --runs-dir runs
    python scripts/healthcheck.py --runs-dir runs --json --min-free-gb 5
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minigpt.training.job_manager import validate_run_id  # noqa: E402
from minigpt.training.job_records import _pid_alive  # noqa: E402 - 与看板共用同一判定

TERMINAL = {"completed", "stopped", "failed"}
CHECKPOINTS = ("last.pt", "last.mgckpt", "best.pt", "best.mgckpt")


def _read_json(path: Path) -> dict:
    """读取 JSON 对象；文件缺失/损坏时返回空字典（巡检不应因坏产物崩溃）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _age_seconds(value: object) -> float | None:
    """把 ISO 时间戳转成“距今多少秒”；无法解析返回 None。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - parsed).total_seconds()


def inspect_run(run_dir: Path, stale_seconds: float) -> list[dict]:
    """检查单个运行目录，返回告警列表。"""
    alerts: list[dict] = []

    def add(code: str, detail: str, severity: str = "warning") -> None:
        alerts.append({"run_id": run_dir.name, "code": code, "severity": severity, "detail": detail})

    status_path = run_dir / "status.json"
    if not status_path.is_file():
        add("missing_status", "缺少 status.json")
        return alerts
    status = _read_json(status_path)
    name = str(status.get("status") or "")
    if not name:
        add("missing_status", "status.json 没有 status 字段")
        return alerts

    if name == "running":
        age = _age_seconds(status.get("updated_at"))
        if not _pid_alive(status.get("pid")):
            add("stale_pid", f"PID {status.get('pid')} 已不存在但状态仍为 running", "critical")
        elif age is not None and age > stale_seconds:
            add("stale_heartbeat", f"心跳已 {age:.0f}s 未更新（阈值 {stale_seconds:.0f}s）", "critical")
    elif name == "failed":
        add("failed", str(status.get("error") or "训练失败（未记录原因）"), "critical")

    if name in TERMINAL:
        if not any((run_dir / item).is_file() for item in CHECKPOINTS):
            add("missing_checkpoint", "终态但没有 last/best 检查点")
        if not (run_dir / "training_report.json").is_file():
            add("missing_report", "终态但没有 training_report.json")
    return alerts


def scan(runs_dir: Path, stale_seconds: float = 120.0, min_free_gb: float = 1.0) -> dict:
    """扫描整个 runs 目录，返回 ``{alerts, runs, disk}``。"""
    alerts: list[dict] = []
    runs: list[str] = []
    if runs_dir.is_dir():
        for entry in sorted(runs_dir.iterdir()):
            if not entry.is_dir():
                continue
            try:
                validate_run_id(entry.name)
            except Exception:  # noqa: BLE001 - 非运行目录直接跳过
                continue
            runs.append(entry.name)
            alerts.extend(inspect_run(entry, stale_seconds))
    disk = {"path": str(runs_dir), "free_gb": None, "total_gb": None}
    try:
        usage = shutil.disk_usage(runs_dir)
        disk["free_gb"] = round(usage.free / 1e9, 2)
        disk["total_gb"] = round(usage.total / 1e9, 2)
    except OSError:
        pass
    if disk["free_gb"] is not None and disk["free_gb"] < min_free_gb:
        alerts.append(
            {
                "run_id": "",
                "code": "low_disk",
                "severity": "critical",
                "detail": f"剩余 {disk['free_gb']}GB < 阈值 {min_free_gb}GB",
            }
        )
    return {"runs_dir": str(runs_dir), "runs": runs, "count": len(runs), "alerts": alerts, "disk": disk}


def main(argv: list[str] | None = None) -> int:
    """命令行入口：0 正常、1 有告警、2 参数错误。"""
    parser = argparse.ArgumentParser(description="Inspect MiniGPT runs and report operational alerts")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--stale-seconds", type=float, default=120.0)
    parser.add_argument("--min-free-gb", type=float, default=1.0)
    parser.add_argument("--json", action="store_true", help="输出 JSON（告警系统用）")
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir).expanduser().resolve()
    if not runs_dir.is_dir():
        print(f"runs dir not found: {runs_dir}", file=sys.stderr)
        return 2
    report = scan(runs_dir, stale_seconds=args.stale_seconds, min_free_gb=args.min_free_gb)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"runs: {report['count']}  ({runs_dir})")
        for alert in report["alerts"]:
            target = alert["run_id"] or "(disk)"
            print(f"[{alert['severity']}] {target}: {alert['code']} - {alert['detail']}")
        if not report["alerts"]:
            print("no alerts")
    return 1 if report["alerts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
