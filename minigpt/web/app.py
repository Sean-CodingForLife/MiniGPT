"""看板应用层：把文件系统与 JobManager 组合成 JSON API。

``DashboardApp`` 只处理数据与业务规则，不包含 socket 细节，因此单元测试可以
直接构造并调用；HTTP 路由在 :mod:`minigpt.web.handler`，监听与工厂在
:mod:`minigpt.web.server`，读取容错在 :mod:`minigpt.web.readers`。

模块级不导入 torch：看板必须能在没有 PyTorch 的机器上运行。
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from minigpt import __version__, resources
from minigpt.config import PRESETS, default_project_root
from minigpt.training.job_manager import (
    ACTIVE_STATUSES,
    ConfigError,
    ConfigStore,
    JobLimitExceeded,
    JobManager,
    JobManagerError,
    JobNotFound,
    iso_from_mtime,
    iso_now,
    validate_run_id,
)
from minigpt.training.project_store import ProjectStore
from minigpt.web import stages
from minigpt.web.constants import (
    COMPARE_REPORT_KEYS,
    COMPARE_SERIES_COLUMNS,
    DEFAULT_ALLOWED_HOSTS,
    EVENT_TAIL_DEFAULT,
    EVENT_TAIL_MAX,
    MAX_COMPARE_RUNS,
    MAX_INFERENCE_CONCURRENCY,
    MAX_INFERENCE_VARIANTS,
    MAX_PREFIX_TOKENS,
    MAX_PROMPT_CHARS,
    RUN_ARTIFACTS,
    RUN_STALE_SECONDS,
    SAMPLE_LIMIT_MAX,
)
from minigpt.web.diagnostics import append_diagnostic, public_message
from minigpt.web.errors import ApiError
from minigpt.web.inference_proc import InferenceProcessMixin, _StderrCapture
from minigpt.web.readers import (
    JsonlTailCache,
    MetricsCache,
    _extract_config,
    _interpolate_report,
    _pick_checkpoint,
    _relative_display,
    read_json_tolerant,
    read_text_tail,
)

class DashboardApp(InferenceProcessMixin):
    """控制面板应用对象（不含 socket 细节，便于单独测试）。

    推理子进程管理经 InferenceProcessMixin 并入（见 inference_proc.py）。
    """

    def __init__(
        self,
        project_root: str | Path | None = None,
        runs_dir: str | Path | None = None,
        web_dir: str | Path | None = None,
        configs_dir: str | Path | None = None,
        projects_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        dist_dir: str | Path | None = None,
        max_jobs: int = 1,
        command_builder: Any = None,
        stop_timeout: float = 5.0,
        python_executable: str | None = None,
        verbose: bool = False,
    ) -> None:
        """装配看板依赖：目录、任务管理器、缓存、项目/配置存储。"""
        root = Path(project_root or default_project_root()).expanduser().resolve()
        self.project_root = root

        def resolve(value: str | Path | None, fallback: str) -> Path:
            candidate = Path(value) if value is not None else Path(fallback)
            if not candidate.is_absolute():
                candidate = root / candidate
            return candidate.expanduser().resolve()

        self.runs_dir = resolve(runs_dir, "runs")
        if web_dir is None:
            # 源码检出用 <repo>/web；wheel 安装用随包副本 minigpt/_data/web。
            try:
                self.web_dir = resources.web_dir().resolve()
            except FileNotFoundError:
                self.web_dir = resolve(None, "web")
        else:
            self.web_dir = resolve(web_dir, "web")
        self.configs_dir = resolve(configs_dir, "configs")
        self.data_dir = resolve(data_dir, "data")
        self.dist_dir = resolve(dist_dir, "dist")
        self.config_store = ConfigStore(self.configs_dir, project_root=root)
        self.projects_dir = resolve(projects_dir, "projects")
        self.project_store = ProjectStore(self.projects_dir, project_root=root)
        self.job_manager = JobManager(
            project_root=root,
            runs_dir=self.runs_dir,
            max_jobs=max_jobs,
            command_builder=command_builder,
            stop_timeout=stop_timeout,
            python_executable=python_executable,
        )
        # N08：评估进程收尾时向该 run 的 events.jsonl 写 eval_end 事件。
        self.job_manager.eval_finish_hook = self._on_eval_finished
        self.verbose = bool(verbose)
        self.started_at = time.time()
        self.started_at_iso = iso_now()
        self._inference_lock = threading.Lock()
        self._inference_processes: set[subprocess.Popen[str]] = set()
        self._inference_stderr: dict[subprocess.Popen[str], _StderrCapture] = {}
        self._inference_slots = threading.BoundedSemaphore(MAX_INFERENCE_CONCURRENCY)
        # R18：参数对比的服务端取消令牌。浏览器 abort() 只断开连接，不会停止
        # 服务端正在跑的计算；对比请求带 request_id，取消接口置位对应事件。
        self._compare_lock = threading.Lock()
        self._compare_cancels: dict[str, threading.Event] = {}
        self._compare_active_processes: dict[str, subprocess.Popen[str]] = {}
        # R09：Host/Origin 白名单；create_server 在监听地址确定后覆盖。
        self.allowed_hosts: set[str] = set(DEFAULT_ALLOWED_HOSTS)
        self.allow_any_ip_literal = False
        # F27：轮询增量读取游标（每 run 每文件一份，线程安全）。
        self._events_cache = JsonlTailCache(keep=max(64, EVENT_TAIL_DEFAULT))
        self._samples_cache = JsonlTailCache(keep=max(64, SAMPLE_LIMIT_MAX))
        self._metrics_cache = MetricsCache()

    # -- 诊断日志（完整细节留本地，对外响应脱敏） ---------------------------
    @property
    def diagnostic_log_path(self) -> Path:
        """返回诊断日志文件路径（按需创建目录）。"""
        return self.runs_dir / "dashboard.log"

    def log_diagnostic(
        self, context: str, detail: str = "", exc: BaseException | None = None
    ) -> None:
        """把完整诊断追加到 ``runs/dashboard.log``（best-effort）。"""

        append_diagnostic(self.diagnostic_log_path, context, detail=detail, exc=exc)

    def _public(self, message: str) -> str:
        """对外错误摘要：去掉绝对路径/堆栈并截断长度。"""

        return public_message(message, roots=(self.project_root, self.runs_dir))

    # -- 生命周期 -----------------------------------------------------------
    def close(self) -> None:
        """服务关闭：停止活动训练任务与残留推理子进程，避免孤儿进程。"""

        with self._inference_lock:
            processes = list(self._inference_processes)
        for process in processes:
            self.close_inference_process(process)
        self.job_manager.shutdown()

    # -- 基础信息 -----------------------------------------------------------
    def health(self) -> dict[str, Any]:
        """健康检查：返回状态、版本与关键目录。"""
        return {
            "status": "ok",
            "service": "minigpt-dashboard",
            "version": __version__,
            "time": iso_now(),
            "started_at": self.started_at_iso,
            "uptime_s": round(time.time() - self.started_at, 1),
            "active_jobs": self.job_manager.active_count(),
            "max_jobs": self.job_manager.max_jobs,
            "project_root": _relative_display(self.project_root, self.project_root),
        }

    def presets(self) -> dict[str, Any]:
        """返回可用训练预设及其默认字段。"""
        names = sorted(PRESETS)
        return {
            "names": names,
            "presets": {name: PRESETS[name].to_dict() for name in names},
        }

    def system(self) -> dict[str, Any]:
        """返回系统信息（Python/torch/设备/线程）供页面展示。"""
        torch_available = importlib.util.find_spec("torch") is not None
        torch_version = None
        if torch_available:
            try:
                torch_version = importlib.metadata.version("torch")
            except importlib.metadata.PackageNotFoundError:
                torch_version = None
            except Exception:  # noqa: BLE001 - 元数据损坏不应让 API 失败
                torch_version = None
        return {
            "time": iso_now(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_available": torch_available,
            "torch_version": torch_version,
            "backend": "stdlib",
            "project_root": _relative_display(self.project_root, self.project_root),
            "runs_dir": _relative_display(self.project_root, self.runs_dir),
            "web_dir": _relative_display(self.project_root, self.web_dir),
            "configs_dir": _relative_display(self.project_root, self.configs_dir),
            "max_jobs": self.job_manager.max_jobs,
            "active_jobs": self.job_manager.active_count(),
            "preset_count": len(PRESETS),
            "server_started_at": self.started_at_iso,
        }

    # -- 配置 ---------------------------------------------------------------
    def list_configs(self) -> dict[str, Any]:
        """列出 configs/ 下的配置名。"""
        configs = self.config_store.list()
        return {"configs": configs, "configs_dir": str(self.configs_dir), "count": len(configs)}

    def create_config(self, body: dict[str, Any]) -> dict[str, Any]:
        """校验并新建一个配置文件。"""
        if not isinstance(body, dict):
            raise ConfigError("请求体必须是 JSON 对象")
        if "name" not in body:
            raise ConfigError("缺少配置名 name")
        name = body["name"]
        if "config" in body:
            config_data = body["config"]
        else:
            config_data = {key: value for key, value in body.items() if key != "name"}
        saved = self.config_store.save(str(name), config_data)
        saved["valid"] = True
        return saved

    def get_config(self, name: str) -> dict[str, Any]:
        """读取指定配置内容。"""
        return self.config_store.get(name)

    def save_config(self, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """覆盖保存指定配置。"""
        if not isinstance(body, dict):
            raise ConfigError("请求体必须是 JSON 对象")
        if "config" in body:
            config_data = body["config"]
        else:
            config_data = body
        saved = self.config_store.save(name, config_data)
        saved["valid"] = True
        saved["updated"] = True
        return saved

    def delete_config(self, name: str) -> dict[str, Any]:
        """删除指定配置。"""
        return self.config_store.delete(name)

    def validate_config(self, body: dict[str, Any]) -> dict[str, Any]:
        """校验一份完整（或部分覆盖预设的）配置；结果用 ``valid`` 表达。"""

        from minigpt.training.job_manager import normalize_config  # 局部导入避免循环

        if not isinstance(body, dict):
            return {"valid": False, "errors": ["请求体必须是 JSON 对象"]}
        preset: str | None = None
        overrides: dict[str, Any] | None = None
        if isinstance(body.get("config"), dict):
            config_data = body["config"]
            preset = body.get("preset") if isinstance(body.get("preset"), str) else None
            overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else None
        else:
            config_data = dict(body)
            raw_preset = config_data.pop("preset", None)
            preset = raw_preset if isinstance(raw_preset, str) else None
            raw_overrides = config_data.pop("overrides", None)
            overrides = raw_overrides if isinstance(raw_overrides, dict) else None
        try:
            config = normalize_config(
                config_data=config_data,
                preset=preset,
                overrides=overrides,
                project_root=self.project_root,
            )
        except ConfigError as exc:
            return {"valid": False, "errors": [str(exc)], "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - 校验接口必须返回结构化结果
            return {
                "valid": False,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "error": str(exc),
            }
        return {
            "valid": True,
            "errors": [],
            "config": config.to_dict(portable=True),
            "resolved": config.to_dict(),
        }

    # -- 任务 ---------------------------------------------------------------
    def list_jobs(self) -> dict[str, Any]:
        """列出活动任务与历史任务（按更新时间倒序）。"""
        jobs = [record.to_dict() for record in self.job_manager.list_jobs()]
        return {
            "jobs": jobs,
            "count": len(jobs),
            "active": sum(1 for job in jobs if job.get("active")),
            "max_jobs": self.job_manager.max_jobs,
        }

    def get_job(self, job_id: str) -> dict[str, Any]:
        """返回单个任务详情；不存在时 404。"""
        record = self.job_manager.get_job(job_id)
        if record is not None:
            return {"job": record.to_dict(), "source": "memory"}
        run_dir = self._run_dir(job_id)
        job = self._disk_job_view(job_id, run_dir)
        return {"job": job, "source": "disk"}

    def _parse_run_body(
        self, body: dict[str, Any]
    ) -> tuple[dict[str, Any], str | None, str | None]:
        """Validate a create/start request and merge saved config/overrides."""

        if not isinstance(body, dict):
            raise ConfigError("请求体必须是 JSON 对象")
        allowed = {"preset", "config", "config_name", "overrides", "run_name", "stage"}
        unknown = sorted(set(body) - allowed)
        if unknown:
            raise ConfigError(f"未知的任务请求字段: {unknown}")

        preset = body.get("preset")
        run_name = body.get("run_name")
        stage = body.get("stage")
        config_name = body.get("config_name")
        config_data = body.get("config")
        overrides = body.get("overrides")

        if preset is not None and not isinstance(preset, str):
            raise ConfigError("preset 必须是字符串")
        if run_name is not None and not isinstance(run_name, str):
            raise ConfigError("run_name 必须是字符串")
        if config_name is not None and not isinstance(config_name, str):
            raise ConfigError("config_name 必须是字符串")
        if isinstance(config_data, str):
            if config_name is None:
                config_name = config_data
            config_data = None
        if config_data is not None and not isinstance(config_data, dict):
            raise ConfigError("config 必须是 JSON 对象或已保存配置名")
        if overrides is not None and not isinstance(overrides, dict):
            raise ConfigError("overrides 必须是 JSON 对象")

        merged: dict[str, Any] = {}
        if config_name:
            merged.update(self.config_store.load(config_name))
        if config_data:
            merged.update(config_data)
        if overrides:
            merged.update(overrides)
        if stage is not None:
            merged["stage"] = stage
        return merged, preset, run_name

    def create_run(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create a draft run (frozen config, no process)."""

        merged, preset, run_name = self._parse_run_body(body)
        record = self.job_manager.create_run(config=merged, preset=preset, run_name=run_name)
        return {
            "job": record.to_dict(),
            "message": f"任务已创建（未启动）: {record.run_id}",
        }

    def start_job(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create a run and start it immediately (legacy convenience endpoint)."""

        merged, preset, run_name = self._parse_run_body(body)
        record = self.job_manager.start_job(config=merged, preset=preset, run_name=run_name)
        return {
            "job": record.to_dict(),
            "message": f"任务已启动: {record.run_id}",
        }

    def start_run(self, run_id: str) -> dict[str, Any]:
        """Start an existing run (draft / stopped / failed) atomically."""

        record = self.job_manager.start_run(run_id)
        return {
            "job": record.to_dict(),
            "message": f"任务已启动: {record.run_id}",
        }

    def resume_run(self, run_id: str) -> dict[str, Any]:
        """一键断点续训：复用冻结配置，从最新检查点继续。"""

        record = self.job_manager.resume_job(run_id)
        return {
            "job": record.to_dict(),
            "message": f"已从检查点续训: {record.run_id}",
        }

    def stop_job(self, job_id: str) -> dict[str, Any]:
        """请求停止某个任务子进程。"""
        record = self.job_manager.get_job(job_id)
        if record is None:
            # 历史运行（不是本服务启动的）没有可控进程，明确告知。
            self._run_dir(job_id)
            raise JobNotFound(f"运行 {job_id} 不是由当前服务启动的，无法停止")
        was_active = record.is_active
        final = self.job_manager.stop_job(job_id)
        return {
            "job": final.to_dict(),
            "stopped": was_active,
            "message": "已停止任务" if was_active else "任务已结束，无需停止",
        }

    # -- 运行历史 -----------------------------------------------------------
    def list_runs(self) -> dict[str, Any]:
        """扫描 runs/ 并返回可展示的运行列表。"""
        runs: list[dict[str, Any]] = []
        root = self.runs_dir
        if not root.is_dir():
            return {"runs": [], "count": 0, "runs_dir": str(root)}
        entries = [entry for entry in root.iterdir() if entry.is_dir()]
        for entry in entries:
            try:
                validate_run_id(entry.name)
            except ConfigError:
                continue
            try:
                runs.append(self._run_listing(entry))
            except Exception as exc:  # noqa: BLE001 - 单个坏产物不能拖垮列表
                self.log_diagnostic(f"skip unreadable run {entry.name}", exc=exc)
                continue
        runs.sort(key=lambda item: item.get("_mtime", 0.0), reverse=True)
        for item in runs:
            item.pop("_mtime", None)
        return {"runs": runs, "count": len(runs), "runs_dir": str(root)}

    def run_summary(self, run_id: str) -> dict[str, Any]:
        """汇总单个 run 的配置、状态、指标与产物。"""
        run_dir = self._run_dir(run_id)
        status = read_json_tolerant(run_dir / "status.json")
        status = status if isinstance(status, dict) else {}
        resolved = read_json_tolerant(run_dir / "resolved_config.json")
        run_config = read_json_tolerant(run_dir / "run_config.json")
        environment = read_json_tolerant(run_dir / "environment.json")
        environment = environment if isinstance(environment, dict) else {}
        report = _interpolate_report(read_json_tolerant(run_dir / "training_report.json"))
        config = _extract_config(resolved, run_config)

        events, event_count = self._events_cache.tail(run_dir / "events.jsonl")
        samples, sample_count = self._samples_cache.tail(run_dir / "samples.jsonl")
        columns, metric_rows = self._metrics_cache.read(run_dir / "metrics.csv")
        record = self.job_manager.get_job(run_id)
        display_status = (
            record.status
            if record is not None
            else str(status.get("status") or "unknown")
        )

        minirun_report = None
        minirun_run_id = None
        mini_dir = self.runs_dir / f"{run_id}-mini"
        if mini_dir.is_dir():
            minirun_run_id = f"{run_id}-mini"
            candidate = read_json_tolerant(mini_dir / "minirun_report.json")
            minirun_report = candidate if isinstance(candidate, dict) else None

        files = {name: (run_dir / name).is_file() for name in RUN_ARTIFACTS}
        run_config_obj = run_config if isinstance(run_config, dict) else {}
        updated_at = (
            status.get("updated_at")
            or run_config_obj.get("created_at")
            or iso_from_mtime(run_dir / "resolved_config.json")
            or iso_from_mtime(run_dir)
        )
        checkpoint = _pick_checkpoint(run_dir)
        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "project_id": self.project_store.project_of(run_id),
            "parent_run_id": config.get("parent_run_id") or None,
            "best_checkpoint": checkpoint.name if checkpoint is not None else None,
            "display_status": display_status,
            "status": status,
            "job": record.to_dict() if record is not None else None,
            "active": bool(record is not None and record.is_active),
            "config": config,
            "config_source": (
                "resolved_config.json"
                if isinstance(resolved, dict) and resolved
                else ("run_config.json" if isinstance(run_config, dict) else None)
            ),
            "run_config": run_config if isinstance(run_config, dict) else None,
            "environment": environment,
            "report": report,
            "minirun_report": minirun_report,
            "minirun_run_id": minirun_run_id,
            "metrics_columns": columns,
            "metrics": metric_rows[-1] if metric_rows else {},
            "metrics_count": len(metric_rows),
            "events": events[-60:],
            "event_count": event_count,
            "early_stop": [
                event for event in events if event.get("event") == "early_stop"
            ][-5:],
            "samples": samples[-5:],
            "sample_count": sample_count,
            "console_log": read_text_tail(run_dir / "console.log", 40),
            "files": files,
            "has_checkpoint": (run_dir / "last.pt").is_file() or (run_dir / "last.mgckpt").is_file(),
            "updated_at": updated_at,
        }

    def run_events(self, run_id: str, after: int, limit: int) -> dict[str, Any]:
        """按 after/limit 返回增量事件（供轮询）。"""
        run_dir = self._run_dir(run_id)
        after = max(0, int(after))
        limit = max(1, min(EVENT_TAIL_MAX, int(limit)))
        events, total = self._events_cache.window(run_dir / "events.jsonl", after, limit)
        next_after = min(after + limit, total) if total > 0 else after
        return {
            "events": events,
            "after": after,
            "next_after": next_after,
            "total": total,
            "run_id": run_id,
        }

    def run_metrics(self, run_id: str) -> dict[str, Any]:
        """返回训练曲线数据点。"""
        run_dir = self._run_dir(run_id)
        columns, rows = self._metrics_cache.read(run_dir / "metrics.csv")
        return {
            "run_id": run_id,
            "columns": columns,
            "rows": rows,
            "count": len(rows),
        }

    def run_samples(self, run_id: str, limit: int) -> dict[str, Any]:
        """返回训练期间保存的样本片段。"""
        run_dir = self._run_dir(run_id)
        samples, _total = self._samples_cache.tail(run_dir / "samples.jsonl")
        if limit > 0:
            samples = samples[-limit:]
        return {"run_id": run_id, "samples": samples, "count": len(samples)}

    def run_console(self, run_id: str, limit: int) -> dict[str, Any]:
        """返回训练控制台日志尾部。"""
        run_dir = self._run_dir(run_id)
        return {
            "run_id": run_id,
            "console_log": read_text_tail(run_dir / "console.log", limit),
        }

    # -- N07 多 run 对比 ------------------------------------------------------
    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        """聚合多个 run 的 metrics.csv 曲线与 training_report.json 摘要。

        * run id 逐个白名单校验（非法 id → 400，不存在 → 404）；
        * 去重但保持请求顺序；最多 ``MAX_COMPARE_RUNS`` 个，防止一次拉爆内存；
        * 曲线只取 step/train_loss/val_loss/val_ppl 四列，坏值/空值保留为 null。
        """

        if not isinstance(run_ids, list) or not run_ids:
            raise ApiError(400, "缺少 runs 参数（逗号分隔的运行 id）")
        cleaned: list[str] = []
        for raw in run_ids:
            run_id = validate_run_id(str(raw).strip())
            if run_id not in cleaned:
                cleaned.append(run_id)
        if not cleaned:
            raise ApiError(400, "缺少 runs 参数（逗号分隔的运行 id）")
        if len(cleaned) > MAX_COMPARE_RUNS:
            raise ApiError(400, f"一次最多对比 {MAX_COMPARE_RUNS} 个运行")
        runs: list[dict[str, Any]] = []
        for run_id in cleaned:
            run_dir = self._run_dir(run_id)
            columns, rows = self._metrics_cache.read(run_dir / "metrics.csv")
            series: dict[str, list[Any]] = {"step": []}
            for name in COMPARE_SERIES_COLUMNS:
                series[name] = []
            for row in rows:
                step = row.get("step")
                if not isinstance(step, (int, float)) or isinstance(step, bool):
                    continue
                series["step"].append(step)
                for name in COMPARE_SERIES_COLUMNS:
                    value = row.get(name)
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        value = None
                    series[name].append(value)
            report = _interpolate_report(read_json_tolerant(run_dir / "training_report.json"))
            summary = (
                {key: report.get(key) for key in COMPARE_REPORT_KEYS if key in report}
                if report is not None
                else None
            )
            status = read_json_tolerant(run_dir / "status.json")
            status = status if isinstance(status, dict) else {}
            resolved = read_json_tolerant(run_dir / "resolved_config.json")
            run_config = read_json_tolerant(run_dir / "run_config.json")
            config = _extract_config(resolved, run_config)
            record = self.job_manager.get_job(run_id)
            runs.append(
                {
                    "run_id": run_id,
                    "stage": status.get("stage") or config.get("stage"),
                    "display_status": (
                        record.status
                        if record is not None
                        else str(status.get("status") or "unknown")
                    ),
                    "metrics_columns": columns,
                    "metrics_count": len(rows),
                    "series": series,
                    "report": summary,
                }
            )
        return {"runs": runs, "count": len(runs)}

    @staticmethod
    def _status_is_stale(status: dict[str, Any]) -> bool:
        """True when a ``running`` status has not been refreshed for a minute."""

        updated = status.get("updated_at")
        if not updated:
            return True
        try:
            parsed = datetime.fromisoformat(str(updated).replace("Z", "+00:00"))
        except ValueError:
            return True
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - parsed).total_seconds() > RUN_STALE_SECONDS

    def delete_run(self, run_id: str, force: bool = False) -> dict[str, Any]:
        """Delete a run directory. Destructive: checkpoint/metrics/events go away.

        Active training runs (this server's jobs or a fresh on-disk ``running``
        status) are refused with 409 so a training process never loses files
        under its feet.  ``force=True`` allows deleting a **stale** run whose
        process is gone but ``status.json`` still says ``running``.
        """

        run_dir = self._run_dir(run_id)
        # Hold the manager lock across check + delete so a concurrent start_run
        # cannot launch a process into the directory we are about to remove.
        with self.job_manager._lock:
            job = self.job_manager.get_job(run_dir.name)
            if job is not None and job.is_active:
                raise ApiError(409, '运行 {} 还有活动任务；先停止再删除'.format(run_dir.name))
            status = read_json_tolerant(run_dir / 'status.json') or {}
            status_name = str(status.get('status', '') or '')
            if status_name in ACTIVE_STATUSES:
                stale = self._status_is_stale(status)
                if not force:
                    hint = '；该任务心跳已过期，可用强制删除' if stale else ''
                    raise ApiError(409, '运行 {} 状态为 {}；先停止再删除{}'.format(run_dir.name, status_name, hint))
                if not stale:
                    raise ApiError(409, '运行 {} 仍在更新心跳，拒绝强制删除'.format(run_dir.name))
                # 心跳过期 != 进程已退出：外部 CLI 训练可能只是长时间没写心跳
                # （大 checkpoint、慢磁盘、被挂起）。只要 PID 还活着就拒绝。
                from minigpt.training.job_manager import _pid_alive

                if _pid_alive(status.get('pid')):
                    raise ApiError(
                        409,
                        '运行 {} 的训练进程仍在运行（PID {}），拒绝强制删除'.format(
                            run_dir.name, status.get('pid')
                        ),
                    )
            last_error: OSError | None = None
            for attempt in range(5):
                try:
                    shutil.rmtree(run_dir)
                    last_error = None
                    break
                except OSError as exc:
                    last_error = exc
                    if attempt == 4:
                        break
                    # Windows 上杀毒/索引/刚关闭的日志句柄会短暂占用目录；
                    # 重试几次，避免把可恢复的占用报成 500。
                    time.sleep(0.05 * (attempt + 1))
            if last_error is not None:
                raise ApiError(500, '删除运行失败: {}'.format(last_error)) from last_error
            # Windows 上 rmtree 返回后目录可能短暂处于 delete-pending，exists()
            # 仍为 True；等到它真正消失再返回 200，避免“成功但还在”的假象。
            deadline = time.monotonic() + 1.0
            while run_dir.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            if run_dir.exists():
                raise ApiError(500, '删除运行失败: 目录仍被占用 {}'.format(run_dir))
            self._events_cache.invalidate(run_dir / 'events.jsonl')
            self._samples_cache.invalidate(run_dir / 'samples.jsonl')
            self._metrics_cache.invalidate(run_dir / 'metrics.csv')
            try:
                self.job_manager.forget_job(run_dir.name)
            except JobManagerError:
                pass
        return {'deleted': run_dir.name, 'message': '已删除运行 {}'.format(run_dir.name)}

    # -- 只读阶段视图：数据 / 评测 / 导出 ------------------------------------
    def datasets(self) -> dict[str, Any]:
        """列出 ``data/`` 下的语料与 SFT 数据集（只读扫描）。"""

        payload = stages.scan_datasets(self.data_dir)
        payload["project_root"] = str(self.project_root)
        return payload

    def dataset(self, name: str, limit: int = stages.MAX_SAMPLES) -> dict[str, Any]:
        """单个数据集详情：完整 meta + SFT 样例 / 预训练语料预览。"""

        detail = stages.dataset_detail(self.data_dir, name, limit=limit)
        if detail is None:
            raise ApiError(404, f"数据集不存在: {name}")
        return detail

    def evaluations(self) -> dict[str, Any]:
        """扫描 ``runs/<id>/eval_*`` 下的评测报告（只读）。"""

        payload = stages.scan_evaluations(self.runs_dir)
        payload["project_root"] = str(self.project_root)
        return payload

    def evaluation(
        self,
        run_id: str,
        eval_name: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """单个评测详情：报告 + predictions 头部 + 能力边界草稿。"""

        detail = stages.evaluation_detail(
            self.runs_dir, run_id, eval_name=eval_name or None, limit=limit
        )
        if detail is None:
            raise ApiError(404, f"评测不存在: {run_id}")
        return detail

    def exports(self) -> dict[str, Any]:
        """列出 ``dist/`` 下的导出包（以 MANIFEST.json 为准，只读）。"""

        payload = stages.scan_exports(self.dist_dir)
        payload["project_root"] = str(self.project_root)
        return payload

    def export(self, name: str) -> dict[str, Any]:
        """返回某个 dist 模型包的详情。"""
        detail = stages.export_detail(self.dist_dir, name)
        if detail is None:
            raise ApiError(404, f"导出包不存在: {name}")
        source_run = detail.get("run_id")
        detail["run_missing"] = bool(source_run) and not (self.runs_dir / str(source_run)).is_dir()
        return detail

    # -- N08 面板内评估 ------------------------------------------------------
    def evaluation_datasets(self) -> list[str]:
        """data/ 下可用于评估的数据集白名单（有元信息且含 val/test 切分）。"""

        payload = stages.scan_datasets(self.data_dir)
        names: list[str] = []
        for entry in payload.get("datasets", []):
            if entry.get("kind") == "sft":
                ok = bool(entry.get("has_jsonl"))
            else:
                ok = bool(entry.get("has_binary"))
            if ok:
                names.append(str(entry.get("name")))
        return names

    def _evaluate_command(
        self,
        run_dir: Path,
        checkpoint: Path,
        dataset: str,
        split: str,
        output_dir: Path,
        limits: dict[str, int] | None = None,
    ) -> list[str]:
        """固定评估命令：仓库内 evaluate.py；测试可注入假命令。"""

        script = self.project_root / "evaluate.py"
        if not script.is_file():
            raise ApiError(500, "评估脚本 evaluate.py 不存在")
        command = [
            self.job_manager.python_executable,
            "-u",
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--data_dir",
            str(self.data_dir / dataset),
            "--split",
            split,
            "--output_dir",
            str(output_dir),
            "--device",
            "auto",
        ]
        for flag, value in (limits or {}).items():
            command += [flag, str(value)]
        return command

    def _append_eval_event(self, run_dir: Path, run_id: str, event: str, payload: dict[str, Any]) -> None:
        """向该 run 的 events.jsonl 追加评估事件（与训练事件同 schema）。"""

        record = {
            "v": 1,
            "ts": iso_now(),
            "run_id": run_id,
            "event": event,
            "step": 0,
            "payload": payload,
        }
        try:
            with open(run_dir / "events.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        except OSError:
            pass

    def start_evaluation(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST /api/v1/evaluate：起 evaluate.py 子进程，进度写该 run 的 eval 事件。"""

        if not isinstance(body, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        run_id = body.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ApiError(400, "run_id 不能为空")
        run_dir = self._run_dir(run_id.strip())
        run_id = run_dir.name
        dataset = body.get("dataset")
        if not isinstance(dataset, str) or not dataset.strip():
            raise ApiError(400, "dataset 不能为空")
        dataset = dataset.strip()
        whitelist = self.evaluation_datasets()
        if dataset not in whitelist:
            raise ApiError(400, f"数据集不在评估白名单内: {dataset}；可选: {', '.join(whitelist) or '（空）'}")
        split = body.get("split", "test")
        if split not in {"val", "test"}:
            raise ApiError(400, "split 必须是 val 或 test")
        checkpoint = _pick_checkpoint(run_dir)
        if checkpoint is None:
            raise ApiError(400, f"运行 {run_id} 没有 best/last 检查点（.pt / .mgckpt），无法评估")
        limits: dict[str, int] = {}
        for key, flag, minimum, maximum in (
            ("max_samples", "--max_samples", 1, 200),
            ("max_new_tokens", "--max_new_tokens", 1, 120),
            ("num_batches", "--num_batches", 1, 50),
        ):
            if key in body:
                value = body[key]
                if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                    raise ApiError(400, f"{key} 必须是 [{minimum}, {maximum}] 内的整数")
                limits[flag] = value
        eval_name = f"eval_{split}"
        output_dir = run_dir / eval_name
        if limits:
            command = self._evaluate_command(run_dir, checkpoint, dataset, split, output_dir, limits)
        else:
            command = self._evaluate_command(run_dir, checkpoint, dataset, split, output_dir)
        try:
            record = self.job_manager.start_eval_job(
                run_id,
                command,
                dataset=dataset,
                split=split,
                eval_dir=eval_name,
                run_dir=run_dir,
                console_log=run_dir / "eval_console.log",
                status_path=run_dir / "eval_status.json",
            )
        except JobLimitExceeded as exc:
            raise ApiError(409, str(exc)) from exc
        self._append_eval_event(
            run_dir,
            run_id,
            "eval_start",
            {
                "dataset": dataset,
                "split": split,
                "eval_dir": eval_name,
                "checkpoint": checkpoint.name,
                "pid": record.pid,
            },
        )
        self._events_cache.invalidate(run_dir / "events.jsonl")
        return record.to_dict()

    def _on_eval_finished(self, record: Any) -> None:
        """JobManager 评估收尾回调：写 eval_end 事件并失效事件缓存。"""

        run_dir = Path(record.run_dir)
        self._append_eval_event(
            run_dir,
            record.run_id,
            "eval_end",
            {
                "dataset": record.dataset,
                "split": record.split,
                "eval_dir": record.eval_dir,
                "status": record.status,
                "returncode": record.returncode,
                "elapsed_s": record.elapsed_s,
                "error": record.error,
            },
        )
        self._events_cache.invalidate(run_dir / "events.jsonl")

    def _eval_result(self, run_dir: Path, eval_name: str | None) -> dict[str, Any] | None:
        """读取并返回某个评估目录的结果摘要。"""
        if not eval_name:
            return None
        report = read_json_tolerant(run_dir / eval_name / "evaluation.json")
        return report if isinstance(report, dict) else None

    def evaluate_status(self, run_id: str) -> dict[str, Any]:
        """GET /api/v1/evaluate/status：内存记录优先，重启后回退状态文件。"""

        run_dir = self._run_dir(str(run_id))
        run_id = run_dir.name
        record = self.job_manager.get_eval_job(run_id)
        if record is not None:
            if record.is_active:
                # 立即收割已退出进程，避免状态查询看到滞后的 running。
                self.job_manager.poll()
                record = self.job_manager.get_eval_job(run_id) or record
            payload = record.to_dict()
            payload["result"] = self._eval_result(run_dir, record.eval_dir)
            return payload
        status = read_json_tolerant(run_dir / "eval_status.json")
        if isinstance(status, dict) and status.get("kind") == "evaluation":
            name = str(status.get("status") or "unknown")
            if name in ACTIVE_STATUSES:
                from minigpt.training.job_manager import _pid_alive

                if not _pid_alive(status.get("pid")):
                    name = "failed"
                    status = dict(status, status=name, error="评估进程已不在运行（服务可能重启过）")
            return {
                "kind": "evaluation",
                "run_id": run_id,
                "dataset": status.get("dataset"),
                "split": status.get("split"),
                "eval_dir": status.get("eval_dir"),
                "status": name,
                "active": name in ACTIVE_STATUSES,
                "pid": status.get("pid"),
                "started_at": status.get("started_at"),
                "ended_at": status.get("ended_at"),
                "returncode": status.get("returncode"),
                "error": status.get("error"),
                "source": "disk",
                "result": self._eval_result(run_dir, status.get("eval_dir")),
            }
        # 从未通过面板评估：若有历史评测报告也一并给出。
        latest = stages.evaluation_detail(self.runs_dir, run_id, limit=1)
        return {
            "kind": "evaluation",
            "run_id": run_id,
            "status": "idle",
            "active": False,
            "dataset": None,
            "split": None,
            "eval_dir": latest.get("eval_dir") if latest else None,
            "result": (latest or {}).get("report"),
            "source": "none",
        }

    # -- 生成可视化 ---------------------------------------------------------
    def build_inference_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """校验浏览器请求并冻结成推理子进程的固定请求体。

        浏览器只能传运行 id（服务端解析为 ``runs/<id>/best.pt``）、生成参数
        和可选的 ``prefix_token_ids``（改选分支用），不能传任意路径。
        """

        def _int(name: str, default: int, minimum: int, maximum: int) -> int:
            try:
                value = int(payload.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ApiError(400, f"{name} 必须是整数") from exc
            if not minimum <= value <= maximum:
                raise ApiError(400, f"{name} 必须在 [{minimum}, {maximum}] 内")
            return value

        def _float(name: str, default: float, minimum: float, maximum: float) -> float:
            try:
                value = float(payload.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ApiError(400, f"{name} 必须是数字") from exc
            if not minimum <= value <= maximum:
                raise ApiError(400, f"{name} 必须在 [{minimum}, {maximum}] 内")
            return value

        if not isinstance(payload, dict):
            raise ApiError(400, "请求体必须是 JSON object")
        run_id = payload.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ApiError(400, "run_id 不能为空")
        run_dir = self._run_dir(run_id.strip())
        checkpoint = _pick_checkpoint(run_dir)
        if checkpoint is None:
            raise ApiError(400, f"运行 {run_dir.name} 没有 best/last 检查点（.pt / .mgckpt），无法生成")
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str):
            raise ApiError(400, "prompt 必须是字符串")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ApiError(400, f"prompt 不能超过 {MAX_PROMPT_CHARS} 字符")
        template = str(payload.get("template", "auto"))
        if template not in {"auto", "qa", "raw"}:
            raise ApiError(400, "template 必须是 auto/qa/raw")
        device = str(payload.get("device", "auto"))
        if device not in {"auto", "cpu", "cuda"}:
            raise ApiError(400, "device 必须是 auto/cpu/cuda")
        prefix = payload.get("prefix_token_ids") or []
        if not isinstance(prefix, list):
            raise ApiError(400, "prefix_token_ids 必须是整数数组")
        if len(prefix) > MAX_PREFIX_TOKENS:
            raise ApiError(400, f"prefix_token_ids 不能超过 {MAX_PREFIX_TOKENS} 个")
        prefix_ids: list[int] = []
        for value in prefix:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ApiError(400, "prefix_token_ids 只能包含整数")
            if value < 0 or value > 1_000_000:
                raise ApiError(400, "prefix_token_ids 超出范围")
            prefix_ids.append(value)
        return {
            "checkpoint": str(checkpoint),
            "prompt": prompt,
            "max_new_tokens": _int("max_new_tokens", 24, 1, 256),
            "temperature": _float("temperature", 0.8, 0.0, 5.0),
            "top_k": _int("top_k", 40, 0, 1000),
            "top_p": _float("top_p", 1.0, 0.0, 1.0),
            "repetition_penalty": _float("repetition_penalty", 1.0, 0.1, 5.0),
            "no_repeat_ngram_size": _int("no_repeat_ngram_size", 0, 0, 8),
            "trace_top_k": _int("trace_top_k", 5, 0, 20),
            "trace_candidates": _int("trace_candidates", 20, 3, 50),
            "max_context": _int("max_context", 32, 1, 128),
            "seed": _int("seed", 1337, 0, 2_147_483_647),
            "template": template,
            "device": device,
            "prefix_token_ids": prefix_ids,
        }

    def inference(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one model generation in a PyTorch-capable subprocess.

        The dashboard process itself stays standard-library-only.  The fixed
        worker command reads one JSON request and writes one JSON trace.
        """

        request = self.build_inference_request(payload)
        if not self._inference_slots.acquire(blocking=False):
            raise ApiError(429, "推理并发已达上限，请稍后重试")
        try:
            result = self._run_inference_worker(request)
        finally:
            self._inference_slots.release()
        result["run_id"] = Path(request["checkpoint"]).parent.name
        result["checkpoint"] = Path(request["checkpoint"]).name
        return result

    # -- 项目级流水线管理 -----------------------------------------------------
    def list_projects(self) -> dict[str, Any]:
        """列出所有项目及其关联 run。"""
        items = self.project_store.list()
        return {"projects": items, "count": len(items)}

    def create_project(self, body: dict[str, Any]) -> dict[str, Any]:
        """新建项目。"""
        if not isinstance(body, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ApiError(400, "name 不能为空")
        note = body.get("note") or ""
        if not isinstance(note, str):
            raise ApiError(400, "note 必须是字符串")
        project_id = body.get("project_id")
        if project_id is not None and not isinstance(project_id, str):
            raise ApiError(400, "project_id 必须是字符串")
        try:
            project = self.project_store.create(name, note=note, project_id=project_id)
        except ConfigError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"project": project, "message": f"项目已创建: {project['project_id']}"}

    def project_detail(self, project_id: str) -> dict[str, Any]:
        """返回单个项目详情与关联 run 摘要。"""
        try:
            project = self.project_store.load(project_id)
        except JobNotFound as exc:
            raise ApiError(404, str(exc)) from exc
        runs: list[dict[str, Any]] = []
        evaluations: list[dict[str, Any]] = []
        fingerprints: dict[str, Any] = {}
        for run_id in project.get("run_ids") or []:
            run_dir = self.runs_dir / run_id
            if not run_dir.is_dir():
                runs.append({"run_id": run_id, "missing": True})
                continue
            runs.append(self._run_listing(run_dir))
            for entry in stages.scan_evaluations(self.runs_dir).get("evaluations", []):
                if entry.get("run_id") == run_id:
                    evaluations.append(entry)
            report = read_json_tolerant(run_dir / "training_report.json")
            if isinstance(report, dict) and report.get("data_fingerprint"):
                fingerprints[run_id] = report["data_fingerprint"]
        member_ids = {run.get("run_id") for run in runs}
        exports = [
            entry
            for entry in stages.scan_exports(self.dist_dir).get("exports", [])
            if entry.get("run_id") in member_ids
        ]
        return {
            "project": project,
            "runs": runs,
            "evaluations": evaluations,
            "exports": exports,
            "data_fingerprints": fingerprints,
        }

    def attach_project_run(self, project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """把某个 run 关联到项目。"""
        if not isinstance(body, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        run_id = body.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ApiError(400, "run_id 不能为空")
        run_id = run_id.strip()
        if not (self.runs_dir / run_id).is_dir():
            raise ApiError(404, f"运行不存在: {run_id}")
        try:
            project = self.project_store.attach_run(project_id, run_id)
        except JobNotFound as exc:
            raise ApiError(404, str(exc)) from exc
        except ConfigError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"project": project, "message": f"运行 {run_id} 已挂入项目 {project['project_id']}"}

    # -- N09 生成参数对比 -----------------------------------------------------
    def inference_compare(self, payload: dict[str, Any]) -> dict[str, Any]:
        """同一 prompt + 多组生成参数（≤4）逐组推理，返回文本与耗时。

        * 组内参数覆盖共享参数；每组独立调用推理 worker（串行，受限并发信号量）；
        * 单组失败只标记该组 ``ok=False``，不拖垮其它组；
        * 请求级错误（run 不存在 / 超限 / 参数非法）仍然整体 4xx。
        """

        if not isinstance(payload, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        variants = payload.get("variants")
        if not isinstance(variants, list) or not variants:
            raise ApiError(400, "variants 必须是非空数组")
        if len(variants) > MAX_INFERENCE_VARIANTS:
            raise ApiError(400, f"一次最多对比 {MAX_INFERENCE_VARIANTS} 组参数")
        allowed_variant_keys = {
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "no_repeat_ngram_size",
            "max_new_tokens",
            "seed",
        }
        base = {key: value for key, value in payload.items() if key not in {"variants", "request_id"}}
        request_id = str(payload.get("request_id") or "").strip()
        if len(request_id) > 64:
            raise ApiError(400, "request_id 不能超过 64 字符")
        requests: list[dict[str, Any]] = []
        params_view: list[dict[str, Any]] = []
        for index, variant in enumerate(variants):
            if not isinstance(variant, dict):
                raise ApiError(400, f"variants[{index}] 必须是 JSON 对象")
            unknown = sorted(set(variant) - allowed_variant_keys)
            if unknown:
                raise ApiError(400, f"variants[{index}] 含未知字段: {unknown}")
            merged = dict(base)
            merged.update(variant)
            try:
                request = self.build_inference_request(merged)
            except ApiError as exc:
                raise ApiError(exc.status, f"variants[{index}]: {exc.message}") from exc
            requests.append(request)
            params_view.append(
                {
                    key: request[key]
                    for key in (
                        "temperature",
                        "top_k",
                        "top_p",
                        "repetition_penalty",
                        "no_repeat_ngram_size",
                        "max_new_tokens",
                        "seed",
                    )
                }
            )
        results: list[dict[str, Any]] = []
        cancel_event: threading.Event | None = None
        if request_id:
            cancel_event = threading.Event()
            with self._compare_lock:
                self._compare_cancels[request_id] = cancel_event
        try:
            for index, request in enumerate(requests):
                if cancel_event is not None and cancel_event.is_set():
                    # 已取消：未开始的组直接标记，不再启动推理子进程。
                    for skipped in range(index, len(requests)):
                        results.append(
                            {
                                "index": skipped,
                                "params": params_view[skipped],
                                "ok": False,
                                "text": None,
                                "elapsed_ms": None,
                                "error": "已取消",
                                "cancelled": True,
                                "result": None,
                            }
                        )
                    break
                entry: dict[str, Any] = {
                    "index": index,
                    "params": params_view[index],
                    "ok": False,
                    "text": None,
                    "elapsed_ms": None,
                    "error": None,
                    "cancelled": False,
                    "result": None,
                }
                # 内部标记：让 _run_inference_worker 把进程句柄登记到取消表。
                worker_request = dict(request)
                if request_id:
                    worker_request["_request_id"] = request_id
                started = time.perf_counter()
                try:
                    if not self._inference_slots.acquire(blocking=False):
                        raise ApiError(429, "推理并发已达上限，请稍后重试")
                    try:
                        result = self._run_inference_worker(worker_request)
                    finally:
                        self._inference_slots.release()
                except ApiError as exc:
                    entry["error"] = exc.message
                    entry["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                    if cancel_event is not None and cancel_event.is_set():
                        # 取消时被 kill 的那一组也归为 cancelled，不当作普通失败。
                        entry["cancelled"] = True
                    results.append(entry)
                    continue
                except Exception as exc:  # noqa: BLE001 - 单组异常不能拖垮整体
                    self.log_diagnostic(f"inference compare variant {index} failed", exc=exc)
                    entry["error"] = self._public(f"{type(exc).__name__}: {exc}")
                    entry["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                    results.append(entry)
                    continue
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
                final = result.get("final") if isinstance(result.get("final"), dict) else {}
                entry.update(
                    ok=True,
                    text=str(final.get("continuation") or ""),
                    elapsed_ms=elapsed_ms,
                    result=result,
                )
                results.append(entry)
        finally:
            if request_id:
                with self._compare_lock:
                    self._compare_cancels.pop(request_id, None)
        return {
            "run_id": Path(requests[0]["checkpoint"]).parent.name,
            "prompt": requests[0]["prompt"],
            "count": len(results),
            "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
            "results": results,
        }

    def cancel_inference_compare(self, payload: dict[str, Any]) -> dict[str, Any]:
        """取消一个正在执行的参数对比（浏览器 abort 不会停服务端计算）。"""

        if not isinstance(payload, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        request_id = str(payload.get("request_id") or "").strip()
        if not request_id:
            raise ApiError(400, "缺少 request_id")
        with self._compare_lock:
            event = self._compare_cancels.get(request_id)
        if event is None:
            return {"cancelled": False, "message": "对比已结束或不存在"}
        event.set()
        # 不在取消线程里直接 kill：worker 线程每 50ms 轮询同一事件，
        # 由它 kill 自己持有的 Popen，避免两个线程并发操作同一个句柄。
        # 这样既能在一次轮询内停掉正在跑的那一组，也不会只拦住后续组。
        return {"cancelled": True, "message": "已请求取消对比"}

    # 推理子进程管理（_inference_command / start_inference_process /
    # close_inference_process / _run_inference_worker 等）已拆至
    # minigpt.web.inference_proc.InferenceProcessMixin，经类继承并入。

    # -- 内部 ---------------------------------------------------------------
    def _run_dir(self, run_id: str) -> Path:
        """把 run_id 解析为 runs/ 下的目录并校验存在。"""
        run_id = validate_run_id(str(run_id))
        root = self.runs_dir.resolve()
        candidate = (root / run_id).resolve()
        if candidate != root and not candidate.is_relative_to(root):
            raise JobNotFound(f"运行不存在: {run_id}")
        if not candidate.is_dir():
            raise JobNotFound(f"运行不存在: {run_id}")
        return candidate

    def _run_mtime(self, run_dir: Path, status: dict[str, Any]) -> float:
        """用于排序的最近活动时间（epoch 秒）。"""

        latest = 0.0
        for name in RUN_ARTIFACTS:
            try:
                latest = max(latest, (run_dir / name).stat().st_mtime)
            except OSError:
                continue
        try:
            latest = max(latest, run_dir.stat().st_mtime)
        except OSError:
            pass
        return latest

    def _disk_job_view(self, run_id: str, run_dir: Path) -> dict[str, Any]:
        """从磁盘状态构造任务视图（服务重启后仍可展示）。"""
        status = read_json_tolerant(run_dir / "status.json")
        status = status if isinstance(status, dict) else {}
        return {
            "job_id": run_id,
            "run_id": run_id,
            "status": str(status.get("status") or "unknown"),
            "active": False,
            "pid": status.get("pid"),
            "stage": status.get("stage"),
            "preset": None,
            "started_at": status.get("started_at"),
            "ended_at": None,
            "elapsed_s": status.get("elapsed_s"),
            "returncode": None,
            "error": status.get("error") or None,
            "run_dir": str(run_dir),
            "config_path": str(run_dir / "resolved_config.json"),
            "console_log": str(run_dir / "console.log"),
            "command": [],
            "max_steps": status.get("max_steps"),
            "stop_requested": False,
            "source": "disk",
        }

    def _run_listing(self, run_dir: Path) -> dict[str, Any]:
        """枚举 run 目录并附带 mtime/状态。"""
        status = read_json_tolerant(run_dir / "status.json")
        status = status if isinstance(status, dict) else {}
        resolved = read_json_tolerant(run_dir / "resolved_config.json")
        run_config = read_json_tolerant(run_dir / "run_config.json")
        # 合法但非对象的产物（数组/字符串/数字）不能拖垮整个列表。
        run_config_obj = run_config if isinstance(run_config, dict) else {}
        config = _extract_config(resolved, run_config_obj)
        record = self.job_manager.get_job(run_dir.name)
        display_status = record.status if record is not None else str(status.get("status") or "unknown")
        updated_at = (
            status.get("updated_at")
            or run_config_obj.get("created_at")
            or iso_from_mtime(run_dir / "resolved_config.json")
            or iso_from_mtime(run_dir)
        )
        mtime = self._run_mtime(run_dir, status)
        checkpoint = _pick_checkpoint(run_dir)
        return {
            "run_id": run_dir.name,
            "project_id": self.project_store.project_of(run_dir.name),
            "parent_run_id": config.get("parent_run_id") or None,
            "best_checkpoint": checkpoint.name if checkpoint is not None else None,
            "display_status": display_status,
            "status": status.get("status") or ("running" if record and record.is_active else "unknown"),
            "active": bool(record is not None and record.is_active),
            "stage": status.get("stage") or config.get("stage"),
            "step": status.get("step"),
            "max_steps": status.get("max_steps") or config.get("max_steps"),
            "best_val": status.get("best_val"),
            "pid": status.get("pid") or (record.pid if record else None),
            "started_at": status.get("started_at") or (record.started_at if record else None),
            "updated_at": updated_at,
            "error": status.get("error") or (record.error if record else None),
            "has_events": (run_dir / "events.jsonl").is_file(),
            "has_report": (run_dir / "training_report.json").is_file(),
            "has_best": checkpoint is not None,
            "run_dir": str(run_dir),
            "_mtime": mtime,
        }


# ---------------------------------------------------------------------------
# HTTP 处理
# ---------------------------------------------------------------------------
