"""MiniGPT 控制面板后端入口：HTTP 服务工厂与公开 API 再导出。

实现按职责拆分（文件都小于 2000 行）：

* :mod:`minigpt.web.constants` —— 超时/上限/产物清单等常量；
* :mod:`minigpt.web.readers`   —— 运行产物的容错读取与增量缓存；
* :mod:`minigpt.web.app`       —— ``DashboardApp``（业务层，可直接单测）；
* :mod:`minigpt.web.handler`   —— ``DashboardHandler`` 路由与 HTTP 细节；
* 本模块                       —— ``create_server`` 与对外名称汇总。

契约见 ``CONSTRUCTION.md`` §6.3 / §7.4 / §7.6：只用标准库、模块级不导入
torch、只暴露 configs/runs/web/dist 四类目录、默认只监听回环地址。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from minigpt.training.job_manager import iso_now  # noqa: F401 - 公开兼容入口
from minigpt.web.app import DashboardApp
from minigpt.web.constants import DEFAULT_ALLOWED_HOSTS, RUN_ARTIFACTS
from minigpt.web.readers import (
    read_event_window,
    read_json_tolerant,
    read_jsonl_tolerant,
    read_metrics,
    read_text_tail,
)
from minigpt.web.static_files import STATIC_MIME
from minigpt.web.errors import ApiError  # noqa: F401 - 公开兼容入口
from minigpt.web.handler import DashboardHandler, DashboardHTTPServer
from minigpt.web.inference_proc import (  # noqa: F401 - 公开兼容入口
    MAX_INFERENCE_CONCURRENCY,
    STDERR_CAPTURE_BYTES,
)



def _derive_allowed_hosts(host: str, extra: list[str] | None = None) -> tuple[set[str], bool]:
    """按监听地址与显式白名单推导允许的 Host 集合。

    返回 ``(允许的主机名集合, 是否允许任意 IP 字面量)``。通配监听（0.0.0.0/::）
    意味着用户有意让局域网友访问，此时放行 IP 字面量但继续拒绝域名。
    """

    allowed = set(DEFAULT_ALLOWED_HOSTS)
    for item in extra or []:
        name = str(item).strip().lower()
        if name:
            allowed.add(name)
    wildcard = False
    name = str(host or "").strip().lower()
    if name in {"0.0.0.0", "::", ""}:
        wildcard = True
    elif name:
        allowed.add(name)
        if ":" in name:
            allowed.add(f"[{name}]")
    return allowed, wildcard


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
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
    allow_hosts: list[str] | None = None,
) -> DashboardHTTPServer:
    """创建（但不启动）HTTP 服务；``port=0`` 时由系统分配端口。"""

    app = DashboardApp(
        project_root=project_root,
        runs_dir=runs_dir,
        web_dir=web_dir,
        configs_dir=configs_dir,
        projects_dir=projects_dir,
        data_dir=data_dir,
        dist_dir=dist_dir,
        max_jobs=max_jobs,
        command_builder=command_builder,
        stop_timeout=stop_timeout,
        python_executable=python_executable,
        verbose=verbose,
    )
    app.allowed_hosts, app.allow_any_ip_literal = _derive_allowed_hosts(host, allow_hosts)
    try:
        server = DashboardHTTPServer((host, int(port)), app)
    except Exception:
        app.close()
        raise
    return server


__all__ = [
    "ApiError",
    "DashboardApp",
    "DashboardHandler",
    "DashboardHTTPServer",
    "_derive_allowed_hosts",
    "create_server",
    "iso_now",
    "read_event_window",
    "read_json_tolerant",
    "read_jsonl_tolerant",
    "read_metrics",
    "read_text_tail",
    "STATIC_MIME",
    "RUN_ARTIFACTS",
    "MAX_INFERENCE_CONCURRENCY",
    "STDERR_CAPTURE_BYTES",
]
