"""看板 HTTP 层：固定路由、Host/Origin 校验、静态资源与流式转发。

路由表与 ``CONSTRUCTION.md`` §7.6 / ``MANUAL.md`` 的 API 清单一致；本模块只做
「解析请求 → 调用 :class:`~minigpt.web.app.DashboardApp` → 写响应」，业务规则
全部在应用层。
"""

from __future__ import annotations

import ipaddress
import json
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from minigpt import __version__
from minigpt.training.job_manager import (
    ConfigError,
    JobLimitExceeded,
    JobNotFound,
    JobStartError,
)
from minigpt.web import stages
from minigpt.web.app import DashboardApp
from minigpt.web.constants import (
    DEFAULT_ALLOWED_HOSTS,
    EVENT_TAIL_DEFAULT,
    EVENT_TAIL_MAX,
    INFERENCE_TIMEOUT_S,
    MAX_BODY_BYTES,
    MAX_STREAM_LINE_BYTES,
    SAMPLE_LIMIT_DEFAULT,
    SAMPLE_LIMIT_MAX,
    SOCKET_TIMEOUT_S,
)
from minigpt.web.diagnostics import public_message
from minigpt.web.errors import ApiError
from minigpt.web.inference_proc import _stream_event_type
from minigpt.web.readers import _sanitize
from minigpt.web.static_files import StaticFilesMixin

class DashboardHandler(StaticFilesMixin, BaseHTTPRequestHandler):
    """单文件路由：静态资源 + 固定 API 路径。

    静态资源服务经 StaticFilesMixin 并入（见 static_files.py）。
    """

    server_version = f"MiniGPTDashboard/{__version__}"
    protocol_version = "HTTP/1.1"

    # -- 日志（默认安静，--verbose 时才打印） -------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003 - 框架接口
        """访问日志：统一加前缀输出到标准输出。"""
        app = getattr(self.server, "app", None)
        if app is not None and app.verbose:
            sys.stderr.write(
                f"[dashboard] {self.address_string()} {fmt % args}\n"
            )

    def setup(self) -> None:
        """建立连接时设置 socket 超时。"""
        super().setup()
        self.connection.settimeout(SOCKET_TIMEOUT_S)

    # -- HTTP 方法 ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - 框架接口
        """处理 GET 请求。"""
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        """处理 POST 请求。"""
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        """处理 PUT 请求。"""
        self._dispatch("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        """处理 DELETE 请求。"""
        self._dispatch("DELETE")

    def do_PATCH(self) -> None:  # noqa: N802
        """处理 PATCH 请求。"""
        self._dispatch("PATCH")

    def do_HEAD(self) -> None:  # noqa: N802
        """处理 HEAD 请求。"""
        self._dispatch("HEAD")

    # -- 分发 ---------------------------------------------------------------
    # -- 安全：主机 / 来源校验（防 DNS rebinding 与 CSRF） --------------------
    @staticmethod
    def _host_name(value: str) -> str:
        """从 Host 头中提取主机名（去掉端口）。"""
        value = value.strip().lower()
        if value.startswith("["):  # IPv6 字面量 [::1]:port
            return value.split("]", 1)[0] + "]"
        return value.rsplit(":", 1)[0] if ":" in value else value

    @staticmethod
    def _host_allowed(name: str, allowed: set[str], allow_any_ip: bool) -> bool:
        """判断 Host/Origin 主机名是否被允许。

        ``allow_any_ip`` 只在监听通配地址时开启：IP 字面量放行（域网访问），
        域名一律要求显式白名单——DNS rebinding 依赖的正是域名。
        """
        if name in allowed:
            return True
        if not allow_any_ip:
            return False
        literal = name[1:-1] if name.startswith("[") and name.endswith("]") else name
        try:
            ipaddress.ip_address(literal)
        except ValueError:
            return False
        return True

    def _check_request_origin(self) -> None:
        """校验 Host/Origin/Referer，阻止 DNS rebinding 与跨站请求伪造。"""
        app = getattr(self.server, "app", None)
        allowed = set(getattr(app, "allowed_hosts", DEFAULT_ALLOWED_HOSTS))
        allow_any_ip = bool(getattr(app, "allow_any_ip_literal", False))
        host = self._host_name(self.headers.get("Host", ""))
        if not self._host_allowed(host, allowed, allow_any_ip):
            raise ApiError(403, "Host 不被允许（用 --allow-host 显式加白名单）")
        origin = self.headers.get("Origin")
        if origin:
            parsed = urllib.parse.urlparse(origin)
            if parsed.scheme not in {"http", "https"} or not self._host_allowed(
                self._host_name(parsed.netloc), allowed, allow_any_ip
            ):
                raise ApiError(403, "跨源请求被拒绝")
        referer = self.headers.get("Referer")
        if referer:
            parsed = urllib.parse.urlparse(referer)
            if not self._host_allowed(self._host_name(parsed.netloc), allowed, allow_any_ip):
                raise ApiError(403, "跨源请求被拒绝")

    def _dispatch(self, method: str) -> None:
        """统一分发静态资源与 API 请求，并记录异常。"""
        try:
            self._check_request_origin()
            parsed = urllib.parse.urlparse(self.path)
            raw_path = parsed.path or "/"
            path = urllib.parse.unquote(raw_path)
            if "\x00" in path:
                raise ApiError(400, "非法路径")
            path = path.rstrip("/") or "/"
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            # HEAD 语义等价于 GET，只是不回写 body（_send_json/_send_bytes 已处理）。
            route_method = "GET" if method == "HEAD" else method
            if path == "/" or path == "/index.html":
                if route_method != "GET":
                    raise ApiError(405, "只支持 GET", {"Allow": "GET"})
                self._serve_static("index.html")
                return
            if path == "/favicon.ico":
                if route_method != "GET":
                    raise ApiError(405, "只支持 GET", {"Allow": "GET"})
                self._send_bytes(204, b"", "image/x-icon")
                return
            if path.startswith("/static/"):
                if route_method != "GET":
                    raise ApiError(405, "只支持 GET", {"Allow": "GET"})
                self._serve_static(path[len("/static/") :])
                return
            if path == "/api/v1" or path.startswith("/api/v1/"):
                self._dispatch_api(route_method, path, query)
                return
            raise ApiError(404, f"未知路径: {path}")
        except ApiError as exc:
            self._send_json(
                exc.status, {"error": self._public_error(exc.message)}, headers=exc.headers
            )
        except ConfigError as exc:
            self._send_json(400, {"error": self._public_error(str(exc)), "type": "config_error"})
        except JobNotFound as exc:
            self._send_json(404, {"error": self._public_error(str(exc)), "type": "not_found"})
        except JobLimitExceeded as exc:
            self._send_json(409, {"error": self._public_error(str(exc)), "type": "job_limit"})
        except JobStartError as exc:
            app = getattr(self.server, "app", None)
            if app is not None:
                app.log_diagnostic("job start failed", exc=exc)
            self._send_json(500, {"error": self._public_error(str(exc)), "type": "job_start_error"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # 客户端断开（关闭标签页/刷新），无需回写
        except Exception as exc:  # noqa: BLE001 - 最后一个兜底，避免连接悬挂
            app = getattr(self.server, "app", None)
            if app is not None:
                app.log_diagnostic(f"internal error on {self.command} {self.path}", exc=exc)
                if app.verbose:
                    sys.stderr.write(f"[dashboard] internal error: {type(exc).__name__}: {exc}\n")
            self._send_json(
                500,
                {"error": "服务器内部错误", "type": "internal_error"},
            )

    def _public_error(self, message: str) -> str:
        """对外错误消息统一脱敏（无 app 上下文时按通用根路径处理）。"""

        app = getattr(self.server, "app", None)
        if app is not None:
            return app._public(message)
        return public_message(message)

    def _dispatch_api(self, method: str, path: str, query: dict[str, list[str]]) -> None:
        """按 method + path 路由到具体的 DashboardApp 方法。"""
        app: DashboardApp = self.server.app  # type: ignore[attr-defined]

        if path == "/api/v1/health":
            self._require(method, {"GET"})
            self._send_json(200, app.health())
            return
        if path == "/api/v1/presets":
            self._require(method, {"GET"})
            self._send_json(200, app.presets())
            return
        if path == "/api/v1/system":
            self._require(method, {"GET"})
            self._send_json(200, app.system())
            return
        if path == "/api/v1/configs":
            if method == "GET":
                self._send_json(200, app.list_configs())
                return
            if method == "POST":
                self._send_json(201, app.create_config(self._read_json_body()))
                return
            self._require(method, {"GET", "POST"})
        if path == "/api/v1/configs/validate":
            self._require(method, {"POST"})
            self._send_json(200, app.validate_config(self._read_json_body()))
            return
        if path == "/api/v1/jobs":
            if method == "GET":
                self._send_json(200, app.list_jobs())
                return
            if method == "POST":
                self._send_json(201, app.start_job(self._read_json_body()))
                return
            self._require(method, {"GET", "POST"})
        if path == "/api/v1/inference":
            self._require(method, {"POST"})
            self._send_json(200, app.inference(self._read_json_body()))
            return
        if path == "/api/v1/inference/stream":
            self._require(method, {"POST"})
            self._serve_inference_stream(app, self._read_json_body())
            return
        if path == "/api/v1/inference/compare":
            self._require(method, {"POST"})
            self._send_json(200, app.inference_compare(self._read_json_body()))
            return
        if path == "/api/v1/inference/compare/cancel":
            self._require(method, {"POST"})
            self._send_json(200, app.cancel_inference_compare(self._read_json_body()))
            return
        if path == "/api/v1/compare":
            self._require(method, {"GET"})
            raw_runs = (query.get("runs") or [""])[-1]
            run_ids = [part.strip() for part in raw_runs.split(",") if part.strip()]
            self._send_json(200, app.compare_runs(run_ids))
            return
        if path == "/api/v1/evaluate":
            self._require(method, {"POST"})
            self._send_json(202, app.start_evaluation(self._read_json_body()))
            return
        if path == "/api/v1/evaluate/status":
            self._require(method, {"GET"})
            run_id = (query.get("run_id") or [""])[-1].strip()
            if not run_id:
                raise ApiError(400, "缺少查询参数 run_id")
            self._send_json(200, app.evaluate_status(run_id))
            return
        if path == "/api/v1/datasets":
            self._require(method, {"GET"})
            self._send_json(200, app.datasets())
            return
        if path.startswith("/api/v1/datasets/"):
            name = path[len("/api/v1/datasets/") :]
            if not name or "/" in name:
                raise ApiError(404, "未知数据集路径")
            self._require(method, {"GET"})
            limit = self._query_int(query, "limit", 10, 1, stages.MAX_SAMPLES)
            self._send_json(200, app.dataset(name, limit=limit))
            return
        if path == "/api/v1/evaluations":
            self._require(method, {"GET"})
            self._send_json(200, app.evaluations())
            return
        if path.startswith("/api/v1/evaluations/"):
            rest = path[len("/api/v1/evaluations/") :]
            parts = rest.split("/")
            if not parts[0] or len(parts) > 2:
                raise ApiError(404, "未知评测路径")
            run_id = parts[0]
            eval_name = parts[1] if len(parts) > 1 else (query.get("eval") or [None])[-1]
            self._require(method, {"GET"})
            limit = self._query_int(query, "limit", 50, 1, 500)
            self._send_json(200, app.evaluation(run_id, eval_name=eval_name, limit=limit))
            return
        if path == "/api/v1/exports":
            self._require(method, {"GET"})
            self._send_json(200, app.exports())
            return
        if path.startswith("/api/v1/exports/"):
            name = path[len("/api/v1/exports/") :]
            if not name or "/" in name:
                raise ApiError(404, "未知导出包路径")
            self._require(method, {"GET"})
            self._send_json(200, app.export(name))
            return
        if path == "/api/v1/projects":
            if method == "GET":
                self._send_json(200, app.list_projects())
                return
            if method == "POST":
                self._send_json(201, app.create_project(self._read_json_body()))
                return
            self._require(method, {"GET", "POST"})
        if path.startswith("/api/v1/projects/"):
            rest = path[len("/api/v1/projects/") :]
            parts = rest.split("/")
            if not parts[0] or len(parts) > 2:
                raise ApiError(404, "未知项目路径")
            if len(parts) == 2 and parts[1] == "runs":
                self._require(method, {"POST"})
                self._send_json(200, app.attach_project_run(parts[0], self._read_json_body()))
                return
            if len(parts) == 1:
                self._require(method, {"GET"})
                self._send_json(200, app.project_detail(parts[0]))
                return
            raise ApiError(404, "未知项目路径")
        if path == "/api/v1/runs":
            if method == "GET":
                self._send_json(200, app.list_runs())
                return
            if method == "POST":
                self._send_json(201, app.create_run(self._read_json_body()))
                return
            self._require(method, {"GET", "POST"})
        if path.startswith("/api/v1/configs/"):
            name = path[len("/api/v1/configs/") :]
            if not name or "/" in name:
                raise ApiError(404, "未知配置路径")
            if method == "GET":
                self._send_json(200, app.get_config(name))
                return
            if method == "PUT":
                self._send_json(200, app.save_config(name, self._read_json_body()))
                return
            if method == "DELETE":
                self._send_json(200, app.delete_config(name))
                return
            self._require(method, {"GET", "PUT", "DELETE"})
        if path.startswith("/api/v1/jobs/"):
            rest = path[len("/api/v1/jobs/") :]
            if rest.endswith("/stop") and "/" not in rest[: -len("/stop")]:
                job_id = rest[: -len("/stop")]
                self._require(method, {"POST"})
                self._send_json(200, app.stop_job(job_id))
                return
            if not rest or "/" in rest:
                raise ApiError(404, "未知任务路径")
            self._require(method, {"GET"})
            self._send_json(200, app.get_job(rest))
            return
        if path.startswith("/api/v1/runs/"):
            rest = path[len("/api/v1/runs/") :]
            if "/" not in rest:
                if not rest:
                    raise ApiError(404, "未知运行路径")
                self._require(method, {"DELETE"})
                force = (query.get("force") or ["0"])[-1].lower() in {"1", "true", "yes"}
                self._send_json(200, app.delete_run(rest, force=force))
                return
            run_id, action = rest.rsplit("/", 1)
            if not run_id:
                raise ApiError(404, f"未知运行路径: {path}")
            if action not in {"summary", "events", "metrics", "samples", "console", "start", "resume"}:
                raise ApiError(404, f"未知运行子操作: {action}")
            if action == "start":
                self._require(method, {"POST"})
                self._send_json(200, app.start_run(run_id))
                return
            if action == "resume":
                self._require(method, {"POST"})
                self._send_json(200, app.resume_run(run_id))
                return
            self._require(method, {"GET"})
            if action == "summary":
                self._send_json(200, app.run_summary(run_id))
                return
            if action == "events":
                after = self._query_int(query, "after", 0, minimum=0, maximum=10_000_000)
                limit = self._query_int(
                    query, "limit", EVENT_TAIL_DEFAULT, minimum=1, maximum=EVENT_TAIL_MAX
                )
                self._send_json(200, app.run_events(run_id, after, limit))
                return
            if action == "metrics":
                self._send_json(200, app.run_metrics(run_id))
                return
            if action == "samples":
                limit = self._query_int(
                    query, "limit", SAMPLE_LIMIT_DEFAULT, minimum=1, maximum=SAMPLE_LIMIT_MAX
                )
                self._send_json(200, app.run_samples(run_id, limit))
                return
            if action == "console":
                limit = self._query_int(query, "limit", 80, minimum=1, maximum=2000)
                self._send_json(200, app.run_console(run_id, limit))
                return
            raise ApiError(404, f"未知运行子操作: {action}")
        raise ApiError(404, f"未知 API: {path}")

    # -- 请求 / 响应小工具 --------------------------------------------------
    def _require(self, method: str, allowed: set[str]) -> None:
        """断言请求方法在允许集合内，否则抛 ApiError。"""
        if method not in allowed:
            raise ApiError(
                405,
                f"{method} 不被支持；允许: {', '.join(sorted(allowed))}",
                {"Allow": ", ".join(sorted(allowed))},
            )

    def _query_int(
        self,
        query: dict[str, list[str]],
        key: str,
        default: int,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> int:
        """解析并夹取整数查询参数。"""
        values = query.get(key)
        if not values:
            return default
        raw = values[-1]
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ApiError(400, f"查询参数 {key} 必须是整数") from exc
        if minimum is not None and value < minimum:
            raise ApiError(400, f"查询参数 {key} 不能小于 {minimum}")
        if maximum is not None and value > maximum:
            raise ApiError(400, f"查询参数 {key} 不能大于 {maximum}")
        return value

    def _read_json_body(self) -> dict[str, Any]:
        """读取并解析 JSON 请求体，限制大小并校验类型。"""
        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(415, "请求体 Content-Type 必须是 application/json")
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ApiError(411, "缺少 Content-Length 头")
        try:
            length = int(length_header)
        except (TypeError, ValueError) as exc:
            raise ApiError(400, "Content-Length 非法") from exc
        if length < 0:
            raise ApiError(400, "Content-Length 非法")
        if length > MAX_BODY_BYTES:
            raise ApiError(413, f"请求体过大（>{MAX_BODY_BYTES} 字节）")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ApiError(400, "请求体必须是 UTF-8 编码的 JSON") from exc
        try:
            body = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ApiError(400, f"JSON 解析失败: {exc.msg} (第 {exc.lineno} 行)") from exc
        if not isinstance(body, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        return body

    def _send_json(
        self,
        status: int,
        payload: Any,
        headers: dict[str, str] | None = None,
    ) -> None:
        """发送 JSON 响应。"""
        body = json.dumps(_sanitize(payload), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """发送原始字节响应（静态文件等）。"""
        self.send_response(status)
        if body:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    # -- 流式生成（NDJSON over chunked） ------------------------------------
    def _serve_inference_stream(self, app: DashboardApp, payload: dict[str, Any]) -> None:
        """Forward worker NDJSON lines to the browser as they arrive.

        Uses ``Transfer-Encoding: chunked`` (the handler speaks HTTP/1.1) so the
        browser's ``fetch`` reader sees each token immediately.  Client aborts
        kill the worker; a watchdog kills workers that exceed the timeout.
        """

        request = app.build_inference_request(payload)
        request["stream"] = True
        process = app.start_inference_process(request)
        watchdog = threading.Timer(
            INFERENCE_TIMEOUT_S, app.kill_inference_process, args=(process,)
        )
        watchdog.daemon = True
        watchdog.start()
        started = False
        saw_terminal = False
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            started = True
            if process.stdout is None:
                raise ApiError(500, "推理子进程没有 stdout")
            for line in process.stdout:
                text = line.strip()
                if not text:
                    continue
                if len(text) > MAX_STREAM_LINE_BYTES:
                    self._write_chunk(
                        json.dumps(
                            {"type": "error", "message": "推理事件过大"}
                        ).encode("utf-8")
                        + b"\n"
                    )
                    saw_terminal = True
                    break
                if _stream_event_type(text) in {"done", "error"}:
                    saw_terminal = True
                self._write_chunk(text.encode("utf-8") + b"\n")
            returncode = process.wait(timeout=10)
            if returncode != 0 and not saw_terminal:
                message = app.inference_error_tail(process)
                self._write_chunk(
                    json.dumps(
                        {"type": "error", "message": message}, ensure_ascii=False
                    ).encode("utf-8")
                    + b"\n"
                )
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # 浏览器已断开（关闭标签页/点停止），finally 里会杀掉 worker
        except Exception as exc:  # noqa: BLE001 - 响应头已发出，只能在流里报错
            if not started:
                raise
            try:
                self._write_chunk(
                    json.dumps(
                        {"type": "error", "message": f"{type(exc).__name__}: {exc}"},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    + b"\n"
                )
            except OSError:
                pass
        finally:
            watchdog.cancel()
            app.close_inference_process(process)
            if started:
                try:
                    self._end_chunked()
                except OSError:
                    pass

    def _write_chunk(self, data: bytes) -> None:
        """写一个 chunked 编码分块。"""
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _end_chunked(self) -> None:
        """结束 chunked 响应。"""
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    # 静态资源服务（_serve_static）已拆至 minigpt.web.static_files.StaticFilesMixin，
    # 经类继承并入。


class DashboardHTTPServer(ThreadingHTTPServer):
    """带 ``app`` 引用的线程化 HTTP 服务；关闭时顺带停止训练任务。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: DashboardApp) -> None:
        """绑定地址并保存应用引用。"""
        self.app = app
        super().__init__(address, DashboardHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """浏览器关闭连接是常态（刷新/停止/关页签），不要刷 traceback。"""

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)

    def server_close(self) -> None:
        """关闭监听并通知应用终止子进程。"""
        try:
            if getattr(self, "app", None) is not None:
                self.app.close()
        finally:
            super().server_close()


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------
