"""运行产物的容错读取层：坏文件/半写入文件不得让 API 500。

训练进程与看板是解耦的（通过文件系统通信），读的时候文件可能正在被写。
本模块集中处理「容忍不完整 JSON / JSONL / CSV」与增量缓存，供应用层复用。
"""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path
from typing import Any

from minigpt.web.constants import EVENT_TAIL_DEFAULT, EVENT_TAIL_MAX

# ---------------------------------------------------------------------------
# 安全 JSON：把 NaN/Infinity 转成 null，避免浏览器 JSON.parse 失败
# ---------------------------------------------------------------------------
def _sanitize(value: Any) -> Any:
    """递归把非有限浮点数、Path、元组等转换成严格 JSON 可表示的值。"""

    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):  # NaN 或 ±Inf
            return None
    return value


def _pick_checkpoint(run_dir: Path) -> Path | None:
    """统一检查点探测：best.pt → best.mgckpt → last.pt → last.mgckpt。"""

    for name in ("best.pt", "best.mgckpt", "last.pt", "last.mgckpt"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    return None


def _relative_display(base: Path, target: Path) -> str:
    """对外展示的目录路径：根内直接子目录给相对名，其余只保留目录名。

    不做多级相对路径拼接，避免把临时目录/用户目录等中间路径名带出去。
    """

    try:
        resolved = target.resolve()
        root = base.resolve()
    except OSError:
        return target.name or "."
    if resolved == root:
        return "."
    if resolved.parent == root:
        return resolved.name
    return resolved.name or "."


# ---------------------------------------------------------------------------
# 容错读取
# ---------------------------------------------------------------------------
def read_json_tolerant(path: str | Path) -> Any | None:
    """读取 JSON；文件不存在/正在写/损坏时返回 ``None``。"""

    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def read_jsonl_tolerant(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL，跳过空行和坏行，并给每条记录补 ``index``（原始行号）。"""

    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for index, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        record.setdefault("index", index)
        events.append(record)
    return events


def _parse_jsonl_window(
    path: Path, after: int, limit: int
) -> list[dict[str, Any]]:
    """全量解析 JSONL 并取 ``[after, after+limit)`` 行窗口（兜底路径）。"""

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    window = text.splitlines()[after : after + limit]
    events: list[dict[str, Any]] = []
    for offset, line in enumerate(window):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        record.setdefault("index", after + offset)
        events.append(record)
    return events


def read_event_window(
    path: str | Path, after: int = 0, limit: int = EVENT_TAIL_DEFAULT
) -> dict[str, Any]:
    """按**原始行号**增量读取事件，返回 ``events`` 与 ``next_after``。"""

    after = max(0, int(after))
    limit = max(1, min(EVENT_TAIL_MAX, int(limit)))
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"events": [], "next_after": after, "total": after, "after": after}
    lines = text.splitlines()
    total = len(lines)
    window = lines[after : after + limit]
    events: list[dict[str, Any]] = []
    for offset, line in enumerate(window):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        record.setdefault("index", after + offset)
        events.append(record)
    return {
        "events": events,
        "after": after,
        "next_after": after + len(window),
        "total": total,
    }


class JsonlTailCache:
    """按文件偏移增量读取 JSONL 尾部记录（线程安全，进程内每 run 一份游标）。

    训练进程持续追加 ``events.jsonl`` / ``samples.jsonl``，前端每秒轮询；
    全量重读是 O(n)/秒。这里只读上次游标之后的新增字节：

    * 文件变小（截断/轮转）→ 游标重置，从头重读；
    * 半行（无换行结尾）留到下次补齐后再解析，行号按原始行计数；
    * 内存只保留最近 ``keep`` 条记录与总行数，不随文件无限增长。
    """

    def __init__(self, keep: int = 512) -> None:
        """设置每个文件保留的尾部行数上限。"""
        self._keep = max(1, int(keep))
        self._lock = threading.Lock()
        self._cursors: dict[str, dict[str, Any]] = {}

    def invalidate(self, path: str | Path) -> None:
        """丢弃某文件的游标（运行目录删除/重建时调用）。"""

        try:
            key = str(Path(path).resolve())
        except OSError:
            key = str(path)
        with self._lock:
            self._cursors.pop(key, None)

    def tail(self, path: str | Path) -> tuple[list[dict[str, Any]], int]:
        """返回 ``(最近记录副本, 总行数)``；文件缺失时返回 ``([], 0)``。"""

        target = Path(path)
        try:
            key = str(target.resolve())
        except OSError:
            key = str(target)
        with self._lock:
            state = self._cursors.get(key)
            if state is None:
                state = {"offset": 0, "line": 0, "records": [], "total": 0}
                self._cursors[key] = state
            try:
                size = target.stat().st_size
            except OSError:
                # 文件可能被删除/轮转；清空游标，下次出现时从头读。
                state.update(offset=0, line=0, total=0)
                state["records"].clear()
                return [], 0
            if size < state["offset"]:
                state.update(offset=0, line=0, total=0)
                state["records"].clear()
            if size > state["offset"]:
                self._read_new(target, state, size)
            return list(state["records"]), state["total"]

    def window(
        self, path: str | Path, after: int, limit: int
    ) -> tuple[list[dict[str, Any]], int]:
        """按原始行号取 ``[after, after+limit)`` 窗口，返回 ``(记录, 总行数)``。

        请求范围落在缓存之外（如翻页回看）时，回退一次性全量解析，
        保证与旧契约一致；常规尾部轮询走增量缓存。
        """

        records, total = self.tail(path)
        after = max(0, int(after))
        limit = max(1, int(limit))
        if records:
            first = records[0].get("index", 0)
            if after >= first:
                start = after - first
                return records[start : start + limit], total
        # 请求范围在缓存之外（回看旧页）：一次性全量解析兜底。
        return _parse_jsonl_window(Path(path), after, limit), total

    def _read_new(self, target: Path, state: dict[str, Any], size: int) -> None:
        """读取 [offset, size) 的新增字节（调用方持有锁）。"""

        records: list[dict[str, Any]] = state["records"]
        try:
            with target.open("rb") as handle:
                handle.seek(state["offset"])
                data = handle.read(size - state["offset"])
        except OSError:
            return
        end = data.rfind(b"\n")
        if end < 0:
            return  # 还没有完整行，等下次轮询
        complete = data[: end + 1]
        state["offset"] += len(complete)
        line_number = state["line"]
        for raw in complete.decode("utf-8", errors="replace").splitlines():
            index = line_number
            line_number += 1
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            record.setdefault("index", index)
            records.append(record)
        state["line"] = line_number
        state["total"] = line_number
        if len(records) > self._keep:
            del records[: len(records) - self._keep]


def read_text_tail(path: str | Path, line_count: int = 40) -> str:
    """高效读取文本文件末尾若干行（大文件也最多读 512KB）。"""

    try:
        target = Path(path)
        size = target.stat().st_size
        with target.open("rb") as handle:
            if size > 512 * 1024:
                handle.seek(size - 512 * 1024)
            data = handle.read()
        lines = data.decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max(1, int(line_count)) :])
    except OSError:
        return ""


def read_metrics(path: str | Path) -> tuple[list[str], list[dict[str, Any]]]:
    """解析 ``metrics.csv``（表头 + 数字行，容忍空值/坏值）。"""

    target = Path(path)
    if not target.is_file():
        return [], []
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            columns = [str(column).strip() for column in next(reader, [])]
            if not columns:
                return [], []
            rows: list[dict[str, Any]] = []
            for raw in reader:
                if not raw or not any(str(cell).strip() for cell in raw):
                    continue
                row: dict[str, Any] = {}
                for index, column in enumerate(columns):
                    value = raw[index].strip() if index < len(raw) else ""
                    if value == "":
                        row[column] = None
                        continue
                    try:
                        row[column] = int(value)
                        continue
                    except ValueError:
                        pass
                    try:
                        row[column] = float(value)
                    except ValueError:
                        row[column] = value
                rows.append(row)
            return columns, rows
    except (OSError, csv.Error, UnicodeDecodeError):
        return [], []


class MetricsCache:
    """按 (mtime, size) 失效的 metrics.csv 解析缓存（线程安全）。

    训练进程每秒追加 metrics.csv，看板每秒轮询；旧实现每次请求都全量重读
    解析。文件未变化时直接复用上次结果，变化时才重新解析。
    """

    def __init__(self) -> None:
        """初始化以 (路径, mtime, size) 为键的 metrics 缓存。"""
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, int, list[str], list[dict[str, Any]]]] = {}

    def read(self, path: str | Path) -> tuple[list[str], list[dict[str, Any]]]:
        """读取并解析 metrics.csv；文件未变化时直接返回缓存。"""
        target = Path(path)
        key = str(target)
        try:
            stat = target.stat()
            signature = (stat.st_mtime, stat.st_size)
        except OSError:
            with self._lock:
                self._entries.pop(key, None)
            return [], []
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached[0] == signature[0] and cached[1] == signature[1]:
                return cached[2], cached[3]
        columns, rows = read_metrics(target)
        with self._lock:
            self._entries[key] = (signature[0], signature[1], columns, rows)
        return columns, rows

    def invalidate(self, path: str | Path) -> None:
        """使某个 metrics 文件的缓存失效。"""
        with self._lock:
            self._entries.pop(str(Path(path)), None)


def _extract_config(resolved: Any, run_config: Any) -> dict[str, Any]:
    """取出完整训练配置：优先 JobManager 冻结的 ``resolved_config.json``。"""

    if isinstance(resolved, dict) and resolved:
        return resolved
    if isinstance(run_config, dict):
        inner = run_config.get("config")
        if isinstance(inner, dict):
            return inner
        return run_config
    return {}


def _interpolate_report(report: Any) -> dict[str, Any] | None:
    """训练报告可能是 ``None`` 或非对象，统一成 dict | None。"""

    if isinstance(report, dict):
        return report
    return None


# ---------------------------------------------------------------------------
# 应用层：把文件系统与 JobManager 组合成 JSON API
# ---------------------------------------------------------------------------
