"""看板后端的共享常量（超时、上限、运行产物清单）。

拆出本模块是为了让 :mod:`minigpt.web.server`（工厂）、:mod:`minigpt.web.app`
（应用层）与 :mod:`minigpt.web.handler`（HTTP 层）共享同一份配置，而不互相导入。
"""

from __future__ import annotations

MAX_BODY_BYTES = 1_000_000
EVENT_TAIL_DEFAULT = 500
EVENT_TAIL_MAX = 5000
SAMPLE_LIMIT_DEFAULT = 20
SAMPLE_LIMIT_MAX = 500
INFERENCE_TIMEOUT_S = 180.0
MAX_INFERENCE_CONCURRENCY = 2
SOCKET_TIMEOUT_S = 120.0
MAX_PROMPT_CHARS = 4000
RUN_STALE_SECONDS = 60.0

#: 默认允许的 Host/Origin 主机名（仅本机回环）。``create_server`` 会按绑定地址
#: 与 ``--allow-host`` 扩展它：绑定到具体网卡地址时允许该地址，绑定到通配
#: 地址（0.0.0.0/::）时额外允许任意 IP 字面量——但始终拒绝任意域名，
#: 以防 DNS rebinding。
DEFAULT_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
MAX_PREFIX_TOKENS = 512
MAX_STREAM_LINE_BYTES = 4_000_000
MAX_COMPARE_RUNS = 8
MAX_INFERENCE_VARIANTS = 4
COMPARE_SERIES_COLUMNS = ("train_loss", "val_loss", "val_ppl")
COMPARE_REPORT_KEYS = (
    "status",
    "steps",
    "best_val_loss",
    "best_step",
    "stopped_early",
    "initial_loss",
    "final_train_loss",
    "elapsed_s",
)

# 所有运行产物文件名（用于 summary 的 files 面板与 mtime 计算）
RUN_ARTIFACTS = (
    "resolved_config.json",
    "run_config.json",
    "environment.json",
    "status.json",
    "events.jsonl",
    "metrics.csv",
    "samples.jsonl",
    "training_report.json",
    "minirun_report.json",
    "console.log",
)
