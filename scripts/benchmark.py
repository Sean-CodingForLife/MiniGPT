"""性能基线：把关键路径的耗时量成可比较的数字（不写入任何运行产物）。

覆盖
----
* 数据加载：``PretrainSource`` 读取 + 取一个 batch；
* torch 训练步：前向 + 反向 + 优化器（tiny 4/4/128、block 64、batch 2）；
* pure 前向：同一 tiny 结构的纯 Python 前向；
* 生成：torch / pure 各生成 8 个 token（贪心）；
* HTTP API：``DashboardApp.health()`` / ``list_runs()`` 的纯调用延迟。

输出 ``runs/_perf/baseline-<时间>.json``（下划线前缀不是合法 run id，巡检会跳过）。
用法::

    python scripts/benchmark.py --iterations 3
    python scripts/benchmark.py --quick
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minigpt.data.binary import sha256_file, write_uint16  # noqa: E402
from minigpt.data.sources import PretrainSource  # noqa: E402
from minigpt.pure.gpt import PureGPT, PureGPTConfig  # noqa: E402
from minigpt.tokenization.char import CharTokenizer  # noqa: E402


def _median_ms(samples: list[float]) -> float:
    """毫秒中位数（去掉单次抖动）。"""
    return round(statistics.median(samples) * 1000.0, 2)


def _measure(func, iterations: int) -> dict:
    """跑 ``iterations`` 次并返回 median/min/max（毫秒）。"""
    samples = []
    for _ in range(max(1, iterations)):
        started = time.perf_counter()
        func()
        samples.append(time.perf_counter() - started)
    return {
        "median_ms": _median_ms(samples),
        "min_ms": round(min(samples) * 1000, 2),
        "max_ms": round(max(samples) * 1000, 2),
    }


def _make_data(base: Path, text: str) -> Path:
    """生成一份最小可训练数据（与 prepare.py 的 meta/sha256 契约一致）。"""
    data_dir = base / "bench-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CharTokenizer.build(text)
    tokenizer.save(data_dir)
    splits = {"train": text, "val": text[: max(16, len(text) // 4)], "test": text[: max(16, len(text) // 5)]}
    meta_splits = {}
    for split, content in splits.items():
        ids = tokenizer.encode(content)
        path = data_dir / f"{split}.bin"
        size = write_uint16(path, ids)
        meta_splits[split] = {"tokens": len(ids), "bytes": size, "sha256": sha256_file(path)}
    (data_dir / "meta.json").write_text(
        json.dumps({"vocab_size": tokenizer.vocab_size, "splits": meta_splits}, ensure_ascii=False),
        encoding="utf-8",
    )
    return data_dir


def _prepare_data(base: Path) -> Path:
    """优先用仓库已准备的英文语料；没有就用合成文本生成一份最小数据。"""
    prepared = ROOT / "data" / "shakespeare_en"
    if (prepared / "train.bin").is_file():
        return prepared
    return _make_data(base, "hello world mini gpt benchmark " * 200)


def benchmark(out_dir: Path, iterations: int = 3, quick: bool = False) -> dict:
    """执行基准并返回结果字典。"""
    import torch  # 延迟导入：没有 torch 时由调用方给出明确错误

    from minigpt.models.gpt import GPT, GPTConfig

    data_dir = _prepare_data(out_dir)
    results: dict[str, dict] = {}

    source = PretrainSource(data_dir)
    batch_size = 2 if quick else 4
    results["data_batch"] = _measure(
        lambda: source.train_batch(batch_size=batch_size, block_size=32),
        iterations,
    )

    model_config = GPTConfig(
        block_size=64, vocab_size=source.tokenizer.vocab_size, n_layer=4, n_head=4, n_embd=128, dropout=0.0
    )
    model = GPT(model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "x": torch.tensor(
            [[i % model_config.vocab_size for i in range(model_config.block_size)] for _ in range(2)],
            dtype=torch.long,
        ),
        "y": torch.tensor(
            [[(i + 1) % model_config.vocab_size for i in range(model_config.block_size)] for _ in range(2)],
            dtype=torch.long,
        ),
    }

    def train_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(batch["x"], batch["y"])
        loss.backward()
        optimizer.step()

    results["torch_train_step"] = _measure(train_step, 1 if quick else iterations)

    pure_config = PureGPTConfig(
        block_size=16, vocab_size=source.tokenizer.vocab_size, n_layer=2, n_head=2, n_embd=32
    )
    pure_model = PureGPT(pure_config, seed=0)
    pure_ids = [1, 2, 3, 4]
    results["pure_forward"] = _measure(lambda: pure_model._last_logits(pure_ids), 1 if quick else iterations)
    results["pure_generate_8"] = _measure(
        lambda: pure_model.generate(pure_ids, max_new_tokens=8, temperature=0, top_k=0),
        1,
    )
    results["torch_generate_8"] = _measure(
        lambda: model.generate(pure_ids, max_new_tokens=8, temperature=0, top_k=0, use_cache=True),
        1,
    )

    from minigpt.web.server import DashboardApp

    app = DashboardApp(project_root=ROOT, runs_dir=ROOT / "runs", web_dir=ROOT / "web")
    try:
        results["api_health"] = _measure(lambda: app.health(), iterations * 5)
        results["api_list_runs"] = _measure(lambda: app.list_runs(), iterations)
    finally:
        app.close()

    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "data_dir": str(data_dir),
        "iterations": iterations,
        "quick": quick,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑基准并写入 runs/_perf。"""
    parser = argparse.ArgumentParser(description="Benchmark MiniGPT core paths")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="更小的 batch / 更少迭代")
    parser.add_argument("--out-dir", default=str(ROOT / "runs" / "_perf"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="minigpt-bench-", dir=str(out_dir)) as tmp:
            report = benchmark(Path(tmp), args.iterations, args.quick)
    except ImportError as exc:
        print(f"benchmark requires torch: {exc}", file=sys.stderr)
        return 2
    path = out_dir / time.strftime("baseline-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(path), "results": report["results"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
