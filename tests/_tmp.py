"""测试统一临时目录：所有临时产物收敛到 ``<repo>/.tmp``。

背景：本仓库曾被大量 ``tmp*`` / ``minigpt-*`` / ``torchinductor_*`` 目录污染。
根因不是代码随意写，而是 ``tempfile`` 的默认目录取自 ``TMPDIR``；当执行环境
把 ``TMPDIR`` 指向仓库根时，测试里所有裸 ``TemporaryDirectory()`` 都会落到
根目录，一旦清理失败（文件被占用、沙箱拦截删除）就会永久堆积。

约定：

* 测试一律用 :func:`temp_dir` 创建临时目录，显式指定 ``dir=TMP_ROOT``；
* 模块导入时强制覆盖 ``TMPDIR`` / ``TEMP`` / ``TMP`` 与 ``tempfile.tempdir``，
  让被测试代码、子进程以及第三方库里的裸 ``tempfile`` 调用同样落在 ``.tmp``；
* ``.tmp/`` 已在 ``.gitignore`` 中，可随时用 ``python scripts/clean_tmp.py`` 回收。
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)

# 覆盖而非 setdefault：测试结果不应随调用方的 shell 环境漂移。
for _name in ("TMPDIR", "TEMP", "TMP"):
    os.environ[_name] = str(TMP_ROOT)
tempfile.tempdir = str(TMP_ROOT)


class _RobustTemporaryDirectory(tempfile.TemporaryDirectory[str]):
    """Windows 上偶发“文件被扫描/占用”时重试清理，避免测试因清理失败而红。"""

    def cleanup(self) -> None:
        for attempt in range(5):
            try:
                super().cleanup()
                return
            except (PermissionError, OSError):
                if attempt == 4:
                    shutil.rmtree(self.name, ignore_errors=True)
                    return
                time.sleep(0.05 * (attempt + 1))


def temp_dir(
    prefix: str = "minigpt-",
    suffix: str = "",
    ignore_cleanup_errors: bool = True,
) -> tempfile.TemporaryDirectory[str]:
    """在 ``.tmp/`` 下创建可自动清理的临时目录。

    参数:
        prefix: 目录名前缀，保留调用方的可读标识（如 ``"minigpt-b4-"``）。
        suffix: 目录名后缀，通常留空。
        ignore_cleanup_errors: 清理失败时是否忽略。Windows 上仍被占用的句柄、
            安全软件扫描或受限沙箱都可能让 ``rmtree`` 失败；测试不应因此报错，
            残留目录由 ``scripts/clean_tmp.py`` 统一回收。
    返回:
        ``TemporaryDirectory`` 对象，支持 ``with`` 语句，退出时递归删除。
    """

    return _RobustTemporaryDirectory(
        prefix=prefix,
        suffix=suffix,
        dir=str(TMP_ROOT),
        ignore_cleanup_errors=ignore_cleanup_errors,
    )



def make_pretrain_data(base: "Path | str", text: str = "hello world mini gpt " * 40):
    """生成一个最小可训练的预训练数据目录（tokenizer + meta + 三分 + sha256）。

    干净克隆里没有 ``data/shakespeare_en``（下载/预处理产物不入库），
    需要真实数据目录的测试应当自己造一份，而不是依赖本机缓存。
    """
    import json

    from minigpt.data.binary import sha256_file, write_uint16
    from minigpt.tokenization.char import CharTokenizer

    data_dir = Path(base) / "pretrain-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CharTokenizer.build(text)
    tokenizer.save(data_dir)
    splits = {
        "train": text,
        "val": text[: max(16, len(text) // 4)],
        "test": text[: max(16, len(text) // 5)],
    }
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


__all__ = ["ROOT", "TMP_ROOT", "temp_dir", "make_pretrain_data"]
