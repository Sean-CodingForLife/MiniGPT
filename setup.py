"""setuptools 构建钩子：把仓库根的运行时资源复制进包内（wheel 自包含）。

为什么需要
----------
``bundle_templates/``（包内 run.py / serve.py）与 ``web/``（看板静态资源）
位于仓库根，不在 ``minigpt`` 包目录下。只声明 ``packages.find`` 时它们不会
进入 wheel，安装后的 ``minigpt-export`` / ``minigpt-dashboard`` 会在运行期
报文件缺失。

做法
----
``build_py`` 结束时把这两棵目录与 ``requirements.txt`` / ``LICENSE`` 复制到
``<build_lib>/minigpt/_data/``，并通过 ``get_outputs()`` 把它们登记为构建
产物，这样 ``install_lib`` / ``bdist_wheel`` 会把它们一起装进 wheel。

运行时查找顺序见 :mod:`minigpt.resources`（源码检出优先，其次 ``_data``）。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent

#: 需要随包分发的根目录资源（源目录名 -> 包内相对路径）。
ASSET_DIRS = ("bundle_templates", "web")
#: 需要随包分发的单文件。
ASSET_FILES = ("requirements.txt", "LICENSE")
#: 打包时忽略的临时文件。
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "*.tmp")


class build_py(_build_py):  # noqa: N801 - setuptools 约定的命令类名
    """在标准构建后追加运行时资源，并把它们报告为构建产物。"""

    def run(self) -> None:
        """执行标准构建，然后复制根目录资源到 ``minigpt/_data``。"""
        super().run()
        self._asset_outputs: list[str] = []
        data_root = Path(self.build_lib) / "minigpt" / "_data"
        for name in ASSET_DIRS:
            source = ROOT / name
            if not source.is_dir():
                continue
            target = data_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target, dirs_exist_ok=True, ignore=IGNORE)
            self._asset_outputs.extend(str(path) for path in target.rglob("*") if path.is_file())
        for name in ASSET_FILES:
            source = ROOT / name
            if not source.is_file():
                continue
            data_root.mkdir(parents=True, exist_ok=True)
            target = data_root / name
            shutil.copy2(source, target)
            self._asset_outputs.append(str(target))

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        """把复制进去的资源一并报告，确保安装阶段会带上它们。"""
        outputs = list(super().get_outputs(include_bytecode))
        return outputs + list(getattr(self, "_asset_outputs", []))


setup(cmdclass={"build_py": build_py})
