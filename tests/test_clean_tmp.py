"""临时目录治理守卫：统一临时根 + 清理脚本的白名单与安全约束。

对应两个约定：

* ``tests/_tmp.py`` 把 ``tempfile`` 默认目录固定到 ``<repo>/.tmp``，
  测试临时产物不再散落到仓库根；
* ``scripts/clean_tmp.py`` 默认 dry-run，只删除白名单目录，
  且任何包含受版本控制文件的候选都必须跳过。
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from tests._tmp import TMP_ROOT, temp_dir

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("clean_tmp", ROOT / "scripts" / "clean_tmp.py")
clean_tmp = importlib.util.module_from_spec(_SPEC)
sys.modules["clean_tmp"] = clean_tmp
_SPEC.loader.exec_module(clean_tmp)


class TempRootTests(unittest.TestCase):
    """验证测试临时目录被固定到仓库 .tmp 下。"""

    def test_temp_dir_lives_under_repo_tmp(self) -> None:
        with temp_dir(prefix="guard-") as tmp:
            path = Path(tmp)
            self.assertEqual(path.parent, TMP_ROOT)
            self.assertTrue(path.name.startswith("guard-"))
            self.assertTrue(path.is_dir())

    def test_tempfile_default_is_redirected(self) -> None:
        self.assertEqual(Path(tempfile.gettempdir()), TMP_ROOT)


class CleanTmpPlanTests(unittest.TestCase):
    """验证候选收集与受控文件保护。"""

    def setUp(self) -> None:
        self._tmp = temp_dir(prefix="clean-plan-")
        self.root = Path(self._tmp.name)
        for name in ("tmp_demo", "minigpt-fake", "torchinductor_demo", "minigpt", "keep"):
            (self.root / name).mkdir()
        (self.root / "__pycache__").mkdir()
        (self.root / "keep" / "__pycache__").mkdir()
        (self.root / "probe123").write_bytes(b"blat")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_collect_matches_whitelist_only(self) -> None:
        names = {path.name for path in clean_tmp.collect_targets(self.root)}
        self.assertIn("tmp_demo", names)
        self.assertIn("minigpt-fake", names)
        self.assertIn("torchinductor_demo", names)
        self.assertIn("__pycache__", names)
        self.assertNotIn("minigpt", names)
        self.assertNotIn("keep", names)

    def test_dry_run_lists_without_deleting(self) -> None:
        code = clean_tmp.main([], root=self.root)
        self.assertEqual(code, 0)
        self.assertTrue((self.root / "tmp_demo").is_dir())
        self.assertTrue((self.root / "__pycache__").is_dir())

    def test_yes_only_targets_whitelist(self) -> None:
        deletable, _ = clean_tmp.plan(self.root, set(), junk_files=False)
        names = {path.name for path in deletable}
        self.assertIn("tmp_demo", names)
        self.assertIn("minigpt-fake", names)
        self.assertIn("torchinductor_demo", names)
        self.assertIn("__pycache__", names)
        self.assertNotIn("minigpt", names)
        self.assertNotIn("keep", names)
        self.assertNotIn("probe123", names)
        # --yes 路径必须能跑通且不把非白名单项纳入删除计划。
        self.assertEqual(clean_tmp.main(["--yes"], root=self.root), 0)

    def test_tracked_content_is_never_deleted(self) -> None:
        target = self.root / "minigpt-tracked"
        target.mkdir()
        (target / "source.py").write_text("x = 1\n", encoding="utf-8")
        deletable, skipped = clean_tmp.plan(
            self.root, {"minigpt-tracked/source.py"}, junk_files=False
        )
        self.assertNotIn(target.resolve(), {path.resolve() for path in deletable})
        self.assertIn("minigpt-tracked", {path.name for path, _ in skipped})

    def test_remove_reports_missing_path_as_failure(self) -> None:
        removed, failures = clean_tmp.remove([self.root / "not-exist"])
        self.assertEqual(removed, [])
        self.assertEqual(len(failures), 1)

    def test_junk_files_require_explicit_flag(self) -> None:
        deletable, _ = clean_tmp.plan(self.root, set(), junk_files=False)
        self.assertNotIn(self.root / "probe123", deletable)
        deletable, _ = clean_tmp.plan(self.root, set(), junk_files=True)
        self.assertIn(self.root / "probe123", deletable)


if __name__ == "__main__":
    unittest.main()
