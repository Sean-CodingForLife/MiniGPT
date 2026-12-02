""""Test package."""

import warnings

# NumPy is intentionally not a dependency; PyTorch emits a probe warning.
warnings.filterwarnings("ignore", message="Failed to initialize NumPy.*")

# 导入即把测试临时根固定到 <repo>/.tmp，避免临时产物散落到仓库根。
from . import _tmp  # noqa: E402,F401  （副作用导入：覆盖 TMPDIR/TEMP/TMP）

