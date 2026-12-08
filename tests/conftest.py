import sys
from pathlib import Path

# `drake_warp` is installed; the test-local `fixtures` and `unittest_utils`
# modules need the tests directory on `sys.path` for any pytest cwd.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
