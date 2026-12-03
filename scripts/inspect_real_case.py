"""只读回看一个代表点的公开条款、编译证据、封存预测与赛后真值。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

_SCRIPT_REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = _SCRIPT_REPO / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.cli import inspect_main  # noqa: E402


def main() -> None:
    inspect_main(root=_SCRIPT_REPO)


if __name__ == "__main__":
    main()
