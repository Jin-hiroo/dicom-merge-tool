#!/usr/bin/env python3
"""head3Dv1 の起動スクリプト。必ず venv の Python で実行すること: ./.venv/bin/python run.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _check_env():
    missing = []
    for mod in ("vtk", "pydicom", "PyQt5", "scipy"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print("依存パッケージが見つかりません:", ", ".join(missing), file=sys.stderr)
        print("\nvenv の Python で起動してください:\n    ./.venv/bin/python run.py\n"
              "\n未作成の場合:\n    /opt/anaconda3/bin/python3 -m venv .venv\n"
              "    ./.venv/bin/python -m pip install -r requirements.txt", file=sys.stderr)
    return not missing


if __name__ == "__main__":
    if not _check_env():
        sys.exit(1)
    from app.main import main
    sys.exit(main())
