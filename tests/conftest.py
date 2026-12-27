"""Shared test setup: importable src/ and isolated temporary SQLite database."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# Isolate all experiment store writes from the real artifacts/experiments.db.
os.environ.setdefault("MINIGPT_DB_PATH", str(ROOT / "artifacts" / "test_experiments.db"))
