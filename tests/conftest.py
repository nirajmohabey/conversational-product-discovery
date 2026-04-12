"""
Pytest loads this file before test modules. Point the app at a temporary SQLite
file before any backend module builds the SQLAlchemy engine.
"""
import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp()) / "pytest_conversational_discovery.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp.as_posix()}"

from backend.config import get_settings

get_settings.cache_clear()
