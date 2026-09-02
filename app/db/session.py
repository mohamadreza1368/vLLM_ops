import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from ..config import settings


def ensure_db_dir_exists(db_path: str) -> None:
    """Ensure parent directory for SQLite database exists."""
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_db_connection(db_path: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager providing high-performance SQLite connection.
    Enables Write-Ahead Logging (WAL) and Row factory.
    """
    target_path = db_path or settings.database_path
    ensure_db_dir_exists(target_path)

    conn = sqlite3.connect(
        target_path,
        timeout=30.0,
        detect_types=sqlite3.PARSE_DECLTYPES,
    )
    conn.row_factory = sqlite3.Row
    try:
        # Enable WAL mode for high concurrency
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
