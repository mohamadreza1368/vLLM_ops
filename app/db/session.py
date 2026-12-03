import datetime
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


def is_corruption_error(exc: Exception) -> bool:
    """Determine whether an exception indicates database corruption or malformed disk image."""
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in (
            "malformed",
            "not a database",
            "corrupt",
            "disk image is malformed",
            "file is encrypted or is not a database",
        )
    )


def recover_corrupted_database(target_path: str, exc: Exception) -> None:
    """
    Safely backup corrupted SQLite database files (.db, -wal, -shm) with a timestamp,
    and log clear diagnostics so that the application self-heals and starts reliably.
    """
    if target_path == ":memory:" or not os.path.exists(target_path):
        return

    timestamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{target_path}.corrupted.{timestamp}"

    print(
        f"[Convertor vLLM] CRITICAL: SQLite database corruption detected at '{target_path}': {exc}\n"
        f"[Convertor vLLM] Preserving corrupted database file as '{backup_path}'..."
    )

    try:
        os.rename(target_path, backup_path)
        print(f"[Convertor vLLM] Successfully moved corrupted database to '{backup_path}'.")
    except Exception as move_err:
        print(f"[Convertor vLLM] Warning: Could not rename corrupted file: {move_err}")
        try:
            os.remove(target_path)
        except Exception:
            pass

    for suffix in ("-wal", "-shm"):
        companion = f"{target_path}{suffix}"
        if os.path.exists(companion):
            try:
                os.rename(companion, f"{backup_path}{suffix}")
                print(f"[Convertor vLLM] Preserved companion file '{companion}'.")
            except Exception:
                try:
                    os.remove(companion)
                except Exception:
                    pass

    print(f"[Convertor vLLM] Initializing fresh healthy SQLite database at '{target_path}'...")


def open_sqlite_connection(target_path: str) -> sqlite3.Connection:
    """Open SQLite connection and configure WAL mode."""
    conn = sqlite3.connect(
        target_path,
        timeout=30.0,
        detect_types=sqlite3.PARSE_DECLTYPES,
    )
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn
    except Exception:
        conn.close()
        raise


@contextmanager
def get_db_connection(db_path: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager providing high-performance SQLite connection.
    Enables Write-Ahead Logging (WAL) and Row factory with automated self-healing
    recovery if database disk image is malformed or corrupted.
    """
    target_path = db_path or settings.database_path
    ensure_db_dir_exists(target_path)

    conn = None
    try:
        conn = open_sqlite_connection(target_path)
    except sqlite3.DatabaseError as exc:
        if is_corruption_error(exc):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            recover_corrupted_database(target_path, exc)
            conn = open_sqlite_connection(target_path)
        else:
            raise

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
