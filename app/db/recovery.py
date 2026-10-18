import glob
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import settings


TABLE_COLUMNS = {
    "api_keys": [
        "id", "user_name", "key_prefix", "key_hash", "is_active", "rpm_limit",
        "expires_at", "total_tokens_limit", "tokens_used", "daily_tokens_limit",
        "daily_tokens_used", "daily_reset_date", "priority", "log_requests",
        "enable_prompt_cache", "enable_semantic_cache",
        "created_at", "last_used_at"
    ],
    "models": ["id", "name", "is_enabled", "created_at", "updated_at"],
    "api_key_models": ["api_key_id", "model_id", "created_at"],
    "request_logs": [
        "id", "api_key_id", "endpoint", "model", "prompt", "completion",
        "total_tokens", "prompt_tokens", "completion_tokens", "cached",
        "cached_tokens", "created_at"
    ],
    "api_key_model_aliases": [
        "id", "api_key_id", "alias_name", "target_model", "created_at", "updated_at"
    ],
}


def find_existing_backups(data_dir: Optional[str] = None, exclude_path: Optional[str] = None) -> List[str]:
    """Find all potential backup/corrupted database files in data directory, sorted newest first."""
    dir_path = data_dir or str(Path(settings.database_path).parent)
    if not os.path.exists(dir_path):
        return []

    norm_exclude = os.path.abspath(exclude_path) if exclude_path else None

    patterns = [
        os.path.join(dir_path, "Data.db.corrupted.*"),
        os.path.join(dir_path, "data.db.corrupted.*"),
        os.path.join(dir_path, "app.db.corrupted.*"),
        os.path.join(dir_path, "*.corrupted.*"),
        os.path.join(dir_path, "Data.db.bak*"),
        os.path.join(dir_path, "data.db.bak*"),
        os.path.join(dir_path, "app.db.bak*"),
        os.path.join(dir_path, "*.bak"),
        os.path.join(dir_path, "Data.db.old*"),
        os.path.join(dir_path, "data.db.old*"),
        os.path.join(dir_path, "app.db.old*"),
    ]

    found: List[str] = []
    for pat in patterns:
        for file_path in glob.glob(pat):
            if file_path.endswith(("-wal", "-shm", "-journal", ".temp_repaired")):
                continue
            if norm_exclude and os.path.abspath(file_path) == norm_exclude:
                continue
            if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
                if file_path not in found:
                    found.append(file_path)

    # Sort by modification time, newest first
    found.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return found


def repair_database_file(source_path: str, output_path: str) -> bool:
    """
    Attempt to repair a malformed SQLite database file into a healthy target file.
    Uses sqlite3 CLI (.recover or .dump) if available, or direct Python table extraction.
    """
    if not os.path.exists(source_path):
        return False

    sqlite3_bin = shutil.which("sqlite3")
    if sqlite3_bin:
        # Try Strategy 1: sqlite3 .recover
        try:
            cmd = f'"{sqlite3_bin}" "{source_path}" ".recover"'
            p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            stdout, stderr = p.communicate(timeout=60)
            if p.returncode == 0 and stdout and "INSERT INTO" in stdout:
                if os.path.exists(output_path):
                    os.remove(output_path)
                target_conn = sqlite3.connect(output_path)
                target_conn.executescript(stdout)
                target_conn.commit()
                target_conn.close()
                print(f"[Convertot Recovery] Successfully repaired '{source_path}' using sqlite3 .recover.")
                return True
        except Exception as e:
            print(f"[Convertot Recovery] Note: sqlite3 .recover attempt failed: {e}")

        # Try Strategy 2: sqlite3 .dump
        try:
            cmd = f'"{sqlite3_bin}" "{source_path}" ".dump"'
            p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            stdout, stderr = p.communicate(timeout=60)
            if p.returncode == 0 and stdout and "INSERT INTO" in stdout:
                if os.path.exists(output_path):
                    os.remove(output_path)
                target_conn = sqlite3.connect(output_path)
                target_conn.executescript(stdout)
                target_conn.commit()
                target_conn.close()
                print(f"[Convertot Recovery] Successfully repaired '{source_path}' using sqlite3 .dump.")
                return True
        except Exception as e:
            print(f"[Convertot Recovery] Note: sqlite3 .dump attempt failed: {e}")

    return False


def restore_data_from_file(source_path: str, target_db_path: str) -> Dict[str, int]:
    """
    Safely extract and restore records from source database file into target_db_path.
    Uses row-level reading in read-only immutable mode so even partially damaged
    databases yield all their healthy records without crashing.
    """
    restored: Dict[str, int] = {k: 0 for k in TABLE_COLUMNS}
    if not os.path.exists(source_path):
        return restored

    # Ensure target DB has initialized tables
    from .migrations import _run_migrations
    _run_migrations(target_db_path)

    # First attempt: If the file itself is malformed, try to repair it to a temporary file first
    temp_repaired = f"{source_path}.temp_repaired"
    use_source = source_path
    if repair_database_file(source_path, temp_repaired):
        use_source = temp_repaired

    src_conn = None
    try:
        # Open in read-only immutable mode
        src_conn = sqlite3.connect(f"file:{os.path.abspath(use_source)}?mode=ro&immutable=1", uri=True, timeout=10.0)
        src_conn.row_factory = sqlite3.Row

        target_conn = sqlite3.connect(target_db_path, timeout=30.0)
        target_conn.row_factory = sqlite3.Row
        target_conn.execute("PRAGMA foreign_keys=OFF;")  # Disable during bulk restore

        for table, cols in TABLE_COLUMNS.items():
            # Check if table exists in source
            try:
                src_cols_info = src_conn.execute(f"PRAGMA table_info({table})").fetchall()
                if not src_cols_info:
                    continue
                available_cols = [c["name"] for c in src_cols_info if c["name"] in cols]
                if not available_cols:
                    continue
            except Exception:
                continue

            # Read rows chunk by chunk to bypass any local corrupted page
            col_list_str = ", ".join(f'"{c}"' for c in available_cols)
            placeholders = ", ".join(["?"] * len(available_cols))
            insert_sql = f'INSERT OR IGNORE INTO "{table}" ({col_list_str}) VALUES ({placeholders})'

            offset = 0
            chunk_size = 500
            while True:
                try:
                    query = f'SELECT {col_list_str} FROM "{table}" LIMIT {chunk_size} OFFSET {offset}'
                    rows = src_conn.execute(query).fetchall()
                    if not rows:
                        break
                    for row in rows:
                        target_conn.execute(insert_sql, tuple(row[c] for c in available_cols))
                    restored[table] += len(rows)
                    offset += len(rows)
                    if len(rows) < chunk_size:
                        break
                except Exception as table_err:
                    print(f"[Convertot Recovery] Note: reading {table} encountered: {table_err}")
                    # Skip problematic chunk
                    offset += chunk_size
                    if offset > 100000:
                        break

        target_conn.commit()
        target_conn.execute("PRAGMA foreign_keys=ON;")
        target_conn.close()

    except Exception as e:
        print(f"[Convertot Recovery] Error restoring data from '{source_path}': {e}")
    finally:
        if src_conn is not None:
            try:
                src_conn.close()
            except Exception:
                pass
        if os.path.exists(temp_repaired):
            try:
                os.remove(temp_repaired)
            except Exception:
                pass

    return restored


def auto_restore_legacy_data(target_db_path: Optional[str] = None) -> bool:
    """
    Check if the active database has 0 API keys. If so, search for any corrupted/backup
    database files in data/ and automatically restore the user's legacy data.
    """
    db_path = target_db_path or settings.database_path
    if not os.path.exists(db_path):
        return False

    # Check current number of API keys
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        count = conn.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0]
        conn.close()
    except Exception:
        count = 0

    if count > 0:
        # Active database already has data, no restore needed
        return False

    backups = find_existing_backups(str(Path(db_path).parent), exclude_path=db_path)
    if not backups:
        return False

    print(f"[Convertot Recovery] Active database is empty. Found {len(backups)} legacy backup(s). Initiating auto-recovery...")

    for backup_file in backups:
        print(f"[Convertot Recovery] Attempting to recover data from '{backup_file}'...")
        results = restore_data_from_file(backup_file, db_path)
        total_restored = sum(results.values())
        if total_restored > 0:
            print(
                f"[Convertot Recovery] SUCCESS: Restored from '{backup_file}':\n"
                f"  - API Keys: {results.get('api_keys', 0)}\n"
                f"  - Models: {results.get('models', 0)}\n"
                f"  - Model Permissions: {results.get('api_key_models', 0)}\n"
                f"  - Aliases: {results.get('api_key_model_aliases', 0)}\n"
                f"  - Request Logs: {results.get('request_logs', 0)}"
            )
            return True

    return False
