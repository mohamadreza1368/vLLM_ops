#!/usr/bin/env python3
"""
Convertor vLLM - Database Disaster Recovery & Data Restoration Utility

Usage:
    # Auto-discover and restore data from newest backup/corrupted database:
    python recover_db.py --auto

    # Explicitly recover and restore from a specific corrupted file:
    python recover_db.py --source data/app.db.corrupted.20261006_120000 --target data/app.db

    # List all found legacy backups:
    python recover_db.py --list
"""

import argparse
import os
import sys

from app.config import settings
from app.db.recovery import (
    auto_restore_legacy_data,
    find_existing_backups,
    restore_data_from_file,
)


def main():
    parser = argparse.ArgumentParser(description="Convertor vLLM Database Recovery Utility")
    parser.add_argument("--auto", action="store_true", help="Auto-detect backups and restore into active DB if empty")
    parser.add_argument("--force", action="store_true", help="Force restore even if active DB already contains keys")
    parser.add_argument("--list", action="store_true", help="List all detected database backup and corrupted files")
    parser.add_argument("--source", type=str, help="Path to source backup/corrupted SQLite database file")
    parser.add_argument("--target", type=str, default=settings.database_path, help="Path to target healthy SQLite database")

    args = parser.parse_args()

    if args.list:
        backups = find_existing_backups()
        if not backups:
            print("No backup or corrupted database files found in data directory.")
        else:
            print(f"Found {len(backups)} database backup file(s):")
            for b in backups:
                sz = os.path.getsize(b)
                mtime = os.path.getmtime(b)
                print(f"  - {b} ({sz:,} bytes)")
        return

    if args.source:
        if not os.path.exists(args.source):
            print(f"Error: Source file '{args.source}' does not exist.")
            sys.exit(1)
        print(f"Restoring data from '{args.source}' into '{args.target}'...")
        res = restore_data_from_file(args.source, args.target)
        print("Restoration Results:")
        for table, count in res.items():
            print(f"  - {table}: {count} records")
        return

    # Default to auto
    print(f"Scanning for backups to restore into '{args.target}'...")
    if args.force:
        backups = find_existing_backups()
        if not backups:
            print("No backups found.")
            return
        newest = backups[0]
        print(f"Force restoring from newest backup: '{newest}'...")
        res = restore_data_from_file(newest, args.target)
        for table, count in res.items():
            print(f"  - {table}: {count} records")
    else:
        success = auto_restore_legacy_data(args.target)
        if not success:
            print("Notice: No restoration was performed (database already populated or no valid backups found). Use --force to override.")


if __name__ == "__main__":
    main()
