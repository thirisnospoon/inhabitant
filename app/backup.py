"""Consistent live backup and explicit, non-overwriting restore.

python -m app.backup backup data/life.sqlite3 backups/snapshot.sqlite3
python -m app.backup restore backups/snapshot.sqlite3 restored/life.sqlite3
Stop the application before switching DATA_DIR to a restored database.
"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path


def copy_database(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise ValueError("Source database does not exist")
    if destination.exists():
        raise ValueError("Destination must not exist; choose a new path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_uri = source.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source_uri, uri=True)) as original:
        if original.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Source integrity check failed")
        with closing(sqlite3.connect(destination)) as copied:
            original.backup(copied)
            copied.commit()
            if copied.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup integrity check failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["backup", "restore"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    copy_database(args.source, args.destination)
    print(f"{args.operation}: integrity verified; written {args.destination}")


if __name__ == "__main__":
    main()
