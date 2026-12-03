"""Standalone verifier copied into generated Harbor BIRD tasks."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time
from uuid import uuid4


MAX_ANSWER_BYTES = 128 * 1024
MAX_ROWS = 20_000


def query(snapshot, sql, *, timeout=5):
    with closing(sqlite3.connect(snapshot.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        db.execute("PRAGMA temp_store = MEMORY")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE,
                   sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}

        def authorize(action, _first, second, database, _origin):
            denied_function = action == sqlite3.SQLITE_FUNCTION and (
                second or ""
            ).casefold() in {"load_extension", "readfile", "writefile"}
            denied_database = action == sqlite3.SQLITE_READ and database not in ("main", None)
            return (sqlite3.SQLITE_DENY if action not in allowed or denied_function or denied_database
                    else sqlite3.SQLITE_OK)

        db.set_authorizer(authorize)
        deadline = time.monotonic() + timeout
        db.set_progress_handler(lambda: time.monotonic() >= deadline, 5000)
        cursor = db.execute(sql)
        rows = cursor.fetchmany(MAX_ROWS + 1)
        if not cursor.description or len(rows) > MAX_ROWS:
            raise ValueError("query lacks a result set or exceeds the row limit")
        return len(cursor.description), rows


def equal(expected, actual, ordered):
    if expected[0] != actual[0]:
        return False

    def normalize(result):
        return [tuple(round(value, 8) if isinstance(value, float) else value for value in row)
                for row in result[1]]

    left, right = normalize(expected), normalize(actual)
    return left == right if ordered else Counter(left) == Counter(right)


def compare_suite(snapshots, gold, candidate, ordered):
    for snapshot in snapshots:
        expected = query(snapshot, gold)
        try:
            actual = query(snapshot, candidate)
        except (sqlite3.Error, ValueError, OverflowError):
            return False, "answer failed SQLite execution"
        if not equal(expected, actual, ordered):
            return False, "answer differs from reference"
    return True, "ok"


def grade(answer, fixtures):
    if answer.is_symlink() or not answer.is_file() or answer.stat().st_size > MAX_ANSWER_BYTES:
        return False, "answer.sql missing or invalid"
    try:
        candidate = answer.read_text(encoding="utf-8").strip()
    except UnicodeError:
        return False, "answer.sql is not UTF-8"
    if not candidate:
        return False, "answer.sql is empty"
    contract = json.loads((fixtures / "contract.json").read_text(encoding="utf-8"))
    gold = (fixtures / "reference.sql").read_text(encoding="utf-8")
    snapshots = [fixtures / name for name in contract["snapshots"]]
    return compare_suite(snapshots, gold, candidate, contract["ordered"])


def publish(path, content):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    stream = temporary.open("x", encoding="utf-8")
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    answer, fixtures, reward = map(Path, sys.argv[1:])
    passed, reason = grade(answer, fixtures)
    publish(reward.with_name("diagnostics.json"), json.dumps({"reason": reason}) + "\n")
    publish(reward.with_suffix(".json"), json.dumps({"reward": float(passed)}) + "\n")
    publish(reward, f"{float(passed):.1f}\n")
