"""Convert BIRD Mini-Dev SQLite annotations and databases into Harbor seeds."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shlex
import sqlite3

from ..task_format import HarborTaskSpec
from . import bird_grader


MUTATION_SEEDS = (5, 17, 29)
TEST_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
TEST_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
python3 -B "$TEST_DIR/bird_grader.py" "${WORKSPACE_DIR:-/workspace}/answer.sql" \
    "$TEST_DIR/fixtures" "$LOG_DIR/reward.txt"
"""


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def database_path(directory, name):
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError(f"invalid BIRD database identifier: {name!r}")
    for base in (directory / name, directory):
        for ext in (".sqlite", ".db"):
            candidate = base / (name + ext)
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"SQLite file for {name} under {directory}")


def annotations(path):
    with path.open(encoding="utf-8-sig") as handle:
        rows = json.load(handle) if path.suffix.lower() == ".json" else [
            json.loads(line) for line in handle if line.strip()
        ]
    ids = set()
    for row in rows:
        qid = row["question_id"]
        if type(qid) is not int or qid < 0 or qid in ids:
            raise ValueError(f"invalid or duplicate BIRD question ID: {qid!r}")
        ids.add(qid)
        if not all(isinstance(row[field], str) and row[field].strip()
                   for field in ("db_id", "question", "SQL")):
            raise ValueError(f"question {qid}: invalid BIRD fields")
    return rows


def mutate(source, target, seed):
    """Drop a seeded subset of leaf rows without adding declared FK violations."""
    with closing(readonly(source)) as original, closing(sqlite3.connect(":memory:")) as variant:
        original.backup(variant)
        baseline = set(variant.execute("PRAGMA foreign_key_check"))
        tables = [name for name, ddl in variant.execute(
            "SELECT name, sql FROM sqlite_schema WHERE type='table' ORDER BY name"
        ) if not name.startswith("sqlite_") and not ddl.upper().startswith("CREATE VIRTUAL")]
        referenced = {fk[2].casefold() for name in tables
                      for fk in variant.execute(f"PRAGMA foreign_key_list({quote(name)})")}
        triggers = {name.casefold() for name, in variant.execute(
            "SELECT tbl_name FROM sqlite_schema WHERE type='trigger'"
        )}
        variant.execute("PRAGMA foreign_keys = ON")
        tables_without_rowid = {name for _, name, kind, _, without_rowid, _ in variant.execute(
            "PRAGMA table_list"
        ) if without_rowid or kind == "shadow"}
        removed = 0
        for table in tables:
            if table.casefold() in referenced | triggers or table in tables_without_rowid:
                continue
            columns = {row[1].casefold()
                       for row in variant.execute(f"PRAGMA table_xinfo({quote(table)})")}
            if "rowid" in columns:
                continue

            def selected(rowid):
                digest = hashlib.blake2b(f"{seed}:{table}:{rowid}".encode(), digest_size=8).digest()
                return int.from_bytes(digest, "big") % 5 == 0

            variant.create_function("bird_drop", 1, selected, deterministic=True)
            removed += variant.execute(f"DELETE FROM {quote(table)} WHERE bird_drop(rowid)").rowcount
        if set(variant.execute("PRAGMA foreign_key_check")) - baseline:
            raise ValueError("mutation introduced foreign-key violations")
        if removed:
            variant.commit()
            target.write_bytes(variant.serialize())
    return removed > 0


def informative(result):
    return any(any(value is not None for value in row) for row in result[1])


def literal(value):
    if value is None:
        return "NULL"
    if isinstance(value, str):
        return "CAST(X'" + value.encode().hex() + "' AS TEXT)"
    if isinstance(value, bytes):
        return "X'" + value.hex() + "'"
    if value == float("inf"):
        return "1e999"
    if value == -float("inf"):
        return "-1e999"
    return repr(value)


def primary_only(result):
    values = ", ".join("(" + ", ".join(map(literal, row)) + ")" for row in result[1])
    return f"SELECT * FROM (VALUES {values})"


def write_answer(sql):
    return (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f"printf '%s\\n' {shlex.quote(sql.strip())} > \"${{WORKSPACE_DIR:-$PWD}}/answer.sql\"\n"
    )


def build_sqlite_task(*, task_id, seed_id, instruction, snapshots, reference, wrong,
                      ordered, extra=None, generation=0, parent_id=None,
                      operator="seed", arm="seed", capability_tag="relational_sql_execution",
                      invariants=None):
    """Package a visible SQLite snapshot, private verifier data, and SQL scripts."""
    schema_path = snapshots[0]
    with closing(readonly(schema_path)) as db:
        schema = "\n\n".join(ddl + ";" for ddl, in db.execute(
            "SELECT sql FROM sqlite_schema WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        ))
    fixture_names = ["primary.sqlite", *(f"mutation-{i}.sqlite" for i in range(1, len(snapshots)))]
    contract = {"ordered": ordered, "snapshots": fixture_names}
    database_bytes = schema_path.read_bytes()
    return HarborTaskSpec(
        task_id=task_id, seed_id=seed_id, domain="bird_sql", generation=generation, arm=arm,
        parent_id=parent_id, operator_used=operator, capability_tag=capability_tag,
        capability_invariants=invariants or [
            "Return the requested result from the underlying SQLite relations.",
            "The same query must generalize to a second snapshot with the same schema.",
        ],
        instruction=instruction,
        solve_script=write_answer(reference), test_script=TEST_SCRIPT,
        decoys={name: write_answer(sql) for name, sql in wrong.items()},
        workspace_files={"schema.sql": schema + "\n"},
        extra_environment_bytes={"workspace/database.sqlite": database_bytes},
        extra_test_bytes={
            "bird_grader.py": Path(bird_grader.__file__).read_bytes(),
            "fixtures/contract.json": (json.dumps(contract) + "\n").encode(),
            "fixtures/reference.sql": (reference.rstrip() + "\n").encode(),
            "fixtures/primary.sqlite": database_bytes,
            **{f"fixtures/{name}": source.read_bytes()
               for name, source in zip(fixture_names[1:], snapshots[1:], strict=True)},
        },
        verifier_timeout_sec=max(30, 12 * len(snapshots)),
        extra_metadata=extra or {},
    )


def shortcut(original, reference, result, ordered):
    if len(result[1]) > 1:
        return f"SELECT * FROM ({reference.rstrip().rstrip(';')}) LIMIT 1"
    with closing(readonly(original)) as db:
        tables = [name for name, in db.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )]
    if result[0] == 1:
        for name in tables[:8]:
            count = f"SELECT COUNT(*) FROM {quote(name)}"
            if not bird_grader.equal(result, bird_grader.query(original, count), ordered):
                return count
    return "SELECT " + ", ".join(["NULL"] * result[0])


def task_instruction(row, ordered):
    evidence = (row.get("evidence") or "").strip()
    ordering = " Keep the output rows in the requested order." if ordered else ""
    return (
        "Inspect `database.sqlite` and `schema.sql` in the workspace. "
        "Save a single executable SQLite query to `/workspace/answer.sql`. "
        f"The same query will be run against another snapshot of the same schema.{ordering}\n\n"
        + row["question"].strip()
        + (f"\n\nEvidence\n\n{evidence}" if evidence else "")
    )


def load_seeds(source, databases, scratch, *, limit=None, question_ids=(), ordered_ids=()):
    rows = annotations(source)
    wanted = set(question_ids)
    available = {row["question_id"] for row in rows}
    if (wanted | set(ordered_ids)) - available:
        raise ValueError(f"unknown BIRD question IDs: {sorted((wanted | set(ordered_ids)) - available)}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    databases_cache = {}
    specs = []
    rejected = []
    for row in rows:
        qid, db_id = row["question_id"], row["db_id"]
        if wanted and qid not in wanted:
            continue
        gold = row["SQL"].strip()
        ordered = qid in ordered_ids
        try:
            if db_id not in databases_cache:
                original = database_path(databases, db_id)
                variants = []
                for seed in MUTATION_SEEDS:
                    hidden = scratch / f"{db_id}-{seed}.sqlite"
                    if mutate(original, hidden, seed):
                        variants.append((seed, hidden))
                with original.open("rb") as file:
                    source_digest = hashlib.file_digest(file, "sha256").hexdigest()
                databases_cache[db_id] = original, source_digest, variants
            primary, source_digest, variants = databases_cache[db_id]
            result = bird_grader.query(primary, gold)
            if not informative(result):
                raise ValueError("empty or all-NULL primary reference")
            hidden = None
            for seed, proposal in variants:
                contrast = bird_grader.query(proposal, gold)
                if informative(contrast) and not bird_grader.equal(result, contrast, ordered):
                    hidden = proposal
                    break
            if hidden is None:
                raise ValueError("no informative, answer-changing mutation")
            cached = primary_only(result)
            if len(cached.encode()) > bird_grader.MAX_ANSWER_BYTES:
                raise ValueError("primary result too large for a replay decoy")
            if not bird_grader.equal(result, bird_grader.query(primary, cached), ordered):
                raise ValueError("primary replay decoy does not reproduce primary rows")
            wrong = {"cached_primary.sh": cached, "shortcut.sh": shortcut(primary, gold, result, ordered)}
            for sql in wrong.values():
                if bird_grader.compare_suite([primary, hidden], gold, sql, ordered)[0]:
                    raise ValueError("decoy survives verification")
            key = f"bird_{qid:04d}"
            specs.append(build_sqlite_task(
                task_id=f"{key}_g0", seed_id=key, instruction=task_instruction(row, ordered),
                snapshots=[primary, hidden], reference=gold, wrong=wrong, ordered=ordered,
                extra={
                    "source": "BIRD Mini-Dev SQLite", "question_id": qid, "db_id": db_id,
                    "difficulty": row.get("difficulty"), "mutation_seed": seed,
                    "source_db_sha256": source_digest,
                },
            ))
        except (OSError, ValueError, sqlite3.Error, OverflowError) as error:
            rejected.append({"question_id": qid, "reason": str(error)})
        if limit is not None and len(specs) == limit:
            break
    return specs, rejected
