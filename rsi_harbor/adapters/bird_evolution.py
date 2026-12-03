"""Apply declarative SQL candidate proposals to imported BIRD task assets."""

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from . import bird_grader
from .bird_external import build_sqlite_task, primary_only, readonly


FIELDS = {"question", "reference_sql", "check_sql", "wrong_queries", "views", "distractor_tables", "ordered"}


def read_contract(parent):
    fixtures = parent.path / "tests" / "fixtures"
    contract = json.loads((fixtures / "contract.json").read_text(encoding="utf-8"))
    return fixtures, contract


def evolution_prompt(parent, operator, playbook, repair_feedback):
    fixtures, _ = read_contract(parent)
    parent_reference = (fixtures / "reference.sql").read_text(encoding="utf-8")
    schema = (parent.workspace_dir / "schema.sql").read_text(encoding="utf-8")
    return (
        "Propose one harder executable SQLite task in this lineage. Keep its domain and central skill. "
        "Change what a correct query must compute by adding interacting relational rules. "
        "Keep explicit ordering and tie rules, source authority, treatment of NULL, and aggregation grain. "
        "The grader runs the same query on the original and an answer-changing hidden mutation of the database. "
        "No output-format twists. Provide an independently written second SELECT that computes exactly the same result. "
        "Provide at least two distinct executable wrong queries obtained by omitting different semantic rules. "
        "The reference and decoys must finish in five seconds per snapshot. The independent check has 30 seconds. "
        "Prefer set-based joins or window functions "
        "over repeated correlated rescans. Use SQLite AS MATERIALIZED for large CTEs reused inside "
        "correlated subqueries. Choose rules whose omission affects the result even without a rare tie. "
        "Keep the existing relations usable so the old query executes but gives a wrong result. "
        "You may add up to three relations in total. Use views for structural changes and "
        "distractor_tables for materialized alternative data sources. Every addition must be a bounded SELECT "
        "or WITH query over the existing schema. Do not reference other new relations. "
        "Clearly identify the authoritative source when alternatives look similar. "
        "Return JSON with exactly these fields: question (string), reference_sql (string), "
        "check_sql (string), wrong_queries (array of strings), views (object mapping view names to SELECTs), "
        "distractor_tables (object mapping table names to SELECTs), ordered (boolean). "
        "Use empty objects where no new relation is needed. No file operations or scripts.\n\n"
        f"Operator: {operator.name}\n{operator.instructions}\nVerifier guidance: {operator.verifier_pattern}\n"
        f"Difficulty guidance: {playbook.domains[parent.domain].difficulty_guidance}\n"
        f"Guardrails: {playbook.global_guardrails}\n"
        f"Parent question:\n{parent.instruction}\nParent reference:\n{parent_reference}\n"
        f"Public schema:\n{schema}\n"
        + (f"Previous gate feedback: {repair_feedback}" if repair_feedback else "")
    )


def require_query(sql):
    if (not isinstance(sql, str) or len(sql.encode()) > bird_grader.MAX_ANSWER_BYTES
            or not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I)):
        raise ValueError("expected a bounded SELECT or WITH query")
    return sql.strip().rstrip(";")



def build_candidate(parent, raw, operator, generation, arm, slot):
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        raise ValueError("SQL proposal has missing or unexpected fields")
    question, ordered, views = raw["question"], raw["ordered"], raw["views"]
    if not isinstance(question, str) or not question.strip() or type(ordered) is not bool:
        raise ValueError("expected a question and explicit row-order setting")
    wrong = raw["wrong_queries"]
    if not isinstance(wrong, list) or not 2 <= len(wrong) <= 4:
        raise ValueError("expected two to four semantic wrong queries")
    ref, second, *decoys = map(require_query, [raw["reference_sql"], raw["check_sql"], *wrong])
    normalized = {" ".join(sql.casefold().split()) for sql in (ref, second, *decoys)}
    if len(normalized) != len(decoys) + 2:
        raise ValueError("oracle, independent check, and wrong queries must be distinct")
    tables = raw["distractor_tables"]
    if not isinstance(views, dict) or not isinstance(tables, dict):
        raise ValueError("views and distractor_tables must map names to queries")
    if len(views) + len(tables) > 3 or views.keys() & tables.keys():
        raise ValueError("add at most three new relations with distinct names")
    for name in views.keys() | tables.keys():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
            raise ValueError("new relations need short lowercase SQL identifiers")
    views = {name: require_query(sql) for name, sql in views.items()}
    tables = {name: require_query(sql) for name, sql in tables.items()}

    fixtures, contract = read_contract(parent)
    old_reference = (fixtures / "reference.sql").read_text(encoding="utf-8")
    with TemporaryDirectory(prefix="sql-child-") as scratch:
        directory = Path(scratch)
        snapshots = []
        results = []
        fired = [False] * len(decoys)
        parent_fired = False
        for filename in contract["snapshots"]:
            source = fixtures / filename
            destination = directory / filename
            for name, query in (*views.items(), *tables.items()):
                candidate_query(source, query, f"new relation {name}")
            with closing(readonly(source)) as db, closing(sqlite3.connect(":memory:")) as target:
                db.backup(target)
                for kind, relations in (("VIEW", views), ("TABLE", tables)):
                    for name, query in relations.items():
                        try:
                            target.execute(f'CREATE {kind} "{name}" AS {query}')
                        except sqlite3.Error as error:
                            raise ValueError(f"new relation {name} on {filename}: {error}") from error
                destination.write_bytes(target.serialize())
            gold = candidate_query(destination, ref, "reference")
            if not gold[1] or not any(value is not None for row in gold[1] for value in row):
                raise ValueError("candidate has an uninformative reference result")
            if not bird_grader.equal(
                gold, candidate_query(destination, second, "independent check", timeout=30), ordered,
            ):
                raise ValueError("the two reference queries disagree")
            for i, decoy in enumerate(decoys):
                fired[i] |= not bird_grader.equal(
                    gold, candidate_query(destination, decoy, f"wrong query {i + 1}"), ordered,
                )
            parent_result = candidate_query(destination, old_reference, "parent reference")
            parent_fired |= not bird_grader.equal(gold, parent_result, ordered)
            snapshots.append(destination)
            results.append(gold)
        if not parent_fired:
            raise ValueError("the parent query gives the same result on every snapshot")
        if not all(fired):
            equivalent = [i + 1 for i, did_fire in enumerate(fired) if not did_fire]
            raise ValueError(f"wrong-query positions {equivalent} give the reference result on every snapshot")
        if all(bird_grader.equal(results[0], result, ordered) for result in results[1:]):
            raise ValueError("hidden fixtures do not distinguish a cached public answer")

        cached = primary_only(results[0])
        if len(cached.encode()) > bird_grader.MAX_ANSWER_BYTES:
            raise ValueError("public answer too large to serialize as a decoy")
        key = f"{parent.seed_id}_{arm}_g{generation}_c{slot}"
        return build_sqlite_task(
            task_id=key, seed_id=parent.seed_id, parent_id=parent.task_id,
            generation=generation, arm=arm, operator=operator.name,
            capability_tag=parent.capability_tag, invariants=parent.capability_invariants,
            snapshots=snapshots, reference=ref, ordered=ordered,
            wrong={**{f"semantic-{i + 1}.sh": sql for i, sql in enumerate(decoys)},
                   "cached_primary.sh": cached},
            instruction=(
                "Inspect `database.sqlite` and `schema.sql`. Write one executable SQLite query to "
                "`/workspace/answer.sql`. The query is graded on more than one snapshot."
                + (" Preserve the result order specified in the question." if ordered else "")
                + "\n\n" + question.strip()
            ),
            extra=dict(parent.rsi_meta.get("extra_metadata", {})),
        )


def candidate_query(snapshot, sql, label, *, timeout=5):
    try:
        return bird_grader.query(snapshot, sql, timeout=timeout)
    except (sqlite3.Error, ValueError) as error:
        raise ValueError(f"{label} on {snapshot.name}: {error}") from error
