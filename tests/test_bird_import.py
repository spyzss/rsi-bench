import json
import sqlite3
from types import SimpleNamespace

import pytest

from rsi_harbor.adapters import bird_grader
from rsi_harbor.cli import _make_mock_agent_runner, main
from rsi_harbor.engine import (
    DeterministicMockEvolver, EngineConfig, LLMEvolver, LadderModel, run_evolution,
)
from rsi_harbor.gate import run_coupled_gate
from rsi_harbor.playbook import HarborPlaybook
from rsi_harbor.runtime import LocalSandboxBackend
from rsi_harbor.task_format import load_task_dir, materialize_task


def test_bird_import_preserves_private_assets_through_the_live_gate(tmp_path, monkeypatch):
    db_dir = tmp_path / "dev_databases" / "shop"
    db_dir.mkdir(parents=True)
    source_db = db_dir / "shop.sqlite"
    with sqlite3.connect(source_db) as db:
        db.execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, price INTEGER NOT NULL)")
        db.executemany("INSERT INTO sales VALUES (?, ?)", [(i, i * 10) for i in range(1, 41)])
    original = source_db.read_bytes()
    source = tmp_path / "mini_dev_sqlite.jsonl"
    source.write_text(json.dumps({
        "question_id": 100, "db_id": "shop", "question": "How many sales cost more than 200?",
        "SQL": "SELECT COUNT(*) FROM sales WHERE price > 200", "difficulty": "simple",
    }) + "\n", encoding="utf-8")
    out = tmp_path / "bird"
    assert main(["import-bird-sql", "--source", str(source), "--databases", str(db_dir.parent),
                 "--out", str(out), "--question-ids", "100"]) == 0
    task = load_task_dir(out / "bird_0100_g0")
    assert (task.workspace_dir / "database.sqlite").read_bytes() == original
    assert sorted(p.name for p in task.workspace_dir.iterdir()) == ["database.sqlite", "schema.sql"]
    assert source_db.read_bytes() == original

    backend = LocalSandboxBackend()
    gate = run_coupled_gate(task.path, backend)
    assert gate.passed, gate.details
    assert gate.trials["decoy:cached_primary.sh"]["reward"] == 0
    assert gate.trials["oracle_1"]["reward"] == 1
    mock_trial = backend.run_trial(task.path, agent="llm", model="mock-strong",
                                   agent_runner=_make_mock_agent_runner(tmp_path))
    assert mock_trial.passed, mock_trial.error_reason

    book = HarborPlaybook.load(out / "playbook_g0.json")
    operator = book.domains["bird_sql"].operators[0]
    child = DeterministicMockEvolver().evolve(task, operator, book, 1, "rsi", 0)
    child_path = materialize_task(child, tmp_path / "evolved")
    assert (child_path / "tests/fixtures/mutation-1.sqlite").read_bytes() == (
        task.path / "tests/fixtures/mutation-1.sqlite"
    ).read_bytes()
    evolved_gate = run_coupled_gate(child_path, backend, parent_task_dir=task.path)
    assert evolved_gate.passed, evolved_gate.details
    assert evolved_gate.checks["parent_reject"] is True

    proposal = {
        "question": "What is the total price of sales strictly above 200 and below 350?",
        "reference_sql": "SELECT SUM(price) FROM sale_candidates WHERE price < 350",
        "check_sql": "SELECT SUM(CASE WHEN price > 200 AND price < 350 THEN price ELSE 0 END) FROM sales",
        "wrong_queries": ["SELECT SUM(price) FROM sale_candidates",
                          "SELECT SUM(price) FROM sale_archive"],
        "views": {"sale_candidates": "SELECT * FROM sales WHERE price > 200"},
        "distractor_tables": {"sale_archive": "SELECT * FROM sales WHERE price < 350"},
        "ordered": False,
    }
    client = SimpleNamespace(complete=lambda *args, **kwargs: SimpleNamespace(content=json.dumps(proposal)))
    real = LLMEvolver(client, "test")
    query = bird_grader.query

    def interrupt_distractor(path, sql, **options):
        if sql == proposal["distractor_tables"]["sale_archive"]:
            raise sqlite3.OperationalError("interrupted")
        return query(path, sql, **options)

    with monkeypatch.context() as patch:
        patch.setattr(bird_grader, "query", interrupt_distractor)
        with pytest.raises(ValueError, match="new relation sale_archive.*interrupted"):
            real.evolve(task, operator, book, 1, "rsi", 1)
    structural = real.evolve(task, operator, book, 1, "rsi", 1)
    structural_path = materialize_task(structural, tmp_path / "evolved")
    schema = (structural_path / "environment/workspace/schema.sql").read_text()
    assert 'CREATE VIEW "sale_candidates"' in schema
    assert 'CREATE TABLE sale_archive' in schema
    gated = run_coupled_gate(structural_path, backend, parent_task_dir=task.path)
    assert gated.passed, gated.details
    assert gated.checks["parent_reject"] is True

    run = tmp_path / "comparison"
    ladder = [LadderModel("weak", "weak", "oracle"), LadderModel("strong", "strong", "oracle")]
    options = {"arm": "rsi", "candidates_per_seed": 1, "adaptive_candidates": False}
    run_evolution(out, run, backend, DeterministicMockEvolver(), ladder,
                  EngineConfig(generations=1, **options))
    g1 = (run / "g1_eval.json").read_bytes()
    summary = run_evolution(out, run, backend, DeterministicMockEvolver(), ladder,
                            EngineConfig(generations=2, resume=True, **options))
    assert (run / "g1_eval.json").read_bytes() == g1
    assert list(summary["by_generation"]) == ["g0", "g1", "g2"]
    assert len((run / "telemetry.jsonl").read_text().splitlines()) == 2


def test_bird_grader_preserves_multiplicity_and_allows_requested_order():
    answer = (1, [(0,), (1,), (1,)])
    shuffled = (1, [(1,), (1,), (0,)])
    assert bird_grader.equal(answer, shuffled, False)
    assert not bird_grader.equal(answer, shuffled, True)
    assert not bird_grader.equal(answer, (1, [(0,), (1,)]), False)
