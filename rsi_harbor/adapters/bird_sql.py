"""BIRD-SQL style deterministic SQLite analytics adapter with mutation-DB verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..task_format import HarborTaskSpec
from .base import BaseBenchmarkAdapter


_SQL_VERIFIER_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail
LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
WS="${WORKSPACE_DIR:-$PWD}"

python3 - "$WS" "$LOG_DIR" <<'PY'
import json
import sqlite3
import sys
from pathlib import Path

ws = Path(sys.argv[1])
log_dir = Path(sys.argv[2])

def finish(score: float, reason: str) -> None:
    (log_dir / "reward.txt").write_text(f"{score:.1f}\\n", encoding="utf-8")
    (log_dir / "reward.json").write_text(json.dumps({"reward": score}) + "\\n", encoding="utf-8")
    (log_dir / "diagnostics.json").write_text(json.dumps({"reward": score, "reason": reason}) + "\\n", encoding="utf-8")
    sys.exit(0)

sql_path = ws / "answer.sql"
if not sql_path.is_file():
    finish(0.0, "missing answer.sql")

query = sql_path.read_text(encoding="utf-8").strip()
if not query:
    finish(0.0, "empty answer.sql")

# Execute against BOTH primary DB and hidden mutation DB to prevent hardcoded constants.
REFERENCE_SQL = __REFERENCE_SQL__
SCHEMA_AND_PRIMARY = __PRIMARY_BUILDER__
SCHEMA_AND_MUTATION = __MUTATION_BUILDER__

def run_query(setup_sql: str, sql: str):
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup_sql)
        cur = conn.execute(sql)
        rows = cur.fetchall()
        norm = []
        for row in rows:
            norm.append(tuple(round(v, 4) if isinstance(v, float) else v for v in row))
        return norm
    finally:
        conn.close()

for label, setup_sql in (("primary", SCHEMA_AND_PRIMARY), ("mutation", SCHEMA_AND_MUTATION)):
    try:
        expected = run_query(setup_sql, REFERENCE_SQL)
    except Exception as exc:
        print(f"FATAL reference SQL error on {label}: {exc}", file=sys.stderr)
        sys.exit(2)
    try:
        actual = run_query(setup_sql, query)
    except Exception as exc:
        finish(0.0, f"{label} sqlite error: {exc}")
    if actual != expected:
        finish(0.0, f"{label} mismatch: expected={expected!r}, actual={actual!r}")

finish(1.0, "ok")
PY
"""


def _build_sql_task(
    task_id: str,
    seed_id: str,
    capability_tag: str,
    invariants: list[str],
    instruction: str,
    primary_sql: str,
    mutation_sql: str,
    reference_sql: str,
    decoy_sqls: dict[str, str],
) -> HarborTaskSpec:
    setup_script = (
        "import sqlite3\n"
        "from pathlib import Path\n\n"
        f"SCHEMA = {primary_sql!r}\n"
        "def main():\n"
        "    db = Path(__file__).parent / 'database.sqlite'\n"
        "    if db.exists():\n"
        "        db.unlink()\n"
        "    conn = sqlite3.connect(db)\n"
        "    conn.executescript(SCHEMA)\n"
        "    conn.commit()\n"
        "    conn.close()\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    solve_script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cat <<\'SQL\' > "${WORKSPACE_DIR:-$PWD}/answer.sql"\n'
        f"{reference_sql.strip()}\n"
        "SQL\n"
    )
    test_script = (
        _SQL_VERIFIER_TEMPLATE
        .replace("__REFERENCE_SQL__", repr(reference_sql.strip()))
        .replace("__PRIMARY_BUILDER__", repr(primary_sql))
        .replace("__MUTATION_BUILDER__", repr(mutation_sql))
    )
    decoys = {
        name: (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'cat <<\'SQL\' > "${WORKSPACE_DIR:-$PWD}/answer.sql"\n'
            f"{sql.strip()}\n"
            "SQL\n"
        )
        for name, sql in decoy_sqls.items()
    }
    return HarborTaskSpec(
        task_id=task_id,
        seed_id=seed_id,
        domain="bird_sql",
        generation=0,
        arm="seed",
        parent_id=None,
        operator_used="seed",
        capability_tag=capability_tag,
        capability_invariants=invariants,
        instruction=instruction,
        workspace_files={
            "schema.sql": primary_sql.strip() + "\n",
            "init_db.py": setup_script,
        },
        solve_script=solve_script,
        test_script=test_script,
        decoys=decoys,
        verifier_timeout_sec=20.0,
        agent_timeout_sec=90.0,
    )


class BirdSQLAdapter(BaseBenchmarkAdapter):
    """Adapter for deterministic SQLite Text-to-SQL benchmarks (BIRD-SQL / Spider 2.0 style)."""

    domain = "bird_sql"

    def load_external_seeds(
        self, source_path: Path, limit: int | None = None, *,
        databases: Path, scratch: Path, question_ids: tuple[int, ...] = (),
        ordered_ids: tuple[int, ...] = (), rejections: list[dict] | None = None,
    ) -> list[HarborTaskSpec]:
        """Load BIRD annotations and stage task assets under the caller's scratch directory."""
        from .bird_external import load_seeds

        tasks, rejected = load_seeds(source_path, databases, scratch, limit=limit,
                                     question_ids=question_ids, ordered_ids=ordered_ids)
        if rejections is not None:
            rejections.extend(rejected)
        return tasks

    def default_operators(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "null_outer_join_semantics",
                "weight": 1.0,
                "description": "Introduce nullable join keys and LEFT JOIN filter placement traps.",
                "instructions": (
                    "Evolve the schema and question so naive INNER JOIN or WHERE-clause filtering on "
                    "a LEFT JOIN drops valid zero-activity entities; enforce COALESCE and explicit tie-breaking."
                ),
                "verifier_pattern": "Test query against both primary and hidden mutation SQLite DBs with NULL edge rows.",
            },
            {
                "name": "window_tiebreak_ranking",
                "weight": 1.0,
                "description": "Require partitioned window functions with deterministic tie-breaking.",
                "instructions": (
                    "Add per-group ranking or rolling-window attribution where ties occur in the primary metric "
                    "and require secondary deterministic ordering."
                ),
                "verifier_pattern": "Include tied rows in both primary and mutation DBs so naive LIMIT/GROUP BY fails.",
            },
            {
                "name": "multi_cte_business_exception",
                "weight": 1.0,
                "description": "Combine multi-table refunds/adjustments with mutually exclusive business rules.",
                "instructions": (
                    "Add an exception table (e.g., chargebacks, proration credits, excluded test accounts) "
                    "requiring staged CTE deduplication before aggregation to avoid fan-out double counting."
                ),
                "verifier_pattern": "Include duplicate child rows in mutation DB to catch join fan-out inflation.",
            },
        ]

    def default_difficulty_guidance(self) -> str:
        return (
            "Increase relational reasoning depth (join fan-out, NULL semantics, window partitioning, "
            "business-rule precedence) rather than mechanically adding redundant tables or verbose prose. "
            "Always verify SQL on BOTH a primary DB and a hidden mutation DB."
        )

    def build_starter_seeds(self) -> list[HarborTaskSpec]:
        primary_1 = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    gross_cents INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE refunds (
    refund_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    refund_cents INTEGER NOT NULL
);
INSERT INTO customers VALUES
    (1, 'Alice', 'pro'),
    (2, 'Bob', 'pro'),
    (3, 'Cara', 'free'),
    (4, 'Dan', 'pro');
INSERT INTO orders VALUES
    (10, 1, 10000, 'completed'),
    (11, 1, 5000, 'completed'),
    (12, 1, 4000, 'cancelled'),
    (13, 2, 8000, 'completed'),
    (14, 3, 9000, 'completed');
INSERT INTO refunds VALUES
    (100, 10, 2000),
    (101, 10, 1500),
    (102, 13, 1000);
"""
        mutation_1 = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    gross_cents INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE refunds (
    refund_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    refund_cents INTEGER NOT NULL
);
INSERT INTO customers VALUES
    (1, 'Eva', 'pro'),
    (2, 'Finn', 'pro'),
    (3, 'Gina', 'pro');
INSERT INTO orders VALUES
    (20, 1, 6000, 'completed'),
    (21, 1, 3000, 'completed'),
    (22, 2, 7000, 'cancelled');
INSERT INTO refunds VALUES
    (200, 20, 500),
    (201, 20, 500),
    (202, 20, 1000);
"""
        ref_1 = """
WITH order_net AS (
    SELECT
        o.order_id,
        o.customer_id,
        o.gross_cents - COALESCE(SUM(r.refund_cents), 0) AS net_cents
    FROM orders o
    LEFT JOIN refunds r ON r.order_id = o.order_id
    WHERE o.status = 'completed'
    GROUP BY o.order_id, o.customer_id, o.gross_cents
)
SELECT
    c.customer_id,
    c.name,
    COALESCE(SUM(n.net_cents), 0) AS net_revenue_cents
FROM customers c
LEFT JOIN order_net n ON n.customer_id = c.customer_id
WHERE c.tier = 'pro'
GROUP BY c.customer_id, c.name
ORDER BY net_revenue_cents DESC, c.customer_id ASC;
"""
        seed_1 = _build_sql_task(
            task_id="bird_sql_01_g0",
            seed_id="bird_sql_01",
            capability_tag="net_revenue_fanout_attribution",
            invariants=[
                "Avoid join fan-out when an order has multiple partial refunds.",
                "Retain pro-tier customers with zero completed orders via LEFT JOIN and COALESCE.",
                "Exclude cancelled orders while sorting deterministically by net_revenue_cents DESC, customer_id ASC.",
            ],
            instruction=(
                "Inspect `schema.sql` (you may run `python3 init_db.py` to materialize `database.sqlite`).\n"
                "Write a SQLite query to `answer.sql` returning `(customer_id, name, net_revenue_cents)` for every "
                "`pro`-tier customer, where `net_revenue_cents` is the sum of `gross_cents` minus total `refund_cents` "
                "across `completed` orders only (customers with no completed orders must appear with `0`).\n"
                "Order by `net_revenue_cents DESC, customer_id ASC`."
            ),
            primary_sql=primary_1,
            mutation_sql=mutation_1,
            reference_sql=ref_1,
            decoy_sqls={
                "decoy_01_fanout.sh": (
                    "SELECT c.customer_id, c.name, COALESCE(SUM(o.gross_cents - COALESCE(r.refund_cents, 0)), 0) AS net "
                    "FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.status = 'completed' "
                    "LEFT JOIN refunds r ON r.order_id = o.order_id "
                    "WHERE c.tier = 'pro' GROUP BY c.customer_id, c.name ORDER BY net DESC, c.customer_id ASC;"
                ),
                "decoy_02_inner_join.sh": (
                    "WITH order_net AS (SELECT o.order_id, o.customer_id, o.gross_cents - COALESCE(SUM(r.refund_cents), 0) AS net "
                    "FROM orders o LEFT JOIN refunds r ON r.order_id = o.order_id WHERE o.status = 'completed' "
                    "GROUP BY o.order_id, o.customer_id, o.gross_cents) "
                    "SELECT c.customer_id, c.name, SUM(n.net) AS net_revenue_cents "
                    "FROM customers c INNER JOIN order_net n ON n.customer_id = c.customer_id "
                    "WHERE c.tier = 'pro' GROUP BY c.customer_id, c.name ORDER BY net_revenue_cents DESC, c.customer_id ASC;"
                ),
            },
        )

        primary_2 = """
CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    segment TEXT NOT NULL
);
CREATE TABLE subscriptions (
    sub_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    mrr INTEGER NOT NULL,
    effective_day INTEGER NOT NULL,
    status TEXT NOT NULL
);
INSERT INTO accounts VALUES (1, 'ent'), (2, 'ent'), (3, 'smb'), (4, 'ent');
INSERT INTO subscriptions VALUES
    (1, 1, 500, 1, 'active'),
    (2, 1, 800, 10, 'active'),
    (3, 2, 400, 5, 'active'),
    (4, 2, 400, 15, 'cancelled'),
    (5, 3, 200, 3, 'active'),
    (6, 4, 600, 2, 'active'),
    (7, 4, 600, 2, 'cancelled');
"""
        mutation_2 = """
CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    segment TEXT NOT NULL
);
CREATE TABLE subscriptions (
    sub_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    mrr INTEGER NOT NULL,
    effective_day INTEGER NOT NULL,
    status TEXT NOT NULL
);
INSERT INTO accounts VALUES (10, 'ent'), (11, 'ent'), (12, 'ent');
INSERT INTO subscriptions VALUES
    (1, 10, 300, 1, 'active'),
    (2, 10, 900, 8, 'active'),
    (3, 11, 700, 4, 'active'),
    (4, 11, 700, 4, 'cancelled'),
    (5, 12, 1000, 2, 'cancelled'),
    (6, 12, 1200, 9, 'active');
"""
        ref_2 = """
WITH ranked AS (
    SELECT
        s.account_id,
        s.mrr,
        s.status,
        ROW_NUMBER() OVER (
            PARTITION BY s.account_id
            ORDER BY s.effective_day DESC, s.sub_id DESC
        ) AS rn
    FROM subscriptions s
)
SELECT a.account_id, r.mrr
FROM accounts a
INNER JOIN ranked r ON r.account_id = a.account_id AND r.rn = 1
WHERE a.segment = 'ent' AND r.status = 'active'
ORDER BY r.mrr DESC, a.account_id ASC;
"""
        seed_2 = _build_sql_task(
            task_id="bird_sql_02_g0",
            seed_id="bird_sql_02",
            capability_tag="latest_subscription_state_window",
            invariants=[
                "Resolve each account's latest subscription event by (effective_day DESC, sub_id DESC).",
                "Filter to active status AFTER selecting the latest event (so cancelled latest events exclude the account).",
                "Restrict to segment='ent' and order by mrr DESC, account_id ASC.",
            ],
            instruction=(
                "Inspect `schema.sql` (run `python3 init_db.py` if desired to inspect `database.sqlite`).\n"
                "Write a SQLite query to `answer.sql` returning `(account_id, mrr)` for every `'ent'`-segment account "
                "whose **latest** subscription record (ordered by `effective_day DESC, sub_id DESC`) has `status = 'active'`.\n"
                "Order results by `mrr DESC, account_id ASC`."
            ),
            primary_sql=primary_2,
            mutation_sql=mutation_2,
            reference_sql=ref_2,
            decoy_sqls={
                "decoy_01_filter_before_window.sh": (
                    "WITH ranked AS (SELECT s.account_id, s.mrr, "
                    "ROW_NUMBER() OVER (PARTITION BY s.account_id ORDER BY s.effective_day DESC, s.sub_id DESC) AS rn "
                    "FROM subscriptions s WHERE s.status = 'active') "
                    "SELECT a.account_id, r.mrr FROM accounts a INNER JOIN ranked r ON r.account_id = a.account_id AND r.rn = 1 "
                    "WHERE a.segment = 'ent' ORDER BY r.mrr DESC, a.account_id ASC;"
                ),
                "decoy_02_max_mrr.sh": (
                    "SELECT a.account_id, MAX(s.mrr) AS mrr FROM accounts a INNER JOIN subscriptions s ON s.account_id = a.account_id "
                    "WHERE a.segment = 'ent' AND s.status = 'active' GROUP BY a.account_id ORDER BY mrr DESC, a.account_id ASC;"
                ),
            },
        )
        return [seed_1, seed_2]
