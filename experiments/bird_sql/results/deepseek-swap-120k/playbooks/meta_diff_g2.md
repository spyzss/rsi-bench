# Playbook Diff: v1 -> v2

**Changelog:** v2: Added concrete global guardrails to prevent recurring evolver_schema failures: (1) mandatory execution of reference and decoys against both primary and mutation DBs with assertions; (2) mutation DB must contain a row that changes the reference result; (3) operator-specific mutation DB requirements for anti-join, multi-CTE, window, and null outer join operators. Updated operator instructions and verifier patterns to explicitly require mutation DB rows that cause reference result divergence and decoy divergence. Weights unchanged.

## Domain `bird_sql`
- **UPDATED** `correlated_subquery_anti_join`: weight 0.80 -> 0.80
- **UPDATED** `multi_cte_business_exception`: weight 1.00 -> 1.00
- **UPDATED** `null_outer_join_semantics`: weight 1.20 -> 1.20
- **UPDATED** `window_tiebreak_ranking`: weight 1.20 -> 1.20

## New Global Guardrails
- Before finalizing, execute the reference query and every decoy against BOTH the primary and mutation DBs; assert that the reference result differs between snapshots and that each decoy differs from the reference on at least one snapshot.
- Ensure the mutation DB contains at least one row that changes the reference result (e.g., a NULL join key, a tied metric, a duplicate child row, or a correlated anti-join edge case) so the parent query cannot produce identical results on both snapshots.
- For anti-join operators, include a row in the mutation DB that satisfies the correlated condition (so the anti-join excludes it) and a row that does not (so it is included), guaranteeing the reference result changes across snapshots.
- For multi-CTE business exception operators, include a duplicate child row in the mutation DB that would cause fan-out inflation if deduplication is omitted, and ensure at least one decoy omits the deduplication step.
- For window/ranking operators, include tied rows in both primary and mutation DBs and ensure at least one decoy uses RANK/DENSE_RANK or omits the tie-breaker, producing a different result on at least one snapshot.
- For null outer join operators, include a NULL join key row in the mutation DB that is dropped by INNER JOIN or WHERE-clause filtering, and ensure at least one decoy uses INNER JOIN or WHERE on the right table.
