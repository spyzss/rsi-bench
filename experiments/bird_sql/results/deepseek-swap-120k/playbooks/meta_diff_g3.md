# Playbook Diff: v2 -> v3

**Changelog:** v3: Addressed recurring evolver_schema failures in Generation 3: (1) added global guardrails requiring every decoy to differ from the reference on at least one snapshot and the mutation DB to change the reference result; (2) added a guardrail that hidden fixtures must distinguish a cached public answer; (3) added a guardrail requiring explicit documentation of the intended mutation row and divergent decoy per operator; (4) updated all operator instructions and verifier patterns to require execution of reference and decoys against both DBs with assertions that no decoy matches the reference on every snapshot. Weights unchanged.

## Domain `bird_sql`
- **UPDATED** `correlated_subquery_anti_join`: weight 0.80 -> 0.80
- **UPDATED** `multi_cte_business_exception`: weight 1.00 -> 1.00
- **UPDATED** `null_outer_join_semantics`: weight 1.20 -> 1.20
- **UPDATED** `window_tiebreak_ranking`: weight 1.20 -> 1.20

## New Global Guardrails
- Every decoy query MUST be executed against both primary and mutation DBs and MUST produce a result different from the reference on at least one snapshot; if a decoy matches the reference on all snapshots, rewrite or replace it before finalizing.
- The mutation DB MUST contain at least one row that changes the reference query result compared to the primary DB; if the reference result is identical on both snapshots, add a targeted mutation row (e.g., NULL key, tied metric, duplicate child, correlated edge case) and re-verify.
- The hidden fixtures MUST distinguish a cached public answer: at least one decoy must produce a different result from the reference on the mutation DB, and the reference result must differ between primary and mutation DBs.
- For each operator, explicitly document in the task instruction which mutation DB row is intended to change the reference result and which decoy is intended to diverge on that row; verify both conditions by execution before finalizing.
