# Playbook Diff: v0 -> v1

**Changelog:** v1: Reweighted null_outer_join_semantics and window_tiebreak_ranking to 1.2 to favor non-saturated variants; added correlated_subquery_anti_join operator; added global guardrails for short lowercase identifiers, non-empty reference results, snapshot-differing reference queries, and decoy validation; updated operator instructions and verifier patterns to address evolver_schema gate failures.

## Domain `bird_sql`
- **ADDED** `correlated_subquery_anti_join` (weight=0.80): Require anti-join semantics via NOT EXISTS or LEFT JOIN ... IS NULL with correlated conditions.
- **UPDATED** `multi_cte_business_exception`: weight 1.00 -> 1.00
- **UPDATED** `null_outer_join_semantics`: weight 1.00 -> 1.20
- **UPDATED** `window_tiebreak_ranking`: weight 1.00 -> 1.20

## New Global Guardrails
- New relations MUST use short lowercase SQL identifiers (e.g., 'exceptions', 'credits') and MUST be referenced in the reference query so the result set is non-empty and within row limits.
- The reference query MUST produce different results across at least two snapshots (primary and mutation DBs) to avoid constant-result failures.
- Every wrong-query decoy MUST produce a result different from the reference on at least one snapshot; verify by executing each decoy against both primary and mutation DBs.
- When adding window functions or ranking, ensure ties exist in the primary metric and that the reference query uses deterministic secondary ordering; decoys must omit or misorder the tie-breaker.
