# Playbook Diff: v0 -> v1

**Changelog:** All 11 Generation 1 candidates passed the coupled gates, and four saturated with full pass rates in both cohorts. Ranking receives the highest weight after three discriminating runs in three attempts. The NULL and business-exception operators each discriminated in two of four runs and now require stronger semantic interactions. Added historical state attribution at a lower exploration weight and made the fixture, isolation, and reward checks explicit.

## Domain `bird_sql`
- **ADDED** `as_of_state_attribution` (weight=0.65): Attribute each event to the applicable historical state before aggregating.
- **UPDATED** `multi_cte_business_exception`: weight 1.00 -> 0.85
- **UPDATED** `null_outer_join_semantics`: weight 1.00 -> 0.95
- **UPDATED** `window_tiebreak_ranking`: weight 1.00 -> 1.60

## New Global Guardrails
- Preserve valid Harbor format with task.toml, instruction.md, environment/, solution/solve.sh, and tests/test.sh. Validate the task layout and run the entrypoints in the declared environment before accepting a candidate.
- solution/solve.sh must use only task-visible inputs and must never read tests/ or hidden verifier data or write reward.txt directly.
- tests/test.sh must create ${VERIFIER_LOG_DIR:-/logs/verifier}, overwrite any stale reward.txt with 0.0 before running checks, and write 1.0 only after every required check passes. Write a single scalar followed by a newline and send diagnostics to a separate stream or file.
- Run the oracle, parent solve.sh, and at least two realistic decoy scripts independently from clean task state with fresh output paths, database state, and verifier logs. Require the oracle to score 1.0 and the parent and each decoy to score 0.0. Each decoy must produce valid output that fails a semantic check.
- State all answer-affecting rules in instruction.md, including output shape, ordering, and boundary behavior where applicable. Increase difficulty by making two or more rules interact in a way that changes the answer on a concrete fixture.
- Use fixed fixtures and independently checked expectations. Run each submitted solution against both the primary and hidden mutation fixtures. Preserve row multiplicity and NULL values in comparisons, and enforce row order when the task specifies it.
