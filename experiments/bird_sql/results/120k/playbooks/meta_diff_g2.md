# Playbook Diff: v1 -> v2

**Changelog:** All nine Generation 2 candidates passed all seven gates, and the strong cohort solved all nine. Historical attribution and NULL semantics discriminated in both attempts each and receive the highest weights. Business exceptions discriminated in two of three attempts and ranking in one of two. Each saturated once, so their revised fixtures target precedence across scopes and qualification before ranking. Added consecutive-day qualification at an exploration weight and tightened verifier checks for fixture isolation, reward handling, and semantic decoy failures.

## Domain `bird_sql`
- **UPDATED** `as_of_state_attribution`: weight 0.65 -> 1.50
- **ADDED** `consecutive_day_qualification` (weight=0.55): Compute qualifying streaks after consolidating events into daily totals.
- **UPDATED** `multi_cte_business_exception`: weight 0.85 -> 1.05
- **UPDATED** `null_outer_join_semantics`: weight 0.95 -> 1.25
- **UPDATED** `window_tiebreak_ranking`: weight 1.60 -> 0.95

## New Global Guardrails
- Preserve the Harbor layout with task.toml, instruction.md, environment/, solution/solve.sh, and tests/test.sh. Validate the layout and run both entrypoints in the declared environment with the configured mounts, paths, and permissions.
- Require solution/solve.sh to derive its output from task-visible inputs. Keep tests, hidden fixtures, and expected outputs inaccessible to the solver. Reserve writes to reward.txt for the verifier.
- Create ${VERIFIER_LOG_DIR:-/logs/verifier} and overwrite reward.txt with 0.0 followed by a newline before running checks. Replace it atomically with 1.0 followed by a newline only after every required check passes. Send diagnostics to a separate stream or file. Reject a run if the verifier cannot initialize the reward file or if the final reward is missing or malformed.
- Run the oracle, parent solve.sh, and at least two realistic decoys independently on each fixture. Give every script and fixture pair a fresh database copy, output path, and verifier log directory. Require the oracle to score 1.0 on each fixture and the parent and every decoy to score 0.0 across the combined checks. Require every decoy to emit valid output on both fixtures and identify the expected semantic mismatch on at least one fixture.
- State every answer-affecting rule in instruction.md, including row grain, output shape, ordering, NULL treatment, and boundary behavior where applicable. Use fixed primary and hidden fixtures under the same stated rules and independently check the expected output for each. Include at least one hidden data change with a known effect on the correct result and a concrete row where applying interacting rules at the wrong stage changes the answer.
- Compare parsed output with the expected column shape and preserve row multiplicity and NULL values. Use sequence comparison when order is required and multiset comparison otherwise. Reject malformed output and treat execution or fixture setup failures as failed checks.
