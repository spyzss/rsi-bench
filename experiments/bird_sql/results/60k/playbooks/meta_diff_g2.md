# Playbook Diff: v1 -> v2

**Changelog:** Generation 2 produced nine gate passes, seven with cohort separation. Increased weights for outer joins and ranking, which separated cohorts on every gate pass, and gave business exceptions a smaller increase after two of three gate passes separated cohorts. Reduced the historical attribution weight after its only gate pass saturated, strengthened its revision and eligibility interaction, and added scoped requirement coverage at an exploratory weight. Added preflight checks for bounded SQL and cached answers, plus isolated Docker retries and explicit startup diagnostics.

## Domain `bird_sql`
- **UPDATED** `as_of_state_at_event_time`: weight 0.70 -> 0.40
- **UPDATED** `multi_cte_business_exception`: weight 0.95 -> 1.05
- **UPDATED** `null_outer_join_semantics`: weight 1.40 -> 1.65
- **ADDED** `scoped_requirement_coverage` (weight=0.45): Determine whether each eligible entity meets every applicable requirement after scoped waivers.
- **UPDATED** `window_tiebreak_ranking`: weight 0.85 -> 1.25

## New Global Guardrails
- Every evolved task MUST preserve valid Harbor format with task.toml, instruction.md, environment/, solution/solve.sh, and tests/test.sh. Run every gate stage in the declared task environment using the task's paths and entry points.
- solution/solve.sh MUST NEVER read tests/ or write reward.txt directly. It MUST compute its result from the snapshot supplied through the declared input interface.
- tests/test.sh MUST create ${VERIFIER_LOG_DIR:-/logs/verifier}, initialize reward.txt to 0.0 before running checks, and replace it with 1.0 only after every required check passes. Keep diagnostics separate from the reward file.
- Each query submitted to the evolver schema gate MUST be a single bounded, read-only SQLite statement beginning with SELECT or WITH. Validate the exact submitted text with the evolver schema gate before launching Docker, then execute it against both snapshots under the task's declared limits.
- Use the same comparator in schema preflight and the final verifier. Check output shape, NULL values, and duplicate multiplicity. Compare ordered sequences when the task specifies row order and unordered multisets otherwise. Before launching Docker, compare the reference results for the primary and hidden snapshots and require a named semantic difference. Run a cached-primary-answer control against the hidden snapshot and require the comparator to reject it. An insertion-order change alone cannot witness an unordered mismatch.
- Run the reference, parent solution, and every decoy through the same verifier on the full snapshot set. Require the reference to pass every snapshot and the parent to produce a semantic mismatch on at least one named snapshot. Ship at least two realistic decoy scripts tied to distinct plausible mistakes. For each decoy, record a named snapshot and the expected row, value, multiplicity, or ordering mismatch. A parse error, timeout, or harness failure cannot establish a semantic mismatch.
- Give each gate attempt a fresh workspace and each solver invocation fresh output and verifier log directories. Serialize Docker launches that reuse a host bind path and clear prior containers owned by the attempt before reusing its paths. On a mapped-directory collision, capture daemon diagnostics and retry the affected stage once with fresh host bind paths. Capture Docker stderr and determine whether the container started before interpreting a generic exit code. Record unresolved startup failures separately from semantic outcomes and require a completed gate run before promotion.
- Require fixtures where omitting either of two interacting rules changes a checked result. Measure cohort performance only after all semantic gates pass. When both cohorts pass every attempt, strengthen the interaction and its witnesses, then rerun the gates and cohort evaluation before promotion.
