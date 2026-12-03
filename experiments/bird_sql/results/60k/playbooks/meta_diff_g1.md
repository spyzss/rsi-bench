# Playbook Diff: v0 -> v1

**Changelog:** Seven of eleven gate-passing candidates were saturated. Increased the weight of null_outer_join_semantics after it produced two nonsaturated candidates, including the strongest observed separation. Retained all existing operators, strengthened the business-exception and ranking fixtures, and added historical state attribution at an exploratory weight. Added per-decoy mismatch checks to address the ranking decoy that matched the reference on every snapshot.

## Domain `bird_sql`
- **ADDED** `as_of_state_at_event_time` (weight=0.70): Attribute each event to the historical state that applied when it occurred.
- **UPDATED** `multi_cte_business_exception`: weight 1.00 -> 0.95
- **UPDATED** `null_outer_join_semantics`: weight 1.00 -> 1.40
- **UPDATED** `window_tiebreak_ranking`: weight 1.00 -> 0.85

## New Global Guardrails
- Every evolved task MUST preserve valid Harbor format with task.toml, instruction.md, environment/, solution/solve.sh, and tests/test.sh. Run the gate in the task environment using the paths and entry points declared by the task.
- tests/test.sh MUST create the directory ${VERIFIER_LOG_DIR:-/logs/verifier}, initialize reward.txt to 0.0 before running checks, and replace it with 1.0 only after every required check passes. Keep diagnostics separate from the reward file.
- Before accepting a candidate, run the reference, parent solution, and every decoy through the same verifier against the full snapshot set. The reference MUST pass every snapshot. The parent MUST fail the evolved verifier. Ship at least two realistic decoy scripts, each tied to a different plausible mistake and each producing a wrong result on at least one named snapshot. Record the snapshot and expected mismatch for each decoy. A parse error, timeout, or harness failure does not establish a semantic mismatch.
- Use the same result comparison rules in schema preflight and the final verifier. Check output shape, NULL values, and duplicate multiplicity. Enforce row order when the task specifies it and compare unordered results as multisets otherwise.
- Increase reasoning depth by making task rules interact. Include valid fixture rows whose expected outputs change when an interacting rule is dropped. If both evaluation cohorts pass every attempt, strengthen the interaction and its fixtures before promoting the candidate.
