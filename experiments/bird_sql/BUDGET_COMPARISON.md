# BIRD-SQL Meta-RSI pilot

Both pilots evolve the same eight BIRD Mini-Dev seed tasks over three generations. Each compares an adaptive playbook with a frozen playbook. Qwen and DeepSeek use 60,000 output tokens from G1 onward in the first pilot, which reuses the 30,000-token G0. The 120,000-token pilot measures a fresh G0 and uses that allowance for every generation. GPT-6.2-Sol uses the Codex CLI service limit in both pilots.

| API budget | Arm | Generation | Qwen | DeepSeek | GPT-6.2-Sol | Clean slope |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 60,000 | rsi | G0 | 8/8 | 7/8 | 8/8 | 0.062 |
| 60,000 | rsi | G1 | 7/8 | 4/8 | 8/8 | 0.312 |
| 60,000 | rsi | G2 | 2/8 | 4/8 | 8/8 | 0.625 |
| 60,000 | rsi | G3 | 2/8 | 7/8 | 8/8 | 0.438 |
| 60,000 | static | G0 | 8/8 | 7/8 | 8/8 | 0.062 |
| 60,000 | static | G1 | 7/8 | 4/8 | 8/8 | 0.312 |
| 60,000 | static | G2 | 0/8 | 6/8 | 8/8 | 0.625 |
| 60,000 | static | G3 | 0/8 | 5/8 | 8/8 | 0.688 |
| 120,000 | rsi | G0 | 8/8 | 7/8 | 8/8 | 0.062 |
| 120,000 | rsi | G1 | 3/8 | 6/8 | 8/8 | 0.438 |
| 120,000 | rsi | G2 | 2/8 | 4/8 | 8/8 | 0.625 |
| 120,000 | rsi | G3 | 2/8 | 6/8 | 7/8 | 0.375 |
| 120,000 | static | G0 | 8/8 | 7/8 | 8/8 | 0.062 |
| 120,000 | static | G1 | 3/8 | 6/8 | 8/8 | 0.438 |
| 120,000 | static | G2 | 3/8 | 4/8 | 8/8 | 0.562 |
| 120,000 | static | G3 | 1/8 | 6/8 | 8/8 | 0.562 |

Each pilot replayed the final 16 selected tasks in Docker. Candidate selection uses all three measured models. The pilots use different Qwen deployment pools and their evolution loops select tasks independently. The two runs characterize sensitivity to the evaluation setup as a whole.
