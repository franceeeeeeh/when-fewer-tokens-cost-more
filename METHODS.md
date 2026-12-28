# Methods and limitations

## Question and setup

We measured how history representation and prefix admission affected work in a serial, resident agent workload. The machine was an Apple M5 Pro with 64 GiB of unified memory. The experiment used MLX 0.33.0, MLX-LM 0.32.2 and [Qwen3-8B-4bit at the pinned revision](https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/545dc4251c05440727734bcd94334791f6ab0192).

The cache budget was 6 GiB with at most two prefixes. The prefill chunk size was 1,024 tokens and the context limit was 8,192. Requests went directly to the resident runtime. Network transport was outside the comparison.

## Design

Twelve development traces covered six Python editing tasks and six structured-data tasks, balanced between append-and-return and edits that invalidate prior state. Each trace prescribed the same public actions and results for both representations. The experiment froze the tokenized prompts, execution order, estimates and decision rules before model execution.

Each representation was replayed under three policies, for 12 × 2 × 3 = 72 replays. Each aggregate cell covers 126 requests.

| CSV label | Meaning |
|---|---|
| conventional | Chronological agent history |
| task_aware | Phase-organized context with the latest exchange preserved |
| native | Native least-recently-used baseline |
| masked | Experimental admission rule with task signals withheld |
| signals | Same rule with current phase, identity, revision and previously observed exact repetitions |

Compare policies within a representation to hold token IDs fixed. Compare representations within a policy to hold the action sequence fixed. The task-aware renderer changes token IDs by design. Only information available at decision time could enter the policy. A separate retrospective calculation used future returns to bound possible savings.

## Measurement definitions

- **input_tokens** sums the prompt lengths across requests, counting repeated tokens each time.
- **reused_positions** counts input positions supplied by compatible cached state.
- **prefill_tokens** counts evaluated prompt positions. In this dataset it equals input tokens minus reused positions.
- **recomputed_tokens** is the subset of prefill counted as evaluating previously processed positions again for the same prefix. A familiar text span after a changed causal prefix may require new work.
- **state_ms** includes lookup, copying, trimming, admission, storage and forward work for recomputed positions. It is included in elapsed time.
- **replay_s** is the aggregate elapsed replay time for a cell. It must not be added to state time.

The analysis computes relative changes against the first condition in each comparison. Percent reductions in recomputation are undefined when the reference is zero.

## Controls and negative result

The numerical check compared recovered state against reconstruction with matched input segments and forward shapes. Across 504 paired checks, the recorded maximum logit difference and total variation distance were zero. Earlier comparisons between monolithic and segmented execution failed the original numerical gate. Matched-shape results do not imply equivalence across schedules.

The proposed diagnostic required at least 10% fewer recomputed tokens and 5% less net state time than the competitive baseline, plus an improvement over the masked rule. The rule failed the joint criterion. With task-aware history, enabling signals increased net state time by 20.30 ms relative to masking. One timing sample per trace and configuration limits interpretation of small timing differences.

## Provenance and boundaries

The CSV transcribes the aggregate table from the project's prefix-admission development report. The reported decision changes, paired checks and retrospective bound come from that report and cannot be reconstructed from the six rows alone. No held-out evaluation was used. The raw traces, full runtime, model weights, private project files and other pilot campaigns are excluded.

The findings are specific to this workload, renderer, model and cache budget. Independent evaluation would require additional traces, repeated timings, and live task-quality checks. For implementation context see the [MLX-LM cache source](https://github.com/ml-explore/mlx-lm/blob/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/models/cache.py).
