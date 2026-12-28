# When Fewer Tokens Cost More

**A study of prompt layout and prefix reuse in local agent inference on Apple Silicon.**

On 12 fixed development traces, a task-aware representation used **14.7% fewer input tokens** than a conventional history. The model still had to process **117.5% more tokens during prefill**. Replay time rose from 28.45 to 56.11 seconds.

The experiment held the agent's actions and tool results fixed. It asks a practical question for anyone building a local coding agent. When you shorten the prompt, how much of work from the previous turn can the model still reuse on the next turn?

## What changed?

The conventional representation kept a chronological history. The task-aware version summarized earlier turns, organized facts by task phase and kept the latest action and tool result together. Both used the same native cache policy for this comparison.

| Across 126 requests per representation | Conventional | Task-aware | Change |
|---|---:|---:|---:|
| Input tokens | 270,008 | 230,193 | −14.7% |
| Reused positions | 231,900 | 147,306 | −36.5% |
| Tokens evaluated during prefill | 38,108 | 82,887 | +117.5% |
| Replay time | 28.45 s | 56.11 s | +97.2% |

The accounting explains the result. The shorter prompts removed 39,815 input tokens but lost 84,594 reusable positions. The difference is **44,779 additional tokens evaluated during prefill**.

For example, consider a second turn that changes a status line. If that line comes before a long file in the prompt, an exact-prefix cache may have to process the file again. If the status line comes after the file, the unchanged file can remain in the reusable prefix. This example illustrates the mechanism. The experiment compared complete representations and did not isolate the effect of any single line.

## Could better cache decisions recover the loss?

We ran the same traces with native LRU, an experimental policy with task signals hidden, and the same policy with those signals available. On four traces, the signals changed which candidate survived. **They saved zero recomputed tokens.** The conventional history already had zero recomputation under our counter.

With task-aware prompts, only 1,487 of the 82,887 prefill tokens counted as recomputation. Even perfect knowledge of future returns could have saved at most 1,473 of those tokens under the two-snapshot limit. That accounts for about 3.3% of the prefill gap. The next question is how to keep useful prefixes stable when updating agent context.

## Check the numbers

Run from the repository root with Python 3.10 or later. No model, network connection or third-party packages are needed.

```bash
python3 scripts/analyze.py
```

- [Six aggregate measurement rows](data/replay.csv)
- [Experimental design, definitions and limitations](METHODS.md)
- [Analysis script](scripts/analyze.py)

## Scope of this release

This is an exploratory research report from the Adaptive Inference Engine project. It includes the data needed to check the arithmetic. Repeating the GPU runs would require the original harness and traces, which are outside this release.

There was one timing observation per trace and configuration. The 72 replays came from 12 traces. Actions were fixed, so these results cannot establish changes in live task accuracy or cost per correct solution. No claim of superiority over other inference engines is made.
