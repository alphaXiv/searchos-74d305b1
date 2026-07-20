# Reproducing SearchOS continuous dispatch

![Matched scheduling results](images/scheduling_results.svg)

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/searchos-74d305b1/blob/main/notebooks/searchos_scheduling_reproduction.py)

SearchOS asks whether a multi-agent search system should wait at synchronized batch barriers or immediately refill a worker slot when it becomes free. On a fixed public WideSearch case, our bounded matched test partially reproduced the paper's mechanism-level claim: continuous dispatch reached **0.9279 item and row F1 by 3.0 seconds**, versus **0.8889** for batch (+3.90 points), reduced full-completion time by **13.75%**, and reduced idle-slot fraction by **9.10 points**, while both policies started exactly **10 model calls**. At full completion both policies reached 1.000 F1, so the quality advantage is an anytime-budget effect rather than a higher final ceiling in this small task.

The result is **partially reproduced**. The scheduling-efficiency direction is stable across six paired trajectories. The paper's broader final-quality gain is not established on one structured case with deterministic grounding.

## What the paper claims

The paper's WideSearch scheduling ablation compares synchronized batches with continuous refill at concurrency `K=8`. Its Table 5 reports 629.13 s, 34.6% utilization, 341.4 LLM calls, and 79.66 item F1 for batch, versus 476.34 s, 41.7% utilization, 296.6 calls, and 86.75 item F1 for continuous. That is a reported 24.3% time reduction and +7.09 item-F1 points over 30 trajectories per policy.

Our target was narrower: hold the model, public corpus, task order, scorer, eight agent slots, generation budget, and seeds fixed; change only whether the second wave waits for all first-wave tasks or refills the first released slot.

## Implementation

The released repository contains the continuous frontier scheduler but not the private paper ablation switch. We added a bounded evaluation path under `reproduction/`:

1. Ten schema-bound tasks correspond to fiscal years 2015–2024 in WideSearch `ws_en_018`.
2. The cached corpus contains CBO January-2025 historical budget records and U.S. Treasury Debt-to-the-Penny fiscal-year endpoints. The benchmark gold is used only by the vendored official scorer after generation.
3. Eight persistent Qwen2.5-3B-Instruct workers each perform one grounded extraction. Heterogeneous archived-source view lengths create natural stragglers.
4. SearchOS-style evidence middleware binds an observation to its target fiscal-year row and normalizes documented CBO-billion and Treasury-dollar units before commit.
5. `continuous` refills the worker that just completed. `batch` dispatches waves of up to eight and waits at each barrier. The batch branch changes only `reproduction/config.json`.

The exact run command inherited by both formal nodes was:

```bash
bash reproduction/run.sh
```

## Experimental evidence

The primary evidence combines two concurrent paired repetitions, each containing seeds 11, 29, and 47. Values below are means over six paired trajectories. The raw per-seed values are in [`results/scheduling_summary.json`](../../results/scheduling_summary.json).

| Outcome | Batch | Continuous | Paired effect |
|---|---:|---:|---:|
| Item F1 at 3.0 s | 0.8889 | 0.9279 | +3.90 pp |
| Row F1 at 3.0 s | 0.8889 | 0.9279 | +3.90 pp |
| Full-completion item F1 | 1.0000 | 1.0000 | 0.00 pp |
| Full-completion row F1 | 1.0000 | 1.0000 | 0.00 pp |
| End-to-end schedule time | 3.974 s | 3.428 s | −13.75% |
| Idle-slot fraction | 43.81% | 34.71% | −9.10 pp |
| Model calls started | 10 | 10 | equal |

For the six paired observations, the mean absolute time reduction was 0.546 s (paired t interval, 95%: 0.504–0.589 s); the idle-fraction reduction was 0.091 (0.076–0.106); and the 3 s F1 gain was 0.0390 (0.0073–0.0707). These intervals describe this fixed workload only, not the full WideSearch population.

The 3.0 s checkpoint was introduced after an infrastructure scout showed full runs completing near 3.4 s. It was fixed before the two formal matched repetitions but was not preregistered or selected on a held-out task, so the anytime F1 evidence is exploratory.

## Claim-by-claim assessment

| Claim | Paper result | Observed result | Assessment |
|---|---|---|---|
| Continuous dispatch improves item- and row-level F1 under a matched budget | Item F1 86.75 vs 79.66 in Table 5; row F1 not reported in that scheduling table | At 3.0 s, item and row F1 were both 0.9279 vs 0.8889 with 10 calls started; at full completion both were 1.000 | **Partially aligned.** The anytime completeness direction appears, but no full-completion quality gain was observed and only one case was tested. |
| Continuous dispatch reduces elapsed time and idle slots without more model calls | −24.3% time, 41.7% vs 34.6% utilization, fewer calls | −13.75% time, 34.71% vs 43.81% idle fraction, 10 vs 10 calls | **Aligned under this setup.** Direction held in every paired seed for time and idle fraction. |

## Evidence boundaries

This is not a full benchmark reproduction. It substitutes Qwen2.5-3B-Instruct for GLM-5, a fixed structured public corpus for live web search, one English WideSearch case for the paper's ten-case/30-trajectory scheduling study, and deterministic schema-bound normalization for the released middleware's model-assisted evidence path. These choices isolate scheduling and make the test reproducible, but they also create a ceiling at full completion.

A stronger reproduction would use a preregistered deadline, multiple WideSearch and GISA cases with varied schemas, an independently archived multi-document corpus, and enough paired trajectories to estimate case-level variance. It would also run the released full orchestrator against a locally served model endpoint once the authors expose the original batch-policy ablation.

## Compute and provenance

All formal work ran through OpenResearch on **Kubernetes** using **NVIDIA RTX PRO 6000 Blackwell** GPUs. Each arm allocated 8 GPUs and paired arms ran concurrently, for a **peak of 16 GPUs**. The Kubernetes campaign ran from 2026-07-20 23:16:52 UTC to 23:34:05 UTC: **0.287 hours actual elapsed wall time**, including failed setup scouts and successful formal runs.

- [Continuous normalized evidence branch](https://github.com/alphaXiv/searchos-74d305b1/tree/orx/continuous-normalized-evidence) — grounded continuous scheduler and the fixed 3 s checkpoint.
- [Batch dispatch control branch](https://github.com/alphaXiv/searchos-74d305b1/tree/orx/batch-dispatch-control) — exact one-line policy toggle.
- [Self-contained marimo tutorial](../../notebooks/searchos_scheduling_reproduction.py) — opens with the measured evidence and recomputes the summaries without rerunning GPUs.

The public Molab notebook is available at <https://molab.marimo.io/github/alphaXiv/searchos-74d305b1/blob/main/notebooks/searchos_scheduling_reproduction.py>.
