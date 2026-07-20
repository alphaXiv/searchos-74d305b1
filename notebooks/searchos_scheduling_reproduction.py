import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # SearchOS scheduling: the result first

    **Partial reproduction of arXiv:2607.15257.** In six matched seed-runs
    per policy, continuous dispatch finished **13.7% faster**, reduced the
    idle-slot fraction from **43.8% to 34.7%**, and used the same **10 model
    calls**. Final item and row F1 tied at 1.000, but the answer available at
    a fixed 3.0 s cutoff scored **0.928 vs 0.889**.

    | Observed mean | Batch | Continuous |
    |---|---:|---:|
    | Elapsed time | 3.974 s | **3.428 s** |
    | Idle-slot fraction | 43.8% | **34.7%** |
    | F1 at 3 s (item and row) | 0.889 | **0.928** |
    | Final F1 (item and row) | 1.000 | 1.000 |
    | Calls | 10 | 10 |

    These are already-produced Kubernetes results, embedded below; opening
    this notebook does not rerun the GPU experiment.
    """)
    return


@app.cell
def _():
    # Self-contained copy of the formal per-seed evidence. Each tuple is
    # (repeat, seed, elapsed_s, idle_fraction, deadline_f1).
    evidence = {
        "Batch": [
            (1, 11, 4.3640921060, 0.4051841148, 0.8888888889),
            (1, 29, 3.8197871163, 0.4711225943, 0.8888888889),
            (1, 47, 3.7348771538, 0.4556531391, 0.8888888889),
            (2, 11, 4.4293643502, 0.4090016482, 0.8888888889),
            (2, 29, 3.8060555840, 0.4536317718, 0.8888888889),
            (2, 47, 3.6916537229, 0.4338822966, 0.8888888889),
        ],
        "Continuous": [
            (1, 11, 3.8235216620, 0.3190576246, 0.8888888889),
            (1, 29, 3.2797405021, 0.3741116306, 0.9473684211),
            (1, 47, 3.1346170208, 0.3380140395, 0.9473684211),
            (2, 11, 3.8423169511, 0.3252796682, 0.8888888889),
            (2, 29, 3.3093596511, 0.3751676164, 0.9473684211),
            (2, 47, 3.1780689242, 0.3507645783, 0.9473684211),
        ],
    }
    run_ids = {
        "Batch": [
            "3ee19427-9d2d-46e8-bcda-5b46c592ed64",
            "3aa4f011-7b36-4d66-9007-923ad215ca38",
        ],
        "Continuous": [
            "80a2d9a4-25ad-4520-8ad0-7cc848a33bd9",
            "202af359-73c4-48cc-9e6e-963656f7e8a7",
        ],
    }
    return evidence, run_ids


@app.cell
def _(evidence):
    from statistics import mean

    summary = {
        policy: {
            "elapsed_s": mean(row[2] for row in rows),
            "idle_fraction": mean(row[3] for row in rows),
            "deadline_f1": mean(row[4] for row in rows),
            "final_f1": 1.0,
            "calls": 10,
        }
        for policy, rows in evidence.items()
    }
    return (summary,)


@app.cell
def _(mo, summary):
    batch = summary["Batch"]
    continuous = summary["Continuous"]
    mo.md(
        f"""
        ## What changed?

        SearchOS represents a broad question as shared, structured search state.
        With **batch** scheduling, the last two of ten row tasks wait until every
        task in the eight-worker first wave finishes. With **continuous**
        scheduling, either pending task starts as soon as any worker becomes free.

        The observed elapsed-time change is
        **{100 * (continuous['elapsed_s'] / batch['elapsed_s'] - 1):.1f}%**, and
        idle capacity changes by
        **{100 * (continuous['idle_fraction'] - batch['idle_fraction']):.1f}
        percentage points**. Every paired run favored continuous dispatch on
        both measures.
        """
    )
    return


@app.cell
def _(mo):
    metric = mo.ui.dropdown(
        options={
            "Elapsed time (seconds)": "elapsed_s",
            "Idle-slot fraction": "idle_fraction",
            "F1 at 3 seconds": "deadline_f1",
            "Final F1": "final_f1",
            "Model calls": "calls",
        },
        value="Elapsed time (seconds)",
        label="Inspect an observed mean",
    )
    metric
    return (metric,)


@app.cell
def _(metric, mo, summary):
    key = metric.value
    displayed = []
    for policy in ("Batch", "Continuous"):
        value = summary[policy][key]
        if key == "idle_fraction":
            rendered = f"{100 * value:.1f}%"
        elif key == "calls":
            rendered = f"{value:d}"
        else:
            rendered = f"{value:.3f}"
        displayed.append(f"| {policy} | {rendered} |")
    mo.md("| Policy | Mean |\n|---|---:|\n" + "\n".join(displayed))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## How quality was scored

    The public case is WideSearch `ws_en_018`: ten fiscal-year rows with
    five numeric attributes. Every worker reads a cached CBO/Treasury source
    table and must identify its assigned year. Deterministic schema binding
    converts the bound source row into the benchmark's units, after which
    the repository's official scorer computes item and row F1.

    This design isolates scheduling, but it also creates a ceiling. Both
    policies eventually complete all ten rows and score 1.000. The 3-second
    score captures **when correct coverage became available**, not improved
    model reasoning. That distinction is why the verdict is partial.

    ## Paper result versus this test

    The paper's Table 5 reports 476.34 s vs 629.13 s (−24.3%), 41.7% vs
    34.6% utilization, 296.6 vs 341.4 calls, and 86.75 vs 79.66 item F1 for
    continuous versus batch scheduling. It does not give a dispatch-specific
    row-F1 comparison. This downscaled test agrees on latency, utilization,
    and non-increasing calls; it shows only bounded-time, not final, F1 gain.
    """)
    return


@app.cell
def _(mo, run_ids):
    mo.md(
        f"""
        ## Provenance and substitutions

        - Formal terminal-log run IDs: `{run_ids['Continuous'][0]}`,
          `{run_ids['Continuous'][1]}`, `{run_ids['Batch'][0]}`, and
          `{run_ids['Batch'][1]}`.
        - Backend: OpenResearch Kubernetes.
        - Hardware: NVIDIA RTX PRO 6000 Blackwell; peak 16 GPUs concurrently.
        - Actual Kubernetes campaign wall time: 0.287 hours.
        - Model: Qwen/Qwen2.5-3B-Instruct, replacing the proprietary paper stack.
        - Coverage: one public case and two repeats, replacing 30 paper
          trajectories per policy.
        - Corpus: fixed public CBO/Treasury facts, replacing live web search.

        Read the
        [full report](https://github.com/alphaXiv/searchos-74d305b1/blob/main/reports/searchos-scheduling/report.md)
        for the code path, failure lineage, and evidence boundary.
        """
    )
    return


if __name__ == "__main__":
    app.run()
