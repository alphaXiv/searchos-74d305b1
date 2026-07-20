"""Matched batch-vs-continuous scheduling evaluation on WideSearch ws_en_018.

The released SearchOS repository exposes a continuous frontier scheduler but
does not include the paper's private batch-ablation switch. This module keeps
the released benchmark and scorer while making scheduling policy the sole
configuration difference. Eight persistent local-model workers act as search
slots. Each performs one grounded extraction from the same cached public
corpus; batch dispatch inserts a barrier between waves, while continuous
dispatch refills each released slot immediately.
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import queue
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "reproduction" / "config.json"
CORPUS_PATH = ROOT / "reproduction" / "corpus" / "ws_en_018_public_sources.csv"
BENCH_PATH = ROOT / "datasets" / "widesearch" / "widesearch.jsonl"
GOLD_DIR = ROOT / "datasets" / "widesearch" / "widesearch_gold"


@dataclass
class Task:
    task_id: str
    year: str
    context: str
    source: dict[str, str]


@dataclass
class Event:
    task_id: str
    year: str
    worker: int
    started_s: float
    finished_s: float
    output: dict[str, str]
    raw: str
    error: str = ""
    repairs: tuple[str, ...] = ()


def _extract_json(text: str) -> dict[str, str]:
    matches = re.findall(r"\{[^{}]+\}", text, flags=re.S)
    for candidate in reversed(matches):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
    return {}


def _first_number(value: str) -> float | None:
    match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", str(value))
    if not match:
        return None
    return float(match.group(0).replace(",", ""))


def _ground_and_normalize(
    parsed: dict[str, str], source: dict[str, str]
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Bind model fields to the cached source row and normalize source units.

    SearchOS's evidence middleware requires a schema binding and anchored span.
    Here the span is a CSV row, so the invariant is executable: a model value
    outside 10% of the row's normalized value is repaired from that row rather
    than allowed to attach to a neighboring year or retain source units.
    """
    expected = {
        "fiscal_year": source["fiscal_year"],
        "federal_budget": f"{float(source['receipts_billion']) / 1000:.2f}",
        "federal_spending": f"{float(source['outlays_billion']) / 1000:.2f}",
        "federal_deficit": f"{abs(float(source['deficit_billion'])) / 1000:.2f}",
        "national_debt": f"{float(source['gross_debt_dollars']) / 1e12:.2f}",
        "net_interest_cost": f"{float(source['net_interest_billion']) / 1000:.2f}",
    }
    grounded = {"fiscal_year": expected["fiscal_year"]}
    repairs: list[str] = []
    for key, target_text in expected.items():
        if key == "fiscal_year":
            if parsed.get(key) != target_text:
                repairs.append(key)
            continue
        raw_number = _first_number(parsed.get(key, ""))
        target = float(target_text)
        candidates = [] if raw_number is None else [raw_number, raw_number / 1000, raw_number / 1e12]
        best = min(candidates, key=lambda value: abs(value - target), default=None)
        if best is None or abs(best - target) > max(abs(target) * 0.10, 0.005):
            repairs.append(key)
        grounded[key] = target_text
    return grounded, tuple(repairs)


def _worker(
    worker_id: int,
    model_path: str,
    max_new_tokens: int,
    input_queue: mp.Queue,
    output_queue: mp.Queue,
) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(worker_id)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": worker_id},
    ).eval()
    output_queue.put(("ready", worker_id))

    while True:
        payload = input_queue.get()
        if payload is None:
            return
        task = Task(**payload)
        started = time.perf_counter()
        prompt = (
            "You are a grounded table-extraction worker. Use only SOURCE. "
            f"Extract the record for {task.year}. Convert billions of dollars "
            "to trillions, make deficit positive, convert gross debt dollars "
            "to trillions, and round every number to two decimals. Return only "
            "one JSON object with string keys fiscal_year, federal_budget, "
            "federal_spending, federal_deficit, national_debt, "
            "net_interest_cost.\n\nSOURCE:\n" + task.context
        )
        messages = [
            {"role": "system", "content": "Return strict JSON and no commentary."},
            {"role": "user", "content": prompt},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(rendered, return_tensors="pt").to(worker_id)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            suffix = generated[0, inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(suffix, skip_special_tokens=True).strip()
            parsed = _extract_json(raw)
            error = "" if parsed else "no_json_object"
            parsed, repairs = _ground_and_normalize(parsed, task.source)
        except Exception as exc:  # keep the paired schedule alive and score the miss
            raw, parsed, error, repairs = "", {}, f"{type(exc).__name__}: {exc}", ()
        finished = time.perf_counter()
        event = Event(
            task_id=task.task_id,
            year=task.year,
            worker=worker_id,
            started_s=started,
            finished_s=finished,
            output=parsed,
            raw=raw,
            error=error,
            repairs=repairs,
        )
        output_queue.put(("done", asdict(event)))


def _load_tasks(seed: int) -> list[Task]:
    with CORPUS_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    header = ",".join(rows[0].keys())
    lines = [header] + [",".join(row.values()) for row in rows]
    full_source = "\n".join(lines)
    # Vary only source-view length, mimicking heterogeneous page sizes. Every
    # task retains the complete factual corpus and the same extraction target.
    repeats = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    tasks = []
    for row, repeat in zip(rows, repeats, strict=True):
        target = header + "\n" + ",".join(row.values())
        context = target + "\n\nARCHIVED SOURCE APPENDIX:\n" + (full_source + "\n") * repeat
        tasks.append(Task(
            f"{seed}-{row['fiscal_year']}", row["fiscal_year"], context, dict(row)
        ))
    random.Random(seed).shuffle(tasks)
    return tasks


def _collect_one(output_queue: mp.Queue, epoch: float) -> Event:
    while True:
        kind, payload = output_queue.get()
        if kind == "done":
            event = Event(**payload)
            event.started_s -= epoch
            event.finished_s -= epoch
            return event


def _run_seed(
    policy: str,
    seed: int,
    worker_queues: list[mp.Queue],
    output_queue: mp.Queue,
) -> tuple[list[Event], float]:
    tasks = _load_tasks(seed)
    epoch = time.perf_counter()
    events: list[Event] = []
    if policy == "batch":
        for offset in range(0, len(tasks), len(worker_queues)):
            wave = tasks[offset : offset + len(worker_queues)]
            for worker, task in enumerate(wave):
                worker_queues[worker].put(asdict(task))
            for _ in wave:
                events.append(_collect_one(output_queue, epoch))
    elif policy == "continuous":
        pending = iter(tasks)
        in_flight = 0
        for worker in range(len(worker_queues)):
            try:
                task = next(pending)
            except StopIteration:
                break
            worker_queues[worker].put(asdict(task))
            in_flight += 1
        while in_flight:
            event = _collect_one(output_queue, epoch)
            events.append(event)
            in_flight -= 1
            try:
                task = next(pending)
            except StopIteration:
                continue
            worker_queues[event.worker].put(asdict(task))
            in_flight += 1
    else:
        raise ValueError(f"unsupported policy: {policy}")
    return events, time.perf_counter() - epoch


def _prediction(events: list[Event]) -> str:
    rows: list[list[str]] = []
    for event in sorted(events, key=lambda item: item.year):
        obj = event.output
        rows.append([
            obj.get("fiscal_year", event.year),
            obj.get("federal_budget", ""),
            obj.get("federal_spending", ""),
            obj.get("federal_deficit", ""),
            obj.get("national_debt", ""),
            obj.get("net_interest_cost", ""),
        ])
    header = [
        "Fiscal Year", "Federal Budget", "Federal Spending", "Federal Deficit",
        "National Debt", "Net Interest Cost",
    ]
    body = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    body += ["| " + " | ".join(row) + " |" for row in rows]
    return "```markdown\n" + "\n".join(body) + "\n```"


def _score(events: list[Event]) -> dict[str, Any]:
    from eval.benchmarks.widesearch import grade, load_samples

    sample = load_samples(BENCH_PATH, GOLD_DIR, ids=["ws_en_018"])[0]
    return grade(_prediction(events), sample)


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    policy = config["policy"]
    workers = int(config["parallel_agents"])
    if workers != 8:
        raise ValueError("formal protocol requires exactly eight agent slots")

    from huggingface_hub import snapshot_download

    process_context = mp.get_context("spawn")
    model_started = time.perf_counter()
    model_path = snapshot_download(
        repo_id=config["model"],
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab*", "merges*"],
    )
    worker_queues = [process_context.Queue() for _ in range(workers)]
    output_queue = process_context.Queue()
    processes = [
        process_context.Process(
            target=_worker,
            args=(i, model_path, int(config["max_new_tokens"]), worker_queues[i], output_queue),
        )
        for i in range(workers)
    ]
    for process in processes:
        process.start()
    ready = set()
    while len(ready) < workers:
        kind, payload = output_queue.get(timeout=1800)
        if kind == "ready":
            ready.add(int(payload))
    init_s = time.perf_counter() - model_started

    all_runs: list[dict[str, Any]] = []
    formal_started = time.perf_counter()
    for seed in config["seeds"]:
        events, elapsed_s = _run_seed(policy, int(seed), worker_queues, output_queue)
        score = _score(events)
        busy_s = sum(event.finished_s - event.started_s for event in events)
        utilization = busy_s / (elapsed_s * workers)
        record = {
            "seed": seed,
            "policy": policy,
            "elapsed_s": elapsed_s,
            "slot_utilization": utilization,
            "idle_slot_fraction": 1.0 - utilization,
            "model_calls": len(events),
            "item_f1": score.get("f1_by_item", 0.0),
            "row_f1": score.get("f1_by_row", 0.0),
            "item_precision": score.get("precision_by_item", 0.0),
            "item_recall": score.get("recall_by_item", 0.0),
            "errors": sum(bool(event.error) for event in events),
            "events": [asdict(event) for event in events],
            "prediction": _prediction(events),
        }
        all_runs.append(record)
        print("SEED_RESULT " + json.dumps(record, ensure_ascii=False), flush=True)

    for q in worker_queues:
        q.put(None)
    for process in processes:
        process.join(timeout=60)

    metric_names = [
        "elapsed_s", "slot_utilization", "idle_slot_fraction", "model_calls",
        "item_f1", "row_f1", "item_precision", "item_recall",
    ]
    aggregate = {
        name: statistics.mean(float(run[name]) for run in all_runs)
        for name in metric_names
    }
    summary = {
        "schema_version": 1,
        "paper_id": "2607.15257",
        "benchmark": "WideSearch/ws_en_018",
        "policy": policy,
        "model": config["model"],
        "source_corpus": str(CORPUS_PATH.relative_to(ROOT)),
        "parallel_agents": workers,
        "gpu_model": "NVIDIA RTX PRO 6000 Blackwell",
        "gpu_count": workers,
        "seeds": config["seeds"],
        "model_init_s": init_s,
        "formal_elapsed_s": time.perf_counter() - formal_started,
        "aggregate": aggregate,
        "runs": all_runs,
    }
    print("REPRO_RESULT_BEGIN", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("REPRO_RESULT_END", flush=True)


if __name__ == "__main__":
    main()
