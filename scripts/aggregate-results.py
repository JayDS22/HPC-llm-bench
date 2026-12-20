#!/usr/bin/env python3
"""Aggregate V2 run artefacts into four markdown summaries.

Reads (whatever is present):
  results/eval/throughput_hf.json
  results/eval/throughput_vllm_tp1.json
  results/eval/throughput_vllm_tp2.json
  results/eval/throughput_vllm_tp4.json
  results/eval/accuracy.json
  results/eval/base/summary.json
  results/eval/sft/summary.json
  <checkpoint_dir>/trainer_state.json  (or passed via --trainer-state)

Writes:
  results/throughput-decomposition.md
  results/accuracy-delta.md
  results/wall-clock.md
  results/headline.md

Missing fields render as {{MEASURED_IN_RUN}} so the same file is useful both
as a pre-run template and a post-run report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PLACEHOLDER = "{{MEASURED_IN_RUN}}"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def fmt(value: Any, spec: str = ".2f") -> str:
    if value is None:
        return PLACEHOLDER
    if isinstance(value, (int, float)):
        return format(value, spec)
    return str(value)


def ratio(num: float | None, den: float | None, spec: str = ".2f") -> str:
    if num is None or den is None or not den:
        return PLACEHOLDER
    return format(num / den, spec) + "x"


def throughput_decomposition(results_dir: Path, out: Path) -> None:
    hf = load_json(results_dir / "eval" / "throughput_hf.json")
    tp1 = load_json(results_dir / "eval" / "throughput_vllm_tp1.json")
    tp2 = load_json(results_dir / "eval" / "throughput_vllm_tp2.json")
    tp4 = load_json(results_dir / "eval" / "throughput_vllm_tp4.json")

    def tps(d: dict | None) -> float | None:
        return d.get("generated_tokens_per_s") if d else None

    rows = [
        ("HF (transformers, 1 GPU)", hf, tps(hf)),
        ("vLLM TP=1 (PagedAttention, 1 GPU)", tp1, tps(tp1)),
        ("vLLM TP=2 (2 GPUs)", tp2, tps(tp2)),
        ("vLLM TP=4 (4 GPUs)", tp4, tps(tp4)),
    ]

    lines = [
        "# Throughput decomposition (V2)",
        "",
        "Target: ~3.6x over HF baseline, decomposed as ~1.8x PagedAttention x 2.0x TP.",
        "",
        "| Mode | Generated tok/s | p50 latency (s) | p95 latency (s) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, blob, _ in rows:
        p50 = blob.get("latency_p50_s") if blob else None
        p95 = blob.get("latency_p95_s") if blob else None
        lines.append(
            f"| {name} | {fmt(tps(blob), '.1f')} | {fmt(p50, '.3f')} | {fmt(p95, '.3f')} |"
        )

    lines += [
        "",
        "## Step speedups",
        "",
        "| Step | Factor | Attribution |",
        "| --- | ---: | --- |",
        f"| HF -> vLLM TP=1 | {ratio(tps(tp1), tps(hf))} | PagedAttention + continuous batching |",
        f"| vLLM TP=1 -> TP=2 | {ratio(tps(tp2), tps(tp1))} | Tensor parallelism (2-way) |",
        f"| vLLM TP=2 -> TP=4 | {ratio(tps(tp4), tps(tp2))} | Tensor parallelism (4-way) |",
        f"| HF -> vLLM TP=2 (headline) | {ratio(tps(tp2), tps(hf))} | Combined paged x TP2 |",
        f"| HF -> vLLM TP=4 | {ratio(tps(tp4), tps(hf))} | Combined paged x TP4 |",
        "",
    ]
    out.write_text("\n".join(lines) + "\n")


def accuracy_delta(results_dir: Path, out: Path) -> None:
    accuracy = load_json(results_dir / "eval" / "accuracy.json")
    base = load_json(results_dir / "eval" / "base" / "summary.json")
    sft = load_json(results_dir / "eval" / "sft" / "summary.json")

    lines = [
        "# Accuracy delta: base vs SFT (V2)",
        "",
        f"Base: `{(base or {}).get('model', PLACEHOLDER)}`",
        f"SFT:  `{(sft or {}).get('model', PLACEHOLDER)}`",
        "",
        "| Task | Metric | Base | SFT | Delta (pp) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]

    if accuracy and isinstance(accuracy.get("rows"), list):
        for r in accuracy["rows"]:
            task = r.get("task", PLACEHOLDER)
            b = r.get("base_acc")
            s = r.get("sft_acc")
            delta = r.get("delta_pp")
            metric = PLACEHOLDER
            if base and task in (base.get("tasks") or {}):
                metric = base["tasks"][task].get("metric") or PLACEHOLDER
            name = f"**{task}**" if r.get("is_target") else task
            lines.append(
                f"| {name} | {metric} | {fmt(b, '.4f')} | {fmt(s, '.4f')} | "
                f"{fmt(delta, '+.2f')} |"
            )
    else:
        # Template mode: no accuracy.json yet. List the expected V2 suite so
        # the shape of the final report is visible.
        for task in (
            "mmlu_high_school_mathematics",
            "mmlu_college_biology",
            "mmlu_world_religions",
            "mmlu_high_school_us_history",
            "gsm8k",
            "hellaswag",
            "arc_challenge",
            "truthfulqa_mc2",
            "humaneval",
        ):
            name = f"**{task}**" if task == "mmlu_high_school_mathematics" else task
            lines.append(
                f"| {name} | {PLACEHOLDER} | {PLACEHOLDER} | "
                f"{PLACEHOLDER} | {PLACEHOLDER} |"
            )

    lines.append("")
    out.write_text("\n".join(lines) + "\n")


def wall_clock(results_dir: Path, trainer_state: Path | None, out: Path) -> None:
    ts = load_json(trainer_state) if trainer_state else None
    hf = load_json(results_dir / "eval" / "throughput_hf.json")
    tp1 = load_json(results_dir / "eval" / "throughput_vllm_tp1.json")
    tp2 = load_json(results_dir / "eval" / "throughput_vllm_tp2.json")
    tp4 = load_json(results_dir / "eval" / "throughput_vllm_tp4.json")

    train_runtime = None
    train_samples_per_s = None
    if ts:
        # TRL/HF Trainer writes train_runtime + train_samples_per_second into
        # the last log_history entry on save.
        logs = ts.get("log_history") or []
        for entry in reversed(logs):
            if "train_runtime" in entry:
                train_runtime = entry["train_runtime"]
                train_samples_per_s = entry.get("train_samples_per_second")
                break

    def dt(d: dict | None) -> float | None:
        return d.get("total_s") if d else None

    lines = [
        "# Wall-clock (V2)",
        "",
        "## Training",
        "",
        f"- Train runtime: {fmt(train_runtime, '.1f')} s",
        f"- Train samples/s (global): {fmt(train_samples_per_s, '.2f')}",
        "- Topology: 2 nodes x 8 H200 = 16 ranks, FSDP FULL_SHARD, bf16.",
        "",
        "## Throughput bench",
        "",
        "| Mode | Wall-clock (s) |",
        "| --- | ---: |",
        f"| HF (1 GPU) | {fmt(dt(hf), '.1f')} |",
        f"| vLLM TP=1 | {fmt(dt(tp1), '.1f')} |",
        f"| vLLM TP=2 | {fmt(dt(tp2), '.1f')} |",
        f"| vLLM TP=4 | {fmt(dt(tp4), '.1f')} |",
        "",
    ]
    out.write_text("\n".join(lines) + "\n")


def headline(results_dir: Path, out: Path) -> None:
    hf = load_json(results_dir / "eval" / "throughput_hf.json")
    tp2 = load_json(results_dir / "eval" / "throughput_vllm_tp2.json")
    accuracy = load_json(results_dir / "eval" / "accuracy.json")

    def tps(d: dict | None) -> float | None:
        return d.get("generated_tokens_per_s") if d else None

    speedup = ratio(tps(tp2), tps(hf))

    target_delta: str = PLACEHOLDER
    if accuracy and isinstance(accuracy.get("rows"), list):
        for r in accuracy["rows"]:
            if r.get("is_target"):
                target_delta = fmt(r.get("delta_pp"), "+.2f")
                break

    lines = [
        "# V2 headline",
        "",
        f"- Training: 16x H200 FSDP full fine-tune of Qwen2.5-7B-Instruct.",
        f"- Target benchmark accuracy delta (base -> SFT): {target_delta} pp.",
        f"- Inference throughput speedup HF -> vLLM TP=2: {speedup}.",
        f"- Target: ~3.6x, decomposed as PagedAttention x TP.",
        "",
        "Full numbers: throughput-decomposition.md, accuracy-delta.md, wall-clock.md.",
        "",
    ]
    out.write_text("\n".join(lines) + "\n")


def _demo() -> None:
    """Self-check: generate all four summaries in a tmpdir with no inputs
    present, assert each ends up with {{MEASURED_IN_RUN}} placeholders
    (template mode) and contains no em dash. Run with --demo.
    """
    # ponytail: tiny assert-based self-check, not a pytest fixture.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "eval").mkdir()
        throughput_decomposition(root, root / "throughput-decomposition.md")
        accuracy_delta(root, root / "accuracy-delta.md")
        wall_clock(root, None, root / "wall-clock.md")
        headline(root, root / "headline.md")
        for name in ("throughput-decomposition.md", "accuracy-delta.md",
                     "wall-clock.md", "headline.md"):
            body = (root / name).read_text()
            assert PLACEHOLDER in body, f"{name} missing placeholder"
            assert chr(0x2014) not in body, f"{name} contains em dash"
        print("aggregate-results self-check: PASS")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results",
                   help="Root containing eval/ subdir with JSON artefacts.")
    p.add_argument("--trainer-state", default=None,
                   help="Path to trainer_state.json from the training run.")
    p.add_argument("--out-dir", default="results",
                   help="Where to write the 4 markdown summaries.")
    p.add_argument("--demo", action="store_true",
                   help="Run self-check and exit.")
    args = p.parse_args()

    if args.demo:
        _demo()
        return

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = Path(args.trainer_state) if args.trainer_state else None

    throughput_decomposition(results_dir, out_dir / "throughput-decomposition.md")
    accuracy_delta(results_dir, out_dir / "accuracy-delta.md")
    wall_clock(results_dir, ts, out_dir / "wall-clock.md")
    headline(results_dir, out_dir / "headline.md")

    for name in ("throughput-decomposition.md", "accuracy-delta.md",
                 "wall-clock.md", "headline.md"):
        print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    main()
