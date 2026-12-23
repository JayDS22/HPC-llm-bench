#!/usr/bin/env python3
"""Accuracy eval on MMLU via lm-evaluation-harness.

Invoke lm_eval against one model on a list of MMLU subjects, write a
summary JSON. Run twice from the sbatch (base, then SFT) so compare_accuracy
can diff them.

The target subject is the one we fine-tuned for. The forgetting-check
subjects are unrelated MMLU subjects we expect the SFT not to degrade.
"""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path


def run_lm_eval(model: str, tasks: list[str], out_dir: Path,
                batch_size: int = 8, num_fewshot: int | None = None,
                apply_chat_template: bool = False,
                confirm_run_unsafe_code: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model},dtype=bfloat16",
        "--tasks", ",".join(tasks),
        "--batch_size", str(batch_size),
        "--output_path", str(out_dir),
    ]
    if num_fewshot is not None:
        # Overrides every task to the same shot count. Omit to let each task
        # use its own canonical default (MMLU=5, GSM8K=8, HellaSwag=10, ARC=25,
        # HumanEval=0, TruthfulQA=0).
        cmd += ["--num_fewshot", str(num_fewshot)]
    if apply_chat_template:
        cmd.append("--apply_chat_template")
    if confirm_run_unsafe_code:
        # Required by lm-eval to run tasks that execute generated code
        # (humaneval pass@1). Container is the sandbox boundary.
        cmd.append("--confirm_run_unsafe_code")
    print(f"[eval] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    # lm-eval writes a nested results file; grab the most recent.
    results = sorted(out_dir.glob("**/results_*.json"), key=lambda p: p.stat().st_mtime)
    if not results:
        raise RuntimeError(f"no lm-eval results JSON found under {out_dir}")
    return results[-1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   help="HF model id or local checkpoint path")
    p.add_argument("--tasks", required=True,
                   help="Comma-separated MMLU subject task names "
                        "(e.g. mmlu_high_school_mathematics)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-fewshot", type=int, default=None,
                   help="Override shot count for ALL tasks. Omit to use each "
                        "task's canonical default (recommended for the V2 suite).")
    p.add_argument("--label", default="model",
                   help="Short label for this run (used in output filename)")
    p.add_argument("--apply-chat-template", action="store_true",
                   help="Wrap prompts in the model's chat template before "
                        "scoring (recommended for instruction-tuned + SFT models)")
    p.add_argument("--confirm-run-unsafe-code", action="store_true",
                   help="Pass --confirm_run_unsafe_code to lm_eval. Required "
                        "for humaneval (pass@1 executes generated code).")
    args = p.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_dir = Path(args.out_dir) / args.label

    results_path = run_lm_eval(
        model=args.model,
        tasks=tasks,
        out_dir=out_dir,
        batch_size=args.batch_size,
        num_fewshot=args.num_fewshot,
        apply_chat_template=args.apply_chat_template,
        confirm_run_unsafe_code=args.confirm_run_unsafe_code,
    )
    print(f"[eval] results -> {results_path}")

    # Each lm-eval task reports under a slightly different metric key.
    # Try the common ones in order. Order matters: prefer strict matches,
    # fall back to normalized or flexible variants.
    METRIC_KEYS = [
        "acc,none", "acc",
        "acc_norm,none", "acc_norm",
        "exact_match,strict-match", "exact_match,flexible-extract", "exact_match",
        "pass@1,create_test", "pass@1",
    ]
    STDERR_KEYS = [
        "acc_stderr,none", "acc_stderr",
        "acc_norm_stderr,none", "acc_norm_stderr",
        "exact_match_stderr,strict-match", "exact_match_stderr,flexible-extract",
        "exact_match_stderr",
        "pass@1_stderr,create_test", "pass@1_stderr",
    ]

    def _first_present(d: dict, keys: list[str]):
        for k in keys:
            v = d.get(k)
            if v is not None:
                return k, v
        return None, None

    data = json.loads(results_path.read_text())
    summary = {
        "label": args.label,
        "model": args.model,
        "tasks": {},
    }
    for task_name, task_results in (data.get("results") or {}).items():
        metric_name, acc = _first_present(task_results, METRIC_KEYS)
        _, acc_err = _first_present(task_results, STDERR_KEYS)
        summary["tasks"][task_name] = {
            "acc": acc, "acc_stderr": acc_err, "metric": metric_name,
        }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[eval] summary -> {summary_path}")
    for t, r in summary["tasks"].items():
        acc = r["acc"]
        err = r["acc_stderr"]
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
        err_s = f"{err:.4f}" if isinstance(err, (int, float)) else "n/a"
        print(f"  {t}: {r.get('metric', 'unknown')}={acc_s}  +/-{err_s}")


if __name__ == "__main__":
    main()
