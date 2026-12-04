"""Run lm-evaluation-harness benchmarks on a HybridLM checkpoint.

Usage:
    # Quick HPO evaluation (tier 1: ~5 min)
    .venv/bin/python scripts/lm_eval_bench.py \
        --config configs/base_small.yaml \
        --checkpoint checkpoints/best.pt \
        --tasks lambada_openai,piqa

    # Standard evaluation (tier 2: ~15 min)
    .venv/bin/python scripts/lm_eval_bench.py \
        --config configs/base_small.yaml \
        --checkpoint checkpoints/best.pt \
        --tasks hellaswag,piqa,arc_easy,lambada_openai,winogrande

    # Full evaluation (tier 3: ~30-60 min)
    .venv/bin/python scripts/lm_eval_bench.py \
        --config configs/base_small.yaml \
        --checkpoint checkpoints/best.pt \
        --tasks hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai \
        --log-wandb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


TIER1_TASKS = "lambada_openai,piqa"
TIER2_TASKS = "lambada_openai,piqa,hellaswag,arc_easy"
TIER3_TASKS = "hellaswag,piqa,winogrande,arc_easy,arc_challenge,lambada_openai"


def main():
    parser = argparse.ArgumentParser(description="Benchmark HybridLM with lm-evaluation-harness")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tasks", type=str, default=None,
                        help="Comma-separated task names (default: tier 2)")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3], default=None,
                        help="Use predefined task tier (1=quick, 2=standard, 3=full)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None, help="Save results JSON to this path")
    parser.add_argument("--log-wandb", action="store_true", help="Log results to wandb")
    parser.add_argument("--wandb-project", type=str, default="hybrid-lm-eval")
    parser.add_argument("--num-fewshot", type=int, default=0, help="Number of few-shot examples")
    args = parser.parse_args()

    # Resolve tasks
    if args.tasks is not None:
        tasks = args.tasks
    elif args.tier == 1:
        tasks = TIER1_TASKS
    elif args.tier == 3:
        tasks = TIER3_TASKS
    else:
        tasks = TIER2_TASKS

    task_list = tasks.split(",")
    print(f"Tasks: {task_list}")
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print()

    try:
        import lm_eval
    except ImportError:
        print("lm-evaluation-harness not installed. Install with:")
        print("  uv pip install --python .venv/bin/python lm-eval")
        sys.exit(1)

    # Register our adapter
    import evaluation.lm_eval_adapter  # noqa: F401

    from lm_eval import evaluator

    results = evaluator.simple_evaluate(
        model="hybrid-lm",
        model_args=f"config_path={args.config},checkpoint_path={args.checkpoint},device={args.device},batch_size={args.batch_size}",
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        device=args.device if args.device != "auto" else None,
    )

    # Print results
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)

    task_results = {}
    for task_name, task_data in results["results"].items():
        print(f"\n  {task_name}:")
        for metric_name, value in task_data.items():
            if metric_name.endswith(",none") or metric_name.endswith("_stderr,none"):
                clean_name = metric_name.replace(",none", "")
                if isinstance(value, float):
                    print(f"    {clean_name}: {value:.4f}")
                    task_results[f"{task_name}/{clean_name}"] = value

    # Compute average accuracy across tasks
    acc_values = [v for k, v in task_results.items() if "acc" in k and "stderr" not in k and "norm" not in k]
    if acc_values:
        avg_acc = sum(acc_values) / len(acc_values)
        print(f"\n  Average accuracy: {avg_acc:.4f} ({avg_acc*100:.1f}%)")
        task_results["average_accuracy"] = avg_acc

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({"config": args.config, "checkpoint": args.checkpoint,
                        "tasks": task_list, "metrics": task_results}, f, indent=2)
        print(f"\nResults saved to {args.output}")

    # Log to wandb
    if args.log_wandb:
        try:
            import wandb
            from model.config import ModelConfig
            cfg = ModelConfig.from_yaml(args.config)
            wandb.init(
                project=args.wandb_project,
                name=f"eval_{cfg.layer_pattern}_{cfg.d_model}d",
                config=cfg.to_dict(),
                tags=["eval"] + task_list,
            )
            wandb.log(task_results)
            wandb.finish()
            print("Results logged to wandb")
        except ImportError:
            print("wandb not available, skipping")


if __name__ == "__main__":
    main()
