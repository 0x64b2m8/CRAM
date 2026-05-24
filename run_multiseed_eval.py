import argparse
from pathlib import Path

import pandas as pd
import yaml

from data_loader import DataLoader
from evaluation_utils import add_cost_metrics_to_frame, build_split_suffix, resolve_cost_matrix
from main import run_experiment
from run_baselines import evaluate_baselines


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
PERCENT_SCALE = 10 ** 2


def parse_metric_value(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None

    if "%" in text:
        try:
            return float(text.replace("%", "").strip())
        except ValueError:
            return None

    token = text.split()[0]
    try:
        return float(token)
    except ValueError:
        return None


def aggregate_numeric(long_df, group_cols, metric_cols):
    rows = []
    for keys, group in long_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["Runs"] = len(group)
        for metric in metric_cols:
            numeric = pd.to_numeric(group[metric], errors="coerce").dropna()
            if len(numeric) == 0:
                continue
            row[f"{metric} Mean"] = numeric.mean()
            row[f"{metric} Std"] = numeric.std(ddof=0) if len(numeric) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def format_seed_tag(seeds):
    if not seeds:
        return "none"
    if len(seeds) > 1 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}to{seeds[-1]}"
    return "_".join(str(seed) for seed in seeds)


def run_cram_for_seed(
    dataset,
    config_path,
    split_seed,
    max_test_samples=None,
    max_prewarm_samples=None,
    batch_size=None,
):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config.setdefault("evaluation", {})["target_dataset"] = dataset
    config["evaluation"]["split_seed"] = split_seed

    if max_test_samples is not None:
        config.setdefault("runtime", {})["max_test_samples"] = max_test_samples
    if max_prewarm_samples is not None:
        config.setdefault("runtime", {})["max_prewarm_samples"] = max_prewarm_samples
    if batch_size is not None:
        config.setdefault("runtime", {})["batch_size"] = batch_size

    loader = DataLoader(config_path)
    result = run_experiment(config, loader, max_samples=max_test_samples)

    row = {
        "Method": "CRAM",
        "Split Seed": split_seed,
        "Predictions File": result["export_path"],
        "Log File": result["log_path"],
        "Split Mode": result.get("split_meta", {}).get("split_mode"),
        "Test Size": result.get("split_meta", {}).get("test_size"),
        "Temporal Column": result.get("split_meta", {}).get("temporal_column"),
    }
    for key, value in result["metrics"].items():
        row[key] = parse_metric_value(value)
    return row


def run_baselines_for_seed(dataset, config_path, split_seed):
    return run_baselines_for_seed_with_methods(dataset, config_path, split_seed, llm_methods=None)


def run_baselines_for_seed_with_methods(dataset, config_path, split_seed, llm_methods=None):
    summary_df, export_path = evaluate_baselines(
        config_path=config_path,
        target_dataset_override=dataset,
        split_seed_override=split_seed,
        llm_method_names=llm_methods,
    )
    split_meta = summary_df.attrs.get("split_meta", {})

    rows = []
    for method, record in summary_df.iterrows():
        row = {
            "Method": method,
            "Split Seed": split_seed,
            "Baseline CSV": export_path,
            "Split Mode": split_meta.get("split_mode"),
            "Test Size": split_meta.get("test_size"),
            "Temporal Column": split_meta.get("temporal_column"),
        }
        for key, value in record.items():
            row[key] = parse_metric_value(value)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run repeated split evaluation for CRAM and/or baselines.")
    parser.add_argument("dataset", help="Target dataset key, e.g. dataset_B")
    parser.add_argument(
        "config_path",
        nargs="?",
        default="config.yaml",
        help="YAML config path (default: config.yaml)",
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4",
        help="Comma-separated split seeds, e.g. 0,1,2,3,4",
    )
    parser.add_argument(
        "--mode",
        choices=["cram", "baselines", "both"],
        default="both",
        help="Which evaluations to run",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional cap on CRAM test samples for smoke runs",
    )
    parser.add_argument(
        "--max-prewarm-samples",
        type=int,
        default=None,
        help="Optional cap on CRAM training prewarm samples for smoke runs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override CRAM per-phase case concurrency without editing the YAML config.",
    )
    parser.add_argument(
        "--llm-methods",
        default=None,
        help="Optional comma-separated subset of LLM baseline methods to run, e.g. 'Zero-Shot,Few-Shot'",
    )
    args = parser.parse_args()
    with open(args.config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    llm_method_names = None
    if args.llm_methods:
        llm_method_names = [x.strip() for x in args.llm_methods.split(",") if x.strip()]

    raw_rows = []
    for seed in seeds:
        if args.mode in {"baselines", "both"}:
            raw_rows.extend(
                run_baselines_for_seed_with_methods(
                    args.dataset,
                    args.config_path,
                    seed,
                    llm_methods=llm_method_names,
                )
            )
        if args.mode in {"cram", "both"}:
            raw_rows.append(
                run_cram_for_seed(
                    args.dataset,
                    args.config_path,
                    seed,
                    max_test_samples=args.max_test_samples,
                    max_prewarm_samples=args.max_prewarm_samples,
                    batch_size=args.batch_size,
                )
            )

    raw_df = pd.DataFrame(raw_rows)
    raw_df = add_cost_metrics_to_frame(raw_df, cost_matrix=resolve_cost_matrix(base_config))
    split_hint = {
        "split_mode": base_config.get("evaluation", {}).get("split_mode", "stratified_random"),
        "split_seed": seeds[0] if len(seeds) == 1 else base_config.get("evaluation", {}).get("split_seed", 42),
        "test_size": base_config.get("evaluation", {}).get("test_size", 0.3),
        "temporal_column": base_config.get("evaluation", {}).get("temporal_column"),
    }
    if len(seeds) > 1 and split_hint["split_mode"] == "stratified_random":
        test_pct = int(round(split_hint["test_size"] * PERCENT_SCALE))
        split_suffix = f"_{split_hint['split_mode']}_seeds{format_seed_tag(seeds)}_test{test_pct}"
    else:
        split_suffix = build_split_suffix(split_hint)
    raw_path = RESULTS_DIR / f"multiseed_{args.dataset}_{args.mode}{split_suffix}_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    metric_cols = [
        col for col in raw_df.columns
        if col not in {
            "Method", "Split Seed", "Predictions File", "Log File", "Baseline CSV",
            "Split Mode", "Test Size", "Temporal Column",
        }
    ]
    summary_df = aggregate_numeric(raw_df, ["Method"], metric_cols)
    summary_path = RESULTS_DIR / f"multiseed_{args.dataset}_{args.mode}{split_suffix}_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Raw results written to {raw_path}")
    print(f"Summary written to {summary_path}")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
