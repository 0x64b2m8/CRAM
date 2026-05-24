import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

from data_loader import DataLoader
from evaluation_utils import add_cost_metrics_to_frame, build_split_suffix, resolve_cost_matrix
from main import run_experiment
from run_multiseed_eval import aggregate_numeric, parse_metric_value


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CONFIG_DIR = RESULTS_DIR / "ablation_configs"


ABLATION_VARIANTS = {
    "Full CRAM": {},
    "Hierarchical Agentic Baseline": {
        "risk_reward_debate": False,
        "memory_module": False,
        "reflector": False,
    },
    "w/o Debate": {"risk_reward_debate": False},
    "w/o Memory": {"memory_module": False},
    "w/o Reflector": {"reflector": False},
    "w/o Fairness Mask": {"fairness_mask": False},
}


def assert_valid_predictions(export_path):
    predictions = pd.read_csv(export_path)
    if predictions.empty:
        raise RuntimeError(f"No predictions were exported by CRAM: {export_path}")

    if "Predicted" not in predictions.columns or predictions["Predicted"].dropna().empty:
        raise RuntimeError(f"CRAM exported no valid prediction labels: {export_path}")

    rationale_col = predictions.get("Manager_Rationale")
    if rationale_col is not None:
        failed = rationale_col.astype(str).str.contains("ERROR: LLM Query Failed", regex=False, na=False)
        if failed.any():
            raise RuntimeError(
                f"LLM failures detected in {int(failed.sum())}/{len(predictions)} exported rationales: {export_path}"
            )


def build_variant_config(base_config, dataset, seed, variant_updates, max_test_samples, max_prewarm_samples):
    config = deepcopy(base_config)
    config.setdefault("evaluation", {})["target_dataset"] = dataset
    config["evaluation"]["split_seed"] = seed
    config.setdefault("ablation", {})

    # Make the default explicit so generated configs document the actual variant.
    config["ablation"].setdefault("data_team", True)
    config["ablation"].setdefault("risk_analysis_team", True)
    config["ablation"].setdefault("reward_team", True)
    config["ablation"].setdefault("risk_reward_debate", True)
    config["ablation"].setdefault("manager", True)
    config["ablation"].setdefault("reflector", True)
    config["ablation"].setdefault("memory_module", True)
    config["ablation"].setdefault("fairness_mask", True)
    config["ablation"].update(variant_updates)

    if max_test_samples is not None:
        config.setdefault("runtime", {})["max_test_samples"] = max_test_samples
    if max_prewarm_samples is not None:
        config.setdefault("runtime", {})["max_prewarm_samples"] = max_prewarm_samples
    return config


def write_variant_config(config, dataset, seed, variant_name):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    safe_variant = variant_name.lower().replace("/", "without").replace(" ", "_")
    path = CONFIG_DIR / f"{dataset}_{safe_variant}_seed{seed}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def run_variant(dataset, config_path, variant_name, config):
    loader = DataLoader(str(config_path))
    result = run_experiment(config, loader, max_samples=config.get("runtime", {}).get("max_test_samples"))
    assert_valid_predictions(result["export_path"])

    row = {
        "Method": variant_name,
        "Split Seed": result["split_seed"],
        "Predictions File": result["export_path"],
        "Log File": result["log_path"],
        "Split Mode": result.get("split_meta", {}).get("split_mode"),
        "Test Size": result.get("split_meta", {}).get("test_size"),
        "Temporal Column": result.get("split_meta", {}).get("temporal_column"),
        "Dataset": dataset,
    }
    for key, value in result["metrics"].items():
        row[key] = parse_metric_value(value)
    return row


def main():
    parser = argparse.ArgumentParser(description="Run CRAM component ablations on aligned splits.")
    parser.add_argument("dataset", help="Target dataset key, e.g. dataset_B")
    parser.add_argument(
        "config_path",
        nargs="?",
        default="config.yaml",
        help="Base YAML config path",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated split seeds")
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma-separated variant names, or 'all'. Available: " + ", ".join(ABLATION_VARIANTS),
    )
    parser.add_argument("--max-test-samples", type=int, default=None, help="Cap test samples for smoke/cost control")
    parser.add_argument("--max-prewarm-samples", type=int, default=None, help="Cap training prewarm samples")
    parser.add_argument(
        "--output-tag",
        default="",
        help="Optional suffix for raw/summary output filenames so multiple ablation jobs can run in parallel.",
    )
    args = parser.parse_args()

    with open(args.config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.variants.strip().lower() == "all":
        selected_variants = list(ABLATION_VARIANTS)
    else:
        requested = [x.strip() for x in args.variants.split(",") if x.strip()]
        unknown = [name for name in requested if name not in ABLATION_VARIANTS]
        if unknown:
            raise ValueError(f"Unknown variants: {unknown}")
        selected_variants = requested

    rows = []
    for seed in seeds:
        for variant_name in selected_variants:
            config = build_variant_config(
                base_config,
                args.dataset,
                seed,
                ABLATION_VARIANTS[variant_name],
                args.max_test_samples,
                args.max_prewarm_samples,
            )
            variant_config_path = write_variant_config(config, args.dataset, seed, variant_name)
            rows.append(run_variant(args.dataset, variant_config_path, variant_name, config))

    raw_df = pd.DataFrame(rows)
    raw_df = add_cost_metrics_to_frame(raw_df, cost_matrix=resolve_cost_matrix(base_config))
    split_hint = {
        "split_mode": base_config.get("evaluation", {}).get("split_mode", "stratified_random"),
        "split_seed": base_config.get("evaluation", {}).get("split_seed", 0),
        "test_size": base_config.get("evaluation", {}).get("test_size", 0.3),
        "temporal_column": base_config.get("evaluation", {}).get("temporal_column"),
    }
    split_suffix = build_split_suffix(split_hint)
    tag_suffix = ""
    if args.output_tag:
        safe_tag = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in args.output_tag.strip())
        if safe_tag:
            tag_suffix = f"_{safe_tag}"

    raw_path = RESULTS_DIR / f"ablation_{args.dataset}{split_suffix}{tag_suffix}_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    metric_cols = [
        col for col in raw_df.columns
        if col not in {
            "Method", "Split Seed", "Predictions File", "Log File", "Split Mode",
            "Test Size", "Temporal Column", "Dataset",
        }
    ]
    summary_df = aggregate_numeric(raw_df, ["Method"], metric_cols)
    summary_path = RESULTS_DIR / f"ablation_{args.dataset}{split_suffix}{tag_suffix}_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Raw ablation results written to {raw_path}")
    print(f"Summary written to {summary_path}")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
