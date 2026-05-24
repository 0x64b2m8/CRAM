import argparse
from pathlib import Path

import pandas as pd
import yaml

from baselines import TraditionalBaselines
from data_loader import DataLoader
from evaluation_utils import make_evaluation_split, resolve_cost_matrix
from main import calculate_metrics
from run_multiseed_eval import aggregate_numeric, parse_metric_value


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SELECTED_MODELS = ["Logistic_Regression", "SVM", "Neural_Network"]


def run_one_dataset_seed(dataset, config_path, seed, test_size):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config.setdefault("evaluation", {})["target_dataset"] = dataset
    config["evaluation"]["split_mode"] = "stratified_random"
    config["evaluation"]["split_seed"] = seed
    config["evaluation"]["test_size"] = test_size

    loader = DataLoader(config_path)
    df = loader.load_dataset(dataset)
    if df is None:
        raise RuntimeError(f"Failed to load dataset: {dataset}")

    baseline_df = loader.get_baseline_dataframe(mask_sensitive=loader.is_fairness_mask_enabled())
    dataset_info = config.get("datasets", {}).get(dataset, {})
    train_pos, test_pos, split_meta = make_evaluation_split(df, config, dataset_info=dataset_info)
    train_df = baseline_df.iloc[train_pos].copy()
    test_df = baseline_df.iloc[test_pos].copy()

    models = TraditionalBaselines(random_state=seed, selected_models=SELECTED_MODELS)
    models.train_all(train_df, verbose=False)
    ml_results = models.evaluate_all(test_df)

    rows = []
    cost_matrix = resolve_cost_matrix(config)
    for method, result in ml_results.items():
        metrics = calculate_metrics(
            result["y_true"],
            result["y_pred"],
            [{}] * len(result["y_true"]),
            {},
            cost_matrix=cost_matrix,
        )
        row = {
            "Dataset": dataset,
            "Method": method,
            "Split Seed": seed,
            "Split Mode": split_meta.get("split_mode"),
            "Test Size": split_meta.get("test_size"),
            "Train Count": len(train_df),
            "Test Count": len(test_df),
        }
        for key, value in metrics.items():
            row[key] = parse_metric_value(value)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Run repeated classical LR/SVM/NN baselines."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Base YAML config path.",
    )
    parser.add_argument(
        "--datasets",
        default="dataset_A,dataset_B,dataset_C",
        help="Comma-separated dataset keys.",
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4",
        help="Comma-separated split seeds.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.4,
        help="Stratified holdout fraction.",
    )
    parser.add_argument(
        "--tag",
        default="lr_svm_nn_main",
        help="Output filename tag.",
    )
    args = parser.parse_args()

    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    raw_rows = []
    total_jobs = len(datasets) * len(seeds)
    completed = 0
    for dataset in datasets:
        for seed in seeds:
            completed += 1
            print(f"[{completed}/{total_jobs}] Running {dataset} seed={seed}...")
            raw_rows.extend(run_one_dataset_seed(dataset, args.config, seed, args.test_size))

    raw_df = pd.DataFrame(raw_rows)
    raw_path = RESULTS_DIR / f"classical_lr_svm_nn_{args.tag}_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    metric_cols = [
        col for col in raw_df.columns
        if col not in {
            "Dataset",
            "Method",
            "Split Seed",
            "Split Mode",
            "Test Size",
            "Train Count",
            "Test Count",
        }
    ]
    summary_df = aggregate_numeric(raw_df, ["Dataset", "Method"], metric_cols)
    summary_path = RESULTS_DIR / f"classical_lr_svm_nn_{args.tag}_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Raw results written to {raw_path}")
    print(f"Summary written to {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
