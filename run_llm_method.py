import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

from baselines import LLMBaselines
from data_loader import DataLoader
from evaluation_utils import (
    build_split_suffix,
    format_split_description,
    make_evaluation_split,
    resolve_cost_matrix,
)
from main import calculate_metrics
from run_baselines import build_few_shot_examples
from run_multiseed_eval import parse_metric_value
from llm_runner_utils import build_llm_agent, format_duration, save_predictions


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

METHOD_SLUGS = {
    "Zero-Shot": "zero_shot",
    "Few-Shot": "few_shot",
    "Chain-of-Thought (CoT)": "cot",
    "Single-Agent Multi-Prompt": "multi_prompt",
}


def method_slug(method_name):
    return METHOD_SLUGS.get(method_name, method_name.lower().replace(" ", "_").replace("/", "_"))


def setup_logger(dataset, method_name, seed, split_suffix, console_trace=True):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_suffix = split_suffix.strip("_") or "default_split"
    log_path = LOGS_DIR / f"llm_trace_{method_slug(method_name)}_{dataset}_{safe_suffix}_seed{seed}_{timestamp}.log"

    logger = logging.getLogger(f"llm_trace.{method_slug(method_name)}.{dataset}.seed{seed}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if console_trace:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    logger.info("LLM trace log started: %s", log_path)
    return logger, log_path


def log_case_trace(
    logger,
    *,
    dataset,
    method,
    model,
    split_seed,
    test_size,
    order,
    applicant_id,
    ground_truth,
    prompt,
    profile_text,
    raw_response,
    prediction,
    elapsed_case,
    progress_line,
):
    decision_text = "REJECT" if int(prediction) == 1 else "APPROVE"
    logger.info(
        "\n"
        "================ LLM CASE TRACE ================\n"
        "Dataset: %s\n"
        "Method: %s\n"
        "Model: %s\n"
        "Split seed: %s\n"
        "Test size: %s\n"
        "Order: %s\n"
        "Applicant ID: %s\n"
        "Ground truth: %s\n"
        "Parsed prediction: %s (%s)\n"
        "Case elapsed: %s\n"
        "Progress: %s\n"
        "\n"
        "--- SYSTEM PROMPT ---\n"
        "%s\n"
        "\n"
        "--- APPLICANT PROFILE INPUT ---\n"
        "%s\n"
        "\n"
        "--- RAW LLM RESPONSE ---\n"
        "%s\n"
        "=================================================\n",
        dataset,
        method,
        model,
        split_seed,
        test_size,
        order,
        applicant_id,
        ground_truth,
        prediction,
        decision_text,
        format_duration(elapsed_case),
        progress_line,
        prompt.rstrip(),
        profile_text.rstrip(),
        str(raw_response).rstrip(),
    )


def method_to_predictor(llm_base, method_name):
    if method_name == "Zero-Shot":
        return llm_base.zero_shot_predict
    if method_name == "Few-Shot":
        return llm_base.few_shot_predict
    if method_name == "Chain-of-Thought (CoT)":
        return llm_base.cot_predict
    if method_name == "Single-Agent Multi-Prompt":
        return llm_base.multi_prompt_predict
    raise ValueError(f"Unsupported method: {method_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Run a single LLM baseline for one split seed with per-case trace logging."
    )
    parser.add_argument("dataset", help="Dataset key defined in the YAML config.")
    parser.add_argument(
        "--method",
        required=True,
        choices=["Zero-Shot", "Few-Shot", "Chain-of-Thought (CoT)", "Single-Agent Multi-Prompt"],
        help="LLM baseline method to run.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Config containing full dataset_A/B/C definitions.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Outer split seed.")
    parser.add_argument("--test-size", type=float, default=0.4, help="Holdout fraction.")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing partial predictions.")
    parser.add_argument(
        "--no-trace-console",
        action="store_true",
        help="Write per-case trace logs to file only and keep the terminal quieter.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.dataset not in config.get("datasets", {}):
        available = ", ".join(sorted(config.get("datasets", {}).keys()))
        raise ValueError(
            f"Dataset '{args.dataset}' not found in {args.config}. "
            f"Available datasets: {available}"
        )

    config.setdefault("evaluation", {})["target_dataset"] = args.dataset
    config["evaluation"]["split_mode"] = "stratified_random"
    config["evaluation"]["split_seed"] = args.seed
    config["evaluation"]["test_size"] = args.test_size

    loader = DataLoader(args.config)
    loader.config = config
    loader.dataset_config = config.get("datasets", {})
    df = loader.load_dataset(args.dataset)
    if df is None:
        raise RuntimeError(f"Failed to load dataset: {args.dataset}")

    dataset_info = config.get("datasets", {}).get(args.dataset, {})
    train_pos, test_pos, split_meta = make_evaluation_split(df, config, dataset_info=dataset_info)
    train_count, test_count = len(train_pos), len(test_pos)
    split_suffix = build_split_suffix(split_meta)

    logger, trace_log_path = setup_logger(
        args.dataset,
        args.method,
        args.seed,
        split_suffix,
        console_trace=not args.no_trace_console,
    )
    logger.info(
        "Run config | dataset=%s | method=%s | model=%s | config=%s",
        args.dataset,
        args.method,
        config["agent_params"]["model"],
        args.config,
    )
    logger.info("%s", format_split_description(split_meta, train_count, test_count))

    test_data = []
    for order, pos in enumerate(test_pos):
        item = loader.get_applicant_data(int(pos))
        if item is not None:
            item["order"] = order
            test_data.append(item)

    method_slug_name = method_slug(args.method)
    predictions_path = RESULTS_DIR / f"{method_slug_name}_predictions_{args.dataset}{split_suffix}.csv"
    summary_path = RESULTS_DIR / f"{method_slug_name}_metrics_{args.dataset}{split_suffix}.csv"

    rows = []
    completed = set()
    if predictions_path.exists() and not args.overwrite:
        existing = pd.read_csv(predictions_path)
        if not existing.empty and "applicant_id" in existing.columns:
            current_model = config["agent_params"]["model"]
            if "model" not in existing.columns:
                raise RuntimeError(
                    f"Existing predictions in {predictions_path} do not record a model. "
                    f"Use --overwrite to rerun cleanly with {current_model}."
                )
            if "method" not in existing.columns:
                raise RuntimeError(
                    f"Existing predictions in {predictions_path} do not record a method. "
                    f"Use --overwrite to rerun cleanly."
                )
            existing_models = set(existing["model"].dropna().astype(str).unique())
            existing_methods = set(existing["method"].dropna().astype(str).unique())
            if existing_models != {current_model} or existing_methods != {args.method}:
                raise RuntimeError(
                    f"Existing predictions in {predictions_path} were produced by method={sorted(existing_methods)} "
                    f"and model={sorted(existing_models)}, but current run wants method={args.method} "
                    f"and model={current_model}. Use --overwrite to avoid mixing outputs."
                )
            rows = existing.to_dict("records")
            completed = set(existing["applicant_id"].astype(int).tolist())
            print(f"Resuming from {predictions_path}: {len(completed)} completed.", flush=True)
            logger.info("Resuming from %s: %s completed.", predictions_path, len(completed))

    few_shot_examples = None
    if args.method == "Few-Shot":
        baseline_df = loader.get_baseline_dataframe(mask_sensitive=loader.is_fairness_mask_enabled())
        train_df = baseline_df.iloc[train_pos].copy()
        few_shot_examples = build_few_shot_examples(loader, train_df, random_state=args.seed)

    llm_base = LLMBaselines(build_llm_agent(config), few_shot_examples=few_shot_examples)
    predictor = method_to_predictor(llm_base, args.method)
    run_start = time.time()
    completed_at_start = len(completed)
    total_cases = len(test_data)
    remaining_at_start = total_cases - completed_at_start
    run_plan = (
        f"LLM run plan: dataset={args.dataset}, method={args.method}, seed={args.seed}, "
        f"total_test={total_cases}, completed={completed_at_start}, remaining={remaining_at_start}. "
        "ETA will appear after the first new prediction."
    )
    print(run_plan, flush=True)
    logger.info("%s", run_plan)

    for item in test_data:
        applicant_id = int(item["applicant_id"])
        if applicant_id in completed:
            continue

        case_start = time.time()
        pred = None
        raw_response = None
        max_case_attempts = 12
        for attempt in range(1, max_case_attempts + 1):
            try:
                pred, raw_response = predictor(item["profile_text"], return_response=True)
                raw_response_text = str(raw_response).strip()
                if raw_response_text.startswith("ERROR:"):
                    raise RuntimeError(raw_response_text)
                break
            except Exception as exc:
                raw_response = f"ERROR: predictor exception on attempt {attempt}/{max_case_attempts}: {exc}"
                logger.exception(
                    "Predictor failed for applicant_id=%s on attempt %s/%s; retrying same case.",
                    applicant_id,
                    attempt,
                    max_case_attempts,
                )
                if attempt >= max_case_attempts:
                    log_case_trace(
                        logger,
                        dataset=args.dataset,
                        method=args.method,
                        model=config["agent_params"]["model"],
                        split_seed=args.seed,
                        test_size=args.test_size,
                        order=item["order"],
                        applicant_id=applicant_id,
                        ground_truth=int(item["ground_truth"]),
                        prompt=llm_base.get_prompt_for_method(args.method),
                        profile_text=item["profile_text"],
                        raw_response=raw_response,
                        prediction="ERROR",
                        elapsed_case=time.time() - case_start,
                        progress_line="ABORTED AFTER PREDICTOR RETRIES",
                    )
                    raise RuntimeError(f"Predictor failed after retries on applicant_id={applicant_id}: {exc}") from exc
                wait_seconds = min(60, 5 * attempt)
                print(
                    f"[LLM Retry] applicant_id={applicant_id} attempt {attempt}/{max_case_attempts} failed: {exc}. "
                    f"Retrying same case after {wait_seconds}s...",
                    flush=True,
                )
                time.sleep(wait_seconds)

        pred = int(pred)
        raw_response_text = str(raw_response).strip()
        if raw_response_text.startswith("ERROR:"):
            logger.error(
                "LLM returned an error response for applicant_id=%s. Input and raw error have been logged; aborting to avoid saving a fake prediction.",
                applicant_id,
            )
            log_case_trace(
                logger,
                dataset=args.dataset,
                method=args.method,
                model=config["agent_params"]["model"],
                split_seed=args.seed,
                test_size=args.test_size,
                order=item["order"],
                applicant_id=applicant_id,
                ground_truth=int(item["ground_truth"]),
                prompt=llm_base.get_prompt_for_method(args.method),
                profile_text=item["profile_text"],
                raw_response=raw_response,
                prediction=pred,
                elapsed_case=time.time() - case_start,
                progress_line="ABORTED ON ERROR",
            )
            raise RuntimeError(f"LLM error on applicant_id={applicant_id}: {raw_response_text}")

        rows.append(
            {
                "dataset": args.dataset,
                "method": args.method,
                "model": config["agent_params"]["model"],
                "split_seed": args.seed,
                "test_size": args.test_size,
                "order": item["order"],
                "applicant_id": applicant_id,
                "ground_truth": int(item["ground_truth"]),
                "prediction": pred,
                "decision": "REJECT" if pred == 1 else "APPROVE",
            }
        )
        completed.add(applicant_id)
        save_predictions(predictions_path, rows)

        elapsed = time.time() - run_start
        newly_done = max(1, len(completed) - completed_at_start)
        avg_seconds = elapsed / newly_done
        remaining = max(0, total_cases - len(completed))
        eta_seconds = avg_seconds * remaining
        finish_at = datetime.now() + timedelta(seconds=eta_seconds)
        progress_line = (
            f"Processed {len(completed)}/{total_cases} -> {predictions_path} | "
            f"elapsed={format_duration(elapsed)} | avg={avg_seconds:.1f}s/case | "
            f"ETA={format_duration(eta_seconds)} | finish~{finish_at.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        print(progress_line, flush=True)
        logger.info("%s", progress_line)
        log_case_trace(
            logger,
            dataset=args.dataset,
            method=args.method,
            model=config["agent_params"]["model"],
            split_seed=args.seed,
            test_size=args.test_size,
            order=item["order"],
            applicant_id=applicant_id,
            ground_truth=int(item["ground_truth"]),
            prompt=llm_base.get_prompt_for_method(args.method),
            profile_text=item["profile_text"],
            raw_response=raw_response,
            prediction=pred,
            elapsed_case=time.time() - case_start,
            progress_line=progress_line,
        )

    pred_df = save_predictions(predictions_path, rows)
    expected_ids = [int(item["applicant_id"]) for item in test_data]
    pred_df = pred_df[pred_df["applicant_id"].astype(int).isin(expected_ids)].copy()
    pred_df = pred_df.drop_duplicates(subset=["applicant_id"], keep="last")

    if len(pred_df) != len(test_data):
        raise RuntimeError(
            f"Incomplete predictions: {len(pred_df)}/{len(test_data)}. Rerun the same command to resume."
        )

    pred_by_id = {
        int(row["applicant_id"]): int(row["prediction"])
        for _, row in pred_df.iterrows()
    }
    y_true = [int(item["ground_truth"]) for item in test_data]
    y_pred = [pred_by_id[int(item["applicant_id"])] for item in test_data]

    metrics = calculate_metrics(
        y_true,
        y_pred,
        [{}] * len(y_true),
        {},
        cost_matrix=resolve_cost_matrix(config),
    )
    row = {
        "Method": args.method,
        "Dataset": args.dataset,
        "Model": config["agent_params"]["model"],
        "Split Seed": args.seed,
        "Split Mode": split_meta.get("split_mode"),
        "Test Size": split_meta.get("test_size"),
        "Train Count": train_count,
        "Test Count": test_count,
        "Predictions File": str(predictions_path),
        "Trace Log File": str(trace_log_path),
    }
    for key, value in metrics.items():
        row[key] = parse_metric_value(value)

    summary_df = pd.DataFrame([row])
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary written to {summary_path}", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    logger.info("Summary written to %s", summary_path)
    logger.info("\n%s", summary_df.to_string(index=False))
    logger.info("Trace log written to %s", trace_log_path)


if __name__ == "__main__":
    main()
