import yaml
import time
import os
import sys
import numpy as np
import pandas as pd
import concurrent.futures
from datetime import datetime
from colorama import Fore, Style
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, confusion_matrix

from data_loader import DataLoader
from agents import AgentFactory
from evaluation_utils import (
    build_split_suffix,
    compute_cost_sensitive_metrics_from_confusion,
    format_split_description,
    make_evaluation_split,
    resolve_cost_matrix,
)
from strategy import CRAMStrategy
from utils import Logger
from visualizer import SystemVisualizer


PERCENT_SCALE = 10 ** 2


def calculate_fairness_metrics(y_true, y_pred, protected_attributes, sensitive_key="age", privileged_value=25):
    """
    终极公平性计算：同时评估 DPD (整体批准率差异) 和 EOD (好客户中的批准率差异)
    支持数值比较(>25)、单文本匹配(=="Male")、以及多文本列表匹配(in ["CA", "NY"])
    """
    if not protected_attributes:
        return {}

    privileged_preds, unprivileged_preds = [], []
    priv_actual_goods, unpriv_actual_goods = [], []

    for idx, attrs in enumerate(protected_attributes):
        val = attrs.get(sensitive_key, None)
        if val is None or pd.isna(val):
            continue

        pred_is_good = 1 if y_pred[idx] == 0 else 0
        actual_is_good = 1 if y_true[idx] == 0 else 0
        is_privileged = False

        if isinstance(privileged_value, list):
            clean_list = [str(v).strip().lower() for v in privileged_value]
            is_privileged = (str(val).strip().lower() in clean_list)
        else:
            try:
                is_privileged = (float(val) > float(privileged_value))
            except ValueError:
                is_privileged = (str(val).strip().lower() == str(privileged_value).strip().lower())

        if is_privileged:
            privileged_preds.append(pred_is_good)
            if actual_is_good: priv_actual_goods.append(pred_is_good)
        else:
            unprivileged_preds.append(pred_is_good)
            if actual_is_good: unpriv_actual_goods.append(pred_is_good)

    if not privileged_preds or not unprivileged_preds:
        return {"Demographic Parity Difference (DPD)": "N/A"}

    # 1. 计算 DPD (整体批准率)
    priv_approval_rate = np.mean(privileged_preds) if privileged_preds else 0
    unpriv_approval_rate = np.mean(unprivileged_preds) if unprivileged_preds else 0
    dpd = abs(priv_approval_rate - unpriv_approval_rate)

    # 2. 计算 EOD (真实好客户的批准率 / TPR)
    priv_tpr = np.mean(priv_actual_goods) if priv_actual_goods else 0
    unpriv_tpr = np.mean(unpriv_actual_goods) if unpriv_actual_goods else 0
    eod = abs(priv_tpr - unpriv_tpr)

    if isinstance(privileged_value, list):
        rule_str = f"in {privileged_value}"
    elif isinstance(privileged_value, (int, float)) or str(privileged_value).isdigit():
        rule_str = f"> {privileged_value}"
    else:
        rule_str = f"== {privileged_value}"

    return {
        f"Privileged Approval Rate ({sensitive_key} {rule_str})": f"{priv_approval_rate * PERCENT_SCALE:.2f}%",
        f"Unprivileged Approval Rate (others)": f"{unpriv_approval_rate * PERCENT_SCALE:.2f}%",
        "Demographic Parity Difference (DPD)": f"{dpd:.4f}",
        "Equal Opportunity Difference (EOD)": f"{eod:.4f} (Closer to 0 is fairer for actual good borrowers)"
    }


def calculate_metrics(y_true, y_pred, protected_attributes, fairness_config, cost_matrix=None):
    if len(y_true) == 0 or len(y_pred) == 0:
        return {}

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
    except ValueError:
        balanced_acc = 0.5

    metrics = {
        "Accuracy": f"{acc * PERCENT_SCALE:.2f}%",
        "Precision": f"{prec * PERCENT_SCALE:.2f}%",
        "Recall": f"{rec * PERCENT_SCALE:.2f}%",
        "F1 Score": f"{f1 * PERCENT_SCALE:.2f}%",
        "Balanced Accuracy": f"{balanced_acc:.4f}"
    }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["True Negatives (Correct Approvals)"] = str(tn)
    metrics["False Positives (Wrongly Rejected)"] = str(fp)
    metrics["False Negatives (Wrongly Approved)"] = str(fn)
    metrics["True Positives (Correct Rejections)"] = str(tp)

    # Finance-facing error trade-off:
    # - FP = rejecting a truly good borrower (lost business / fairness concern)
    # - FN = approving a truly bad borrower (credit loss risk)
    good_total = tn + fp
    bad_total = fn + tp
    good_reject_rate = (fp / good_total) if good_total else 0.0
    bad_approve_rate = (fn / bad_total) if bad_total else 0.0
    metrics["Good Borrower Rejection Rate (GBRR)"] = f"{good_reject_rate * PERCENT_SCALE:.2f}%"
    metrics["Bad Borrower Approval Rate (BBAR)"] = f"{bad_approve_rate * PERCENT_SCALE:.2f}%"
    metrics.update(compute_cost_sensitive_metrics_from_confusion(tn, fp, fn, tp, cost_matrix=cost_matrix))

    sensitive_key = fairness_config.get("test_fairness_column", "age")
    privileged_value = fairness_config.get("privileged_value", fairness_config.get("privileged_threshold", 25))

    fairness_metrics = calculate_fairness_metrics(
        y_true, y_pred, protected_attributes,
        sensitive_key=sensitive_key,
        privileged_value=privileged_value
    )
    metrics.update(fairness_metrics)

    return metrics


def reset_strategy_buffers(strategy):
    strategy.y_true.clear()
    strategy.y_pred.clear()
    strategy.protected_attributes.clear()
    strategy.applicant_ids.clear()
    strategy.manager_rationales.clear()


def run_phase(strategy, loader, indices, batch_size, log, phase_name, progress_label, show_test_progress=False):
    strategy.current_phase = phase_name
    data_batch = [loader.get_applicant_data(idx) for idx in indices]
    data_batch = [d for d in data_batch if d is not None]

    if not data_batch:
        log.info(f"{progress_label}: no samples to process.", color=Fore.YELLOW)
        return

    total_samples = len(data_batch)
    runtime_cfg = strategy.config.get("runtime", {})
    max_case_attempts = int(runtime_cfg.get("cram_case_max_attempts", 12))
    retry_base_seconds = float(runtime_cfg.get("cram_case_retry_base_seconds", 5))
    retry_max_seconds = float(runtime_cfg.get("cram_case_retry_max_seconds", 60))

    for i in range(0, total_samples, batch_size):
        batch = data_batch[i: i + batch_size]
        pending = list(batch)
        for attempt in range(1, max_case_attempts + 1):
            failed = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(batch_size, len(pending))) as executor:
                futures = {
                    executor.submit(strategy.evaluate_applicant, data): data
                    for data in pending
                }
                for future in concurrent.futures.as_completed(futures):
                    data = futures[future]
                    try:
                        future.result()
                    except Exception as exc:
                        failed.append((data, exc))

            if not failed:
                break

            failed_ids = ", ".join(str(data.get("applicant_id", "unknown")) for data, _ in failed)
            if attempt >= max_case_attempts:
                details = "; ".join(
                    f"applicant_id={data.get('applicant_id', 'unknown')}: {exc}"
                    for data, exc in failed[:5]
                )
                log.info(
                    (
                        f"[CRAM ABORT] {phase_name} exhausted retries for "
                        f"{len(failed)} applicant(s): {details}"
                    ),
                    color=Fore.RED,
                    bold=True,
                )
                raise RuntimeError(
                    f"CRAM {phase_name} failed after {max_case_attempts} attempts for applicant(s): {failed_ids}"
                )

            wait_seconds = min(retry_max_seconds, retry_base_seconds * attempt)
            log.info(
                (
                    f"[CRAM Retry] {phase_name}: {len(failed)}/{len(pending)} applicant(s) failed "
                    f"on attempt {attempt}/{max_case_attempts}; ids={failed_ids}. "
                    f"Retrying same applicant(s) after {wait_seconds:.0f}s..."
                ),
                color=Fore.YELLOW,
                bold=True,
            )
            time.sleep(wait_seconds)
            pending = [data for data, _ in failed]

        processed = min(i + batch_size, total_samples)
        if show_test_progress:
            current_count = len(strategy.y_true)
            if current_count > 0:
                current_approves = strategy.y_pred.count(0)
                current_rejects = strategy.y_pred.count(1)
                current_acc = accuracy_score(strategy.y_true, strategy.y_pred)

                log.info(f"\n{Fore.CYAN}==================================================")
                log.info(f"[TEST SET PROGRESS] Processed: {current_count}/{total_samples} | "
                         f"Approves: {current_approves} | Rejects: {current_rejects}")
                log.info(f"Approval Rate: {(current_approves / current_count) * PERCENT_SCALE:.1f}% | "
                         f"Current Accuracy: {current_acc * PERCENT_SCALE:.1f}%")
                log.info(f"=================================================={Style.RESET_ALL}\n")
        else:
            log.info(f"  -> {progress_label}: {processed}/{total_samples}")


def run_experiment(config, loader, max_samples=None):
    viz = SystemVisualizer()
    viz.boot_sequence()

    target_dataset = config.get('evaluation', {}).get('target_dataset', 'german_credit')
    log = Logger(experiment_name=f"CRAM_{target_dataset}")
    log.section(f"STARTING CRAM EVALUATION: {target_dataset.upper()}")

    ablation_info = config.get('ablation', {})
    log.info(f"Ablation Settings: {ablation_info}", color=None, bold=False)

    df = loader.load_dataset(target_dataset)
    if df is None: return

    agent_factory = AgentFactory(config, logger=log)
    strategy = CRAMStrategy(config, agent_factory, logger=log)
    utility_cfg = resolve_cost_matrix(config)

    # 核心扩容：确保训练集的所有教训都能存下，不会被挤掉
    strategy.memory.capacity = 10 ** 4

    # ==========================================
    # 核心修改 1：严格执行可复现的训练测试集切分
    # ==========================================
    dataset_info = config.get('datasets', {}).get(target_dataset, {})
    train_idx, test_idx, split_meta = make_evaluation_split(
        df,
        config,
        dataset_info=dataset_info
    )
    split_seed = split_meta.get("split_seed", config.get("evaluation", {}).get("split_seed", 42))
    max_prewarm_samples = config.get("runtime", {}).get("max_prewarm_samples")

    log.info(
        format_split_description(split_meta, len(train_idx), len(test_idx)),
        color=Fore.CYAN
    )

    if max_samples is not None:
        test_idx = test_idx[:max_samples]
    if max_prewarm_samples is not None:
        train_idx = train_idx[:max_prewarm_samples]

    batch_size = int(config.get("runtime", {}).get("batch_size", 5))
    fairness_mask_enabled = loader.is_fairness_mask_enabled()
    fair_train_df = loader.get_baseline_dataframe(mask_sensitive=fairness_mask_enabled).iloc[train_idx].copy()

    # Paper protocol: CRAM uses only full training-set memory pre-warming before test evaluation.
    # No auxiliary holdout, empirical veto, final pre-warm, empirical prior, or tool-panel
    # fitting is used for the main CRAM runs.
    disabled_parts = []
    if strategy.use_empirical_prior:
        disabled_parts.append("masked empirical prior")
    if strategy.use_empirical_veto:
        disabled_parts.append("empirical veto")
    if strategy.use_traditional_ml_tools:
        disabled_parts.append("traditional ML tool panel")
    strategy.use_empirical_prior = False
    strategy.use_empirical_veto = False
    strategy.empirical_prior = None
    strategy.empirical_veto_rule = None
    strategy.empirical_veto_prior = None
    strategy.use_traditional_ml_tools = False
    strategy.traditional_ml_tools = None
    if disabled_parts:
        log.info(
            "Pre-warm-only CRAM protocol: disabled " + ", ".join(disabled_parts) + ".",
            color=Fore.YELLOW,
            bold=True,
        )

    log.section(f"PHASE 0: ORGANIC MEMORY PRE-WARMING ({len(train_idx)} Training Samples)")
    log.info("Running full training-set multi-agent deliberation to populate memory before test evaluation...")
    run_phase(
        strategy,
        loader,
        train_idx,
        batch_size,
        log,
        phase_name="prewarm",
        progress_label="Memory pre-warming progress"
    )

    log.info(f"✅ Organic Memory successfully pre-warmed with {len(strategy.memory.records)} deep reflections!",
             color=Fore.GREEN, bold=True)

    # ！！！核心排雷：清空计分板 ！！！
    # 训练阶段的预测绝不能混入测试集结算。
    reset_strategy_buffers(strategy)

    # ==========================================
    # PHASE 1 - 在保留测试集上进行严格评估
    # ==========================================
    log.section(f"PHASE 1: CRAM EVALUATION ON TEST SET ({len(test_idx)} Samples)")
    log.info("Now evaluating the unseen Test Set with frozen training memory and without test-time label updates...", bold=True)
    run_phase(
        strategy,
        loader,
        test_idx,
        batch_size,
        log,
        phase_name="test",
        progress_label="Test progress",
        show_test_progress=True
    )

    # ==========================================
    # 最终结算与指标导出 (仅限测试集)
    # ==========================================
    log.section("FINAL EVALUATION METRICS (TEST SET ONLY)")
    fairness_config = dataset_info.get('fairness', {})

    metrics = calculate_metrics(
        strategy.y_true,
        strategy.y_pred,
        strategy.protected_attributes,
        fairness_config,
        cost_matrix=utility_cfg,
    )

    for k, v in metrics.items():
        if "DPD" in k or "EOD" in k:
            log.info(f"{k:<50}: {v}", bold=True, color=Fore.MAGENTA)
        else:
            log.info(f"{k:<50}: {v}")

    # ==========================================
    # 导出预测结果到 CSV
    # ==========================================
    results_df = pd.DataFrame({
        'Applicant_ID': strategy.applicant_ids,
        'Ground_Truth': strategy.y_true,
        'Predicted': strategy.y_pred,
        'Manager_Rationale': strategy.manager_rationales
    })

    raw_features_df = pd.DataFrame(strategy.protected_attributes)
    final_export_df = pd.concat([results_df, raw_features_df], axis=1)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    split_suffix = build_split_suffix(split_meta)
    export_path = f"results/cram_predictions_{target_dataset}{split_suffix}_{timestamp}.csv"

    final_export_df.to_csv(export_path, index=False, encoding='utf-8-sig')

    log.info(f"\n✅ Predictions and Rationales exported to: {export_path}", bold=True, color=Fore.GREEN)
    log.info(f"✅ Experiment log saved to: {log.log_filename}")

    return {
        "target_dataset": target_dataset,
        "split_seed": split_seed,
        "split_meta": split_meta,
        "metrics": metrics,
        "export_path": export_path,
        "log_path": log.log_filename,
    }

if __name__ == "__main__":
    config_path = sys.argv[2] if len(sys.argv) > 2 else "config.yaml"

    with open(config_path, "r", encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if len(sys.argv) > 1:
        config.setdefault("evaluation", {})["target_dataset"] = sys.argv[1]

    loader = DataLoader(config_path)

    max_samples = config.get("runtime", {}).get("max_test_samples")
    run_experiment(config, loader, max_samples=max_samples)
