import yaml
import concurrent.futures
import sys
import os
import pandas as pd
from colorama import Fore, Style, init

from data_loader import DataLoader
from agents import LLMAgent
from main import calculate_metrics
from baselines import TraditionalBaselines, LLMBaselines
from evaluation_utils import build_split_suffix, format_split_description, make_evaluation_split, resolve_cost_matrix

init(autoreset=True)


def build_few_shot_examples(loader, train_df, shots_per_class=2, random_state=42):
    """
    从训练集构造平衡 few-shot 示例，保证只使用训练划分内样本。
    """
    example_indices = []
    sampled = (
        train_df[["ground_truth"]]
        .groupby("ground_truth", group_keys=False)
        .apply(lambda frame: frame.sample(n=min(shots_per_class, len(frame)), random_state=random_state))
    )

    for idx in sampled.index.tolist():
        applicant = loader.get_applicant_data(idx)
        if applicant is not None:
            example_indices.append(applicant)

    # 固定顺序：先 APPROVE(0) 再 REJECT(1)，让 prompt 更稳定
    example_indices.sort(key=lambda item: (item["ground_truth"], item["applicant_id"]))
    return example_indices


def evaluate_baselines(
    config_path="config.yaml",
    target_dataset_override=None,
    split_seed_override=None,
    llm_method_names=None,
):
    # 1. 加载配置与数据
    with open(config_path, "r", encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if target_dataset_override is not None:
        config.setdefault("evaluation", {})["target_dataset"] = target_dataset_override
    if split_seed_override is not None:
        config.setdefault("evaluation", {})["split_seed"] = split_seed_override

    loader = DataLoader(config_path)
    target_dataset = config.get('evaluation', {}).get('target_dataset', 'german_credit')
    df = loader.load_dataset(target_dataset)
    if df is None: return
    baseline_df = loader.get_baseline_dataframe(mask_sensitive=loader.is_fairness_mask_enabled())
    dataset_info = config.get("datasets", {}).get(target_dataset, {})
    utility_cfg = resolve_cost_matrix(config)

    # 2. 划分数据集 (保证传统 ML 和 LLM 在同一个测试集上评估)
    train_pos, test_pos, split_meta = make_evaluation_split(
        df,
        config,
        dataset_info=dataset_info
    )
    split_seed = split_meta.get("split_seed", config.get("evaluation", {}).get("split_seed", 42))
    train_df = baseline_df.iloc[train_pos].copy()
    test_df = baseline_df.iloc[test_pos].copy()
    print(
        f"\n{Fore.CYAN}{format_split_description(split_meta, len(train_df), len(test_df))}{Style.RESET_ALL}"
    )

    all_results = {}

    # ==========================================
    # A. 运行传统 ML Baselines
    # ==========================================
    ml_baselines = TraditionalBaselines(random_state=split_seed)
    ml_baselines.train_all(train_df)
    ml_results = ml_baselines.evaluate_all(test_df)

    for name, res in ml_results.items():
        metrics = calculate_metrics(
            res["y_true"],
            res["y_pred"],
            [{}] * len(res["y_true"]),
            {},
            cost_matrix=utility_cfg,
        )
        all_results[name] = metrics

    # ==========================================
    # B. 运行 LLM Baselines (多线程并发)
    # ==========================================
    print(f"\n{Fore.CYAN}>>> Running LLM Baselines on Test Set (Concurrent)...{Style.RESET_ALL}")

    api_config = config.get('api_keys', {})
    provider_name = (
        config.get('model_provider')
        or api_config.get('model_provider')
        or config.get('agent_params', {}).get('model_provider')
    )
    provider_config = config.get('model_providers', {}).get(provider_name, {}) if provider_name else {}

    api_key = (
        api_config.get('openai')
        or provider_config.get('api_key')
        or config.get('openai_api_key')
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("CRS_API_KEY")
    )
    base_url = provider_config.get('base_url', api_config.get('base_url'))
    model_name = config['agent_params']['model']
    enable_thinking = config.get('agent_params', {}).get('enable_thinking', False)
    wire_api = provider_config.get('wire_api', api_config.get('wire_api', 'chat_completions'))
    reasoning_effort = (
        config.get('model_reasoning_effort')
        or config.get('agent_params', {}).get('model_reasoning_effort')
        or provider_config.get('model_reasoning_effort')
    )
    disable_response_storage = bool(
        config.get('disable_response_storage', api_config.get('disable_response_storage', False))
    )

    llm_agent = LLMAgent(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        enable_thinking=enable_thinking,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_response_storage=disable_response_storage,
    )
    few_shot_examples = build_few_shot_examples(loader, train_df, random_state=split_seed)
    llm_base = LLMBaselines(llm_agent, few_shot_examples=few_shot_examples)

    # 通过 DataLoader 提取测试集的自然语言画像
    test_indices = test_df.index.tolist()
    test_data_batch = [loader.get_applicant_data(idx) for idx in test_indices]
    test_data_batch = [d for d in test_data_batch if d is not None]

    y_true_llm = [d['ground_truth'] for d in test_data_batch]

    llm_methods = {
        "Zero-Shot": llm_base.zero_shot_predict,
        "Few-Shot": llm_base.few_shot_predict,
        "Chain-of-Thought (CoT)": llm_base.cot_predict,
        "Single-Agent Multi-Prompt": llm_base.multi_prompt_predict
    }
    if llm_method_names is not None:
        llm_methods = {name: fn for name, fn in llm_methods.items() if name in llm_method_names}

    # 默认低并发，优先保证长实验稳定性；可通过 config.runtime.llm_baseline_batch_size 覆盖。
    batch_size = int(config.get("runtime", {}).get("llm_baseline_batch_size", 2))

    for method_name, method_func in llm_methods.items():
        print(f"\n  [+] Running {method_name}...")
        y_pred_llm = []

        for i in range(0, len(test_data_batch), batch_size):
            batch = test_data_batch[i:i + batch_size]
            with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
                futures = [executor.submit(method_func, data['profile_text']) for data in batch]
                for future in futures:
                    y_pred_llm.append(future.result())

            print(f"      Processed {min(i + batch_size, len(test_data_batch))}/{len(test_data_batch)}")

        metrics = calculate_metrics(
            y_true_llm,
            y_pred_llm,
            [{}] * len(y_true_llm),
            {},
            cost_matrix=utility_cfg,
        )
        all_results[method_name] = metrics

    # ==========================================
    # C. 汇总输出与导出
    # ==========================================
    print(f"\n{Fore.GREEN}{Style.BRIGHT}=== FINAL BASELINE RESULTS ==={Style.RESET_ALL}")

    # 转换为 DataFrame 并整理列名
    summary_df = pd.DataFrame(all_results).T
    cols_to_keep = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Balanced Accuracy",
        "True Negatives (Correct Approvals)",
        "False Positives (Wrongly Rejected)",
        "False Negatives (Wrongly Approved)",
        "True Positives (Correct Rejections)",
        "Good Borrower Rejection Rate (GBRR)",
        "Bad Borrower Approval Rate (BBAR)",
        "Risk-Weighted Cost",
        "Average Risk-Weighted Cost",
        "Cost-Sensitive Utility",
        "Average Utility per Applicant",
    ]
    summary_df = summary_df[[c for c in cols_to_keep if c in summary_df.columns]]

    print(summary_df.to_string())

    import os
    os.makedirs("results", exist_ok=True)
    split_suffix = build_split_suffix(split_meta)
    if not split_suffix:
        export_path = f"results/baseline_metrics_{target_dataset}.csv"
    else:
        export_path = f"results/baseline_metrics_{target_dataset}{split_suffix}.csv"
    summary_df.to_csv(export_path)
    print(f"\n{Fore.CYAN}✅ Baseline metrics saved to {export_path}{Style.RESET_ALL}")
    summary_df.attrs["split_meta"] = split_meta

    return summary_df, export_path


def run_all_baselines():
    config_path = sys.argv[2] if len(sys.argv) > 2 else "config.yaml"
    target_dataset_override = sys.argv[1] if len(sys.argv) > 1 else None
    return evaluate_baselines(
        config_path=config_path,
        target_dataset_override=target_dataset_override,
        split_seed_override=None,
    )


if __name__ == "__main__":
    run_all_baselines()
