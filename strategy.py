import numpy as np
from colorama import Fore, Style
import re
import threading
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity

from baselines import TraditionalBaselines
from empirical_prior import MaskedEmpiricalPrior


LOAN_AMOUNT_SCALE = 1e3


class MemoryModule:
    """
    对应论文 3.2.7：存储历史反思与经验
    实现了 Vector-based similarity retrieval (基于向量的相似度检索)
    """

    def __init__(self, capacity=50):  # 记忆容量可以稍微调大
        self.capacity = capacity
        # 存储字典列表，包含申请人画像和对应的反思教训
        self.records = []
        self.vectorizer = TfidfVectorizer(stop_words='english')

    def add_reflection(self, profile_text, reflection, outcome=None):
        self.records.append({
            'profile': profile_text,
            'reflection': reflection,
            'outcome': outcome
        })
        # 保持记忆库在容量范围内，FIFO 先进先出
        if len(self.records) > self.capacity:
            self.records.pop(0)

    def get_context(self, current_profile, top_k=3):
        if not self.records:
            return "No past reflections available yet."

        # 1. 提取所有历史借款人的画像
        historical_profiles = [rec['profile'] for rec in self.records]

        try:
            # 2. 将历史画像和当前正在评估的画像放在一起进行 TF-IDF 向量化
            tfidf_matrix = self.vectorizer.fit_transform(historical_profiles + [current_profile])

            # 最后一个向量是当前画像，前面的是历史画像
            current_vec = tfidf_matrix[-1]
            history_vecs = tfidf_matrix[:-1]

            # 3. 计算余弦相似度
            similarities = cosine_similarity(current_vec, history_vecs).flatten()

            # 4. 获取 Top-K 最相似的索引 (按相似度降序排序)
            top_indices = similarities.argsort()[-top_k:][::-1]

            # 5. 提取这些相似案例对应的反思
            retrieved_reflections = []
            relevant_outcomes = []
            for idx in top_indices:
                sim_score = similarities[idx]
                # 设定一个极小的阈值，避免强行匹配完全不相关的案例
                if sim_score > 0.05:
                    outcome = self.records[idx].get('outcome')
                    if outcome in (0, 1):
                        relevant_outcomes.append(int(outcome))
                    retrieved_reflections.append(
                        f"[Historical Case Similarity: {sim_score:.2f}]\n{self.records[idx]['reflection']}"
                    )

            if not retrieved_reflections:
                return "No highly relevant past reflections found for this specific profile type."

            context_parts = []
            if relevant_outcomes:
                defaulted = sum(relevant_outcomes)
                repaid = len(relevant_outcomes) - defaulted
                context_parts.append(
                    f"Historical masked-case summary: among {len(relevant_outcomes)} similar cases, "
                    f"{defaulted} defaulted and {repaid} repaid."
                )

            context_parts.extend(retrieved_reflections)
            return "\n\n".join(context_parts)

        except Exception as e:
            # 兜底机制：如果文本太短或向量化异常，退化为提取最近的记录
            return "\n".join([rec['reflection'] for rec in self.records[-top_k:]])


class CRAMStrategy:
    """
    负责执行 CRAM (Credit Assessment with Multi-Agent Deliberation) 的核心评估流水线
    """

    def __init__(self, config, agent_factory, logger):
        self.config = config
        self.factory = agent_factory
        self.logger = logger

        # 消融实验开关配置
        self.ablation = config.get('ablation', {})

        # 记忆模块
        self.memory = MemoryModule()
        self.empirical_prior = None
        self.use_empirical_prior = config.get('settings', {}).get('empirical_prior', {}).get('enabled', False)
        self.empirical_prior_k = config.get('settings', {}).get('empirical_prior', {}).get('k_neighbors', 5)
        self.traditional_ml_tool_cfg = config.get('settings', {}).get('traditional_ml_tools', {})
        self.use_traditional_ml_tools = bool(self.traditional_ml_tool_cfg.get('enabled', False))
        self.traditional_ml_tool_models = self.traditional_ml_tool_cfg.get(
            'model_names',
            [
                "Logistic_Regression",
                "Decision_Tree",
                "Random_Forest",
                "SVM",
                "Neural_Network",
            ]
        )
        self.traditional_ml_tool_selection_mode = self.traditional_ml_tool_cfg.get("selection_mode", "manager_select")
        self.traditional_ml_call_all_on_parse_failure = bool(
            self.traditional_ml_tool_cfg.get("call_all_on_parse_failure", True)
        )
        self.traditional_ml_share_with_all_agents = bool(
            self.traditional_ml_tool_cfg.get("share_with_all_agents", False)
        )
        self.use_tool_aware_approval_hardening = bool(
            self.traditional_ml_tool_cfg.get("approval_hardening_enabled", False)
        )
        self.tool_aware_min_called_tools = int(
            self.traditional_ml_tool_cfg.get("approval_hardening_min_tools", 2)
        )
        self.tool_aware_empirical_reject_min_votes = int(
            self.traditional_ml_tool_cfg.get("approval_hardening_empirical_reject_min_votes", 3)
        )
        self.tool_aware_empirical_reject_min_default_prob = float(
            self.traditional_ml_tool_cfg.get("approval_hardening_empirical_reject_min_default_prob", 0.5)
        )
        self.traditional_ml_tools = None
        self.use_empirical_veto = config.get('settings', {}).get('empirical_veto', {}).get('enabled', False)
        self.empirical_veto_validation_fraction = config.get('settings', {}).get('empirical_veto', {}).get(
            'validation_fraction', 0.3
        )
        self.conservative_gate_cfg = config.get('settings', {}).get('conservative_gate', {})
        self.use_conservative_gate = bool(self.conservative_gate_cfg.get('enabled', False))
        self.empirical_veto_rule = None
        self.empirical_veto_prior = None
        self._empirical_veto_calibration_prior = None
        self._empirical_veto_calibration_ids = set()
        self.prewarm_records = []
        self.current_phase = "test"
        self.cost_matrix = {
            "correct_approve_utility": 1.0,
            "correct_reject_utility": 0.0,
            "reject_good_cost": 1.0,
            "approve_bad_cost": 5.0,
        }
        self.cost_matrix.update(config.get('evaluation', {}).get('cost_matrix', {}))

        # 读取 config 中的日志省略设置 (默认不省略)
        self.truncate_dialogue = config.get('settings', {}).get('logging', {}).get('truncate_dialogue', False)
        self.dataset_name = config.get('evaluation', {}).get('target_dataset')
        self.dataset_fairness = config.get('datasets', {}).get(self.dataset_name, {}).get('fairness', {})

        # 用于存储回测指标的数据容器
        self.y_true = []  # 真实违约结果 (1 = Bad/Default, 0 = Good)
        self.y_pred = []  # 模型预测结果 (1 = Reject/Default, 0 = Approve)
        self.protected_attributes = []  # 存储原始敏感特征，用于计算 RQ4 的 Demographic Parity

        # 新增收集器：供后续导出 CSV 深入分析
        self.applicant_ids = []
        self.manager_rationales = []

        # 并发锁，用于保护指标数组和日志输出，防止多线程数据错乱
        self.lock = threading.Lock()

    def _clean_text(self, text):
        if not text: return ""
        clean = re.sub(r'[\*#_`]', '', text)
        clean = re.sub(r'\n\s*\n', '\n', clean).strip()
        return clean

    def _log_agent_output(self, agent_name, text, color, local_buffer):
        """控制 LLM 输出对话是否省略的辅助函数，写入局部缓冲区"""
        display_text = text
        if self.truncate_dialogue and len(text) > 200:
            display_text = text[:200] + " ... [Truncated by Config]"
        local_buffer.append((f"[{agent_name}]: {display_text}", color, False, "info"))

    @staticmethod
    def _safe_float(value):
        if value is None:
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if np.isnan(value):
            return None
        return value

    def _dataset_b_credit_stats(self, raw_features):
        applicant_income = self._safe_float(raw_features.get("ApplicantIncome"))
        co_income = self._safe_float(raw_features.get("CoapplicantIncome"))
        loan_amount = self._safe_float(raw_features.get("LoanAmount"))
        term = self._safe_float(raw_features.get("Loan_Amount_Term"))
        credit_history = self._safe_float(raw_features.get("Credit_History"))

        total_income = None
        if applicant_income is not None:
            total_income = applicant_income + (co_income or 0.0)

        payment_to_income = None
        loan_to_income = None
        if loan_amount is not None and total_income and total_income > 0:
            loan_to_income = loan_amount * LOAN_AMOUNT_SCALE / (12.0 * total_income)
            if term and term > 0:
                payment_to_income = loan_amount * LOAN_AMOUNT_SCALE / term / total_income

        return {
            "credit_history": credit_history,
            "applicant_income": applicant_income,
            "co_income": co_income,
            "total_income": total_income,
            "payment_to_income": payment_to_income,
            "loan_to_income": loan_to_income,
            "term": term,
        }

    def _score_empirical_signal(self, raw_features, for_calibration=False):
        prior = None
        if for_calibration and self._empirical_veto_calibration_prior is not None:
            prior = self._empirical_veto_calibration_prior
        elif self.empirical_veto_prior is not None:
            prior = self.empirical_veto_prior
        elif self.empirical_prior is not None:
            prior = self.empirical_prior

        if prior is None:
            return None

        try:
            return prior.score_features(raw_features)
        except Exception:
            return None

    @staticmethod
    def _avg_default_prob(signal):
        if not signal:
            return None
        neighbor_rate = signal["neighbor_defaults"] / max(signal["neighbor_total"], 1)
        return float(np.mean([signal["tree_prob"], signal["rf_prob"], signal["lr_prob"], neighbor_rate]))

    def _is_strong_empirical_approve(self, signal):
        if not signal:
            return False

        reject_votes = signal["tree_pred"] + signal["rf_pred"] + signal["lr_pred"] + signal["neighbor_pred"]
        avg_default_prob = self._avg_default_prob(signal)
        max_reject_votes = int(self.conservative_gate_cfg.get("strong_empirical_approve_max_reject_votes", 1))
        max_default_prob = float(self.conservative_gate_cfg.get("strong_empirical_approve_max_default_prob", 0.35))
        return reject_votes <= max_reject_votes and avg_default_prob is not None and avg_default_prob <= max_default_prob

    @staticmethod
    def _tool_vote_summary(tool_outputs):
        if not tool_outputs:
            return None

        reject_votes = int(sum(int(item.get("pred", 0)) for item in tool_outputs.values()))
        tool_count = len(tool_outputs)
        approve_votes = tool_count - reject_votes
        avg_default_prob = float(
            np.mean([item.get("default_prob", 0.0) for item in tool_outputs.values()])
        )
        return {
            "tool_count": tool_count,
            "reject_votes": reject_votes,
            "approve_votes": approve_votes,
            "avg_default_prob": avg_default_prob,
        }

    def _tool_empirical_hardening_reasons(self, tool_outputs, empirical_signal=None):
        if not self.use_tool_aware_approval_hardening:
            return []

        tool_summary = self._tool_vote_summary(tool_outputs)
        if not tool_summary:
            return []
        if tool_summary["tool_count"] < self.tool_aware_min_called_tools:
            return []
        if tool_summary["reject_votes"] <= tool_summary["approve_votes"]:
            return []

        if not empirical_signal:
            return []

        empirical_reject_votes = int(
            empirical_signal["tree_pred"]
            + empirical_signal["rf_pred"]
            + empirical_signal["lr_pred"]
            + empirical_signal["neighbor_pred"]
        )
        empirical_avg_default_prob = self._avg_default_prob(empirical_signal)
        if empirical_reject_votes < self.tool_aware_empirical_reject_min_votes:
            return []
        if (
            empirical_avg_default_prob is None
            or empirical_avg_default_prob < self.tool_aware_empirical_reject_min_default_prob
        ):
            return []

        return [
            (
                "ml_tool_reject_majority="
                f"{tool_summary['reject_votes']}/{tool_summary['tool_count']}"
                f"(avg_default_prob={tool_summary['avg_default_prob']:.2f})"
            ),
            (
                "empirical_prior_reject="
                f"{empirical_reject_votes}/4"
                f"(avg_default_prob={empirical_avg_default_prob:.2f})"
            ),
        ]

    def _conservative_gate_reasons(self, raw_features, empirical_signal=None):
        if not self.use_conservative_gate:
            return []
        if not (self.dataset_name and self.dataset_name.startswith("dataset_B")):
            return []

        cfg = self.conservative_gate_cfg
        stats = self._dataset_b_credit_stats(raw_features)
        reasons = []

        high_pti_threshold = self._safe_float(cfg.get("high_pti_threshold"))
        pti = stats["payment_to_income"]
        if bool(cfg.get("reject_on_high_pti", True)) and high_pti_threshold is not None and pti is not None:
            if pti >= high_pti_threshold:
                reasons.append(f"payment_to_income={pti:.3f}>={high_pti_threshold:.3f}")

        low_single_income_threshold = self._safe_float(cfg.get("single_income_max_total_income"))
        co_income = stats["co_income"]
        total_income = stats["total_income"]
        no_coapplicant_eps = self._safe_float(cfg.get("no_coapplicant_eps"))
        if no_coapplicant_eps is None:
            no_coapplicant_eps = 1e-9
        if (
            bool(cfg.get("reject_on_low_single_income", True))
            and low_single_income_threshold is not None
            and total_income is not None
            and co_income is not None
            and co_income <= no_coapplicant_eps
            and total_income <= low_single_income_threshold
        ):
            reasons.append(
                f"single_income_total={total_income:.0f}<={low_single_income_threshold:.0f}"
            )

        if bool(cfg.get("reject_on_missing_credit_without_strong_empirical_approve", False)):
            if stats["credit_history"] is None and not self._is_strong_empirical_approve(empirical_signal):
                reasons.append("missing_credit_history_without_strong_empirical_approve")

        return reasons

    @staticmethod
    def _augment_profile_with_tool_context(profile_text, ml_tool_context):
        if not ml_tool_context or ml_tool_context == "No traditional ML tools were called.":
            return profile_text
        return (
            f"{profile_text}\n\n"
            "=== Traditional ML Tool Panel (Secondary Calibration Only) ===\n"
            f"{ml_tool_context}"
        )

    def _confusion_metrics(self, y_true, y_pred):
        tn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 0)
        fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 1)
        fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 0)
        tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 1)

        weighted_cost = (
            fp * self.cost_matrix["reject_good_cost"]
            + fn * self.cost_matrix["approve_bad_cost"]
        )
        utility = (
            tn * self.cost_matrix["correct_approve_utility"]
            + tp * self.cost_matrix["correct_reject_utility"]
            - fp * self.cost_matrix["reject_good_cost"]
            - fn * self.cost_matrix["approve_bad_cost"]
        )

        return {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "acc": accuracy_score(y_true, y_pred),
            "prec": precision_score(y_true, y_pred, zero_division=0),
            "rec": recall_score(y_true, y_pred, zero_division=0),
            "weighted_cost": weighted_cost,
            "utility": utility,
        }

    @staticmethod
    def _is_better_veto_candidate(candidate_metrics, best_metrics):
        if candidate_metrics["utility"] != best_metrics["utility"]:
            return candidate_metrics["utility"] > best_metrics["utility"]
        if candidate_metrics["rec"] != best_metrics["rec"]:
            return candidate_metrics["rec"] > best_metrics["rec"]
        if candidate_metrics["f1"] != best_metrics["f1"]:
            return candidate_metrics["f1"] > best_metrics["f1"]
        if candidate_metrics["acc"] != best_metrics["acc"]:
            return candidate_metrics["acc"] > best_metrics["acc"]
        if candidate_metrics["fp"] != best_metrics["fp"]:
            return candidate_metrics["fp"] < best_metrics["fp"]
        return candidate_metrics["fn"] < best_metrics["fn"]

    def _build_memory_lesson(self, raw_features, pred_default, ground_truth):
        """
        记忆模块只保留公平、安全、可复用的 underwriting lessons。
        不把 Reflector 看到的 unmasked demographics 写回 memory，避免敏感属性间接泄露给后续决策。
        """
        was_correct = (pred_default == ground_truth)
        predicted_approve = (pred_default == 0)

        if was_correct and predicted_approve:
            lesson = (
                "Past lesson: approving can be correct when direct repayment signals are strong "
                "and there is no explicit contradiction in the application."
            )
        elif was_correct and not predicted_approve:
            lesson = (
                "Past lesson: rejection can be justified when direct adverse signals remain unresolved "
                "or key underwriting evidence is weak."
            )
        elif predicted_approve:
            lesson = (
                "Past lesson: do not let a single favorable signal dominate when leverage, missing-data risk, "
                "or other direct repayment concerns remain material."
            )
        else:
            lesson = (
                "Past lesson: avoid rejecting solely on proxies or one stretched ratio when core repayment "
                "signals are otherwise strong and internally consistent."
            )

        signal_parts = []
        if self.dataset_name and self.dataset_name.startswith("dataset_B"):
            applicant_income = self._safe_float(raw_features.get("ApplicantIncome"))
            co_income = self._safe_float(raw_features.get("CoapplicantIncome"))
            loan_amount = self._safe_float(raw_features.get("LoanAmount"))
            term = self._safe_float(raw_features.get("Loan_Amount_Term"))
            credit_history = self._safe_float(raw_features.get("Credit_History"))

            total_income = None
            if applicant_income is not None:
                total_income = applicant_income + (co_income or 0.0)

            if credit_history is None:
                signal_parts.append("credit_history=missing")
            else:
                signal_parts.append(f"credit_history={int(credit_history)}")

            if total_income is not None:
                signal_parts.append(f"total_income={total_income:.0f}")

            if loan_amount is not None and total_income and total_income > 0:
                signal_parts.append(f"loan_to_annual_income={loan_amount * LOAN_AMOUNT_SCALE / (12.0 * total_income):.2f}")

            if loan_amount is not None and term and term > 0 and total_income and total_income > 0:
                installment_proxy = loan_amount * LOAN_AMOUNT_SCALE / term
                signal_parts.append(f"payment_to_income={installment_proxy / total_income:.3f}")

            if loan_amount is None:
                signal_parts.append("loan_amount=missing")
            if term is None:
                signal_parts.append("term=missing")

        if signal_parts:
            lesson += " Key signals: " + "; ".join(signal_parts) + "."

        lesson += " Outcome: " + ("repaid." if ground_truth == 0 else "defaulted.")
        return lesson

    def _memory_updates_allowed(self):
        # Freeze label-informed memory outside training pre-warm phases.
        return str(self.current_phase).startswith("prewarm")

    def fit_empirical_prior(self, train_df):
        if not self.use_empirical_prior:
            return

        self.empirical_prior = MaskedEmpiricalPrior(k_neighbors=self.empirical_prior_k)
        self.empirical_prior.fit(train_df)

    def fit_traditional_ml_tools(self, train_df):
        if not self.use_traditional_ml_tools:
            return

        self.traditional_ml_tools = TraditionalBaselines(
            random_state=42,
            selected_models=self.traditional_ml_tool_models,
        )
        self.traditional_ml_tools.train_all(train_df, verbose=False)

    def configure_empirical_veto_calibration(self, calibration_prior, calibration_ids):
        if not self.use_empirical_veto:
            return

        self._empirical_veto_calibration_prior = calibration_prior
        self._empirical_veto_calibration_ids = {int(idx) for idx in calibration_ids}
        self.prewarm_records = []

    def finalize_empirical_veto(self, train_df):
        if not self.use_empirical_veto:
            return

        self.empirical_veto_prior = MaskedEmpiricalPrior(k_neighbors=self.empirical_prior_k)
        self.empirical_veto_prior.fit(train_df)

    @staticmethod
    def _empirical_veto_candidates():
        candidates = [None]
        for min_votes in [2, 3]:
            for rf_threshold in [0.50, 0.55, 0.60, 0.65]:
                for lr_threshold in [0.50, 0.55, 0.60, 0.65]:
                    for min_nn_defaults in [0, 2, 3, 4]:
                        candidates.append({
                            "min_votes": min_votes,
                            "rf_threshold": rf_threshold,
                            "lr_threshold": lr_threshold,
                            "min_nn_defaults": min_nn_defaults,
                        })
        return candidates

    @staticmethod
    def _veto_rule_text(rule):
        if not rule:
            return "disabled"
        return (
            f"votes>={rule['min_votes']}, rf>={rule['rf_threshold']:.2f}, "
            f"lr>={rule['lr_threshold']:.2f}, nn_defaults>={rule['min_nn_defaults']}"
        )

    @staticmethod
    def _should_apply_veto(rule, signal):
        if not rule:
            return False

        vote_count = signal["tree_pred"] + signal["rf_pred"] + signal["lr_pred"]
        return (
            vote_count >= rule["min_votes"]
            and signal["rf_prob"] >= rule["rf_threshold"]
            and signal["lr_prob"] >= rule["lr_threshold"]
            and signal["neighbor_defaults"] >= rule["min_nn_defaults"]
        )

    def calibrate_empirical_veto(self):
        if not self.use_empirical_veto or self._empirical_veto_calibration_prior is None:
            return None

        validation_records = [
            record for record in self.prewarm_records
            if int(record["applicant_id"]) in self._empirical_veto_calibration_ids
        ]
        if not validation_records:
            return None

        baseline_y_true = [record["ground_truth"] for record in validation_records]
        baseline_y_pred = [record["manager_pred_default"] for record in validation_records]
        baseline_metrics = self._confusion_metrics(baseline_y_true, baseline_y_pred)

        best_rule = None
        best_metrics = dict(baseline_metrics)

        for rule in self._empirical_veto_candidates():
            cand_pred = []
            for record in validation_records:
                pred = int(record["manager_pred_default"])
                if pred == 0:
                    signal = self._empirical_veto_calibration_prior.score_features(record["raw_features"])
                    if self._should_apply_veto(rule, signal):
                        pred = 1
                cand_pred.append(pred)

            cand_metrics = self._confusion_metrics(baseline_y_true, cand_pred)

            if self._is_better_veto_candidate(cand_metrics, best_metrics):
                best_rule = rule
                best_metrics = cand_metrics

        self.empirical_veto_rule = best_rule

        if self.logger:
            self.logger.info(
                (
                    "Empirical veto tuning on training holdout | "
                    f"baseline_f1={baseline_metrics['f1']:.4f}, baseline_acc={baseline_metrics['acc']:.4f}, "
                    f"baseline_rec={baseline_metrics['rec']:.4f}, baseline_utility={baseline_metrics['utility']:.2f} | "
                    f"selected={self._veto_rule_text(best_rule)} | "
                    f"calib_f1={best_metrics['f1']:.4f}, calib_acc={best_metrics['acc']:.4f}, "
                    f"calib_prec={best_metrics['prec']:.4f}, calib_rec={best_metrics['rec']:.4f}, "
                    f"calib_utility={best_metrics['utility']:.2f}"
                ),
                color=Fore.CYAN
            )

        return best_rule

    def evaluate_applicant(self, applicant_data):
        """
        核心闭环：对单一借款人进行评估
        """
        app_id = applicant_data['applicant_id']
        profile_text = applicant_data['profile_text']
        ground_truth = applicant_data['ground_truth']
        raw_features = applicant_data['raw_features']

        # ==========================================
        # 核心改造：建立线程私有日志缓冲区 (Local Log Buffer)
        # 确保并发评估时日志不会交叉错乱
        # ==========================================
        local_log = []

        def buf_log(msg, color=Fore.WHITE, bold=False, section="info"):
            local_log.append((msg, color, bold, section))

        buf_log(f"Evaluating Applicant #{app_id}", section="main")

        # ==========================================
        # Phase 1: Risk Analysis Team
        # ==========================================
        ml_tool_context = "No traditional ML tools were called."
        selected_tool_outputs = {}
        if self.use_traditional_ml_tools and self.traditional_ml_tools is not None:
            buf_log("Phase 0.5: Traditional ML Tool Inference", section="sub")
            available_tool_names = self.traditional_ml_tools.available_tools()

            if self.traditional_ml_share_with_all_agents or self.traditional_ml_tool_selection_mode == "all":
                selected_tool_names = list(available_tool_names)
                tool_request_text = (
                    "TOOLS: ALL\n"
                    "REASON: Broadcast the full traditional ML tool panel to decision agents before deliberation."
                )
                self._log_agent_output("MANAGER TOOL REQUESTS", tool_request_text, Fore.CYAN, local_log)
                selected_tool_outputs = self.traditional_ml_tools.score_selected_tools(
                    raw_features,
                    tool_names=selected_tool_names,
                )
                ml_tool_context = self.traditional_ml_tools.format_tool_outputs(
                    raw_features,
                    tool_names=selected_tool_names,
                )
                self._log_agent_output("TRADITIONAL ML TOOL OUTPUTS", ml_tool_context, Fore.CYAN, local_log)

        risk_agent_log_input = self._augment_profile_with_tool_context(profile_text, ml_tool_context)
        reward_agent_log_input = self._augment_profile_with_tool_context(profile_text, ml_tool_context)

        risk_reports = "Risk Team Disabled"
        if self.ablation.get('risk_analysis_team', True):
            buf_log("Phase 1: Risk Analysis Team", section="sub")
            buf_log(f"--> [INPUT TO RISK AGENTS]:\n{risk_agent_log_input}", color=Fore.LIGHTBLACK_EX)

            risk_dict = self.factory.get_risk_assessments(
                profile_text,
                traditional_ml_tool_context=ml_tool_context,
            )
            risk_reports_list = []

            for agent in sorted(risk_dict):
                report = risk_dict[agent]
                clean_rep = self._clean_text(report)
                risk_reports_list.append(f"[{agent.upper()} AGENT]: {clean_rep}")
                self._log_agent_output(f"{agent.upper()} AGENT", clean_rep, Fore.BLUE, local_log)

            risk_reports = "\n\n".join(risk_reports_list)

        # ==========================================
        # Phase 2: Reward Team
        # ==========================================
        reward_report = "Reward Team Disabled"
        if self.ablation.get('reward_team', True):
            buf_log("Phase 2: Reward Team Analysis", section="sub")
            buf_log(f"--> [INPUT TO REWARD AGENT]:\n{reward_agent_log_input}", color=Fore.LIGHTBLACK_EX)

            raw_reward = self.factory.get_reward_assessment(
                profile_text,
                traditional_ml_tool_context=ml_tool_context,
            )
            reward_report = self._clean_text(raw_reward)
            self._log_agent_output("REWARD AGENT", reward_report, Fore.GREEN, local_log)

        # ==========================================
        # Phase 3: Risk-Reward Debate
        # ==========================================
        debate_history = "Debate Disabled"
        has_risk_and_reward = self.ablation.get('risk_analysis_team', True) and self.ablation.get('reward_team', True)

        if self.ablation.get('risk_reward_debate', True) and has_risk_and_reward:
            buf_log("Phase 3: Risk-Reward Debate", section="sub")
            buf_log(f"--> [INPUT TO DEBATE]: Initial Positions from Risk & Reward Teams.", color=Fore.LIGHTBLACK_EX)

            debate_history = self.factory.run_debate(
                risk_reports,
                reward_report,
                traditional_ml_tool_context=ml_tool_context,
            )
            self._log_agent_output("DEBATE HISTORY", self._clean_text(debate_history), Fore.YELLOW, local_log)

        # ==========================================
        # Phase 4: Manager Decision
        # ==========================================
        manager_decision = 0
        manager_rationale = "Manager Disabled"
        pred_default = 1  # 默认高风险 (Reject)
        manager_pred_default = pred_default

        if self.ablation.get('manager', True):
            buf_log("Phase 4: Manager Decision", section="sub")

            mem_context = (
                self.memory.get_context(profile_text, top_k=5)
                if self.ablation.get('memory_module', True)
                else "Memory Disabled"
            )
            empirical_prior_context = "Masked empirical prior disabled."
            if self.empirical_prior is not None:
                empirical_prior_context = self.empirical_prior.summarize(raw_features)
                self._log_agent_output("MASKED EMPIRICAL PRIOR", empirical_prior_context, Fore.CYAN, local_log)

            if (
                ml_tool_context == "No traditional ML tools were called."
                and self.use_traditional_ml_tools
                and self.traditional_ml_tools is not None
            ):
                buf_log("Phase 3.5: Traditional ML Tool Call", section="sub")
                available_tool_names = self.traditional_ml_tools.available_tools()
                available_tool_catalog = self.traditional_ml_tools.describe_available_tools()

                if self.traditional_ml_tool_selection_mode == "all":
                    selected_tool_names = list(available_tool_names)
                    tool_request_text = "TOOLS: ALL\nREASON: Configured to call all available traditional ML tools."
                    selection_status = "all"
                else:
                    selected_tool_names, tool_request_text, selection_status = self.factory.get_manager_tool_requests(
                        profile_text,
                        risk_reports,
                        reward_report,
                        debate_history,
                        mem_context,
                        empirical_prior_context,
                        available_tool_catalog,
                        available_tool_names,
                    )

                if (
                    selection_status == "parse_failure"
                    and self.traditional_ml_call_all_on_parse_failure
                ):
                    selected_tool_names = list(available_tool_names)
                    tool_request_text = (
                        self._clean_text(tool_request_text)
                        + " Fallback: calling all tools because selection parsing failed."
                    )

                self._log_agent_output("MANAGER TOOL REQUESTS", self._clean_text(tool_request_text), Fore.CYAN, local_log)
                selected_tool_outputs = self.traditional_ml_tools.score_selected_tools(
                    raw_features,
                    tool_names=selected_tool_names,
                )
                ml_tool_context = self.traditional_ml_tools.format_tool_outputs(
                    raw_features,
                    tool_names=selected_tool_names,
                )
                self._log_agent_output("TRADITIONAL ML TOOL OUTPUTS", ml_tool_context, Fore.CYAN, local_log)

            buf_log(
                "--> [INPUT TO MANAGER]: Profile + Risk Reports + Reward Report + Debate + Memory + Empirical Prior + Traditional ML Tool Panel",
                color=Fore.LIGHTBLACK_EX
            )

            manager_decision, raw_rationale = self.factory.get_manager_decision(
                profile_text,
                risk_reports,
                reward_report,
                debate_history,
                mem_context,
                empirical_prior_context,
                ml_tool_context,
            )
            manager_rationale = self._clean_text(raw_rationale)

            # 转换决策逻辑：
            # 如果 Manager Approve (1)，意味着预测该用户风险低 (Predicted = 0)
            # 如果 Manager Reject (0)，意味着预测该用户风险高 (Predicted = 1)
            pred_default = 0 if manager_decision == 1 else 1
            manager_pred_default = pred_default

            self._log_agent_output("MANAGER RATIONALE", manager_rationale, Fore.WHITE, local_log)

            if pred_default == 0:
                empirical_signal = self._score_empirical_signal(
                    raw_features,
                    for_calibration=(self.current_phase == "calibration")
                )
                tool_hardening_reasons = self._tool_empirical_hardening_reasons(
                    selected_tool_outputs,
                    empirical_signal=empirical_signal,
                )
                if tool_hardening_reasons:
                    pred_default = 1
                    manager_decision = 0
                    manager_rationale = (
                        manager_rationale
                        + " Tool-aware approval hardening applied: "
                        + ", ".join(tool_hardening_reasons)
                        + "."
                    )
                    buf_log(
                        "[TOOL-AWARE GATE]: APPROVE -> REJECT "
                        + f"({'; '.join(tool_hardening_reasons)})",
                        color=Fore.MAGENTA,
                        bold=True
                    )

                conservative_reasons = self._conservative_gate_reasons(raw_features, empirical_signal=empirical_signal)
                if pred_default == 0 and conservative_reasons:
                    pred_default = 1
                    manager_decision = 0
                    manager_rationale = (
                        manager_rationale
                        + " Conservative gate applied: "
                        + ", ".join(conservative_reasons)
                        + "."
                    )
                    buf_log(
                        "[CONSERVATIVE GATE]: APPROVE -> REJECT "
                        + f"({'; '.join(conservative_reasons)})",
                        color=Fore.MAGENTA,
                        bold=True
                    )
                manager_pred_default = pred_default

            if self.current_phase == "test" and self.empirical_veto_rule and self.empirical_veto_prior is not None:
                if pred_default == 0:
                    signal = self.empirical_veto_prior.score_features(raw_features)
                    if self._should_apply_veto(self.empirical_veto_rule, signal):
                        pred_default = 1
                        manager_decision = 0
                        manager_rationale = (
                            manager_rationale
                            + " Empirical veto applied from calibrated fair tabular prior."
                        )
                        buf_log(
                            (
                                "[EMPIRICAL VETO]: APPROVE -> REJECT "
                                f"({self._veto_rule_text(self.empirical_veto_rule)})"
                            ),
                            color=Fore.MAGENTA,
                            bold=True
                        )

            decision_str = "APPROVE (Low Risk)" if manager_decision == 1 else "REJECT (High Risk)"
            color = Fore.GREEN if manager_decision == 1 else Fore.RED
            buf_log(f"[FINAL DECISION]: {decision_str}", color=color, bold=True)

        # ==========================================
        # Phase 5: Reflector Audit & Fairness Check
        # ==========================================
        reflection = ""
        if self.ablation.get('reflector', True):
            buf_log("Phase 5: Reflector Audit & Fairness Check", section="sub")

            # 在回测环境中，我们可以在做出决策后立即向 Reflector 揭示真实的 Ground Truth
            outcome_str = "Repaid (Good Credit)" if ground_truth == 0 else "Defaulted (Bad Credit)"

            # 把原始的敏感特征提取成字符串，供反事实审计使用
            sensitive_cols = self.dataset_fairness.get('sensitive_columns', [])
            sensitive_actual = []
            for col in sensitive_cols:
                for actual_col in raw_features.keys():
                    if col.lower() in actual_col.lower() and actual_col not in sensitive_actual:
                        sensitive_actual.append(actual_col)

            unmasked_payload = {k: raw_features.get(k) for k in sensitive_actual}
            if not unmasked_payload:
                unmasked_payload = {"sensitive_attributes": "No configured sensitive columns found"}
            unmasked_str = ", ".join([f"{k}: {v}" for k, v in unmasked_payload.items()])

            buf_log(f"--> [INPUT TO REFLECTOR]: Full Context + Unmasked Demographics ({unmasked_str}) + Outcome",
                    color=Fore.LIGHTBLACK_EX)

            raw_reflection = self.factory.get_reflection(
                profile_text=profile_text,
                unmasked_demographics=unmasked_str,
                risk_reports=risk_reports,
                reward_report=reward_report,
                debate_history=debate_history,
                manager_rationale=manager_rationale,
                actual_outcome=outcome_str
            )
            reflection = self._clean_text(raw_reflection)
            self._log_agent_output("REFLECTOR AUDIT", reflection, Fore.MAGENTA, local_log)

        # =========================================================================
        # 临界区 (Critical Section)：统一输出日志并写入全局状态
        # 防止多线程下各指标计算错乱
        # =========================================================================
        with self.lock:
            # 1. 集中、原子化地打印该借款人的所有日志，绝对不会交叉重叠！
            if self.logger:
                for msg, color, bold, section in local_log:
                    if section == "main":
                        self.logger.section(msg)
                    elif section == "sub":
                        self.logger.sub_section(msg)
                    else:
                        self.logger.info(msg, color=color, bold=bold)

            # 2. 存入指标与评估结果 (供回测大盘统计)
            if self.ablation.get('manager', True):
                self.y_true.append(ground_truth)
                self.y_pred.append(pred_default)
                self.protected_attributes.append(raw_features)
                self.applicant_ids.append(app_id)
                self.manager_rationales.append(manager_rationale)
                if self.current_phase == "calibration":
                    self.prewarm_records.append({
                        "applicant_id": app_id,
                        "ground_truth": ground_truth,
                        "manager_pred_default": manager_pred_default,
                        "raw_features": dict(raw_features),
                    })

            # 3. 存入全局反思记忆 (连同借款人画像一起存入，供后续做向量相似度检索)
            if (
                self.ablation.get('reflector', True)
                and self.ablation.get('memory_module', True)
                and self._memory_updates_allowed()
            ):
                self.memory.add_reflection(
                    profile_text,
                    self._build_memory_lesson(raw_features, pred_default, ground_truth),
                    outcome=ground_truth
                )

        return manager_decision
