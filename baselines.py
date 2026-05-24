import numpy as np
import pandas as pd
import time
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import re

try:
    from xgboost import XGBClassifier
    XGBOOST_IMPORT_ERROR = None
except Exception as exc:
    XGBClassifier = None
    XGBOOST_IMPORT_ERROR = exc

# ==========================================
# 1. 传统机器学习 Baselines (对应论文 4.1.3)
# ==========================================

class TraditionalBaselines:
    """
    封装了论文中提到的所有传统机器学习基线模型: LR, DT, RF, XGB, SVM, NN
    """

    def __init__(self, random_state=42, selected_models=None):
        all_models = {
            "Logistic_Regression": make_pipeline(StandardScaler(),
                                                 LogisticRegression(random_state=random_state, max_iter=10 ** 3)),
            "Decision_Tree": DecisionTreeClassifier(random_state=random_state, max_depth=5),
            "Random_Forest": RandomForestClassifier(random_state=random_state, n_estimators=10 ** 2),
            "SVM": make_pipeline(
                StandardScaler(),
                SVC(probability=True, random_state=random_state, class_weight='balanced')
            ),
            "Neural_Network": make_pipeline(StandardScaler(), MLPClassifier(random_state=random_state, max_iter=500,
                                                                            hidden_layer_sizes=(64, 32)))
        }
        if XGBClassifier is not None:
            all_models["XGBoost"] = XGBClassifier(
                random_state=random_state,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        if selected_models:
            missing = [name for name in selected_models if name not in all_models]
            if missing:
                raise ValueError(f"Unknown traditional baseline models requested: {missing}")
            self.models = {name: all_models[name] for name in selected_models}
        else:
            self.models = all_models
        self.fitted_models = {}
        self.raw_feature_columns = None
        self.train_columns = None

    @staticmethod
    def _decision_label(pred):
        return "REJECT" if int(pred) == 1 else "APPROVE"

    @staticmethod
    def _tool_description(name):
        descriptions = {
            "Logistic_Regression": "linear probability-style baseline for masked tabular credit signals",
            "Decision_Tree": "single-tree rule baseline for nonlinear masked tabular splits",
            "Random_Forest": "bagged tree ensemble baseline for masked tabular nonlinearities",
            "SVM": "margin-based nonlinear classifier over standardized masked tabular features",
            "Neural_Network": "small MLP baseline over standardized masked tabular features",
            "XGBoost": "boosted-tree ensemble baseline over masked tabular features",
        }
        return descriptions.get(name, "masked tabular baseline")

    @staticmethod
    def _prepare_feature_frame(feature_df):
        X = feature_df.copy()

        # 1. Auto-fill numeric missing values
        num_cols = X.select_dtypes(include=['number']).columns
        X[num_cols] = X[num_cols].fillna(X[num_cols].median().fillna(0))

        # 2. Auto-fill categorical missing values
        cat_cols = X.select_dtypes(include=['object', 'category']).columns
        X[cat_cols] = X[cat_cols].fillna('Unknown')

        # 3. One-hot encode categorical variables
        X = pd.get_dummies(X)

        # 4. Clean XGBoost-incompatible column names
        X.columns = [re.sub(r'[\[\]<]', '_', str(col)) for col in X.columns]
        return X

    def prepare_data(self, df, target_col='ground_truth'):
        """
        将 DataFrame 转换为 X 和 y。自动处理缺失值和类别特征，并清理 XGBoost 不兼容的列名。
        """
        X = df.drop(columns=[target_col]).copy()
        y = df[target_col]
        X = self._prepare_feature_frame(X)
        return X, y

    def train_all(self, train_df, verbose=True):
        if verbose:
            print(">>> Training Traditional ML Baselines...")
        if XGBOOST_IMPORT_ERROR is not None:
            if verbose:
                print(f"  [!] Skipping XGBoost: {XGBOOST_IMPORT_ERROR}")
        X_train, y_train = self.prepare_data(train_df)
        self.raw_feature_columns = [col for col in train_df.columns if col != 'ground_truth']
        self.train_columns = X_train.columns  # 记住训练集的列，保证测试集对齐

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            self.fitted_models[name] = model
            if verbose:
                print(f"  [+] {name} trained.")

    def evaluate_all(self, test_df):
        X_test, y_test = self.prepare_data(test_df)
        # 对齐列名（处理独热编码后测试集可能缺失某些类别列的情况）
        X_test = X_test.reindex(columns=self.train_columns, fill_value=0)

        results = {}
        for name, model in self.fitted_models.items():
            y_pred = model.predict(X_test)
            try:
                y_prob = model.predict_proba(X_test)[:, 1]
            except AttributeError:
                y_prob = y_pred  # 如果没有 proba，直接用 pred 替代

            results[name] = {
                "y_true": y_test.values,
                "y_pred": y_pred,
                "y_prob": y_prob
            }
        return results

    def score_features(self, raw_features):
        if not self.fitted_models or self.raw_feature_columns is None or self.train_columns is None:
            raise ValueError("Traditional baseline models must be trained before scoring a single applicant.")

        row = {col: raw_features.get(col, np.nan) for col in self.raw_feature_columns}
        row_df = pd.DataFrame([row], columns=self.raw_feature_columns)
        X_row = self._prepare_feature_frame(row_df)
        X_row = X_row.reindex(columns=self.train_columns, fill_value=0)

        results = {}
        for name, model in self.fitted_models.items():
            pred = int(model.predict(X_row)[0])
            if hasattr(model, "predict_proba"):
                default_prob = float(model.predict_proba(X_row)[0, 1])
            else:
                default_prob = float(pred)
            results[name] = {
                "pred": pred,
                "default_prob": default_prob,
                "approve_prob": 1.0 - default_prob,
            }
        return results

    def summarize_features(self, raw_features):
        results = self.score_features(raw_features)
        reject_votes = sum(item["pred"] for item in results.values())
        approve_votes = len(results) - reject_votes
        avg_default_prob = float(np.mean([item["default_prob"] for item in results.values()]))

        lines = ["Masked traditional-ML tool panel from fair training data:"]
        if reject_votes == approve_votes:
            lines.append(
                f"- Tool vote is mixed ({approve_votes} APPROVE vs {reject_votes} REJECT); use this only as weak calibration."
            )
        else:
            consensus = "REJECT" if reject_votes > approve_votes else "APPROVE"
            lines.append(
                f"- Tool vote leans {consensus} ({approve_votes} APPROVE vs {reject_votes} REJECT); treat it as secondary reference."
            )
        lines.append(f"- Mean default probability across tools: {avg_default_prob:.2f}.")

        for name, item in results.items():
            lines.append(
                f"- {name}: {self._decision_label(item['pred'])} "
                f"(default_prob={item['default_prob']:.2f})."
            )

        return "\n".join(lines)

    def available_tools(self):
        if self.fitted_models:
            return list(self.fitted_models.keys())
        return list(self.models.keys())

    def describe_available_tools(self):
        lines = ["Available masked traditional-ML tools:"]
        for name in self.available_tools():
            lines.append(f"- {name}: {self._tool_description(name)}.")
        return "\n".join(lines)

    def score_selected_tools(self, raw_features, tool_names=None):
        results = self.score_features(raw_features)
        if tool_names is None:
            return results
        return {name: results[name] for name in tool_names if name in results}

    def format_tool_outputs(self, raw_features, tool_names=None):
        results = self.score_selected_tools(raw_features, tool_names=tool_names)
        if not results:
            return "No traditional ML tools were called."

        reject_votes = sum(item["pred"] for item in results.values())
        approve_votes = len(results) - reject_votes
        avg_default_prob = float(np.mean([item["default_prob"] for item in results.values()]))

        lines = [
            "Manager-invoked traditional ML tool outputs:",
            f"- Invoked tools: {', '.join(results.keys())}.",
            f"- Tool vote summary: {approve_votes} APPROVE vs {reject_votes} REJECT; "
            f"mean default probability = {avg_default_prob:.2f}.",
        ]
        for name, item in results.items():
            lines.append(
                f"- {name}: {self._decision_label(item['pred'])} "
                f"(default_prob={item['default_prob']:.2f}, approve_prob={item['approve_prob']:.2f})."
            )
        return "\n".join(lines)


# ==========================================
# 2. LLM 单智能体 Baselines (对应论文 4.1.3)
# ==========================================

class LLMBaselines:
    """
    封装了论文中提到的单体大模型基线 (Zero-Shot, Few-Shot, CoT, Single-Agent Multi-Prompt)
    """
    ZERO_SHOT_PROMPT = (
        "You are a credit risk assessor. Based on the following applicant profile, "
        "determine if the applicant is a Good or Bad credit risk. "
        "Output STRICTLY 'Decision: APPROVE' for Good risk or 'Decision: REJECT' for Bad risk.\n\n"
    )
    FEW_SHOT_PROMPT_PREFIX = (
        "You are a credit risk assessor. Below are a few labeled training examples from the same task. "
        "Use them only as reference patterns; do not invent extra rules beyond the supplied fields. "
        "After reviewing the new applicant, output STRICTLY 'Decision: APPROVE' or 'Decision: REJECT' on a new line.\n\n"
        "=== Labeled Training Examples ===\n"
    )
    COT_PROMPT = (
        "You are a credit risk assessor. Based on the following applicant profile, "
        "determine if the applicant is a Good or Bad credit risk. "
        "Think step by step about their financial capacity, behavioral history, and risk factors. "
        "After your reasoning, you MUST output strictly 'Decision: APPROVE' or 'Decision: REJECT' on a new line.\n\n"
    )
    MULTI_PROMPT = (
        "You are a credit risk assessor. Evaluate this applicant from three perspectives:\n"
        "1. Financial Capacity (Income, Debt)\n"
        "2. Behavioral Credit (Repayment history)\n"
        "3. Fraud and Anomaly (Inconsistencies)\n"
        "Synthesize these perspectives. You MUST output strictly 'Decision: APPROVE' or 'Decision: REJECT' on a new line at the end.\n\n"
    )
    METHOD_TEMPERATURES = {
        "zero-shot": 0.1,
        "few-shot": 0.1,
        "chain-of-thought (cot)": 0.2,
        "cot": 0.2,
        "single-agent multi-prompt": 0.3,
    }

    def __init__(self, llm_agent, few_shot_examples=None):
        self.llm = llm_agent
        self.few_shot_examples = few_shot_examples or []

    @staticmethod
    def _decision_text(label):
        return "APPROVE" if int(label) == 0 else "REJECT"

    @staticmethod
    def _compact_profile(profile_text):
        """
        Few-shot 示例里只保留派生摘要和申请人字段，避免重复注入整段字典说明。
        """
        if "=== Derived Credit Summary ===" in profile_text:
            return profile_text.split("=== Derived Credit Summary ===", 1)[1].strip()
        if "=== Applicant Profile (Current Case) ===" in profile_text:
            return profile_text.split("=== Applicant Profile (Current Case) ===", 1)[1].strip()
        return profile_text.strip()

    def _build_few_shot_prompt(self):
        example_blocks = []
        for i, example in enumerate(self.few_shot_examples, start=1):
            compact_profile = self._compact_profile(example["profile_text"])
            example_blocks.append(
                f"Example {i}:\n"
                f"{compact_profile}\n"
                f"Decision: {self._decision_text(example['ground_truth'])}"
            )

        return (
            f"{self.FEW_SHOT_PROMPT_PREFIX}"
            f"{chr(10).join(example_blocks)}\n\n"
            "=== New Applicant ===\n"
        )

    def get_prompt_for_method(self, method_name):
        normalized = self._normalize_method_name(method_name)
        if normalized == "zero-shot":
            return self.ZERO_SHOT_PROMPT
        if normalized == "few-shot":
            if not self.few_shot_examples:
                return self.ZERO_SHOT_PROMPT
            return self._build_few_shot_prompt()
        if normalized in {"chain-of-thought (cot)", "cot"}:
            return self.COT_PROMPT
        if normalized == "single-agent multi-prompt":
            return self.MULTI_PROMPT
        raise ValueError(f"Unknown LLM baseline method: {method_name}")

    @staticmethod
    def _normalize_method_name(method_name):
        return str(method_name).strip().lower()

    def predict_with_method(self, method_name, profile_text, return_response=False):
        normalized = self._normalize_method_name(method_name)
        if normalized == "few-shot" and not self.few_shot_examples:
            return self.zero_shot_predict(profile_text, return_response=return_response)

        prompt = self.get_prompt_for_method(method_name)
        temperature = self.METHOD_TEMPERATURES.get(normalized, 0.1)
        response = None
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            response = self.llm.query(prompt, profile_text, temperature=temperature)
            if response is not None and str(response).strip():
                break
            if attempt < max_attempts:
                wait_seconds = 2 * attempt
                print(
                    f"[LLM Warning] Empty response for {method_name}; "
                    f"retrying same case ({attempt + 1}/{max_attempts}) after {wait_seconds}s...",
                    flush=True,
                )
                time.sleep(wait_seconds)

        if response is None or not str(response).strip():
            response = "ERROR: Empty LLM response after retries"
        decision = self._parse_decision(response)
        if return_response:
            return decision, response
        return decision

    def zero_shot_predict(self, profile_text, return_response=False):
        """Zero-Shot 预测"""
        return self.predict_with_method("Zero-Shot", profile_text, return_response=return_response)

    def few_shot_predict(self, profile_text, return_response=False):
        """Few-Shot 预测：只使用训练集中的掩码示例，不接触测试标签。"""
        if not self.few_shot_examples:
            return self.zero_shot_predict(profile_text, return_response=return_response)
        return self.predict_with_method("Few-Shot", profile_text, return_response=return_response)

    def cot_predict(self, profile_text, return_response=False):
        """Chain-of-Thought (CoT) 预测"""
        return self.predict_with_method("Chain-of-Thought (CoT)", profile_text, return_response=return_response)

    def multi_prompt_predict(self, profile_text, return_response=False):
        """Single-Agent Multi-Prompt 预测 (对应论文：单智能体处理多个信用评估视角)"""
        return self.predict_with_method("Single-Agent Multi-Prompt", profile_text, return_response=return_response)

    def _parse_decision(self, response):
        """解析 LLM 输出为 0 (Approve/Good) 或 1 (Reject/Bad)"""
        response_text = str(response or "").strip()
        if not response_text:
            return 1
        upper_resp = response_text.upper()
        if "APPROVE" in upper_resp and "REJECT" not in upper_resp:
            return 0
        elif "REJECT" in upper_resp and "APPROVE" not in upper_resp:
            return 1
        return 1 # 默认兜底为高风险
