import pandas as pd
import yaml
import os
from colorama import Fore, Style, init

init(autoreset=True)


PERCENT_SCALE = 10 ** 2


class DataLoader:
    def __init__(self, config_path="config.yaml"):
        # 加载配置文件
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.dataset_config = self.config.get('datasets', {})
        # self.fairness_config = self.config.get('settings', {}).get('fairness', {})

        self.df = None
        # 内部统一使用 'ground_truth' 作为目标列
        self.target_col = 'ground_truth'
        self.data_dictionary_text = ""  # <--- 新增：用于存储读取到的字典文本
        self.current_dataset = None

    def is_fairness_mask_enabled(self):
        """
        Resolve fairness masking from the ablation switch first, then the
        dataset-level fairness configuration. This keeps the w/o fairness-mask
        ablation aligned across profile construction and fitted priors.
        """
        ablation_cfg = self.config.get('ablation', {})
        if 'fairness_mask' in ablation_cfg:
            return bool(ablation_cfg.get('fairness_mask'))
        if 'fairness_masking' in ablation_cfg:
            return bool(ablation_cfg.get('fairness_masking'))
        return bool(self.fairness_config.get('mask_sensitive_attributes', False))

    def load_dataset(self, dataset_name):
        """
        加载指定的信用评估数据集并自动处理标签，防止数据泄露。
        同时输出详尽的数据大盘统计与公平性特征分布。
        """
        if dataset_name not in self.dataset_config:
            raise ValueError(f"Dataset '{dataset_name}' not found in {self.config_path}")

        dataset_info = self.dataset_config[dataset_name]
        self.current_dataset = dataset_name
        self.fairness_config = dataset_info.get('fairness', {})

        file_path = dataset_info['path']
        dict_path = dataset_info.get('dictionary_path', None)

        original_target_col = dataset_info.get('target_column', 'ground_truth')
        bad_values = dataset_info.get('bad_values', [1])
        good_values = dataset_info.get('good_values', [0])

        if not os.path.exists(file_path):
            print(f"{Fore.RED}Error: Dataset file not found at {file_path}{Style.RESET_ALL}")
            return None

        # 1. 读取字典
        if dict_path and os.path.exists(dict_path):
            try:
                with open(dict_path, 'r', encoding='utf-8') as f:
                    self.data_dictionary_text = f.read().strip()
                print(f"{Fore.GREEN}[Data Team] Successfully loaded data dictionary from {dict_path}{Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.YELLOW}[Warning] Could not read dictionary: {e}{Style.RESET_ALL}")
        else:
            print(
                f"{Fore.YELLOW}[Warning] No data dictionary provided. LLM will infer feature meanings blindly.{Style.RESET_ALL}")

        # 2. 读取 CSV
        self.df = pd.read_csv(file_path)

        if original_target_col not in self.df.columns:
            raise ValueError(f"CRITICAL ERROR: The column '{original_target_col}' is missing in {dataset_name}.")

        print(f"{Fore.CYAN}[Data Team] Standardizing target column '{original_target_col}'...{Style.RESET_ALL}")
        self.df[original_target_col] = self.df[original_target_col].astype(str).str.strip().str.lower()
        bad_lower = [str(v).strip().lower() for v in bad_values]
        good_lower = [str(v).strip().lower() for v in good_values]

        def map_target(val):
            if val in bad_lower:
                return 1
            elif val in good_lower:
                return 0
            else:
                return None

        self.df['ground_truth'] = self.df[original_target_col].apply(map_target)

        # 清除无法映射的脏数据
        dropped_count = self.df['ground_truth'].isna().sum()
        if dropped_count > 0:
            self.df = self.df.dropna(subset=['ground_truth'])
            print(
                f"{Fore.YELLOW}[Data Team] Dropped {dropped_count} rows with undefined target statuses.{Style.RESET_ALL}")

        self.df['ground_truth'] = self.df['ground_truth'].astype(int)

        # 毁尸灭迹，防止特征泄露
        if original_target_col != 'ground_truth':
            self.df = self.df.drop(columns=[original_target_col])

        # =====================================================================
        # 新增：数据大盘与公平性统计日志 (Data Profiling & Fairness Logging)
        # =====================================================================
        print(f"\n{Fore.BLUE}{Style.BRIGHT}=== DATASET PROFILING: {dataset_name.upper()} ==={Style.RESET_ALL}")

        # A. 打印 Target 分布
        total_valid = len(self.df)
        good_count = (self.df['ground_truth'] == 0).sum()
        bad_count = (self.df['ground_truth'] == 1).sum()
        print(f"{Fore.WHITE}Total Valid Records : {total_valid}")
        print(
            f"Target Distribution : {Fore.GREEN}{good_count} Good (0) [{good_count / total_valid * PERCENT_SCALE:.1f}%]{Fore.WHITE} | {Fore.RED}{bad_count} Bad (1) [{bad_count / total_valid * PERCENT_SCALE:.1f}%]{Style.RESET_ALL}")

        # B. 打印 Fairness 屏蔽列
        mask_enabled = self.is_fairness_mask_enabled()
        sensitive_cols = self.fairness_config.get('sensitive_columns', [])
        if mask_enabled and sensitive_cols:
            print(f"{Fore.MAGENTA}Fairness Masking    : ACTIVE for {sensitive_cols}{Style.RESET_ALL}")
        else:
            print(f"{Fore.YELLOW}Fairness Masking    : INACTIVE OR NO COLUMNS DEFINED{Style.RESET_ALL}")

        # C. 打印 Privileged vs Unprivileged 分布
        test_col = self.fairness_config.get('test_fairness_column')
        priv_val = self.fairness_config.get('privileged_value', self.fairness_config.get('privileged_threshold'))

        if test_col and priv_val is not None and test_col in self.df.columns:
            priv_count = 0
            valid_test_count = 0

            for val in self.df[test_col]:
                if pd.isna(val):
                    continue
                valid_test_count += 1
                is_priv = False

                # 智能复用之前的匹配逻辑
                if isinstance(priv_val, list):
                    clean_list = [str(v).strip().lower() for v in priv_val]
                    is_priv = (str(val).strip().lower() in clean_list)
                else:
                    try:
                        is_priv = (float(val) > float(priv_val))
                    except ValueError:
                        is_priv = (str(val).strip().lower() == str(priv_val).strip().lower())

                if is_priv:
                    priv_count += 1

            if valid_test_count > 0:
                unpriv_count = valid_test_count - priv_count

                if isinstance(priv_val, list):
                    rule_str = f"in {priv_val}"
                elif isinstance(priv_val, (int, float)) or str(priv_val).isdigit():
                    rule_str = f"> {priv_val}"
                else:
                    rule_str = f"== '{priv_val}'"

                print(f"{Fore.MAGENTA}Fairness Test Column: '{test_col}' (Rule: {rule_str}){Style.RESET_ALL}")
                print(
                    f"{Fore.MAGENTA}Demographic Split   : {priv_count} Privileged [{priv_count / valid_test_count * PERCENT_SCALE:.1f}%] | {unpriv_count} Unprivileged [{unpriv_count / valid_test_count * PERCENT_SCALE:.1f}%]{Style.RESET_ALL}")
            else:
                print(
                    f"{Fore.YELLOW}Demographic Split   : '{test_col}' contains only empty/NaN values.{Style.RESET_ALL}")
        elif test_col and test_col not in self.df.columns:
            print(f"{Fore.YELLOW}Fairness Test Column: '{test_col}' NOT FOUND in dataset.{Style.RESET_ALL}")

        print(f"{Fore.BLUE}{Style.BRIGHT}==============================================={Style.RESET_ALL}\n")

        return self.df

    def _get_sensitive_actual_columns(self, columns):
        sensitive_cols = self.fairness_config.get('sensitive_columns', [])
        actual_sensitive = []
        for col in sensitive_cols:
            for actual_col in columns:
                if col.lower() in actual_col.lower() and actual_col not in actual_sensitive:
                    actual_sensitive.append(actual_col)
        return actual_sensitive

    def _get_selected_feature_columns(self, columns):
        """
        为不同数据集选择更接近真实授信时点的特征，减少无关噪声与结果泄露。
        """
        def is_identifier_column(col_name):
            normalized = str(col_name).strip().lower()
            return normalized in {
                "id", "loan_id", "member_id", "application_id",
                "customer_id", "account_id", "record_id"
            } or normalized.endswith("_id")

        candidate_columns = [col for col in columns if col != self.target_col and not is_identifier_column(col)]

        if self.current_dataset and self.current_dataset.startswith("dataset_A"):
            lending_club_origination_cols = [
                "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
                "emp_length", "home_ownership", "annual_inc", "verification_status",
                "purpose", "title", "zip_code", "addr_state", "dti", "delinq_2yrs",
                "earliest_cr_line", "inq_last_6mths", "open_acc", "pub_rec",
                "revol_bal", "revol_util", "total_acc", "application_type",
                "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
                "bc_util", "mort_acc", "num_actv_bc_tl", "num_bc_sats",
                "num_il_tl", "num_sats", "pct_tl_nvr_dlq",
                "pub_rec_bankruptcies", "tax_liens", "disbursement_method"
            ]
            selected = [col for col in lending_club_origination_cols if col in candidate_columns]
            if selected:
                return selected

        return candidate_columns

    def get_baseline_dataframe(self, mask_sensitive=True):
        """
        为传统 ML baseline 提供与 CRAM 更一致的训练数据：
        1) 使用同一批筛选后的授信特征
        2) 可选移除敏感列，避免 baseline 在特征集上占优势
        """
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        feature_cols = self._get_selected_feature_columns(self.df.columns)
        baseline_df = self.df[feature_cols + [self.target_col]].copy()

        if mask_sensitive:
            sensitive_actual = self._get_sensitive_actual_columns(feature_cols)
            baseline_df = baseline_df.drop(columns=sensitive_actual, errors='ignore')

        return baseline_df

    def _apply_fairness_mask(self, row_series):
        """
        RQ4 核心机制：公平性脱敏 (Fairness through Blindness)
        如果配置中开启了 mask_sensitive_attributes，则屏蔽相关人口统计学特征
        """
        mask_enabled = self.is_fairness_mask_enabled()
        sensitive_cols = self.fairness_config.get('sensitive_columns', [])

        processed_row = row_series.copy()

        if mask_enabled:
            masked_count = 0
            for col in sensitive_cols:
                # 模糊匹配列名，防止大小写或空格问题
                for actual_col in processed_row.index:
                    if col.lower() in actual_col.lower():
                        processed_row[actual_col] = "[MASKED FOR FAIRNESS]"
                        masked_count += 1
            # 可以在 debug 时打印屏蔽了多少个字段
            # if masked_count > 0:
            #    print(f"  -> Applied fairness mask to {masked_count} attributes.")

        return processed_row

    @staticmethod
    def _fmt_number(value):
        if pd.isna(value):
            return "MISSING"
        if isinstance(value, float):
            if value.is_integer():
                return str(int(value))
            return f"{value:.2f}"
        return str(value)

    @staticmethod
    def _safe_float(value):
        if pd.isna(value):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _build_decision_protocol(self):
        protocol = [
            "- Use only the fields and derived metrics shown below.",
            "- Do not cite external regulations, lender-specific policies, or macroeconomic facts not present in the profile.",
            "- Missing values are unknown; do not convert a missing field into numeric 0 unless the profile explicitly says 0.",
            "- Do not invent generic approval cutoffs or affordability thresholds (for example 30%, 35%, or 40%) unless they are explicitly given in the profile."
        ]

        if self.current_dataset and self.current_dataset.startswith("dataset_A"):
            protocol.append("- Only origination-time features are retained; post-outcome payment and recovery fields are intentionally excluded to avoid leakage.")
        elif self.current_dataset and self.current_dataset.startswith("dataset_B"):
            protocol.append("- For this benchmark, treat Loan_Amount_Term as the repayment term in months; trust the derived burden ratios below over ad hoc unit reinterpretation.")
            protocol.append("- Missing Credit_History is unresolved downside risk: treat it more conservatively than observed positive history, and do not let low PTI alone offset it.")

        return protocol

    def _build_derived_summary(self, features):
        lines = []

        if self.current_dataset and self.current_dataset.startswith("dataset_A"):
            loan_amnt = self._safe_float(features.get("loan_amnt"))
            annual_inc = self._safe_float(features.get("annual_inc"))
            installment = self._safe_float(features.get("installment"))
            dti = self._safe_float(features.get("dti"))
            revol_util = self._safe_float(features.get("revol_util"))
            inq_6m = self._safe_float(features.get("inq_last_6mths"))
            delinq = self._safe_float(features.get("delinq_2yrs"))

            if annual_inc and annual_inc > 0:
                monthly_income = annual_inc / 12.0
                lines.append(f"- Derived monthly income: {monthly_income:.2f}")
                if installment is not None:
                    lines.append(f"- Installment-to-income ratio: {installment / monthly_income:.3f}")
                if loan_amnt is not None:
                    lines.append(f"- Loan-to-annual-income ratio: {loan_amnt / annual_inc:.3f}")

            if dti is not None:
                lines.append(f"- Reported debt-to-income ratio: {dti:.2f}")
            if revol_util is not None:
                lines.append(f"- Revolving utilization: {revol_util:.2f}")
            if inq_6m is not None:
                lines.append(f"- Inquiries in last 6 months: {inq_6m:.0f}")
            if delinq is not None:
                lines.append(f"- Delinquencies in last 2 years: {delinq:.0f}")

        elif self.current_dataset and self.current_dataset.startswith("dataset_B"):
            applicant_income = self._safe_float(features.get("ApplicantIncome"))
            co_income = self._safe_float(features.get("CoapplicantIncome"))
            loan_amount = self._safe_float(features.get("LoanAmount"))
            term = self._safe_float(features.get("Loan_Amount_Term"))
            credit_history = features.get("Credit_History")

            total_income = None
            if applicant_income is not None:
                total_income = applicant_income + (co_income or 0.0)
                lines.append(f"- Total monthly income: {total_income:.2f}")

            if loan_amount is not None and total_income and total_income > 0:
                loan_value = loan_amount * 1e3
                loan_to_annual_income = loan_value / (12.0 * total_income)
                lines.append(f"- Loan-to-annual-income ratio: {loan_to_annual_income:.3f}")
                if term is not None and term > 0:
                    installment_proxy = loan_value / term
                    lines.append(f"- Estimated monthly installment proxy: {installment_proxy:.2f}")
                    lines.append(f"- Estimated payment-to-income ratio: {installment_proxy / total_income:.3f}")

            if pd.isna(credit_history):
                lines.append("- Credit_History is missing (unknown), not numeric 0.")
            elif self._safe_float(credit_history) is not None:
                lines.append(f"- Credit_History observed value: {self._safe_float(credit_history):.0f}")

        elif self.current_dataset and self.current_dataset.startswith("dataset_C"):
            duration = self._safe_float(features.get("duration_months"))
            credit_amount = self._safe_float(features.get("credit_amount"))
            age = self._safe_float(features.get("age"))
            installment_rate = self._safe_float(features.get("installment_rate"))
            existing_credits = self._safe_float(features.get("existing_credits"))

            if credit_amount is not None and duration and duration > 0:
                lines.append(f"- Average monthly principal proxy: {credit_amount / duration:.2f}")
                lines.append(f"- Credit-amount-to-duration ratio: {credit_amount / duration:.2f}")
            if installment_rate is not None:
                lines.append(f"- Installment rate category value: {installment_rate:.0f}")
            if age is not None:
                lines.append(f"- Applicant age: {age:.0f}")
            if existing_credits is not None:
                lines.append(f"- Existing credits at this bank: {existing_credits:.0f}")

        return lines

    def format_to_natural_language(self, features, derived_lines=None):
        """
        动态组装：如果存在字典，则前置字典说明，再附加具体的申请人数据
        """
        profile_text = ""

        # 如果成功加载了字典，就拼接到最上方
        if self.data_dictionary_text:
            profile_text += f"=== Data Dictionary (Feature Definitions) ===\n{self.data_dictionary_text}\n=============================================\n\n"

        protocol = self._build_decision_protocol()
        if protocol:
            profile_text += "=== Decision Protocol ===\n"
            for line in protocol:
                profile_text += f"{line}\n"
            profile_text += "\n"

        if derived_lines:
            profile_text += "=== Derived Credit Summary ===\n"
            for line in derived_lines:
                profile_text += f"{line}\n"
            profile_text += "\n"

        profile_text += "=== Applicant Profile (Current Case) ===\n"
        for col, val in features.items():
            profile_text += f"- {col}: {self._fmt_number(val)}\n"

        return profile_text

    def get_applicant_data(self, index):
        """
        供主循环调用，每次获取一个借款人的完整信息包
        """
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        if index >= len(self.df):
            return None  # 遍历结束

        row = self.df.iloc[index]

        # 1. 直接提取真实标签 (因为你保证了 CSV 里已经是 1=Bad, 0=Good)
        actual_outcome = int(row[self.target_col])

        # 2. 剥离标签，防止数据泄露给 LLM
        features = row.drop(labels=[self.target_col])
        features = features[self._get_selected_feature_columns(features.index)]

        # 3. 执行 Data Team 的公平性脱敏
        safe_features = self._apply_fairness_mask(features)
        derived_lines = self._build_derived_summary(features)

        # 4. 转化为自然语言文本
        profile_text = self.format_to_natural_language(safe_features, derived_lines=derived_lines)

        return {
            "applicant_id": index,
            "raw_features": features.to_dict(),
            "profile_text": profile_text,
            "ground_truth": actual_outcome
        }

    def get_total_applicants(self):
        return len(self.df) if self.df is not None else 0
