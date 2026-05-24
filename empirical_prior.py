import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


LOAN_AMOUNT_SCALE = 1e3


class SingleClassDefaultModel:
    """Small sklearn-like fallback for smoke splits with only one target class."""

    def __init__(self, label):
        self.label = int(label)

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.full(len(x), self.label, dtype=int)

    def predict_proba(self, x):
        probs = np.zeros((len(x), 2), dtype=float)
        probs[:, self.label] = 1.0
        return probs


class MaskedEmpiricalPrior:
    """
    Fair tabular prior trained only on masked training features.
    It gives the manager a compact, non-sensitive empirical view of similar cases.
    """

    def __init__(self, random_state=42, k_neighbors=5):
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.fitted = False

    @staticmethod
    def _safe_float(value):
        if pd.isna(value):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _decision_label(pred):
        return "REJECT" if int(pred) == 1 else "APPROVE"

    def _engineer_stats(self, df):
        stats_df = df.copy()

        if {"ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"}.issubset(stats_df.columns):
            applicant_income = pd.to_numeric(stats_df["ApplicantIncome"], errors="coerce")
            co_income = pd.to_numeric(stats_df["CoapplicantIncome"], errors="coerce").fillna(0.0)
            loan_amount = pd.to_numeric(stats_df["LoanAmount"], errors="coerce")
            term = pd.to_numeric(stats_df["Loan_Amount_Term"], errors="coerce")

            total_income = applicant_income + co_income
            stats_df["total_income"] = total_income

            with np.errstate(divide="ignore", invalid="ignore"):
                stats_df["lti"] = loan_amount * LOAN_AMOUNT_SCALE / (12.0 * total_income)
                stats_df["pti"] = loan_amount * LOAN_AMOUNT_SCALE / term / total_income

            stats_df["lti_bucket"] = pd.cut(
                stats_df["lti"],
                [-np.inf, 1.0, 1.5, 2.0, np.inf],
                labels=["<=1.0", "1.0-1.5", "1.5-2.0", ">2.0"]
            )
            stats_df["term_bucket"] = pd.cut(
                term,
                [-np.inf, 240, 360, np.inf],
                labels=["<=240", "241-360", ">360"]
            )

        if "Credit_History" in stats_df.columns:
            credit_hist = pd.to_numeric(stats_df["Credit_History"], errors="coerce")
            stats_df["credit_history_bucket"] = credit_hist.fillna(-1).astype(float)

        return stats_df

    def _prepare_features(self, df, fit=False):
        work = df.copy()

        for col in self.numeric_cols:
            work[col] = pd.to_numeric(work[col], errors="coerce").fillna(self.numeric_fill_values[col])

        for col in self.categorical_cols:
            work[col] = work[col].fillna("Unknown").astype(str)

        work = pd.get_dummies(work, columns=self.categorical_cols)

        if fit:
            self.encoded_columns = list(work.columns)
            return work.astype(float)

        return work.reindex(columns=self.encoded_columns, fill_value=0.0).astype(float)

    def fit(self, train_df, target_col="ground_truth"):
        if target_col not in train_df.columns:
            raise ValueError(f"Expected target column '{target_col}' in training dataframe.")

        self.target_col = target_col
        self.feature_columns = [col for col in train_df.columns if col != target_col]

        feature_df = train_df[self.feature_columns].copy().reset_index(drop=True)
        self.train_feature_df = feature_df
        self.train_stats_df = self._engineer_stats(feature_df).reset_index(drop=True)
        self.train_y = train_df[target_col].astype(int).reset_index(drop=True)

        self.numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
        self.categorical_cols = [col for col in self.feature_columns if col not in self.numeric_cols]
        self.numeric_fill_values = feature_df[self.numeric_cols].apply(pd.to_numeric, errors="coerce").median().fillna(0.0).to_dict()

        encoded = self._prepare_features(feature_df, fit=True)
        self.train_encoded = encoded.reset_index(drop=True)
        unique_classes = sorted(self.train_y.unique().tolist())
        self.single_class_label = unique_classes[0] if len(unique_classes) == 1 else None

        self.tree_model = DecisionTreeClassifier(
            random_state=self.random_state,
            max_depth=4,
            min_samples_leaf=3
        )
        self.rf_model = RandomForestClassifier(
            random_state=self.random_state,
            n_estimators=300,
            min_samples_leaf=2
        )
        self.lr_scaler = StandardScaler()
        self.nn_scaler = StandardScaler()
        if self.single_class_label is None:
            self.lr_model = LogisticRegression(
                random_state=self.random_state,
                max_iter=10 ** 3
            )
        else:
            self.lr_model = SingleClassDefaultModel(self.single_class_label)

        self.tree_model.fit(self.train_encoded, self.train_y)
        self.rf_model.fit(self.train_encoded, self.train_y)

        scaled_for_lr = self.lr_scaler.fit_transform(self.train_encoded)
        self.lr_model.fit(scaled_for_lr, self.train_y)

        scaled_for_nn = self.nn_scaler.fit_transform(self.train_encoded)
        self.nn_model = NearestNeighbors(
            n_neighbors=min(self.k_neighbors, len(self.train_encoded)),
            metric="euclidean"
        )
        self.nn_model.fit(scaled_for_nn)

        self.fitted = True

    def _row_dataframe(self, raw_features):
        row = {col: raw_features.get(col, np.nan) for col in self.feature_columns}
        return pd.DataFrame([row], columns=self.feature_columns)

    def _tree_path_summary(self, encoded_row):
        tree = self.tree_model.tree_
        feature_names = self.train_encoded.columns.tolist()
        node_indicator = self.tree_model.decision_path(encoded_row)
        leaf_id = self.tree_model.apply(encoded_row)[0]
        path_lines = []

        for node_id in node_indicator.indices[node_indicator.indptr[0]: node_indicator.indptr[1]]:
            if node_id == leaf_id:
                continue

            feature_index = tree.feature[node_id]
            threshold = tree.threshold[node_id]
            feature_name = feature_names[feature_index]
            feature_value = encoded_row.iloc[0, feature_index]
            comparator = "<=" if feature_value <= threshold else ">"
            path_lines.append(f"{feature_name} {comparator} {threshold:.2f}")

        predicted = self._decision_label(self.tree_model.predict(encoded_row)[0])
        return f"Decision-tree path: {' AND '.join(path_lines)} -> {predicted}."

    def _group_stat_lines(self, row_stats):
        lines = []

        if "credit_history_bucket" in self.train_stats_df.columns and "credit_history_bucket" in row_stats:
            same_credit = self.train_stats_df["credit_history_bucket"] == row_stats["credit_history_bucket"]
            same_credit_count = int(same_credit.sum())
            if same_credit_count >= 8:
                same_credit_defaults = int(self.train_y[same_credit].sum())
                same_credit_rate = same_credit_defaults / same_credit_count
                if same_credit_rate >= 0.75 or same_credit_rate <= 0.25:
                    lines.append(
                        f"Same credit-history cohort: {same_credit_defaults}/{same_credit_count} defaulted in training."
                    )

            if "lti_bucket" in self.train_stats_df.columns and pd.notna(row_stats.get("lti_bucket")):
                same_credit_lti = same_credit & (self.train_stats_df["lti_bucket"] == row_stats["lti_bucket"])
                same_credit_lti_count = int(same_credit_lti.sum())
                if same_credit_lti_count >= 6:
                    same_credit_lti_defaults = int(self.train_y[same_credit_lti].sum())
                    same_credit_lti_rate = same_credit_lti_defaults / same_credit_lti_count
                    if same_credit_lti_rate >= 0.75 or same_credit_lti_rate <= 0.25:
                        lines.append(
                            f"Same credit-history + leverage bucket: {same_credit_lti_defaults}/{same_credit_lti_count} defaulted."
                        )

        if {"Credit_History", "Self_Employed", "Property_Area"}.issubset(self.train_feature_df.columns):
            row_credit = self._safe_float(row_stats.get("Credit_History"))
            row_emp = row_stats.get("Self_Employed")
            row_area = row_stats.get("Property_Area")

            if row_emp is not None and row_area is not None:
                mask = pd.Series(True, index=self.train_feature_df.index)
                if row_credit is None:
                    mask &= pd.to_numeric(self.train_feature_df["Credit_History"], errors="coerce").isna()
                else:
                    mask &= pd.to_numeric(self.train_feature_df["Credit_History"], errors="coerce") == row_credit
                mask &= self.train_feature_df["Self_Employed"].fillna("Unknown").astype(str) == str(row_emp)
                mask &= self.train_feature_df["Property_Area"].fillna("Unknown").astype(str) == str(row_area)

                mask_count = int(mask.sum())
                if mask_count >= 6:
                    mask_defaults = int(self.train_y[mask].sum())
                    mask_rate = mask_defaults / mask_count
                    if mask_rate >= 0.75 or mask_rate <= 0.25:
                        lines.append(
                            f"Same credit-history + employment/area cohort: {mask_defaults}/{mask_count} defaulted."
                        )

        return lines

    def summarize(self, raw_features):
        if not self.fitted:
            return "Masked empirical prior unavailable."

        signal = self.score_features(raw_features)
        row_stats = signal["row_stats"]
        encoded_row = signal["encoded_row"]
        tree_pred = signal["tree_pred"]
        tree_prob = signal["tree_prob"]
        rf_prob = signal["rf_prob"]
        rf_pred = signal["rf_pred"]
        lr_prob = signal["lr_prob"]
        lr_pred = signal["lr_pred"]
        neighbor_defaults = signal["neighbor_defaults"]
        neighbor_total = signal["neighbor_total"]
        neighbor_pred = signal["neighbor_pred"]

        votes = [tree_pred, rf_pred, lr_pred, neighbor_pred]
        vote_score = int(sum(votes))
        if vote_score >= 3:
            consensus = 1
            prior_mode = "moderate" if vote_score == 3 else "strong"
        elif vote_score <= 1:
            consensus = 0
            prior_mode = "moderate" if vote_score == 1 else "strong"
        else:
            consensus = None
            prior_mode = "mixed"

        avg_default_prob = float(np.mean([tree_prob, rf_prob, lr_prob, neighbor_defaults / max(neighbor_total, 1)]))

        lines = ["Masked empirical prior from fair training data:"]

        if consensus is None:
            lines.append(
                "- Mixed empirical prior: treat this as weak calibration only; it must not override stronger visible case facts."
            )
        else:
            lines.append(
                f"- {prior_mode.title()} empirical prior: {self._decision_label(consensus)} "
                f"(Tree={self._decision_label(tree_pred)}, RF={self._decision_label(rf_pred)}, "
                f"LogReg={self._decision_label(lr_pred)}, Neighbors={neighbor_defaults}/{neighbor_total} defaulted)."
            )

        lines.append(
            f"- Average default probability across priors: {avg_default_prob:.2f} "
            f"(Tree={tree_prob:.2f}, RF={rf_prob:.2f}, LogReg={lr_prob:.2f})."
        )

        if consensus is not None and tree_pred == consensus:
            lines.append(f"- {self._tree_path_summary(encoded_row)}")

        neighbor_rate = neighbor_defaults / max(neighbor_total, 1)
        if neighbor_rate >= 0.8 or neighbor_rate <= 0.2:
            lines.append(
                f"- Nearest masked training cases: {neighbor_defaults}/{neighbor_total} defaulted."
            )

        lines.extend(f"- {line}" for line in self._group_stat_lines(row_stats))
        return "\n".join(lines)

    def score_features(self, raw_features):
        if not self.fitted:
            raise ValueError("MaskedEmpiricalPrior must be fitted before scoring.")

        row_df = self._row_dataframe(raw_features)
        row_stats = self._engineer_stats(row_df).iloc[0].to_dict()
        encoded_row = self._prepare_features(row_df, fit=False)

        tree_pred = int(self.tree_model.predict(encoded_row)[0])
        tree_prob = self._default_probability(self.tree_model, encoded_row)
        rf_prob = self._default_probability(self.rf_model, encoded_row)
        rf_pred = int(rf_prob >= 0.5)

        scaled_lr = self.lr_scaler.transform(encoded_row)
        lr_prob = self._default_probability(self.lr_model, scaled_lr)
        lr_pred = int(lr_prob >= 0.5)

        scaled_nn = self.nn_scaler.transform(encoded_row)
        _, indices = self.nn_model.kneighbors(scaled_nn)
        neighbor_outcomes = self.train_y.iloc[indices[0]].tolist()
        neighbor_defaults = int(sum(neighbor_outcomes))
        neighbor_total = len(neighbor_outcomes)
        neighbor_pred = int((neighbor_defaults / max(neighbor_total, 1)) >= 0.5)

        return {
            "row_stats": row_stats,
            "encoded_row": encoded_row,
            "tree_pred": tree_pred,
            "tree_prob": tree_prob,
            "rf_prob": rf_prob,
            "rf_pred": rf_pred,
            "lr_prob": lr_prob,
            "lr_pred": lr_pred,
            "neighbor_defaults": neighbor_defaults,
            "neighbor_total": neighbor_total,
            "neighbor_pred": neighbor_pred,
        }

    @staticmethod
    def _default_probability(model, x):
        probabilities = model.predict_proba(x)
        classes = getattr(model, "classes_", np.array([0, 1]))
        if 1 in classes:
            default_idx = list(classes).index(1)
            return float(probabilities[0][default_idx])
        return 0.0
