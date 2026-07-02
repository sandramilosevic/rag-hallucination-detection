from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, pearsonr, ttest_ind
import numpy as np
import pandas as pd
from itertools import combinations
from torchmetrics.classification import BinaryCalibrationError
from sklearn.preprocessing import MinMaxScaler
import torch


def metrics_results(results_df, config: dict):
    output = results_df.groupby(["dataset", "model"])
    results = []

    for key, value in output:
        hallucination = value[value["label"] == 1]
        right_answer = value[value["label"] == 0]

        sgi_hallu = hallucination["sgi"]
        sgi_right = right_answer["sgi"]

        cohen_score = cohen_d(sgi_hallu, sgi_right)
        roc_auc_scores = compute_roc_auc(value["label"], value["sgi"])
        t_test_score = t_test(sgi_hallu, sgi_right)
        ece = compute_ece(value["label"], value["sgi"], config)
        results.append(
            {
                "dataset": key[0],
                "model": key[1],
                "cohen_d": cohen_score,
                "roc_auc": roc_auc_scores,
                "t_test": t_test_score,
                "ECE": ece,
            }
        )

    return results


def cohen_d(sgi_hallu, sgi_right):
    n1, n2 = len(sgi_hallu), len(sgi_right)
    v1, v2 = np.var(sgi_hallu, ddof=1), np.var(sgi_right, ddof=1)

    # Calculate pooled standard deviation
    s_pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))

    # Calculate Cohen's d
    return (np.mean(sgi_hallu) - np.mean(sgi_right)) / s_pooled


def compute_roc_auc(labels, sgi_values):
    score = roc_auc_score(labels, sgi_values)

    return score


def t_test(sgi_hallu, sgi_right):
    t_stats, p_val = ttest_ind(sgi_hallu, sgi_right, equal_var=False)

    return p_val


def correlation(results_df):
    results = []
    for dataset_name, dataset_df in results_df.groupby("dataset"):
        table = pd.pivot_table(
            dataset_df,
            index=dataset_df.groupby("model").cumcount(),
            values=["sgi"],
            columns=["model"],
        )

        models = list(combinations(table.columns, 2))

        for m1, m2 in models:
            pearson_corr, p = pearsonr(table[m1], table[m2])
            spearmanr_corr, p = spearmanr(table[m1], table[m2])
            results.append(
                {
                    "dataset": dataset_name,
                    "model_1": m1,
                    "model_2": m2,
                    "pearsonr": pearson_corr,
                    "spearmanr": spearmanr_corr,
                }
            )

    return results


def compute_ece(labels, sgi_values, config: dict):
    n_bins = config["ece"]["n_bins"]

    sgi_values = sgi_values.values.reshape(-1, 1)
    scaler = MinMaxScaler()
    normalized_data = scaler.fit_transform(sgi_values)
    calibration_error = BinaryCalibrationError(n_bins=n_bins, norm="l1")
    normalized_tensor = torch.tensor(normalized_data.squeeze(), dtype=torch.float32)
    labels_tensor = torch.tensor(labels.values, dtype=torch.long)
    return calibration_error(normalized_tensor, labels_tensor)
