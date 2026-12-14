# -*- coding: utf-8 -*-
"""情绪类别与互动量的关联：Kruskal-Wallis 秩和检验及 BH 校正的两两事后比较。

互动量（点赞+转发+评论）为右偏计数，组间比较用不依赖正态假设的秩方法；
效应量取 epsilon 方（ε² = (H - k + 1) / (n - k)）。
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

from settings import LABELS, TIMELINE_DIR

METRICS = [
    ("engagement", "互动量"),
    ("like_num", "点赞"),
    ("repost_num", "转发"),
    ("comment_num", "评论"),
]


def _bh(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty(len(ranked))
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def build_engagement(df):
    describe, tests, pairwise = analyse_engagement(df)
    describe.to_csv(
        TIMELINE_DIR / "engagement_describe.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    tests.to_csv(
        TIMELINE_DIR / "engagement_test.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    pairwise.to_csv(
        TIMELINE_DIR / "engagement_pairwise.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return describe, tests, pairwise


def analyse_engagement(df):
    """只计算不落盘，供界面按筛选条件即时重算。"""
    total = len(df)
    describe_rows = []
    test_rows = []
    for metric, metric_cn in METRICS:
        values = df[metric].to_numpy(dtype=float)
        labels = df["pred_label"].to_numpy()
        ranked = pd.Series(values).rank().to_numpy()
        groups = [(label, values[labels == label]) for label in LABELS if (labels == label).any()]
        for label, group in groups:
            mask = labels == label
            describe_rows.append({
                "metric": metric,
                "metric_cn": metric_cn,
                "label": label,
                "n": int(mask.sum()),
                "mean": float(group.mean()),
                "median": float(np.median(group)),
                "q1": float(np.quantile(group, 0.25)),
                "q3": float(np.quantile(group, 0.75)),
                "mean_rank": float(ranked[mask].mean()),
            })
        if len(groups) < 2:
            continue
        if np.unique(values).size == 1:
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = kruskal(*[group for _, group in groups])
        k = len(groups)
        epsilon_squared = (
            float((statistic - k + 1) / (total - k)) if total > k else np.nan
        )
        test_rows.append({
            "metric": metric,
            "metric_cn": metric_cn,
            "test": "Kruskal-Wallis",
            "n": int(total),
            "groups": int(k),
            "statistic": float(statistic),
            "df": int(k - 1),
            "p_value": float(p_value),
            "epsilon_squared": epsilon_squared,
        })

    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["q_value"] = _bh(tests["p_value"].to_numpy(dtype=float))
        tests["significant"] = tests["q_value"] <= 0.05

    pairwise = _pairwise_engagement(df)
    return pd.DataFrame(describe_rows), tests, pairwise


def _pairwise_engagement(df):
    """互动量的六类情绪两两 Mann-Whitney U 检验，p 值做 BH 校正。"""
    values = df["engagement"].to_numpy(dtype=float)
    labels = df["pred_label"].to_numpy()
    rows = []
    for left, right in combinations(LABELS, 2):
        group_a = values[labels == left]
        group_b = values[labels == right]
        if not len(group_a) or not len(group_b):
            continue
        _, p_value = mannwhitneyu(group_a, group_b, alternative="two-sided")
        rows.append({
            "group_a": left,
            "group_b": right,
            "n_a": int(len(group_a)),
            "n_b": int(len(group_b)),
            "median_a": float(np.median(group_a)),
            "median_b": float(np.median(group_b)),
            "p_value": float(p_value),
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["q_value"] = _bh(table["p_value"].to_numpy(dtype=float))
        table["significant"] = table["q_value"] <= 0.05
    return table
