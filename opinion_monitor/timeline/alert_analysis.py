# -*- coding: utf-8 -*-
"""基于滚动历史分位数的周级动态预警。"""
import pandas as pd

from data_processing import describe_subset, load_topic_mapping, representative_samples
from settings import (
    ALERT_MIN_HISTORY,
    ALERT_QUANTILE,
    ALERT_WINDOW,
    NEGATIVE_LABELS,
    TIMELINE_DIR,
)


def build_alerts(df, weekly, documents):
    """仅使用当前周之前的8周历史，避免用未来数据计算阈值。"""
    history = {
        column: weekly[column].shift(1).rolling(
            ALERT_WINDOW, min_periods=ALERT_MIN_HISTORY
        ).quantile(ALERT_QUANTILE)
        for column in ["n_posts", "negative_ratio"]
    }
    historical_median_n = weekly["n_posts"].shift(1).rolling(
        ALERT_WINDOW, min_periods=ALERT_MIN_HISTORY
    ).median()
    support = historical_median_n * 0.5
    week_groups = {week: group.index.to_numpy() for week, group in df.groupby("week_start")}
    id_to_topic, topic_names = load_topic_mapping()
    rows = []

    alert_specs = [
        ("weekly_volume", "n_posts", False),
        ("negative_emotion", "negative_ratio", True),
    ]
    for week in weekly.index:
        if week not in week_groups or pd.isna(support.loc[week]):
            continue
        if weekly.at[week, "n_posts"] < support.loc[week]:
            continue
        indices = week_groups[week]
        for alert_type, indicator, negative_only in alert_specs:
            threshold = history[indicator].loc[week]
            value = weekly.at[week, indicator]
            if pd.isna(threshold) or value <= threshold:
                continue
            related_indices = indices
            if negative_only:
                negative_indices = df.loc[indices].index[
                    df.loc[indices, "pred_label"].isin(NEGATIVE_LABELS)
                ].to_numpy()
                if len(negative_indices):
                    related_indices = negative_indices
            rows.append({
                "date": week.strftime("%Y-%m-%d"),
                "alert_type": alert_type,
                "indicator": indicator,
                "value": float(value),
                "threshold": float(threshold),
                "related_topic": describe_subset(
                    related_indices, df, documents, id_to_topic, topic_names
                ),
                "sample_id": representative_samples(df, indices, negative_only),
            })
    columns = ["date", "alert_type", "indicator", "value", "threshold", "related_topic", "sample_id"]
    alerts = pd.DataFrame(rows, columns=columns)
    alerts.to_csv(
        TIMELINE_DIR / "alerts.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return alerts, history
