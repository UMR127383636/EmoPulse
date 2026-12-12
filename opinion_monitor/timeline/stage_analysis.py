# -*- coding: utf-8 -*-
"""数据驱动的事件阶段检测与阶段汇总。"""
import numpy as np
import pandas as pd

from data_processing import describe_subset, load_topic_mapping
from settings import (
    LABELS,
    NEGATIVE_LABELS,
    STAGE_COUNT,
    STAGE_MIN_WEEKS,
    STAGE_NAMES,
    STAGE_PRIOR_STRENGTH,
    TIMELINE_DIR,
)


def segment_cost(x, start, end, cumulative, cumulative_sq):
    length = end - start
    total = cumulative[end] - cumulative[start]
    return cumulative_sq[end] - cumulative_sq[start] - float(total @ total) / length


def detect_stage_bounds(weekly):
    """动态规划寻找4阶段最优边界，特征为log发文量和收缩后的六类情绪占比。"""
    n = weekly["n_posts"].to_numpy(dtype=float)
    counts = weekly[LABELS].to_numpy(dtype=float) * n[:, None]
    prior = counts.sum(axis=0) / counts.sum()
    probabilities = (counts + STAGE_PRIOR_STRENGTH * prior) / (n[:, None] + STAGE_PRIOR_STRENGTH)
    x = np.column_stack([np.log1p(n), probabilities])
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    n_weeks, n_features = x.shape
    if n_weeks < STAGE_COUNT * STAGE_MIN_WEEKS:
        raise ValueError("周数不足，无法按最小周数约束划分阶段")
    cumulative = np.vstack([np.zeros((1, n_features)), np.cumsum(x, axis=0)])
    cumulative_sq = np.concatenate([[0.0], np.cumsum(np.square(x).sum(axis=1))])

    dp = np.full((STAGE_COUNT + 1, n_weeks + 1), np.inf)
    previous = np.full((STAGE_COUNT + 1, n_weeks + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    for stage in range(1, STAGE_COUNT + 1):
        for end in range(stage * STAGE_MIN_WEEKS, n_weeks + 1):
            starts = range((stage - 1) * STAGE_MIN_WEEKS, end - STAGE_MIN_WEEKS + 1)
            for start in starts:
                if not np.isfinite(dp[stage - 1, start]):
                    continue
                value = dp[stage - 1, start] + segment_cost(
                    x, start, end, cumulative, cumulative_sq
                )
                if value < dp[stage, end]:
                    dp[stage, end] = value
                    previous[stage, end] = start
    bounds = [n_weeks]
    end = n_weeks
    for stage in range(STAGE_COUNT, 0, -1):
        end = previous[stage, end]
        if end < 0:
            raise RuntimeError("阶段动态规划未能得到有效边界")
        bounds.append(end)
    return list(reversed(bounds))


def build_stages(df, weekly, documents):
    bounds = detect_stage_bounds(weekly)
    id_to_topic, topic_names = load_topic_mapping()
    rows = []
    for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        start = weekly.index[left]
        end = weekly.index[right - 1] + pd.Timedelta(days=6)
        if i == 0:
            start = df["created_at"].min().normalize()
        if i == STAGE_COUNT - 1:
            end = df["created_at"].max().normalize()
        indices = df.index[
            (df["created_at"] >= start) & (df["created_at"] < end + pd.Timedelta(days=1))
        ].to_numpy()
        subset = df.loc[indices]
        negative_ratio = subset["pred_label"].isin(NEGATIVE_LABELS).mean() if len(subset) else 0.0
        rows.append({
            "stage_name": STAGE_NAMES[i],
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
            "n_posts": int(len(subset)),
            "negative_ratio": float(negative_ratio),
            "dominant_topic": describe_subset(
                indices, df, documents, id_to_topic, topic_names
            ),
        })
    stages = pd.DataFrame(rows)
    stages.to_csv(
        TIMELINE_DIR / "stages.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return stages
