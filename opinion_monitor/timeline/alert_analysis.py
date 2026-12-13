# -*- coding: utf-8 -*-
"""周级舆情预警：滚动分位基线 + STL 去季节 + EWMA/CUSUM 控制图 + BH 多重校正。

相比只用历史分位数，本模块补充三项文献常用做法：
1. STL 分解去除周内季节性，避免节律波动被误判为异常（Cleveland et al., 1990）；
2. EWMA 与 CUSUM 控制图分别刻画短期突增与持续偏移（Roberts, 1959; Page, 1954）；
3. 对全部周×指标的同时检验做 Benjamini-Hochberg 校正（Benjamini & Hochberg, 1995），
   比例型指标额外给出 Wilson 置信区间（Wilson, 1927）。
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.seasonal import STL

from attribution import format_drivers, log_odds_drivers
from data_processing import describe_subset, load_topic_mapping, representative_samples
from settings import (
    ALERT_MIN_HISTORY,
    ALERT_QUANTILE,
    ALERT_WINDOW,
    BH_ALPHA,
    CUSUM_LIMIT,
    CUSUM_SLACK,
    EWMA_LAMBDA,
    EWMA_LIMIT,
    NEGATIVE_LABELS,
    STL_PERIOD,
    TIMELINE_DIR,
    WILSON_Z,
)

ALERT_COLUMNS = [
    "date", "alert_type", "indicator", "value", "threshold", "z_score",
    "ewma_z", "cusum", "p_value", "q_value", "severity", "source",
    "wilson_low", "wilson_high", "n_posts", "related_topic",
    "drivers", "driver_z", "sample_id",
]


def _mad_scale(values):
    median = np.median(values)
    return 1.4826 * np.median(np.abs(values - median))


def _seasonal_adjust(series):
    """STL 去季节；周数不足时退化为移动平均去趋势，返回（调整后序列，趋势项）。"""
    values = series.to_numpy(dtype=float)
    if len(values) >= 2 * STL_PERIOD + 1 and np.isfinite(values).all():
        result = STL(values, period=STL_PERIOD, robust=True).fit()
        adjusted = pd.Series(values - result.seasonal, index=series.index)
        return adjusted, pd.Series(result.trend, index=series.index)
    trend = series.rolling(3, center=True, min_periods=1).mean()
    return series.copy(), trend


def _robust_z(adjusted, window, min_history):
    """相对前若干周中位数、按 MAD 标准化的稳健 z 值。"""
    history = adjusted.shift(1).rolling(window, min_periods=min_history)
    median = history.median()
    scale = history.apply(_mad_scale, raw=True)
    fallback = history.std()
    scale = scale.where(scale > 0, fallback).replace(0, np.nan)
    return (adjusted - median) / scale


def _ewma_z(z_scores):
    """EWMA 控制图：平滑后的标准化值，零假设下标准差为 sqrt(λ/(2-λ))。"""
    output = np.zeros(len(z_scores))
    state = 0.0
    for i, value in enumerate(z_scores.to_numpy(dtype=float)):
        if np.isfinite(value):
            state = EWMA_LAMBDA * value + (1 - EWMA_LAMBDA) * state
        output[i] = state
    return pd.Series(output, index=z_scores.index)


def _cusum_z(z_scores):
    """单侧（向上）CUSUM：累积超过松弛量 k 的正偏差。"""
    output = np.zeros(len(z_scores))
    state = 0.0
    for i, value in enumerate(z_scores.to_numpy(dtype=float)):
        if np.isfinite(value):
            state = max(0.0, state + value - CUSUM_SLACK)
        output[i] = state
    return pd.Series(output, index=z_scores.index)


def _wilson_interval(successes, total, z=WILSON_Z):
    if total <= 0:
        return np.nan, np.nan
    phat = successes / total
    denominator = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denominator
    half = z * np.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _benjamini_hochberg(p_values):
    """输入一维 p 值数组（可含 NaN），返回同长度 q 值。"""
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full_like(p_values, np.nan)
    mask = np.isfinite(p_values)
    values = p_values[mask]
    if not len(values):
        return q_values
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty(len(values))
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    q_values[mask] = restored
    return q_values


def detect_alerts(df, weekly, documents=None, window=ALERT_WINDOW,
                  min_history=ALERT_MIN_HISTORY, quantile=ALERT_QUANTILE):
    """返回（预警表，周级控制量历史表）；不写文件，供脚本与界面共用。"""
    history = pd.DataFrame(index=weekly.index)
    indicators = (("n_posts", "weekly_volume"), ("negative_ratio", "negative_emotion"))
    for indicator, _ in indicators:
        series = weekly[indicator].astype(float)
        adjusted, trend = _seasonal_adjust(series)
        z_scores = _robust_z(adjusted, window, min_history)
        history[indicator] = series.shift(1).rolling(
            window, min_periods=min_history
        ).quantile(quantile)
        history[f"adjusted_{indicator}"] = adjusted
        history[f"trend_{indicator}"] = trend
        history[f"z_{indicator}"] = z_scores
        history[f"ewma_{indicator}"] = _ewma_z(z_scores)
        history[f"cusum_{indicator}"] = _cusum_z(z_scores)
        # 稳健 z 近似服从标准正态，用单侧上尾概率作为检验 p 值。
        history[f"p_{indicator}"] = pd.Series(
            norm.sf(z_scores.to_numpy(dtype=float)), index=weekly.index
        )
    # 同一批检验（全部周 × 两个指标）统一做 BH 校正，避免逐周比较的假阳性累积。
    p_matrix = history[[f"p_{indicator}" for indicator, _ in indicators]].to_numpy(dtype=float)
    q_values = _benjamini_hochberg(p_matrix.ravel()).reshape(p_matrix.shape)
    for column, (indicator, _) in enumerate(indicators):
        history[f"q_{indicator}"] = q_values[:, column]

    week_groups = {week: group.index.to_numpy() for week, group in df.groupby("week_start")}
    week_counts, corpus_counts = {}, Counter()
    if documents is not None:
        for week, positions in week_groups.items():
            counter = Counter()
            for position in positions:
                counter.update(documents[position])
            week_counts[week] = counter
            corpus_counts.update(counter)

    support = weekly["n_posts"].shift(1).rolling(
        window, min_periods=min_history
    ).median() * 0.5
    id_to_topic, topic_names = load_topic_mapping()
    ewma_limit = EWMA_LIMIT * np.sqrt(EWMA_LAMBDA / (2 - EWMA_LAMBDA))
    rows = []
    for week in weekly.index:
        if week not in week_groups or pd.isna(support.loc[week]):
            continue
        if weekly.at[week, "n_posts"] < support.loc[week]:
            continue
        for indicator, alert_type in indicators:
            value = float(weekly.at[week, indicator])
            threshold = history.at[week, indicator]
            if pd.isna(threshold):
                continue
            z_score = history.at[week, f"z_{indicator}"]
            ewma_z = history.at[week, f"ewma_{indicator}"]
            cusum = history.at[week, f"cusum_{indicator}"]
            p_value = history.at[week, f"p_{indicator}"]
            q_value = history.at[week, f"q_{indicator}"]
            quantile_hit = value > threshold
            control_hit = bool(
                np.isfinite(q_value) and q_value <= BH_ALPHA
                and (ewma_z > ewma_limit or cusum > CUSUM_LIMIT)
            )
            if not (quantile_hit or control_hit):
                continue
            sources = []
            if quantile_hit:
                sources.append("quantile")
            if np.isfinite(ewma_z) and ewma_z > ewma_limit:
                sources.append("ewma")
            if np.isfinite(cusum) and cusum > CUSUM_LIMIT:
                sources.append("cusum")
            if np.isfinite(q_value) and q_value <= 0.01:
                severity = "high"
            elif np.isfinite(q_value) and q_value <= BH_ALPHA:
                severity = "medium"
            else:
                severity = "low"

            positions = week_groups[week]
            if indicator == "negative_ratio":
                related = positions[
                    df.loc[positions, "pred_label"].isin(NEGATIVE_LABELS).to_numpy()
                ]
                if len(related):
                    positions_for_topic = related
                else:
                    positions_for_topic = positions
                n_posts = int(weekly.at[week, "n_posts"])
                successes = float(value) * n_posts
                wilson_low, wilson_high = _wilson_interval(successes, n_posts)
            else:
                positions_for_topic = positions
                wilson_low, wilson_high = np.nan, np.nan

            drivers = ""
            driver_scores = ""
            if documents is not None and week in week_counts:
                base_counts = corpus_counts.copy()
                base_counts.subtract(week_counts[week])
                found = log_odds_drivers(week_counts[week], base_counts)
                drivers, driver_scores = format_drivers(found)

            rows.append({
                "date": week.strftime("%Y-%m-%d"),
                "alert_type": alert_type,
                "indicator": indicator,
                "value": value,
                "threshold": float(threshold),
                "z_score": float(z_score) if np.isfinite(z_score) else np.nan,
                "ewma_z": float(ewma_z) if np.isfinite(ewma_z) else np.nan,
                "cusum": float(cusum) if np.isfinite(cusum) else np.nan,
                "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                "q_value": float(q_value) if np.isfinite(q_value) else np.nan,
                "severity": severity,
                "source": "+".join(sources),
                "wilson_low": wilson_low,
                "wilson_high": wilson_high,
                "n_posts": int(weekly.at[week, "n_posts"]),
                "related_topic": describe_subset(
                    positions_for_topic, df, documents, id_to_topic, topic_names
                ) if documents is not None else "高频词：无",
                "drivers": drivers,
                "driver_z": driver_scores,
                "sample_id": representative_samples(df, positions, indicator == "negative_ratio"),
            })
    alerts = pd.DataFrame(rows, columns=ALERT_COLUMNS)
    if not alerts.empty:
        alerts = alerts.sort_values(["date", "alert_type"]).reset_index(drop=True)
    return alerts, history


def build_alerts(df, weekly, documents):
    alerts, history = detect_alerts(df, weekly, documents)
    alerts.to_csv(
        TIMELINE_DIR / "alerts.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    control = history.reset_index()
    control["week_start"] = control["week_start"].dt.strftime("%Y-%m-%d")
    control.to_csv(
        TIMELINE_DIR / "alert_control.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return alerts, history
