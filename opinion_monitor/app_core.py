# -*- coding: utf-8 -*-
"""系统数据与计算层：读取预测结果、筛选聚合、动态预警、共现网络和 BERT R-Drop 推理封装。

界面层见 app.py；本模块不写任何文件，所有结果都在内存中返回。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = BASE_DIR.parent
BERT_DIR = PACKAGE_DIR / "model_train" / "bert"
RESULT_ROOT = PACKAGE_DIR / "bert_rdrop10_s42_results"
EXPECTED_SHA256 = "ef77a104b84e606ca60e207b038b35abcd96735282847cb71577e5859bf8661c"


def result_ready():
    try:
        manifest = json.loads((RESULT_ROOT / "manifest.json").read_text(encoding="utf-8"))
        required = [
            "model_train/out/weibocov_pred.csv",
            "model_train/out/member_results/eval_bert.json",
            "opinion_monitor/timeline/stages.csv",
            "opinion_monitor/timeline/weekly_stats.csv",
            "opinion_monitor/topic/topic_emotion_table.csv",
            "opinion_monitor/topic/doc_topic_dist.csv",
        ]
        return (manifest.get("completed") is True
                and manifest.get("model") == "bert_rdrop10_s42"
                and manifest.get("weights_sha256") == EXPECTED_SHA256
                and manifest.get("test_records") == 8000
                and manifest.get("weibo_records") == 12000
                and all((RESULT_ROOT / path).is_file() for path in required))
    except (OSError, ValueError, TypeError):
        return False


BERT_RESULTS_READY = result_ready()
try:
    R05_RESULTS_READY = json.loads((PACKAGE_DIR / "R05_delivery_manifest.json").read_text(encoding="utf-8")).get("completed") is True
except (OSError, ValueError, TypeError):
    R05_RESULTS_READY = False
RESULTS_READY = BERT_RESULTS_READY or R05_RESULTS_READY
RESULT_MODEL_NAME = "BERT R-Drop (seed 42)" if BERT_RESULTS_READY else "RoBERTa R05（历史结果）"
DATA_ROOT = RESULT_ROOT if BERT_RESULTS_READY else PACKAGE_DIR
PRED_CSV = DATA_ROOT / "model_train" / "out" / "weibocov_pred.csv"
MEMBER_RESULTS = DATA_ROOT / "model_train" / "out" / "member_results"
TIMELINE_DIR = DATA_ROOT / "opinion_monitor" / "timeline"
TOPIC_DIR = DATA_ROOT / "opinion_monitor" / "topic"
FIGURE_DIR = DATA_ROOT / "opinion_monitor" / "figures"

sys.path.insert(0, str(BASE_DIR / "timeline"))
from settings import COLORS, LABELS, NEGATIVE_LABELS  # noqa: E402
from data_processing import clean_tokens  # noqa: E402

EMOTION_CN = {
    "angry": "愤怒",
    "fear": "恐惧",
    "happy": "快乐",
    "neutral": "中性",
    "sad": "悲伤",
    "surprise": "惊奇",
}
EMOTION_COLORS = dict(zip(LABELS, COLORS))


@st.cache_resource(show_spinner=False)
def load_base() -> pd.DataFrame:
    """读取唯一预测结果，只做类型整理，不修改源文件。"""
    columns = [
        "_id", "created_at", "content", "content_raw", "tokens_filtered",
        "pred_label", "score", "like_num", "repost_num", "comment_num",
    ]
    df = pd.read_csv(
        PRED_CSV, encoding="utf-8-sig", dtype={"_id": str}, usecols=columns
    )
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.dropna(subset=["created_at", "pred_label"]).copy()
    df["week_start"] = df["created_at"].dt.to_period("W-SAT").dt.start_time
    df["content"] = df["content"].fillna("").astype(str)
    df["content_raw"] = df.get("content_raw", df["content"]).fillna("").astype(str)
    for column in ("like_num", "repost_num", "comment_num"):
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)
    df["engagement"] = df[["like_num", "repost_num", "comment_num"]].sum(axis=1)
    df["confidence"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
    return df.reset_index(drop=True)


def filter_base(df, start, end, labels, keyword):
    """按日期区间、情绪类别和关键词筛选；关键词为空时不生效。"""
    mask = (df["created_at"] >= pd.Timestamp(start)) & (
        df["created_at"] < pd.Timestamp(end) + pd.Timedelta(days=1)
    )
    if labels:
        mask &= df["pred_label"].isin(labels)
    keyword = (keyword or "").strip()
    if keyword:
        mask &= df["content"].str.contains(keyword, case=False, regex=False)
    return df.loc[mask].reset_index(drop=True)


def period_stats(df, freq="W"):
    """按周或月聚合；索引为周期开始日期，缺失周期补 0。"""
    if df.empty:
        return pd.DataFrame(columns=["n_posts"] + LABELS + ["negative_ratio"])
    if freq == "W":
        key = df["created_at"].dt.to_period("W-SAT").dt.start_time
        step, rule = 7, "7D"
    else:
        key = df["created_at"].dt.to_period("M").dt.start_time
        step, rule = None, "MS"
    work = df.assign(_period=key)
    full = pd.date_range(work["_period"].min(), work["_period"].max(), freq=rule, name="_period")
    n_posts = work.groupby("_period").size().reindex(full, fill_value=0)
    counts = pd.crosstab(work["_period"], work["pred_label"]).reindex(
        index=full, columns=LABELS, fill_value=0
    )
    stats = counts.div(n_posts.replace(0, np.nan), axis=0).fillna(0.0)
    stats.insert(0, "n_posts", n_posts.astype(int))
    stats["negative_ratio"] = stats[NEGATIVE_LABELS].sum(axis=1)
    return stats[["n_posts"] + LABELS + ["negative_ratio"]]


def emotion_totals(df):
    counts = df["pred_label"].value_counts().reindex(LABELS, fill_value=0)
    total = int(counts.sum()) or 1
    return pd.DataFrame({
        "label": LABELS,
        "emotion": [EMOTION_CN[label] for label in LABELS],
        "count": counts.to_numpy(dtype=int),
        "ratio": counts.to_numpy(dtype=float) / total,
    })


@st.cache_resource(show_spinner="正在清洗文本…")
def documents_for(start, end, labels, keyword):
    """按筛选条件清洗一次并复用；分词结果体积较大，用资源缓存避免反复复制。"""
    df = filter_base(load_base(), start, end, labels, keyword)
    return clean_tokens(df.reset_index(drop=True))


@st.cache_data(show_spinner=False)
def top_words_for(start, end, labels, keyword, n=20):
    documents = documents_for(start, end, labels, keyword)
    if not documents:
        return pd.DataFrame(columns=["word", "count"])
    counts = pd.Series([w for doc in documents for w in doc]).value_counts().head(n)
    return counts.rename_axis("word").reset_index(name="count")


@st.cache_data(show_spinner=False)
def filtered_csv(start, end, labels, keyword):
    """下载用 CSV 只保留分析必需列，避免把分词中间列全部导出。"""
    df = filter_base(load_base(), start, end, labels, keyword)
    columns = [
        "_id", "created_at", "content", "pred_label", "confidence",
        "like_num", "repost_num", "comment_num",
    ]
    out = df[columns].copy()
    out["created_at"] = out["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner=False)
def stats_for(start, end, labels, keyword, freq):
    return period_stats(filter_base(load_base(), start, end, labels, keyword), freq)


@st.cache_data(show_spinner=False)
def all_stats_for(freq):
    return period_stats(load_base(), freq)


@st.cache_data(show_spinner=False)
def alerts_for(start, end, labels, keyword, window, min_history, quantile):
    df = filter_base(load_base(), start, end, labels, keyword)
    return compute_alerts(df, window, min_history, quantile)


def compute_alerts(df, window=8, min_history=4, quantile=0.90):
    """滚动历史分位数预警；阈值只取当前周之前的数据，并带样本量下限。"""
    columns = ["date", "alert_type", "indicator", "value", "threshold", "n_posts", "sample_id"]
    weekly = period_stats(df, "W")
    if len(weekly) <= min_history:
        return pd.DataFrame(columns=columns)
    thresholds = {
        column: weekly[column].shift(1).rolling(window, min_periods=min_history).quantile(quantile)
        for column in ("n_posts", "negative_ratio")
    }
    support = (
        weekly["n_posts"].shift(1).rolling(window, min_periods=min_history).median() * 0.5
    )
    work = df.reset_index(drop=True)
    groups = {week: group.index.to_numpy() for week, group in work.groupby("week_start")}
    rows = []
    for week in weekly.index:
        positions = groups.get(week)
        if positions is None or not len(positions):
            continue
        if pd.isna(support.loc[week]) or weekly.at[week, "n_posts"] < support.loc[week]:
            continue
        for alert_type, indicator in (
            ("weekly_volume", "n_posts"),
            ("negative_emotion", "negative_ratio"),
        ):
            threshold = thresholds[indicator].loc[week]
            value = weekly.at[week, indicator]
            if pd.isna(threshold) or value <= threshold:
                continue
            subset = work.iloc[positions]
            if indicator == "negative_ratio":
                negative = subset[subset["pred_label"].isin(NEGATIVE_LABELS)]
                if len(negative):
                    subset = negative
            top = subset.sort_values(["engagement", "confidence"], ascending=False).head(3)
            rows.append({
                "date": week,
                "alert_type": alert_type,
                "indicator": indicator,
                "value": float(value),
                "threshold": float(threshold),
                "n_posts": int(weekly.at[week, "n_posts"]),
                "sample_id": ";".join(top["_id"].astype(str)),
            })
    return pd.DataFrame(rows, columns=columns)


@st.cache_data(show_spinner="正在计算共现网络…")
def cooccurrence_for(start, end, labels, keyword, top_n=50, window=5, min_weight=5, quantile=0.90):
    """在当前筛选条件下重建网络，使图表随筛选联动；返回节点、边和边权阈值。"""
    df = filter_base(load_base(), start, end, labels, keyword)
    if df.empty:
        return pd.DataFrame(columns=["word", "freq", "degree"]), pd.DataFrame(
            columns=["source", "target", "weight"]
        ), 0
    documents = documents_for(start, end, labels, keyword)
    frequencies = pd.Series([w for doc in documents for w in doc]).value_counts()
    top_words = frequencies.head(top_n).index.tolist()
    top_set = set(top_words)
    pair_counts = {}
    for document in documents:
        filtered = [w for w in document if w in top_set]
        pairs = set()
        for i in range(max(0, len(filtered) - window + 1)):
            chunk = filtered[i:i + window]
            for a in range(len(chunk)):
                for b in range(a + 1, len(chunk)):
                    if chunk[a] != chunk[b]:
                        pairs.add(tuple(sorted((chunk[a], chunk[b]))))
        for pair in pairs:
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
    threshold = max(min_weight, int(np.ceil(np.quantile(list(pair_counts.values()), quantile)))) \
        if pair_counts else min_weight
    graph = nx.Graph()
    graph.add_nodes_from(top_words)
    graph.add_edges_from(
        (source, target, {"weight": weight})
        for (source, target), weight in pair_counts.items()
        if weight >= threshold
    )
    degree = dict(graph.degree())
    nodes = pd.DataFrame([
        {"word": word, "freq": int(frequencies[word]), "degree": int(degree[word])}
        for word in top_words
    ])
    edges = pd.DataFrame([
        {"source": s, "target": t, "weight": int(w)}
        for (s, t), w in pair_counts.items() if w >= threshold
    ]).sort_values(["weight", "source", "target"], ascending=[False, True, True]).reset_index(drop=True)
    return nodes, edges, int(threshold)


@st.cache_data(show_spinner=False)
def load_stages():
    path = TIMELINE_DIR / "stages.csv"
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_metrics():
    path = MEMBER_RESULTS / "eval_bert.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_model = "bert_rdrop10_s42" if BERT_RESULTS_READY else "roberta_R05"
    if data.get("model") != expected_model:
        return {}
    return data.get("test_metrics", {}).get("overall", {})


@st.cache_resource(show_spinner="正在加载 BERT R-Drop 模型…")
def get_predictor():
    sys.path.insert(0, str(BERT_DIR))
    from bert_infer import EmotionPredictor

    return EmotionPredictor()


@st.cache_data(show_spinner="模型推理中…")
def predict_texts(texts):
    """返回六类概率，按输入顺序；空文本由界面层提前过滤。"""
    predictor = get_predictor()
    rows = predictor.predict_batch(list(texts), batch_size=16)
    return [
        {
            "text": row["text"],
            "label": row["pred_label"],
            "score": float(row["score"]),
            "probs": {label: float(row[f"p_{label}"]) for label in LABELS},
        }
        for row in rows
    ]


@st.cache_resource(show_spinner=False)
def load_topics():
    """读取成员4的话题结果；文件缺失时返回空表，由界面降级提示。"""
    def read(name, **kwargs):
        path = TOPIC_DIR / f"{name}.csv"
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs) if path.exists() else pd.DataFrame()

    return {
        "names": read("topic_name"),
        "dist": read("doc_topic_dist", dtype={"_id": str}),
        "emotion": read("topic_emotion_table"),
        "keywords": read("topic_keywords"),
        "month": read("topic_month_share"),
        "coherence": read("topic_coherence"),
        "examples": read("topic_examples", dtype={"_id": str}),
        "sensitivity": read("duplicate_sensitivity"),
    }
