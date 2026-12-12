# -*- coding: utf-8 -*-
"""成员5分析的路径、算法参数和统一配色。"""
from pathlib import Path


TIMELINE_DIR = Path(__file__).resolve().parent
MONITOR_DIR = TIMELINE_DIR.parent
PACKAGE_DIR = MONITOR_DIR.parent
INPUT_CSV = PACKAGE_DIR / "model_train" / "out" / "weibocov_pred.csv"
STOPWORDS_CSV = PACKAGE_DIR / "data" / "dict" / "stopwords_merged.txt"
FIGURE_DIR = MONITOR_DIR / "figures"
TOPIC_DIR = MONITOR_DIR / "topic"

LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
NEGATIVE_LABELS = ["angry", "fear", "sad"]
COLORS = ["#FFB3AB", "#C7CEEA", "#FFE0A3", "#DCDDE1", "#A8C8E8", "#B5E3C9"]
SEQ_COLORS = ["#FDF9F6", "#F6D8D2", "#E8A49E", "#C46A66"]

ALERT_WINDOW = 8
ALERT_MIN_HISTORY = 4
ALERT_QUANTILE = 0.90
STAGE_COUNT = 4
STAGE_MIN_WEEKS = 4
STAGE_PRIOR_STRENGTH = 20.0
NETWORK_TOP_N = 50
COOC_WINDOW = 5
MIN_EDGE_WEIGHT = 5
EDGE_QUANTILE = 0.90
RANDOM_SEED = 42

EXTRA_STOPWORDS = {
    "转发", "理由", "微博", "视频", "全文", "超话", "网页", "链接",
    "http", "https", "www", "com", "cn", "t", "展开", "收起",
    "日", "月", "年", "时", "中", "心", "新", "更", "说", "做", "例",
    # 否定词与程度词只影响情绪判断，而情绪已由模型基于 content 给出；
    # 它们在本模块只用于共现网络和高频词，保留会挤占 Top50，故按停用词处理。
    # 其中“没”“真的”不在合并停用词表内，需在此补充。
    "没", "真的",
}
STAGE_NAMES = [
    "疫情前常态议题",
    "疫情显现与关注切换",
    "集中暴发与应急防控",
    "恢复过渡与常态化防控",
]
