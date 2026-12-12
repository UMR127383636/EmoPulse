# -*- coding: utf-8 -*-
"""Top50高频词共现统计及节点、边表生成。"""
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from settings import (
    COOC_WINDOW,
    EDGE_QUANTILE,
    MIN_EDGE_WEIGHT,
    NETWORK_TOP_N,
    TIMELINE_DIR,
)


def build_cooccurrence(documents):
    frequencies = Counter(word for document in documents for word in document)
    top_words = [word for word, _ in frequencies.most_common(NETWORK_TOP_N)]
    top_set = set(top_words)
    pair_counts = Counter()
    for document in documents:
        # 先选Top50，再使用5个有效词的滑动窗口；同一微博内相同词对只计一次。
        filtered = [word for word in document if word in top_set]
        document_pairs = set()
        for start in range(max(0, len(filtered) - COOC_WINDOW + 1)):
            window = filtered[start:start + COOC_WINDOW]
            for source, target in combinations(window, 2):
                if source == target:
                    continue
                document_pairs.add(tuple(sorted((source, target))))
        pair_counts.update(document_pairs)

    # 阈值来自本数据的非零词对边权分布，至少保留5次共现，避免固定阈值随语料规模失灵。
    edge_threshold = max(
        MIN_EDGE_WEIGHT,
        int(np.ceil(np.quantile(list(pair_counts.values()), EDGE_QUANTILE))),
    )
    edges = sorted(
        (source, target, weight)
        for (source, target), weight in pair_counts.items()
        if weight >= edge_threshold
    )
    graph = nx.Graph()
    graph.add_nodes_from(top_words)
    graph.add_edges_from((source, target, {"weight": weight}) for source, target, weight in edges)
    degree = dict(graph.degree())

    nodes_df = pd.DataFrame([
        {"word": word, "freq": int(frequencies[word]), "degree": int(degree[word])}
        for word in top_words
    ])
    edges_df = pd.DataFrame(edges, columns=["source", "target", "weight"])
    if not edges_df.empty:
        edges_df = edges_df.sort_values(
            ["weight", "source", "target"], ascending=[False, True, True]
        ).reset_index(drop=True)
    nodes_df.to_csv(
        TIMELINE_DIR / "cooc_nodes.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    edges_df.to_csv(
        TIMELINE_DIR / "cooc_edges.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    return graph, frequencies, edge_threshold
