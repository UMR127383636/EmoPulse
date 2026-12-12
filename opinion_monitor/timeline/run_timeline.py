# -*- coding: utf-8 -*-
"""成员5分析入口：编排时序统计、预警、阶段、共现网络和绘图。

在交接包根目录或任意目录运行：
    python opinion_monitor/timeline/run_timeline.py

唯一输入为 model_train/out/weibocov_pred.csv，不修改原始预测文件。
"""
import numpy as np

from alert_analysis import build_alerts
from cooc_analysis import build_cooccurrence
from data_processing import build_weekly_stats, clean_tokens, load_input
from plotting import (
    configure_plotting,
    plot_cooccurrence,
    plot_stages,
    plot_weekly_emotion,
    plot_weekly_volume,
)
from settings import FIGURE_DIR, LABELS, NETWORK_TOP_N, TIMELINE_DIR
from stage_analysis import build_stages


def validate_outputs(df, weekly, alerts, stages, graph):
    if int(weekly["n_posts"].sum()) != len(df):
        raise AssertionError("周级统计的微博总数与输入不一致")
    expected_weeks = (weekly.index.max() - weekly.index.min()).days // 7 + 1
    if len(weekly) != expected_weeks:
        raise AssertionError("周级日期索引不连续")
    nonzero = weekly["n_posts"] > 0
    sums = weekly[LABELS].sum(axis=1)
    if not np.allclose(sums[nonzero], 1.0, atol=1e-8) or not np.allclose(sums[~nonzero], 0.0):
        raise AssertionError("六类情绪周占比未通过归一化校验")
    if not alerts.empty and not (alerts["value"] > alerts["threshold"]).all():
        raise AssertionError("预警清单存在未超过阈值的记录")
    if int(stages["n_posts"].sum()) != len(df):
        raise AssertionError("阶段统计未完整覆盖输入数据")
    if len(graph) != NETWORK_TOP_N:
        raise AssertionError("共现网络节点数不是Top50")


def main():
    TIMELINE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    chinese_font = configure_plotting()
    df = load_input()
    documents = clean_tokens(df)
    weekly = build_weekly_stats(df)
    alerts, history = build_alerts(df, weekly, documents)
    stages = build_stages(df, weekly, documents)
    graph, frequencies, edge_threshold = build_cooccurrence(documents)

    plot_weekly_volume(weekly, alerts, history)
    plot_weekly_emotion(weekly)
    plot_stages(weekly, stages)
    plot_cooccurrence(graph, frequencies, chinese_font, edge_threshold)
    validate_outputs(df, weekly, alerts, stages, graph)

    empty_weeks = int((weekly["n_posts"] == 0).sum())
    print(f"完成：{len(df)} 条微博，{len(weekly)} 个连续自然周，空周 {empty_weeks} 个。")
    print(f"预警 {len(alerts)} 条；阶段 {len(stages)} 个；网络节点 {len(graph)} 个、边 {graph.number_of_edges()} 条。")
    print("阶段边界：")
    print(stages[["stage_name", "start_date", "end_date", "n_posts", "negative_ratio"]].to_string(index=False))
    print(f"输出目录：{TIMELINE_DIR}")
    print(f"图表目录：{FIGURE_DIR}")


if __name__ == "__main__":
    main()
