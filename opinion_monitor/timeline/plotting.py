# -*- coding: utf-8 -*-
"""成员5全部图表的统一样式与绘制函数。"""
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from settings import (
    COLORS,
    COOC_WINDOW,
    FIGURE_DIR,
    LABELS,
    RANDOM_SEED,
    SEQ_COLORS,
)

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_macaron", SEQ_COLORS)


def configure_plotting():
    """统一中文字体、字号、配色和图幅；返回实际可用的中文字体。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
    chinese_font = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chinese_font, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.edgecolor": "#DCDDE1",
        "grid.color": "#DCDDE1",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.55,
    })
    return chinese_font


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig, filename):
    fig.savefig(FIGURE_DIR / filename, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def format_month_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xlabel("时间")


def plot_weekly_volume(weekly, alerts, history):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        weekly.index, weekly["n_posts"], color=SEQ_COLORS[-1], linewidth=2,
        marker="o", markersize=3.5, label="周发文量", zorder=3
    )
    threshold = history["n_posts"]
    ax.plot(
        weekly.index, threshold, color=COLORS[1], linewidth=1.5,
        linestyle="--", label="前8周历史90%分位数", zorder=2
    )
    volume_alerts = alerts[alerts["alert_type"] == "weekly_volume"] if not alerts.empty else alerts
    if not volume_alerts.empty:
        dates = pd.to_datetime(volume_alerts["date"])
        values = [weekly.at[date, "n_posts"] for date in dates]
        ax.scatter(
            dates, values, s=65, color=COLORS[0], edgecolor=SEQ_COLORS[-1],
            linewidth=1.2, label="发文量预警", zorder=4
        )
    ax.set_title("微博周级发文量与动态预警")
    ax.set_ylabel("抽样微博数（条）")
    format_month_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.text(
        0.01, 0.01, "注：发文量为12000条抽样微博中的周频，不代表全网真实发文规模。",
        fontsize=9, color="#666666"
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_figure(fig, "fig_weekly_volume.png")


def plot_weekly_emotion(weekly):
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.stackplot(
        weekly.index, [weekly[label].to_numpy() for label in LABELS],
        labels=LABELS, colors=COLORS, alpha=0.95
    )
    ax.set_title("六类情绪周级占比演化")
    ax.set_ylabel("情绪占比")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    format_month_axis(ax)
    style_axes(ax)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12),
        ncol=6, frameon=False, columnspacing=1.4
    )
    fig.tight_layout()
    save_figure(fig, "fig_weekly_emotion.png")


def plot_stages(weekly, stages):
    fig, ax = plt.subplots(figsize=(14, 7))
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    for i, stage in stages.iterrows():
        start = pd.Timestamp(stage["start_date"])
        end = pd.Timestamp(stage["end_date"]) + pd.Timedelta(days=1)
        ax.axvspan(start, end, color=SEQ_COLORS[i % len(SEQ_COLORS)], alpha=0.20, zorder=0)
        midpoint = start + (end - start) / 2
        ax.text(
            midpoint, 0.97, f"阶段{i + 1}", transform=transform,
            ha="center", va="top", fontsize=9, fontweight="bold"
        )
        if i > 0:
            ax.axvline(start, color="#999999", linestyle="--", linewidth=1.0, zorder=1)
    ax.plot(
        weekly.index, weekly["n_posts"], color=SEQ_COLORS[-1], linewidth=1.8,
        label="周发文量", zorder=3
    )
    ax.set_ylabel("抽样微博数（条）")
    ax.set_title("事件阶段划分与舆情时序变化")
    format_month_axis(ax)
    style_axes(ax)

    ax2 = ax.twinx()
    ax2.plot(
        weekly.index, weekly["negative_ratio"], color=COLORS[4], linewidth=2.0,
        label="负向情绪占比", zorder=4
    )
    ax2.set_ylabel("负向情绪占比")
    ax2.set_ylim(bottom=0)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.spines["top"].set_visible(False)
    lines = [
        line for line in ax.get_lines() + ax2.get_lines()
        if not line.get_label().startswith("_")
    ]
    ax.legend(
        lines, [line.get_label() for line in lines], frameon=False,
        loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2
    )
    caption = "；".join(
        f"阶段{i + 1}：{stage['stage_name']}" for i, stage in stages.iterrows()
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save_figure(fig, "fig_stages.png")


def plot_cooccurrence(graph, frequencies, chinese_font, edge_threshold):
    fig, ax = plt.subplots(figsize=(14, 12))
    active_nodes = [word for word in graph if graph.degree(word) > 0]
    isolated_nodes = [word for word in graph if graph.degree(word) == 0]
    positions = nx.spring_layout(
        graph.subgraph(active_nodes), seed=RANDOM_SEED,
        k=3.0 / np.sqrt(max(len(active_nodes), 1)), iterations=500, weight=None
    )
    # 孤立词不参与弹簧力学计算，均匀放在底部，避免其坐标把主网络压缩到中心。
    for i, word in enumerate(isolated_nodes):
        x = np.linspace(-0.9, 0.9, len(isolated_nodes))[i]
        positions[word] = np.array([x, -1.25])
    node_freq = np.array([frequencies[word] for word in graph.nodes], dtype=float)
    max_freq = node_freq.max() if len(node_freq) else 1.0
    node_sizes = 300 + 2200 * np.sqrt(node_freq / max_freq)
    norm = Normalize(vmin=node_freq.min(), vmax=max_freq)
    nx.draw_networkx_edges(
        graph, positions, ax=ax, edge_color=COLORS[1], alpha=0.38,
        width=[0.4 + 2.2 * np.log1p(graph[u][v]["weight"]) / np.log1p(max(
            nx.get_edge_attributes(graph, "weight").values()
        )) for u, v in graph.edges]
    )
    nx.draw_networkx_nodes(
        graph, positions, ax=ax, node_size=node_sizes, node_color=node_freq,
        cmap=SEQ_CMAP, alpha=0.92, linewidths=0.7, edgecolors="white"
    )
    nx.draw_networkx_labels(
        graph, positions, ax=ax, font_family=chinese_font, font_size=9,
        font_color="#333333"
    )
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=SEQ_CMAP), ax=ax, shrink=0.55, pad=0.01)
    colorbar.set_label("词频")
    ax.set_title(
        f"高频词共现网络（Top{len(graph)}词，窗口={COOC_WINDOW}，边权≥{edge_threshold}）",
        pad=18
    )
    ax.axis("off")
    fig.tight_layout()
    save_figure(fig, "fig_cooc_network.png")
