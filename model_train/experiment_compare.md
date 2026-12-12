# 模型对比实验报告：TextCNN 与 RoBERTa R05

## 1. 实验概述

- 数据：SMP2020-EWECT 清洗划分，训练 34,038 条、验证 3,858 条、测试 8,000 条（通用 5,000 / 疫情 3,000）。
- 标签：angry、fear、happy、neutral、sad、surprise。
- 指标：Accuracy、Macro-Precision、Macro-Recall、Macro-F1，并分别报告整体、通用微博、疫情微博。
- 两个模型均使用随机种子 2026。

| 模型 | 输入 | 结构要点 | 参数量 |
|---|---|---|---|
| TextCNN v2 | `tokens_filtered`，96 词 | 128 维词向量；卷积核 2/3/4×100；dropout 0.5；label smoothing 0.1；weight decay 1e-4 | 4,188,986 |
| RoBERTa R05 | `content`，256 token | chinese-roberta-wwm-ext + DLA + SCL；3 轮；batch 16×2；lr 1e-5；fp16 | 102,272,262 |

## 2. 整体与分领域性能

| 模型 | 范围 | 样本数 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| TextCNN v2 | 整体 | 8,000 | 0.7226 | 0.6808 | 0.6473 | 0.6607 |
| TextCNN v2 | 通用 | 5,000 | 0.7104 | 0.6860 | 0.6681 | 0.6757 |
| TextCNN v2 | 疫情 | 3,000 | 0.7430 | 0.6191 | 0.5775 | 0.5893 |
| RoBERTa R05 | 整体 | 8,000 | **0.7834** | **0.7186** | **0.7565** | **0.7330** |
| RoBERTa R05 | 通用 | 5,000 | **0.7828** | **0.7389** | **0.7844** | **0.7560** |
| RoBERTa R05 | 疫情 | 3,000 | **0.7843** | **0.6353** | **0.6730** | **0.6465** |

R05 相比 TextCNN v2：整体 Accuracy +6.08 个点、Macro-F1 +7.23 个点；通用 F1 +8.03 个点，疫情 F1 +5.72 个点。

## 3. 分类别性能

| 类别 | 支持数 | TextCNN P | TextCNN R | TextCNN F1 | R05 P | R05 R | R05 F1 | F1 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| angry | 1,971 | 0.7230 | 0.7666 | 0.7442 | 0.8628 | 0.7595 | 0.8079 | +0.0637 |
| fear | 400 | 0.6782 | 0.4900 | 0.5689 | 0.5750 | 0.7375 | 0.6462 | +0.0773 |
| happy | 2,558 | 0.8117 | 0.8225 | 0.8171 | 0.8741 | 0.8632 | 0.8686 | +0.0515 |
| neutral | 1,510 | 0.6908 | 0.7470 | 0.7178 | 0.8219 | 0.7642 | 0.7920 | +0.0742 |
| sad | 1,119 | 0.6196 | 0.5532 | 0.5845 | 0.6495 | 0.7203 | 0.6831 | +0.0986 |
| surprise | 442 | 0.5617 | 0.5045 | 0.5316 | 0.5284 | 0.6946 | 0.6002 | +0.0686 |

R05 在六类上的 F1 均高于 TextCNN v2，提升最大的是 sad（+0.0986）、fear（+0.0773）、neutral（+0.0742）和 surprise（+0.0686）。

## 4. 错误分布与主要混淆方向

分类别错误率（1 − Recall）：

| 类别 | TextCNN v2 | R05 |
|---|---:|---:|
| angry | 23.34% | 24.05% |
| fear | 51.00% | 26.25% |
| happy | 17.75% | 13.68% |
| neutral | 25.30% | 23.58% |
| sad | 44.68% | 27.97% |
| surprise | 49.55% | 30.54% |

TextCNN v2 整体错误 2,219 条（27.74%）；R05 整体错误 1,733 条（21.66%）。

Top 混淆对：

| 排名 | TextCNN v2 | 条数 | R05 | 条数 |
|---:|---|---:|---|---:|
| 1 | sad → angry | 211 | angry → sad | 225 |
| 2 | happy → neutral | 201 | happy → neutral | 144 |
| 3 | neutral → happy | 170 | neutral → happy | 136 |
| 4 | angry → sad | 152 | sad → angry | 101 |
| 5 | sad → happy | 147 | angry → surprise | 100 |
| 6 | angry → neutral | 114 | sad → happy | 88 |
| 7 | happy → angry | 113 | happy → sad | 83 |
| 8 | neutral → angry | 112 | neutral → sad | 73 |

TextCNN v2 的误差分析（详见 `model_train/out/error_analysis/error_analysis_textcnn.md`）：

- fear 错误率最高（51.00%），happy 最低（17.75%）。
- 通用域错误率 28.96%，疫情域 25.70%。
- 正确样本平均置信度 0.721，错误样本 0.491；高置信度（≥0.9）误判 46 条，占全部错误 2.07%。
- 期望校准误差 ECE = 0.065。

## 5. 模型规模与推理

| 项目 | TextCNN v2 | RoBERTa R05 |
|---|---:|---:|
| 参数量 | 4,188,986 | 102,272,262 |
| 推理速度 | 0.1922 ms/条（CPU 8 线程） | 2.08 ms/条（GPU，8,000 条 16.67 秒） |
| 吞吐 | 5,203 条/秒 | 480 条/秒 |
| 12,000 条折算 | 2.31 秒 | 25.0 秒 |
| 训练耗时 | 274.5 秒（CPU，8 轮，最佳第 7 轮） | 3 轮，batch 16×2，lr 1e-5，fp16（交付配置） |

R05 参数量是 TextCNN v2 的 24.4 倍。

## 6. 结论

1. RoBERTa R05 在整体、通用域、疫情域以及六个类别上均优于 TextCNN v2；整体 Macro-F1 高出 7.23 个点，主要来自 fear、sad、neutral、surprise 四类。
2. TextCNN v2 参数量约 419 万，可在 CPU 上以 0.1922 ms/条推理，12,000 条约 2.31 秒；R05 参数量约 1.02 亿，GPU 推理 12,000 条约 25 秒。
3. 若以精度优先，选择 RoBERTa R05；若以 CPU 轻量推理和较小模型体积优先，选择 TextCNN v2。

## 7. 文件索引

- 指标表：`model_train/out/member_results/eval_metrics.csv`
- 效率对比：`model_train/out/member_results/experiment_compare.csv`
- 对比图：`model_train/out/member_results/model_compare_f1.png`
- 分类别指标：`eval_textcnn.json`、`eval_bert.json`
- 混淆矩阵：`confusion_textcnn.csv`、`confusion_bert.csv`
- TextCNN 误差分析：`model_train/out/error_analysis/`
