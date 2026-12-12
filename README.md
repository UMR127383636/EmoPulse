# R05 交接包当前状态

已更换模型配置及推理接口；本小体积交接包因附件大小限制不重复携带权重，请从你已有的 best_model.zip 自动导入精确匹配的 R05 权重。原始数据、TextCNN、LDA 话题分配保留。原 BERT 的预测与关联统计已封存在 `historical_BERT_results/`，不得作为 R05 结果。当前包尚未运行新的完整测试集及 12000 条微博推理。

**首次使用：** 在交接包根目录，激活已有 Python/PyTorch 环境，运行 `python -m pip install -r requirements-inference.txt`，执行 `python install_r05_weights.py "原 best_model.zip 路径"`，然后执行 `python -u refresh_r05.py`。见到 `R05 FULL HANDOFF COMPLETED` 后运行 `python -m streamlit run opinion_monitor/app.py`。若只做实时推理，可直接启动 app 后选择情绪推理页。若需要逐条核对原测试预测，可用 `python -u refresh_r05.py --reference <原R05预测CSV路径>`。不同硬件的 FP16/FP32 数值可能有细微差异，新结果单独保存，不冒充原测试结果。

# 微博舆情分析 · 数据预处理

本项目连接两份数据。模型组用 SMP2020-EWECT 的六类人工标签训练分类器；舆情组用同一个分类器预测 Weibo-COV 样本，再按发博时间观察情绪变化。本目录提供清洗结果、脚本、统计图表和文档。

## 两包接收与合并

训练、验证、预测与查看分析图表，只需成果包 `交接包/`。从原始文件复现时，另取 `交接包_原始数据/`。将原始数据包的 `data/source/` 和 `data/raw/` 两个文件夹复制到成果包现有的 `data/` 下，与 `clean/` 并列。保留成果包原有的 data 目录和内容。

合并后应能看到 `交接包/data/source/cov_weibo_sample_12000.csv` 和 `交接包/data/raw/SMP2020-EWECT.csv`。在成果包根目录运行 `python preprocess/verify_delivery.py` 可检查清洗表；合并后运行 `python preprocess/verify_delivery.py --source` 可按 SHA-256 校验原始发布文件。


## 预处理覆盖范围（作业第 2 项）

| 已完成的处理 | 实际覆盖范围 | 下游可用结果 |
|---|---|---|
| jieba 分词与停用词过滤 | 全部 45,896 条清洗后 EWECT 记录，以及全部 12,000 条 Weibo-COV 样本 | 清洗表每行都有 `tokens`（分词结果）和 `tokens_filtered`（过滤结果）。 |
| LTP 依存句法分析 | 从 EWECT 训练集选取的 3 条真实样例 | LTP 读取完整清洗正文 `content`，自行分词并生成依存关系。三个样例的逐词结果见[句法分析记录](data/stats/ltp_examples.md)。 |

## 直接接手

| 我要做什么 | 从哪里开始 |
|---|---|
| 训练和比较模型 | [训练集](data/clean/smp_train.csv) 34,038 条；[验证集](data/clean/smp_val.csv) 3,858 条；[测试集](data/clean/smp_test.csv) 8,000 条。拟合词表和文本转换器时只用训练集。 |
| 批量推理 | 读取 [12,000 条带时间样本](data/clean/weibocov_clean_time.csv)，使用与训练阶段相同的文本列，以 _id 关联预测，以 created_at 聚合。 |
| 查数据来源、字段和局限 | [数据说明](data/README.md)、[原始质量核验](data/stats/raw_data_audit.md)、[清洗前后对照](data/stats/data_stat_result.md) |
| 解释按月抽样 | [逐月数量及抽取率](data/stats/weibocov_sampling.csv)、[原始与样本分布图](report/figures/weibocov_sampling.png) |
| 重跑或修改处理流程 | [环境与运行顺序](preprocess/README.md)、[逐文件索引](docs/文件索引.md) |
| 核对处理结果 | [可运行示例](preprocess/preprocess_demo.ipynb)、[分析图表](report/figures/) |

## 目录

```text
data/source/     合并后：原始发布资料、月度全量微博、用户表及小组样本
data/raw/        合并后：本次清洗使用的两张标准格式输入表
data/clean/      给模型组、舆情组的正式交付表
data/dict/       训练、推理共用的停用词表
data/stats/      核验记录、质量指标、分布统计及句法样例
preprocess/      处理脚本与运行示例
report/figures/  标签分布、时间覆盖及抽样对照图
docs/            文件索引和原始数据校验清单
```

只读取已交付的 CSV 可以使用 Python 标准库。在本 README 所在目录运行：

```python
import csv
from pathlib import Path

with Path("data/clean/smp_train.csv").open(encoding="utf-8-sig", newline="") as f:
    record = next(csv.DictReader(f))
    print(record["content"], record["label"])
```

两包合并后的目录可离线复制。若将代码提交到 Git，随包的 .gitignore 会排除大体积数据与逐行移除记录；共享数据时请使用完整交接目录。

## 收件后验证

在根目录运行 `python preprocess/verify_delivery.py`，可快速核对条数、划分、微博 ID 和时间。追加 `--source` 会按 [SHA-256 清单](docs/source-sha256.txt) 校验全部随包原始文件。两种校验仅依赖 Python 3.11 及以上版本的标准库。

## R05 更新
本版本在线推理使用 RoBERTa R05；历史微博情绪统计须先刷新。原 TextCNN 保留，旧接口兼容。参见 [舆情组使用说明](docs/使用说明_舆情组.md)。运行 `python -m streamlit run opinion_monitor/app.py`。
