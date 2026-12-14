# EmoPulse｜BERT R-Drop 统一整合版（update）

正式情绪推理统一使用 BERT R-Drop（seed 42），保持原有 8,000 条测试集预测、12,000 条舆情预测和模型权重不变。TextCNN、RoBERTa R05 与旧 BERT 保留作为对照及历史记录。

## 首次运行

在 Windows PowerShell 中执行：

```powershell
git clone -b update https://github.com/UMR127383636/EmoPulse.git EmoPulse_update
cd EmoPulse_update
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0
.\.venv\Scripts\python.exe -m pip install "numpy==1.26.4" -r requirements-inference.txt
.\.venv\Scripts\python.exe rebuild_timeline_bert.py
.\.venv\Scripts\python.exe -m streamlit run opinion_monitor/app.py --server.port 8502
```

访问 http://localhost:8502。新版统计未完整生成时，只开放实时推理，不回退到历史 R05 统计。刷新成功后重启网站。

## 目录与使用

| 路径 | 用途 |
|---|---|
| opinion_monitor/app.py | 唯一网站入口 |
| opinion_monitor/app_core.py | BERT 结果校验及动态分析 |
| opinion_monitor/topic/、timeline/ | 正式分析代码；根目录旧 CSV/图仅作历史参考 |
| model_train/bert/bert_infer.py | BERT 实时和批量推理 |
| model_train/model_infer_api.py | 默认 BERT；TextCNN 显式对照调用 |
| bert_rdrop10_s42_results/ | 正式预测、评估与重建后的统计 |
| model_train/out/、historical_BERT_results/ | 历史结果 |
| data/dict/ | 词表；下游仅使用新版疫情领域词表、人名词典、主题停用词表 |
| docs/research/ | 数据组研究与 TextCNN 四组实验 |

## 新版统计

运行 `python rebuild_timeline_bert.py`，程序检查两份原始预测的 SHA-256，以新版词典重新分词，独立保存分析词序列，再基于原有 BERT 情绪预测拟合 LDA、计算预警、阶段、共现网络及互动统计。新话题名按关键词暂定，需人工复核。程序在临时目录计算，检查成功后替换分析结果及 manifest。不会修改 BERT 正文、标签、权重或预测。

数据组没有上传完整的新清洗数据集；本次只对已有微博正文应用新版下游词表。若实际正文、样本范围或真值标签变化，需要另行核对。TextCNN D 组未提供对应模型权重和词汇表，保留实验结果，不替换其现有权重及训练配套词表。

旧全量刷新入口不再执行，防止误写旧数据。新分析结果须在实际环境中完成重算、检查后才能作为报告依据。
