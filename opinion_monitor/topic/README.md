# R05 交接包当前状态

已更换模型配置及推理接口；本小体积交接包因附件大小限制不重复携带权重，请从你已有的 best_model.zip 自动导入精确匹配的 R05 权重。原始数据、TextCNN、LDA 话题分配保留。原 BERT 的预测与关联统计已封存在 `historical_BERT_results/`，不得作为 R05 结果。当前包尚未运行新的完整测试集及 12000 条微博推理。

**首次使用：** 在交接包根目录，激活已有 Python/PyTorch 环境，运行 `python -m pip install -r requirements-inference.txt`，执行 `python install_r05_weights.py "原 best_model.zip 路径"`，然后执行 `python -u refresh_r05.py`。见到 `R05 FULL HANDOFF COMPLETED` 后运行 `python -m streamlit run opinion_monitor/app.py`。若只做实时推理，可直接启动 app 后选择情绪推理页。若需要逐条核对原测试预测，可用 `python -u refresh_r05.py --reference <原R05预测CSV路径>`。不同硬件的 FP16/FP32 数值可能有细微差异，新结果单独保存，不冒充原测试结果。

# 成员4 · 话题挖掘与情绪联动
阅读 analysis_zh.md 查看方法、模型比较、结果与局限。向成员5提供 topic/doc_topic_dist.csv 与 topic/topic_name.csv。以字符串读入 _id 后关联预测结果；topic_id=-1 表示无法分配。
本目录已合并到 `交接包/opinion_monitor/topic`。在 `交接包` 目录下运行下列命令（脚本按自身位置解析输入输出路径）。复现包含全套拟合，展示已有结果无需重新运行。
```sh
python opinion_monitor/topic/topics.py
python opinion_monitor/topic/review.py
python opinion_monitor/topic/figures.py
python opinion_monitor/topic/report.py
```
topics.py 用词表频次下限5、文档频率上限80%、在线LDA、5轮训练。report.py 校验主键、占比、记录数及词云数。所有图片以180dpi输出。随机种子与环境版本见代码和 requirements.txt。图形脚本会自动选择系统中可用的中文字体（Windows 优先微软雅黑/黑体，Linux 用 Noto CJK）。每次改变训练数据或模型参数后应重新核对 topic_name.csv。数据不随本包重复分发。

第三版按小组反馈调整话题分析词表。否定词和程度词按完整 token 过滤，例如“不、没、没有、很、非常、好”。清洗结果单独保存为 topic/topic_tokens.csv（_id、tokens_topic），供 LDA 和成员5的共现网络使用。该表可按 _id 与原预测表一对一关联。

## R05 情绪更新
模型替换时保留 LDA 主题分配，运行 refresh_emotions.py、review.py、figures.py、report.py 刷新情绪统计；无需重新拟合 LDA。
