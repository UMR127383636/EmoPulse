# R05 交接包当前状态

已更换模型配置及推理接口；本小体积交接包因附件大小限制不重复携带权重，请从你已有的 best_model.zip 自动导入精确匹配的 R05 权重。原始数据、TextCNN、LDA 话题分配保留。原 BERT 的预测与关联统计已封存在 `historical_BERT_results/`，不得作为 R05 结果。当前包尚未运行新的完整测试集及 12000 条微博推理。

**首次使用：** 在交接包根目录，激活已有 Python/PyTorch 环境，运行 `python -m pip install -r requirements-inference.txt`，执行 `python install_r05_weights.py "原 best_model.zip 路径"`，然后执行 `python -u refresh_r05.py`。见到 `R05 FULL HANDOFF COMPLETED` 后运行 `python -m streamlit run opinion_monitor/app.py`。若只做实时推理，可直接启动 app 后选择情绪推理页。若需要逐条核对原测试预测，可用 `python -u refresh_r05.py --reference <原R05预测CSV路径>`。不同硬件的 FP16/FP32 数值可能有细微差异，新结果单独保存，不冒充原测试结果。

# 测试集模型对比（更新版）

TextCNN 已更新为 v2（label smoothing=0.1、weight decay=1e-4），测试 Macro-F1 0.6607；v1 结果保留在历史记录中。RoBERTa R05 的结果由 refresh_r05.py 计算。详细指标见 `model_train/out/member_results/eval_metrics.csv`、`experiment_compare.csv` 和 `eval_bert.json`（兼容文件名）。旧 BERT 的训练时间及推理速度不再作为 R05 的数据使用。不同硬件或计时口径的速度不宜直接比较。模型选择以验证集为依据，R05 的选择限于新 RoBERTa 阶段。
