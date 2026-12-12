

### **1. 克隆到新的文件夹**

```
cd $HOME

git lfs install

git clone https://github.com/UMR127383636/EmoPulse.git EmoPulse_test

cd EmoPulse_test

git lfs pull
```

### **2. 创建独立虚拟环境**

```
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### **3. 安装依赖**

```
python -m pip install torch==2.6.0

python -m pip install "numpy==1.26.4" -r requirements-inference.txt
```

### **4. 测试 R05 模型**

```
python -m model_train.bert.bert_infer --device cpu
```

如果能够正常输出情绪标签及预测概率，就说明模型下载和加载成功。

### **5. 打开网站**

```
python -m streamlit run opinion_monitor/app.py --server.port 8502
```

### **6. TextCNN 误差分析**

- 报告：`model_train/out/error_analysis/error_analysis_textcnn.md`
- 图表：`report/figures/error_analysis_textcnn_*.png`（混淆矩阵、Top 混淆、长度、置信度、可靠性）
- 复现：`python model_train/error_analysis.py`（读取 `model_train/out/member_results/pred_textcnn_test.csv` 与 `data/clean/smp_test.csv`）

当前 TextCNN 为 v2（label smoothing=0.1、weight decay=1e-4）：测试 Acc **0.7226**、Macro-F1 **0.6607**，
相比 v1（0.6821 / 0.6102）整体提升约 5 个点，六类均有改善。
