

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



## 研究补充材料

词表文件及 R05 入口使用状态见 [词表使用状态说明](docs/research/词表使用状态说明.md)。TextCNN 四组删词实验的验证汇总、D 组测试指标及误差分析见 [实验记录](docs/research/TextCNN四组实验/README.md)。新版词表尚未接入 R05 预处理或推理代码，原始微博行级数据和模型权重按仓库既有规则管理。
