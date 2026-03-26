# 中文短文本 BERTopic 运行说明

本项目当前已经完成了数据扫描和建模前评估，最适合直接用于 BERTopic 的输入文件是：

- `model_input_for_bertopic.csv`
- 文本列：`reason_clean_basic`

当前机器里检测到的默认 Python 是 `3.13.7`。实际执行时，阻塞点不是数据，而是本地缺少 BERTopic 相关依赖。

## 推荐环境

建议优先使用 Python `3.11` 或 `3.12` 的虚拟环境再安装依赖。

原因：

- BERTopic 当前 PyPI 包要求 `Python >= 3.10`
- `sentence-transformers` 文档要求 `Python 3.9+`
- `hdbscan` 在 Windows 上通常更依赖现成 wheel，Python `3.13` 失败概率相对更高

参考：

- [BERTopic PyPI](https://pypi.org/project/bertopic/)
- [BERTopic 安装文档](https://bertopic.com/how-can-i-install-bertopic/)
- [sentence-transformers 安装说明](https://www.sbert.net/docs/installation.html)
- [hdbscan PyPI](https://pypi.org/project/hdbscan/)

## 安装方式一：继续使用当前 Python 直接安装

如果你想先直接试当前环境，在项目目录终端执行：

```powershell
cd D:\xunyuan
python -m pip install --upgrade pip setuptools wheel
python -m pip install pandas openpyxl scikit-learn jieba umap-learn hdbscan sentence-transformers bertopic
```

如果这一步能成功，继续执行：

```powershell
python run_bertopic_analysis.py
```

## 安装方式二：推荐，新建 Python 3.11 虚拟环境

如果你本机已经装了 Python 3.11，可以在项目目录执行：

```powershell
cd D:\xunyuan
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install pandas openpyxl scikit-learn jieba umap-learn hdbscan sentence-transformers bertopic
python run_bertopic_analysis.py
```

如果 `py -3.11` 不可用，先安装 Python 3.11，再重复上面的命令。

## 依赖清单

脚本运行至少需要这些包：

```text
pandas
openpyxl
scikit-learn
jieba
umap-learn
hdbscan
sentence-transformers
bertopic
```

## 安装后校验

安装完成后，可以先用下面的命令验证依赖是否齐全：

```powershell
python - <<'PY'
import importlib.util
mods = [
    "pandas",
    "openpyxl",
    "sklearn",
    "jieba",
    "umap",
    "hdbscan",
    "sentence_transformers",
    "bertopic",
]
for m in mods:
    print(f"{m}: {'OK' if importlib.util.find_spec(m) else 'MISSING'}")
PY
```

在 PowerShell 中如果 here-doc 不方便，也可以直接执行：

```powershell
python -c "import importlib.util; mods=['pandas','openpyxl','sklearn','jieba','umap','hdbscan','sentence_transformers','bertopic']; [print(f'{m}: ' + ('OK' if importlib.util.find_spec(m) else 'MISSING')) for m in mods]"
```

## 运行脚本

依赖安装完成后，在项目目录执行：

```powershell
cd D:\xunyuan
python run_bertopic_analysis.py
```

## 预期输出

依赖完整且建模成功后，脚本会输出这些核心文件：

- `topic_info.csv`
- `document_topic_info.csv`
- `outlier_records.csv`
- `topic_representative_samples.csv`
- `topic_keywords.csv`
- `analysis_summary.md`
- `bertopic_analysis.xlsx`
- `topic_model.pkl`
- `topics_barchart.html`
- `topics_map.html`
- `topics_heatmap.html`

## 如果安装失败

优先按这个顺序排查：

1. 先升级 `pip setuptools wheel`
2. 如果 `hdbscan` 安装失败，改用 Python `3.11`
3. 如果 `sentence-transformers` 拉取较慢，重试安装命令
4. 如果你在公司内网环境，确认终端可以访问 PyPI

## 当前项目中的脚本

- `preprocess_for_bertopic.py`：第一轮弱预处理脚本
- `run_bertopic_analysis.py`：BERTopic 全流程分析脚本

