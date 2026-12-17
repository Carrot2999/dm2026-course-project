# 数据挖掘导论 2026 课程大作业

**代码仓库**：`https://github.com/你的用户名/dm2026-course-project`（上传后替换为真实地址）

本仓库包含四个必做任务与拓展一的完整实现、实验脚本与课程报告。

- 报告：`report/course-report.pdf`（LaTeX 源码在 `report/`）
- 代码：`code/`（按任务分文件）
- 结果：`results/`（各任务指标 JSON）；全部图表在 `report/figures/`

## 1. 环境配置

实验在 Windows 11 + CPU 环境完成，主要依赖如下（版本为实际运行版本）：

| 依赖 | 版本 |
|---|---|
| Python | 3.7 |
| PyTorch | 1.13.1 (CPU) |
| torchvision | 0.14.1 |
| scikit-learn | 0.19.2 |
| NumPy / pandas / SciPy | 1.21.6 / 0.23.4 / 1.1.0 |
| Matplotlib | 2.2.3 |
| Pillow | 9.5.0 |

安装示例：

```bash
pip install torch==1.13.1 torchvision==0.14.1 \
            scikit-learn==0.19.2 numpy==1.21.6 pandas==0.23.4 \
            matplotlib==2.2.3 pillow==9.5.0
```

注意：

- Python 3.7.0 的 `typing` 缺少 `OrderedDict`，`code/common.py` 在导入 torchvision 前做了兼容处理。
- 首次运行会联网下载 ImageNet 预训练的 ResNet18 权重（约 45 MB），之后会缓存到本地。
- 所有实验固定随机种子（`seed=0`），CPU 单机可在数分钟内复现。

## 2. 数据准备

把课程提供的压缩包解压到 `dataset/`，目录结构应为：

```
dataset/
├── cluster_ds/Cluster/{dataset/*.png, cluster_labels.json}
├── anomaly_ds/Image_Anomaly_Detection/{hazelnut,zipper}/{train,test}/...
├── thyroid_ds/thyroid/{train-set.csv, test-set.csv}
└── weather.csv
```

`dataset/作业说明_2026.pdf` 为题目说明。图像数据集较大（约 1.1 GB），
解压后体积约 1.5 GB。

## 3. 运行方法

所有脚本在 `code/` 目录下执行，结果写入 `results/`：

```bash
cd code

python task1_cluster.py      # 任务一：图像聚类
python task2_anomaly.py      # 任务二：图像异常检测
python task3_timeseries.py   # 任务三：时间序列预测
python task4_thyroid.py      # 任务四：无监督疾病判断
python ext_crossmodal.py     # 拓展一：跨模态统一框架
```

各脚本的输出：

| 脚本 | 输出 |
|---|---|
| `task1_cluster.py` | `task1_results.json`，t-SNE、k 选择、混淆矩阵、样本图 |
| `task2_anomaly.py` | `task2_results.json`，ROC、方法对比、异常热力图 |
| `task3_timeseries.py` | `task3_results.json`，预测曲线、误差分布、滞后重要性 |
| `task4_thyroid.py` | `task4_results.json`，ROC、PCA 散点、分数分布 |
| `ext_crossmodal.py` | `ext_results.json`，统一框架与专用方法对比 |

辅助脚本：`fix_lag.py` 把随机森林的滞后重要性重新对齐为“τ=1 为最新时刻”并重绘柱状图，
`diag_task1.py` 为特征/降维流程的对照实验。

运行时间参考（i9-14900HX，CPU）：任务一约 4 分钟（含特征提取与 t-SNE），
任务二约 6 分钟，任务三约 8 分钟（含 LSTM 与一维卷积训练），
任务四约 1 分钟，拓展约 3 分钟。

## 4. 报告编译

报告使用 `report/` 下的 LaTeX 模板（acmart + ctex，pdfLaTeX）。
`report/styles/` 与 `report/fonts/` 是课程提供的模板资源，未随本仓库分发；
编译前把课程模板中的这两个目录复制回 `report/` 即可。

```bash
cd report
export TEXINPUTS="$PWD/styles:$PWD/fonts:"
export BIBINPUTS="$PWD/bib:"
export BSTINPUTS="$PWD/bib:"
export TFMFONTS="$PWD/fonts:"
export VFFONTS="$PWD/fonts:"

pdflatex course-report.tex
bibtex course-report
pdflatex course-report.tex
pdflatex course-report.tex
```

在 Windows PowerShell 中把上述 `export` 换成：

```powershell
$env:TEXINPUTS="$PWD\styles;$PWD\fonts;"
$env:BIBINPUTS="$PWD\bib;"
$env:BSTINPUTS="$PWD\bib;"
$env:TFMFONTS="$PWD\fonts;"
$env:VFFONTS="$PWD\fonts;"
```

编译需要 TeX Live（含 `ctex`、`CJK`、`zhmetrics`、`newtx`、`inconsolata`、
`algorithm`、`algpseudocode`、`tikz`、`pgfplots`、`placeins`、`multirow`）。
也可以在 Overleaf 上传 `report/` 整个目录，编译器选 pdfLaTeX。

## 5. 结果摘要

| 任务 | 主要结果 |
|---|---|
| 一 图像聚类 | ARI 1.000，NMI 1.000，ACC 1.000，轮廓系数 0.910 |
| 二 图像异常检测 | 宏平均 AUROC 0.963（PatchCore 式），有监督上界 0.978 |
| 三 时间序列 | 最优 RMSE 3.332 ppm，$R^2$ 0.980（随机森林 + 增量目标） |
| 四 疾病判断 | AUROC 0.981，AP 0.821，TPR@FPR5% 0.936（Isolation Forest） |
| 拓展一 | 统一框架 AUROC：0.913 / 0.831 / 0.937（图像/图像/表格） |
