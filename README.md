# 基于 K-Means 聚类的向量近邻检索实验

本项目复现 *The Faiss Library* 中的 IVF 倒排索引方法，研究两件事：改变聚类中心数量如何影响中心对未见查询的表示误差，以及缩小搜索范围能节省多少时间、漏掉多少真正的近邻。SIFT1M 的每一条记录是 128 维图像局部特征；训练 K-Means 时不使用类别标签。[论文 v4](https://arxiv.org/abs/2401.08281v4) · [期刊版本](https://doi.org/10.1109/TBDATA.2025.3618474)

**[本次正式结果、六张图及整套原始记录](results/full-20261204-100154-426782/REPORT.md)**

在单 CPU 线程、10 万条底库与 1,000 条查询上，K=64、每次访问 4 个簇是达到 90% 召回率的已测配置中最快的一组。前十近邻召回率为 **90.71%**，整批查询摊销 **0.0927 毫秒/条**，相对精确搜索加速 **3.36 倍**。K=256、每次访问 16 个簇时，召回率达到 **96.90%**，摊销耗时为 **0.1024 毫秒/条**。运行时间随硬件和系统负载变化。

![实际运行所得的速度与召回率曲线](results/full-20261204-100154-426782/tradeoff.png)

## 1. 创建环境

以下命令在 Windows PowerShell 中执行。已验证组合为 64 位 Python 3.11.9 和 requirements.txt 中的四个固定版本。其他平台可使用 Python 3.11 的虚拟环境；图表优先使用系统中文字体，检测不到时使用英文标注。

```powershell
git clone https://github.com/huyuelei0920/faiss-kmeans-sift1m-reproduction.git
Set-Location faiss-kmeans-sift1m-reproduction
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --only-binary=:all: -r requirements.txt
```

## 2. 准备数据

从 [ANN-Benchmarks 数据发布页](https://github.com/erikbern/ann-benchmarks#data-sets) 下载 `sift-128-euclidean.hdf5`。项目只提交数据来源、抽样索引和小体积的实验记录。若本地已经有这个文件，直接让 `$data` 指向它即可。

```powershell
New-Item -ItemType Directory -Force data | Out-Null
$data = ".\data\sift-128-euclidean.hdf5"
$url = "https://ann-benchmarks.com/sift-128-euclidean.hdf5"
curl.exe -fL --retry 2 -o $data $url
(Get-FileHash $data -Algorithm SHA256).Hash
```

完整文件长度为 525,128,288 字节。运行脚本也会核对摘要：
`dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`。

## 3. 先快速检查，再跑完整复现

```powershell
& $py reproduce_faiss.py --data $data --smoke --out runs
& $py reproduce_faiss.py --data $data --out runs
```

快速模式使用 2 万条底库、100 条查询。正式模式使用 10 万条底库、1,000 条独立查询。终端最后会输出 `OK:` 和独立的时间戳目录。打开该目录里的 `REPORT.md` 即可查看结果。若只想从原始记录重新生成图表和报告，可运行以下命令：

```powershell
& $py report_results.py results/full-20261204-100154-426782
```

## 4. 实验参数与指标

| 环节 | 做法 |
|---|---|
| 抽样 | 从 HDF5 的 train 无放回选 100,000 条，种子 42；再从底库选 16,384 条供两套聚类模型共同训练，种子 43。测试取 test 的前 1,000 条。 |
| 无监督训练 | K-Means 分别学习 64 和 256 个中心，固定聚类种子 42、25 次迭代、一次初始化。用独立查询到最近中心的平均平方欧氏距离衡量量化误差。 |
| 正确答案 | 用 IndexFlatL2 在同一份 10 万条底库上重算前 10 个近邻；返回 ID 对应子集的局部行号。 |
| 检索对照 | 每个索引分别查询最近的 1、4、16 个簇。记录访问簇内的实际候选数，并比较相同访问簇数及相同访问比例下的结果。 |
| 查询计时 | 单线程，完整批量统一预热，轮换七种配置的顺序，共 5 轮。加速比为精确基准的整批耗时中位数除以相应配置的中位数。 |
| 召回与核对 | 每条查询取近似前 10 个 ID 与精确前 10 个 ID 的交集大小除以 10，对所有查询求均值。全簇扫描逐查询验证；对并列边界重新计算距离。 |

论文第 3.1–3.4 节给出精确基准、召回率和查询参数的评估思路，第 5.1 节介绍 IVF 聚类索引。本项目选择的数据规模、两档中心数、六种参数组合及 90% 目标属于课程实验设计。

## 5. 结果文件

| 文件 | 用途 |
|---|---|
| `training.csv`、`cluster_sizes.csv` | 两种模型的训练时间、入库时间、查询量化误差，以及全部 320 个簇的实际大小 |
| `search.csv`、`timings.csv` | 精确基准与六组近似检索汇总，及 35 条原始计时 |
| `checks.json`、`neighbors.npz` | 全簇核对、抽样行号、精确及近似近邻 ID，可独立重算召回率 |
| `case.json`、`environment.json` | 漏检案例与簇排名，以及硬件、版本、数据摘要和随机种子 |
| `training.png`、`cluster_sizes.png` | 聚类训练代价与量化误差、簇大小分布 |
| `tradeoff.png`、`candidates_speedup.png` | 耗时与召回率、候选规模与加速倍数 |
| `timing_rounds.png`、`query_case.png` | 重复计时的波动、单条查询逐近邻的找回情况 |

[Faiss 官方 IVF 示例](https://github.com/facebookresearch/faiss/blob/main/tutorial/python/2-IVFFlat.py) · [Faiss 聚类训练说明](https://github.com/facebookresearch/faiss/wiki/FAQ#questions-about-training)
