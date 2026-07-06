# FAITH-Net 数据流记录

本文档记录当前分支 4 中 FAITH-Net 的**实际代码数据流**。后续算法改动也追加记录在本文档中，避免设计文档、代码实现和实验结果之间脱节。

更新时间：2026-07-03

---

## 1. 当前运行入口

主入口：

```powershell
python run.py `
  --gene-csv DEAT.csv `
  --metab-csv metab17.csv `
  --group-csv group.csv `
  --known-salt-gene-file known_genes.csv `
  --output-dir results/faith17
```

当前入口调用链：

```text
run.py
  -> load_as_anndata()
  -> preprocess_adata()
  -> MultiOmicsEngine.run_all()
  -> run_faith_net()
```

---

## 2. 输入数据约定

### 2.1 转录组

输入文件：`--gene-csv`

格式：

```text
行 = 基因
列 = 样本
```

示例样本名：

```text
HS01_R1
HS01_R2
JC14_R1
```

### 2.2 代谢组

输入文件：`--metab-csv`

格式：

```text
行 = 代谢物
列 = 样本
```

### 2.3 分组表

输入文件：`--group-csv`

必须包含：

```text
sample_id, group1, group2
```

其中当前代码主要使用 `sample_id` 来排序样本。样本本身的环境、时间和重复信息由样本名解析得到。

---

## 3. 样本对齐与样本信息解析

### 3.1 样本对齐

代码位置：

```text
src/omicsprism/io.py
```

流程：

1. 读取转录组和代谢组矩阵。
2. 转置为：

```text
行 = 样本
列 = 特征
```

3. 取转录组和代谢组共有样本。
4. 按 `group.csv` 中 `sample_id` 顺序排列共有样本。
5. `group.csv` 中不存在于两张矩阵共有样本里的行会被忽略。
6. 矩阵共有但不在 `group.csv` 中的样本会追加到后面。

### 3.2 样本名解析

代码位置：

```text
src/omicsprism/sample_schema.py
```

样本名格式：

```text
[variety][treatment][time]_R[replicate]
```

示例：

```text
HS04_R1
```

解析为：

```text
variety    = H
treatment  = S
time       = 4
replicate  = 1
environment = HS
```

---

## 4. 预处理流程

代码位置：

```text
src/omicsprism/io.py::preprocess_adata()
```

当前默认参数：

```text
missing_feature_threshold = 0.5
knn_neighbors = 5
trans_log2 = False
metab_log2 = False
scale = True
```

### 4.1 转录组预处理

当前流程：

1. 删除缺失比例大于 `0.5` 的基因。
2. 默认**不做** `log2(x+1)`。
3. 若存在缺失值，用 `KNNImputer(n_neighbors=5)` 填补。
4. 删除方差为 0 的基因。
5. 对每个基因做 Z-score 标准化。

即：

```text
DEAT.csv -> 缺失过滤 -> KNN 填补 -> 常数基因删除 -> Z-score
```

### 4.2 代谢组预处理

当前流程：

1. 删除缺失比例大于 `0.5` 的代谢物。
2. 默认**不做** `log2(x+1)`。
3. 若存在缺失值，用 `KNNImputer(n_neighbors=5)` 填补。
4. 删除方差为 0 的代谢物。
5. 对每个代谢物做 Z-score 标准化。

即：

```text
metab*.csv -> 缺失过滤 -> KNN 填补 -> 常数代谢物删除 -> Z-score
```

如需显式开启代谢组 log 转换，运行时添加：

```powershell
--metab-log2
```

如需显式开启转录组 log 转换，运行时添加：

```powershell
--trans-log2
```

---

## 5. 生物学重复处理

代码位置：

```text
src/omicsprism/temporal.py::aggregate_replicates_with_variance()
```

注意：当前流程是**先对所有重复样本做预处理和 Z-score 标准化，再聚合重复**。

进入 FAITH-Net 后，按以下键分组：

```text
environment, variety, treatment, time
```

对同一环境、同一时间点的重复样本计算均值和方差。

### 5.1 基因表达聚合

```text
G_mean[e,t,g] = mean_r G[e,t,r,g]
G_var[e,t,g]  = var_r  G[e,t,r,g]
```

后续建模使用：

```text
G_mean[e,t,g]
```

### 5.2 代谢物聚合

```text
M_mean[e,t,m] = mean_r M[e,t,r,m]
M_var[e,t,m]  = var_r  M[e,t,r,m]
```

后续建模使用：

```text
M_mean[e,t,m]
```

### 5.3 可靠性权重

代谢物重复方差会转成可靠性权重：

```text
w[e,t,m] = 1 / (M_var[e,t,m] + epsilon)
```

其中：

```text
epsilon = 1e-6
```

随后按每个代谢物的 5% 和 95% 分位数裁剪：

```text
w = clip(w, Q0.05, Q0.95)
```

异常权重、缺失权重或无穷权重替换为 1。

这些权重进入后续加权平方损失。

---

## 6. Response Variable And Lag Design

Code location:

```text
src/omicsprism/faith.py::_build_lagged_design()
src/omicsprism/faith.py::_build_faith_confounder_matrix()
```

### 6.1 Current metabolite response

The downstream joint model no longer uses hard temporal difference `DeltaM = M(t) - M(t-1)`.

Current response:

```text
y[e,t,m] = M_mean[e,t,m]
```

The previous metabolite level is retained as a confounder:

```text
y_lag1[e,t,m] = M_mean[e,t-1,m]
```

### 6.2 Gene lag design

Default maximum lag is now:

```text
max_lag = 2
```

For each metabolite `m` and gene `g`, the design matrix uses:

```text
X[e,t,g,0] = G_mean[e,t,g]
X[e,t,g,1] = G_mean[e,t-1,g]
X[e,t,g,2] = G_mean[e,t-2,g]
```

So the active lag set is:

```text
l in {0, 1, 2}
```

Rows are kept only when `M(t-1)` and all required gene lag values exist.

---

## 7. 全局表达 PC 与连续混杂

代码位置：

```text
src/omicsprism/causal.py::build_global_expression_pcs()
src/omicsprism/faith.py::_build_faith_confounder_matrix()
```

### 7.1 全局表达 PC

在聚合后的基因表达矩阵 `G_mean` 上做 PCA。

默认：

```text
n_pcs = 2
```

### 7.2 连续混杂矩阵

对每个代谢物 `m`，每个样本行 `(e,t)`：

```text
C_m[e,t] = [t, t^2, M_mean[e,t-1,m], PC1[e,t], PC2[e,t]]
```

这些变量进入 DML 残差化。

---

## 8. Current Prescreen Flow

Code location:

```text
src/omicsprism/faith.py::_global_salt_mas_prescreen()
```

The current prescreen is a global gene prescreen. All metabolites share the same candidate gene set.

Input matrices are already z-scored and aggregated by `environment x time`:

```text
G_mean[e,t,g]
M_mean[e,t,m]
```

### 8.1 Salt response strength: S_salt

For each gene `g`, compute two salt-response trajectories:

```text
Delta_H(t) = G_mean[HS,t,g] - G_mean[HC,t,g]
Delta_J(t) = G_mean[JS,t,g] - G_mean[JC,t,g]
```

where `t = 1, ..., 14`.

Merge the absolute values from both trajectories and use the mean of the top 3 values:

```text
S_salt(g) = meanTop3({|Delta_H(t)|, |Delta_J(t)| : t = 1, ..., 14})
```

### 8.2 Lagged cross-omics association: MAS

Only Pearson correlation is used. Spearman is not used.

For every gene, metabolite, and `lag in {0, 1, 2}`:

```text
lag = 0:
Cor(g,m,0) = |Pearson(G_mean[e,t,g], M_mean[e,t,m])|

lag = 1:
Cor(g,m,1) = |Pearson(G_mean[e,t-1,g], M_mean[e,t,m])|

lag = 2:
Cor(g,m,2) = |Pearson(G_mean[e,t-2,g], M_mean[e,t,m])|
```

The unified convention is `lag=l`: gene expression `G(t-l)` is aligned with metabolite level `M(t)`.

```text
MAS(g) = meanTop3({Cor(g,m,lag) : all m, lag in {0,1,2}})
```

### 8.3 Min-Rank fusion

Rank all genes descending by `S_salt` and `MAS`:

```text
Rank_S_salt(g)
Rank_MAS(g)
```

Then keep the best rank:

```text
Rank_best(g) = min(Rank_S_salt(g), Rank_MAS(g))
```

### 8.4 Top850 cutoff

Sort by `Rank_best` ascending and keep the first 850 genes:

```text
G_candidate = Top850_g(Rank_best)
```

Known genes are not injected into the candidate pool and are not used for prescreen scoring.

T03 prescreen diagnostic columns:

```text
PrescreenScore = 1 / Rank_best
S_salt
MAS
Rank_S_salt
Rank_MAS
Rank_best
```

---

## 9. gamma 选择与析因锚变换

代码位置：

```text
src/omicsprism/faith.py::_select_gamma()
src/omicsprism/faith.py::_factored_anchor_transform()
```

### 9.1 析因对比

环境顺序固定为：

```text
HS, HC, JS, JC
```

三个析因方向：

```text
c_v  = [+1, +1, -1, -1]   # 品种 H vs J
c_t  = [+1, -1, +1, -1]   # 处理 S vs C
c_vt = [+1, -1, -1, +1]   # 品种 × 处理交互
```

### 9.2 当前 gamma 主流程

候选网格：

```text
gamma_v_grid = {1, 2, 4, 8, 16}
```

当前规则：

1. 代理阶段在全网格上计算 leave-one-variety-out 不变性偏离。
2. 取 2-3 个候选进入缩小网格。
3. 缩小网格上跑完整联合模型定标。
4. 用 1-SE 规则圈出区域。
5. 主结果取区域内最小的 `gamma_v`。

主流程固定：

```text
gamma_t  = 1.0
gamma_vt = gamma_v
```

### 9.3 析因锚变换

对 DML 残差化后的 `y_tilde` 和 `X_tilde` 做：

```text
W = (I - P_A) + sqrt(gamma_v) P_v + sqrt(gamma_t) P_t + sqrt(gamma_vt) P_vt
```

得到：

```text
y_anchor = W y_tilde
X_anchor = W X_tilde
```

---

## 10. 跨代谢物层次多任务模型

代码位置：

```text
src/omicsprism/faith.py::fit_tree_guided_multitask()
```

系数张量：

```text
beta[g,m,l]
```

当前目标函数：

```text
sum_m (1/n_m) sum_i w[i,m] (y[i,m] - X[i,m] beta[:,m,:])^2
+ lambda1 sum_g ||beta[g,:,:]||_2
+ lambda2 sum_g,m ||beta[g,m,:]||_2
+ lambda3 ||beta||_1
```

默认：

```text
q = 50
rho2 = lambda2 / lambda1 = 0.5
rho3 = lambda3 / lambda1 = 0.2
pi_thr = 0.75
```

优化器：

```text
FISTA + 自叶到根的层次 prox
```

prox 顺序：

```text
1. 元素级 L1 soft-threshold
2. gene × metabolite 组 soft-threshold
3. gene 组 soft-threshold
```

---

## 11. CPSS 稳定性选择

代码位置：

```text
src/omicsprism/faith.py::_run_cpss()
```

默认：

```text
B = 100
```

每轮在每个环境内按时间点随机劈成互补两半：

```text
I_b, I_b^c
```

每个半样本拟合一次层次多任务模型，记录：

```text
gene 是否被选中
gene × metabolite 是否被选中
best lag 是否被选中
```

基因级稳定性：

```text
Pi_g = gene 被选中次数 / (2B)
```

边级稳定性：

```text
Pi_gm = gene-metabolite 被选中次数 / (2B)
```

---

## 12. 输出表含义

输出目录由 `--output-dir` 指定。

### T01_FAITH_Metabolite_Summary.csv

每个代谢物的汇总：

```text
CandidateGenes
CandidateEdges
CausalEdges
TopGene
TopPi
GammaV
```

### T02_FAITH_Causal_Network.csv

高置信边：

```text
Pi_gm >= pi_thr
```

默认：

```text
pi_thr = 0.75
```

### T03_FAITH_All_Candidate_Edges.csv

全部候选边：

```text
Gene
Metabolite
Direction
BestLag
Theta
Sign
Pi_g
Pi_gm
LagFreq_l0/l1/l2
PrescreenScore
KnownSaltGene
NetworkLevel
Theta_HS/HC/JS/JC
```

### T04_FAITH_Gene_Ranking.csv

基因级排序表。

基因来源：

```text
Three-Score Min-Rank 初筛 Top850 基因
```

主排序：

```text
Pi_g 降序
```

辅助列：

```text
MaxPi_gm
ConnectedMetabolites
BestMetabolite
Rank
KnownSaltGene
```

### T05_FAITH_KnownGene_TopK_Validation.csv

已知盐响应基因 Top-k 验证：

```text
K
Hits
PrecisionAtK
RecallAtK
EnrichmentAtK
HypergeomP
KnownGeneMedianRank
AUPRC
```

### T06_FAITH_Gamma_Sensitivity.csv

gamma 选择与敏感性记录：

```text
GammaV
GammaT
GammaVT
Stage
InvarianceDeviation
SE
SelectedForReducedGrid
InOneSERegion
MainGamma
```

---

## 13. 当前待复验问题

以下问题来自旧版 `results/faith17` 结果。旧版结果使用的是 `lag + DeltaM + DML residual correlation` 初筛，并带有 `support >= 2` 硬过滤。2026-07-03 已将初筛替换为 Three-Score Min-Rank Top850，所以下列问题需要重跑后复验：

1. T04 中已知基因比例低于随机期望。
2. Top20/Top50 已知基因命中为 0。
3. T02 为空，说明没有边达到 `Pi_gm >= 0.75`。
4. 多任务模型结果主要集中在少数代谢物，部分代谢物 `Pi_gm` 全为 0。
5. `observed_cpss_q` 可能明显大于 `target_q`，提示 lambda 校准和 CPSS 半样本拟合需要进一步检查。

---

## 14. 后续改动记录

### 2026-07-03

- 建立本文档，用于记录当前 FAITH-Net 实际代码数据流。
- 当前默认：转录组和代谢组均不做 log2 转换。
- Current default: prescreen uses S_salt/MAS two-list Min-Rank global Top850.
- 当前默认：MAS 只计算 Pearson，不计算 Spearman。
- 当前默认：初筛不注入 known genes。
- 当前默认：`gamma_t=1.0`，`gamma_vt=gamma_v`。
- 当前默认：`q=50`，`rho2=0.5`，`rho3=0.2`，`pi_thr=0.75`。
