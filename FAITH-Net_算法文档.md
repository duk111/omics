# FAITH-Net 算法文档

本文档描述当前 FAITH-Net 分析流程的方法学定义和关键参数，不依赖任何代码目录结构。

## 1. 输入数据

算法输入三类数据：

1. 转录组矩阵 `G_raw`：样本 × 基因。
2. 代谢组矩阵 `M_raw`：样本 × 代谢物。
3. 样本分组信息：品种、处理、时间点、生物学重复。

当前实验设计假定包含：

```text
2 个品种: H, J
2 个处理: S, C
14 个时间点
多生物学重复
```

环境组合记为：

```text
HS, HC, JS, JC
```

其中 `H/J` 表示品种，`S/C` 表示盐处理/对照。

已知盐响应基因只用于结果验证和命中率统计，不参与初筛、建模、调参或排序打分。

## 2. 预处理

当前默认不对转录组和代谢组做 `log2(x+1)` 转换。

预处理顺序为：

1. 按缺失比例过滤特征。
2. 缺失值插补。
3. 转录组和代谢组分别做全样本 Z-score。
4. 按 `environment × time` 聚合生物学重复。

聚合后得到状态点矩阵：

```text
G_mean[e,t,g]
M_mean[e,t,m]
```

其中：

```text
e = environment
t = time
g = gene
m = metabolite
```

聚合时同时保留重复方差，并构造代谢物可靠性权重：

```text
w[e,t,m] = 1 / (Var_rep[M(e,t,m)] + epsilon)
```

权重按每个代谢物的 5% 和 95% 分位数截断，异常或缺失权重替换为 1。

关键参数：

```text
missing_feature_threshold = 0.5
knn_neighbors = 5
trans_log2 = false
metab_log2 = false
scale = true
reliability_weight_epsilon = 1e-6
```

## 3. 全局基因初筛

当前初筛是全局基因初筛。所有代谢物共享同一批候选基因。

初筛不使用 known genes。

最终候选基因数量固定为：

```text
Top850
```

### 3.1 盐响应强度分数 S_salt

对每个基因 `g`，先计算两个品种内的盐响应轨迹：

```text
Delta_H(t,g) = G_mean[HS,t,g] - G_mean[HC,t,g]
Delta_J(t,g) = G_mean[JS,t,g] - G_mean[JC,t,g]
```

将两个轨迹的绝对值合并：

```text
V_salt(g) = {|Delta_H(t,g)|, |Delta_J(t,g)| : t = 1,...,14}
```

盐响应强度定义为 Top3 平均：

```text
S_salt(g) = meanTop3(V_salt(g))
```

该指标衡量基因是否被盐处理明显扰动。使用 Top3 平均而不是最大值，是为了降低单个时间点噪声的影响。

### 3.2 滞后跨组学关联分数 MAS

当前只计算 Pearson 相关，不计算 Spearman。

对每个基因 `g`、代谢物 `m`、滞后 `lag` 计算绝对 Pearson 相关。

当前初筛 MAS 使用三个 lag：

```text
lag in {0, 1, 2}
```

定义为：

```text
lag = 0:
Cor(g,m,0) = |Pearson(G_mean[e,t,g], M_mean[e,t,m])|

lag = 1:
Cor(g,m,1) = |Pearson(G_mean[e,t-1,g], M_mean[e,t,m])|

lag = 2:
Cor(g,m,2) = |Pearson(G_mean[e,t-2,g], M_mean[e,t,m])|
```

统一约定 `lag=l` 表示基因表达 `G(t-l)` 与代谢物 `M(t)` 对齐。

将所有代谢物和所有 lag 的绝对相关合并后，取 Top3 平均：

```text
MAS(g) = meanTop3({Cor(g,m,lag) : all m, lag in {0,1,2}})
```

### 3.3 Min-Rank 融合

分别对所有基因按 `S_salt` 和 `MAS` 从大到小排序：

```text
Rank_S_salt(g)
Rank_MAS(g)
```

融合排名为：

```text
Rank_best(g) = min(Rank_S_salt(g), Rank_MAS(g))
```

最终候选基因集：

```text
G_candidate = Top850_g(Rank_best)
```

初筛诊断分数：

```text
PrescreenScore(g) = 1 / Rank_best(g)
```

## 4. 联合模型输入构造

当前联合模型不使用硬差分：

```text
DeltaM(t) = M(t) - M(t-1)
```

模型目标变量改为代谢物水平值：

```text
y[e,t,m] = M_mean[e,t,m]
```

同时保留前一时间点代谢物水平作为混杂协变量：

```text
y_lag1[e,t,m] = M_mean[e,t-1,m]
```

### 4.1 基因滞后设计

当前最大 lag 为：

```text
max_lag = 2
```

实际使用的基因 lag 集合为：

```text
lag in {0, 1, 2}
```

对每个候选基因 `g`，构造：

```text
X[e,t,g,0] = G_mean[e,t,g]
X[e,t,g,1] = G_mean[e,t-1,g]
X[e,t,g,2] = G_mean[e,t-2,g]
```

仅保留同时满足以下条件的状态点：

```text
M_mean[e,t,m] 存在
M_mean[e,t-1,m] 存在
G_mean[e,t,g], G_mean[e,t-1,g], G_mean[e,t-2,g] 均存在
```

由于需要 `t-2`，每个环境内较早时间点会被自动跳过。

### 4.2 混杂变量

联合模型残差化时使用以下混杂变量：

```text
time
time^2
y_lag1 = M_mean[e,t-1,m]
global expression PCs
```

全局表达 PC 从聚合后的基因状态点矩阵中计算。

关键参数：

```text
n_pcs = 2
orthogonal_model = ridge
crossfit = leave-one-environment-out
max_lag = 2
gene_lags = [0, 1, 2]
model_target = metabolite_level
metabolite_lag1_confounder_retained = true
```

## 5. 残差化与锚变换

对每个代谢物任务，先将目标变量和基因设计矩阵对混杂变量做交叉拟合残差化：

```text
y_tilde = residual(y | confounders)
X_tilde = residual(X | confounders)
```

交叉拟合按环境留出：

```text
leave-one-environment-out
```

残差化模型当前使用 ridge。

随后对 `y_tilde` 和 `X_tilde` 做因子锚变换。

环境顺序固定为：

```text
HS, HC, JS, JC
```

三个因子方向为：

```text
c_v  = [+1, +1, -1, -1]   # variety: H vs J
c_t  = [+1, -1, +1, -1]   # treatment: S vs C
c_vt = [+1, -1, -1, +1]   # variety × treatment interaction
```

给定输入向量或矩阵 `A`，将其分解为：

```text
A = A_residual + P_v A + P_t A + P_vt A
```

锚变换为：

```text
W(A) = A_residual
     + sqrt(gamma_v)  * P_v A
     + sqrt(gamma_t)  * P_t A
     + sqrt(gamma_vt) * P_vt A
```

主流程固定：

```text
gamma_t = 1.0
gamma_vt = gamma_v
```

## 6. gamma_v 选择

候选网格：

```text
gamma_v_grid = {1, 2, 4, 8, 16}
```

选择流程：

1. 代理阶段：在全网格上计算 leave-one-variety-out 不变性偏离。
2. 取不变性偏离最小的前 2-3 个候选进入缩小网格。
3. 在缩小网格上运行完整联合模型定标。
4. 对每个候选计算留出品种不变性偏离 `I(gamma_v)`。
5. 取最优点：

```text
gamma_v* = argmin_g I(g)
```

6. 用 1-SE 规则圈出区域：

```text
region = {g : I(g) <= I(gamma_v*) + SE}
```

7. 主结果固定取区域内最小的 `gamma_v`：

```text
gamma_v = min(region)
```

敏感性分析保留 `region ∪ {1.0}` 的曲线。

当前运行中通常主结果为：

```text
gamma_v = 1.0
gamma_t = 1.0
gamma_vt = 1.0
```

## 7. 树结构多任务稀疏模型

模型对所有代谢物联合拟合。

系数张量：

```text
beta[g,m,l]
```

其中：

```text
g = candidate gene
m = metabolite
l = gene lag, l in {0,1,2}
```

目标函数：

```text
sum_m (1/n_m) sum_i w[i,m] * (y[i,m] - X[i,m] beta[:,m,:])^2
+ lambda1 * sum_g ||beta[g,:,:]||_2
+ lambda2 * sum_g,m ||beta[g,m,:]||_2
+ lambda3 * ||beta||_1
```

三层稀疏含义：

```text
lambda1: gene-level group sparsity
lambda2: gene-metabolite-level group sparsity
lambda3: coefficient-level sparsity
```

当前比例参数：

```text
lambda2 = rho2 * lambda1
lambda3 = rho3 * lambda1
rho2 = 0.5
rho3 = 0.2
```

优化方法为 FISTA + 分层 proximal operator。

关键参数：

```text
faith_fista_max_iter = 300
faith_fista_tol = 1e-4
```

## 8. lambda 选择

先计算零点梯度，得到：

```text
lambda_max = max_g ||grad_0[g,:,:]||_2
```

lambda 路径为几何序列：

```text
lambda_path = geomspace(lambda_max, 0.01 * lambda_max, 18)
```

对每个 lambda 拟合联合模型，记录选中基因数：

```text
SelectedGenes(lambda)
```

主 lambda 选择目标：

```text
target_q = 50
```

选择规则：

```text
lambda1 = argmin_lambda |SelectedGenes(lambda) - target_q|
```

若距离相同，取更大的 lambda。

关键参数：

```text
faith_q = 50
faith_lambda_path_size = 18
faith_lambda_path_min_q = 5
faith_lambda_path_max_q = 80
```

## 9. CPSS 稳定选择

在选定 `lambda1` 后运行互补半样本稳定选择。

每次 bootstrap 中：

1. 对每个环境内的时间点随机切半。
2. 得到两个互补半样本。
3. 分别在两个半样本上拟合联合模型。
4. 记录基因、基因-代谢物、lag 的入选频率。

关键参数：

```text
bootstrap = 100
random_state = 42
```

输出稳定性：

```text
Pi_g      = gene-level selection frequency
Pi_gm     = gene-metabolite selection frequency
LagFreq_l = lag-level selection frequency
```

平均选中基因数：

```text
observed_cpss_q = mean number of selected genes across CPSS fits
```

PFER 近似界：

```text
PFER = observed_cpss_q^2 / ((2*pi_thr - 1) * n_candidate_genes)
```

当前主阈值：

```text
pi_thr = 0.75
```

进入高置信网络的边满足：

```text
Pi_gm >= pi_thr
```

## 10. 边方向、lag 和环境效应

对每个基因-代谢物边，选择绝对系数最大的 lag：

```text
BestLag(g,m) = argmax_l |beta[g,m,l]|
Theta(g,m)   = beta[g,m,BestLag]
```

当前输出方向：

```text
Gene(t-BestLag) -> Metabolite(t)
```

其中：

```text
BestLag = 0 表示 Gene(t)   -> Metabolite(t)
BestLag = 1 表示 Gene(t-1) -> Metabolite(t)
BestLag = 2 表示 Gene(t-2) -> Metabolite(t)
```

同时按环境计算边效应：

```text
Theta_HS
Theta_HC
Theta_JS
Theta_JC
```

## 11. 结果表含义

### T01: Metabolite Summary

每个代谢物一行，记录：

```text
CandidateGenes
CandidateEdges
CausalEdges
TopGene
TopPi
GammaV
```

### T02: Causal Network

高稳定性网络，仅包含：

```text
Pi_gm >= pi_thr
```

当前 `pi_thr=0.75`。

### T03: All Candidate Edges

所有候选基因-代谢物边，包含：

```text
Gene
Metabolite
Direction
BestLag
Theta
Sign
Pi_g
Pi_gm
LagFreq_l0
LagFreq_l1
LagFreq_l2
PrescreenScore
S_salt
MAS
Rank_S_salt
Rank_MAS
Rank_best
KnownSaltGene
Theta_HS
Theta_HC
Theta_JS
Theta_JC
```

### T04: Gene Ranking

基因层面排序表，主要字段：

```text
Gene
Pi_g
MaxPi_gm
ConnectedMetabolites
BestMetabolite
Rank
KnownSaltGene
```

其中 `ConnectedMetabolites` 基于 T02 高置信网络统计。如果 T02 为空，则该列通常为 0。

### T05: Known Gene Validation

known genes 只用于验证，输出：

```text
PrecisionAtK
RecallAtK
EnrichmentAtK
HypergeomP
KnownGeneMedianRank
AUPRC
```

### T06: Gamma Sensitivity

记录 gamma 网格、缩小网格、1-SE 区域和主结果 gamma。

## 12. 当前关键参数汇总

```text
trans_log2 = false
metab_log2 = false
missing_feature_threshold = 0.5
knn_neighbors = 5
scale = true

prescreen_top_genes = 850
prescreen_scores = S_salt, MAS
S_salt = meanTop3(|HS-HC|, |JS-JC|)
MAS_lags = {0, 1, 2}
MAS = meanTop3(abs Pearson over all metabolites and MAS_lags)

model_target = M(t)
gene_lags = {0, 1, 2}
max_lag = 2
retain_M_t_minus_1_confounder = true
n_pcs = 2

gamma_v_grid = {1, 2, 4, 8, 16}
gamma_t = 1.0
gamma_vt = gamma_v
gamma_selection = 1-SE region, choose min gamma_v in region

faith_q = 50
faith_lambda_path_size = 18
rho2 = 0.5
rho3 = 0.2
faith_fista_max_iter = 300
faith_fista_tol = 1e-4

bootstrap = 100
pi_thr = 0.75
random_state = 42
```
