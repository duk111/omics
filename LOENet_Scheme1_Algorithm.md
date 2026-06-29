# LOENet 方案一算法流程文档

本文档依据当前分支代码实现编写，覆盖从 CSV 输入、预处理、时序聚合、候选基因筛选、正交化滞后效应估计、环境分型、边评分到结果导出的完整流程。

## 1. 算法目标

LOENet 用于在转录组和代谢组时间序列数据中筛选“基因 -> 代谢物”的候选调控边。当前实现不是普通静态相关网络，而是以代谢物变化量为响应变量，引入基因表达滞后项、时间/品种/处理/代谢物自回归项和全局表达主成分作为混杂控制，估计候选基因对后续代谢物变化的正交化效应。

核心建模方向为：

```text
Gene(t - lag) -> DeltaMetabolite(t)
```

其中：

- `Gene(t - lag)`：某环境下第 `t-lag` 时间点的基因平均表达。
- `DeltaMetabolite(t)`：同一环境下代谢物在 `t` 相对 `t-1` 的变化量。
- `lag`：滞后阶数，范围为 `1..max_lag`。

最终输出两类边：

- `all_edges`：每个代谢物-候选基因保留最佳滞后阶数后的候选边。
- `causal_network`：满足稳定性和综合边分数阈值的高置信边。

需要注意：代码中的 `causal_network` 是算法输出表名，表示高置信候选因果边；它仍然是基于观测数据和建模假设的候选结果，不等同于干预实验证明的严格因果关系。

## 2. 代码入口与主流程

命令行入口为 `run.py`，核心调用顺序如下：

```text
run.py
  -> load_as_anndata()
  -> preprocess_adata()
  -> MultiOmicsEngine(adata, cfg).run_all()
      -> _run_association_analysis()
          -> load_known_genes()
          -> run_loenet()
      -> save_results()
  -> write_h5ad()
```

主要模块职责：

| 模块 | 关键函数 | 职责 |
|---|---|---|
| `run.py` | `main` | 解析命令行参数，组织完整运行流程 |
| `config.py` | `AnalysisConfig` | 参数默认值、参数校验、输出目录创建 |
| `io.py` | `load_as_anndata`, `preprocess_adata` | 读取两组学矩阵，样本对齐，缺失处理，标准化 |
| `sample_schema.py` | `parse_sample_name`, `attach_sample_schema` | 从样本名解析品种、处理、时间和重复编号 |
| `temporal.py` | `aggregate_replicates_with_variance`, `compute_delta_y` | 按环境和时间聚合重复，计算代谢物变化量 |
| `causal.py` | `build_global_expression_pcs`, `build_confounder_matrix`, `residualize_matrix_crossfit` | 构建混杂变量矩阵，交叉拟合残差化 |
| `env_gate.py` | `assign_env_type` | 根据不同环境下效应大小进行环境分型 |
| `loenet.py` | `select_candidate_genes`, `run_loenet` | 候选筛选、滞后效应估计、稳定性评估、结果汇总 |
| `outputs.py` | `TABLE_FILE_PREFIXES` | 定义导出表名 |

## 3. 输入数据要求

### 3.1 转录组矩阵

命令行参数：`--gene-csv`

要求：

- CSV 第一列为基因 ID。
- 其余列为样本 ID。
- 数据矩阵形状为 `基因 x 样本`。
- 行名和列名不能重复。
- 数值列会强制转为数值，无法转换的值视为缺失值。

### 3.2 代谢组矩阵

命令行参数：`--metab-csv`

要求：

- CSV 第一列为代谢物 ID。
- 其余列为样本 ID。
- 数据矩阵形状为 `代谢物 x 样本`。
- 行名和列名不能重复。
- 数值列会强制转为数值，无法转换的值视为缺失值。

### 3.3 分组表

命令行参数：`--group-csv`

代码要求分组表至少包含以下列：

```text
sample_id, group1, group2
```

当前实现中，分组表主要用于决定样本排序：

1. 取转录组和代谢组共有样本。
2. 按 `group.csv` 中 `sample_id` 的出现顺序排列共有样本。
3. 若共有样本不在分组表中，则追加到末尾。

实际的 LOENet 样本元信息不是从 `group1/group2` 读取，而是从样本名解析。

### 3.4 样本命名规则

样本名必须匹配：

```text
^([HJ])([SC])(\d{2})_R(\d+)$
```

合法示例：

```text
HS04_R1
JC12_R2
```

解析字段：

| 字段 | 示例 `HS04_R1` | 含义 |
|---|---:|---|
| `variety` | `H` | 品种 |
| `treatment` | `S` | 处理，`S` 为盐处理，`C` 为对照 |
| `time` | `4` | 时间点 |
| `replicate` | `1` | 生物重复编号 |
| `environment` | `HS` | 品种与处理组合 |

当前固定使用四类环境：

```text
HS, HC, JS, JC
```

## 4. 配置参数

常用命令行参数及默认值：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--missing-feature-threshold` | `0.5` | 删除缺失比例超过阈值的特征 |
| `--knn-neighbors` | `5` | KNN 缺失值填补邻居数 |
| `--trans-log2` | `False` | 是否对转录组执行 `log2(x+1)` |
| `--max-lag` | `3` | 最大滞后阶数 |
| `--n-pcs` | `2` | 全局表达主成分数量 |
| `--candidate-top-corr` | `300` | 静态相关筛选 top-k |
| `--candidate-top-lag` | `200` | 滞后相关和盐响应筛选 top-k |
| `--candidate-top-mi` | `300` | 滞后互信息筛选 top-k |
| `--max-candidate-genes` | `300` | 每个代谢物最多候选基因数 |
| `--orthogonal-model` | `ridge` | 残差化使用的模型，目前只支持 Ridge |
| `--crossfit` | `leave-one-environment-out` | 交叉拟合策略，目前只支持该配置 |
| `--bootstrap` | `100` | bootstrap 次数 |
| `--min-stability` | `0.30` | 高置信边最小稳定性 |
| `--min-edge-score` | `0.60` | 高置信边最小综合分数 |
| `--known-salt-gene-file` | `None` | 已知盐响应基因列表，仅用于标注和验证 |
| `--random-state` | `42` | 随机种子 |

内部默认参数：

| 配置项 | 默认值 | 作用 |
|---|---:|---|
| `theta_ridge_lambda` | `1e-6` | 估计边效应时的岭惩罚 |
| `reliability_weight_epsilon` | `1e-6` | 由重复方差转换权重时的稳定项 |

## 5. 数据读取与 AnnData 构建

`load_as_anndata()` 完成以下步骤：

1. 读取转录组和代谢组 CSV。
2. 删除行列名首尾空格。
3. 检查空表、重复基因/代谢物 ID、重复样本 ID。
4. 将矩阵转置为 `样本 x 特征`。
5. 取两组学共有样本。
6. 按分组表 `sample_id` 顺序排列样本。
7. 构建 `AnnData`：

```text
adata.X                     = transcriptome matrix, 样本 x 基因
adata.obsm["metabolomics"]  = metabolomics matrix, 样本 x 代谢物
adata.uns["metabolite_names"] = 代谢物名列表
adata.obs                  = 样本元信息
adata.var_names            = 基因名
```

8. 调用 `attach_sample_schema()` 解析样本名，并向 `adata.obs` 添加：

```text
sample_id, variety, treatment, time, replicate, environment
```

## 6. 预处理流程

`preprocess_adata()` 分别处理转录组和代谢组。

### 6.1 高缺失特征过滤

对每个特征计算缺失比例：

```text
missing_fraction(feature) = missing_sample_count / sample_count
```

保留：

```text
missing_fraction <= missing_feature_threshold
```

默认阈值为 `0.5`，即删除缺失比例超过 50% 的基因或代谢物。

### 6.2 log2(x+1) 转换

转录组：

- 默认不做 log 转换。
- 若传入 `--trans-log2`，则执行 `log2(x+1)`。

代谢组：

- 当前实现总是执行 `log2(x+1)`。

执行 log 前会检查有限值最小值，若存在 `<= -1` 的值，则报错。

### 6.3 KNN 缺失值填补

若存在缺失值，则使用 `KNNImputer` 按样本间相似性填补。

实际邻居数为：

```text
resolved_neighbors = min(knn_neighbors, sample_count - 1)
```

若填补后仍有缺失值，则终止运行。

### 6.4 常数特征过滤

对填补后的特征计算方差。删除方差为 0 的基因或代谢物。

### 6.5 Z-score 标准化

默认 `scale=True`：

- 转录组原始预处理矩阵保存到 `adata.layers["raw"]`。
- 转录组标准化后写回 `adata.X`。
- 代谢组标准化后写入 `adata.obsm["metabolomics_scaled"]`。

后续 LOENet 建模优先使用标准化后的代谢组：

```text
adata.obsm["metabolomics_scaled"]
```

若不存在该矩阵，才回退到 `adata.obsm["metabolomics"]`。

## 7. 重复样本聚合与可靠性权重

`run_loenet()` 首先将预处理后的样本矩阵转为：

```text
gene_df  : 样本 x 基因
metab_df : 样本 x 代谢物
```

然后调用 `aggregate_replicates_with_variance()`，按以下键分组：

```text
environment, variety, treatment, time
```

对同一环境同一时间点的重复样本计算：

```text
gene_mean(environment, time, gene)
metab_mean(environment, time, metabolite)
gene_var(environment, time, gene)
metab_var(environment, time, metabolite)
```

返回矩阵都使用 MultiIndex：

```text
(environment, time)
```

### 7.1 代谢物可靠性权重

对每个代谢物，用重复间方差构造权重：

```text
weight = 1 / (metab_var + eps)
```

其中 `eps = reliability_weight_epsilon`，默认 `1e-6`。

为避免极端权重影响模型，按代谢物列将权重裁剪到 5% 和 95% 分位数之间：

```text
weight = clip(weight, q05, q95)
```

最后将无穷和缺失权重替换为 `1.0`。

## 8. 代谢物变化量 DeltaY

`compute_delta_y()` 在每个环境内按时间排序，计算：

```text
DeltaY_m(e, t) = Y_m(e, t) - Y_m(e, t-1)
```

其中：

- `m`：代谢物。
- `e`：环境，如 `HS`。
- `t`：当前时间点。

每个环境的第一个时间点没有前序时间点，因此不会进入 `DeltaY`。

## 9. 全局表达主成分

`build_global_expression_pcs()` 基于 `gene_mean` 构建全局表达主成分：

1. 对聚合后的基因平均表达矩阵做标准化。
2. 执行 PCA。
3. 主成分数为：

```text
n_components = min(n_pcs, aggregated_timepoint_count, gene_count)
```

输出 `pc_df` 的索引仍为 `(environment, time)`，列名为：

```text
PC1, PC2, ...
```

这些主成分在后续模型中作为全局转录状态混杂变量。

## 10. 候选基因筛选

候选筛选函数为 `select_candidate_genes()`，对每个代谢物独立执行。

筛选证据包括四类：

```text
static_corr
lag_corr
lag_mi
salt_response
```

已知盐响应基因列表只用于标注候选结果中的 `KnownSaltGene`，当前实现不会强制把已知基因加入候选池，也不会改变边评分。

### 10.1 静态相关筛选

对所有聚合时间点，计算每个基因平均表达与目标代谢物平均丰度的绝对 Pearson 相关：

```text
StaticCorrScore_g = |corr(G_g(e,t), Y_m(e,t))|
```

按分数降序取前 `candidate_top_corr` 个基因。

若样本数不足、任一变量方差为 0 或相关计算失败，则分数置为 0。

### 10.2 滞后相关筛选

对每个 `lag = 1..max_lag`，构建：

```text
X_g = G_g(e, t-lag)
y   = DeltaY_m(e, t)
```

只保留 `G_g(e,t-lag)` 存在的样本。

每个 lag 下计算：

```text
LagCorrScore_g(lag) = |corr(G_g(e,t-lag), DeltaY_m(e,t))|
```

每个 lag 取前 `candidate_top_lag` 个基因加入候选集合。

最终记录每个基因跨 lag 的最大滞后相关：

```text
LagCorrScore_g = max_lag LagCorrScore_g(lag)
```

### 10.3 滞后互信息筛选

使用与滞后相关相同的 `X_lag` 和 `y_lag`，调用 `mutual_info_regression()` 估计每个基因与代谢物变化量之间的互信息：

```text
LagMIScore_g(lag) = MI(G_g(e,t-lag), DeltaY_m(e,t))
```

每个 lag 取前 `candidate_top_mi` 个基因加入候选集合。

最终记录每个基因跨 lag 的最大互信息：

```text
LagMIScore_g = max_lag LagMIScore_g(lag)
```

若互信息计算失败，则该 lag 下所有互信息分数置为 0。

### 10.4 盐响应差异筛选

该筛选比较盐处理与对照处理之间的差异响应，并分别在 `H` 和 `J` 两个品种中计算。

对每个品种：

```text
salt_env = variety + "S"
ctrl_env = variety + "C"
```

在盐处理和对照都存在的共同时间点上计算：

```text
X_g = G_g(salt_env, t) - G_g(ctrl_env, t)
y   = DeltaY_m(salt_env, t) - DeltaY_m(ctrl_env, t)
```

然后对所有可用块拼接后计算绝对相关：

```text
SaltResponseScore_g = |corr(X_g, y)|
```

取前 `candidate_top_lag` 个基因加入候选集合。

### 10.5 候选集合合并与裁剪

候选基因池为四类筛选结果的并集：

```text
candidates = static_corr U lag_corr U lag_mi U salt_response
```

每个候选基因记录：

```text
Gene
StaticCorrScore
LagCorrScore
LagMIScore
SaltResponseScore
In_StaticCorr
In_LagCorr
In_LagMI
In_SaltResponse
KnownSaltGene
ScreenSupportCount
```

其中：

```text
ScreenSupportCount =
  In_StaticCorr + In_LagCorr + In_LagMI + In_SaltResponse
```

若候选数超过 `max_candidate_genes`，按证据分数裁剪：

```text
EvidenceScore =
  10 * ScreenSupportCount
  + StaticCorrScore
  + LagCorrScore
  + LagMIScore
  + SaltResponseScore
```

取 `EvidenceScore` 最高的前 `max_candidate_genes` 个基因。

## 11. 滞后设计矩阵

对每个代谢物及其候选基因列表，`_lagged_design_for_candidates()` 为每个 lag 构建样本表和基因矩阵。

每一行对应一个环境和目标时间点：

```text
environment
variety
treatment
time
lag
metabolite
y_delta
y_lag1
weight
```

同时构建：

```text
X_lag[row, gene] = gene_mean(environment, time-lag, gene)
```

对目标时间点 `t`，要求以下键都存在：

```text
gene_mean(environment, t-lag)
metab_mean(environment, t-1)
metab_delta(environment, t)
```

如果某 lag 下样本表为空，或环境数少于 2，或样本行数少于 6，则跳过该 lag。

## 12. 混杂变量矩阵

`build_confounder_matrix()` 为每个 lag 的样本表构建混杂变量矩阵 `C`：

```text
C = [
  variety_H,
  treatment_S,
  time,
  time2,
  y_lag1,
  PC1,
  PC2,
  ...
]
```

字段含义：

- `variety_H`：品种是否为 `H`。
- `treatment_S`：处理是否为盐处理 `S`。
- `time`：当前目标时间点。
- `time2`：时间平方项。
- `y_lag1`：目标代谢物上一时间点丰度。
- `PC1..PCK`：对应 `(environment, time)` 的全局表达主成分。

若某一行找不到对应主成分，PC 值填 0。

## 13. 正交化残差建模

核心函数为 `residualize_matrix_crossfit()`。它同时对一个代谢物响应和多个候选基因表达做残差化。

原始模型目标是估计：

```text
y = theta_g * x_g + f(C) + error
```

其中：

- `y`：`DeltaY_m(e,t)`。
- `x_g`：`G_g(e,t-lag)`。
- `C`：混杂变量。
- `theta_g`：基因对代谢物变化量的正交化效应。

为了减少混杂影响，先用 Ridge 模型预测：

```text
E[y | C]
E[x_g | C]
```

然后计算残差：

```text
y_tilde   = y   - E[y | C]
x_tilde_g = x_g - E[x_g | C]
```

再在残差空间估计 `theta_g`。

### 13.1 Leave-one-environment-out cross-fitting

默认交叉拟合策略为 leave-one-environment-out：

```text
for each environment e:
    train on rows where environment != e
    predict rows where environment == e
```

每折训练条件：

- 训练样本数至少为 3。
- 测试样本数大于 0。

若有效环境折数少于 2，则回退到 KFold：

```text
n_splits = min(4, max(2, row_count // 3))
```

当前配置校验只允许 `crossfit = leave-one-environment-out`，但代码内部保留了 KFold 回退逻辑以处理极小样本情况。

### 13.2 Ridge 残差化模型

残差化使用 `RidgeCV`：

```text
alphas = logspace(-4, 4, 17)
fit_intercept = True
```

若传入权重，则训练时使用代谢物可靠性权重 `sample_weight`。

如果训练样本数小于 3，或训练目标方差为 0，则直接用训练均值作为预测值。

## 14. 边效应估计

残差化后，对每个候选基因估计全局效应：

```text
theta_g =
  sum_i w_i * x_tilde_ig * y_tilde_i
  /
  (sum_i w_i * x_tilde_ig^2 + lambda)
```

其中：

- `w_i`：代谢物可靠性权重。
- `lambda`：`theta_ridge_lambda`，默认 `1e-6`。

代码同时估计四个环境内的效应：

```text
Theta_HS, Theta_HC, Theta_JS, Theta_JC
```

环境内效应使用同一批 cross-fit 残差，只是在估计 `theta` 时按环境子集计算。

每条 lag 边记录：

```text
Gene
Metabolite
Direction
BestLag
Theta
Sign
Theta_HS
Theta_HC
Theta_JS
Theta_JC
```

其中：

```text
Direction = "Gene(t-lag) -> Metabolite(t)"
Sign = positive if Theta >= 0 else negative
```

## 15. 环境分型与环境分数

`assign_env_type()` 根据四个环境下的效应强度计算三类环境模式分数：

```text
common_stable
salt_specific
tolerant_specific
```

输入为：

```text
theta_env = {
  "HS": Theta_HS,
  "HC": Theta_HC,
  "JS": Theta_JS,
  "JC": Theta_JC
}
```

### 15.1 common_stable

衡量四个环境下效应是否稳定：

```text
arr = [Theta_HS, Theta_HC, Theta_JS, Theta_JC]
mean_abs = abs(mean(arr))
common = exp(-var(arr) / (mean_abs + eps))
```

方差越小，分数越高。

### 15.2 salt_specific

衡量盐处理环境下效应是否强于对照，且两个盐处理环境之间是否一致：

```text
salt_num = abs(Theta_HS) + abs(Theta_JS)
salt_den = abs(Theta_HC) + abs(Theta_JC) + eps
salt_amplification = salt_num / salt_den
salt_invariance = exp(-abs(Theta_HS - Theta_JS) / (salt_num + eps))
salt_specific =
  salt_amplification / (1 + salt_amplification) * salt_invariance
```

### 15.3 tolerant_specific

衡量 `HS` 相对 `JS` 和 `HC` 是否更强：

```text
tolerant_ratio =
  abs(Theta_HS) / (abs(Theta_JS) + abs(Theta_HC) + eps)

tolerant_specific =
  tolerant_ratio / (1 + tolerant_ratio)
```

### 15.4 环境类型选择

三个分数均裁剪到 `[0, 1]`，选择最高分作为：

```text
EnvType
EnvScore
```

## 16. 原始 lag 分数、稳定性与滞后置信度

### 16.1 原始 lag 分数

对每个 lag 和候选基因计算：

```text
RawScore_g(lag) = abs(Theta_g(lag)) * EnvScore_g(lag)
```

该分数用于后续 lag 竞争、稳定性评估和滞后置信度计算。

### 16.2 Bootstrap 稳定性

`_bootstrap_stability_matrix()` 对每个代谢物内所有候选基因同时计算稳定性。

每次 bootstrap：

1. 对每个 lag，按环境分层有放回抽样。
2. 对抽样后的 `X_lag` 和 `y_delta` 计算所有候选基因的绝对相关。
3. 对每个基因，找到相关分数最高的 lag。
4. 对该 lag 的胜出次数加 1。

最终：

```text
Stability_g(lag) =
  count(lag is best for gene g) / bootstrap
```

若 `bootstrap <= 0`，则不重采样，直接用原始数据下各 lag 的绝对相关胜出情况生成 0/1 稳定性。

当前稳定性反映“某个 lag 在 bootstrap 中成为该基因最佳 lag 的频率”，不是边效应 `theta` 自身显著性的 p 值。

### 16.3 滞后置信度

对每个候选基因，在所有有效 lag 的原始分数上归一化：

```text
LagConfidence_g(lag) =
  RawScore_g(lag) / (sum_lag RawScore_g(lag) + 1e-8)
```

该值衡量当前 lag 在该基因所有可行 lag 中的相对贡献。

## 17. 综合边评分

每个代谢物内，先计算候选边效应绝对值的归一化：

```text
NormTheta =
  abs(Theta) / max_abs_theta_for_this_metabolite
```

若最大绝对效应为 0，则 `NormTheta = 0`。

综合边分数：

```text
EdgeScore =
  0.40 * NormTheta
  + 0.25 * Stability
  + 0.20 * EnvScore
  + 0.15 * LagConfidence
```

然后裁剪到 `[0, 1]`。

四个组成部分含义：

| 组成 | 权重 | 含义 |
|---|---:|---|
| `NormTheta` | `0.40` | 正交化效应大小 |
| `Stability` | `0.25` | bootstrap 下 lag 选择稳定性 |
| `EnvScore` | `0.20` | 环境模式清晰程度 |
| `LagConfidence` | `0.15` | 当前 lag 相对其他 lag 的优势 |

## 18. 最佳边选择与高置信网络

对同一个代谢物和同一个候选基因，可能存在多个 lag。代码按以下规则只保留一条最佳边：

```text
sort by Gene ascending, EdgeScore descending, BestLag ascending
drop duplicates by Gene, keep first
```

因此：

- 优先保留 `EdgeScore` 最高的 lag。
- 若分数相同，保留较小 lag。

所有代谢物的最佳候选边合并为：

```text
T03_LOENet_All_Candidate_Edges.csv
```

高置信网络过滤条件：

```text
Stability >= min_stability
and
EdgeScore >= min_edge_score
```

默认：

```text
Stability >= 0.30
EdgeScore >= 0.60
```

过滤后得到：

```text
T02_LOENet_Causal_Network.csv
```

## 19. 输出文件

输出目录由 `--output-dir` 指定，默认 `results`。

### 19.1 `T01_LOENet_Metabolite_Summary.csv`

每个代谢物的汇总：

| 字段 | 含义 |
|---|---|
| `Metabolite` | 代谢物 ID |
| `CandidateGenes` | 候选基因数量 |
| `CandidateEdges` | 候选边数量 |
| `CausalEdges` | 高置信边数量 |
| `TopGene` | 该代谢物下 `EdgeScore` 最高的基因 |
| `TopEdgeScore` | 最高边分数 |

### 19.2 `T02_LOENet_Causal_Network.csv`

高置信候选因果网络。字段来自候选边表，但只保留满足阈值的边。

### 19.3 `T03_LOENet_All_Candidate_Edges.csv`

所有候选边，每个代谢物-基因只保留最佳 lag。

主要字段：

| 字段 | 含义 |
|---|---|
| `Gene` | 基因 ID |
| `Metabolite` | 代谢物 ID |
| `Direction` | 滞后方向描述 |
| `BestLag` | 最佳滞后阶数 |
| `Theta` | 全局正交化边效应 |
| `Sign` | 效应方向 |
| `EnvType` | 环境分型 |
| `EnvScore` | 环境分型分数 |
| `Theta_HS` | `HS` 环境内效应 |
| `Theta_HC` | `HC` 环境内效应 |
| `Theta_JS` | `JS` 环境内效应 |
| `Theta_JC` | `JC` 环境内效应 |
| `Stability` | bootstrap 稳定性 |
| `LagConfidence` | 滞后置信度 |
| `ScreenSupportCount` | 候选筛选支持方法数 |
| `KnownSaltGene` | 是否命中已知盐响应基因列表 |
| `StaticCorrScore` | 静态相关分数 |
| `LagCorrScore` | 滞后相关分数 |
| `LagMIScore` | 滞后互信息分数 |
| `SaltResponseScore` | 盐响应差异分数 |
| `NormTheta` | 代谢物内归一化效应大小 |
| `EdgeScore` | 综合边分数 |

### 19.4 `T04_LOENet_Gene_Summary.csv`

每个基因的汇总：

| 字段 | 含义 |
|---|---|
| `Gene` | 基因 ID |
| `CandidateMetaboliteCount` | 进入候选边的代谢物数量 |
| `CausalMetaboliteCount` | 进入高置信网络的代谢物数量 |
| `KnownSaltGene` | 是否为已知盐响应基因 |
| `BestEdgeScore` | 该基因所有候选边中的最高分 |

### 19.5 `T05_LOENet_EnvType_Summary.csv`

按环境类型汇总：

| 字段 | 含义 |
|---|---|
| `EnvType` | 环境类型 |
| `CandidateEdges` | 候选边数量 |
| `CausalEdges` | 高置信边数量 |
| `MeanEdgeScore` | 平均边分数 |

### 19.6 `T06_LOENet_KnownGene_Validation.csv`

如果提供了已知盐响应基因文件，则统计已知基因在候选和高置信网络中的覆盖情况：

| 字段 | 含义 |
|---|---|
| `KnownGeneCount` | 已知基因总数 |
| `KnownGenesInCandidates` | 出现在候选边中的已知基因数 |
| `KnownGenesInCausalNetwork` | 出现在高置信网络中的已知基因数 |
| `CandidateHitRate` | 候选命中率 |
| `CausalHitRate` | 高置信命中率 |

若未提供已知基因文件，命中率为缺失值。

### 19.7 `analysis_metadata.json`

保存配置和运行摘要，包括：

```text
config
summary
  n_samples
  n_genes
  n_metabolites
  preprocess_summary
  algorithm
  n_aggregated_timepoints
  n_candidate_edges
  n_causal_edges
  known_salt_gene_count
  known_salt_genes_used_for_candidate_pool
  known_salt_genes_used_for_scoring
  replicate_variance_retained
  gene_variance_shape
  metabolite_variance_shape
```

### 19.8 `OmicsPrism_Final_State.h5ad`

`run.py` 在分析结束后保存最终 `AnnData` 状态，包含预处理后的转录组、代谢组、样本元信息和摘要信息。

## 20. 当前实现的关键假设

1. 样本名是主要实验设计来源，必须能解析出 `H/J`、`S/C`、时间和重复。
2. 每个环境内时间点具有自然顺序，`DeltaY(t)` 只在同一环境内计算。
3. 基因表达影响后续代谢物变化，因此使用 `Gene(t-lag)` 对齐 `DeltaMetabolite(t)`。
4. 品种、处理、时间、代谢物上一时刻状态和全局表达主成分可作为主要混杂变量进入残差化。
5. 不同环境下效应模式有生物学意义，可分为稳定型、盐特异型和耐盐相关型。
6. 生物重复方差越小，代谢物变化量观测越可靠，因此权重越大。
7. 高置信边由效应大小、lag 稳定性、环境模式和滞后优势共同决定。

## 21. 当前实现的边界与注意事项

1. `known_salt_gene_file` 不参与候选扩增和边评分，只用于标记和结果验证。
2. `crossfit` 参数目前只允许 `leave-one-environment-out`。
3. `orthogonal_model` 目前只允许 `ridge`。
4. 代谢组总是执行 `log2(x+1)`；转录组只有传入 `--trans-log2` 才执行。
5. 分组表的 `group1/group2` 当前不参与样本元信息解析，只校验存在并用于样本顺序。
6. 若某个代谢物在候选筛选后无候选基因，或所有 lag 都无法构建足够样本，则该代谢物不会产生候选边。
7. 高置信网络阈值是经验阈值，建议结合输出分布、已知基因验证和下游实验需求调整。
8. `Stability` 是最佳 lag 的重采样胜出频率，不是传统统计显著性。
9. `EdgeScore` 是模型内综合评分，不是概率。

## 22. 推荐运行命令

示例：

```bash
python run.py \
  --gene-csv trans_vst.csv \
  --metab-csv ym_metab.csv \
  --group-csv group.csv \
  --output-dir results_loenet \
  --max-lag 3 \
  --n-pcs 2 \
  --bootstrap 100 \
  --known-salt-gene-file known_genes.csv
```

如果转录组尚未做过合适的 log 转换，可加入：

```bash
--trans-log2
```

## 23. 简化伪代码

```text
Input:
  gene_csv, metab_csv, group_csv, config

Load:
  read gene/metabolite tables
  align shared samples by group table order
  parse sample names into variety/treatment/time/replicate/environment
  build AnnData

Preprocess:
  filter high-missing genes/metabolites
  optional log2p1 transcriptome
  forced log2p1 metabolomics
  KNN impute missing values
  remove constant features
  z-score transcriptome and metabolomics

Aggregate:
  for each environment and time:
    average biological replicates
    compute replicate variances
    compute metabolite reliability weights

Temporal target:
  for each environment:
    DeltaY(t) = Metabolite(t) - Metabolite(t-1)

Global confounders:
  compute expression PCs from aggregated gene means

For each metabolite m:
  candidates = union(
    top static correlation genes,
    top lagged correlation genes,
    top lagged MI genes,
    top salt-response genes
  )
  limit candidates by evidence score

  for lag in 1..max_lag:
    build X = Gene(t-lag), y = DeltaY_m(t)
    skip lag if insufficient samples
    C = variety + treatment + time + time^2 + y_lag1 + expression PCs
    residualize y and X by cross-fitted Ridge on C
    estimate theta for each gene globally and by environment
    assign EnvType and EnvScore
    store lag-specific edge rows

  bootstrap by environment to estimate lag Stability
  compute LagConfidence
  compute EdgeScore
  keep best lag per gene
  append to all candidate edges

Filter:
  causal_network =
    all_edges where Stability >= min_stability
              and EdgeScore >= min_edge_score

Export:
  metabolite summary
  causal network
  all candidate edges
  gene summary
  environment summary
  known gene validation
  metadata
  final h5ad
```
