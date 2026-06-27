# OmicsPrism 方法流程

> 转录组-代谢组关联网络构建工具。核心策略：每个代谢物作为因变量，所有基因作为自变量，穷举式回归建模。

---

## 管线总览

```
CSV输入 → 预处理 → 重复平均 → 三法筛选 → 双模拟合+RRA → 边权重网络 → 导出
```

| 阶段 | 文件 | 核心操作 |
|---|---|---|
| A 加载 | `io.py:load_as_anndata` | 转置、交集样本、构建 AnnData |
| B 预处理 | `io.py:preprocess_adata` | 缺失过滤→log→KNN填补→去常数→Z-score |
| C 重复平均 | `core.py:_average_replicates_for_association` | 按 (品种,处理) 分组取均值 |
| D 筛选 | `selectors.py:screen_genes_three_way` | Pearson + Spearman + MI 三法取并集 |
| E 建模 | `selectors.py:run_association_models` | ElasticNet + XGBoost/SHAP → RRA 聚合 |
| F 网络 | `core.py:_build_network_tables` | 复合边权重 → Total / High-Confidence 网络 |
| G 导出 | `core.py:save_results` | T01-T03 汇总表 + metadata |

---

## 详细流程

### Stage A — 数据加载

- 输入：`gene_csv`（基因×样本）、`metab_csv`（代谢物×样本）、`group_csv`（`sample_id, group1, group2`）
- 两个矩阵**转置**为样本×特征，取**交集样本**，按 group 表顺序排列
- 输出 AnnData：`X` = 基因矩阵，`obsm['metabolomics']` = 代谢物矩阵

### Stage B — 预处理

| 步骤 | 转录组 | 代谢组 |
|---|---|---|
| 高缺失过滤 | 缺失率 > 50% 剔除 | 同 |
| log 变换 | 可选 `--trans-log2` | **强制** log₂(x+1) |
| KNN 填补 | k=5 | 同 |
| 常数过滤 | 方差=0 剔除 | 同 |
| Z-score | StandardScaler → `X` | StandardScaler → `obsm['metabolomics_scaled']` |

### Stage C — 重复样本平均

按 `(group1, group2)` 分组，group1为品种*处理，group2为时间点，组内样本逐行取均值。**此步骤压扁了生物重复。**

### Stage D — 三法筛选（每个代谢物独立执行）

| 方法 | 入选条件 | 上限 |
|---|---|---|
| **Pearson** | \|r\| > 0.3 **且** FDR < 0.05 | top-1000 |
| **Spearman** | \|ρ\| > 0.3 **且** FDR < 0.05 | top-1000 |
| **互信息 (MI)** | 按 MI 分数排序 | top 10%（≤1000） |

三种方法取**并集** → 候选基因集。每个基因标注 `ScreenSupportCount`（0–3）。

**优化**：`prepare_screening_correlation_cache` 预计算 Pearson r 和 Spearman ρ 的基因×代谢物全矩阵，避免逐代谢物重复标准化。

### Stage E — 双模拟合 + RRA 聚合（每个代谢物独立执行）

**ElasticNet**：
- `ElasticNetCV`，5 折 CV，L1 比率搜索 {0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99}
- 重要性 = |系数|，降序取 top-K（K ≈ min(50, max(10, 样本数×0.2))）

**XGBoost**：
- `XGBRegressor`（n=200, depth=6, lr=0.1, subsample=0.8, colsample=0.8）
- 重要性 = mean(|Tree SHAP value|)，同样取 top-K

**RRA (Robust Rank Aggregation)**：
- 将两个模型的排名归一化，用 Beta 分布 CDF 计算次序统计量
- RRA 分数 ∈ (0,1]，越小 = 两模型一致地排在高位

### Stage F — 边权重与网络

**复合边权重**：

```
EdgeWeight = 0.45×RRAWeight + 0.25×CorrScore + 0.20×ModelScore + 0.10×ScreenScore
```

| 分量 | 含义 |
|---|---|
| RRAWeight | RRA 排名的归一化位置 |
| CorrScore | max(\|Pearson r\|, \|Spearman ρ\|) |
| ModelScore | 被几个模型选中 (0/0.5/1) |
| ScreenScore | 被几种筛选方法选中 (0/⅓/⅔/1) |

**符号**：取 Pearson 和 Spearman 中绝对值大者的符号。

**两层网络**：
- **Total**：ElasticNet 或 XGBoost 选中
- **High-Confidence**：RRA rank ≤ TargetK **且**（双模型选中 **或** ≥2 筛选方法选中）

### Stage G — 输出

| 文件 | 内容 |
|---|---|
| `T01_Metabolite_Association_Summary.csv` | 每个代谢物的候选基因数、各筛选入选数、边数 |
| `T02_High_Confidence_Network.csv` | 高置信基因-代谢物边表 |
| `T03_Key_Gene_Summary.csv` | 每个基因关联的代谢物数、平均/最佳 RRA rank |
| `analysis_metadata.json` | 配置参数与运行统计 |

---

## 方法学特征

- **关联类型**：无向统计关联（相关 + 回归重要性），非因果
- **时序**：未利用——重复平均压扁了时间维度
- **混杂控制**：无——未显式建模品种/时间/处理
- **先验知识**：未使用——54 个已知盐响应基因不进入管线
- **方向性**：仅有正/负符号，无因果方向
- **多组学融合**：基因×代谢物的穷举扫描，非联合降维或潜变量模型
