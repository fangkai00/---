<div align="center">

# 🔬 TransPath-Multimodal

**病理图像 × 基因表达 — 多模态融合分析框架**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-GPLv3-green.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Status](https://img.shields.io/badge/Status-Research-orange.svg)]()

基于 cTransPath 预训练模型，探索 H&E 病理图像特征与 Wnt 信号通路基因表达的可解释关联。

</div>

---

## 📖 项目简介

在小鼠结直肠癌模型的纵向实验中，同时采集了两类数据：

- **H&E 染色病理图像**：约 16 个时间点（day0~30），每个时间点若干张不同放大倍数的切片图像
- **qPCR 基因表达数据**：同一批时间点上，11 个 Wnt 信号通路相关基因（LEF1, WNT2, DVL1, LRP6, JUN, WISP1, NLK, FZD1, CTNNB, LRP5, MYC）的定量表达

本项目的目标是：探索病理图像特征能否与基因表达建立**可解释的关联**，以及在**极小样本、高维特征**的场景下，如何设计一套不会"自欺欺人"的评估流程。

> ⚠️ **项目定位**：本项目是方法论探索性质的工程实践，重点是流程的严谨性和方法论的诚实性，而非产出一个可用于临床预测的模型。

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🖼️ **MPP 归一化** | 自动检测物理分辨率（元数据/比例尺/OCR），统一跨样本特征尺度 |
| 🧠 **cTransPath 特征** | 病理预训练 Swin Transformer 提取 768 维 patch 特征 |
| 📊 **两级池化** | patch → 图像 → 时间点，两级均值聚合 |
| 📅 **Walk-Forward 验证** | 时序合理的划分策略，严格防止数据泄漏 |
| 🏆 **13+ 模型对比** | 线性/树/核/概率/神经网络，多模型横向评估 |
| 💎 **SHAP 可解释性** | 跨模型特征重要性分析，量化图像与基因的相对贡献 |

---

## 🏗️ 技术流程 Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         TransPath Pipeline                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  📊 原始数据                                                            │
│  ┌──────────────────┐    ┌──────────────────┐                          │
│  │  H&E 病理图像     │    │  qPCR 基因表达    │                          │
│  └────────┬─────────┘    └────────┬─────────┘                          │
│           │                       │                                     │
│           ▼                       │                                     │
│  🔧 图像预处理                    │                                     │
│  ┌─────────────────────────────────────────┐                           │
│  │  MPP归一化 → Patch切分 → 背景过滤        │                           │
│  └────────┬────────────────────────────────┘                           │
│           │                                                             │
│           ▼                                                             │
│  🧠 特征提取                                                            │
│  ┌─────────────────────────────────────────┐                           │
│  │  cTransPath (Swin-Tiny) → 768维/patch   │                           │
│  └────────┬────────────────────────────────┘                           │
│           │                                                             │
│           ▼                                                             │
│  📈 两级聚合                                                            │
│  ┌─────────────────────────────────────────┐                           │
│  │  patch均值 → 图像特征 → 时间点特征      │                           │
│  └────────┬────────────────────────────────┘                           │
│           │                       │                                     │
│           ▼                       ▼                                     │
│  🔗 多模态融合                                                          │
│  ┌─────────────────────────────────────────┐                           │
│  │  PCA降维 + 特征拼接 + 全局标准化         │                           │
│  └────────┬────────────────────────────────┘                           │
│           │                                                             │
│           ▼                                                             │
│  🚀 模型训练                                                            │
│  ┌─────────────────────────────────────────┐                           │
│  │  Walk-Forward划分 → 13+模型对比         │                           │
│  └────────┬────────────────────────────────┘                           │
│           │                                                             │
│           ▼                                                             │
│  📊 评估与可解释性                                                      │
│  ┌─────────────────────────────────────────┐                           │
│  │  CCC/Pearson/趋势准确率 + SHAP分析      │                           │
│  └─────────────────────────────────────────┘                           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 目录结构

```
TransPath-github/
├── README.md                          # 项目说明文档（本文件）
├── requirements.txt                   # Python 依赖包
├── config.example.yaml                # 脱敏配置模板
├── .gitignore                         # Git 忽略规则
├── LICENSE                            # GNU GPL v3 许可证
│
├── src/                               # 核心源代码
│   ├── extract_rawdata_features_patch_v2.py  # 图像预处理 + 特征提取
│   ├── ctran.py                                # Swin Transformer backbone
│   └── multimodal_fusion.py                    # 多模态融合 + 模型训练评估
│
├── demo/
│   └── run_toy_demo.py                # 合成数据演示脚本（无需真实数据）
│
├── docs/
│   ├── methodology.md                 # 详细方法论说明
│   └── index.html                     # HTML 版项目文档页
│
└── [结果图片]                          # 示例结果图
    ├── best_model_prediction.png       # 最优模型预测曲线
    ├── out_of_time_prediction.png      # 全模型时间外预测对比
    └── shap_importance_overall.png     # SHAP 特征重要性排名
```

---

## 🧩 核心模块说明

| 模块文件 | 主要功能 | 关键技术 |
|----------|----------|----------|
| `src/extract_rawdata_features_patch_v2.py` | 图像特征提取 | MPP 归一化、比例尺检测、背景过滤、滑窗切 Patch、批量推理 |
| `src/ctran.py` | 模型骨干 | 自实现 Swin-Tiny、兼容 cTransPath 权重、timm 版本无关 |
| `src/multimodal_fusion.py` | 融合训练 | PCA 降维、Walk-Forward、13+ 模型、SHAP 可解释性 |
| `demo/run_toy_demo.py` | 演示验证 | 合成数据、完整流程、无需真实数据 |

---

## 📊 结果示例

### 最优模型时间外预测（GradientBoosting, CCC=0.948）

![Best Model Prediction](./best_model_prediction.png)

### 全模型时间外预测对比

![Out-of-Time Prediction](./out_of_time_prediction.png)

### SHAP 特征重要性分析

![SHAP Importance](./shap_importance_overall.png)

---

## 🔧 环境配置

### 要求

- Python ≥ 3.9
- PyTorch ≥ 1.9
- CUDA（推荐，用于 GPU 加速推理）

### 安装步骤

```bash
# 1. 创建 conda 环境
conda create -n colon python=3.9 -y
conda activate colon

# 2. 安装依赖
pip install -r requirements.txt

# 3. （可选）获取 cTransPath 预训练权重
# 从 https://github.com/Xiyue-Wang/TransPath 获取 ctranspath.pth
# 放入 pretrained_model/ 目录
```

---

## 🚀 快速开始

### 方式一：合成数据演示（推荐先跑通）

无需真实数据，验证代码可运行：

```bash
python demo/run_toy_demo.py
```

### 方式二：使用真实数据

**Step 1** — 配置文件：

```bash
# 复制配置模板
cp config.example.yaml config.yaml

# 编辑 config.yaml，填入本地路径
# - weight_path: 预训练权重路径
# - rawdata_dir: 原始图像目录
# - output_dir: 输出目录
```

**Step 2** — 图像特征提取：

```bash
# 完整特征提取流程
python src/extract_rawdata_features_patch_v2.py

# 仅可视化校验 MPP 归一化效果
python src/extract_rawdata_features_patch_v2.py --visualize --n_samples 8
```

**Step 3** — 多模态融合与模型训练：

```bash
python src/multimodal_fusion.py
```

### 输出结果

运行完成后，结果保存在 `results_regression_v4/` 目录：

| 文件 | 说明 |
|------|------|
| `all_model_metrics.csv` | 全部模型全部指标 |
| `model_ranking.csv` | 综合排名 |
| `out_of_time_prediction.png` | 时间外预测曲线（全部模型） |
| `best_model_prediction.png` | 最优模型预测 |
| `metrics_heatmap.png` | 指标热力图 |
| `residuals_all_models.png` | 全模型残差图 |
| `trend_vs_ccc.png` | 趋势准确率 vs CCC |
| `shap_importance_overall.png` | 跨模型 SHAP 重要性 |
| `final_report.txt` | 最终汇总报告 |

---

## 📐 评估指标体系

| 指标 | 全称 | 说明 |
|------|------|------|
| **CCC** | Lin's Concordance Correlation Coefficient | 一致性相关系数，同时衡量相关性和偏差 |
| **MAE** | Mean Absolute Error | 平均绝对误差 |
| **RMSE** | Root Mean Square Error | 均方根误差 |
| **R²** | Coefficient of Determination | 决定系数 |
| **Pearson r** | Pearson Correlation Coefficient | 皮尔逊相关系数 |
| **Spearman ρ** | Spearman Rank Correlation | 斯皮尔曼秩相关系数 |
| **趋势准确率** | Directional Accuracy | 预测差分符号与真实差分符号一致的比例 |
| **MAPE** | Mean Absolute Percentage Error | 平均绝对百分比误差 |
| **MBD** | Mean Bias Deviation | 平均偏差（正值=高估，负值=低估） |

---

## ⚠️ 已知局限

<details>
<summary>点击展开所有局限</summary>

### 1. 极小样本
仅 16 个时间点，训练集通常不足 16 个样本，属于 n≪p 的高维小样本问题。任何"高精度"的结论都需要谨慎看待。

### 2. 跨物种迁移未验证
cTransPath 是在人类病理数据上预训练的，应用于小鼠组织存在 domain shift 风险。本项目未做严格的迁移有效性验证。

### 3. 验证集规模有限
Walk-Forward 划分下验证集有时仅包含单个时间点（day20），早停等依赖验证集的策略统计意义有限。

### 4. 特征融合方式简单
目前使用 PCA 降维后拼接的早期融合，未探索更复杂的联合降维（如 JIVE）或后期融合方案。

### 5. 两级均值池化未加权
图像间、patch 间聚合均为等权平均，未按有效 patch 数量加权，也未使用 attention pooling 等可学习聚合方式。

</details>

---

## 📚 详细文档

- 🔬 **[方法论说明](docs/methodology.md)** — 完整技术细节、公式推导、设计决策
- 🌐 **[HTML 文档页](docs/index.html)** — 项目主页（可视化浏览）

---

## 🙏 致谢

- 图像特征提取基于 **[cTransPath](https://github.com/Xiyue-Wang/TransPath)**（Wang et al., *Medical Image Analysis*, 2022）预训练模型
- 本仓库未包含其预训练权重文件，如需复现请自行从原仓库获取

---

## 📄 许可证

本项目基于 [GNU GPL v3](LICENSE) 许可证开源。

本项目仅供学术研究使用，请勿用于商业或临床用途。