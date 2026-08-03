# 病理图像-基因表达多模态融合分析

> 一个方法论探索性质的项目：将H&E病理图像特征与qPCR基因表达数据融合，在极小样本（n=16个时间点）场景下评估多种回归模型的表现。**本项目的重点是工程流程的严谨性和方法论的诚实性，而非产出一个可用于实际预测的模型。**

## 项目背景

在小鼠结直肠癌模型的纵向实验中，同时采集了两类数据：

- **H&E染色病理图像**：约16个时间点（day0~30），每个时间点若干张不同放大倍数的切片图像
- **qPCR基因表达数据**：同一批时间点上，Wnt信号通路相关基因（LEF1, WNT2, DVL1, LRP6, JUN, WISP1, NLK, FZD1, CTNNB, LRP5, MYC）的定量表达

目标是探索：病理图像特征能否与基因表达建立可解释的关联，以及在极小样本、高维特征的场景下，如何设计一套不会"自欺欺人"的评估流程。

## Pipeline 总览

```
原始数据 (H&E图像 + qPCR表达)
        ↓
图像预处理 (mpp归一化 + patch切分)
        ↓
特征提取 (cTransPath, 768维/patch)
        ↓
特征聚合 (patch → 图像 → 时间点, 两级均值池化)
        ↓
多模态融合 (PCA降维 + 特征拼接)
        ↓
模型训练与验证 (13+模型对比, walk-forward划分)
        ↓
评估与可解释性 (CCC/Pearson/趋势准确率 + SHAP)
```

## 目录结构

```
.
├── README.md
├── requirements.txt          # 或 environment.yml
├── config.example.yaml       # 脱敏配置模板，实际使用时复制为 config.yaml 并填入本地路径
├── LICENSE
├── src/
│   ├── extract_rawdata_features_patch_v2.py   # 图像预处理 + 特征提取
│   ├── ctran.py                                # 自实现的 Swin Transformer backbone（解决 timm 版本兼容问题）
│   └── multimodal_fusion.py                    # 多模态融合 + 模型训练评估（原 exp2.py）
├── demo/
│   └── run_toy_demo.py        # 用随机合成数据跑通完整流程，验证代码可运行
└── docs/
    └── methodology.md          # 详细方法说明与已知局限
```

## 关键技术点

- **mpp归一化**：由于原始图像放大倍数不统一，先通过文件名解析/比例尺自动检测/OCR兜底获取物理分辨率，统一缩放到目标mpp后再切patch，保证跨样本特征可比
- **cTransPath特征提取**：使用病理预训练的Swin Transformer提取768维patch级特征；由于原版timm权重加载存在版本兼容问题，`ctran.py` 中自实现了兼容的Swin backbone
- **两级均值池化**：patch → 单图 → 时间点，两次逐维算术平均（非加权、非attention pooling，详见 `docs/methodology.md` 中的讨论）
- **Walk-Forward验证**：由于数据具有时间序列性质，采用按时间顺序的划分而非随机K折，避免用"未来"数据预测"过去"；PCA/标准化仅在训练集上fit，避免预处理阶段的信息泄漏
- **多模型横向对比 + SHAP可解释性**：对比13+种回归模型，使用CCC（一致性相关系数）、Pearson/Spearman、趋势准确率等多指标评估，并用SHAP拆解图像特征与基因特征的相对贡献

## 已知局限

这个项目在方法论上做了不少工作，但有几个受限于数据规模、需要主动说明的局限：

1. **极小样本**：仅16个时间点，训练集通常不足16个样本，属于n≪p的高维小样本问题，任何"高精度"的结论都需要谨慎看待
2. **跨物种迁移未验证**：cTransPath是在人类病理数据上预训练的，应用于小鼠组织存在domain shift风险，本项目未做严格的迁移有效性验证
3. **验证集规模有限**：walk-forward划分下验证集有时仅包含单个时间点，早停等依赖验证集的策略统计意义有限
4. **特征融合方式简单**：目前使用PCA降维后拼接的早期融合，未探索更复杂的联合降维（如JIVE）或后期融合方案
5. **两级均值池化未加权**：图像间、patch间聚合均为等权平均，未按有效patch数量加权，也未使用attention pooling等可学习聚合方式

## 环境依赖

```bash
conda create -n colon python=3.x
conda activate colon
pip install -r requirements.txt
```

## 快速开始（合成数据演示）

由于原始实验数据不便公开，仓库中未包含真实数据。可运行以下脚本，用随机生成的合成图像和qPCR数据跑通完整流程：

```bash
python demo/run_toy_demo.py
```

## 致谢

图像特征提取基于 [cTransPath](https://github.com/Xiyue-Wang/TransPath)（Wang et al.）预训练模型，未包含其预训练权重文件，如需复现请自行从原仓库获取。
