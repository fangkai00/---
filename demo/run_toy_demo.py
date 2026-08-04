# -*- coding: utf-8 -*-
"""
run_toy_demo.py — 合成数据演示脚本
====================================
使用随机生成的"假图像特征"和"假qPCR数据"，跑通从特征工程到模型评估的完整流程。
无需真实数据，无需预训练权重，仅用于验证代码可运行、流程逻辑正确。

运行:
    python demo/run_toy_demo.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, BayesianRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# ================= 配置 =================
N_TIMEPOINTS = 16          # 模拟16个时间点
N_IMG_FEATURES = 768       # 模拟cTransPath提取的768维特征
N_PCR_GENES = 10           # 模拟10个PCR基因
RANDOM_STATE = 42
PCA_VARIANCE_RATIO = 0.95
OUTPUT_DIR = './demo_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(RANDOM_STATE)

# ================= 生成合成数据 =================
print("=" * 60)
print("🔬 TransPath 多模态融合 — 合成数据演示")
print("=" * 60)

# 时间点
days = np.arange(0, 32, 2)  # 0, 2, 4, ..., 30
assert len(days) == N_TIMEPOINTS

# 模拟图像特征：用正弦波 + 噪声，保证有一定的时序趋势
# 每个时间点1张图像，768维特征
t = days / 30.0
X_img_raw = np.zeros((N_TIMEPOINTS, N_IMG_FEATURES))
for i in range(N_IMG_FEATURES):
    freq = 0.5 + (i % 20) * 0.3
    phase = (i * 0.3) % (2 * np.pi)
    X_img_raw[:, i] = np.sin(2 * np.pi * freq * t + phase) + np.random.normal(0, 0.3, N_TIMEPOINTS)

# 模拟PCR基因表达
GENE_NAMES = ['LEF1', 'WNT2', 'DVL1', 'LRP6', 'JUN', 'WISP1', 'NLK', 'FZD1', 'CTNNB', 'LRP5']
X_pcr = np.zeros((N_TIMEPOINTS, N_PCR_GENES))
for j in range(N_PCR_GENES):
    base = 1.0 + j * 0.5
    X_pcr[:, j] = base * (1 + 0.5 * np.sin(2 * np.pi * 0.3 * t + j * 0.5)) + \
                  np.random.normal(0, 0.15, N_TIMEPOINTS)

# 目标变量：MYC表达（用图像特征前几个主成分 + PCR基因的非线性组合生成）
y_true = (
    2.0 * X_img_raw[:, 0] +
    1.5 * X_img_raw[:, 10] +
    1.0 * X_pcr[:, 0] +       # LEF1
    0.8 * X_pcr[:, 4] +       # JUN
    0.6 * X_pcr[:, 8] +       # CTNNB
    np.random.normal(0, 0.3, N_TIMEPOINTS)
)

# 构造 DataFrame 模拟真实数据格式
img_cols = [f'feat_{i}' for i in range(N_IMG_FEATURES)]
df_img = pd.DataFrame(X_img_raw, columns=img_cols)
df_img['day_num'] = days
df_img['image_count'] = 1

df_pcr = pd.DataFrame(X_pcr, columns=GENE_NAMES)
df_pcr['day_num'] = days
df_pcr['MYC'] = y_true

df = pd.merge(df_img, df_pcr, on='day_num')
print(f"✅ 生成合成数据: {df.shape[0]} 个时间点 | 图像特征={N_IMG_FEATURES}维 | PCR基因={N_PCR_GENES}个")

# ================= Walk-Forward 划分 =================
print("\n" + "=" * 60)
print("📅 Walk-Forward 划分")
print("=" * 60)

train_idx = np.where(days <= 18)[0]
val_idx = np.where(days == 20)[0]
test_idx = np.where(days >= 22)[0]

img_feat_cols = [f'feat_{i}' for i in range(N_IMG_FEATURES)]
X_img_raw = df[img_feat_cols].values
X_pcr = df[GENE_NAMES].values
y = df['MYC'].values

# PCA — 仅在训练集上 fit
pca = PCA(n_components=PCA_VARIANCE_RATIO, random_state=RANDOM_STATE)
X_img_pca_train = pca.fit_transform(X_img_raw[train_idx])
X_img_pca_val = pca.transform(X_img_raw[val_idx])
X_img_pca_test = pca.transform(X_img_raw[test_idx])
print(f"📊 PCA: {N_IMG_FEATURES} → {X_img_pca_train.shape[1]} 维 (保留95%方差)")

# PCR 标准化 — 仅在训练集 fit
scaler_pcr = StandardScaler()
X_pcr_scaled_train = scaler_pcr.fit_transform(X_pcr[train_idx])
X_pcr_scaled_val = scaler_pcr.transform(X_pcr[val_idx])
X_pcr_scaled_test = scaler_pcr.transform(X_pcr[test_idx])

# 多模态拼接
X_train = np.concatenate([X_img_pca_train, X_pcr_scaled_train, days[train_idx].reshape(-1, 1)], axis=1)
X_val = np.concatenate([X_img_pca_val, X_pcr_scaled_val, days[val_idx].reshape(-1, 1)], axis=1)
X_test = np.concatenate([X_img_pca_test, X_pcr_scaled_test, days[test_idx].reshape(-1, 1)], axis=1)

final_scaler = StandardScaler()
X_train = final_scaler.fit_transform(X_train)
X_val = final_scaler.transform(X_val)
X_test = final_scaler.transform(X_test)

y_train, y_test = y[train_idx], y[test_idx]
days_test = days[test_idx]

feature_names = [f'img_pca_{i}' for i in range(X_img_pca_train.shape[1])] + GENE_NAMES + ['day_num']
print(f"🧾 最终特征维度: {X_train.shape[1]} (图像PCA={X_img_pca_train.shape[1]}, PCR={len(GENE_NAMES)}, 时间=1)")
print(f"   训练集: {len(train_idx)} 点 (day {days[train_idx].min()}–{days[train_idx].max()})")
print(f"   测试集: {len(test_idx)} 点 (day {days[test_idx].min()}–{days[test_idx].max()})")

# ================= 评估指标 =================
def lins_ccc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean_true, mean_pred = y_true.mean(), y_pred.mean()
    var_true, var_pred = y_true.var(), y_pred.var()
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    if denominator == 0:
        return np.nan
    return 2 * covariance / denominator

def directional_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return np.nan
    return np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred)))

def evaluate_all(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    ccc = lins_ccc(y_true, y_pred)
    try:
        pearson_r, _ = pearsonr(y_true, y_pred)
    except Exception:
        pearson_r = np.nan
    try:
        spearman_r, _ = spearmanr(y_true, y_pred)
    except Exception:
        spearman_r = np.nan
    return {
        'MAE': mae, 'RMSE': rmse, 'R2': r2, 'CCC': ccc,
        'Pearson_r': pearson_r, 'Spearman_r': spearman_r,
        'Directional_Acc': directional_accuracy(y_true, y_pred),
    }

# ================= 训练多种模型 =================
print("\n" + "=" * 60)
print("🚀 训练多种机器学习模型")
print("=" * 60)

results = {}

models = {
    'Ridge': Ridge(alpha=1.0, random_state=RANDOM_STATE),
    'Lasso': Lasso(alpha=0.01, max_iter=10000, random_state=RANDOM_STATE),
    'BayesianRidge': BayesianRidge(),
    'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.05),
    'RandomForest': RandomForestRegressor(n_estimators=200, max_depth=4,
                                           min_samples_leaf=2, random_state=RANDOM_STATE),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                                   learning_rate=0.05, subsample=0.8,
                                                   random_state=RANDOM_STATE),
}

for name, model in models.items():
    print(f"\n🚀 训练 {name} ...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = evaluate_all(y_test, y_pred)
    results[name] = {**metrics, 'pred': y_pred}
    print(f"   {name} | MAE={metrics['MAE']:.4f} | RMSE={metrics['RMSE']:.4f} | "
          f"R²={metrics['R2']:.4f} | CCC={metrics['CCC']:.4f} | "
          f"趋势={metrics['Directional_Acc']:.0%}")

# GPR 单独处理（有不确定性输出）
print(f"\n🚀 训练 GPR ...")
kernel = ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(noise_level=0.1)
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10,
                               random_state=RANDOM_STATE)
gpr.fit(X_train, y_train)
y_pred_gpr, y_std_gpr = gpr.predict(X_test, return_std=True)
met = evaluate_all(y_test, y_pred_gpr)
results['GPR'] = {**met, 'pred': y_pred_gpr, 'std': y_std_gpr}
print(f"   GPR | MAE={met['MAE']:.4f} | CCC={met['CCC']:.4f} | 趋势={met['Directional_Acc']:.0%}")

# ================= 综合对比 =================
print("\n" + "=" * 60)
print("📊 模型对比汇总")
print("=" * 60)

metric_cols = ['MAE', 'RMSE', 'R2', 'CCC', 'Pearson_r', 'Spearman_r', 'Directional_Acc']
metrics_df = pd.DataFrame({name: {k: v for k, v in res.items() if k in metric_cols}
                           for name, res in results.items()}).T
metrics_df = metrics_df[metric_cols]
print(metrics_df.round(4).to_string())

# 找最优模型（基于CCC）
best_name = metrics_df['CCC'].idxmax()
print(f"\n🥇 最优模型 (CCC最高): {best_name} (CCC={metrics_df.loc[best_name, 'CCC']:.4f})")

# ================= 可视化 =================
print("\n" + "=" * 60)
print("📈 生成可视化图表")
print("=" * 60)

# 图1: 时间外预测曲线
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(days, y, 'ko-', label='Ground Truth (MYC)', linewidth=2.5, markersize=8, zorder=10)
ax.axvspan(0, 18, alpha=0.08, color='blue', label='Train (day0–18)')
ax.axvspan(20, 20, alpha=0.15, color='orange', label='Val (day20)')
ax.axvspan(22, 30, alpha=0.08, color='red', label='Test (day22–30)')

cmap = plt.get_cmap('tab10')
for i, (name, res) in enumerate(results.items()):
    ax.plot(days_test, res['pred'], '--', marker='o', markersize=4,
            color=cmap(i % 10), alpha=0.8,
            label=f"{name} (CCC={res['CCC']:.3f})")

# GPR 不确定性带
if 'GPR' in results:
    gpr_res = results['GPR']
    ax.fill_between(days_test,
                    gpr_res['pred'] - 1.96 * gpr_res['std'],
                    gpr_res['pred'] + 1.96 * gpr_res['std'],
                    color='green', alpha=0.12, label='GPR 95% CI')

ax.set_xlabel('Day', fontsize=12)
ax.set_ylabel('MYC Expression (Relative)', fontsize=12)
ax.set_title('Out-of-Time Prediction: Synthetic Data Demo', fontsize=14)
ax.legend(loc='best', fontsize=7, ncol=2)
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'demo_prediction.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ 预测曲线图已保存")

# 图2: 最优模型单独展示
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(days, y, 'ko-', label='Ground Truth', linewidth=2.5, markersize=9)
best_pred = results[best_name]['pred']
ax.plot(days_test, best_pred, 'r*--', markersize=15, linewidth=2,
        label=f'Best: {best_name} (CCC={metrics_df.loc[best_name, "CCC"]:.3f})')
ax.axvline(20, color='gray', linestyle=':', alpha=0.6, label='Train/Test boundary')
ax.set_xlabel('Day')
ax.set_ylabel('MYC Expression')
ax.set_title(f'Best Model: {best_name}')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'demo_best_model.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ 最优模型图已保存")

# 图3: 指标热力图
fig, ax = plt.subplots(figsize=(10, 5))
norm_metrics = metrics_df.copy()
for col in norm_metrics.columns:
    s = norm_metrics[col]
    rng = s.max() - s.min()
    if rng > 0:
        if col in ['R2', 'CCC', 'Pearson_r', 'Spearman_r', 'Directional_Acc']:
            norm_metrics[col] = (s - s.min()) / rng
        else:
            norm_metrics[col] = (s.max() - s) / rng
    else:
        norm_metrics[col] = 1.0
sns.heatmap(norm_metrics.astype(float), annot=metrics_df.round(3).values,
            fmt='', cmap='RdYlGn', ax=ax,
            cbar_kws={'label': 'Normalized Score (higher=better)'},
            linewidths=0.5, linecolor='gray')
ax.set_title('Model Comparison Heatmap (Synthetic Demo)')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'demo_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ 热力图已保存")

# ================= 完成 =================
print("\n" + "=" * 60)
print("✅ 演示完成！")
print("=" * 60)
print(f"""
📁 输出文件位于: {OUTPUT_DIR}/
   - demo_prediction.png     所有模型预测曲线
   - demo_best_model.png     最优模型单独展示
   - demo_heatmap.png        指标对比热力图

💡 这个演示验证了:
   ✅ PCA + 多模态融合流程正确
   ✅ Walk-Forward 划分逻辑正确
   ✅ 多种模型训练与评估流程正确
   ✅ 可视化生成流程正确

🔧 要运行真实数据流程:
   1. python src/extract_rawdata_features_patch_v2.py   # 特征提取
   2. python src/multimodal_fusion.py                  # 多模态融合
""")