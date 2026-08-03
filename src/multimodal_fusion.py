# ============================================================
# exp2.py — 多模态时序回归：扩展模型集 + 综合评估 + SHAP 可解释性
# 基于 exp.py，新增：多种 ML 算法、CCC/R²/Pearson/Spearman/MAPE/MBD
# 等评估指标、趋势准确率综合排名、时间外预测曲线、SHAP 分析。
# ============================================================

# ================= 配置区 =================
import os
import sys
import warnings

# Windows 中文系统下 stdout 重定向默认用 GBK，无法编码 emoji，强制 UTF-8
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import chardet

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (
    Ridge, Lasso, ElasticNet, BayesianRidge, HuberRegressor
)
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, ExtraTreesRegressor
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

import torch
import torch.nn as nn
import torch.optim as optim

# XGBoost + SHAP
import xgboost as xgb
import shap

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# ================= 安全读取 CSV 的辅助函数 =================
def read_csv_with_encoding(file_path):
    """自动检测 CSV 文件编码并读取，避免 UnicodeDecodeError。"""
    with open(file_path, 'rb') as f:
        raw_data = f.read(10000)
        result = chardet.detect(raw_data)
        detected_encoding = result['encoding']
        print(f"🔍 检测到编码: {detected_encoding} (置信度: {result['confidence']:.2f})")

    encodings_to_try = [detected_encoding, 'gbk', 'utf-8-sig', 'latin1', 'cp936']
    for enc in encodings_to_try:
        if enc is None:
            continue
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"✅ 成功使用编码 '{enc}' 读取！")
            return df
        except (UnicodeDecodeError, TypeError):
            continue
    raise ValueError(f"无法用任何常见编码读取文件: {file_path}")

# ================= 配置 =================
FILE_PATH_IMG = './treat_data/image_features_per_day_v2.csv'
FILE_PATH_PCR = './treat_data/PCR数据.csv'

PCR_FEATURE_COLS = ['LEF1', 'wnt2', 'DVL1', 'LRP6', 'JUN', 'WISP1',
                    'NLK', 'FZD1', 'CTNNB', 'LRP5']
TARGET_COL = 'MYC'

# v2 兼容：per_image CSV 可能包含 native_mpp / scale_factor / resized_image_size /
# filename / valid_patches 等元数据列，需排除以免误当作特征
PATH_EXCLUDE_COLS = ['day', 'day_num', 'image_count',
                     'filename', 'valid_patches',
                     'native_mpp', 'scale_factor', 'resized_image_size']
RANDOM_STATE = 42
PCA_VARIANCE_RATIO = 0.95
OUTPUT_DIR = './results_regression_v4'
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# ================= 评估指标函数 =================
def lins_ccc(y_true, y_pred):
    """Lin's Concordance Correlation Coefficient (CCC)."""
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
    """趋势准确率：预测差分符号与真实差分符号一致的比例。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return np.nan
    dy_true = np.diff(y_true)
    dy_pred = np.diff(y_pred)
    return np.mean(np.sign(dy_true) == np.sign(dy_pred))

def mape_score(y_true, y_pred):
    """Mean Absolute Percentage Error (避开零值)。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-8
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def mbd_score(y_true, y_pred):
    """Mean Bias Deviation: 正值=高估, 负值=低估。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(y_pred - y_true)

def evaluate_all(y_true, y_pred):
    """返回包含全部指标的字典。"""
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
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'CCC': ccc,
        'Pearson_r': pearson_r,
        'Spearman_r': spearman_r,
        'MAPE(%)': mape_score(y_true, y_pred),
        'MBD': mbd_score(y_true, y_pred),
        'Directional_Acc': directional_accuracy(y_true, y_pred),
    }

# ================= 数据加载与对齐 =================
print("="*70)
print("🔍 [1/6] 加载多模态数据")
print("="*70)
df_img = read_csv_with_encoding(FILE_PATH_IMG)
df_img = df_img.sort_values('day_num').reset_index(drop=True)

df_pcr_raw = read_csv_with_encoding(FILE_PATH_PCR)
df_pcr_raw.columns = df_pcr_raw.columns.str.strip().str.replace(' ', '_', regex=False)
assert len(df_pcr_raw) == 16, f"PCR数据应有16行，实际{len(df_pcr_raw)}行"

known_days = np.arange(0, 32, 2)
df_pcr = df_pcr_raw.copy()
df_pcr['day_num'] = known_days

df = pd.merge(df_img, df_pcr, on='day_num', how='inner')
assert len(df) == 16, "合并后时间点数量异常！"
print(f"✅ 合并 {len(df)} 个时间点 | 图像特征维度: "
      f"{df_img.shape[1] - len(PATH_EXCLUDE_COLS)} | PCR基因: {len(PCR_FEATURE_COLS)}")

# ================= 特征构建 =================
print("\n" + "="*70)
print("🧬 [2/6] 特征工程 (PCA + 多模态融合)")
print("="*70)
img_feat_cols = [c for c in df_img.columns if c not in PATH_EXCLUDE_COLS]
X_img_raw = df[img_feat_cols].values
X_pcr = df[PCR_FEATURE_COLS].values
y = df[TARGET_COL].values
days = df['day_num'].values

# ================= Walk-Forward 划分 =================
print("\n" + "="*70)
print("📅 [3/6] Walk-Forward 划分")
print("="*70)
train_idx = np.where(days <= 18)[0]
val_idx = np.where(days == 20)[0]
test_idx = np.where(days >= 22)[0]

# ---- 严格在训练集上 fit PCA / Scaler（避免数据泄漏）----
pca = PCA(n_components=PCA_VARIANCE_RATIO, random_state=RANDOM_STATE)
X_img_pca_train = pca.fit_transform(X_img_raw[train_idx])
X_img_pca_val   = pca.transform(X_img_raw[val_idx])
X_img_pca_test  = pca.transform(X_img_raw[test_idx])
print(f"📊 PCA: {X_img_raw.shape[1]} → {X_img_pca_train.shape[1]} 维 (保留95%方差, 仅在训练集fit)")

# PCR 标准化也仅在训练集 fit
scaler_pcr = StandardScaler()
X_pcr_scaled_train = scaler_pcr.fit_transform(X_pcr[train_idx])
X_pcr_scaled_val   = scaler_pcr.transform(X_pcr[val_idx])
X_pcr_scaled_test  = scaler_pcr.transform(X_pcr[test_idx])

# 多模态（不含时间）—— 用于 TemporalMLP 的特征输入
X_multi_train = np.concatenate([X_img_pca_train, X_pcr_scaled_train], axis=1)
X_multi_val   = np.concatenate([X_img_pca_val,   X_pcr_scaled_val],   axis=1)
X_multi_test  = np.concatenate([X_img_pca_test,  X_pcr_scaled_test],  axis=1)

# 拼接时间并整体标准化（含 day_num，解决 GPR/MLP 因时间尺度支配而失效的问题）
def concat_with_time(X_multi_part, days_arr):
    return np.concatenate([X_multi_part, days_arr.reshape(-1, 1)], axis=1)

X_train_raw = concat_with_time(X_multi_train, days[train_idx])
X_val_raw   = concat_with_time(X_multi_val,   days[val_idx])
X_test_raw  = concat_with_time(X_multi_test,  days[test_idx])

final_scaler = StandardScaler()
X_train = final_scaler.fit_transform(X_train_raw)
X_val   = final_scaler.transform(X_val_raw)
X_test  = final_scaler.transform(X_test_raw)

y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
days_train, days_val, days_test = days[train_idx], days[val_idx], days[test_idx]

img_pca_dim = X_img_pca_train.shape[1]
feature_names = (
    [f"img_pca_{i}" for i in range(img_pca_dim)] +
    PCR_FEATURE_COLS +
    ['day_num']
)
print(f"🧾 最终特征维度: {X_train.shape[1]} (图像PCA={img_pca_dim}, PCR={len(PCR_FEATURE_COLS)}, 时间=1, 全部已标准化)")

print(f"   训练集: {len(train_idx)} 点 (day {days[train_idx].min()}–{days[train_idx].max()})")
print(f"   验证集: {len(val_idx)} 点 (day {days[val_idx][0]})")
print(f"   测试集: {len(test_idx)} 点 (day {days[test_idx].min()}–{days[test_idx].max()})")

# ================= 模型集合 =================
print("\n" + "="*70)
print("🚀 [4/6] 训练多种机器学习模型")
print("="*70)

results = {}          # name -> metrics dict + 'pred' + 'model' (可能)
model_objects = {}    # name -> 训练好的模型对象 (用于 SHAP)

def fit_record(name, model, X_tr, y_tr, X_te, return_std=False):
    """统一训练+评估入口。"""
    print(f"\n🚀 训练 {name} ...")
    model.fit(X_tr, y_tr)
    if return_std:
        y_pred, y_std = model.predict(X_te, return_std=True)
    else:
        y_pred = model.predict(X_te)
        y_std = None
    metrics = evaluate_all(y_test, y_pred)
    print(f"   {name} | MAE={metrics['MAE']:.4f} | RMSE={metrics['RMSE']:.4f} | "
          f"R²={metrics['R2']:.4f} | CCC={metrics['CCC']:.4f} | "
          f"趋势={metrics['Directional_Acc']:.2%}")
    return model, y_pred, y_std, metrics

# --- 1. Ridge ---
m, p, _, met = fit_record('Ridge',
    Ridge(alpha=1.0, random_state=RANDOM_STATE), X_train, y_train, X_test)
results['Ridge'] = {**met, 'pred': p, 'std': None}
model_objects['Ridge'] = m

# --- 2. Lasso ---
m, p, _, met = fit_record('Lasso',
    Lasso(alpha=0.01, max_iter=10000, random_state=RANDOM_STATE), X_train, y_train, X_test)
results['Lasso'] = {**met, 'pred': p, 'std': None}
model_objects['Lasso'] = m

# --- 3. ElasticNet ---
m, p, _, met = fit_record('ElasticNet',
    ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=RANDOM_STATE),
    X_train, y_train, X_test)
results['ElasticNet'] = {**met, 'pred': p, 'std': None}
model_objects['ElasticNet'] = m

# --- 4. BayesianRidge ---
m, p, _, met = fit_record('BayesianRidge',
    BayesianRidge(), X_train, y_train, X_test)
results['BayesianRidge'] = {**met, 'pred': p, 'std': None}
model_objects['BayesianRidge'] = m

# --- 5. HuberRegressor ---
m, p, _, met = fit_record('Huber',
    HuberRegressor(max_iter=1000), X_train, y_train, X_test)
results['Huber'] = {**met, 'pred': p, 'std': None}
model_objects['Huber'] = m

# --- 6. KNN ---
m, p, _, met = fit_record('KNN',
    KNeighborsRegressor(n_neighbors=3, weights='distance'), X_train, y_train, X_test)
results['KNN'] = {**met, 'pred': p, 'std': None}
model_objects['KNN'] = m

# --- 7. SVR ---
m, p, _, met = fit_record('SVR',
    SVR(kernel='rbf', C=1.0, epsilon=0.05), X_train, y_train, X_test)
results['SVR'] = {**met, 'pred': p, 'std': None}
model_objects['SVR'] = m

# --- 8. RandomForest ---
m, p, _, met = fit_record('RandomForest',
    RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=2,
                          random_state=RANDOM_STATE), X_train, y_train, X_test)
results['RandomForest'] = {**met, 'pred': p, 'std': None}
model_objects['RandomForest'] = m

# --- 9. ExtraTrees ---
m, p, _, met = fit_record('ExtraTrees',
    ExtraTreesRegressor(n_estimators=300, max_depth=4, min_samples_leaf=2,
                        random_state=RANDOM_STATE), X_train, y_train, X_test)
results['ExtraTrees'] = {**met, 'pred': p, 'std': None}
model_objects['ExtraTrees'] = m

# --- 10. GradientBoosting ---
m, p, _, met = fit_record('GradientBoosting',
    GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                              subsample=0.8, random_state=RANDOM_STATE),
    X_train, y_train, X_test)
results['GradientBoosting'] = {**met, 'pred': p, 'std': None}
model_objects['GradientBoosting'] = m

# --- 11. AdaBoost ---
m, p, _, met = fit_record('AdaBoost',
    AdaBoostRegressor(n_estimators=100, learning_rate=0.05, random_state=RANDOM_STATE),
    X_train, y_train, X_test)
results['AdaBoost'] = {**met, 'pred': p, 'std': None}
model_objects['AdaBoost'] = m

# --- 12. XGBoost ---
m, p, _, met = fit_record('XGBoost',
    xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                     reg_alpha=0.1, random_state=RANDOM_STATE),
    X_train, y_train, X_test)
results['XGBoost'] = {**met, 'pred': p, 'std': None}
model_objects['XGBoost'] = m

# --- 13. Gaussian Process Regression ---
print(f"\n🚀 训练 GPR ...")
kernel = ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(noise_level=0.1)
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10,
                               random_state=RANDOM_STATE)
gpr.fit(X_train, y_train)
y_pred_gpr, y_std_gpr = gpr.predict(X_test, return_std=True)
met = evaluate_all(y_test, y_pred_gpr)
print(f"   GPR | MAE={met['MAE']:.4f} | RMSE={met['RMSE']:.4f} | "
      f"CCC={met['CCC']:.4f} | 趋势={met['Directional_Acc']:.2%}")
results['GPR'] = {**met, 'pred': y_pred_gpr, 'std': y_std_gpr}
model_objects['GPR'] = gpr

# --- 14. MLP (sklearn) ---
m, p, _, met = fit_record('MLP',
    MLPRegressor(hidden_layer_sizes=(32, 16), activation='relu', solver='adam',
                 alpha=0.01, max_iter=2000, random_state=RANDOM_STATE,
                 early_stopping=True, validation_fraction=0.2),
    X_train, y_train, X_test)
results['MLP'] = {**met, 'pred': p, 'std': None}
model_objects['MLP'] = m

# --- 15. TemporalMLP (PyTorch, 时间嵌入 + 验证集早停) ---
print(f"\n🚀 训练 TemporalMLP (PyTorch, 含早停) ...")
X_train_temp = X_multi_train
X_val_temp   = X_multi_val
X_test_temp  = X_multi_test
time_train = days[train_idx] / 30.0
time_val   = days[val_idx]   / 30.0
time_test  = days[test_idx]  / 30.0

class TemporalMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.time_emb = nn.Linear(1, 16)
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU()
        )
        self.head = nn.Linear(hidden_dim // 2 + 16, 1)

    def forward(self, x, t):
        t_emb = self.time_emb(t.unsqueeze(1))
        x_feat = self.feature_net(x)
        return self.head(torch.cat([x_feat, t_emb], dim=1)).squeeze()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_tmlp = TemporalMLP(X_train_temp.shape[1]).to(device)
optimizer = optim.Adam(model_tmlp.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.SmoothL1Loss()

X_train_t = torch.tensor(X_train_temp, dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
time_train_t = torch.tensor(time_train, dtype=torch.float32).to(device)
X_val_t = torch.tensor(X_val_temp, dtype=torch.float32).to(device)
y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
time_val_t = torch.tensor(time_val, dtype=torch.float32).to(device)

# 验证集早停：小样本下防止死记硬背训练集
best_val_loss = float('inf')
patience, trigger = 50, 0
best_state_dict = None

for epoch in range(500):
    model_tmlp.train()
    optimizer.zero_grad()
    pred = model_tmlp(X_train_t, time_train_t)
    loss = criterion(pred, y_train_t)
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"   Epoch {epoch}, Train Loss: {loss.item():.4f}")

    # 验证集监控 + 早停
    model_tmlp.eval()
    with torch.no_grad():
        val_pred = model_tmlp(X_val_t, time_val_t)
        val_loss = criterion(val_pred, y_val_t)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        trigger = 0
        best_state_dict = {k: v.clone() for k, v in model_tmlp.state_dict().items()}
    else:
        trigger += 1
        if trigger >= patience:
            print(f"   ⏹ Early stopping at epoch {epoch}, Best Val Loss: {best_val_loss:.4f}")
            break

# 恢复验证集最优权重后再测试
if best_state_dict is not None:
    model_tmlp.load_state_dict(best_state_dict)

model_tmlp.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test_temp, dtype=torch.float32).to(device)
    time_test_t = torch.tensor(time_test, dtype=torch.float32).to(device)
    y_pred_tmlp = model_tmlp(X_test_t, time_test_t).cpu().numpy()
met = evaluate_all(y_test, y_pred_tmlp)
print(f"   TemporalMLP | MAE={met['MAE']:.4f} | RMSE={met['RMSE']:.4f} | "
      f"CCC={met['CCC']:.4f} | 趋势={met['Directional_Acc']:.2%}")
results['TemporalMLP'] = {**met, 'pred': y_pred_tmlp, 'std': None}
# TemporalMLP 输入接口与 SHAP 不兼容（双输入），不参与 SHAP 解释

# ================= 综合排名 =================
print("\n" + "="*70)
print("🏆 [5/6] 综合评估与模型对比")
print("="*70)

metric_cols = ['MAE', 'RMSE', 'R2', 'CCC', 'Pearson_r', 'Spearman_r',
               'MAPE(%)', 'MBD', 'Directional_Acc']
metrics_df = pd.DataFrame({name: {k: v for k, v in res.items() if k in metric_cols}
                           for name, res in results.items()}).T
metrics_df = metrics_df[metric_cols]
print("\n📊 全部模型指标对比:")
print(metrics_df.round(4).to_string())
metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'all_model_metrics.csv'))

# 综合得分：对每个指标做排名，再求加权平均
# 越小越好的指标: MAE, RMSE, MAPE, |MBD|
# 越大越好的指标: R2, CCC, Pearson_r, Spearman_r, Directional_Acc
smaller_better = ['MAE', 'RMSE', 'MAPE(%)']
larger_better = ['R2', 'CCC', 'Pearson_r', 'Spearman_r', 'Directional_Acc']

rank_df = metrics_df.copy()
for col in smaller_better:
    rank_df[col + '_rank'] = metrics_df[col].rank(method='min', ascending=True)
for col in larger_better:
    rank_df[col + '_rank'] = metrics_df[col].rank(method='min', ascending=False)
# MBD: 取绝对值后排名 (越小越好)
rank_df['MBD_rank'] = metrics_df['MBD'].abs().rank(method='min', ascending=True)

rank_cols = [c for c in rank_df.columns if c.endswith('_rank')]
# 权重：CCC + 趋势 + R² 给更高权重（医学预测最关注一致性与趋势）
weights = {
    'MAE_rank': 1.0, 'RMSE_rank': 1.0, 'R2_rank': 1.5, 'CCC_rank': 2.0,
    'Pearson_r_rank': 1.0, 'Spearman_r_rank': 1.0, 'MAPE(%)_rank': 0.5,
    'MBD_rank': 0.5, 'Directional_Acc_rank': 2.0
}
total_weight = sum(weights.values())
rank_df['Composite_Score'] = rank_df[rank_cols].apply(
    lambda row: sum(row[c] * weights[c] for c in rank_cols) / total_weight, axis=1
)
rank_df = rank_df.sort_values('Composite_Score')
print("\n🏅 综合排名 (1=最佳, 加权: CCC×2, 趋势×2, R²×1.5):")
print(rank_df[rank_cols + ['Composite_Score']].round(3).to_string())
rank_df.to_csv(os.path.join(OUTPUT_DIR, 'model_ranking.csv'))

best_model_name = rank_df.index[0]
print(f"\n🥇 最优模型 (综合): {best_model_name}")

# GPR 置信区间覆盖率
if 'GPR' in results:
    gpr_res = results['GPR']
    covered = (
        (y_test >= gpr_res['pred'] - 1.96 * gpr_res['std']) &
        (y_test <= gpr_res['pred'] + 1.96 * gpr_res['std'])
    )
    coverage = np.mean(covered)
    print(f"🎯 GPR 95% 置信区间覆盖率: {coverage:.2%}")
    with open(os.path.join(OUTPUT_DIR, 'gpr_coverage.txt'), 'w') as f:
        f.write(f"GPR 95% Coverage: {coverage:.4f}\n")

# ================= 可视化 =================
print("\n" + "="*70)
print("📈 [6/6] 可视化与 SHAP 可解释性")
print("="*70)

# ---- 1. 时间外预测曲线 ----
plt.figure(figsize=(14, 7))
plt.plot(days, y, 'ko-', label='Ground Truth (MYC)', linewidth=2.5, markersize=9, zorder=10)
# 训练/验证/测试背景
plt.axvspan(0, 18, alpha=0.08, color='blue', label='Train (day0–18)')
plt.axvspan(20, 20, alpha=0.15, color='orange', label='Val (day20)')
plt.axvspan(22, 30, alpha=0.08, color='red', label='Test (day22–30)')

cmap = plt.get_cmap('tab20')
for i, (name, res) in enumerate(results.items()):
    plt.plot(days_test, res['pred'], '--', marker='o', markersize=5,
             color=cmap(i % 20), alpha=0.85,
             label=f"{name} (MAE={res['MAE']:.3f}, CCC={res['CCC']:.3f})")

# GPR 不确定性带
if 'GPR' in results:
    gpr_res = results['GPR']
    plt.fill_between(days_test,
                     gpr_res['pred'] - 1.96 * gpr_res['std'],
                     gpr_res['pred'] + 1.96 * gpr_res['std'],
                     color='green', alpha=0.12, label='GPR 95% CI')

plt.xlabel('Day', fontsize=12)
plt.ylabel('MYC Expression (Relative)', fontsize=12)
plt.title('Out-of-Time Prediction: MYC Expression (day22–day30)', fontsize=14)
plt.legend(loc='best', fontsize=8, ncol=2)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'out_of_time_prediction.png'), dpi=300, bbox_inches='tight')
plt.close()

# ---- 2. 最优模型单独突出 ----
plt.figure(figsize=(12, 6))
plt.plot(days, y, 'ko-', label='Ground Truth', linewidth=2.5, markersize=9)
best_pred = results[best_model_name]['pred']
plt.plot(days_test, best_pred, 'r*--', markersize=15, linewidth=2,
         label=f'Best: {best_model_name} (MAE={results[best_model_name]["MAE"]:.3f}, '
               f'CCC={results[best_model_name]["CCC"]:.3f})')
if results[best_model_name].get('std') is not None:
    std = results[best_model_name]['std']
    plt.fill_between(days_test, best_pred - 1.96 * std, best_pred + 1.96 * std,
                     color='red', alpha=0.15, label='95% CI')
plt.axvline(20, color='gray', linestyle=':', alpha=0.6, label='Train/Test boundary')
plt.xlabel('Day'); plt.ylabel('MYC Expression')
plt.title(f'Best Model Out-of-Time Prediction: {best_model_name}')
plt.legend(); plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'best_model_prediction.png'), dpi=300, bbox_inches='tight')
plt.close()

# ---- 3. 指标热力图 ----
plt.figure(figsize=(12, 8))
# 归一化以便热力图可比 (按列 min-max)
norm_metrics = metrics_df.copy()
for col in norm_metrics.columns:
    s = norm_metrics[col]
    rng = s.max() - s.min()
    if rng > 0:
        # 越大越好的指标: 反向，让"好"显示为高值
        if col in larger_better:
            norm_metrics[col] = (s - s.min()) / rng
        else:
            norm_metrics[col] = (s.max() - s) / rng
    else:
        norm_metrics[col] = 1.0
sns.heatmap(norm_metrics.astype(float), annot=metrics_df.round(3).values,
            fmt='', cmap='RdYlGn', cbar_kws={'label': 'Normalized Score (higher=better)'},
            linewidths=0.5, linecolor='gray')
plt.title('Model Comparison Heatmap (annotated with raw values)')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'metrics_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()

# ---- 4. 残差分析 (子图) ----
n_models = len(results)
n_cols = 4
n_rows = int(np.ceil(n_models / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows), squeeze=False)
for i, (name, res) in enumerate(results.items()):
    ax = axes[i // n_cols][i % n_cols]
    residuals = y_test - res['pred']
    ax.scatter(days_test, residuals, s=80, alpha=0.85,
               c=f'C{i}', edgecolor='black')
    ax.axhline(0, color='red', linestyle='--', linewidth=1.2)
    ax.set_title(f'{name}\nMAE={res["MAE"]:.3f} | 趋势={res["Directional_Acc"]:.0%}',
                 fontsize=10)
    ax.set_xlabel('Day'); ax.set_ylabel('Residual')
    ax.grid(True, linestyle='--', alpha=0.4)
for j in range(i + 1, n_rows * n_cols):
    axes[j // n_cols][j % n_cols].axis('off')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'residuals_all_models.png'), dpi=250, bbox_inches='tight')
plt.close()

# ---- 5. 趋势准确率 vs CCC 散点图 ----
plt.figure(figsize=(10, 7))
for name, res in results.items():
    plt.scatter(res['Directional_Acc'], res['CCC'], s=140, alpha=0.8)
    plt.annotate(name, (res['Directional_Acc'], res['CCC']),
                 fontsize=9, xytext=(5, 5), textcoords='offset points')
plt.axhline(0.9, color='gray', linestyle=':', alpha=0.5)
plt.axvline(0.8, color='gray', linestyle=':', alpha=0.5)
plt.xlabel('Directional Accuracy (趋势准确率)'); plt.ylabel('CCC (Lin一致性)')
plt.title('Trend Accuracy vs CCC (右上=理想区域)')
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'trend_vs_ccc.png'), dpi=300, bbox_inches='tight')
plt.close()

# ================= SHAP 可解释性分析 =================
print("\n" + "="*70)
print("💎 SHAP 可解释性分析")
print("="*70)

# 选取最适合 SHAP 的几个模型：树模型 + 线性模型
# 树模型用 TreeExplainer；线性模型用 LinearExplainer 或 KernelExplainer
shap_models = ['XGBoost', 'RandomForest', 'GradientBoosting', 'ExtraTrees',
               'Ridge', 'BayesianRidge']
shap_models = [m for m in shap_models if m in model_objects]

# 用训练集作为背景分布（小样本，全用）
background = X_train
test_for_shap = X_test

all_shap_values = {}

for name in shap_models:
    print(f"\n🔮 计算 SHAP 值: {name}")
    try:
        model = model_objects[name]
        if name in ['XGBoost', 'RandomForest', 'GradientBoosting', 'ExtraTrees']:
            # TreeExplainer 对树模型高效精确
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(test_for_shap)
            # 某些 sklearn 树模型可能返回 list，统一为数组
            if isinstance(sv, list):
                sv = sv[0]
        else:
            # 线性模型用 LinearExplainer (需要 background)
            try:
                explainer = shap.LinearExplainer(model, background)
                sv = explainer.shap_values(test_for_shap)
            except Exception:
                # 回退到 KernelExplainer
                explainer = shap.KernelExplainer(model.predict, background)
                sv = explainer.shap_values(test_for_shap, nsamples=100)

        all_shap_values[name] = np.array(sv)
        print(f"   ✅ SHAP 值 shape: {np.array(sv).shape}")

        # 单模型 SHAP summary (beeswarm)
        plt.figure()
        shap.summary_plot(sv, test_for_shap, feature_names=feature_names,
                          show=False, max_display=15)
        plt.title(f'SHAP Summary - {name}')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'shap_summary_{name}.png'),
                    dpi=250, bbox_inches='tight')
        plt.close()

        # SHAP bar (特征重要性)
        plt.figure()
        shap.summary_plot(sv, test_for_shap, feature_names=feature_names,
                          plot_type='bar', show=False, max_display=15)
        plt.title(f'SHAP Feature Importance (Bar) - {name}')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'shap_bar_{name}.png'),
                    dpi=250, bbox_inches='tight')
        plt.close()

    except Exception as e:
        print(f"   ⚠️ {name} SHAP 失败: {e}")

# ---- 跨模型 SHAP 重要性汇总 ----
if all_shap_values:
    print("\n📋 跨模型 SHAP 重要性 (平均 |SHAP|):")
    importance_rows = []
    for name, sv in all_shap_values.items():
        mean_abs = np.abs(sv).mean(axis=0)
        for fname, val in zip(feature_names, mean_abs):
            importance_rows.append({'model': name, 'feature': fname, 'mean_abs_shap': val})
    shap_imp_df = pd.DataFrame(importance_rows)
    shap_imp_df.to_csv(os.path.join(OUTPUT_DIR, 'shap_importance_all_models.csv'), index=False)

    # 取所有模型平均，作为综合重要性
    overall = shap_imp_df.groupby('feature')['mean_abs_shap'].mean().sort_values(ascending=False)
    overall.to_csv(os.path.join(OUTPUT_DIR, 'shap_importance_overall.csv'), header=['mean_abs_shap'])

    plt.figure(figsize=(10, 8))
    overall_top = overall.head(20).iloc[::-1]
    colors = ['crimson' if 'pca' not in f else 'steelblue' for f in overall_top.index]
    plt.barh(overall_top.index, overall_top.values, color=colors)
    plt.xlabel('Mean |SHAP value| (averaged across models)')
    plt.title('Overall SHAP Feature Importance (Top 20)')
    plt.grid(True, axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'shap_importance_overall.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 按特征类别 (图像PCA / PCR基因 / 时间) 汇总
    def categorize(feat):
        if feat.startswith('img_pca'): return 'Image PCA'
        if feat in PCR_FEATURE_COLS: return 'PCR Gene'
        if feat == 'day_num': return 'Time'
        return 'Other'
    shap_imp_df['category'] = shap_imp_df['feature'].apply(categorize)
    cat_summary = shap_imp_df.groupby(['model', 'category'])['mean_abs_shap'].sum().unstack(fill_value=0)
    print("\n📦 各模态 SHAP 重要性占比:")
    print(cat_summary.round(4).to_string())
    cat_summary.to_csv(os.path.join(OUTPUT_DIR, 'shap_modality_summary.csv'))

    plt.figure(figsize=(10, 6))
    cat_summary.plot(kind='bar', stacked=True, ax=plt.gca(),
                     colormap='Set2', edgecolor='black')
    plt.title('SHAP Importance by Modality (per model)')
    plt.ylabel('Sum of |SHAP|'); plt.xlabel('Model')
    plt.legend(title='Modality', loc='best')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'shap_modality_stack.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 最优模型的 dependence plot (Top 3 特征)
    if best_model_name in all_shap_values:
        sv = all_shap_values[best_model_name]
        mean_abs = np.abs(sv).mean(axis=0)
        top_features = np.argsort(mean_abs)[::-1][:3]
        for rank, fi in enumerate(top_features):
            fname = feature_names[fi]
            plt.figure()
            shap.dependence_plot(fi, sv, test_for_shap,
                                 feature_names=feature_names,
                                 show=False)
            plt.title(f'SHAP Dependence - {best_model_name} | {fname}')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR,
                                     f'shap_dependence_{best_model_name}_{rank}_{fname}.png'),
                        dpi=250, bbox_inches='tight')
            plt.close()

# ================= 最终汇总报告 =================
print("\n" + "="*70)
print("📝 最终汇总报告")
print("="*70)
print(f"🥇 综合最优模型: {best_model_name}")
print(f"   MAE  = {results[best_model_name]['MAE']:.4f}")
print(f"   RMSE = {results[best_model_name]['RMSE']:.4f}")
print(f"   R²   = {results[best_model_name]['R2']:.4f}")
print(f"   CCC  = {results[best_model_name]['CCC']:.4f}")
print(f"   趋势准确率 = {results[best_model_name]['Directional_Acc']:.2%}")

# 写报告
report_path = os.path.join(OUTPUT_DIR, 'final_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("exp2.py — 多模态回归实验报告\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"[最优模型] {best_model_name}\n")
    for k in metric_cols:
        f.write(f"  {k}: {results[best_model_name][k]:.4f}\n")
    f.write("\n[完整排名]\n")
    f.write(rank_df[rank_cols + ['Composite_Score']].round(3).to_string())
    f.write("\n\n[输出目录] " + OUTPUT_DIR + "\n")
    f.write("  - all_model_metrics.csv       全部模型全部指标\n")
    f.write("  - model_ranking.csv           综合排名\n")
    f.write("  - out_of_time_prediction.png  时间外预测曲线 (全部模型)\n")
    f.write("  - best_model_prediction.png   最优模型预测\n")
    f.write("  - metrics_heatmap.png         指标热力图\n")
    f.write("  - residuals_all_models.png    全模型残差图\n")
    f.write("  - trend_vs_ccc.png            趋势 vs CCC\n")
    f.write("  - shap_summary_*.png          各模型 SHAP summary\n")
    f.write("  - shap_bar_*.png              各模型 SHAP 重要性\n")
    f.write("  - shap_importance_overall.png 跨模型综合重要性\n")
    f.write("  - shap_modality_stack.png     按模态汇总\n")
    f.write("  - shap_dependence_*.png       最优模型 Top3 依赖图\n")

print(f"\n📁 所有结果已保存至: {OUTPUT_DIR}")
print("✅ exp2.py 实验完成！")
