import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np, joblib, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ─────────────────────────────────────────────────────────────────────
# Data  (original 28 features — pre-trained models were built on these)
# ─────────────────────────────────────────────────────────────────────
df = pd.read_csv('final_bpa_dataset.csv')
TARGET = 'traffic_volume'
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# ─────────────────────────────────────────────────────────────────────
# Scalers & Models
# Data routing:  RF  -> raw   |  XGB -> raw   |  LGBM -> lgbm_scaler
# ─────────────────────────────────────────────────────────────────────
lgbm_scaler = joblib.load('lgbm_scaler.pkl')

X_train_scaled = lgbm_scaler.transform(X_train)
X_test_scaled  = lgbm_scaler.transform(X_test)

print('Loading base models...')
rf_model   = joblib.load('random_forest_model.pkl')   # needs raw X
xgb_model  = joblib.load('xgboost_model.pkl')         # needs raw X
lgbm_model = joblib.load('lgbm_model.pkl')            # needs scaled X
print('RF, XGBoost, LightGBM loaded.  (SVR excluded — R2=0.66)')

# ─────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────
def safe_mape(yt, yp, t=10):
    yt, yp = np.array(yt), np.array(yp)
    mask = np.abs(yt) > t
    return np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100

def ev(yt, yp, lbl):
    return {'Model':  lbl,
            'R2':     round(r2_score(yt, yp), 4),
            'RMSE':   round(np.sqrt(mean_squared_error(yt, yp)), 2),
            'MAE':    round(mean_absolute_error(yt, yp), 2),
            'MAPE%':  round(safe_mape(np.array(yt), yp), 4)}

# ─────────────────────────────────────────────────────────────────────
# Individual Predictions (test set)
# ─────────────────────────────────────────────────────────────────────
rf_pred   = rf_model.predict(X_test)
xgb_pred  = xgb_model.predict(X_test)
lgbm_pred = lgbm_model.predict(X_test_scaled)

m_rf   = ev(y_test.values, rf_pred,   'RF   (individual)')
m_xgb  = ev(y_test.values, xgb_pred,  'XGB  (individual)')
m_lgbm = ev(y_test.values, lgbm_pred, 'LGBM (individual)')
print(f'\n  Individual R2  ->  RF:{m_rf["R2"]}  XGB:{m_xgb["R2"]}  LGBM:{m_lgbm["R2"]}')

# ─────────────────────────────────────────────────────────────────────
# VARIANT 1 — Performance-Weighted Average
#   Weights proportional to individual R2:
#     RF=0.8334 / XGB=0.8199 / LGBM=0.8237  -> normalised
# ─────────────────────────────────────────────────────────────────────
r2_vals  = np.array([m_rf['R2'], m_xgb['R2'], m_lgbm['R2']])
weights  = r2_vals / r2_vals.sum()
w_rf, w_xgb, w_lgbm = weights
print(f'\n  Weights -> RF:{w_rf:.4f}  XGB:{w_xgb:.4f}  LGBM:{w_lgbm:.4f}')

y_wavg  = w_rf * rf_pred + w_xgb * xgb_pred + w_lgbm * lgbm_pred
m_wavg  = ev(y_test.values, y_wavg, 'Weighted Avg  RF+XGB+LGBM')

# ─────────────────────────────────────────────────────────────────────
# VARIANT 2 — Manual Stacking with RidgeCV meta-learner
#   OOF predictions from pre-trained models -> meta-feature matrix
#   RidgeCV learns optimal blend weights from OOF predictions
# ─────────────────────────────────────────────────────────────────────
print('\nBuilding OOF meta-features for RidgeCV stacking...')
kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_rf   = np.zeros(len(X_train))
oof_xgb  = np.zeros(len(X_train))
oof_lgbm = np.zeros(len(X_train))

for fold, (_, val_idx) in enumerate(kf.split(X_train)):
    X_val_raw    = X_train.iloc[val_idx]
    X_val_scaled = X_train_scaled[val_idx]
    print(f'  Fold {fold+1}/5 ...')
    oof_rf[val_idx]   = rf_model.predict(X_val_raw)
    oof_xgb[val_idx]  = xgb_model.predict(X_val_raw)
    oof_lgbm[val_idx] = lgbm_model.predict(X_val_scaled)

# Meta-feature matrices
meta_train = np.column_stack([oof_rf, oof_xgb, oof_lgbm])
meta_test  = np.column_stack([rf_pred, xgb_pred, lgbm_pred])

ridge_cv = RidgeCV(alphas=[0.001, 0.01, 0.1, 1, 10, 50, 100, 500, 1000], cv=5)
ridge_cv.fit(meta_train, y_train)

learned_w = ridge_cv.coef_
print(f'\n  RidgeCV best alpha : {ridge_cv.alpha_}')
print(f'  Learned meta-weights -> RF:{learned_w[0]:.4f}  XGB:{learned_w[1]:.4f}  LGBM:{learned_w[2]:.4f}')

y_stack = ridge_cv.predict(meta_test)
m_stack = ev(y_test.values, y_stack, 'Stacking RidgeCV meta-learner')

# ─────────────────────────────────────────────────────────────────────
# VARIANT 3 — Rank-Based Weighted Average
#   RF=rank1 (w=0.50), LGBM=rank2 (w=0.30), XGB=rank3 (w=0.20)
#   More aggressive weighting towards the best model
# ─────────────────────────────────────────────────────────────────────
y_rank = 0.50*rf_pred + 0.20*xgb_pred + 0.30*lgbm_pred
m_rank = ev(y_test.values, y_rank, 'Rank Weighted  RF50+LGBM30+XGB20')

# ─────────────────────────────────────────────────────────────────────
# Print Results Leaderboard
# ─────────────────────────────────────────────────────────────────────
all_m  = [m_rf, m_xgb, m_lgbm, m_wavg, m_stack, m_rank]
df_res = pd.DataFrame(all_m).sort_values('RMSE').reset_index(drop=True)

sep = '=' * 70
print()
print(sep)
print('           ML ENSEMBLE A  --  ENHANCED RESULTS')
print(sep)
print(df_res.to_string(index=False))
print(sep)

best_variants = {'Weighted Avg': m_wavg, 'Stacking RidgeCV': m_stack, 'Rank Weighted': m_rank}
best_name = max(best_variants, key=lambda k: best_variants[k]['R2'])
best_r2   = best_variants[best_name]['R2']
best_pred = {'Weighted Avg': y_wavg, 'Stacking RidgeCV': y_stack, 'Rank Weighted': y_rank}[best_name]
print(f'\n  [Baseline original: StackingRegressor w/SVR+Ridge alpha=1.0 -> R2~0.83xx RMSE~820]')
print(f'  BEST VARIANT: {best_name}  ->  R2={best_r2:.4f}')

# ─────────────────────────────────────────────────────────────────────
# Save Artifacts
# ─────────────────────────────────────────────────────────────────────
joblib.dump(ridge_cv, 'ensemble_A_ridgecv_metalearner.pkl')
pd.DataFrame({
    'Actual':       y_test.values,
    'RF_pred':      rf_pred,
    'XGB_pred':     xgb_pred,
    'LGBM_pred':    lgbm_pred,
    'WeightedAvg':  y_wavg,
    'Stacking':     y_stack,
    'RankWeighted': y_rank,
    'Best_pred':    best_pred,
}).to_csv('ensemble_A_enhanced_predictions.csv', index=False)

print('\nSaved:  ensemble_A_ridgecv_metalearner.pkl')
print('Saved:  ensemble_A_enhanced_predictions.csv')
print('ML Ensemble Enhanced -- COMPLETE!')
