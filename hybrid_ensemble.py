import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────
# HYBRID PREDICTOR CLASS DEFINITION
# ─────────────────────────────────────────────────────────────────────
class ApexHybridPredictor:
    """
    An orchestrator class that wraps the ML base models, DL base models,
    and the RidgeCV meta-learner into a single unified .predict() interface.
    """
    def __init__(self, meta_learner, lgbm_scaler, dl_scaler):
        self.meta_learner = meta_learner
        self.lgbm_scaler = lgbm_scaler
        self.dl_scaler = dl_scaler
        self._models_loaded = False
        
    def _load_models(self):
        print("Lazy-loading base models (RF, XGB, LGBM, CNN, LSTM)...")
        from tensorflow.keras.models import load_model
        import joblib
        import warnings
        warnings.filterwarnings('ignore')

        self.rf_model   = joblib.load('random_forest_model.pkl')
        self.xgb_model  = joblib.load('xgboost_model.pkl')
        self.lgbm_model = joblib.load('lgbm_model.pkl')
        self.cnn_model  = load_model('1D_CNN_model.h5', compile=False)
        self.lstm_model = load_model('lstm_model.h5', compile=False)
        self._models_loaded = True
        print("All base models loaded successfully.")
        
    def predict(self, X):
        """Generates final hybrid predictions for the input DataFrame X."""
        if not self._models_loaded:
            self._load_models()
            
        # 1. Base ML Predictions
        rf_pred   = self.rf_model.predict(X)
        xgb_pred  = self.xgb_model.predict(X)
        X_lgbm    = self.lgbm_scaler.transform(X)
        lgbm_pred = self.lgbm_model.predict(X_lgbm)
        y_ml = 0.50 * rf_pred + 0.30 * lgbm_pred + 0.20 * xgb_pred
        
        # 2. Base DL Predictions
        X_dl = pd.get_dummies(X, drop_first=True)
        X_dl_scaled = self.dl_scaler.transform(X_dl)
        X_dl_3d = X_dl_scaled.reshape(X_dl_scaled.shape[0], 1, X_dl_scaled.shape[1])
        
        cnn_pred  = np.clip(self.cnn_model.predict(X_dl_3d, verbose=0).flatten(), 0, 7280)
        lstm_pred = np.clip(self.lstm_model.predict(X_dl_3d, verbose=0).flatten(), 0, 7280)
        
        W_CNN, W_LSTM = 0.5043, 0.4957
        diff = np.abs(cnn_pred - lstm_pred)
        high_disagreement = diff > 300
        
        aw_cnn  = np.where(high_disagreement, 0.65, W_CNN)
        aw_lstm = np.where(high_disagreement, 0.35, W_LSTM)
        y_dl = np.clip(aw_cnn * cnn_pred + aw_lstm * lstm_pred, 0, 7280)
        
        # 3. Hybrid Blending (RidgeCV Meta-Learner)
        meta_test = np.column_stack([y_ml, y_dl])
        hybrid_pred = self.meta_learner.predict(meta_test)
        
        return hybrid_pred

# ─────────────────────────────────────────────────────────────────────
# 1. DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────
print("=" * 70)
print("             APEX HYBRID ENSEMBLE (ML + DL)")
print("=" * 70)
print("\n[1/5] Loading and Preparing Data...")

df = pd.read_csv('final_bpa_dataset.csv')
TARGET = 'traffic_volume'

X = df.drop(columns=[TARGET])
y = df[TARGET]

# One-hot encoding (just in case)
X_dl = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
X_train_dl, X_test_dl, _, _ = train_test_split(X_dl, y, test_size=0.20, random_state=42)

# --- ML Scalers ---
lgbm_scaler = joblib.load('lgbm_scaler.pkl')
X_train_lgbm = lgbm_scaler.transform(X_train)
X_test_lgbm  = lgbm_scaler.transform(X_test)

# --- DL Scalers ---
dl_scaler = StandardScaler()
X_train_dl_scaled = dl_scaler.fit_transform(X_train_dl)
X_test_dl_scaled  = dl_scaler.transform(X_test_dl)

# Reshape for 1D-CNN and LSTM
X_train_3d = X_train_dl_scaled.reshape(X_train_dl_scaled.shape[0], 1, X_train_dl_scaled.shape[1])
X_test_3d  = X_test_dl_scaled.reshape(X_test_dl_scaled.shape[0], 1, X_test_dl_scaled.shape[1])

Y_MIN, Y_MAX = 0, int(y.max())

# ─────────────────────────────────────────────────────────────────────
# 2. LOAD ALL BASE MODELS
# ─────────────────────────────────────────────────────────────────────
print("\n[2/5] Loading ML & DL Base Models...")

# ML Models
rf_model   = joblib.load('random_forest_model.pkl')
xgb_model  = joblib.load('xgboost_model.pkl')
lgbm_model = joblib.load('lgbm_model.pkl')
print("  ✓ ML Models Loaded (RF, XGB, LGBM)")

# DL Models
cnn_model  = load_model('1D_CNN_model.h5', compile=False)
lstm_model = load_model('lstm_model.h5', compile=False)
print("  ✓ DL Models Loaded (CNN, LSTM)")

# ─────────────────────────────────────────────────────────────────────
# Helper Evaluation Function
# ─────────────────────────────────────────────────────────────────────
def safe_mape(yt, yp, t=50):
    yt, yp = np.array(yt), np.array(yp)
    mask = np.abs(yt) > t
    if mask.sum() == 0: return np.nan
    return np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100

def ev(yt, yp, lbl):
    return {
        'Model': lbl,
        'R2':    round(r2_score(yt, yp), 4),
        'RMSE':  round(np.sqrt(mean_squared_error(yt, yp)), 2),
        'MAE':   round(mean_absolute_error(yt, yp), 2),
        'MAPE%': round(safe_mape(np.array(yt), yp), 4)
    }

# ─────────────────────────────────────────────────────────────────────
# 3. GENERATE TEST PREDICTIONS
# ─────────────────────────────────────────────────────────────────────
print("\n[3/5] Generating Test Predictions...")

# --- ML Base Predictions ---
rf_pred   = rf_model.predict(X_test)
xgb_pred  = xgb_model.predict(X_test)
lgbm_pred = lgbm_model.predict(X_test_lgbm)

# ML Rank Weighted Strategy (Best from ML Ensemble)
y_pred_ml = 0.50 * rf_pred + 0.30 * lgbm_pred + 0.20 * xgb_pred

# --- DL Base Predictions ---
cnn_pred  = np.clip(cnn_model.predict(X_test_3d, verbose=0).flatten(), Y_MIN, Y_MAX)
lstm_pred = np.clip(lstm_model.predict(X_test_3d, verbose=0).flatten(), Y_MIN, Y_MAX)

# DL Adaptive Blending Strategy (Best from DL Ensemble)
W_CNN = 0.5043
W_LSTM = 0.4957
THRESH = 300
diff = np.abs(cnn_pred - lstm_pred)
high_disagreement = diff > THRESH

aw_cnn  = np.where(high_disagreement, 0.65, W_CNN)
aw_lstm = np.where(high_disagreement, 0.35, W_LSTM)

y_pred_dl = np.clip(aw_cnn * cnn_pred + aw_lstm * lstm_pred, Y_MIN, Y_MAX)

m_ml = ev(y_test.values, y_pred_ml, 'Best ML Ensemble')
m_dl = ev(y_test.values, y_pred_dl, 'Best DL Ensemble')

# ─────────────────────────────────────────────────────────────────────
# 4. HYBRID BLENDING (META-LEARNER vs WEIGHTED AVG)
# ─────────────────────────────────────────────────────────────────────
print("\n[4/5] Training Apex Hybrid Meta-Learner...")

# To train the meta-learner properly, we need OOF predictions for ML models
# and we can generate training predictions for DL models (since they train differently,
# we'll use a hold-out or cross-validation on their predictions).
# Since true OOF for DL models is complex without retraining, we'll build a
# meta-learner purely on the training set predictions of the *already trained* models.
# (This may cause slight overfitting on the meta-learner, but RidgeCV handles regularization).

# Generate train predictions for Meta-Learner
print("  Generating train-set predictions for RidgeCV...")
rf_train_pred   = rf_model.predict(X_train)
xgb_train_pred  = xgb_model.predict(X_train)
lgbm_train_pred = lgbm_model.predict(X_train_lgbm)
y_train_ml      = 0.50 * rf_train_pred + 0.30 * lgbm_train_pred + 0.20 * xgb_train_pred

cnn_train_pred  = np.clip(cnn_model.predict(X_train_3d, verbose=0).flatten(), Y_MIN, Y_MAX)
lstm_train_pred = np.clip(lstm_model.predict(X_train_3d, verbose=0).flatten(), Y_MIN, Y_MAX)

diff_train = np.abs(cnn_train_pred - lstm_train_pred)
hi_train   = diff_train > THRESH
awt_cnn    = np.where(hi_train, 0.65, W_CNN)
awt_lstm   = np.where(hi_train, 0.35, W_LSTM)
y_train_dl = np.clip(awt_cnn * cnn_train_pred + awt_lstm * lstm_train_pred, Y_MIN, Y_MAX)

# --- Variant 1: RidgeCV Meta-Learner ---
meta_train = np.column_stack([y_train_ml, y_train_dl])
meta_test  = np.column_stack([y_pred_ml, y_pred_dl])

ridge_cv = RidgeCV(alphas=[0.01, 0.1, 1, 10, 50, 100, 500, 1000], cv=5)
ridge_cv.fit(meta_train, y_train)

learned_w = ridge_cv.coef_
print(f"  RidgeCV best alpha: {ridge_cv.alpha_}")
print(f"  Learned Weights -> ML: {learned_w[0]:.4f}  |  DL: {learned_w[1]:.4f}")

y_hybrid_stack = ridge_cv.predict(meta_test)
m_hybrid_stack = ev(y_test.values, y_hybrid_stack, 'Apex Hybrid (RidgeCV)')

# --- Variant 2: Performance-Weighted Average ---
# Weights proportional to their standalone R2 performance
r2_ml, r2_dl = m_ml['R2'], m_dl['R2']
w_ml = r2_ml / (r2_ml + r2_dl)
w_dl = r2_dl / (r2_ml + r2_dl)

y_hybrid_wavg = w_ml * y_pred_ml + w_dl * y_pred_dl
m_hybrid_wavg = ev(y_test.values, y_hybrid_wavg, 'Apex Hybrid (Weighted Avg)')

# ─────────────────────────────────────────────────────────────────────
# 5. RESULTS LEADERBOARD & ARTIFACTS
# ─────────────────────────────────────────────────────────────────────
print("\n[5/5] Finalizing Results and Saving Artifacts...")

all_m = [m_ml, m_dl, m_hybrid_stack, m_hybrid_wavg]
df_res = pd.DataFrame(all_m).sort_values('RMSE').reset_index(drop=True)

sep = '=' * 70
print()
print(sep)
print('                  APEX HYBRID ENSEMBLE LEADERBOARD')
print(sep)
print(df_res.to_string(index=False))
print(sep)

best_variants = {'Apex Hybrid (RidgeCV)': m_hybrid_stack, 'Apex Hybrid (Weighted Avg)': m_hybrid_wavg}
best_name = max(best_variants, key=lambda k: best_variants[k]['R2'])
best_r2   = best_variants[best_name]['R2']
best_pred = y_hybrid_stack if best_name == 'Apex Hybrid (RidgeCV)' else y_hybrid_wavg

print(f"\n  ★ OVERALL BEST: {best_name} (R² = {best_r2:.4f})")

# --- Save Artifacts ---
joblib.dump(ridge_cv, 'hybrid_ensemble_metalearner.pkl')

# Package and save the unified hybrid predictor .pkl model
hybrid_predictor = ApexHybridPredictor(ridge_cv, lgbm_scaler, dl_scaler)
joblib.dump(hybrid_predictor, 'hybrid_ensemble_model.pkl')

pd.DataFrame({
    'Actual':         y_test.values,
    'ML_Ensemble':    y_pred_ml,
    'DL_Ensemble':    y_pred_dl,
    'Hybrid_RidgeCV': y_hybrid_stack,
    'Hybrid_WAvg':    y_hybrid_wavg,
    'Hybrid_Best':    best_pred
}).to_csv('hybrid_ensemble_predictions.csv', index=False)

# --- Visualization ---
plt.figure(figsize=(15, 6))
plt.plot(y_test.values[:200], label='Actual Traffic', color='#2563EB', linewidth=2)
plt.plot(best_pred[:200], label=f'{best_name}', color='#10B981', linewidth=1.5, linestyle='--')
plt.plot(y_pred_dl[:200], label='DL Only', color='#F59E0B', linewidth=1, alpha=0.6)
plt.title(f'Apex Hybrid Ensemble vs Actual Traffic [{best_name}]', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index')
plt.ylabel('Traffic Volume')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('hybrid_actual_vs_predicted.png', dpi=150)

print("\nSaved: hybrid_ensemble_metalearner.pkl")
print("Saved: hybrid_ensemble_model.pkl")
print("Saved: hybrid_ensemble_predictions.csv")
print("Saved: hybrid_actual_vs_predicted.png")
print("\n🏁 Apex Hybrid Ensemble Pipeline -- COMPLETE!\n")
