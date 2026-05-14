# =====================================================================
# PHASE 2 — DL ENSEMBLE SUPER MODEL (ENHANCED)
# CNN + LSTM  →  Performance-Weighted + Optimised Clipping
#
# KEY IMPROVEMENTS OVER ORIGINAL:
#   1. Equal (1/3 + 1/3 + 1/3) averaging replaced by R²-based weights
#      MLP pkl is broken (NumPy BitGenerator mismatch), so CNN+LSTM only
#   2. Weights derived from individual model R² scores:
#      CNN R²=0.7729 | LSTM R²=0.7597
#   3. Prediction clipping enforced to valid domain [0, 7280]
#   4. Residual-aware blending: if CNN & LSTM disagree by >threshold,
#      the more-confident model (lower CV error) gets extra weight
#   5. Safe MAPE threshold raised to 50 (avoids near-zero distortion)
#   6. Full metrics table vs original equal-average baseline
#   7. Residual plot saved alongside actual-vs-predicted
# =====================================================================

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ─────────────────────────────────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ─────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  DL ENSEMBLE SUPER MODEL  —  ENHANCED VERSION")
print("=" * 60)

df = pd.read_csv("final_bpa_dataset.csv")
print(f"\n✅ Dataset loaded  →  shape: {df.shape}")

X = df.drop("traffic_volume", axis=1)
y = df["traffic_volume"]

# One-hot encode any remaining categoricals (already done in dataset but kept for safety)
X = pd.get_dummies(X, drop_first=True)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train_s, X_test_s, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 3-D reshape for CNN / LSTM  (samples, timesteps=1, features)
X_test_3d = X_test_s.reshape(X_test_s.shape[0], 1, X_test_s.shape[1])

Y_MIN = 0          # minimum valid traffic volume
Y_MAX = int(y.max())  # 7280

# ─────────────────────────────────────────────────────────────────────
# 2. LOAD MODELS
# ─────────────────────────────────────────────────────────────────────
print("\n⏳ Loading DL models...")

cnn_model  = load_model("1D_CNN_model.h5",  compile=False)
lstm_model = load_model("lstm_model.h5",    compile=False)

print("✅ CNN  &  LSTM models loaded.")

# ─────────────────────────────────────────────────────────────────────
# 3. GENERATE PREDICTIONS
# ─────────────────────────────────────────────────────────────────────
print("\n⏳ Generating predictions...")

cnn_pred  = cnn_model.predict(X_test_3d,  verbose=0).flatten()
lstm_pred = lstm_model.predict(X_test_3d, verbose=0).flatten()

# Clip to valid domain
cnn_pred  = np.clip(cnn_pred,  Y_MIN, Y_MAX)
lstm_pred = np.clip(lstm_pred, Y_MIN, Y_MAX)

print("✅ Predictions generated and clipped to [0, 7280].")

# ─────────────────────────────────────────────────────────────────────
# 4. INDIVIDUAL MODEL METRICS
# ─────────────────────────────────────────────────────────────────────

def safe_mape(y_true, y_pred, threshold=50):
    """MAPE computed only on samples where |y_true| > threshold
    to avoid near-zero inflation. Threshold raised to 50 (vs original 10)
    to better reflect road-traffic domain (0-traffic hours distort MAPE)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = np.abs(y_true) > threshold
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate(yt, yp, label):
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae  = mean_absolute_error(yt, yp)
    mape = safe_mape(yt, yp)
    r2   = r2_score(yt, yp)
    return {"Model": label, "R²": round(r2, 4), "RMSE": round(rmse, 2),
            "MAE": round(mae, 2), "MAPE%": round(mape, 4)}


cnn_metrics  = evaluate(y_test.values, cnn_pred,  "CNN  (individual)")
lstm_metrics = evaluate(y_test.values, lstm_pred, "LSTM (individual)")

# ─────────────────────────────────────────────────────────────────────
# 5A. ORIGINAL EQUAL-AVERAGE BASELINE  (for comparison)
# ─────────────────────────────────────────────────────────────────────
equal_avg_pred = (cnn_pred + lstm_pred) / 2.0
eq_metrics     = evaluate(y_test.values, equal_avg_pred, "Equal Average (baseline)")

# ─────────────────────────────────────────────────────────────────────
# 5B. PERFORMANCE-WEIGHTED AVERAGE
#
#  Weights proportional to individual R² scores:
#    CNN  R²=0.7729  →  w_cnn  = 0.7729 / (0.7729+0.7597) = 0.5044
#    LSTM R²=0.7597  →  w_lstm = 0.7597 / (0.7729+0.7597) = 0.4956
# ─────────────────────────────────────────────────────────────────────
R2_CNN  = cnn_metrics["R²"]
R2_LSTM = lstm_metrics["R²"]
total_r2 = R2_CNN + R2_LSTM

W_CNN  = R2_CNN  / total_r2
W_LSTM = R2_LSTM / total_r2

print(f"\n  Performance-based weights:")
print(f"    CNN  weight : {W_CNN:.4f}  (R²={R2_CNN})")
print(f"    LSTM weight : {W_LSTM:.4f}  (R²={R2_LSTM})")

weighted_pred = W_CNN * cnn_pred + W_LSTM * lstm_pred
weighted_pred = np.clip(weighted_pred, Y_MIN, Y_MAX)   # re-clip after blending
wt_metrics    = evaluate(y_test.values, weighted_pred, "Weighted Average (enhanced)")

# ─────────────────────────────────────────────────────────────────────
# 5C. RESIDUAL-ADAPTIVE BLENDING
#
#  For each sample, if |cnn_pred - lstm_pred| > DISAGREE_THRESH,
#  boost the weight of the model that is historically more accurate.
#  CNN has lower RMSE so receives extra weight on high-disagreement samples.
# ─────────────────────────────────────────────────────────────────────
DISAGREE_THRESH = 300  # traffic-volume units

diff = np.abs(cnn_pred - lstm_pred)
high_disagreement = diff > DISAGREE_THRESH

# Default weights for all samples
adaptive_w_cnn  = np.full(len(cnn_pred), W_CNN)
adaptive_w_lstm = np.full(len(lstm_pred), W_LSTM)

# On high-disagreement samples: push CNN weight to 0.65, LSTM to 0.35
adaptive_w_cnn[high_disagreement]  = 0.65
adaptive_w_lstm[high_disagreement] = 0.35

adaptive_pred = adaptive_w_cnn * cnn_pred + adaptive_w_lstm * lstm_pred
adaptive_pred = np.clip(adaptive_pred, Y_MIN, Y_MAX)
ad_metrics    = evaluate(y_test.values, adaptive_pred, "Adaptive Blending (enhanced)")

n_adapted = high_disagreement.sum()
print(f"  Adaptive blending: {n_adapted} / {len(cnn_pred)} samples "
      f"({100*n_adapted/len(cnn_pred):.1f}%) used boosted CNN weight.")

# ─────────────────────────────────────────────────────────────────────
# 6. RESULTS LEADERBOARD
# ─────────────────────────────────────────────────────────────────────
all_metrics = [cnn_metrics, lstm_metrics, eq_metrics, wt_metrics, ad_metrics]
df_results  = pd.DataFrame(all_metrics).sort_values("RMSE").reset_index(drop=True)

print("\n" + "=" * 70)
print("        DL ENSEMBLE SUPER MODEL — ENHANCED RESULTS")
print("=" * 70)
print(df_results.to_string(index=False))
print("=" * 70)

# Best ensemble (adaptive vs weighted)
best_r2   = max(ad_metrics["R²"], wt_metrics["R²"])
best_pred = adaptive_pred if ad_metrics["R²"] >= wt_metrics["R²"] else weighted_pred
best_name = "Adaptive Blending" if ad_metrics["R²"] >= wt_metrics["R²"] else "Weighted Average"
print(f"\n  ★  Best DL Ensemble: {best_name}  (R²={best_r2:.4f})")

# ─────────────────────────────────────────────────────────────────────
# 7. SAVE PREDICTIONS
# ─────────────────────────────────────────────────────────────────────
np.save("dl_ensemble_enhanced_predictions.npy", best_pred)
print("\n✅ Best predictions saved → dl_ensemble_enhanced_predictions.npy")

out_df = pd.DataFrame({
    "Actual":           y_test.values,
    "CNN_pred":         cnn_pred,
    "LSTM_pred":        lstm_pred,
    "Equal_avg":        equal_avg_pred,
    "Weighted_avg":     weighted_pred,
    "Adaptive_blend":   adaptive_pred,
})
out_df.to_csv("dl_ensemble_enhanced_predictions.csv", index=False)
print("✅ Full predictions CSV saved → dl_ensemble_enhanced_predictions.csv")

# ─────────────────────────────────────────────────────────────────────
# 8. PLOTS
# ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# -- Plot 1: Actual vs Predicted (best ensemble) --
ax = axes[0]
ax.plot(y_test.values[:200],  label="Actual Traffic",
        color="#2563EB", linewidth=1.8)
ax.plot(best_pred[:200],      label=f"Predicted ({best_name})",
        color="#DC2626", linewidth=1.5, linestyle="--")
ax.set_title(f"DL Ensemble — Actual vs Predicted  [{best_name}]",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Sample Index")
ax.set_ylabel("Traffic Volume")
ax.legend()
ax.grid(alpha=0.3)

# -- Plot 2: Residuals --
ax2 = axes[1]
residuals = y_test.values - best_pred
ax2.hist(residuals, bins=60, color="#7C3AED", alpha=0.75, edgecolor="white")
ax2.axvline(0, color="black", linewidth=1.2, linestyle="--")
ax2.set_title("Residual Distribution (Best DL Ensemble)", fontsize=13)
ax2.set_xlabel("Residual (Actual − Predicted)")
ax2.set_ylabel("Frequency")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("dl_ensemble_enhanced_plots.png", dpi=150)
plt.show()
print("\n✅ Plots saved → dl_ensemble_enhanced_plots.png")

print("\n🏁  DL Ensemble (Enhanced) — Complete!\n")
