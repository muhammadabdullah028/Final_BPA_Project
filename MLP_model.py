
import pandas as pd
import numpy as np
import time
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error,
               mean_absolute_error, 
                 r2_score)

#  2. LOAD DATASET 
print("=" * 55)
print(" Dense Network (MLP Regressor)")
print("=" * 55)

df = pd.read_csv("bpa_dataset.csv")
print(f"\n[✓] Dataset loaded  →  {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 3. FEATURE / TARGET SPLIT
TARGET = "traffic_volume"

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Boolean columns → int (0/1) — scikit-learn requires numeric input
X = X.astype({col: int for col in X.select_dtypes("bool").columns})

print(f"[✓] Features  : {X.shape[1]}")
print(f"[✓] Target    : {TARGET}")

# ── 4. TRAIN / TEST SPLIT (random_state=42) ────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42          
)

print(f"\n[✓] Train size : {len(X_train):,}")
print(f"[✓] Test  size : {len(X_test):,}")

# ── 5. FEATURE SCALING 
# MLP is sensitive to feature scale — StandardScaler is essential
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit only on train
X_test_scaled  = scaler.transform(X_test)        # apply same scale to test

print("\n[✓] Features scaled with StandardScaler")

# ── 6. BUILD & TRAIN MLP MODEL
print("\n[...] Training MLP model — please wait ...")

model = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64),   # 3 hidden layers (Dense Network)
    activation='relu',                   # ReLU activation
    solver='adam',                       # Adam optimizer
    learning_rate_init=0.001,            # initial learning rate
    max_iter=300,                        # max epochs (EarlyStopping via n_iter_no_change)
    early_stopping=True,                 # stops if val loss stops improving (SRS §5)
    validation_fraction=0.1,             # 10% of train used for early stopping
    n_iter_no_change=15,                 # patience = 15 epochs
    batch_size=256,                      # mini-batch size
    random_state=42,
    verbose=False
)

start_time = time.time()
model.fit(X_train_scaled, y_train)
training_time = time.time() - start_time

print(f"[✓] Training complete in {training_time:.2f} seconds")
print(f"[✓] Actual epochs ran : {model.n_iter_}")

# ── 7. PREDICTIONS ──────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

# ── 8. EVALUATION METRICS  ──────────────────────────
rmse = np.sqrt(mean_squared_error(y_test, y_pred))      
mae  = mean_absolute_error(y_test, y_pred)   
mask = y_test > 50             
mape = np.mean(
    np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])
) * 100# Req 3.3
r2   = r2_score(y_test, y_pred)                        

print("\n" + "=" * 55)
print("  EVALUATION RESULTS (on Test Set)")
print("=" * 55)
print(f"  RMSE  : {rmse:>12.4f}")
print(f"  MAE   : {mae:>12.4f}")
print(f"  MAPE  : {mape:>11.4f} %")
print(f"  R²    : {r2:>12.4f}")
print(f"  Time  : {training_time:>11.2f} sec")
print("=" * 55)

# ── 9. SAVE RESULTS (for GUI Dashboard) ─────────────────────
results = {
    "model"        : "MLP (Dense Network)",
    "member"       : 5,
    "RMSE"         : round(rmse, 4),
    "MAE"          : round(mae, 4),
    "MAPE"         : round(mape, 4),
    "R2"           : round(r2, 4),
    "training_time": round(training_time, 2),
    "epochs_ran"   : model.n_iter_
}
print("\n[✓] Results dict (paste into GUI leaderboard):")
print(results)

# ── 10. EXPORT MODEL & SCALER  ──────────────────────
joblib.dump(model,  "mlp_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n[✓] Model  saved → mlp_model.pkl")
print("[✓] Scaler saved → scaler.pkl")

# ── 11. PREDICTED vs ACTUAL (for GUI Time-Series Chart) ─────
# Save first 500 test samples so the GUI can plot them
comparison_df = pd.DataFrame({
    "Actual"   : y_test.values[:500],
    "Predicted": y_pred[:500]
})
comparison_df.to_csv("predictions.csv", index=False)
print("[✓] Predictions saved → predictions.csv")

print("\n[✓] Member 5 pipeline complete!\n")