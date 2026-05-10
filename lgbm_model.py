import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
import joblib

print("--- Member 3: LightGBM Regressor Pipeline ---")

# 1. Load the unified dataset
# Ensure 'final_ml_dataset.csv' is in your directory
try:
    df = pd.read_csv('final_bpa_dataset.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'final_ml_dataset.csv' not found. Ask your Data Lead for the file.")
    exit()

# 2. Define Features (X) and Target (y)
X = df.drop(columns=['traffic_volume'])
y = df['traffic_volume']

# 3. Train/Test Split (STRICT REQUIREMENT: random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split complete. Training shape: {X_train.shape}, Testing shape: {X_test.shape}")

# 4. Feature Scaling (Required for parity with the DL models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Initialize and Train the LightGBM Model
# We set a random_state here as well for total reproducibility
print("Training LightGBM model...")
lgbm_model = lgb.LGBMRegressor(
    n_estimators=100, 
    learning_rate=0.1, 
    random_state=42,
    n_jobs=-1 # Uses all available CPU cores for speed
)

lgbm_model.fit(X_train_scaled, y_train)
print("Training complete.")

# 6. Generate Predictions on the Testing Set
y_pred = lgbm_model.predict(X_test_scaled)

# 7. Evaluate Model against standard metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Final Evaluation Metrics ---")
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"MAPE: {mape:.4f}")
print(f"R2:   {r2:.4f}")

# 8. Export the Model and Scaler for the GUI
model_filename = 'lgbm_model.pkl'
scaler_filename = 'lgbm_scaler.pkl' # Saving scaler so GUI can process live inputs later

joblib.dump(lgbm_model, model_filename)
joblib.dump(scaler, scaler_filename)

print(f"\nModel successfully saved as '{model_filename}'")
print(f"Scaler successfully saved as '{scaler_filename}'")