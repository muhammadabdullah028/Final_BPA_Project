import os
import glob
import logging
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

# Configuration & Constants

DATASET_PATH = 'final_bpa_dataset.csv'
SCALER_PATH = 'lgbm_scaler.pkl'
TARGET_COLUMN = 'traffic_volume'

# Models to bypass the StandardScaler during inference
UNSCALED_MODEL_IDENTIFIERS = ['random_forest', 'xgboost']

# Configure standard logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# import TensorFlow to support environments requirements
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logging.warning("TensorFlow not found. Deep Learning models (.h5, .keras) will be bypassed.")

# Pipeline Execution
def main():
    logging.info("Initializing Evaluation Pipeline...")

    # 1. Data Intake
    try:
        df = pd.read_csv(DATASET_PATH)
        X = df.drop(columns=[TARGET_COLUMN])
        y = df[TARGET_COLUMN]
        logging.info(f"Dataset '{DATASET_PATH}' loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        logging.error(f"Dataset '{DATASET_PATH}' not found in the designated directory. Pipeline terminated.")
        return

    # 2. Data Partitioning
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Feature Scaling Integration
    try:
        scaler = joblib.load(SCALER_PATH)
        X_test_scaled = scaler.transform(X_test)
        logging.info(f"Scaler '{SCALER_PATH}' loaded and applied to test parameters.")
    except FileNotFoundError:
        logging.error(f"Scaler '{SCALER_PATH}' not found. Pipeline terminated.")
        return

    # 4. Dimensionality Preparation for Recurrent/Convolutional Architectures
    X_test_3d = np.reshape(X_test_scaled, (X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

    leaderboard_data = []

    # 5. Traditional Machine Learning Model Evaluation
    ml_models = glob.glob('*.pkl') + glob.glob('*.joblib') + glob.glob('*.sav')
    
    for model_file in ml_models:
        if model_file == SCALER_PATH:
            continue
        
        try:
            model = joblib.load(model_file)
            
            # Route data based on model architecture requirements
            requires_raw_data = any(identifier in model_file.lower() for identifier in UNSCALED_MODEL_IDENTIFIERS)
            
            if requires_raw_data:
                y_pred = model.predict(X_test)
                logging.info(f"Inference complete for {model_file} (Routed RAW data).")
            else:
                y_pred = model.predict(X_test_scaled)
                logging.info(f"Inference complete for {model_file} (Routed SCALED data).")
            
            # Calculate evaluation metrics
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            leaderboard_data.append({
                "Algorithm": model_file.split('.')[0], 
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "MAPE": round(mape, 4),
                "R2 Score": round(r2, 4)
            })
            
        except Exception as e:
            logging.error(f"Evaluation failed for ML artifact {model_file}. Error: {str(e)}")

    # 6. Deep Learning Model Evaluation
    if TF_AVAILABLE:
        dl_models = glob.glob('*.h5') + glob.glob('*.keras')
        for model_file in dl_models:
            try:
                # Compile=False prevents deserialization errors with custom training metrics
                model = load_model(model_file, compile=False)
                
                # Determine input dimensionality requirements based on layer architecture
                input_shape = model.input_shape
                if len(input_shape) == 3:
                    y_pred = model.predict(X_test_3d, verbose=0).flatten()
                else:
                    y_pred = model.predict(X_test_scaled, verbose=0).flatten()
                    
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                mape = mean_absolute_percentage_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                leaderboard_data.append({
                    "Algorithm": model_file.split('.')[0],
                    "RMSE": round(rmse, 4),
                    "MAE": round(mae, 4),
                    "MAPE": round(mape, 4),
                    "R2 Score": round(r2, 4)
                })
                logging.info(f"Inference complete for DL artifact {model_file}.")
                
            except Exception as e:
                logging.error(f"Evaluation failed for DL artifact {model_file}. Error: {str(e)}")

    # 7. Final Leaderboard Aggregation and Output
    print("\n" + "="*80)
    print("FINAL MODEL LEADERBOARD (Sorted by RMSE)")
    print("="*80)

    if leaderboard_data:
        df_leaderboard = pd.DataFrame(leaderboard_data)
        df_leaderboard = df_leaderboard.sort_values(by="RMSE", ascending=True).reset_index(drop=True)
        
        print(df_leaderboard.to_string())
        print("-" * 80)
        logging.info(f"Primary routing engine selected: {df_leaderboard.iloc[0]['Algorithm']}")
    else:
        logging.warning("No models successfully evaluated. Leaderboard generation aborted.")

if __name__ == "__main__":
    main()