import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import save_scaler

def main():
    print("Starting TabNet Training for Time Prediction...")
    
    try:
        from pytorch_tabnet.tab_model import TabNetRegressor
        import torch
    except ImportError:
        print("TabNet not installed. Please install with: pip install pytorch-tabnet")
        return
    
    # Load and preprocess dataset
    from src.time_model.preprocess import preprocess_for_time_prediction, create_feature_split_time
    
    df = pd.read_csv('data/raw/logistics_dataset.csv')
    df_processed = preprocess_for_time_prediction(df)
    X, y = create_feature_split_time(df_processed)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Convert to numpy arrays for TabNet
    X_train_np = X_train.values
    X_test_np = X_test.values
    y_train_np = y_train.values.reshape(-1, 1)
    y_test_np = y_test.values.reshape(-1, 1)
    
    # Create TabNet model
    tabnet_model = TabNetRegressor(
        n_d=64,
        n_a=64,
        n_steps=5,
        gamma=1.5,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2, weight_decay=1e-5),
        mask_type='entmax',
        scheduler_params=dict(step_size=50, gamma=0.9),
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        verbose=1,
        device_name='cpu'
    )
    
    print("Training TabNet model for time prediction (50 epochs)...")
    
    # Train model
    tabnet_model.fit(
        X_train_np, y_train_np,
        eval_set=[(X_test_np, y_test_np)],
        eval_name=['test'],
        eval_metric=['rmse'],
        max_epochs=50,
        patience=50,
        batch_size=256,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False
    )
    
    # Predictions
    y_pred = tabnet_model.predict(X_test_np)
    
    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
    mae = mean_absolute_error(y_test_np, y_pred)
    r2 = r2_score(y_test_np, y_pred)
    
    print(f"TabNet Time Prediction Results:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    tabnet_model.save_model('models/tabnet_time.zip')
    print("TabNet time model saved to models/tabnet_time.zip")
    
    # Save results
    results = {
        "TabNet_Time": {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2),
            "epochs": 50,
            "model_type": "TabNet",
            "prediction_target": "delivery_time_deviation"
        }
    }
    
    with open('outputs/tabnet_time_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("TabNet time results saved to outputs/tabnet_time_results.json")
    return results

if __name__ == "__main__":
    main()
