import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import save_scaler

def create_ann_model(input_dim):
    """Create ANN model for time prediction"""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

def main():
    print("Starting ANN Training for Time Prediction...")
    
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
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    save_scaler(scaler, 'models/ann_time_scaler.pkl')
    
    # Create and train model
    model = create_ann_model(X_train_scaled.shape[1])
    
    print("Training ANN model for time prediction (50 epochs)...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
        ]
    )
    
    # Predictions
    y_pred = model.predict(X_test_scaled).flatten()
    
    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"ANN Time Prediction Results:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model.save('models/ann_time.keras')
    print("ANN time model saved to models/ann_time.keras")
    
    # Save results
    results = {
        "ANN_Time": {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2),
            "epochs": 50,
            "model_type": "ANN",
            "prediction_target": "delivery_time_deviation"
        }
    }
    
    with open('outputs/ann_time_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("ANN time results saved to outputs/ann_time_results.json")
    return results

if __name__ == "__main__":
    main()
