import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.common.utils import save_scaler

def create_ann_model(input_dim, num_classes):
    """Create ANN model for risk classification"""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def preprocess_for_risk_prediction(df):
    """Preprocess data for risk prediction"""
    print("Preprocessing data for risk prediction...")
    
    # Select relevant features for risk prediction
    risk_features = [
        'vehicle_gps_latitude', 'vehicle_gps_longitude', 'fuel_consumption_rate',
        'eta_variation_hours', 'traffic_congestion_level', 'warehouse_inventory_level',
        'loading_unloading_time', 'handling_equipment_availability', 'order_fulfillment_status',
        'weather_condition_severity', 'port_congestion_level', 'shipping_costs',
        'supplier_reliability_score', 'lead_time_days', 'historical_demand',
        'iot_temperature', 'cargo_condition_status', 'route_risk_level',
        'customs_clearance_time', 'driver_behavior_score', 'fatigue_monitoring_score',
        'disruption_likelihood_score', 'delay_probability'
    ]
    
    # Keep only available features
    available_features = [f for f in risk_features if f in df.columns]
    df_risk = df[available_features + ['risk_classification']].copy()
    
    print(f"Selected features for risk prediction: {available_features}")
    print(f"Selected columns: {list(df_risk.columns)}")
    
    # Handle any missing values
    df_risk = df_risk.dropna()
    print(f"Shape after removing nulls: {df_risk.shape}")
    
    # Create interaction features (top 5 features)
    top_features = available_features[:5]
    if len(top_features) >= 5:
        for i in range(len(top_features)):
            for j in range(i+1, len(top_features)):
                feat1, feat2 = top_features[i], top_features[j]
                df_risk[f'{feat1}_{feat2}_interaction'] = df_risk[feat1] * df_risk[feat2]
    
    print(f"Shape after adding interaction features: {df_risk.shape}")
    
    # Ensure all numeric types
    for col in df_risk.columns:
        if col != 'risk_classification':
            df_risk[col] = pd.to_numeric(df_risk[col], errors='coerce')
    
    df_risk = df_risk.dropna()
    print(f"Final shape after numeric conversion: {df_risk.shape}")
    
    return df_risk

def create_feature_split_risk(df_processed):
    """Create feature and target split for risk prediction"""
    # Separate features and target
    X = df_processed.drop('risk_classification', axis=1)
    y = df_processed['risk_classification']
    
    # Encode the target variable
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Save label encoder
    import pickle
    os.makedirs('models', exist_ok=True)
    with open('models/risk_label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    # Save class names
    class_names = label_encoder.classes_.tolist()
    with open('models/risk_class_names.json', 'w') as f:
        json.dump(class_names, f)
    
    print(f"Risk prediction - Features shape: {X.shape}")
    print(f"Risk prediction - Target shape: {y_encoded.shape}")
    print(f"Risk classes: {class_names}")
    
    return X, y_encoded

def main():
    print("Starting ANN Training for Risk Prediction...")
    
    # Load and preprocess dataset
    df = pd.read_csv('data/raw/logistics_dataset.csv')
    df_processed = preprocess_for_risk_prediction(df)
    X, y = create_feature_split_risk(df_processed)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    save_scaler(scaler, 'models/ann_risk_scaler.pkl')
    
    # Create and train model
    num_classes = len(np.unique(y))
    model = create_ann_model(X_train_scaled.shape[1], num_classes)
    
    print("Training ANN model for risk prediction (50 epochs)...")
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
    y_pred_proba = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Load class names for better reporting
    with open('models/risk_class_names.json', 'r') as f:
        class_names = json.load(f)
    
    # Convert back to original labels for reporting
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(class_names)
    
    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    print(f"ANN Risk Prediction Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_labels, y_pred_labels))
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model.save('models/ann_risk.keras')
    print("ANN risk model saved to models/ann_risk.keras")
    
    # Save results
    results = {
        "ANN_Risk": {
            "Accuracy": float(accuracy),
            "epochs": 50,
            "model_type": "ANN",
            "prediction_target": "risk_classification",
            "num_classes": num_classes,
            "class_names": class_names
        }
    }
    
    with open('outputs/ann_risk_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("ANN risk results saved to outputs/ann_risk_results.json")
    return results

if __name__ == "__main__":
    main()
