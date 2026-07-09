import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import json

def load_eda_results():
    """Load EDA results to get feature importance"""
    import glob
    eda_files = glob.glob('outputs/eda_results_*.json')
    if eda_files:
        with open(eda_files[0], 'r') as f:
            return json.load(f)
    return None

def preprocess_for_time_prediction(df):
    """Preprocess data for time prediction"""
    print("Preprocessing data for time prediction...")
    
    # Load EDA results
    eda_results = load_eda_results()
    
    if eda_results and 'time_prediction' in eda_results['feature_importance']:
        # Get top features for time prediction
        time_features = eda_results['feature_importance']['time_prediction']
        top_features = list(time_features.keys())[:12]  # Top 12 features
        print(f"Selected top features for time prediction: {top_features}")
    else:
        # Fallback to numeric features excluding targets
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        exclude_cols = ['delivery_time_deviation', 'shipping_costs']
        top_features = [col for col in numeric_cols if col not in exclude_cols][:12]
        print(f"Using fallback features for time prediction: {top_features}")
    
    # Select features + target
    selected_columns = top_features + ['delivery_time_deviation']
    df_processed = df[selected_columns].copy()
    
    print(f"Selected columns: {selected_columns}")
    print(f"Processed dataset shape: {df_processed.shape}")
    
    # Handle any missing values
    df_processed = df_processed.dropna()
    print(f"Shape after removing nulls: {df_processed.shape}")
    
    # Create interaction features (top 5 features)
    if len(top_features) >= 5:
        top_5_features = top_features[:5]
        for i in range(len(top_5_features)):
            for j in range(i+1, len(top_5_features)):
                feat1, feat2 = top_5_features[i], top_5_features[j]
                interaction_name = f"{feat1}_x_{feat2}"
                df_processed[interaction_name] = df_processed[feat1] * df_processed[feat2]
    
    print(f"Shape after adding interaction features: {df_processed.shape}")
    
    # Ensure all numeric
    for col in df_processed.columns:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
    
    df_processed = df_processed.dropna()
    print(f"Final shape after numeric conversion: {df_processed.shape}")
    
    return df_processed

def preprocess_for_cost_prediction(df):
    """Preprocess data for cost prediction"""
    print("Preprocessing data for cost prediction...")
    
    # Load EDA results
    eda_results = load_eda_results()
    
    if eda_results and 'cost_prediction' in eda_results['feature_importance']:
        # Get top features for cost prediction
        cost_features = eda_results['feature_importance']['cost_prediction']
        top_features = list(cost_features.keys())[:12]  # Top 12 features
        print(f"Selected top features for cost prediction: {top_features}")
    else:
        # Fallback to numeric features excluding targets
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        exclude_cols = ['delivery_time_deviation', 'shipping_costs']
        top_features = [col for col in numeric_cols if col not in exclude_cols][:12]
        print(f"Using fallback features for cost prediction: {top_features}")
    
    # Select features + target
    selected_columns = top_features + ['shipping_costs']
    df_processed = df[selected_columns].copy()
    
    print(f"Selected columns: {selected_columns}")
    print(f"Processed dataset shape: {df_processed.shape}")
    
    # Handle any missing values
    df_processed = df_processed.dropna()
    print(f"Shape after removing nulls: {df_processed.shape}")
    
    # Create interaction features (top 5 features)
    if len(top_features) >= 5:
        top_5_features = top_features[:5]
        for i in range(len(top_5_features)):
            for j in range(i+1, len(top_5_features)):
                feat1, feat2 = top_5_features[i], top_5_features[j]
                interaction_name = f"{feat1}_x_{feat2}"
                df_processed[interaction_name] = df_processed[feat1] * df_processed[feat2]
    
    print(f"Shape after adding interaction features: {df_processed.shape}")
    
    # Ensure all numeric
    for col in df_processed.columns:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
    
    df_processed = df_processed.dropna()
    print(f"Final shape after numeric conversion: {df_processed.shape}")
    
    return df_processed

def create_feature_split_time(df):
    """Create feature and target split for time prediction"""
    
    # Separate features and target
    X = df.drop('delivery_time_deviation', axis=1)
    y = df['delivery_time_deviation']
    
    print(f"Time prediction - Features shape: {X.shape}")
    print(f"Time prediction - Target shape: {y.shape}")
    
    return X, y

def create_feature_split_cost(df):
    """Create feature and target split for cost prediction"""
    
    # Separate features and target
    X = df.drop('shipping_costs', axis=1)
    y = df['shipping_costs']
    
    print(f"Cost prediction - Features shape: {X.shape}")
    print(f"Cost prediction - Target shape: {y.shape}")
    
    return X, y

if __name__ == "__main__":
    # Load and preprocess dataset
    df = pd.read_csv('data/raw/logistics_dataset.csv')
    
    print("=== Time Prediction Preprocessing ===")
    df_time = preprocess_for_time_prediction(df)
    X_time, y_time = create_feature_split_time(df_time)
    
    print(f"\nTime prediction target statistics: Mean={y_time.mean():.3f}, Std={y_time.std():.3f}")
    
    print("\n=== Cost Prediction Preprocessing ===")
    df_cost = preprocess_for_cost_prediction(df)
    X_cost, y_cost = create_feature_split_cost(df_cost)
    
    print(f"\nCost prediction target statistics: Mean={y_cost.mean():.3f}, Std={y_cost.std():.3f}")
    
    print("\nPreprocessing completed successfully!")
