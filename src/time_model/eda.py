import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def perform_eda(filepath):
    """Perform comprehensive EDA on logistics dataset"""
    
    print("Starting EDA for logistics dataset...")
    
    # Load data
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    
    # Initialize results dictionary
    eda_results = {
        "dataset_info": {},
        "column_analysis": {},
        "target_analysis": {},
        "correlation_analysis": {},
        "feature_importance": {},
        "data_quality": {},
        "recommendations": []
    }
    
    # 1. Dataset Information
    eda_results["dataset_info"] = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
        "columns": list(df.columns)
    }
    
    # 2. Column Analysis
    print("\nAnalyzing columns...")
    for col in df.columns:
        col_info = {
            "dtype": str(df[col].dtype),
            "non_null_count": int(df[col].count()),
            "null_count": int(df[col].isnull().sum()),
            "unique_values": int(df[col].nunique())
        }
        
        if df[col].dtype in ['int64', 'float64']:
            col_info.update({
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median())
            })
        elif df[col].dtype == 'object':
            col_info.update({
                "most_frequent": str(df[col].mode().iloc[0]) if not df[col].mode().empty else None,
                "unique_sample": list(df[col].unique()[:5])
            })
        
        eda_results["column_analysis"][col] = col_info
    
    # 3. Target Variable Analysis for both time and cost
    print("\nAnalyzing target variables...")
    
    # Time prediction target
    if 'delivery_time_deviation' in df.columns:
        target_time_stats = {
            "mean": float(df['delivery_time_deviation'].mean()),
            "std": float(df['delivery_time_deviation'].std()),
            "min": float(df['delivery_time_deviation'].min()),
            "max": float(df['delivery_time_deviation'].max()),
            "median": float(df['delivery_time_deviation'].median()),
            "skewness": float(df['delivery_time_deviation'].skew()),
            "kurtosis": float(df['delivery_time_deviation'].kurtosis()),
            "range": float(df['delivery_time_deviation'].max() - df['delivery_time_deviation'].min())
        }
        eda_results["target_analysis"]["delivery_time_deviation"] = target_time_stats
    
    # Cost prediction target
    if 'shipping_costs' in df.columns:
        target_cost_stats = {
            "mean": float(df['shipping_costs'].mean()),
            "std": float(df['shipping_costs'].std()),
            "min": float(df['shipping_costs'].min()),
            "max": float(df['shipping_costs'].max()),
            "median": float(df['shipping_costs'].median()),
            "skewness": float(df['shipping_costs'].skew()),
            "kurtosis": float(df['shipping_costs'].kurtosis()),
            "range": float(df['shipping_costs'].max() - df['shipping_costs'].min())
        }
        eda_results["target_analysis"]["shipping_costs"] = target_cost_stats
    
    # 4. Correlation Analysis
    print("\nComputing correlations...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_cols].corr()
    
    # Get correlations with time target
    if 'delivery_time_deviation' in df.columns:
        time_correlations = correlation_matrix['delivery_time_deviation'].sort_values(key=abs, ascending=False)
        eda_results["correlation_analysis"]["time_target_correlations"] = {
            col: float(correlation) for col, correlation in time_correlations.items()
        }
    
    # Get correlations with cost target
    if 'shipping_costs' in df.columns:
        cost_correlations = correlation_matrix['shipping_costs'].sort_values(key=abs, ascending=False)
        eda_results["correlation_analysis"]["cost_target_correlations"] = {
            col: float(correlation) for col, correlation in cost_correlations.items()
        }
    
    # Get high correlation pairs (>0.7)
    high_corr_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_val = correlation_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:
                high_corr_pairs.append({
                    "feature1": correlation_matrix.columns[i],
                    "feature2": correlation_matrix.columns[j],
                    "correlation": float(corr_val)
                })
    
    eda_results["correlation_analysis"]["high_correlation_pairs"] = high_corr_pairs
    
    # 5. Feature Importance
    print("\nAnalyzing feature importance...")
    
    if 'delivery_time_deviation' in df.columns:
        time_important_features = time_correlations.drop('delivery_time_deviation').abs().sort_values(ascending=False)
        eda_results["feature_importance"]["time_prediction"] = {
            col: float(corr) for col, corr in time_important_features.items()
        }
    
    if 'shipping_costs' in df.columns:
        cost_important_features = cost_correlations.drop('shipping_costs').abs().sort_values(ascending=False)
        eda_results["feature_importance"]["cost_prediction"] = {
            col: float(corr) for col, corr in cost_important_features.items()
        }
    
    # 6. Data Quality Assessment
    print("\nAssessing data quality...")
    eda_results["data_quality"] = {
        "duplicate_rows": int(df.duplicated().sum()),
        "columns_with_nulls": [col for col in df.columns if df[col].isnull().sum() > 0],
        "numeric_columns": list(df.select_dtypes(include=[np.number]).columns),
        "categorical_columns": list(df.select_dtypes(include=['object']).columns),
        "datetime_columns": list(df.select_dtypes(include=['datetime64']).columns)
    }
    
    # 7. Generate Recommendations
    print("\nGenerating recommendations...")
    recommendations = []
    
    # Time prediction recommendations
    if 'delivery_time_deviation' in df.columns:
        target_skew = abs(df['delivery_time_deviation'].skew())
        if target_skew > 1:
            recommendations.append(f"Time target is skewed (skewness={target_skew:.2f}). Consider transformation.")
        
        top_time_features = list(time_important_features.head(10).index)
        recommendations.append(f"Top 10 features for time prediction: {top_time_features}")
    
    # Cost prediction recommendations
    if 'shipping_costs' in df.columns:
        cost_skew = abs(df['shipping_costs'].skew())
        if cost_skew > 1:
            recommendations.append(f"Cost target is skewed (skewness={cost_skew:.2f}). Consider transformation.")
        
        top_cost_features = list(cost_important_features.head(10).index)
        recommendations.append(f"Top 10 features for cost prediction: {top_cost_features}")
    
    # Correlation recommendations
    if high_corr_pairs:
        recommendations.append(f"Found {len(high_corr_pairs)} highly correlated feature pairs. Consider feature selection.")
    
    # Data quality recommendations
    if df.duplicated().sum() > 0:
        recommendations.append(f"Found {df.duplicated().sum()} duplicate rows. Consider removing them.")
    
    eda_results["recommendations"] = recommendations
    
    # 8. Create Visualizations
    print("\nCreating visualizations...")
    create_eda_visualizations(df, eda_results)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f'outputs/eda_results_{timestamp}.json'
    
    with open(output_file, 'w') as f:
        json.dump(eda_results, f, indent=4)
    
    print(f"EDA results saved to {output_file}")
    return eda_results

def create_eda_visualizations(df, eda_results):
    """Create comprehensive EDA visualizations"""
    
    # Create plots directory
    import os
    os.makedirs('outputs/plots', exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # Create subplot layout
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Comprehensive EDA - Logistics Dataset', fontsize=16, fontweight='bold')
    
    # 1. Time Target Distribution
    if 'delivery_time_deviation' in df.columns:
        axes[0, 0].hist(df['delivery_time_deviation'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Delivery Time Deviation Distribution')
        axes[0, 0].set_xlabel('Delivery Time Deviation')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)
    else:
        axes[0, 0].text(0.5, 0.5, 'No Time Target', ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 0].set_title('Delivery Time Deviation Distribution')
    
    # 2. Cost Target Distribution
    if 'shipping_costs' in df.columns:
        axes[0, 1].hist(df['shipping_costs'], bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0, 1].set_title('Shipping Costs Distribution')
        axes[0, 1].set_xlabel('Shipping Costs')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, 'No Cost Target', ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Shipping Costs Distribution')
    
    # 3. Feature Importance for Time Prediction
    if 'time_prediction' in eda_results["feature_importance"]:
        time_features = eda_results["feature_importance"]["time_prediction"]
        top_10_time = dict(list(time_features.items())[:10])
        
        features = list(top_10_time.keys())
        importances = list(top_10_time.values())
        colors = ['green' if imp > 0 else 'red' for imp in importances]
        
        bars = axes[0, 2].barh(features, importances, color=colors, alpha=0.7)
        axes[0, 2].set_title('Top 10 Features - Time Prediction')
        axes[0, 2].set_xlabel('Correlation Coefficient')
        axes[0, 2].grid(True, alpha=0.3)
    else:
        axes[0, 2].text(0.5, 0.5, 'No Time Features', ha='center', va='center', transform=axes[0, 2].transAxes)
        axes[0, 2].set_title('Top 10 Features - Time Prediction')
    
    # 4. Feature Importance for Cost Prediction
    if 'cost_prediction' in eda_results["feature_importance"]:
        cost_features = eda_results["feature_importance"]["cost_prediction"]
        top_10_cost = dict(list(cost_features.items())[:10])
        
        features = list(top_10_cost.keys())
        importances = list(top_10_cost.values())
        colors = ['blue' if imp > 0 else 'red' for imp in importances]
        
        bars = axes[1, 0].barh(features, importances, color=colors, alpha=0.7)
        axes[1, 0].set_title('Top 10 Features - Cost Prediction')
        axes[1, 0].set_xlabel('Correlation Coefficient')
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'No Cost Features', ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Top 10 Features - Cost Prediction')
    
    # 5. Missing Values Analysis
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    
    if len(missing_data) > 0:
        axes[1, 1].bar(range(len(missing_data)), missing_data.values, color='orange', alpha=0.7)
        axes[1, 1].set_title('Missing Values by Column')
        axes[1, 1].set_xlabel('Columns')
        axes[1, 1].set_ylabel('Missing Count')
        axes[1, 1].set_xticks(range(len(missing_data)))
        axes[1, 1].set_xticklabels(missing_data.index, rotation=45, ha='right')
    else:
        axes[1, 1].text(0.5, 0.5, 'No Missing Values', ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Missing Values Analysis')
    
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Data Types Distribution
    dtype_counts = df.dtypes.value_counts()
    colors = ['skyblue', 'lightgreen', 'salmon', 'gold']
    axes[1, 2].pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%', 
                   colors=colors[:len(dtype_counts)], startangle=90)
    axes[1, 2].set_title('Data Types Distribution')
    
    # 7. Correlation Heatmap (Top 15 features)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()
    
    # Get top 15 features by average correlation with both targets
    if 'delivery_time_deviation' in df.columns and 'shipping_costs' in df.columns:
        avg_corr = (correlations['delivery_time_deviation'].abs() + correlations['shipping_costs'].abs()) / 2
        avg_corr = avg_corr.drop(['delivery_time_deviation', 'shipping_costs'])
        top_features = avg_corr.nlargest(15).index.tolist()
        top_features.extend(['delivery_time_deviation', 'shipping_costs'])
    elif 'delivery_time_deviation' in df.columns:
        target_corr = correlations['delivery_time_deviation'].abs().sort_values(ascending=False)
        top_features = target_corr.head(15).index.tolist()
    elif 'shipping_costs' in df.columns:
        target_corr = correlations['shipping_costs'].abs().sort_values(ascending=False)
        top_features = target_corr.head(15).index.tolist()
    else:
        top_features = correlations.columns[:15]
    
    # Create heatmap for top features
    top_corr_matrix = correlations.loc[top_features, top_features]
    
    im = axes[2, 0].imshow(top_corr_matrix.values, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    axes[2, 0].set_xticks(range(len(top_features)))
    axes[2, 0].set_yticks(range(len(top_features)))
    axes[2, 0].set_xticklabels(top_features, rotation=45, ha='right')
    axes[2, 0].set_yticklabels(top_features)
    axes[2, 0].set_title('Correlation Heatmap (Top Features)')
    
    # Add colorbar
    plt.colorbar(im, ax=axes[2, 0])
    
    # 8. Summary Statistics
    axes[2, 1].axis('off')
    
    summary_text = f"""
    DATASET SUMMARY
    
    Total Rows: {eda_results['dataset_info']['total_rows']:,}
    Total Columns: {eda_results['dataset_info']['total_columns']}
    Memory Usage: {eda_results['dataset_info']['memory_usage_mb']:.1f} MB
    
    TIME TARGET: delivery_time_deviation
    Mean: {eda_results['target_analysis'].get('delivery_time_deviation', {}).get('mean', 'N/A')}
    Std Dev: {eda_results['target_analysis'].get('delivery_time_deviation', {}).get('std', 'N/A')}
    Range: [{eda_results['target_analysis'].get('delivery_time_deviation', {}).get('min', 'N/A')}, {eda_results['target_analysis'].get('delivery_time_deviation', {}).get('max', 'N/A')}]
    
    COST TARGET: shipping_costs
    Mean: {eda_results['target_analysis'].get('shipping_costs', {}).get('mean', 'N/A')}
    Std Dev: {eda_results['target_analysis'].get('shipping_costs', {}).get('std', 'N/A')}
    Range: [{eda_results['target_analysis'].get('shipping_costs', {}).get('min', 'N/A')}, {eda_results['target_analysis'].get('shipping_costs', {}).get('max', 'N/A')}]
    
    DATA QUALITY:
    Duplicates: {eda_results['data_quality']['duplicate_rows']}
    Columns with Nulls: {len(eda_results['data_quality']['columns_with_nulls'])}
    """
    
    axes[2, 1].text(0.05, 0.95, summary_text, transform=axes[2, 1].transAxes,
                   fontsize=9, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    # 9. Recommendations
    axes[2, 2].axis('off')
    
    recommendations_text = "KEY RECOMMENDATIONS:\n\n" + "\n".join([f"• {rec}" for rec in eda_results["recommendations"][:5]])
    
    axes[2, 2].text(0.05, 0.95, recommendations_text, transform=axes[2, 2].transAxes,
                   fontsize=8, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('outputs/plots/comprehensive_eda.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("EDA visualizations saved to outputs/plots/")

if __name__ == "__main__":
    filepath = 'data/raw/logistics_dataset.csv'
    eda_results = perform_eda(filepath)
