import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import pandas as pd

def create_model_visualizations():
    """Create comprehensive visualizations for model results"""
    
    print("Creating model result visualizations...")
    
    # Load comprehensive results
    with open('outputs/comprehensive_model_results.json', 'r') as f:
        results = json.load(f)
    
    # Create plots directory
    import os
    os.makedirs('outputs/plots', exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Logistics Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # 1. Time Prediction RMSE Comparison
    time_models = results["model_comparison"]["time_prediction"]["all_models"]
    if time_models:
        model_names = list(time_models.keys())
        rmse_values = [time_models[model]["RMSE"] for model in model_names]
        
        bars = axes[0, 0].bar(model_names, rmse_values, color=['skyblue', 'lightcoral'], alpha=0.8)
        axes[0, 0].set_title('Time Prediction - RMSE Comparison')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, rmse_values):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.4f}', ha='center', va='bottom')
    
    # 2. Cost Prediction RMSE Comparison
    cost_models = results["model_comparison"]["cost_prediction"]["all_models"]
    if cost_models:
        model_names = list(cost_models.keys())
        rmse_values = [cost_models[model]["RMSE"] for model in model_names]
        
        bars = axes[0, 1].bar(model_names, rmse_values, color=['lightgreen', 'orange'], alpha=0.8)
        axes[0, 1].set_title('Cost Prediction - RMSE Comparison')
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, rmse_values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                           f'{value:.2f}', ha='center', va='bottom')
    
    # 3. R² Comparison for All Models
    all_r2_data = []
    model_types = []
    prediction_types = []
    
    for model_name, metrics in time_models.items():
        all_r2_data.append(metrics["R2"])
        model_types.append(model_name.replace("_time", ""))
        prediction_types.append("Time")
    
    for model_name, metrics in cost_models.items():
        all_r2_data.append(metrics["R2"])
        model_types.append(model_name.replace("_cost", ""))
        prediction_types.append("Cost")
    
    # Create grouped bar chart for R²
    df_r2 = pd.DataFrame({
        'Model': model_types,
        'R²': all_r2_data,
        'Prediction Type': prediction_types
    })
    
    sns.barplot(data=df_r2, x='Model', y='R²', hue='Prediction Type', ax=axes[0, 2])
    axes[0, 2].set_title('R² Comparison - All Models')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend(title='Prediction Type')
    
    # 4. MAE Comparison - Time Prediction
    if time_models:
        model_names = list(time_models.keys())
        mae_values = [time_models[model]["MAE"] for model in model_names]
        
        bars = axes[1, 0].bar(model_names, mae_values, color=['skyblue', 'lightcoral'], alpha=0.8)
        axes[1, 0].set_title('Time Prediction - MAE Comparison')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, mae_values):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.4f}', ha='center', va='bottom')
    
    # 5. MAE Comparison - Cost Prediction
    if cost_models:
        model_names = list(cost_models.keys())
        mae_values = [cost_models[model]["MAE"] for model in model_names]
        
        bars = axes[1, 1].bar(model_names, mae_values, color=['lightgreen', 'orange'], alpha=0.8)
        axes[1, 1].set_title('Cost Prediction - MAE Comparison')
        axes[1, 1].set_ylabel('MAE')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, mae_values):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                           f'{value:.2f}', ha='center', va='bottom')
    
    # 6. Overall Performance Summary
    axes[1, 2].axis('off')
    
    # Create summary text
    summary_text = f"""
    MODEL PERFORMANCE SUMMARY
    
    Dataset: {results['project_info']['total_samples']:,} samples
    Training Epochs: {results['summary']['training_epochs']}
    
    TIME PREDICTION (delivery_time_deviation)
    ─────────────────────────────────
    Best Model: {results['model_comparison']['time_prediction']['best_rmse']['model']}
    Best RMSE: {results['model_comparison']['time_prediction']['best_rmse']['value']:.4f}
    Best MAE: {results['model_comparison']['time_prediction']['best_mae']['value']:.4f}
    Best R²: {results['model_comparison']['time_prediction']['best_r2']['value']:.4f}
    
    COST PREDICTION (shipping_costs)
    ─────────────────────────────────
    Best Model: {results['model_comparison']['cost_prediction']['best_rmse']['model']}
    Best RMSE: {results['model_comparison']['cost_prediction']['best_rmse']['value']:.2f}
    Best MAE: {results['model_comparison']['cost_prediction']['best_mae']['value']:.2f}
    Best R²: {results['model_comparison']['cost_prediction']['best_r2']['value']:.4f}
    
    KEY INSIGHTS:
    • TabNet performs better for both tasks
    • Cost prediction has higher R² than time prediction
    • All models trained with 50 epochs
    """
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('outputs/plots/model_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Model performance visualizations saved to outputs/plots/")
    
    # Create individual model performance radar chart
    create_radar_chart(results)
    
def create_radar_chart(results):
    """Create radar chart for model comparison"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), subplot_kw=dict(projection='polar'))
    fig.suptitle('Model Performance Radar Charts', fontsize=16, fontweight='bold')
    
    # Time Prediction Radar Chart
    time_models = results["model_comparison"]["time_prediction"]["all_models"]
    if time_models:
        ax = axes[0]
        
        # Normalize metrics for radar chart (lower is better for RMSE/MAE, higher for R²)
        metrics = ['RMSE', 'MAE', 'R²']
        model_names = list(time_models.keys())
        
        # Create angles for each metric
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles[:-1]), metrics)
        
        # Plot each model
        colors = ['skyblue', 'lightcoral']
        for i, (model_name, model_data) in enumerate(time_models.items()):
            values = [
                1 - (model_data['RMSE'] / max([m['RMSE'] for m in time_models.values()])),  # Normalize RMSE
                1 - (model_data['MAE'] / max([m['MAE'] for m in time_models.values()])),   # Normalize MAE
                model_data['R2']  # R² is already normalized (higher is better)
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name.replace('_time', ''), color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax.set_ylim(0, 1)
        ax.set_title('Time Prediction Models', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # Cost Prediction Radar Chart
    cost_models = results["model_comparison"]["cost_prediction"]["all_models"]
    if cost_models:
        ax = axes[1]
        
        metrics = ['RMSE', 'MAE', 'R²']
        model_names = list(cost_models.keys())
        
        # Create angles for each metric
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles[:-1]), metrics)
        
        # Plot each model
        colors = ['lightgreen', 'orange']
        for i, (model_name, model_data) in enumerate(cost_models.items()):
            values = [
                1 - (model_data['RMSE'] / max([m['RMSE'] for m in cost_models.values()])),  # Normalize RMSE
                1 - (model_data['MAE'] / max([m['MAE'] for m in cost_models.values()])),   # Normalize MAE
                model_data['R2']  # R² is already normalized (higher is better)
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name.replace('_cost', ''), color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax.set_ylim(0, 1)
        ax.set_title('Cost Prediction Models', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig('outputs/plots/model_radar_charts.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Radar charts saved to outputs/plots/")

if __name__ == "__main__":
    create_model_visualizations()
