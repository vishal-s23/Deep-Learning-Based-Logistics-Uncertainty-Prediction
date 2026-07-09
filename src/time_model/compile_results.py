import json
import os
from datetime import datetime

def compile_all_results():
    """Compile all model results into a comprehensive JSON file"""
    
    print("Compiling all model results...")
    
    # Initialize comprehensive results
    comprehensive_results = {
        "project_info": {
            "project_name": "Logistics Prediction Models",
            "dataset": "logistics_dataset.csv",
            "total_samples": 32065,
            "total_features": 26,
            "compilation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "models": {
            "time_prediction": {},
            "cost_prediction": {}
        },
        "model_comparison": {
            "time_prediction": {},
            "cost_prediction": {}
        },
        "summary": {}
    }
    
    # Load individual results
    result_files = {
        "ann_time": "outputs/ann_time_results.json",
        "tabnet_time": "outputs/tabnet_time_results.json", 
        "ann_cost": "outputs/ann_cost_results.json",
        "tabnet_cost": "outputs/tabnet_cost_results.json"
    }
    
    # Load all results
    for model_name, filepath in result_files.items():
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                results = json.load(f)
                
                if "time" in model_name:
                    comprehensive_results["models"]["time_prediction"][model_name] = results
                elif "cost" in model_name:
                    comprehensive_results["models"]["cost_prediction"][model_name] = results
    
    # Create model comparisons
    print("Creating model comparisons...")
    
    # Time prediction comparison
    time_models = comprehensive_results["models"]["time_prediction"]
    if time_models:
        time_comparison = {
            "best_rmse": {"model": "", "value": float('inf')},
            "best_mae": {"model": "", "value": float('inf')},
            "best_r2": {"model": "", "value": float('-inf')},
            "all_models": {}
        }
        
        for model_name, results in time_models.items():
            model_key = list(results.keys())[0]  # Get the actual model key
            model_data = results[model_key]
            
            time_comparison["all_models"][model_name] = {
                "RMSE": model_data["RMSE"],
                "MAE": model_data["MAE"],
                "R2": model_data["R2"]
            }
            
            # Update best metrics
            if model_data["RMSE"] < time_comparison["best_rmse"]["value"]:
                time_comparison["best_rmse"]["model"] = model_name
                time_comparison["best_rmse"]["value"] = model_data["RMSE"]
                
            if model_data["MAE"] < time_comparison["best_mae"]["value"]:
                time_comparison["best_mae"]["model"] = model_name
                time_comparison["best_mae"]["value"] = model_data["MAE"]
                
            if model_data["R2"] > time_comparison["best_r2"]["value"]:
                time_comparison["best_r2"]["model"] = model_name
                time_comparison["best_r2"]["value"] = model_data["R2"]
        
        comprehensive_results["model_comparison"]["time_prediction"] = time_comparison
    
    # Cost prediction comparison
    cost_models = comprehensive_results["models"]["cost_prediction"]
    if cost_models:
        cost_comparison = {
            "best_rmse": {"model": "", "value": float('inf')},
            "best_mae": {"model": "", "value": float('inf')},
            "best_r2": {"model": "", "value": float('-inf')},
            "all_models": {}
        }
        
        for model_name, results in cost_models.items():
            model_key = list(results.keys())[0]  # Get the actual model key
            model_data = results[model_key]
            
            cost_comparison["all_models"][model_name] = {
                "RMSE": model_data["RMSE"],
                "MAE": model_data["MAE"],
                "R2": model_data["R2"]
            }
            
            # Update best metrics
            if model_data["RMSE"] < cost_comparison["best_rmse"]["value"]:
                cost_comparison["best_rmse"]["model"] = model_name
                cost_comparison["best_rmse"]["value"] = model_data["RMSE"]
                
            if model_data["MAE"] < cost_comparison["best_mae"]["value"]:
                cost_comparison["best_mae"]["model"] = model_name
                cost_comparison["best_mae"]["value"] = model_data["MAE"]
                
            if model_data["R2"] > cost_comparison["best_r2"]["value"]:
                cost_comparison["best_r2"]["model"] = model_name
                cost_comparison["best_r2"]["value"] = model_data["R2"]
        
        comprehensive_results["model_comparison"]["cost_prediction"] = cost_comparison
    
    # Create summary
    print("Creating summary...")
    summary = {
        "total_models_trained": len(result_files),
        "time_prediction_models": len(time_models),
        "cost_prediction_models": len(cost_models),
        "best_time_model": comprehensive_results["model_comparison"]["time_prediction"]["best_rmse"]["model"] if time_models else "N/A",
        "best_cost_model": comprehensive_results["model_comparison"]["cost_prediction"]["best_rmse"]["model"] if cost_models else "N/A",
        "training_epochs": 50,
        "key_findings": []
    }
    
    # Add key findings
    if time_models:
        best_time_r2 = comprehensive_results["model_comparison"]["time_prediction"]["best_r2"]["value"]
        summary["key_findings"].append(f"Best time prediction R²: {best_time_r2:.4f}")
        
    if cost_models:
        best_cost_r2 = comprehensive_results["model_comparison"]["cost_prediction"]["best_r2"]["value"]
        summary["key_findings"].append(f"Best cost prediction R²: {best_cost_r2:.4f}")
    
    comprehensive_results["summary"] = summary
    
    # Save comprehensive results
    output_file = 'outputs/comprehensive_model_results.json'
    with open(output_file, 'w') as f:
        json.dump(comprehensive_results, f, indent=4)
    
    print(f"Comprehensive results saved to {output_file}")
    
    # Print summary
    print("\n" + "="*50)
    print("MODEL TRAINING SUMMARY")
    print("="*50)
    print(f"Total models trained: {summary['total_models_trained']}")
    print(f"Time prediction models: {summary['time_prediction_models']}")
    print(f"Cost prediction models: {summary['cost_prediction_models']}")
    print(f"Best time model: {summary['best_time_model']}")
    print(f"Best cost model: {summary['best_cost_model']}")
    print("\nKey Findings:")
    for finding in summary["key_findings"]:
        print(f"  • {finding}")
    print("="*50)
    
    return comprehensive_results

if __name__ == "__main__":
    compile_all_results()
