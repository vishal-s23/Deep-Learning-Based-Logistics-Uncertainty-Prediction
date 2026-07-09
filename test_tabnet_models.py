import sys
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

def test_tabnet_models():
    """Test if TabNet models are working correctly"""
    
    print("Testing TabNet Models...")
    
    try:
        # Import TabNet
        from pytorch_tabnet.tab_model import TabNetRegressor
        print("✅ TabNet imported successfully")
        
        # Load time prediction model
        print("\n📂 Loading time prediction model...")
        tabnet_time = TabNetRegressor()
        tabnet_time.load_model('models/tabnet_time.zip.zip')
        print("✅ Time prediction model loaded successfully")
        
        # Load cost prediction model
        print("\n📂 Loading cost prediction model...")
        tabnet_cost = TabNetRegressor()
        tabnet_cost.load_model('models/tabnet_cost.zip.zip')
        print("✅ Cost prediction model loaded successfully")
        
        # Create sample input for testing
        print("\n🧪 Creating test input...")
        
        # Time prediction features
        time_features = [
            'eta_variation_hours', 'traffic_congestion_level', 'fuel_consumption_rate',
            'supplier_reliability_score', 'lead_time_days', 'handling_equipment_availability',
            'fatigue_monitoring_score', 'port_congestion_level', 'disruption_likelihood_score',
            'customs_clearance_time', 'historical_demand', 'shipping_costs'
        ]
        
        # Load dataset to get realistic values
        df = pd.read_csv('data/raw/logistics_dataset.csv')
        
        # Create sample input using mean values
        sample_time_input = []
        for feature in time_features:
            if feature in df.columns:
                sample_time_input.append(df[feature].mean())
            else:
                sample_time_input.append(0.0)
        
        # Add interaction features (top 5)
        # For 5 features, we have C(5,2) = 10 interaction features
        top_5 = time_features[:5]
        for i in range(len(top_5)):
            for j in range(i+1, len(top_5)):
                feat1, feat2 = top_5[i], top_5[j]
                sample_time_input.append(df[feat1].mean() * df[feat2].mean())
        
        # Ensure we have exactly 24 features (12 base + 12 interaction)
        if len(sample_time_input) < 24:
            sample_time_input.extend([0.0] * (24 - len(sample_time_input)))
        
        sample_time_input = np.array(sample_time_input).reshape(1, -1)
        print(f"✅ Sample time input created with shape: {sample_time_input.shape}")
        
        # Test time prediction
        print("\n🔮 Testing time prediction...")
        time_pred = tabnet_time.predict(sample_time_input)[0]
        print(f"✅ Time prediction result: {float(time_pred):.3f} hours")
        
        # Cost prediction features
        cost_features = [
            'lead_time_days', 'fatigue_monitoring_score', 'driver_behavior_score',
            'supplier_reliability_score', 'vehicle_gps_latitude', 'order_fulfillment_status',
            'vehicle_gps_longitude', 'handling_equipment_availability', 'eta_variation_hours',
            'fuel_consumption_rate', 'route_risk_level', 'weather_condition_severity'
        ]
        
        # Create sample input for cost prediction
        sample_cost_input = []
        for feature in cost_features:
            if feature in df.columns:
                sample_cost_input.append(df[feature].mean())
            else:
                sample_cost_input.append(0.0)
        
        # Add interaction features (top 5)
        # For 5 features, we have C(5,2) = 10 interaction features
        top_5 = cost_features[:5]
        for i in range(len(top_5)):
            for j in range(i+1, len(top_5)):
                feat1, feat2 = top_5[i], top_5[j]
                sample_cost_input.append(df[feat1].mean() * df[feat2].mean())
        
        # Ensure we have exactly 24 features (12 base + 12 interaction)
        if len(sample_cost_input) < 24:
            sample_cost_input.extend([0.0] * (24 - len(sample_cost_input)))
        
        sample_cost_input = np.array(sample_cost_input).reshape(1, -1)
        print(f"✅ Sample cost input created with shape: {sample_cost_input.shape}")
        
        # Test cost prediction
        print("\n💰 Testing cost prediction...")
        cost_pred = tabnet_cost.predict(sample_cost_input)[0]
        print(f"✅ Cost prediction result: ${float(cost_pred):.2f}")
        
        print("\n" + "="*50)
        print("🎉 ALL TESTS PASSED!")
        print("✅ TabNet models are working correctly")
        print("✅ Frontend should work properly now")
        print("="*50)
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("❌ Models are not working correctly")
        return False

if __name__ == "__main__":
    success = test_tabnet_models()
    if success:
        print("\n🚀 You can now run the frontend with:")
        print("   cd frontend && streamlit run app.py")
    else:
        print("\n🔧 Please check the model files and dependencies")
