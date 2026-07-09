import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Set page config
st.set_page_config(
    page_title="Logistics Prediction System",
    page_icon="",
    layout="wide"
)

# Load TabNet models and scalers
@st.cache_resource
def load_tabnet_models():
    """Load TabNet models and scalers"""
    models = {}
    
    try:
        # Load TabNet models
        from pytorch_tabnet.tab_model import TabNetRegressor, TabNetClassifier
        
        # Load time prediction model
        models['tabnet_time'] = TabNetRegressor()
        models['tabnet_time'].load_model('../models/tabnet_time.zip.zip')
        
        # Load cost prediction model
        models['tabnet_cost'] = TabNetRegressor()
        models['tabnet_cost'].load_model('../models/tabnet_cost.zip.zip')
        
        # Load risk prediction model
        models['tabnet_risk'] = TabNetClassifier()
        models['tabnet_risk'].load_model('../models/tabnet_risk.zip.zip')
        
        # Load risk label encoder
        import pickle
        with open('../models/risk_label_encoder.pkl', 'rb') as f:
            models['risk_label_encoder'] = pickle.load(f)
        
        # Load risk class names
        with open('../models/risk_class_names.json', 'r') as f:
            models['risk_class_names'] = json.load(f)
        
        st.success("✅ TabNet models loaded successfully!")
        
    except Exception as e:
        st.error(f"❌ Error loading TabNet models: {str(e)}")
        return None
    
    return models

@st.cache_resource
def load_feature_info():
    """Load feature information from EDA results"""
    try:
        with open('../outputs/eda_results_20260223_111704.json', 'r') as f:
            eda_results = json.load(f)
        
        # Load original dataset to get min/max values
        df = pd.read_csv('../data/raw/logistics_dataset.csv')
        
        feature_ranges = {}
        
        # Time prediction features
        time_features = [
            'eta_variation_hours', 'traffic_congestion_level', 'fuel_consumption_rate',
            'supplier_reliability_score', 'lead_time_days', 'handling_equipment_availability',
            'fatigue_monitoring_score', 'port_congestion_level', 'disruption_likelihood_score',
            'customs_clearance_time', 'historical_demand', 'shipping_costs'
        ]
        
        # Cost prediction features
        cost_features = [
            'lead_time_days', 'fatigue_monitoring_score', 'driver_behavior_score',
            'supplier_reliability_score', 'vehicle_gps_latitude', 'order_fulfillment_status',
            'vehicle_gps_longitude', 'handling_equipment_availability', 'eta_variation_hours',
            'fuel_consumption_rate', 'route_risk_level', 'weather_condition_severity'
        ]
        
        # Risk prediction features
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
        
        # Get ranges for all features
        all_features = list(set(time_features + cost_features + risk_features))
        for feature in all_features:
            if feature in df.columns:
                feature_ranges[feature] = {
                    'min': float(df[feature].min()),
                    'max': float(df[feature].max()),
                    'mean': float(df[feature].mean()),
                    'std': float(df[feature].std())
                }
        
        return feature_ranges, time_features, cost_features, risk_features
    except Exception as e:
        st.error(f"Error loading feature info: {str(e)}")
        return {}, [], []

def create_input_sliders(features_dict, feature_list):
    """Create input sliders for specified features"""
    inputs = {}
    
    for feature_name in feature_list:
        if feature_name in features_dict:
            feature_info = features_dict[feature_name]
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                value = st.slider(
                    feature_name.replace('_', ' ').title(),
                    min_value=feature_info['min'],
                    max_value=feature_info['max'],
                    value=feature_info['mean'],
                    step=feature_info['std']/10
                )
            
            with col2:
                st.write(f"**{value:.3f}**")
            
            inputs[feature_name] = value
    
    return inputs

def prepare_features_for_prediction(inputs, prediction_type, time_features, cost_features, risk_features):
    """Prepare features for TabNet model prediction"""
    
    if prediction_type == 'time':
        base_features = time_features
    elif prediction_type == 'cost':
        base_features = cost_features
    else:  # risk
        base_features = risk_features
    
    # Create feature vector
    feature_vector = []
    for feature in base_features:
        if feature in inputs:
            feature_vector.append(inputs[feature])
        else:
            # Use default values if feature not in inputs
            feature_vector.append(0.0)
    
    # Add interaction features (top 5 features)
    # For 5 features, we have C(5,2) = 10 interaction features
    if len(base_features) >= 5:
        top_5 = base_features[:5]
        for i in range(len(top_5)):
            for j in range(i+1, len(top_5)):
                feat1, feat2 = top_5[i], top_5[j]
                if feat1 in inputs and feat2 in inputs:
                    feature_vector.append(inputs[feat1] * inputs[feat2])
                else:
                    feature_vector.append(0.0)
    
    # Ensure we have exactly the right number of features for each model
    if prediction_type == 'time' and len(feature_vector) < 24:
        # Pad with zeros if needed
        feature_vector.extend([0.0] * (24 - len(feature_vector)))
    elif prediction_type == 'cost' and len(feature_vector) < 24:
        # Pad with zeros if needed
        feature_vector.extend([0.0] * (24 - len(feature_vector)))
    elif prediction_type == 'risk' and len(feature_vector) < 33:
        # Risk model expects 33 features (23 base + 10 interaction)
        feature_vector.extend([0.0] * (33 - len(feature_vector)))
    
    return np.array(feature_vector).reshape(1, -1)

def make_tabnet_prediction(model, features):
    """Make prediction using TabNet model"""
    try:
        prediction = model.predict(features)[0]
        return float(prediction)
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

def make_tabnet_risk_prediction(model, features, label_encoder):
    """Make risk prediction using TabNet model"""
    try:
        prediction = model.predict(features)[0]
        # Convert back to original label
        risk_label = label_encoder.inverse_transform([prediction])[0]
        return risk_label
    except Exception as e:
        st.error(f"Risk prediction error: {str(e)}")
        return None

def main():
    st.title("🚚 Logistics Prediction System")
    st.markdown("### TabNet-Powered Time, Cost & Risk Prediction")
    st.markdown("---")
    
    # Load models
    models = load_tabnet_models()
    if models is None:
        st.stop()
    
    feature_ranges, time_features, cost_features, risk_features = load_feature_info()
    if not feature_ranges:
        st.stop()
    
    # Sidebar for prediction type selection
    st.sidebar.header("Prediction Configuration")
    
    prediction_type = st.sidebar.selectbox(
        "Select Prediction Type",
        ["Time Prediction", "Cost Prediction", "Risk Prediction"]
    )
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Input Parameters")
        st.markdown("Adjust the sliders to set the input parameters for prediction:")
        
        if prediction_type == "Time Prediction":
            st.info("🕐 **Time Prediction**: Predicting delivery time deviation (in hours)")
            inputs = create_input_sliders(feature_ranges, time_features)
        elif prediction_type == "Cost Prediction":
            st.info("💰 **Cost Prediction**: Predicting shipping costs (in dollars)")
            inputs = create_input_sliders(feature_ranges, cost_features)
        else:
            st.info("⚠️ **Risk Prediction**: Predicting logistics risk level")
            inputs = create_input_sliders(feature_ranges, risk_features)
    
    with col2:
        st.header("Prediction Results")
        
        if st.button("🔮 Make Prediction", type="primary"):
            # Prepare features
            if prediction_type == "Time Prediction":
                pred_type = 'time'
            elif prediction_type == "Cost Prediction":
                pred_type = 'cost'
            else:
                pred_type = 'risk'
            
            features = prepare_features_for_prediction(inputs, pred_type, time_features, cost_features, risk_features)
            
            # Make prediction using TabNet
            model_key = f'tabnet_{pred_type}'
            
            if model_key in models:
                if pred_type == 'risk':
                    prediction = make_tabnet_risk_prediction(models[model_key], features, models['risk_label_encoder'])
                    
                    if prediction is not None:
                        st.success("✅ Risk prediction completed!")
                        
                        # Display risk level with appropriate styling
                        if prediction == "High Risk":
                            st.error(f"⚠️ **Risk Level**: {prediction}")
                            st.warning("High risk detected! Take immediate action.")
                        elif prediction == "Moderate Risk":
                            st.warning(f"⚠️ **Risk Level**: {prediction}")
                            st.info("Moderate risk. Monitor closely.")
                        else:
                            st.success(f"✅ **Risk Level**: {prediction}")
                            st.info("Low risk. Operations normal.")
                        
                else:
                    prediction = make_tabnet_prediction(models[model_key], features)
                    
                    if prediction is not None:
                        st.success("✅ Prediction completed!")
                        
                        if pred_type == 'time':
                            st.metric(
                                "🕐 Delivery Time Deviation",
                                f"{prediction:.3f} hours",
                                delta=None
                            )
                            
                            # Add interpretation
                            if prediction > 5:
                                st.warning("⚠️ High delay expected")
                            elif prediction > 2:
                                st.info("ℹ️ Moderate delay expected")
                            else:
                                st.success("✅ Low delay expected")
                                
                        else:  # cost
                            st.metric(
                                "💰 Shipping Cost",
                                f"${prediction:.2f}",
                                delta=None
                            )
                            
                            # Add interpretation
                            if prediction > 500:
                                st.warning("⚠️ High shipping cost")
                            elif prediction > 300:
                                st.info("ℹ️ Moderate shipping cost")
                            else:
                                st.success("✅ Low shipping cost")
                    else:
                        st.error("❌ Prediction failed")
            else:
                st.error(f"❌ Model {model_key} not available")
    
    # Model information
    st.markdown("---")
    st.header("TabNet Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Model Performance")
        try:
            if prediction_type == "Risk Prediction":
                # Load risk results
                with open('../outputs/tabnet_risk_results.json', 'r') as f:
                    results = json.load(f)
                
                model_data = results['TabNet_Risk']
                st.write(f"**Model**: TabNet")
                st.write(f"**Accuracy**: {model_data['Accuracy']:.4f}")
                st.write(f"**Training Epochs**: {model_data['epochs']}")
                st.write(f"**Risk Classes**: {', '.join(model_data['class_names'])}")
            else:
                # Load time/cost results
                with open('../outputs/comprehensive_model_results.json', 'r') as f:
                    results = json.load(f)
                
                pred_type = 'time_prediction' if prediction_type == "Time Prediction" else 'cost_prediction'
                comparison = results['model_comparison'][pred_type]
                
                st.write(f"**Model**: TabNet")
                st.write(f"**RMSE**: {comparison['best_rmse']['value']:.4f}")
                st.write(f"**R²**: {comparison['best_r2']['value']:.4f}")
                st.write(f"**Training Epochs**: 50")
            
        except:
            st.write("Model performance data not available.")
    
    with col2:
        st.subheader("🔍 Key Features")
        try:
            if prediction_type == "Risk Prediction":
                # Show risk-specific features
                key_risk_features = [
                    'disruption_likelihood_score', 'delay_probability', 'route_risk_level',
                    'weather_condition_severity', 'traffic_congestion_level', 'driver_behavior_score'
                ]
                for i, feature in enumerate(key_risk_features, 1):
                    st.write(f"{i}. {feature.replace('_', ' ').title()}")
            else:
                # Load EDA results for time/cost
                with open('../outputs/eda_results_20260223_111704.json', 'r') as f:
                    eda_results = json.load(f)
                
                pred_type = 'time_prediction' if prediction_type == "Time Prediction" else 'cost_prediction'
                importance = eda_results['feature_importance'][pred_type]
                
                # Show top 5 features
                top_features = list(importance.keys())[:5]
                for i, feature in enumerate(top_features, 1):
                    st.write(f"{i}. {feature.replace('_', ' ').title()}")
                
        except:
            st.write("Feature importance data not available.")
    
    # Additional information
    st.markdown("---")
    st.markdown("""
    ###  About TabNet
    TabNet (Tabular Network) is an attention-based deep learning model designed specifically for tabular data. 
    It uses sequential attention to select features and outperforms traditional neural networks on structured data.
    
    **Key Advantages:**
    -  Interpretable feature selection
    -  High performance on tabular data
    -  Automatic feature learning
    -  Efficient training and inference
    """)

if __name__ == "__main__":
    main()
