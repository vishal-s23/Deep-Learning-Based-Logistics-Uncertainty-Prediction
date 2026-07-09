# Deep Learning Based Logistics Uncertainty Prediction in Automotive Manufacturing

A comprehensive machine learning system for predicting delivery time deviations, shipping costs, and risk levels in automotive manufacturing logistics operations using ANN and TabNet models.

## 🚀 Project Overview

This project implements and compares two deep learning approaches (ANN and TabNet) for three key logistics prediction tasks in automotive manufacturing:
- **Time Prediction**: Predicting delivery time deviations
- **Cost Prediction**: Predicting shipping costs
- **Risk Prediction**: Classifying logistics risk levels (High/Moderate/Low)

## 📊 Dataset

- **Dataset**: `logistics_dataset.csv`
- **Samples**: 32,065 records
- **Features**: 26 logistics-related features including:
  - Vehicle GPS coordinates
  - Fuel consumption rates
  - Traffic congestion levels
  - Weather conditions
  - Port congestion
  - Driver behavior metrics
  - And more...

## 🏗️ Project Structure

```
Deep-Learning-Based-Logistics-Uncertainty-Prediction/
├── data/
│   └── raw/
│       └── logistics_dataset.csv
├── src/
│   ├── common/
│   │   └── utils.py              # Utility functions
│   └── time_model/
│       ├── eda.py                # Exploratory Data Analysis
│       ├── preprocess.py         # Data preprocessing
│       ├── train_ann_time.py     # ANN training for time prediction
│       ├── train_tabnet_time.py  # TabNet training for time prediction
│       ├── train_ann_cost.py     # ANN training for cost prediction
│       ├── train_tabnet_cost.py  # TabNet training for cost prediction
│       ├── train_ann_risk.py     # ANN training for risk prediction
│       ├── train_tabnet_risk.py  # TabNet training for risk prediction
│       ├── compile_results.py    # Results compilation
│       └── visualize_results.py  # Result visualizations
├── models/                       # Trained models
├── outputs/                      # Results and visualizations
├── frontend/
│   ├── app.py                    # Streamlit frontend application
│   └── requirements.txt          # Frontend dependencies
└── README.md
```

## 🛠️ Installation

1. Ensure you have Python installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the scripts in the following order:

1. **Train ANN Model**:
   ```bash
   python src/time_model/train_ann.py
   ```
   This script loads data, preprocesses it, trains the ANN model, and saves the model and scaler.

2. **Train TabNet Model**:
   ```bash
   python src/time_model/train_tabnet.py
   ```
   This script trains the TabNet regressor and saves the model.

3. **Evaluate and Compare**:
   ```bash
   python src/time_model/evaluate.py
   ```
   This script loads both trained models, evaluates them on the test set, generates comparison plots in `outputs/plots/`, and saves metrics to `outputs/metrics/time_results.json`.

## Features Used

- **Direct Features**: `traffic_congestion_level`, `weather_condition_severity`, `route_risk_level`, `loading_unloading_time`, etc.
- **Engineered Features**: `delay_pressure`, `route_stress`, `port_delay_effect`, `risk_load`, `geo_intensity`.

## Results

Check `outputs/metrics/time_results.json` for RMSE, MAE, and R2 scores after running the evaluation.
Visualizations are available in `outputs/plots/`.
