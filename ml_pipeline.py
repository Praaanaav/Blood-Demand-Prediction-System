"""
Blood Demand Prediction - Machine Learning Pipeline
====================================================
This module handles all ML operations including:
- Synthetic data generation with realistic hospital patterns
- Time-series feature engineering (lags, rolling averages, date features)
- Model training using Random Forest Regression
- Model evaluation and persistence

Author: Blood Demand Prediction System
Purpose: 3rd Year ML Project - Hospital Blood Bank Inventory Planning
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


def generate_historical_data(start_date='2022-01-01', end_date='2024-11-30'):
    """
    Generate synthetic historical blood demand data with realistic patterns.
    
    Patterns included:
    - Base demand with slight upward trend over time
    - Weekly seasonality (higher demand on weekdays)
    - Monthly seasonality (higher demand in winter months)
    - Random noise to simulate real-world variability
    - Occasional spikes to simulate emergencies
    
    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
    
    Returns:
        DataFrame with columns: date, blood_demand
    """
    np.random.seed(42)
    
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    
    base_demand = 50
    trend = np.linspace(0, 15, n_days)
    
    day_of_week = np.array([d.dayofweek for d in dates])
    weekly_pattern = np.where(day_of_week < 5, 10, -5)
    
    month = np.array([d.month for d in dates])
    monthly_pattern = np.where((month >= 11) | (month <= 2), 8, 0)
    monthly_pattern += np.where((month >= 6) & (month <= 8), -3, 0)
    
    noise = np.random.normal(0, 5, n_days)
    
    spikes = np.zeros(n_days)
    spike_indices = np.random.choice(n_days, size=int(n_days * 0.02), replace=False)
    spikes[spike_indices] = np.random.uniform(15, 40, len(spike_indices))
    
    blood_demand = base_demand + trend + weekly_pattern + monthly_pattern + noise + spikes
    blood_demand = np.maximum(blood_demand, 10)
    blood_demand = np.round(blood_demand).astype(int)
    
    df = pd.DataFrame({
        'date': dates,
        'blood_demand': blood_demand
    })
    
    return df


def create_features(df):
    """
    Create time-series features for the ML model.
    
    Features created:
    - Lag features (1, 2, 3, 7, 14 days)
    - Rolling averages (7-day, 14-day, 30-day)
    - Date-based features (day of week, month, is_weekend)
    - Cyclical encoding for periodic patterns
    
    Args:
        df: DataFrame with date and blood_demand columns
    
    Returns:
        DataFrame with all features added
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    for lag in [1, 2, 3, 7, 14]:
        df[f'lag_{lag}'] = df['blood_demand'].shift(lag)
    
    df['rolling_mean_7'] = df['blood_demand'].shift(1).rolling(window=7, min_periods=1).mean()
    df['rolling_mean_14'] = df['blood_demand'].shift(1).rolling(window=14, min_periods=1).mean()
    df['rolling_mean_30'] = df['blood_demand'].shift(1).rolling(window=30, min_periods=1).mean()
    df['rolling_std_7'] = df['blood_demand'].shift(1).rolling(window=7, min_periods=1).std()
    
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['quarter'] = df['date'].dt.quarter
    
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    return df


def prepare_training_data(df):
    """
    Prepare features and target for model training.
    
    Args:
        df: DataFrame with all features
    
    Returns:
        X: Feature matrix
        y: Target vector
        feature_names: List of feature column names
    """
    df = df.dropna()
    
    feature_cols = [
        'lag_1', 'lag_2', 'lag_3', 'lag_7', 'lag_14',
        'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_30', 'rolling_std_7',
        'day_of_week', 'day_of_month', 'month', 'is_weekend', 'quarter',
        'day_sin', 'day_cos', 'month_sin', 'month_cos'
    ]
    
    X = df[feature_cols]
    y = df['blood_demand']
    
    return X, y, feature_cols


def train_model(X, y):
    """
    Train a Random Forest Regression model for blood demand prediction.
    
    Uses time-series aware splitting (no shuffling) to maintain temporal order.
    
    Args:
        X: Feature matrix
        y: Target vector
    
    Returns:
        model: Trained RandomForestRegressor
        metrics: Dictionary with evaluation metrics
        X_test, y_test: Test data for validation
    """
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'mae': round(mean_absolute_error(y_test, y_pred), 2),
        'rmse': round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        'r2': round(r2_score(y_test, y_pred), 4),
        'mape': round(np.mean(np.abs((y_test - y_pred) / y_test)) * 100, 2)
    }
    
    return model, metrics, X_test, y_test


def save_model(model, feature_cols, metrics, filepath='models/blood_demand_model.pkl'):
    """
    Save the trained model and metadata using joblib.
    
    Args:
        model: Trained model
        feature_cols: List of feature column names
        metrics: Dictionary with evaluation metrics
        filepath: Path to save the model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    model_data = {
        'model': model,
        'feature_cols': feature_cols,
        'metrics': metrics,
        'trained_at': datetime.now().isoformat()
    }
    
    joblib.dump(model_data, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath='models/blood_demand_model.pkl'):
    """
    Load a trained model from disk.
    
    Args:
        filepath: Path to the saved model
    
    Returns:
        model_data: Dictionary containing model and metadata
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found at {filepath}. Please train the model first.")
    
    return joblib.load(filepath)


def predict_future_demand(model_data, historical_df, days=14):
    """
    Generate predictions for future blood demand.
    
    Args:
        model_data: Dictionary containing trained model and metadata
        historical_df: DataFrame with historical blood demand data
        days: Number of days to forecast
    
    Returns:
        DataFrame with predictions for each future day
    """
    model = model_data['model']
    feature_cols = model_data['feature_cols']
    
    historical_df = historical_df.copy()
    historical_df['date'] = pd.to_datetime(historical_df['date'])
    historical_df = historical_df.sort_values('date').reset_index(drop=True)
    
    last_date = historical_df['date'].max()
    predictions = []
    
    for i in range(1, days + 1):
        future_date = last_date + timedelta(days=i)
        
        temp_df = historical_df.copy()
        temp_df = pd.concat([temp_df, pd.DataFrame({
            'date': [future_date],
            'blood_demand': [np.nan]
        })], ignore_index=True)
        
        temp_df = create_features(temp_df)
        
        last_row = temp_df.iloc[-1]
        X_pred = pd.DataFrame([last_row[feature_cols].values], columns=feature_cols)
        
        predicted_demand = max(10, round(model.predict(X_pred)[0]))
        
        predictions.append({
            'date': future_date.strftime('%Y-%m-%d'),
            'predicted_demand': int(predicted_demand),
            'day_of_week': future_date.strftime('%A'),
            'confidence': 'high' if i <= 7 else ('medium' if i <= 14 else 'low')
        })
        
        historical_df = pd.concat([historical_df, pd.DataFrame({
            'date': [future_date],
            'blood_demand': [predicted_demand]
        })], ignore_index=True)
    
    return pd.DataFrame(predictions)


def run_full_pipeline():
    """
    Execute the complete ML pipeline:
    1. Generate historical data
    2. Create features
    3. Train model
    4. Evaluate and save
    
    Returns:
        Tuple of (historical_df, model_data, metrics)
    """
    print("=" * 60)
    print("Blood Demand Prediction - ML Pipeline")
    print("=" * 60)
    
    print("\n1. Generating historical blood demand data...")
    historical_df = generate_historical_data()
    print(f"   Generated {len(historical_df)} days of data")
    print(f"   Date range: {historical_df['date'].min()} to {historical_df['date'].max()}")
    print(f"   Average demand: {historical_df['blood_demand'].mean():.1f} units/day")
    
    print("\n2. Creating time-series features...")
    featured_df = create_features(historical_df)
    print(f"   Created {len(featured_df.columns) - 2} features")
    
    print("\n3. Preparing training data...")
    X, y, feature_cols = prepare_training_data(featured_df)
    print(f"   Training samples: {len(X)}")
    
    print("\n4. Training Random Forest model...")
    model, metrics, X_test, y_test = train_model(X, y)
    print("   Training complete!")
    
    print("\n5. Model Evaluation Metrics:")
    print(f"   - MAE (Mean Absolute Error): {metrics['mae']} units")
    print(f"   - RMSE (Root Mean Square Error): {metrics['rmse']} units")
    print(f"   - R² Score: {metrics['r2']}")
    print(f"   - MAPE (Mean Absolute % Error): {metrics['mape']}%")
    
    print("\n6. Saving model...")
    save_model(model, feature_cols, metrics)
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)
    
    return historical_df, {'model': model, 'feature_cols': feature_cols, 'metrics': metrics}, metrics


if __name__ == '__main__':
    historical_df, model_data, metrics = run_full_pipeline()
    
    print("\n\nSample Predictions (Next 7 Days):")
    print("-" * 40)
    predictions = predict_future_demand(model_data, historical_df, days=7)
    print(predictions.to_string(index=False))
