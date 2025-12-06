"""
Blood Demand Prediction - Flask Backend API
============================================
REST API server for blood demand predictions.

Endpoints:
- GET / : Serves the main frontend application
- GET /api/historical : Returns historical blood demand data
- GET /api/predict?days=N : Returns N-day forecast predictions
- GET /api/metrics : Returns model performance metrics
- POST /api/retrain : Retrains the ML model

Author: Blood Demand Prediction System
Purpose: 3rd Year ML Project - Hospital Blood Bank Inventory Planning
"""

import os
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
from datetime import datetime

from ml_pipeline import (
    generate_historical_data,
    create_features,
    prepare_training_data,
    train_model,
    save_model,
    load_model,
    predict_future_demand,
    run_full_pipeline
)

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

app.config['SECRET_KEY'] = os.environ.get('SESSION_SECRET', 'dev-secret-key')

MODEL_PATH = 'models/blood_demand_model.pkl'
HISTORICAL_DATA = None
MODEL_DATA = None


def initialize_system():
    """Initialize the ML model and historical data on startup."""
    global HISTORICAL_DATA, MODEL_DATA
    
    try:
        MODEL_DATA = load_model(MODEL_PATH)
        HISTORICAL_DATA = generate_historical_data()
        print("Loaded existing model from disk.")
    except FileNotFoundError:
        print("No existing model found. Training new model...")
        HISTORICAL_DATA, MODEL_DATA, _ = run_full_pipeline()
        print("Model trained and saved successfully.")


@app.route('/')
def serve_frontend():
    """Serve the main frontend application."""
    return send_from_directory('static', 'index.html')


@app.route('/api/historical')
def get_historical_data():
    """
    Get historical blood demand data.
    
    Query Parameters:
        days (int): Number of recent days to return (default: 90)
    
    Returns:
        JSON array of historical data points with date and demand
    """
    global HISTORICAL_DATA
    
    if HISTORICAL_DATA is None:
        initialize_system()
    
    days = request.args.get('days', default=90, type=int)
    days = min(max(days, 7), len(HISTORICAL_DATA))
    
    recent_data = HISTORICAL_DATA.tail(days).copy()
    recent_data['date'] = recent_data['date'].dt.strftime('%Y-%m-%d')
    
    result = {
        'data': recent_data.to_dict(orient='records'),
        'summary': {
            'total_days': len(recent_data),
            'avg_demand': round(recent_data['blood_demand'].mean(), 1),
            'max_demand': int(recent_data['blood_demand'].max()),
            'min_demand': int(recent_data['blood_demand'].min()),
            'std_demand': round(recent_data['blood_demand'].std(), 1)
        }
    }
    
    return jsonify(result)


@app.route('/api/predict')
def get_predictions():
    """
    Get blood demand predictions for future days.
    
    Query Parameters:
        days (int): Number of days to forecast (default: 14, max: 30)
    
    Returns:
        JSON object with predictions and analytics
    """
    global HISTORICAL_DATA, MODEL_DATA
    
    if MODEL_DATA is None or HISTORICAL_DATA is None:
        initialize_system()
    
    days = request.args.get('days', default=14, type=int)
    days = min(max(days, 1), 30)
    
    predictions_df = predict_future_demand(MODEL_DATA, HISTORICAL_DATA, days=days)
    predictions = predictions_df.to_dict(orient='records')
    
    demands = [p['predicted_demand'] for p in predictions]
    peak_day = predictions_df.loc[predictions_df['predicted_demand'].idxmax()]
    
    analytics = {
        'total_predicted_demand': sum(demands),
        'avg_daily_demand': round(sum(demands) / len(demands), 1),
        'peak_demand': int(max(demands)),
        'peak_day': peak_day['date'],
        'min_demand': int(min(demands)),
        'trend': 'increasing' if demands[-1] > demands[0] else 'decreasing' if demands[-1] < demands[0] else 'stable'
    }
    
    return jsonify({
        'predictions': predictions,
        'analytics': analytics,
        'forecast_days': days,
        'generated_at': datetime.now().isoformat()
    })


@app.route('/api/metrics')
def get_model_metrics():
    """
    Get the trained model's performance metrics.
    
    Returns:
        JSON object with MAE, RMSE, R², and MAPE scores
    """
    global MODEL_DATA
    
    if MODEL_DATA is None:
        initialize_system()
    
    metrics = MODEL_DATA.get('metrics', {})
    
    return jsonify({
        'metrics': {
            'mae': metrics.get('mae', 'N/A'),
            'rmse': metrics.get('rmse', 'N/A'),
            'r2_score': metrics.get('r2', 'N/A'),
            'mape': metrics.get('mape', 'N/A')
        },
        'model_info': {
            'algorithm': 'Random Forest Regressor',
            'features_used': len(MODEL_DATA.get('feature_cols', [])),
            'trained_at': MODEL_DATA.get('trained_at', 'Unknown')
        }
    })


@app.route('/api/retrain', methods=['POST'])
def retrain_model():
    """
    Retrain the ML model with fresh data.
    
    Returns:
        JSON object with new model metrics and status
    """
    global HISTORICAL_DATA, MODEL_DATA
    
    try:
        HISTORICAL_DATA, MODEL_DATA, metrics = run_full_pipeline()
        
        return jsonify({
            'status': 'success',
            'message': 'Model retrained successfully',
            'metrics': metrics
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': MODEL_DATA is not None,
        'data_loaded': HISTORICAL_DATA is not None
    })


with app.app_context():
    initialize_system()


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
