# Blood Demand Prediction System

A machine learning-based web application for hospital blood bank inventory planning. Uses Random Forest Regression with time-series feature engineering to forecast blood demand.

## Project Overview

- **Purpose**: 3rd Year ML Project - Predict future blood demand to optimize hospital blood bank inventory
- **Algorithm**: Random Forest Regressor with 100 estimators
- **Features**: Time-series lag values, rolling averages, cyclical date encoding
- **Frontend**: Interactive dashboard with Chart.js visualizations

## Project Structure

```
/
├── app.py                    # Flask backend API server
├── ml_pipeline.py            # ML pipeline (data generation, training, prediction)
├── models/                   # Trained model storage
│   └── blood_demand_model.pkl
├── static/
│   ├── index.html           # Main frontend page
│   ├── styles.css           # CSS styling
│   └── app.js               # Frontend JavaScript
├── pyproject.toml           # Python dependencies
└── replit.md                # This documentation
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serves the frontend application |
| `/api/historical` | GET | Returns historical blood demand data |
| `/api/predict` | GET | Returns N-day forecast predictions |
| `/api/metrics` | GET | Returns model performance metrics |
| `/api/retrain` | POST | Retrains the ML model |
| `/api/health` | GET | Health check endpoint |

## ML Features

The model uses 18 engineered features:
- **Lag Features**: 1, 2, 3, 7, 14 day lags
- **Rolling Statistics**: 7, 14, 30 day rolling means and 7-day std
- **Date Features**: Day of week, day of month, month, quarter, weekend flag
- **Cyclical Encoding**: Sine/cosine encoding for day of week and month

## Running the Application

The Flask server runs on port 5000. On startup, it will:
1. Attempt to load an existing trained model
2. If no model exists, automatically train a new one with simulated data
3. Serve the frontend and API endpoints

## Model Performance

Typical metrics after training:
- MAE: ~5 units
- RMSE: ~7 units  
- R² Score: ~0.55
- MAPE: ~7%

## Development Notes

- Uses synthetic data generation with realistic hospital patterns
- Time-series aware train/test split (80/20, no shuffling)
- Model persisted using joblib for fast loading
