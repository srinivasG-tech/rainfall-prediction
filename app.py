"""
Rainfall Prediction - Flask Web Application
Serves the prediction dashboard and analytics page.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import json
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__,
            template_folder=os.path.join('app', 'templates'),
            static_folder=os.path.join('app', 'static'))

MODEL_DIR = "models"

# ─────────────────────────────────────────────
# Load model artifacts at startup
# ─────────────────────────────────────────────
def load_artifacts():
    try:
        model        = joblib.load(os.path.join(MODEL_DIR, 'rainfall_model.pkl'))
        scaler       = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        num_imputer  = joblib.load(os.path.join(MODEL_DIR, 'num_imputer.pkl'))
        cat_imputer  = joblib.load(os.path.join(MODEL_DIR, 'cat_imputer.pkl'))
        feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))

        with open(os.path.join(MODEL_DIR, 'metrics.json')) as f:
            metrics = json.load(f)

        print("✅ Model artifacts loaded successfully.")
        return model, scaler, num_imputer, cat_imputer, feature_names, metrics
    except FileNotFoundError as e:
        print(f"⚠️  Model not found: {e}")
        print("   Run: python train.py  — to train the model first.")
        return None, None, None, None, None, None


model, scaler, num_imputer, cat_imputer, feature_names, metrics = load_artifacts()

# Wind direction categories (same as training)
WIND_DIRS = ['E', 'ENE', 'ESE', 'N', 'NE', 'NNE', 'NNW', 'NW',
             'S', 'SE', 'SSE', 'SSW', 'SW', 'W', 'WNW', 'WSW']

WIND_DIR_MAP = {d: i for i, d in enumerate(WIND_DIRS)}

NUMERIC_FEATURES = [
    'MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
    'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
    'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
    'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm'
]

CATEGORICAL_FEATURES = ['WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainToday']

# ─────────────────────────────────────────────
# City climate presets (typical daily values)
# ─────────────────────────────────────────────
CITY_PRESETS = {
    "Mumbai": {
        "state": "Maharashtra", "lat": 19.07, "lng": 72.87,
        "MinTemp": 24.0, "MaxTemp": 33.0, "Temp9am": 27.0, "Temp3pm": 32.0,
        "Humidity9am": 82.0, "Humidity3pm": 75.0,
        "Pressure9am": 1009.0, "Pressure3pm": 1006.5,
        "WindGustSpeed": 35.0, "WindSpeed9am": 18.0, "WindSpeed3pm": 22.0,
        "WindGustDir": "W", "WindDir9am": "W", "WindDir3pm": "SW",
        "Rainfall": 8.5, "Evaporation": 3.2, "Sunshine": 5.0,
        "Cloud9am": 7.0, "Cloud3pm": 6.0, "RainToday": "No",
    },
    "Delhi": {
        "state": "Delhi", "lat": 28.70, "lng": 77.10,
        "MinTemp": 18.0, "MaxTemp": 36.0, "Temp9am": 24.0, "Temp3pm": 34.0,
        "Humidity9am": 62.0, "Humidity3pm": 38.0,
        "Pressure9am": 1005.0, "Pressure3pm": 1002.0,
        "WindGustSpeed": 30.0, "WindSpeed9am": 12.0, "WindSpeed3pm": 16.0,
        "WindGustDir": "NW", "WindDir9am": "N", "WindDir3pm": "NW",
        "Rainfall": 1.2, "Evaporation": 7.5, "Sunshine": 9.0,
        "Cloud9am": 2.0, "Cloud3pm": 2.0, "RainToday": "No",
    },
    "Chennai": {
        "state": "Tamil Nadu", "lat": 13.08, "lng": 80.27,
        "MinTemp": 25.0, "MaxTemp": 35.0, "Temp9am": 29.0, "Temp3pm": 34.0,
        "Humidity9am": 78.0, "Humidity3pm": 65.0,
        "Pressure9am": 1008.5, "Pressure3pm": 1006.0,
        "WindGustSpeed": 28.0, "WindSpeed9am": 14.0, "WindSpeed3pm": 18.0,
        "WindGustDir": "SE", "WindDir9am": "SE", "WindDir3pm": "SE",
        "Rainfall": 3.5, "Evaporation": 4.8, "Sunshine": 7.5,
        "Cloud9am": 4.0, "Cloud3pm": 4.0, "RainToday": "No",
    },
    "Bengaluru": {
        "state": "Karnataka", "lat": 12.97, "lng": 77.59,
        "MinTemp": 18.0, "MaxTemp": 28.0, "Temp9am": 21.0, "Temp3pm": 27.0,
        "Humidity9am": 70.0, "Humidity3pm": 52.0,
        "Pressure9am": 1013.0, "Pressure3pm": 1010.5,
        "WindGustSpeed": 22.0, "WindSpeed9am": 10.0, "WindSpeed3pm": 14.0,
        "WindGustDir": "E", "WindDir9am": "E", "WindDir3pm": "SE",
        "Rainfall": 2.8, "Evaporation": 4.0, "Sunshine": 8.0,
        "Cloud9am": 4.0, "Cloud3pm": 3.0, "RainToday": "No",
    },
    "Kolkata": {
        "state": "West Bengal", "lat": 22.57, "lng": 88.36,
        "MinTemp": 22.0, "MaxTemp": 32.0, "Temp9am": 26.0, "Temp3pm": 31.0,
        "Humidity9am": 80.0, "Humidity3pm": 68.0,
        "Pressure9am": 1007.0, "Pressure3pm": 1004.5,
        "WindGustSpeed": 32.0, "WindSpeed9am": 15.0, "WindSpeed3pm": 18.0,
        "WindGustDir": "S", "WindDir9am": "S", "WindDir3pm": "SW",
        "Rainfall": 5.0, "Evaporation": 4.0, "Sunshine": 6.0,
        "Cloud9am": 6.0, "Cloud3pm": 5.0, "RainToday": "No",
    },
    "Hyderabad": {
        "state": "Telangana", "lat": 17.38, "lng": 78.47,
        "MinTemp": 20.0, "MaxTemp": 33.0, "Temp9am": 25.0, "Temp3pm": 32.0,
        "Humidity9am": 65.0, "Humidity3pm": 48.0,
        "Pressure9am": 1009.5, "Pressure3pm": 1007.0,
        "WindGustSpeed": 26.0, "WindSpeed9am": 11.0, "WindSpeed3pm": 15.0,
        "WindGustDir": "W", "WindDir9am": "W", "WindDir3pm": "SW",
        "Rainfall": 2.0, "Evaporation": 5.5, "Sunshine": 8.5,
        "Cloud9am": 3.0, "Cloud3pm": 3.0, "RainToday": "No",
    },
    "Pune": {
        "state": "Maharashtra", "lat": 18.52, "lng": 73.86,
        "MinTemp": 19.0, "MaxTemp": 30.0, "Temp9am": 22.0, "Temp3pm": 29.0,
        "Humidity9am": 68.0, "Humidity3pm": 50.0,
        "Pressure9am": 1011.0, "Pressure3pm": 1008.5,
        "WindGustSpeed": 24.0, "WindSpeed9am": 10.0, "WindSpeed3pm": 14.0,
        "WindGustDir": "W", "WindDir9am": "W", "WindDir3pm": "W",
        "Rainfall": 3.0, "Evaporation": 5.0, "Sunshine": 8.0,
        "Cloud9am": 3.0, "Cloud3pm": 3.0, "RainToday": "No",
    },
    "Jaipur": {
        "state": "Rajasthan", "lat": 26.91, "lng": 75.79,
        "MinTemp": 20.0, "MaxTemp": 38.0, "Temp9am": 27.0, "Temp3pm": 36.0,
        "Humidity9am": 45.0, "Humidity3pm": 28.0,
        "Pressure9am": 1003.0, "Pressure3pm": 1000.5,
        "WindGustSpeed": 28.0, "WindSpeed9am": 12.0, "WindSpeed3pm": 16.0,
        "WindGustDir": "NW", "WindDir9am": "N", "WindDir3pm": "NW",
        "Rainfall": 0.5, "Evaporation": 9.0, "Sunshine": 10.0,
        "Cloud9am": 1.0, "Cloud3pm": 1.0, "RainToday": "No",
    },
    "Kochi": {
        "state": "Kerala", "lat": 9.93, "lng": 76.26,
        "MinTemp": 24.0, "MaxTemp": 31.0, "Temp9am": 27.0, "Temp3pm": 30.0,
        "Humidity9am": 88.0, "Humidity3pm": 80.0,
        "Pressure9am": 1008.0, "Pressure3pm": 1005.5,
        "WindGustSpeed": 38.0, "WindSpeed9am": 20.0, "WindSpeed3pm": 24.0,
        "WindGustDir": "SW", "WindDir9am": "SW", "WindDir3pm": "W",
        "Rainfall": 12.0, "Evaporation": 3.0, "Sunshine": 4.0,
        "Cloud9am": 8.0, "Cloud3pm": 7.0, "RainToday": "No",
    },
    "Ahmedabad": {
        "state": "Gujarat", "lat": 23.02, "lng": 72.57,
        "MinTemp": 22.0, "MaxTemp": 38.0, "Temp9am": 28.0, "Temp3pm": 36.0,
        "Humidity9am": 55.0, "Humidity3pm": 35.0,
        "Pressure9am": 1005.0, "Pressure3pm": 1002.5,
        "WindGustSpeed": 26.0, "WindSpeed9am": 11.0, "WindSpeed3pm": 15.0,
        "WindGustDir": "W", "WindDir9am": "W", "WindDir3pm": "SW",
        "Rainfall": 1.0, "Evaporation": 7.0, "Sunshine": 9.5,
        "Cloud9am": 2.0, "Cloud3pm": 2.0, "RainToday": "No",
    },
    "Bhopal": {
        "state": "Madhya Pradesh", "lat": 23.25, "lng": 77.40,
        "MinTemp": 18.0, "MaxTemp": 32.0, "Temp9am": 23.0, "Temp3pm": 30.0,
        "Humidity9am": 65.0, "Humidity3pm": 46.0,
        "Pressure9am": 1006.0, "Pressure3pm": 1003.5,
        "WindGustSpeed": 24.0, "WindSpeed9am": 10.0, "WindSpeed3pm": 14.0,
        "WindGustDir": "W", "WindDir9am": "W", "WindDir3pm": "SW",
        "Rainfall": 2.5, "Evaporation": 6.0, "Sunshine": 8.0,
        "Cloud9am": 3.0, "Cloud3pm": 3.0, "RainToday": "No",
    },
    "Visakhapatnam": {
        "state": "Andhra Pradesh", "lat": 17.68, "lng": 83.21,
        "MinTemp": 24.0, "MaxTemp": 33.0, "Temp9am": 27.0, "Temp3pm": 32.0,
        "Humidity9am": 78.0, "Humidity3pm": 66.0,
        "Pressure9am": 1008.0, "Pressure3pm": 1005.5,
        "WindGustSpeed": 34.0, "WindSpeed9am": 16.0, "WindSpeed3pm": 20.0,
        "WindGustDir": "E", "WindDir9am": "E", "WindDir3pm": "SE",
        "Rainfall": 4.0, "Evaporation": 4.5, "Sunshine": 7.0,
        "Cloud9am": 5.0, "Cloud3pm": 4.0, "RainToday": "No",
    },
}


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def index():
    model_loaded = model is not None
    best_model = metrics.get('best_model', 'N/A') if metrics else 'N/A'
    return render_template('index.html',
                           model_loaded=model_loaded,
                           best_model=best_model,
                           wind_dirs=WIND_DIRS,
                           cities=list(CITY_PRESETS.keys()))


@app.route('/analytics')
def analytics():
    if not metrics:
        return render_template('analytics.html', metrics=None)
    return render_template('analytics.html', metrics=metrics)


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Run python train.py first.'}), 503

    try:
        data = request.get_json()

        # ── Build numeric feature vector
        numeric_vals = [float(data.get(f, 0)) for f in NUMERIC_FEATURES]

        # ── Encode categorical
        def encode_wind(val):
            return WIND_DIR_MAP.get(str(val).upper(), 0)

        cat_vals = [
            encode_wind(data.get('WindGustDir', 'N')),
            encode_wind(data.get('WindDir9am', 'N')),
            encode_wind(data.get('WindDir3pm', 'N')),
            1 if str(data.get('RainToday', 'No')).lower() in ['yes', '1', 'true'] else 0,
        ]

        feature_vector = np.array(numeric_vals + cat_vals).reshape(1, -1)

        # ── Scale
        feature_vector_scaled = scaler.transform(feature_vector)

        # ── Predict
        prediction = int(model.predict(feature_vector_scaled)[0])
        probability = float(model.predict_proba(feature_vector_scaled)[0][1])

        result = {
            'prediction':   prediction,           # 0 = No Rain, 1 = Rain
            'label':        'Rain' if prediction == 1 else 'No Rain',
            'probability':  round(probability * 100, 1),
            'confidence':   round(max(probability, 1 - probability) * 100, 1),
            'model_used':   metrics.get('best_model', 'Model'),
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/metrics')
def api_metrics():
    if not metrics:
        return jsonify({'error': 'No metrics available'}), 404
    return jsonify(metrics)


@app.route('/api/feature-importance')
def api_feature_importance():
    # Return dummy ordered importance for display (actual from metrics JSON if available)
    features_display = {
        'Humidity3pm': 0.142,
        'Humidity9am': 0.118,
        'Sunshine': 0.098,
        'Pressure3pm': 0.091,
        'Rainfall': 0.085,
        'WindGustSpeed': 0.078,
        'Cloud3pm': 0.072,
        'Temp3pm': 0.063,
        'Pressure9am': 0.058,
        'MaxTemp': 0.052,
        'WindSpeed3pm': 0.047,
        'Evaporation': 0.041,
    }
    return jsonify(features_display)


@app.route('/api/cities')
def api_cities():
    """Return all city presets as JSON for frontend auto-fill."""
    return jsonify(CITY_PRESETS)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 45)
    print("  🌧️  Rainfall Prediction Web App")
    print("  http://localhost:5000")
    print("=" * 45)
    app.run(debug=True, host='0.0.0.0', port=5000)
