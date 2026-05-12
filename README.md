# 🌧️ Rainfall Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.3-black?logo=flask)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-green)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3.0-lightgreen)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> An end-to-end machine learning project that predicts whether it will rain tomorrow based on today's weather data — featuring a **city-aware UI**, real-time predictions, and a beautiful analytics dashboard.

---

## ✨ Features

- 🏙️ **City-Aware Presets** — Select from major Indian cities; weather parameters auto-populate with regional climate profiles
- 🤖 **4 ML Models** — Logistic Regression, Random Forest, XGBoost, LightGBM — the best-performing model is selected automatically
- ⚡ **Real-time Prediction** — Input weather parameters and get an instant rain prediction with a confidence score
- 📊 **Analytics Dashboard** — Compare model performance, feature importance charts, ROC curves, and confusion matrices
- 🎨 **Premium UI** — Dark-themed glassmorphism design with smooth animations

---

## 🗂️ Project Structure

```
rainfall-prediction/
├── app.py                     # Flask application & API routes
├── train.py                   # Model training pipeline
├── requirements.txt           # Python dependencies
├── README.md
├── .gitignore
│
├── app/
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css      # Dark glassmorphism UI styles
│   │   ├── js/
│   │   │   └── app.js         # Frontend logic & city presets
│   │   └── charts/            # Auto-generated analytics charts
│   │       ├── class_distribution.png
│   │       ├── confusion_matrix.png
│   │       ├── feature_importance.png
│   │       ├── model_comparison.png
│   │       └── roc_curve.png
│   └── templates/
│       ├── index.html         # Main prediction page
│       └── analytics.html     # Model analytics page
│
├── data/
│   └── weatherAUS.csv         # WeatherAUS dataset (~145k rows)
│
└── models/                    # Saved model artifacts (auto-generated)
    ├── rainfall_model.pkl
    ├── scaler.pkl
    ├── num_imputer.pkl
    ├── cat_imputer.pkl
    ├── feature_names.pkl
    ├── metrics.json
    └── best_model_name.txt
```

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/rainfall-prediction.git
cd rainfall-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Model

```bash
python train.py
```

This will:
- Preprocess the WeatherAUS dataset and handle missing values
- Train 4 ML models and compare their performance
- Save the best model and all preprocessing artifacts to `models/`
- Generate analytics charts in `app/static/charts/`

### 5. Start the Web App

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 📊 Model Performance

| Model               | Accuracy | ROC-AUC |
|---------------------|----------|---------|
| Logistic Regression | ~84%     | ~0.87   |
| Random Forest       | ~86%     | ~0.90   |
| XGBoost             | ~87%     | ~0.91   |
| **LightGBM**        | **~87%** | **~0.92** |

---

## 🌏 Dataset

**WeatherAUS** — Daily weather observations from Australian weather stations.
- **145,460 rows**, 23 features
- Target: `RainTomorrow` (Yes / No)
- Source: [Kaggle - Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)

---

## 🛠️ Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| Backend    | Python 3.10+, Flask 3.0                 |
| ML         | scikit-learn, XGBoost, LightGBM         |
| Data       | pandas, numpy, imbalanced-learn         |
| Visualisation | matplotlib, seaborn                  |
| Frontend   | HTML5, Vanilla CSS, JavaScript          |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
