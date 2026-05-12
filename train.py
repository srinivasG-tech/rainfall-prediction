"""
Rainfall Prediction - Model Training Pipeline
Trains 4 ML models on WeatherAUS dataset and saves the best one.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import json
import warnings
import requests
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_DIR   = "data"
MODEL_DIR  = "models"
CHARTS_DIR = os.path.join("app", "static", "charts")
DATA_FILE  = os.path.join(DATA_DIR, "weatherAUS.csv")

DATASET_URLS = [
    "https://raw.githubusercontent.com/dsrscientist/dataset1/master/weatherAUS.csv",
    "https://raw.githubusercontent.com/ybifoundation/Dataset/main/Rain%20in%20Australia.csv",
]

for d in [DATA_DIR, MODEL_DIR, CHARTS_DIR]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────
# 1. DOWNLOAD OR GENERATE DATASET
# ─────────────────────────────────────────────
def generate_synthetic_dataset(n=50000, seed=42):
    """Generate a realistic synthetic WeatherAUS-style dataset."""
    rng = np.random.default_rng(seed)
    WIND_DIRS = ['E','ENE','ESE','N','NE','NNE','NNW','NW','S','SE','SSE','SSW','SW','W','WNW','WSW']

    # Base temperatures (seasonal variation)
    season = rng.choice([0,1,2,3], size=n)  # 0=summer,1=autumn,2=winter,3=spring
    temp_base = np.array([22, 16, 10, 18])[season]
    MinTemp      = rng.normal(temp_base - 6, 4, n).clip(-5, 35)
    MaxTemp      = rng.normal(temp_base + 7, 5, n).clip(5, 48)
    Temp9am      = rng.normal(temp_base - 2, 4, n).clip(0, 40)
    Temp3pm      = rng.normal(temp_base + 5, 5, n).clip(3, 45)

    # Humidity — higher in autumn/winter
    hum_base = np.array([55, 68, 72, 60])[season]
    Humidity9am  = rng.normal(hum_base + 8, 18, n).clip(10, 100)
    Humidity3pm  = rng.normal(hum_base - 5, 20, n).clip(5, 100)

    # Pressure
    Pressure9am  = rng.normal(1015, 8, n).clip(985, 1040)
    Pressure3pm  = Pressure9am - rng.uniform(0, 6, n)

    # Wind
    WindGustSpeed = rng.normal(38, 14, n).clip(6, 120)
    WindSpeed9am  = rng.normal(14, 8, n).clip(0, 70)
    WindSpeed3pm  = rng.normal(18, 9, n).clip(0, 80)
    WindGustDir   = rng.choice(WIND_DIRS, size=n)
    WindDir9am    = rng.choice(WIND_DIRS, size=n)
    WindDir3pm    = rng.choice(WIND_DIRS, size=n)

    # Sunshine, Rainfall, Cloud, Evaporation
    Sunshine      = rng.normal(7.5, 3.5, n).clip(0, 14.5)
    Rainfall      = rng.exponential(1.5, n).clip(0, 200)
    Cloud9am      = rng.choice(range(10), size=n, p=[0.15,0.12,0.12,0.10,0.10,0.10,0.08,0.08,0.07,0.08])
    Cloud3pm      = rng.choice(range(10), size=n, p=[0.13,0.12,0.12,0.11,0.11,0.10,0.09,0.08,0.07,0.07])
    Evaporation   = rng.normal(5.5, 2.8, n).clip(0, 30)

    # RainToday based on rainfall
    RainToday     = np.where(Rainfall > 1.0, 'Yes', 'No')

    # Build RainTomorrow with realistic correlations
    rain_score = (
        (Humidity3pm > 65).astype(float) * 1.5 +
        (Pressure3pm < 1010).astype(float) * 1.2 +
        (Cloud3pm > 6).astype(float) * 1.0 +
        (WindGustSpeed > 50).astype(float) * 0.8 +
        (RainToday == 'Yes').astype(float) * 1.4 +
        (Sunshine < 5).astype(float) * 0.7 +
        rng.normal(0, 1, n)
    )
    prob = 1 / (1 + np.exp(-0.6 * (rain_score - 2.5)))
    RainTomorrow = np.where(rng.uniform(0, 1, n) < prob, 'Yes', 'No')

    df = pd.DataFrame({
        'MinTemp': np.round(MinTemp, 1),
        'MaxTemp': np.round(MaxTemp, 1),
        'Rainfall': np.round(Rainfall, 1),
        'Evaporation': np.round(Evaporation, 1),
        'Sunshine': np.round(Sunshine, 1),
        'WindGustDir': WindGustDir,
        'WindGustSpeed': np.round(WindGustSpeed, 1),
        'WindDir9am': WindDir9am,
        'WindDir3pm': WindDir3pm,
        'WindSpeed9am': np.round(WindSpeed9am, 1),
        'WindSpeed3pm': np.round(WindSpeed3pm, 1),
        'Humidity9am': np.round(Humidity9am, 1),
        'Humidity3pm': np.round(Humidity3pm, 1),
        'Pressure9am': np.round(Pressure9am, 1),
        'Pressure3pm': np.round(Pressure3pm, 1),
        'Cloud9am': Cloud9am.astype(float),
        'Cloud3pm': Cloud3pm.astype(float),
        'Temp9am': np.round(Temp9am, 1),
        'Temp3pm': np.round(Temp3pm, 1),
        'RainToday': RainToday,
        'RainTomorrow': RainTomorrow,
    })
    # Add ~5% missing values to simulate real data
    for col in ['Evaporation','Sunshine','Cloud9am','Cloud3pm','Pressure9am','Pressure3pm']:
        mask = rng.uniform(0,1,n) < 0.05
        df.loc[mask, col] = np.nan
    return df


def download_dataset():
    if os.path.exists(DATA_FILE):
        print(f"[OK] Dataset already exists at {DATA_FILE}")
        return True

    print("[>>] Trying to download WeatherAUS dataset...")
    for url in DATASET_URLS:
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 100_000:
                with open(DATA_FILE, "wb") as f:
                    f.write(r.content)
                print(f"[OK] Dataset downloaded from {url}")
                return True
        except Exception as e:
            print(f"   [!] Failed {url}: {e}")

    # Fallback: generate synthetic dataset
    print("[INFO] Generating realistic synthetic WeatherAUS dataset (50,000 rows)...")
    df = generate_synthetic_dataset(n=50000)
    df.to_csv(DATA_FILE, index=False)
    rain_pct = (df['RainTomorrow'] == 'Yes').mean() * 100
    print(f"[OK] Synthetic dataset created: {df.shape} | Rain rate: {rain_pct:.1f}%")
    return True


# ─────────────────────────────────────────────
# 2. LOAD & PREPROCESS
# ─────────────────────────────────────────────
NUMERIC_FEATURES = [
    'MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine',
    'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
    'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
    'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm'
]

CATEGORICAL_FEATURES = [
    'WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainToday'
]

TARGET = 'RainTomorrow'


def load_and_preprocess():
    print("\n📊 Loading dataset...")
    df = pd.read_csv(DATA_FILE)
    print(f"   Shape: {df.shape}")

    # Drop columns not useful for prediction
    df = df.drop(columns=['Date', 'Location'], errors='ignore')

    # Drop rows where target is missing
    df = df.dropna(subset=[TARGET])
    df[TARGET] = (df[TARGET] == 'Yes').astype(int)

    print(f"   After target cleanup: {df.shape}")
    print(f"   Class distribution:")
    print(df[TARGET].value_counts())

    # ── Numeric imputation
    num_imputer = SimpleImputer(strategy='median')
    df[NUMERIC_FEATURES] = num_imputer.fit_transform(df[NUMERIC_FEATURES])

    # ── Categorical imputation + label encoding
    cat_imputer = SimpleImputer(strategy='most_frequent')
    df[CATEGORICAL_FEATURES] = cat_imputer.fit_transform(df[CATEGORICAL_FEATURES])

    le = LabelEncoder()
    for col in CATEGORICAL_FEATURES:
        df[col] = le.fit_transform(df[col].astype(str))

    FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[FEATURES].values
    y = df[TARGET].values

    # Save feature names for inference
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, 'feature_names.pkl'))

    # ── Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(num_imputer, os.path.join(MODEL_DIR, 'num_imputer.pkl'))
    joblib.dump(cat_imputer, os.path.join(MODEL_DIR, 'cat_imputer.pkl'))

    # ── Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Handle imbalance
    ros = RandomOverSampler(random_state=42)
    X_train, y_train = ros.fit_resample(X_train, y_train)
    print(f"   After oversampling - train size: {X_train.shape}")

    return X_train, X_test, y_train, y_test, FEATURES


# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost':             xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', verbosity=0),
        'LightGBM':            lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
    }

    results = {}
    trained = {}

    print("\n[>>] Training models...")
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy':  round(accuracy_score(y_test, y_pred) * 100, 2),
            'precision': round(precision_score(y_test, y_pred) * 100, 2),
            'recall':    round(recall_score(y_test, y_pred) * 100, 2),
            'f1':        round(f1_score(y_test, y_pred) * 100, 2),
            'roc_auc':   round(roc_auc_score(y_test, y_proba) * 100, 2),
        }
        results[name]  = metrics
        trained[name]  = (model, y_proba, y_pred)

        print(f"   [OK] {name} - Accuracy: {metrics['accuracy']}% | ROC-AUC: {metrics['roc_auc']}%")

    return results, trained


# ─────────────────────────────────────────────
# 4. SAVE BEST MODEL
# ─────────────────────────────────────────────
def save_best_model(results, trained):
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    best_model, _, _ = trained[best_name]
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'rainfall_model.pkl'))
    print(f"\n[BEST] Best model: {best_name} (ROC-AUC: {results[best_name]['roc_auc']}%)")
    print(f"   Saved to {MODEL_DIR}/rainfall_model.pkl")

    with open(os.path.join(MODEL_DIR, 'best_model_name.txt'), 'w') as f:
        f.write(best_name)
    return best_name


# ─────────────────────────────────────────────
# 5. GENERATE ANALYTICS CHARTS
# ─────────────────────────────────────────────
DARK_BG   = '#0d1117'
CARD_BG   = '#161b22'
ACCENT1   = '#58a6ff'
ACCENT2   = '#7c3aed'
ACCENT3   = '#06d6a0'
ACCENT4   = '#f97316'
TEXT_CLR  = '#e6edf3'

COLORS = [ACCENT1, ACCENT2, ACCENT3, ACCENT4]


def setup_dark_style():
    plt.rcParams.update({
        'figure.facecolor': DARK_BG,
        'axes.facecolor':   CARD_BG,
        'axes.edgecolor':   '#30363d',
        'axes.labelcolor':  TEXT_CLR,
        'xtick.color':      TEXT_CLR,
        'ytick.color':      TEXT_CLR,
        'text.color':       TEXT_CLR,
        'grid.color':       '#21262d',
        'grid.linestyle':   '--',
        'grid.alpha':       0.5,
        'font.family':      'DejaVu Sans',
    })


def generate_roc_chart(results, trained, X_test, y_test):
    setup_dark_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(DARK_BG)

    for i, (name, (_, y_proba, _)) in enumerate(trained.items()):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = results[name]['roc_auc']
        ax.plot(fpr, tpr, color=COLORS[i], lw=2.5,
                label=f"{name} (AUC={auc_val:.1f}%)")

    ax.plot([0, 1], [0, 1], 'w--', alpha=0.4, lw=1.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — All Models', fontsize=14, color=ACCENT1, pad=15)
    ax.legend(fontsize=10, facecolor=CARD_BG, edgecolor='#30363d')
    ax.grid(True)

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, 'roc_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Saved ROC curve -> {path}")


def generate_metrics_chart(results):
    setup_dark_style()
    metrics_labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    metric_keys    = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    model_names    = list(results.keys())

    x = np.arange(len(metrics_labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(DARK_BG)

    for i, name in enumerate(model_names):
        vals = [results[name][k] for k in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=name,
                      color=COLORS[i], alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., h + 0.3,
                    f'{h:.1f}', ha='center', va='bottom', fontsize=7.5,
                    color=TEXT_CLR)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, color=ACCENT1, pad=15)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics_labels, fontsize=11)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=10, facecolor=CARD_BG, edgecolor='#30363d')
    ax.grid(True, axis='y')

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, 'model_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Saved model comparison -> {path}")


def generate_feature_importance(trained, feature_names):
    setup_dark_style()
    # Use Random Forest for feature importance
    rf_model = trained['Random Forest'][0]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    top_n = 12
    top_features = [feature_names[i] for i in indices[:top_n]]
    top_imps     = importances[indices[:top_n]]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(DARK_BG)

    bars = ax.barh(range(top_n), top_imps[::-1],
                   color=[COLORS[i % 4] for i in range(top_n)],
                   alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1], fontsize=11)
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Top 12 Feature Importances (Random Forest)', fontsize=14, color=ACCENT1, pad=15)
    ax.grid(True, axis='x')

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2.,
                f'{w:.4f}', ha='left', va='center', fontsize=9, color=TEXT_CLR)

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, 'feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Saved feature importance -> {path}")


def generate_confusion_matrix(trained, y_test, best_name):
    setup_dark_style()
    _, _, y_pred = trained[best_name]
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(DARK_BG)

    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Rain', 'Rain'],
                yticklabels=['No Rain', 'Rain'],
                ax=ax, linewidths=0.5, linecolor='#0d1117',
                annot_kws={'size': 14, 'color': TEXT_CLR})
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix — {best_name}', fontsize=13, color=ACCENT1, pad=15)

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, 'confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Saved confusion matrix -> {path}")


def generate_class_distribution(y_test):
    setup_dark_style()
    labels = ['No Rain', 'Rain']
    unique, counts = np.unique(y_test, return_counts=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor(DARK_BG)

    wedge_props = dict(width=0.55, edgecolor=DARK_BG, linewidth=3)
    wedges, texts, autotexts = ax.pie(
        counts, labels=labels, autopct='%1.1f%%',
        colors=[ACCENT1, ACCENT4],
        wedgeprops=wedge_props,
        textprops={'color': TEXT_CLR, 'fontsize': 13}
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_color(DARK_BG)
        at.set_fontweight('bold')

    ax.set_title('Test Set Class Distribution', fontsize=14, color=ACCENT1, pad=15)

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, 'class_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Saved class distribution -> {path}")


# ─────────────────────────────────────────────
# 6. SAVE METRICS JSON (for Flask API)
# ─────────────────────────────────────────────
def save_metrics_json(results, feature_names, best_name):
    payload = {
        'best_model': best_name,
        'models': results,
        'features': feature_names,
    }
    path = os.path.join(MODEL_DIR, 'metrics.json')
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\n[OK] Metrics saved to {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 55)
    print("  RAINFALL PREDICTION - TRAINING PIPELINE")
    print("=" * 55)

    if not download_dataset():
        exit(1)

    X_train, X_test, y_train, y_test, FEATURES = load_and_preprocess()
    results, trained = train_models(X_train, X_test, y_train, y_test)
    best_name = save_best_model(results, trained)
    save_metrics_json(results, FEATURES, best_name)

    print("\n[>>] Generating analytics charts...")
    generate_roc_chart(results, trained, X_test, y_test)
    generate_metrics_chart(results)
    generate_feature_importance(trained, FEATURES)
    generate_confusion_matrix(trained, y_test, best_name)
    generate_class_distribution(y_test)

    print("\n" + "=" * 55)
    print("  [DONE] Training complete! Run: python app.py")
    print("=" * 55)
