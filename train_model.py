"""
Train ML models on student dataset and save the best one.
Run: python train_model.py
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

DATA_PATH = "data/student_data.csv"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"

# --- Load data ---
df = pd.read_csv(DATA_PATH)

FEATURES = [
    "study_hours", "attendance", "sleep_hours", "previous_score",
    "extra_curricular", "parental_education", "internet_access", "family_income"
]
TARGET = "final_score"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Try multiple models ---
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
}

best_model = None
best_score = -np.inf
best_name = None

for name, model in models.items():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    print(f"{name:20s} | R² = {r2:.4f} | MAE = {mae:.2f}")
    if r2 > best_score:
        best_score = r2
        best_model = pipe
        best_name = name

print(f"\n🏆 Best model: {best_name} (R² = {best_score:.4f})")

# --- Save model + feature list ---
joblib.dump(best_model, MODEL_PATH)
joblib.dump(FEATURES, "features.pkl")
print(f"✅ Model saved to {MODEL_PATH}")