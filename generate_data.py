"""
Generate synthetic student performance dataset.
Run: python generate_data.py
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1000

# --- Features ---
study_hours = np.random.uniform(0, 10, N)          # daily study hours
attendance = np.random.uniform(40, 100, N)         # attendance %
sleep_hours = np.random.uniform(3, 10, N)          # daily sleep
previous_score = np.random.uniform(30, 100, N)     # previous exam score
extra_curricular = np.random.randint(0, 2, N)      # 0/1
parental_education = np.random.randint(0, 3, N)    # 0=low,1=med,2=high
internet_access = np.random.randint(0, 2, N)
family_income = np.random.randint(0, 3, N)         # 0/1/2

# --- Target: final_score (with realistic weighting + noise) ---
final_score = (
    0.30 * previous_score +
    0.25 * (study_hours * 10) +
    0.20 * attendance +
    0.10 * (sleep_hours * 5) +
    0.05 * (parental_education * 10) +
    0.05 * (internet_access * 10) +
    0.05 * (extra_curricular * 5)
)
noise = np.random.normal(0, 6, N)
final_score = np.clip(final_score + noise, 0, 100)

# --- Grade ---
def grade(score):
    if score >= 90: return "A"
    elif score >= 80: return "B"
    elif score >= 70: return "C"
    elif score >= 60: return "D"
    else: return "F"

df = pd.DataFrame({
    "study_hours": study_hours.round(2),
    "attendance": attendance.round(2),
    "sleep_hours": sleep_hours.round(2),
    "previous_score": previous_score.round(2),
    "extra_curricular": extra_curricular,
    "parental_education": parental_education,
    "internet_access": internet_access,
    "family_income": family_income,
    "final_score": final_score.round(2),
})
df["grade"] = df["final_score"].apply(grade)

os.makedirs("data", exist_ok=True)
df.to_csv("data/student_data.csv", index=False)

print(f"✅ Dataset created: data/student_data.csv ({len(df)} rows)")
print(df.head())
print("\nScore stats:")
print(df["final_score"].describe())