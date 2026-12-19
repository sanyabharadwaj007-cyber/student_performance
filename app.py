"""
Streamlit Student Performance Predictor.
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Performance Predictor",
                   page_icon="🎓", layout="wide")

# ---------- Load model ----------
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    features = joblib.load("features.pkl")
    return model, features

if not os.path.exists("model.pkl"):
    st.error("⚠️ Model not found. Run `python train_model.py` first.")
    st.stop()

model, FEATURES = load_model()

# ---------- Helpers ----------
def grade_from_score(score):
    if score >= 90: return "A", "🏆 Excellent"
    elif score >= 80: return "B", "✅ Very Good"
    elif score >= 70: return "C", "👍 Good"
    elif score >= 60: return "D", "⚠️ Average"
    else: return "F", "❌ Needs Improvement"

# ---------- Sidebar ----------
st.sidebar.title("🎓 Student Performance Predictor")
page = st.sidebar.radio("Navigate", ["Predict", "Data Insights", "About"])

# ================= PREDICT PAGE =================
if page == "Predict":
    st.title("📊 Student Performance Predictor")
    st.markdown("Enter student details to predict final exam score.")

    with st.form("input_form"):
        col1, col2 = st.columns(2)

        with col1:
            study_hours = st.slider("Daily Study Hours", 0.0, 10.0, 5.0, 0.5)
            attendance = st.slider("Attendance (%)", 40.0, 100.0, 80.0, 1.0)
            sleep_hours = st.slider("Daily Sleep Hours", 3.0, 10.0, 7.0, 0.5)
            previous_score = st.slider("Previous Exam Score", 30.0, 100.0, 70.0, 1.0)

        with col2:
            extra_curricular = st.selectbox("Extra Curricular", [0, 1],
                                            format_func=lambda x: "Yes" if x else "No")
            parental_education = st.selectbox("Parental Education", [0, 1, 2],
                                              format_func=lambda x: ["Low", "Medium", "High"][x])
            internet_access = st.selectbox("Internet Access", [0, 1],
                                           format_func=lambda x: "Yes" if x else "No")
            family_income = st.selectbox("Family Income Level", [0, 1, 2],
                                         format_func=lambda x: ["Low", "Medium", "High"][x])

        submitted = st.form_submit_button("🔮 Predict Score", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance": attendance,
            "sleep_hours": sleep_hours,
            "previous_score": previous_score,
            "extra_curricular": extra_curricular,
            "parental_education": parental_education,
            "internet_access": internet_access,
            "family_income": family_income,
        }])[FEATURES]

        prediction = float(model.predict(input_df)[0])
        prediction = max(0.0, min(100.0, prediction))
        grade, remark = grade_from_score(prediction)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("🎯 Predicted Score", f"{prediction:.2f} / 100")
        c2.metric("📚 Grade", grade)
        c3.metric("💬 Remark", remark)

        # Progress bar
        st.progress(int(prediction))

        # Advice
        st.subheader("💡 Personalized Recommendations")
        advice = []
        if study_hours < 4:
            advice.append("📖 Increase daily study hours to at least 5–6 hours.")
        if attendance < 75:
            advice.append("🏫 Improve attendance — aim for 85%+.")
        if sleep_hours < 6:
            advice.append("😴 Get 7–8 hours of sleep for better focus.")
        if previous_score < 60:
            advice.append("📝 Focus on fundamentals; consider tutoring.")
        if not advice:
            advice.append("🌟 Great habits! Keep up the consistency.")

        for a in advice:
            st.write(a)

# ================= DATA INSIGHTS PAGE =================
elif page == "Data Insights":
    st.title("📈 Dataset Insights")

    if not os.path.exists("data/student_data.csv"):
        st.warning("Dataset not found. Run `python generate_data.py`.")
        st.stop()

    df = pd.read_csv("data/student_data.csv")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Correlation with Final Score")
    corr = df.corr(numeric_only=True)["final_score"].drop("final_score").sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    corr.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Correlation")
    st.pyplot(fig)

    st.subheader("Score Distribution")
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(df["final_score"], bins=30, color="mediumseagreen", edgecolor="black")
    ax2.set_xlabel("Final Score")
    ax2.set_ylabel("Count")
    st.pyplot(fig2)

    st.subheader("Grade Distribution")
    st.bar_chart(df["grade"].value_counts())

# ================= ABOUT PAGE =================
else:
    st.title("ℹ️ About This Project")
    st.markdown("""
    ### 🎓 Student Performance Predictor

    A machine learning web app that predicts a student's final exam score
    based on study habits, attendance, sleep, and background factors.

    **Tech Stack**
    - 🐍 Python
    - 🤖 scikit-learn (Random Forest / Gradient Boosting)
    - 🎨 Streamlit UI
    - 📊 pandas, matplotlib

    **Features Used**
    | Feature | Description |
    |---|---|
    | study_hours | Daily study hours (0–10) |
    | attendance | Class attendance % |
    | sleep_hours | Daily sleep hours |
    | previous_score | Previous exam score |
    | extra_curricular | Participates (0/1) |
    | parental_education | Low / Medium / High |
    | internet_access | Yes / No |
    | family_income | Low / Medium / High |

    **How to Run**
    ```bash
    python generate_data.py
    python train_model.py
    streamlit run app.py""")
    