import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# ── Load Data ──
df = pd.read_csv("Student_Performance.csv")
df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

features = ['Hours Studied', 'Previous Scores',
            'Extracurricular Activities',
            'Sleep Hours',
            'Sample Question Papers Practiced']
target = 'Performance Index'

X = df[features]
y = df[target]

# ── Train Models ──
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

lr = LinearRegression()
lr.fit(X_train, y_train)

rf_r2  = r2_score(y_test, rf.predict(X_test))
lr_r2  = r2_score(y_test, lr.predict(X_test))
rf_mae = mean_absolute_error(y_test, rf.predict(X_test))

# ── UI ──
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.markdown("Predict your exam score using AI")
st.divider()

col1, col2 = st.columns(2)

with col1:
    hours  = st.slider("📚 Hours Studied per Day", 1, 9, 5)
    prev   = st.slider("📝 Previous Exam Score", 40, 99, 70)
    extra  = st.selectbox("🏅 Extracurricular Activities", ["Yes", "No"])

with col2:
    sleep  = st.slider("😴 Sleep Hours per Day", 4, 9, 7)
    papers = st.slider("📄 Sample Papers Practiced", 0, 9, 3)

extra_val  = 1 if extra == "Yes" else 0
input_data = pd.DataFrame(
    [[hours, prev, extra_val, sleep, papers]],
    columns=features)

if st.button("🔮 Predict My Score", use_container_width=True):
    prediction = rf.predict(input_data)[0]
    st.divider()

    if prediction >= 80:
        st.success(f"🌟 Predicted Score: **{prediction:.1f} / 100** — Excellent!")
    elif prediction >= 60:
        st.info(f"👍 Predicted Score: **{prediction:.1f} / 100** — Good!")
    else:
        st.warning(f"⚠️ Predicted Score: **{prediction:.1f} / 100** — Needs Improvement")

    # ── Feature Importance Chart ──
    st.divider()
    st.subheader("📊 What Affects Your Score Most?")
    imp_df = pd.DataFrame({
        'Factor': features,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(imp_df['Factor'], imp_df['Importance'], color='#1A237E')
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance")
    st.pyplot(fig)

    # ── Model Comparison ──
    st.divider()
    st.subheader("🤖 Model Comparison")
    col3, col4 = st.columns(2)
    col3.metric("Random Forest R²", f"{rf_r2:.3f}")
    col4.metric("Linear Regression R²", f"{lr_r2:.3f}")
    st.caption(f"Mean Absolute Error: {rf_mae:.2f} marks")

st.divider()
st.caption("Built by Ramya Sri R R | Scikit-learn + Streamlit")