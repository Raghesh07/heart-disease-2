import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Heart Disease Dashboard",
    page_icon="❤️",
    layout="wide"
)

# ---------------- TITLE ----------------
st.markdown(
    "<h1 style='text-align: center; color: red;'>❤️ Heart Disease Prediction Dashboard</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Explainable Machine Learning for Early Heart Disease Prediction</p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------- LOAD DATA ----------------
data = pd.read_csv("heart.csv")

X = data.drop("target", axis=1)
y = data["target"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# ---------------- SIDEBAR ----------------
st.sidebar.header("🧍 Patient Details")

age = st.sidebar.slider("Age", 20, 80, 50)
sex = st.sidebar.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
cp = st.sidebar.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.sidebar.slider("Resting Blood Pressure", 80, 200, 120)
chol = st.sidebar.slider("Cholesterol", 100, 600, 200)
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120", [0, 1])
restecg = st.sidebar.selectbox("Rest ECG", [0, 1, 2])
thalach = st.sidebar.slider("Max Heart Rate", 60, 220, 150)
exang = st.sidebar.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.sidebar.slider("Oldpeak", 0.0, 6.0, 1.0)
slope = st.sidebar.selectbox("Slope", [0, 1, 2])
ca = st.sidebar.selectbox("Major Vessels (0–4)", [0, 1, 2, 3, 4])
thal = st.sidebar.selectbox("Thal", [1, 2, 3])

# ---------------- PREDICTION ----------------
input_data = [[age, sex, cp, trestbps, chol, fbs, restecg,
               thalach, exang, oldpeak, slope, ca, thal]]

prediction = model.predict(input_data)[0]

# ---------------- RESULT ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔮 Prediction Result")
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

with col2:
    st.subheader("📊 Dataset Overview")
    st.metric("Total Patients", data.shape[0])
    st.metric("Total Features", X.shape[1])

st.divider()

# ---------------- SIMPLE CHART ----------------
st.subheader("📈 Age Distribution of Patients")

fig, ax = plt.subplots()
ax.hist(data["age"], bins=20)
ax.set_xlabel("Age")
ax.set_ylabel("Count")

st.pyplot(fig)

st.title("✅ Streamlit Test App")
st.success("If you see this, Streamlit is working!")
st.divider()
st.subheader("🩺 Nearby Heart Specialists")

# Load doctor data
doctors = pd.read_csv("doctors.csv")

# City selection
city = st.selectbox(
    "Select Your City",
    sorted(doctors["city"].unique())
)

# Filter doctors by city
city_doctors = doctors[doctors["city"] == city]

# Display doctors
for _, row in city_doctors.iterrows():
    st.markdown(f"""
    ### 👨‍⚕️ {row['doctor']}
    🏥 **Hospital:** {row['hospital']}  
    📞 **Contact:** {row['contact']}  
    📍 **Address:** {row['address']}  

    👉 [📍 View on Google Maps](https://www.google.com/maps/search/{row['address'].replace(' ', '+')})
    """)
