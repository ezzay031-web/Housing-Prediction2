import streamlit as st
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="California Housing Price Prediction",
    layout="centered"
)

# ===============================
# CUSTOM DARK THEME (CSS)
# ===============================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
}

h1 {
    color: #e5e7eb;
    font-weight: 700;
}

h2, h3 {
    color: #c7d2fe;
}

.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #6366f1);
    color: white;
    border-radius: 8px;
    padding: 0.6em 1.2em;
    border: none;
    font-size: 16px;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #6366f1, #818cf8);
    color: white;
}

input {
    border-radius: 6px !important;
}

.stAlert {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# TITLE
# ===============================
st.title("🏠 California Housing Price Prediction")
st.write("Deployed Machine Learning model using Linear Regression + PCA")

# ===============================
# LOAD & TRAIN MODEL (CACHED)
# ===============================
@st.cache_resource
def load_model():
    data = fetch_california_housing(as_frame=True)
    df = data.frame

    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    model = LinearRegression()
    model.fit(X_train_pca, y_train)

    y_pred = model.predict(X_test_pca)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return model, scaler, pca, r2, mae

model, scaler, pca, r2, mae = load_model()

# ===============================
# MODEL PERFORMANCE
# ===============================
st.subheader("📊 Model Performance")
st.metric("R² Score", f"{r2:.3f}")
st.metric("Mean Absolute Error", f"{mae:.3f}")

# ===============================
# USER INPUT
# ===============================
st.subheader("🧾 Enter Housing Features")

MedInc = st.number_input("Median Income", min_value=0.0)
HouseAge = st.number_input("House Age", min_value=0.0)
AveRooms = st.number_input("Average Rooms", min_value=0.0)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.0)
Population = st.number_input("Population", min_value=0.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.0)
Latitude = st.number_input("Latitude", value=34.0)
Longitude = st.number_input("Longitude", value=-118.0)

# ===============================
# PREDICTION
# ===============================
if st.button("🔮 Predict House Value"):
    input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                             Population, AveOccup, Latitude, Longitude]])

    input_scaled = scaler.transform(input_data)
    input_pca = pca.transform(input_scaled)
    prediction = model.predict(input_pca)

    st.success(f"🏡 Predicted Median House Value: ${prediction[0]:.2f}")
