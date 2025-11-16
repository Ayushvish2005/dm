import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.utils.validation import check_is_fitted

# ---------- Page Config ----------
st.set_page_config(
    page_title="Autism Prediction System",
    layout="wide",
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
/* Center the main content */
.block-container {
    max-width: 900px;
    margin: auto;
}

/* Card styling */
.card {
    background: #ffffff;
    padding: 25px 30px;
    border-radius: 12px;
    box-shadow: 0px 3px 15px rgba(0, 0, 0, 0.12);
    margin-bottom: 25px;
}

.big-title {
    text-align: center;
    font-size: 36px;
    font-weight: 800;
    color: #4f46e5;
    margin-bottom: 10px;
}

.sub-title {
    text-align: center;
    font-size: 18px;
    color: #555;
    margin-bottom: 25px;
}
</style>
""", unsafe_allow_html=True)

# ---------- Title Section ----------
st.markdown("<div class='big-title'>Autism Prediction System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Enter information below to estimate Autism probability</div>", unsafe_allow_html=True)

MODEL_PATH = "best_model.pkl"
ENCODERS_PATH = "encoders.pkl"

# Load model + encoders
model = None
encoders = None

# ----- Model Loading -----
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
else:
    st.warning(f"Model file not found at: {MODEL_PATH}")

if os.path.exists(ENCODERS_PATH):
    try:
        with open(ENCODERS_PATH, "rb") as f:
            encoders = pickle.load(f)
    except Exception as e:
        st.error(f"Failed to load encoders: {e}")
else:
    st.info(f"Encoders file not found at: {ENCODERS_PATH}")

# ----- Upload Section -----
st.sidebar.header("Upload Model / Encoders")

uploaded_model = st.sidebar.file_uploader("Upload best_model.pkl", type=["pkl"])
uploaded_encoders = st.sidebar.file_uploader("Upload encoders.pkl", type=["pkl"])

if uploaded_model:
    try:
        model = pickle.load(uploaded_model)
        st.sidebar.success("Model loaded")
    except:
        st.sidebar.error("Invalid model file!")

if uploaded_encoders:
    try:
        encoders = pickle.load(uploaded_encoders)
        st.sidebar.success("Encoders loaded")
    except:
        st.sidebar.error("Invalid encoders file!")

# ---------- Input Form (Inside Card) ----------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.header("🧾 Input Features")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=10)
        result = st.number_input("Result", value=0.0)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        ethnicity = st.text_input("Ethnicity", "Others")
        contry_of_res = st.text_input("Country of Residence", "India")

    with col2:
        jaundice = st.selectbox("Jaundice", ["Yes", "No"])
        austim = st.selectbox("Austim", ["Yes", "No"])
        used_app_before = st.selectbox("Used App Before", ["Yes", "No"])
        relation = st.text_input("Relation", "Self")

    st.subheader("📊 A1–A10 Scores")
    cols = st.columns(5)
    scores = {}

    for i in range(1, 11):
        col = cols[(i - 1) % 5]
        scores[f"A{i}_Score"] = col.selectbox(f"A{i}", [0,1,2,3,4], index=0)

    submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# ---------- Prediction ----------
if submitted:
    if model is None:
        st.error("❌ No model available. Upload or train one first.")
    else:
        feature_names = [
            'age', 'result',
            'A1_Score','A2_Score','A3_Score','A4_Score','A5_Score',
            'A6_Score','A7_Score','A8_Score','A9_Score','A10_Score',
            'gender', 'ethnicity', 'jaundice', 'austim',
            'contry_of_res', 'used_app_before', 'relation'
        ]

        row = [age, result]

        for i in range(1, 11):
            row.append(scores[f"A{i}_Score"])

        def encode_col(col_name, value):
            if encoders and col_name in encoders:
                le = encoders[col_name]
                try:
                    return int(le.transform([value])[0])
                except:
                    le.classes_ = np.append(le.classes_, value)
                    return int(le.transform([value])[0])
            if str(value).lower() in ["yes", "y"]: return 1
            if str(value).lower() in ["no", "n"]: return 0
            return value

        row.extend([
            encode_col('gender', gender),
            encode_col('ethnicity', ethnicity),
            encode_col('jaundice', jaundice),
            encode_col('austim', austim),
            encode_col('contry_of_res', contry_of_res),
            encode_col('used_app_before', used_app_before),
            encode_col('relation', relation),
        ])

        X_input = pd.DataFrame([row], columns=feature_names)

        try:
            pred = model.predict(X_input)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = float(model.predict_proba(X_input)[0].max())

            st.markdown("<div class='card'>", unsafe_allow_html=True)

            if pred == 1:
                st.success(f"🧠 Predicted: **Autistic**  \n📈 Probability: **{proba:.2f}**")
            else:
                st.success(f"🙂 Predicted: **Not Autistic**  \n📉 Probability: **{proba:.2f}**")

            st.markdown("</div>", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

