import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.utils.validation import check_is_fitted

st.set_page_config(page_title="Autism Prediction", layout="centered")

st.title("Autism Prediction System")
st.write("Provide the individual's information below and click Predict to estimate the probability of Autism Spectrum Disorder.")

MODEL_PATH = "best_model.pkl"
ENCODERS_PATH = "encoders.pkl"

# Load model and encoders
model = None
encoders = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
else:
    st.warning(f"Model file not found at {MODEL_PATH}. You can upload one below.")

if os.path.exists(ENCODERS_PATH):
    try:
        with open(ENCODERS_PATH, "rb") as f:
            encoders = pickle.load(f)
    except Exception as e:
        st.error(f"Failed to load encoders: {e}")
else:
    st.info(f"Encoders file not found at {ENCODERS_PATH}. You can upload one below.")

# Allow user to upload model / encoders through UI if missing
st.sidebar.header("Optional: Upload model or encoders")
uploaded_model = st.sidebar.file_uploader("Upload best_model.pkl", type=["pkl"], help="Upload a pickle file containing the trained model")
uploaded_encoders = st.sidebar.file_uploader("Upload encoders.pkl", type=["pkl"], help="Upload a pickle file containing the saved LabelEncoders dict")

if uploaded_model is not None:
    try:
        model = pickle.load(uploaded_model)
        # warn if the uploaded model appears unfitted
        try:
            def _is_fitted(est):
                try:
                    # If pipeline, check final estimator
                    if hasattr(est, "named_steps") and len(est.named_steps) > 0:
                        last = list(est.named_steps.values())[-1]
                        check_is_fitted(last)
                    else:
                        check_is_fitted(est)
                    return True
                except Exception:
                    return False

            if not _is_fitted(model):
                st.sidebar.warning("Uploaded model appears unfitted — predictions will fail. Upload a fitted estimator (trained) or run the training notebook.")
            else:
                st.sidebar.success("Model uploaded and loaded (fitted)")
        except Exception:
            st.sidebar.info("Model uploaded and loaded (could not determine fitted status)")
    except Exception as e:
        st.sidebar.error(f"Failed to load uploaded model: {e}")

if uploaded_encoders is not None:
    try:
        encoders = pickle.load(uploaded_encoders)
        st.sidebar.success("Encoders uploaded and loaded")
    except Exception as e:
        st.sidebar.error(f"Failed to load uploaded encoders: {e}")

# Define input defaults and options (inferred from notebook)
# Categorical columns that were label encoded in the notebook
categorical_columns = [
    'A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score', 'A6_Score',
    'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score', 'gender', 'ethnicity',
    'jaundice', 'austim', 'contry_of_res', 'used_app_before', 'relation'
]

# Build the UI inputs
st.header("Input features")
with st.form("input_form"):
    age = st.number_input("Age", min_value=1, max_value=120, value=10)
    result = st.number_input("Result", value=0.0)

    scores = {}
    for i in range(1, 11):
        scores[f"A{i}_Score"] = st.selectbox(f"A{i}_Score", options=[0,1,2,3,4], index=0)

    gender = st.selectbox("Gender", options=["Male", "Female", "Other"], index=0)
    ethnicity = st.text_input("Ethnicity", value="Others")
    jaundice = st.selectbox("Jaundice", options=["Yes", "No"], index=1)
    austim = st.selectbox("Austim", options=["Yes", "No"], index=1)
    contry_of_res = st.text_input("Country of Residence", value="India")
    used_app_before = st.selectbox("Used App Before", options=["Yes", "No"], index=1)
    relation = st.text_input("Relation", value="Self")

    submitted = st.form_submit_button("Predict")

if submitted:
    if model is None:
        st.error("No model available. Please provide `best_model.pkl` in the project root or run the training notebook to produce it.")
    else:
        # Build feature vector following notebook order
        feature_names = [
            'age', 'result',
            'A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score', 'A6_Score',
            'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score', 'gender', 'ethnicity',
            'jaundice', 'austim', 'contry_of_res', 'used_app_before', 'relation'
        ]

        row = []
        row.append(int(age))
        row.append(float(result))
        for i in range(1, 11):
            row.append(int(scores[f"A{i}_Score"]))

        # Helper to apply encoder if available
        def encode_col(col_name, value):
            if encoders and col_name in encoders:
                le = encoders[col_name]
                try:
                    return int(le.transform([value])[0])
                except Exception:
                    # If unseen label, try adding to classes (not persisted)
                    classes = list(le.classes_) + [value]
                    le.classes_ = np.array(classes, dtype=object)
                    return int(le.transform([value])[0])
            # fallback: map common yes/no
            if isinstance(value, str):
                v = value.lower()
                if v in ["yes", "y"]:
                    return 1
                if v in ["no", "n"]:
                    return 0
            # last resort: numeric cast
            try:
                return int(value)
            except Exception:
                return 0

        row.append(encode_col('gender', gender))
        row.append(encode_col('ethnicity', ethnicity))
        row.append(encode_col('jaundice', jaundice))
        row.append(encode_col('austim', austim))
        row.append(encode_col('contry_of_res', contry_of_res))
        row.append(encode_col('used_app_before', used_app_before))
        row.append(encode_col('relation', relation))

        X_input = pd.DataFrame([row], columns=feature_names)

        try:
            # If the estimator stores the feature names it was trained on, align columns to that order
            def _get_feature_names_in(est):
                # Try direct attribute
                if hasattr(est, "feature_names_in_"):
                    return list(getattr(est, "feature_names_in_"))
                # If estimator is a Pipeline, try its final estimator
                try:
                    # sklearn Pipeline has named_steps; retrieve last step
                    if hasattr(est, "named_steps") and len(est.named_steps) > 0:
                        last = list(est.named_steps.values())[-1]
                        if hasattr(last, "feature_names_in_"):
                            return list(getattr(last, "feature_names_in_"))
                except Exception:
                    pass
                return None

            expected = _get_feature_names_in(model)
            # Ensure the model is fitted before attempting prediction
            def _is_fitted(est):
                try:
                    if hasattr(est, "named_steps") and len(est.named_steps) > 0:
                        last = list(est.named_steps.values())[-1]
                        check_is_fitted(last)
                    else:
                        check_is_fitted(est)
                    return True
                except Exception:
                    return False

            if not _is_fitted(model):
                st.error("The loaded model is not fitted. Please upload or provide a fitted model (trained estimator). The notebook now saves the fitted `best_model` if training ran successfully.")
                raise ValueError("Model not fitted")
            if expected is not None:
                expected_set = set(expected)
                input_set = set(X_input.columns.tolist())
                missing = list(expected_set - input_set)
                extra = list(input_set - expected_set)
                if missing:
                    st.error("Model expects different feature names/order than provided.")
                    st.write("Expected features (from the trained model):")
                    st.write(expected)
                    st.write("Missing from your input:")
                    st.write(missing)
                    st.write("Extra columns in your input:")
                    st.write(extra)
                    raise ValueError("Feature names mismatch: missing features for prediction.")
                # reorder columns to the order expected by the model
                X_input = X_input[expected]

            pred = model.predict(X_input)
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_input)[0].max()

            label = int(pred[0])
            if label == 1:
                st.success(f"Predicted: Autistic (label=1) — probability: {proba:.2f}" if proba is not None else "Predicted: Autistic (label=1)")
            else:
                st.success(f"Predicted: Not Autistic (label=0) — probability: {proba:.2f}" if proba is not None else "Predicted: Not Autistic (label=0)")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
