"""
Interactive demo: enter (or randomly sample) a transaction and see the
fraud probability from the SMOTE-trained Random Forest, plus a comparison
of how different imbalance-handling strategies perform.

Run with:  streamlit run app.py
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from generate_data import generate_transaction_data

st.set_page_config(page_title="Fraud Detection", page_icon="🕵️", layout="wide")

st.title("🕵️ Credit Card Fraud Detection - Demo Prototype")
st.caption(
    "Trained on synthetic, highly imbalanced transaction data (~1.25% fraud). "
    "Work in progress - built to demonstrate handling severe class imbalance."
)


@st.cache_resource
def load_artifacts():
    scaler = joblib.load("outputs/scaler.joblib")
    model = joblib.load("outputs/model.joblib")
    with open("outputs/metrics.json") as f:
        metrics = json.load(f)
    return scaler, model, metrics


@st.cache_data
def load_sample_transactions():
    df = generate_transaction_data()
    return df


scaler, model, metrics = load_artifacts()
df = load_sample_transactions()
feature_cols = [c for c in df.columns if c != "Class"]

st.subheader("Try a transaction")
mode = st.radio(
    "Pick a transaction to score",
    ["Random legitimate transaction", "Random fraudulent transaction", "Custom values"],
    horizontal=True,
)

if mode == "Random legitimate transaction":
    row = df[df["Class"] == 0].sample(1, random_state=np.random.randint(0, 10000))
elif mode == "Random fraudulent transaction":
    row = df[df["Class"] == 1].sample(1, random_state=np.random.randint(0, 10000))
else:
    with st.expander("Set custom feature values", expanded=True):
        cols = st.columns(4)
        custom = {}
        for i, feat in enumerate(feature_cols):
            default_val = float(df[feat].median())
            custom[feat] = cols[i % 4].number_input(feat, value=default_val, format="%.2f")
        row = pd.DataFrame([custom])

X_row = row[feature_cols]
X_scaled = scaler.transform(X_row)
prob_fraud = model.predict_proba(X_scaled)[0, 1]

col1, col2 = st.columns([1, 1.4])
with col1:
    st.subheader("Prediction")
    risk_color = "🔴" if prob_fraud > 0.5 else ("🟡" if prob_fraud > 0.2 else "🟢")
    st.metric("Predicted probability of fraud", f"{prob_fraud:.1%}")
    st.write(f"{risk_color} "
             f"{'Flag for review' if prob_fraud > 0.5 else 'Low/medium risk'}")
    if "Class" in row.columns:
        actual = "Fraud" if row["Class"].values[0] == 1 else "Legitimate"
        st.caption(f"Ground truth (synthetic label): **{actual}**")
    st.dataframe(row[feature_cols].T.rename(columns={row.index[0]: "value"}))

with col2:
    st.subheader("Strategy comparison: handling the 1.25% fraud rate")
    strat_df = pd.DataFrame({
        "Strategy": ["No handling (baseline)", "Class-weighted RF", "SMOTE (deployed model)"],
        "Recall (catches fraud)": [
            metrics["baseline"]["recall"],
            metrics["class_weighted"]["recall"],
            metrics["smote"]["recall"],
        ],
        "Precision": [
            metrics["baseline"]["precision"],
            metrics["class_weighted"]["precision"],
            metrics["smote"]["precision"],
        ],
        "F1": [
            metrics["baseline"]["f1"],
            metrics["class_weighted"]["f1"],
            metrics["smote"]["f1"],
        ],
    })
    st.dataframe(strat_df.set_index("Strategy").style.format("{:.2f}"))
    st.caption(
        "SMOTE synthesizes new minority-class (fraud) examples so the model "
        "sees more of them during training, trading some precision for a "
        "meaningful recall gain -- catching more real fraud."
    )

st.divider()
st.subheader("Model diagnostics")
c1, c2, c3 = st.columns(3)
c1.image("outputs/confusion_matrix.png", caption="Confusion Matrix (SMOTE model)")
c2.image("outputs/pr_curve_comparison.png", caption="Precision-Recall by Strategy")
c3.image("outputs/feature_importance.png", caption="Top Feature Importances")
