"""Interface Streamlit de demonstration appelant l'API FastAPI (fournie)."""

import os

#J'ai du mettre ça pour corriger une erreur de ruff et mypy
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("CREDIT_RISK_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Credit Risk Scoring - YNOV", layout="centered")
st.title("Evaluation du Risque de Credit")
st.caption(f"API cible : {API_URL}")

with st.form("credit_form"):
    client_id = st.text_input("Identifiant client", value="CLI_000042")
    col1, col2 = st.columns(2)
    with col1:
        person_age = st.slider("Age", min_value=18, max_value=75, value=34)
        person_income = st.number_input("Revenu annuel (EUR)", min_value=5000.0, value=55000.0, step=1000.0)
        credit_score = st.slider("Score de credit", min_value=300, max_value=850, value=710)
    with col2:
        loan_amnt = st.number_input("Montant demande (EUR)", min_value=500.0, value=12000.0, step=500.0)
        active_defaults = st.selectbox("Incidents de paiement actifs", options=[0, 1, 2, 3], index=0)
        loan_duration_months = st.selectbox("Duree (mois)", options=[12, 24, 36, 48, 60], index=2)
    submitted = st.form_submit_button("Evaluer le dossier")

if submitted:
    #J'ai du mettre ça pour corriger une erreur de ruff et mypy
    payload: dict[str, Any] = {
        "client_id": client_id,
        "person_age": person_age,
        "person_income": person_income,
        "loan_amnt": loan_amnt,
        "credit_score": credit_score,
        "active_defaults": active_defaults,
        "loan_duration_months": loan_duration_months,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        response.raise_for_status()
        data = response.json()
        if data["is_approved"]:
            st.success(f"ACCORDE - Score de risque : {data['risk_score']:.2%}")
        else:
            st.error(f"REFUSE - Score de risque : {data['risk_score']:.2%}")
        st.info(data["decision_rationale"])
        st.caption(f"Modele PyTorch charge : {data['model_loaded']}")
    except requests.RequestException as exc:
        st.error(f"Impossible de joindre l'API ({API_URL}). Lancez d'abord uvicorn : {exc}")
