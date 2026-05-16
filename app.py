"""Streamlit UI for pair-based signature verification.

Pair-based models compare two signatures, so the user uploads BOTH:
  - Query: the signature being verified
  - Reference: a known-genuine signature for the claimed identity
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from verify import verify, verify_all_models

st.set_page_config(page_title="Signature Verifier", layout="centered")
st.title("Signature Verifier (pair-based)")

st.caption(
    "Upload a **query** signature (the one you want to verify) and a **reference** "
    "signature you know is genuine for the claimed identity. The model decides "
    "whether the two are from the same author."
)

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Logistic Regression", "SVM (RBF)", "Random Forest", "XGBoost"],
    index=1,
)


def _save(upload):
    """Persist a Streamlit upload to a temp file so verify() can read it from disk."""
    suffix = Path(upload.name).suffix or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(upload.getbuffer())
    tmp.close()
    return tmp.name


col1, col2 = st.columns(2)
with col1:
    st.subheader("Query")
    query_up = st.file_uploader("Signature to verify", type=["png", "jpg", "jpeg"], key="q")
with col2:
    st.subheader("Reference")
    ref_up = st.file_uploader("Known-genuine signature", type=["png", "jpg", "jpeg"], key="r")

if not query_up or not ref_up:
    st.info("Upload both a query and a reference signature to verify.")
    st.stop()

query_path = _save(query_up)
ref_path   = _save(ref_up)

with col1:
    st.image(Image.open(query_path), caption=query_up.name, use_container_width=True)
with col2:
    st.image(Image.open(ref_path), caption=ref_up.name, use_container_width=True)

# Primary verdict
result = verify(query_path, ref_path, model_name=model_choice)
verdict_color = "🟢" if "Genuine" in result["verdict"] else "🔴"
st.subheader(f"{verdict_color} Verdict: {result['verdict']}")
st.caption(f"Model used: **{result['model_used']}**  ·  "
           f"Confidence: **{result['confidence']:.4f}**")

# Comparison across all models
with st.expander("🔍 Compare All Models"):
    all_results = verify_all_models(query_path, ref_path)
    df = pd.DataFrame([
        {"Model": r["model_used"], "Verdict": r["verdict"],
         "Confidence": f"{r['confidence']:.4f}"}
        for r in all_results
    ])
    st.table(df)

    verdicts = {r["verdict"] for r in all_results}
    if len(verdicts) == 1:
        st.success(f"✅ All models agree: {verdicts.pop()}")
    else:
        st.warning("⚠️ Models disagree on this pair.")
