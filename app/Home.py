import streamlit as st

st.set_page_config(page_title="AquaGuard AI", page_icon="🌧️", layout="wide")

st.title("🌧️ AquaGuard AI")
st.subheader("Multimodal Flood Risk Assessment and Evidence-Grounded Decision Support")

st.info(
    "Starter interface only. No live flood monitoring, validated prediction model, "
    "or official emergency alert is connected yet."
)

st.markdown(
    """
    ### Study area
    Bhubaneswar, Odisha, India

    ### Research modules planned
    - Geospatial and rainfall data preparation
    - Flood susceptibility baseline modelling
    - Satellite-based inundation analysis
    - Uncertainty and explainability
    - Evidence-grounded RAG and agent workflows
    """
)
