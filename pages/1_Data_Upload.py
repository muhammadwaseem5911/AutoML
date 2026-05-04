import streamlit as st
from module.data_loader import load_data

st.title("Upload Data")

file = st.file_uploader("Upload CSV/Excel")

if file:
    df = load_data(file)
    st.session_state["data"] = df
    st.dataframe(df.head())