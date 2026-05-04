import streamlit as st

st.title("EDA")

df = st.session_state.get("data")

if df is not None:
    st.write(df.describe())