import streamlit as st

df = st.session_state.get("data")

st.title("Setup")

if df is not None:

    target = st.selectbox("Target", df.columns)

    problem = st.radio("Problem Type", ["classification","regression","clusterers"])

    st.session_state["target"] = target
    st.session_state["problem"] = problem