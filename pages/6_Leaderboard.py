import streamlit as st
from module.ai_explained import explain_leaderboard

lb = st.session_state.get("leaderboard")
problem = st.session_state.get("problem")
target = st.session_state.get("target")

st.title("Leaderboard")

if lb is not None:

    st.dataframe(lb)

    if st.button("Explain"):

        explanation = explain_leaderboard(lb, problem, target)

        st.write(explanation)