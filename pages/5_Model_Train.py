import streamlit as st
from module.preprocessing import preprocess
from module.training import train_classification, train_regression

df = st.session_state.get("data")
target = st.session_state.get("target")
problem = st.session_state.get("problem")

st.title("Train Models")

if df is not None:

    X, y = preprocess(df, target)

    if st.button("Train"):

        if problem == "classification":
            leaderboard = train_classification(X, y)
        else:
            leaderboard = train_regression(X, y)

        st.session_state["leaderboard"] = leaderboard

        st.dataframe(leaderboard)