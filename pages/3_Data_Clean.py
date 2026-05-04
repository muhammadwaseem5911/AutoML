import streamlit as st

st.title("Data Cleaning")

df = st.session_state.get("data")

if df is not None:

    st.write("Original Shape:", df.shape)

    df = df.drop_duplicates()

    df = df.fillna(df.median(numeric_only=True))

    st.session_state["clean_data"] = df

    st.success("Data cleaned")

    st.dataframe(df.head())