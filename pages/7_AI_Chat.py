import streamlit as st
from langchain_groq import ChatGroq

st.title("AI Assistant")

question = st.text_input("Ask about your dataset or models")

if question:

    llm = ChatGroq(
        model="llama3-70b-8192",
        temperature=0.3
    )

    response = llm.invoke(question)

    st.write(response.content)