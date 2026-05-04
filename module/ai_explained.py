import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

def get_llm():

    api_key = os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        groq_api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0.3
    )

    return llm
def explain_leaderboard(df, problem_type, target):

    llm = get_llm()

    prompt = f"""
    You are a senior ML engineer.

    Problem: {problem_type}
    Target: {target}

    Leaderboard:
    {df.to_string(index=False)}

    Explain:
    1. Best model
    2. Why best
    3. Compare top 3
    4. Recommendation
    """

    return llm.invoke(prompt).content