import os
from langchain_groq import ChatGroq

def get_llm(temperature: float = 0.0) -> ChatGroq:
    """
    Returns an instance of ChatGroq using llama-3.3-70b-versatile.
    Raises a clear ValueError if GROQ_API_KEY environment variable is missing.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from environment variables. "
            "Please obtain a free API key at https://console.groq.com/keys and set it in your .env file."
        )
    
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=api_key,
        temperature=temperature
    )
