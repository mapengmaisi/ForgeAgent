from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI


def create_model(model: str = "deepseek-chat", temperature: float = 0, *, timeout_seconds: float = 45) -> ChatOpenAI:
    load_dotenv(override=True)
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key or None,
        base_url=base_url or None,
        timeout=timeout_seconds,
        max_retries=0,
    )
