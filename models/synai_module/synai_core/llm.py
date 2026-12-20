"""DeepSeek model configuration for chemistry Q&A and route analysis."""
import os

from langchain.chat_models import init_chat_model


MODEL_NAME = "deepseek-v4-flash"


def _build_model(model_name: str, *, temperature: float, max_tokens: int):
    if model_name.lower() != MODEL_NAME:
        raise ValueError(f"Only {MODEL_NAME} is supported")
    return init_chat_model(
        f"deepseek:{MODEL_NAME}",
        api_key=os.getenv("SYNAI_DEEPSEEK_API_KEY") or None,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_global_model(model_name: str = MODEL_NAME):
    return _build_model(model_name, temperature=0.3, max_tokens=8192)


def build_analysis_model(model_name: str = MODEL_NAME, global_model=None):
    """Keep the agent's existing call signature and use separate analysis settings."""
    return _build_model(model_name, temperature=1, max_tokens=2048)
