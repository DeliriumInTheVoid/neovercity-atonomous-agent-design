"""Сервіси ДЗ №3. Типово використовується локальна модель курсу."""

import os
from pathlib import Path

from langchain_openai import ChatOpenAI


PROJECT = Path(__file__).resolve().parent
RUNTIME = PROJECT / ".runtime"


def create_model() -> ChatOpenAI:
    provider = os.getenv("HW3_PROVIDER", "local")
    if provider == "local":
        url = os.getenv("HW3_LLM_URL", "http://127.0.0.1:8082/v1")
        model, key = "Qwen3.8-27B-Q6_K", "local"
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
    elif provider == "openrouter":
        url, model = "https://openrouter.ai/api/v1", "openai/gpt-4.1-mini"
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("Для OpenRouter задайте OPENROUTER_API_KEY.")
        extra = {"provider": {"require_parameters": True}}
    else:
        raise ValueError("Оберіть HW3_PROVIDER=local або openrouter.")
    return ChatOpenAI(model=os.getenv("HW3_MODEL", model), base_url=url, api_key=key, extra_body=extra,
                      use_responses_api=False, max_retries=0, timeout=90, temperature=0)
