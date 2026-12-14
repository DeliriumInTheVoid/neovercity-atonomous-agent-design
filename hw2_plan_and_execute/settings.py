"""Локальні шляхи й модель ДЗ 2."""

import os
from pathlib import Path

from langchain_openai import ChatOpenAI


PROJECT_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_DIR / ".runtime"
BORDERS_DIR = PROJECT_DIR.parent / "common_car_road_trip" / "maps" / "borders"


def create_chat_model() -> ChatOpenAI:
    provider = os.getenv("HW2_PROVIDER", "local")
    if provider == "local":
        return ChatOpenAI(
            model=os.getenv("HW2_MODEL", "Qwen3.8-27B-Q6_K"),
            base_url=os.getenv("HW2_LLM_URL", "http://127.0.0.1:8082/v1"),
            api_key="local",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            use_responses_api=False,
            temperature=0,
            timeout=90,
            max_retries=0,
        )
    if provider == "openrouter":
        token = os.getenv("OPENROUTER_API_KEY")
        if not token:
            raise ValueError("Для HW2_PROVIDER=openrouter потрібна OPENROUTER_API_KEY.")
        return ChatOpenAI(
            model=os.getenv("HW2_MODEL", "openai/gpt-4.1-mini"),
            base_url="https://openrouter.ai/api/v1",
            api_key=token,
            extra_body={"provider": {"require_parameters": True}},
            use_responses_api=False,
            temperature=0,
            timeout=90,
            max_retries=0,
        )
    raise ValueError("HW2_PROVIDER має бути local або openrouter.")
