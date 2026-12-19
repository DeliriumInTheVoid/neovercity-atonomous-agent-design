"""Власні порти і дані ДЗ 5, спільні інтерпретатор та конфігурація mise."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
DB = RUNTIME / "agent_state.db"
JOURNAL = RUNTIME / "bookings.db"


def chat_model():
    from langchain_openai import ChatOpenAI

    provider = os.getenv("HW5_PROVIDER", "local")
    if provider == "local":
        name = "Qwen3.8-27B-Q6_K"
        endpoint = os.getenv("HW5_LLM_URL", "http://127.0.0.1:8082/v1")
        token = "local"
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
    elif provider == "openrouter":
        name = "openai/gpt-4.1-mini"
        endpoint = "https://openrouter.ai/api/v1"
        token = os.environ["OPENROUTER_API_KEY"]
        extra = {"provider": {"require_parameters": True}}
    else:
        raise ValueError("HW5_PROVIDER має бути local або openrouter.")
    return ChatOpenAI(model=os.getenv("HW5_MODEL", name), base_url=endpoint, api_key=token,
                      temperature=0, timeout=45, max_retries=0, use_responses_api=False, extra_body=extra)


def server_options():
    # Лише дочірній процес адаптує адреси для бібліотеки ДЗ 2.
    return dict(command=sys.executable, args=["-m", "hw5_final_project.mcp_server"],
                env={"OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(ROOT.parent), "PYTHONIOENCODING": "utf-8",
                     "HW2_ORS_BASE_URL": f"http://127.0.0.1:{os.getenv('HW5_ORS_PORT', '8091')}/ors",
                     "HW2_SEARXNG_URL": f"http://127.0.0.1:{os.getenv('HW5_SEARXNG_PORT', '8092')}"})
