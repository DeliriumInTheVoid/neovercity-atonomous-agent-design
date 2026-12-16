"""Тести ізольовані від облікового запису LangSmith навіть при запуску через mise."""

import pytest

from . import crew


@pytest.fixture(autouse=True)
def isolated_services(monkeypatch, tmp_path):
    monkeypatch.setattr(crew, "RUNTIME", tmp_path / "runtime")
    monkeypatch.delenv("HW4_LANGSMITH", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
