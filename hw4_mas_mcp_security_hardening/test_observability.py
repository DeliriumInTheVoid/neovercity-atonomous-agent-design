"""Перевіряємо справжню серіалізацію RunTree без підключення до LangSmith."""

import json

import pytest

from . import observability
from .observability import PROJECT, Trace


class RecordingClient:
    def __init__(self):
        self.runs = []
        self.flushed = False

    def create_run(self, **run):
        self.runs.append(run)

    def flush(self, *, timeout):
        assert timeout > 0
        self.flushed = True


@pytest.mark.parametrize("engine", ["langgraph", "crewai"])
def test_completed_spans_are_published(engine, monkeypatch, tmp_path):
    monkeypatch.setenv("HW4_LANGSMITH", "1")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-only")
    client = RecordingClient()
    trace = Trace(engine, "fixture")
    trace.root.ls_client = client
    with trace.span("triage", "llm") as span:
        span["action"] = "orders"
    with pytest.raises(ValueError):
        with trace.span("check_order_status", "tool"):
            raise ValueError("private@example.net")
    trace.save(tmp_path / "tree.json", "error")
    root, child, failed = client.runs
    assert client.flushed and root["session_name"] == PROJECT
    assert root["outputs"]["status"] == "error"
    assert child["outputs"]["action"] == "orders" and failed["error"] == "ValueError"
    assert all(r["end_time"] and r["trace_id"] == root["id"] for r in client.runs)
    assert child["parent_run_id"] == failed["parent_run_id"] == root["id"]
    assert "private@example.net" not in str(client.runs)


@pytest.mark.parametrize("mode", ["local", "missing_key", "unavailable"])
def test_local_file_survives_export_failure(mode, tmp_path, monkeypatch, capsys):
    attempts = []
    path = tmp_path / "tree.json"

    def fail(root):
        attempts.append(path.exists())
        raise OSError("sensitive value")

    monkeypatch.setattr(observability, "publish", fail)
    if mode != "local":
        monkeypatch.setenv("HW4_LANGSMITH", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "" if mode == "missing_key" else "test-only")
    Trace("langgraph", "fixture").save(path, "processed")
    assert json.loads(path.read_text(encoding="utf-8"))["outputs"]["status"] == "processed"
    assert attempts == ([True] if mode == "unavailable" else [])
    err = capsys.readouterr().err
    assert bool(err) == (mode != "local") and "sensitive value" not in err
