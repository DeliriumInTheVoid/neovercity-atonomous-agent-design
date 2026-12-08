"""Структурована траєкторія виконання і збереження JSON."""

import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .constants import TRAJECTORY_PATH


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def write_json(path: Path, payload: dict) -> None:
    """Замінює готовий JSON одним перейменуванням у тому самому каталозі."""
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(_json_safe(payload), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save_runs(runs: list[dict]) -> None:
    """Додай завершені запуски, щоб зберегти зв'язок зі старими результатами."""
    history = []
    if TRAJECTORY_PATH.exists():
        history = json.loads(TRAJECTORY_PATH.read_text(encoding="utf-8"))["runs"]
    write_json(TRAJECTORY_PATH, {"status": "recorded", "runs": [*history, *runs]})


class TrajectoryLogger:
    def __init__(self, query: str) -> None:
        self.run_id = str(uuid4())
        self.query = query
        self.started_at = timestamp()
        self.start = time.monotonic()
        self.events: list[dict] = []

    @property
    def elapsed_ms(self) -> int:
        return round((time.monotonic() - self.start) * 1000)

    @contextmanager
    def step(self, step_number: int, node_name: str, inputs: object):
        start = time.monotonic()
        event = {
            "step_number": step_number,
            "node_name": node_name,
            "input": inputs,
            "output": None,
            "tool_calls": [],
            "timestamp": timestamp(),
            "duration_ms": None,
        }
        self.events.append(event)
        try:
            yield event
        except BaseException as error:
            # Текст помилки від зовнішнього API може містити дані запиту.
            event["error"] = type(error).__name__
            raise
        finally:
            event["duration_ms"] = round((time.monotonic() - start) * 1000)
