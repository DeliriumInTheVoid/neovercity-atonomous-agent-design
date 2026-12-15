"""Керування діалогом та відновленням через SqliteSaver."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from time import perf_counter

from langgraph.checkpoint.sqlite import SqliteSaver

from .knowledge import KnowledgeBase
from .plan_execute import build_graph, validate_request
from .react import Limits
from .settings import RUNTIME, create_model


@contextmanager
def open_graph(directory: Path = RUNTIME, *, model=None, knowledge=None, limits=Limits()):
    directory.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(directory / "checkpoints.db")) as saver:
        yield build_graph(model or create_model(), knowledge or KnowledgeBase(), directory / "orders.db", saver, limits)


def snapshot(graph, thread_id: str):
    return graph.get_state({"configurable": {"thread_id": thread_id}})


@contextmanager
def _command(graph, thread_id: str, command: str, **options):
    """Одна зміна діалогу за раз, включно з перевіркою рішення та записом журналу."""
    if command == "state":
        yield snapshot(graph, thread_id)
        return
    # Файл блокування окремий від checkpoints.db, куди пише сам граф.
    # Закриття з'єднання звільняє блокування навіть після аварійного виходу CLI.
    saver = graph.checkpointer
    with saver.lock:
        database = saver.conn.execute("PRAGMA database_list").fetchone()[2]
    locks = Path(database).parent / "locks"
    locks.mkdir(exist_ok=True)
    name = hashlib.sha256(thread_id.encode()).hexdigest()
    with closing(sqlite3.connect(locks / f"{name}.db", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            raise ValueError("Інша команда вже змінює цей діалог. Перевірте state.") from exc
        yield _execute(graph, thread_id, command, **options)


def execute(graph, thread_id: str, command: str, **options):
    with _command(graph, thread_id, command, **options) as result:
        return result


def _execute(graph, thread_id: str, command: str, *, query="", mode="plan", request_id=None):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    previous = graph.get_state(config)
    inputs = None
    if command == "ask":
        if previous.next:
            raise ValueError("Є незавершена дія. Перегляньте state та завершіть попередній запит.")
        inputs = {"query": query, "mode": mode}
        # Відхиляємо помилкові дані до першого checkpoint, щоб діалог залишився доступним.
        validate_request(inputs)
    elif command in ("approve", "reject"):
        state = previous.values
        if previous.next != ("place_order",) or state.get("decision") or request_id != state.get("run_id"):
            raise ValueError("Немає поточного запиту з цим ідентифікатором.")
        decision = {"action": command, "request_id": request_id}
        # Окремий checkpoint рішення дозволяє повторити лише запис після збою SQLite.
        graph.update_state(config, {"decision": decision}, as_node="executor")
    elif command == "resume":
        if not previous.next:
            raise ValueError("Немає перерваного виконання.")
        if "place_order" in previous.next and not previous.values.get("decision"):
            raise ValueError("Перед записом потрібне approve або reject.")
    else:
        raise ValueError("Невідома команда.")
    graph.invoke(inputs, config)
    return graph.get_state(config)


def record(graph, thread_id: str, command: str, *, directory: Path | None = None, **kwargs) -> dict:
    started = perf_counter()
    with _command(graph, thread_id, command, **kwargs) as result:
        state = result.values
        trace = {
            "thread_id": thread_id, "command": command, "elapsed_s": round(perf_counter() - started, 3),
            "next": list(result.next), "history_size": len(state.get("history", [])),
            **{key: state[key] for key in ("run_id", "query", "catalog", "mode", "status", "remaining", "answer",
                                          "events", "offers", "proposal", "decision") if key in state},
        }
        if directory is not None and command != "state":
            save_trace(directory / trace["run_id"] / "trajectory.json", trace)
        return trace


def save_trace(path: Path, trace: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
