"""Запуск, перегляд і відновлення сесії з файлового SQLite."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

from langgraph.checkpoint.serde.types import RESUME
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from openai import OpenAIError
from pydantic import ValidationError

from .knowledge import KnowledgeBase
from .plan_execute import build_graph, conversation, with_reply
from .schemas import Approval, ClarificationReply
from .settings import RUNTIME_DIR


@contextmanager
def open_graph(db: Path, *, model=None):
    db.parent.mkdir(parents=True, exist_ok=True)
    graph = build_graph(
        model,
        KnowledgeBase(),
        db.with_name(f"{db.stem}.bookings.db"),
    )
    with SqliteSaver.from_conn_string(str(db)) as saver:
        yield graph.compile(checkpointer=saver)


@contextmanager
def exclusive_thread(db: Path, thread_id: str):
    # Окрема транзакція серіалізує start/resume одного thread_id між процесами.
    folder = db.with_name(f"{db.name}.locks")
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(thread_id.encode()).hexdigest()
    with closing(sqlite3.connect(folder / key, timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            raise ValueError("Цю сесію вже виконує інший процес.") from error
        yield


def saved_booking_decision(graph, snapshot) -> dict | None:
    if decision := snapshot.values.get("booking_decision"):
        return decision
    # Старі сесії та збій між resume і checkpoint можуть лишити відповідь у записах завдання.
    task_ids = {task.id for task in snapshot.tasks for item in task.interrupts if item.value["action"] == "book_stay"}
    if task_ids:
        checkpoint = graph.checkpointer.get_tuple(snapshot.config)
        for task_id, channel, replies in checkpoint.pending_writes or ():
            if task_id in task_ids and channel == RESUME and replies:
                try:
                    return Approval.model_validate(replies[0]).model_dump(mode="json")
                except ValidationError:
                    # Помилкове редагування не дає дозволу на запис.
                    return None
    return None


def session_status(graph, snapshot, thread_id: str) -> dict:
    values = snapshot.values
    if not values:
        return {"thread_id": thread_id, "status": "missing"}
    interruptions = [{**item.value, "id": item.id} for task in snapshot.tasks for item in task.interrupts]
    if not snapshot.next and values.get("status") == "clarification":
        # Старі сесії завершували граф на запитанні. ID checkpoint однозначно визначає це запитання.
        interruptions = [{
            "action": "clarify", "message": values["answer"],
            "id": snapshot.config["configurable"]["checkpoint_id"],
        }]
    status = "paused" if snapshot.next else values.get("status")
    decision = saved_booking_decision(graph, snapshot)
    if decision:
        status = "booking_pending"
        interruptions = []
        decision = {**decision, "details": decision["args"] or values["next_call"]["args"]}
    elif interruptions:
        status = "clarification" if interruptions[0]["action"] == "clarify" else "awaiting_approval"
    count = len(values.get("results", []))
    return {
        "thread_id": thread_id,
        "run_id": values.get("run_id"),
        "status": status,
        "booking_decision": decision,
        "messages": conversation(values),
        "current_step": values.get("current_step", count),
        "completed": values.get("completed", status in {"finished", "rejected", "step_limit"}),
        "query": values.get("query"),
        "goal": values.get("goal"),
        "plan": values.get("plan", []),
        "pending": values.get("pending", []),
        "completed_steps": count,
        "results": values.get("results", []),
        "decisions": values.get("decisions", []),
        "next_nodes": list(snapshot.next),
        "interrupts": interruptions,
        "answer": values.get("answer"),
    }


def run_session(
    graph, thread_id: str, *, query=None, resume=False, approval=None,
    reply=None, interrupt_id=None, pause=False,
) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    status = session_status(graph, snapshot, thread_id)
    if query is not None:
        if not 3 <= len(query.strip()) <= 3000:
            raise ValueError("Запит має містити від 3 до 3000 символів.")
        if status["status"] != "missing":
            raise ValueError("Цей thread_id вже існує. Використайте status, resume або новий thread_id.")
        graph_input = {"query": query}
    elif resume:
        interrupts = status.get("interrupts", [])
        graph_input = None
        if status["status"] == "booking_pending":
            if any(value is not None for value in (approval, reply, interrupt_id)):
                raise ValueError("Рішення вже збережено. Щоб завершити крок, виконайте resume без нового рішення та ID.")
        elif interrupts:
            pending = interrupts[0]
            if interrupt_id != pending["id"]:
                raise ValueError("Вкажіть --interrupt-id саме того запиту, який ви переглянули.")
            if pending["action"] == "clarify":
                if approval is not None or reply is None:
                    raise ValueError("Для уточнення вкажіть --reply з відповіддю на запитання.")
                response = ClarificationReply(reply=reply)
            else:
                if approval is None or reply is not None:
                    raise ValueError("Для бронювання потрібне рішення approve, reject або edit.")
                response = approval
            if snapshot.next:
                graph_input = Command(resume={interrupt_id: response.model_dump(mode="json")})
            else:
                graph.update_state(config, with_reply(snapshot.values, response.reply), as_node="planner")
        elif not snapshot.next:
            raise ValueError("Для цього thread_id немає кроків, що очікують відновлення.")
        elif any(value is not None for value in (approval, reply, interrupt_id)):
            raise ValueError("Звичайна пауза відновлюється без рішення, відповіді чи ID.")
    else:
        return status
    result = graph.invoke(graph_input, config, interrupt_after=["executor"] if pause else None, durability="sync")
    if pause and result.get("booking_decision"):
        # Пауза потрібна після цілого кроку, а не між збереженням рішення та записом.
        graph.invoke(None, config, interrupt_after=["executor"], durability="sync")
    return session_status(graph, graph.get_state(config), thread_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=RUNTIME_DIR / "agent_state.db", help="Шлях до файлу стану SQLite.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "status", "resume"):
        command = commands.add_parser(name)
        command.add_argument("thread_id")
        if name != "status":
            command.add_argument("--pause-after-step", action="store_true")
        if name == "start":
            command.add_argument("query")
        if name == "resume":
            response = command.add_mutually_exclusive_group()
            response.add_argument("--decision", choices=["approve", "reject", "edit"])
            response.add_argument("--reply", help="Відповідь на запитання агента.")
            command.add_argument("--interrupt-id", help="ID переглянутого запиту з interrupts[].id.")
            command.add_argument("--reason", default="")
            command.add_argument("--edit-file", type=Path, help="JSON з повними параметрами бронювання.")
            command.add_argument("--allow-duplicate", action="store_true", help="Дозволити ще один ідентичний запис.")
    args = parser.parse_args()

    try:
        thread_id = args.thread_id.strip()
        if not 1 <= len(thread_id) <= 128:
            raise ValueError("thread_id має містити від 1 до 128 символів.")
        db = args.db.resolve()
        if args.command != "start" and not db.is_file():
            if args.command == "status":
                print(json.dumps({"thread_id": thread_id, "status": "missing"}, ensure_ascii=False))
                return 0
            raise ValueError("Файл стану не знайдено.")
        approval = None
        if args.command == "resume":
            if args.decision:
                changes = json.loads(args.edit_file.read_text(encoding="utf-8-sig")) if args.edit_file else None
                approval = Approval(
                    decision=args.decision, args=changes, reason=args.reason, allow_duplicate=args.allow_duplicate,
                )
            elif args.edit_file or args.reason or args.allow_duplicate:
                raise ValueError("--edit-file, --reason та --allow-duplicate потребують --decision.")
        thread_lock = nullcontext() if args.command == "status" else exclusive_thread(db, thread_id)
        with thread_lock, open_graph(db) as graph:
            result = run_session(
                graph, thread_id,
                query=getattr(args, "query", None),
                resume=args.command == "resume",
                approval=approval,
                reply=getattr(args, "reply", None),
                interrupt_id=getattr(args, "interrupt_id", None),
                pause=getattr(args, "pause_after_step", False),
            )
    except OpenAIError as error:
        print(f"Помилка запиту до моделі ({type(error).__name__}). Перевірте налаштування провайдера.", file=sys.stderr)
        return 1
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"Помилка запуску. {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
