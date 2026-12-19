"""CLI. Окремі процеси для запиту й відновлення однієї сесії."""

import argparse
import json

from langchain_core.messages import HumanMessage
from langsmith import tracing_context

from hw1_react_agent.logger import write_json
from hw2_plan_and_execute.__main__ import exclusive_thread
from .gateway import ReceiptUnavailable
from .hitl import resume
from .mas_langgraph import open_graph
from .settings import DB, RUNTIME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("thread")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--query")
    action.add_argument("--decision", choices=["approve", "reject", "edit"])
    action.add_argument("--status", action="store_true")
    action.add_argument("--recover", action="store_true")
    parser.add_argument("--interrupt-id", help="ID переглянутої пропозиції з pending[].id")
    parser.add_argument("--args", type=json.loads)
    args = parser.parse_args()
    if bool(args.decision) != bool(args.interrupt_id):
        parser.error("Для рішення потрібен --interrupt-id саме переглянутої пропозиції.")
    if (args.decision == "edit") != (args.args is not None):
        parser.error("Повні --args потрібні лише для edit.")
    config = {"configurable": {"thread_id": args.thread}}
    with tracing_context(enabled=False), exclusive_thread(DB, args.thread), open_graph() as graph:
        snapshot = graph.get_state(config)
        paused = [{**i.value, "id": i.id} for task in snapshot.tasks for i in task.interrupts]
        if args.status:
            print(json.dumps(dict(status=snapshot.values.get("status", "missing"),
                                  answer=snapshot.values.get("answer"), pending=paused), ensure_ascii=False))
            return
        if args.query is not None:
            if snapshot.next:
                parser.error("Спочатку завершіть поточний запит.")
            data = {"messages": [HumanMessage(content=args.query)]}
        elif args.recover:
            if paused or not snapshot.next:
                parser.error("Немає перерваного кроку без рішення оператора.")
            data = None
        else:
            if not paused:
                parser.error("Немає запиту на підтвердження.")
            if len(paused) != 1 or paused[0]["id"] != args.interrupt_id:
                parser.error("Ця пропозиція вже неактуальна. Перевірте --status.")
            try:
                data = resume(args.decision, args.args, interrupt_id=args.interrupt_id)
            except ValueError:
                parser.error("Перевірте параметри рішення та приберіть особисті дані.")
        try:
            result = graph.invoke(data, config, durability="sync")
        except ReceiptUnavailable:
            parser.exit(1, "Стан запису невідомий. Виконайте --recover для цього потоку.\n")
        write_json(RUNTIME / f"{result['run_id']}.json", {"events": result["trajectory"]})
        print(json.dumps({"thread": args.thread, "status": result["status"], "answer": result["answer"],
                          "pending": [{**i.value, "id": i.id} for i in result.get("__interrupt__", [])]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
