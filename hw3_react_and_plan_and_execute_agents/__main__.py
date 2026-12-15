"""Командний інтерфейс. Кожен запуск є окремим процесом."""

import argparse
import json
import sys
from pathlib import Path

from .session import open_graph, record
from .settings import RUNTIME


def describe(trace):
    if "run_id" not in trace:
        return "Діалог ще не розпочато."
    lines = [f"Стан {trace['status']} · наступний вузол {', '.join(trace['next']) or '—'}", trace["answer"]]
    if trace.get("catalog") == "shop":
        builds = []
    elif trace.get("proposal"):
        builds = [trace["proposal"]]
    else:
        builds = [b for b in trace["offers"] if b["build_id"] in trace["answer"]]
    for build in builds:
        lines.append(f"\n{build['build_id']} · {build['total_uah']} грн · {build['score']} навчальних балів")
        lines.extend(f"  {part} — {price} грн" for part, price in build["parts_uah"].items())
    if trace["next"] == ["place_order"] and not trace["decision"]:
        lines.append(f"\napprove {trace['run_id']}  /  reject {trace['run_id']}")
    return "\n".join(lines)


def chat(graph, thread, directory, mode):
    """Під час паузи приймаємо тільки явне рішення щодо показаного товару."""
    print("Shopping Agent · навушники та ПК · лише навчальні дані · /exit для виходу")
    trace = record(graph, thread, "state")
    if trace["next"] or "run_id" in trace:
        print(describe(trace))
    while True:
        pending = trace["next"] == ["place_order"] and not trace.get("decision")
        prompt = "Рішення [approve/reject] > " if pending else "Ви > "
        try:
            text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text == "/exit":
            return
        if not text:
            continue
        if pending:
            if text not in ("approve", "reject"):
                print("Введіть approve, reject або /exit. Рішення ще не записано.")
                continue
            command, options = text, {"request_id": trace["run_id"]}
        elif trace["next"]:
            if text != "/resume":
                print("Щоб продовжити перерваний запуск, введіть /resume.")
                continue
            command, options = "resume", {}
        else:
            command, options = "ask", {"mode": mode, "query": text}
        trace = record(graph, thread, command, directory=directory, **options)
        print(describe(trace))


def main():
    parser = argparse.ArgumentParser(description="Shopping Agent · навчальний каталог навушників і ПК.")
    parser.add_argument("--thread", default="pc", help="Ідентифікатор діалогу")
    parser.add_argument("--dir", type=Path, default=RUNTIME, help="Каталог SQLite та логів")
    parser.add_argument("--json", action="store_true", help="Повний JSON із траєкторією")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="Написати агенту")
    ask.add_argument("query")
    interactive = commands.add_parser("chat", help="Діалог із підтвердженням у терміналі")
    for subcommand in (ask, interactive):
        subcommand.add_argument("--mode", choices=["react", "plan"], default="plan")
    for name in ("approve", "reject"):
        commands.add_parser(name).add_argument("request_id")
    for name in ("state", "resume", "graph"):
        commands.add_parser(name)
    args = parser.parse_args()
    if not args.thread.strip():
        parser.error("Порожній ідентифікатор діалогу.")
    try:
        with open_graph(args.dir) as graph:
            if args.command == "chat":
                return chat(graph, args.thread, args.dir, args.mode)
            if args.command == "graph":
                print(graph.get_graph().draw_mermaid())
                return
            trace = record(graph, args.thread, args.command, directory=args.dir, query=getattr(args, "query", ""),
                           mode=getattr(args, "mode", "plan"), request_id=getattr(args, "request_id", None))
            print(json.dumps(trace, ensure_ascii=False) if args.json else describe(trace))
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
