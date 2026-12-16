"""Інтерактивна демонстрація однієї заявки з консолі оператора."""

import argparse

from .session import execute
from .support import DEMO


def respond(prompt):
    print(prompt["message"])
    role = "Клієнт" if prompt["actor"] == "customer" else "Оператор"
    while True:
        try:
            reply = input(f"{role} ({' / '.join(prompt['options'])}) > ").strip().lower()
        except EOFError:
            return ""
        if reply in prompt["options"]:
            return reply
        print("Введіть один із наведених варіантів.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["langgraph", "crewai"])
    parser.add_argument("ticket", nargs="?", default=DEMO)
    args = parser.parse_args()
    try:
        result = execute(args.engine, args.ticket, respond)
    except Exception as exc:
        raise SystemExit(f"Сценарій перервано ({type(exc).__name__}). Перевірте модель, Redis і локальну трасу. "
                         "Перед повтором перевірте статус замовлення.") from None
    print(result["answer"])
    print("Використано токенів —", result["tokens"]["total_tokens"])


if __name__ == "__main__":
    main()
