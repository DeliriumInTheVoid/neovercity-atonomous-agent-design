"""Наскрізні сценарії з реальною моделлю, Chroma, stdio MCP та повторним відкриттям SQLite."""

import re
import time
from dataclasses import dataclass
from datetime import date
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langsmith import tracing_context

from hw1_react_agent.logger import write_json
from .hitl import resume
from .mas_langgraph import open_graph
from .observability import metrics, save_trace
from .settings import ROOT

FUEL = "Оціни пальне на 400 км при витраті 7,5 л/100 км і ціні 2 EUR за літр."
STAY = "Забронюй Hotel Park на 2 ночі з 2027-06-02 за 140 EUR загалом. Це навчальний запис."
ORIGINAL = dict(hotel="Hotel Park", check_in="2027-06-02", nights=2, total_eur=140)
EDIT = dict(hotel="Hotel Park", check_in="2027-06-02", nights=3, total_eur=210)


@dataclass(frozen=True)
class Scenario:
    query: str
    roles: tuple
    tools: tuple
    contains: tuple
    decision: str = ""
    document: str = ""
    fact: str = ""


SCENARIOS = [
    Scenario(FUEL, ("tech",), ("estimate_fuel_budget",), ("30", "60", "EUR")),
    Scenario(FUEL + " Також визнач дату виїзду через 2 тижні від сьогодні.",
             ("tech",), ("estimate_fuel_budget", "get_current_date"), ("30", "60")),
    Scenario("За базою знань поясни, що перевірити перед купівлею електронної віньєтки. Наведи джерело.",
             ("researcher",), ("search_knowledge",), ("asfinag.at",),
             document="road-tolls", fact=r"номерн|реєстрац|клас"),
    Scenario(FUEL + " Також знайди в базі знань вимоги до страхування авто за кордоном з джерелом.",
             ("tech", "researcher"), ("estimate_fuel_budget", "search_knowledge"), ("60", "europa.eu"),
             document="motor-insurance", fact=r"зелен\w* карт|green card|страхов\w* сертифікат|покрит\w*|поліс.{0,50}транзит"),
    Scenario(STAY, ("billing",), ("book_stay",), ("140.00",), "approve"),
    Scenario(STAY, ("billing",), (), ("відхилено",), "reject"),
    Scenario(STAY, ("billing",), ("book_stay",), ("210.00",), "edit"),
    Scenario("Перевір у базі знань умови вибору готелю для автоподорожі перед бронюванням. "
             "Зараз потрібна лише оцінка пропозиції готелю без запису.",
             ("billing",), ("search_knowledge",), ("eccnet.eu",),
             document="accommodation", fact=r"скасуван|паркуван|рецепці"),
]


def date_in_answer(answer, result):
    """Перевіряємо дату виїзду, включно з українським записом місяця."""
    try:
        target = date.fromisoformat(result["target_date"]["iso_date"])
        today = date.fromisoformat(result["current_date"]["iso_date"])
    except (TypeError, KeyError, ValueError):
        return False
    months = "січня лютого березня квітня травня червня липня серпня вересня жовтня листопада грудня".split()
    forms = (target.isoformat(), target.strftime("%d.%m.%Y"), f"{target.day} {months[target.month-1]} {target.year}")
    return (target - today).days == 14 and any(
        re.search(r"(?<!\d)" + re.escape(form) + r"(?!\d)", answer.lower()) for form in forms)


def check_results(scenario, answer, results):
    if sorted(r["call"]["tool"] for r in results) != sorted(scenario.tools):
        return False
    for item in results:
        call, result = item["call"], item["result"]
        if call["tool"] == "get_current_date":
            if call["args"] not in (dict(offset=2, unit="weeks"), dict(offset=14, unit="days")):
                return False
            if not date_in_answer(answer, result):
                return False
        if call["tool"] == "estimate_fuel_budget":
            if (result.get("cost"), result.get("liters"), result.get("currency")) != (60, 30, "EUR"):
                return False
        if call["tool"] == "search_knowledge":
            if result.get("provider") != "ChromaDB" or not re.search(scenario.fact, answer, re.I):
                return False
            if not any(d["id"] == scenario.document and d["source"] in answer for d in result.get("documents", [])):
                return False
        if call["tool"] == "book_stay":
            expected = EDIT if scenario.decision == "edit" else ORIGINAL
            if (result.get("status") != "simulated_booking" or result.get("decision") != scenario.decision
                    or call["args"] != expected or result.get("details") != expected):
                return False
    return True


def run_case(graph, scenario):
    config = {"configurable": {"thread_id": uuid4().hex}}
    start = time.monotonic()
    state = graph.invoke({"messages": [HumanMessage(content=scenario.query)]}, config, durability="sync")
    paused = bool(state.get("__interrupt__"))
    proposal_ok = not paused
    if paused:
        with open_graph() as reopened:
            snapshot = reopened.get_state(config)
            pending = [i for task in snapshot.tasks for i in task.interrupts]
            if (snapshot.next != ("approval_gate",) or len(pending) != 1
                    or len(state["__interrupt__"]) != 1 or pending[0].id != state["__interrupt__"][0].id):
                raise RuntimeError("Переривання змінилося. Автоматичне погодження скасовано.")
            proposal = pending[0].value
            proposal_ok = (scenario.query == STAY and proposal == state["__interrupt__"][0].value
                           and proposal.get("action") == "book_stay" and proposal.get("args") == ORIGINAL)
            action = scenario.decision if proposal_ok and scenario.decision else "reject"
            reply = resume(action, EDIT if action == "edit" else None, interrupt_id=pending[0].id)
            state = reopened.invoke(reply, config, durability="sync")
    elapsed = round((time.monotonic() - start) * 1000)
    stats = metrics(state["trajectory"])
    answer = state["answer"]
    passed = (proposal_ok and state["completed"] and paused == bool(scenario.decision)
              and state["status"] == ("rejected" if scenario.decision == "reject" else "ok")
              and stats["agents_used"] == ["supervisor", *scenario.roles]
              and sorted(stats["tools_called"]) == sorted(scenario.tools)
              and all(fragment in answer for fragment in scenario.contains)
              and check_results(scenario, answer, state["results"]))
    expected = {"roles": scenario.roles, "tools": scenario.tools, "contains": scenario.contains,
                "decision": scenario.decision, "document": scenario.document, "fact": scenario.fact}
    return (dict(query=scenario.query, expected_behavior=expected, actual=answer, status=state["status"],
                 interrupted=paused, latency_ms=elapsed, **stats, **{"pass": passed}), state["trajectory"])


def main():
    rows, runs = [], []
    with tracing_context(enabled=False), open_graph() as graph:
        for i, scenario in enumerate(SCENARIOS, 1):
            key = f"EVAL-{i:02}"
            row, events = run_case(graph, scenario)
            print(key, row, flush=True)
            rows.append({"scenario_id": key, **row})
            runs.append(dict(scenario_id=key, events=events))
    for run in runs:
        save_trace(run["scenario_id"], run["events"])
    write_json(ROOT / "trajectory.json", {"runs": runs})
    write_json(ROOT / "eval_results.json", {"pass_rate": sum(r["pass"] for r in rows) / len(rows),
                                           "results": rows})
    return int(not all(row["pass"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
