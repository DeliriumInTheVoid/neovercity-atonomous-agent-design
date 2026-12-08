"""П’ять сценаріїв для обраної моделі й три керовані демонстрації захистів."""

import argparse
import asyncio
import json
from itertools import count

import httpx

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from .agent import AgentResponse, OpenRouterConfigurationError, create_chat_model, run_agent
from .constants import LLAMA_CPP_TEMPLATE_OPTIONS, MODEL_NAME, USE_LLAMA_CPP
from .http_transport import tool_http_session
from .logger import save_runs, timestamp, write_json
from .safety import SafetyLimits
from .testing_constants import RESULTS_PATH, SAFETY_DEMOS, SCENARIOS, SCRIPTED_MODEL_NAME


def pending_record(scenario: dict) -> dict:
    return {
        **scenario,
        "status": "not_run",
        "run_id": None,
        "actual": None,
        "steps": None,
        "tool_calls": None,
        "elapsed_ms": None,
        "max_steps_reached": None,
        "timed_out": None,
        "loop_detected": None,
        "failures": None,
    }


def _record(scenario: dict, response: AgentResponse, trace: dict, failures: list[str]) -> dict:
    status = "passed"
    if failures:
        has_partial_result = bool(response.country_rules or response.route or response.fuel_budget or response.trip_requirements)
        status = "partial" if response.status == "incomplete" and has_partial_result else "failed"
    return {
        **scenario,
        "status": status,
        "run_id": trace["run_id"],
        "actual": response.model_dump(mode="json"),
        "steps": trace["steps"],
        "tool_calls": trace["tool_calls"],
        "elapsed_ms": trace["elapsed_ms"],
        "max_steps_reached": response.status == "max_steps",
        "timed_out": response.status == "timeout",
        "loop_detected": response.status == "loop_detected",
        "failures": failures,
    }


def _assess_case(response: AgentResponse, trace: dict, expected: dict) -> list[str]:
    failures = []
    statuses = expected["status"] if isinstance(expected["status"], list) else [expected["status"]]
    if response.status not in statuses:
        failures.append(f"Статус {response.status}, очікується {expected['status']}.")

    expected_tools = set(expected["tools"])
    actual_names = [
        call["name"] for call in trace["tool_calls"]
        if not (call["name"] == "web_search" and call["args"].get("calendar") is not None)
    ]
    minimum, maximum = expected["call_range"]
    if set(actual_names) != expected_tools or not minimum <= len(actual_names) <= maximum:
        failures.append(f"Виклики інструментів відрізняються від очікування. Отримано {actual_names}.")
    if expected.get("wikipedia_coordinates"):
        before_route = actual_names[:actual_names.index("plan_route")] if "plan_route" in actual_names else []
        if before_route.count("web_search") < 2:
            failures.append("Координати обох міст треба знайти до першого виклику plan_route.")
        wiki_points = {
            str(source.coordinates.source_url): (source.coordinates.longitude, source.coordinates.latitude)
            for search in response.web_searches if search.provider == "wikipedia"
            for source in search.results if source.coordinates
        }
        if response.route is None or not response.route.waypoints or any(
            waypoint.coordinates is None or wiki_points.get(waypoint.source_url) != waypoint.coordinates
            for waypoint in response.route.waypoints
        ):
            failures.append("Точки маршруту мають містити координати й посилання з Вікіпедії.")

    rule_codes = [rule.country_code for rule in response.country_rules]
    # Для маршруту порядок істотний. Для порівняння двох незалежних країн достатньо складу.
    if expected["rule_countries"] is None:
        if response.route and rule_codes != response.route.country_codes:
            failures.append("Країни в пам’ятці ПДР мають відповідати порядку маршруту.")
    elif expected["route"]:
        if rule_codes != expected["rule_countries"]:
            failures.append(f"Неповна або невпорядкована пам’ятка ПДР. Отримано {rule_codes}.")
    elif set(rule_codes) != set(expected["rule_countries"]):
        failures.append(f"Склад країн у ПДР відрізняється від очікування. Отримано {rule_codes}.")

    if expected["rule_countries"] and not response.sources:
        failures.append("Правила потребують джерел.")

    if expected["route"] is None:
        if response.route is not None:
            failures.append("У сценарії не очікувався маршрут.")
    elif response.route is None:
        failures.append("Очікуваний маршрут відсутній.")
    else:
        fields = response.route.model_dump(include=set(expected["route"]))
        if fields != expected["route"]:
            failures.append("Міста або маршрутизатор відрізняються від очікування.")
        if mandatory := expected.get("mandatory_route_countries"):
            if [code for code in response.route.country_codes if code in mandatory] != mandatory:
                failures.append("Маршрут не підтвердив країни виїзду, транзиту й призначення.")
        elif response.route.country_codes != expected["rule_countries"]:
            failures.append("Країни маршруту відрізняються від очікування.")
        pairs = [(border.from_country, border.to_country) for border in response.route.border_crossings]
        sequence = response.route.country_sequence or []
        expected_pairs = [(a, b) for a, b in zip(sequence, sequence[1:]) if a is not None and b is not None]
        if pairs != expected_pairs or any(border.coordinates is None for border in response.route.border_crossings):
            failures.append("Перетини меж не збігаються з геометрією та послідовністю країн.")
        if not response.route.distance_km or not response.route.duration_seconds:
            failures.append("ORS не повернув відстань або тривалість маршруту.")

    if expected["requirements"] is not None and bool(response.trip_requirements) != expected["requirements"]:
        failures.append("Блок документів і страхування відрізняється від очікування.")
    elif response.trip_requirements and response.route and response.trip_requirements.country_codes != response.route.country_codes:
        failures.append("Документи відповідають іншій послідовності країн.")

    if expected["requirements"] and response.trip_requirements and response.route:
        if response.trip_requirements.covered_country_codes != response.route.country_codes:
            failures.append("Джерела документів не підтверджують усі країни маршруту.")
        if response.trip_requirements.vehicle_registration != expected.get("vehicle_registration"):
            failures.append("Країна реєстрації авто не відповідає даним водія.")

    if expected["fuel"] is None:
        if response.fuel_budget is not None:
            failures.append("У сценарії не задані дані для бюджету пального.")
    elif response.fuel_budget is None:
        failures.append("Розрахунок пального відсутній.")
    elif response.fuel_budget.model_dump(include=set(expected["fuel"])) != expected["fuel"]:
        failures.append("Розрахунок літрів, вартості або валюти відрізняється від очікування.")
    return failures


def _repeating_model() -> RunnableLambda:
    sequence = count(1)

    async def answer(_messages) -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "estimate_fuel_budget",
            "args": {"distance_km": 400, "liters_per_100_km": 7.5, "price_per_liter": 2, "currency": "EUR"},
            "id": f"scripted-{next(sequence)}",
        }])

    return RunnableLambda(answer)


async def _run_demo(scenario: dict) -> tuple[dict, dict]:
    expected = scenario["expected"]
    limits = SafetyLimits(**scenario["limits"])
    failures = []
    if expected["status"] == "timeout":
        cancelled = asyncio.Event()

        async def delayed_response(request: httpx.Request) -> httpx.Response:
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        def request_coordinates(_messages):
            return AIMessage(content="", tool_calls=[{
                "name": "web_search", "args": {"query": "Budva", "wikipedia_language": "en"}, "id": "slow-search",
            }])

        async with tool_http_session(httpx.MockTransport(delayed_response)):
            response, trace = await run_agent(
                scenario["query"], RunnableLambda(request_coordinates), limits=limits, model_name=SCRIPTED_MODEL_NAME,
            )
        if not cancelled.is_set():
            failures.append("Тайм-аут не скасував активний HTTP-запит.")
    else:
        response, trace = await run_agent(
            scenario["query"], _repeating_model(), limits=limits, model_name=SCRIPTED_MODEL_NAME,
        )
    if response.status != expected["status"]:
        failures.append("Граф зупинився з іншою причиною.")
    if trace["steps"] != expected["steps"] or len(trace["tool_calls"]) != expected["tool_calls"]:
        failures.append("Кількість кроків або завершених викликів відрізняється від очікування.")
    if bool(response.fuel_budget) != expected["partial_fuel"]:
        failures.append("Збережений проміжний розрахунок відрізняється від очікування.")
    if not any(
        event["node_name"] == "guard" and event["input"]["reason"] == expected["status"]
        for event in trace["events"]
    ):
        failures.append("У траєкторії немає очікуваної події захисту.")
    return _record(scenario, response, trace, failures), {"kind": "safety_demo", "test_id": scenario["test_id"], **trace}


async def run_suite(*, guards_only: bool, limits: SafetyLimits = SafetyLimits()) -> int:
    runs = []
    cases = [pending_record(scenario) for scenario in SCENARIOS]
    demos = []
    cases_model_name = MODEL_NAME
    if guards_only:
        if RESULTS_PATH.exists():
            previous = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
            prior_cases = {row["test_id"]: row for row in previous["cases"]}
            for index, scenario in enumerate(SCENARIOS):
                old = prior_cases.get(scenario["test_id"])
                if old and all(old.get(key) == value for key, value in scenario.items()):
                    cases[index] = old
            cases_model_name = previous.get("model", MODEL_NAME)
    else:
        model = create_chat_model(limits=limits)
        for index, scenario in enumerate(SCENARIOS):
            print(f"Запуск {scenario['test_id']}…", flush=True)
            response, trace = await run_agent(scenario["query"], model, limits=limits)
            if USE_LLAMA_CPP:
                trace["chat_template_kwargs"] = LLAMA_CPP_TEMPLATE_OPTIONS
            failures = _assess_case(response, trace, scenario["expected"])
            cases[index] = _record(scenario, response, trace, failures)
            save_runs([{"kind": "test_case", "test_id": scenario["test_id"], **trace}])
            write_json(RESULTS_PATH, {
                "status": "partial", "updated_at": timestamp(), "model": cases_model_name,
                "safety_demo_model": SCRIPTED_MODEL_NAME, "cases": cases,
                "safety_demos": [pending_record(item) for item in SAFETY_DEMOS],
            })

    for demo in SAFETY_DEMOS:
        record, trace = await _run_demo(demo)
        demos.append(record)
        runs.append(trace)

    save_runs(runs)
    write_json(RESULTS_PATH, {
        "status": "partial" if any(case["status"] == "not_run" for case in cases) else "recorded",
        "updated_at": timestamp(),
        "model": cases_model_name,
        "safety_demo_model": SCRIPTED_MODEL_NAME,
        "cases": cases,
        "safety_demos": demos,
    })

    evaluated = demos if guards_only else [*cases, *demos]
    for row in evaluated:
        print(f"{row['test_id']}  {row['status']}  {row['steps']} кроків  {row['elapsed_ms']} мс")
        for failure in row["failures"]:
            print(f"  {failure}")
    return int(any(row["status"] != "passed" for row in evaluated))


def main() -> int:
    parser = argparse.ArgumentParser(description="Перевір сценарії подорожей та захисти агента.")
    parser.add_argument(
        "--guards-only", action="store_true",
        help="Продемонструвати всі три захисти підставною моделлю.",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Вимкнути дедлайн графа й тайм-аут моделі для п’яти сценаріїв.",
    )
    options = parser.parse_args()
    limits = SafetyLimits.for_launch(debug=options.debug)
    # Помилку конфігурації показуємо до запуску, без даних запиту чи ключа.
    try:
        return asyncio.run(run_suite(guards_only=options.guards_only, limits=limits))
    except OpenRouterConfigurationError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
