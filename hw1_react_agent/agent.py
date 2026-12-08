"""LangGraph ReAct, підключення моделі та CLI."""

import argparse
import asyncio
import json
import os
import re
from datetime import date
from babel import Locale
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import ConfigurableField, Runnable, RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, ValidationError, field_validator

from .constants import (
    LAST_STEP_PROMPT,
    LLAMA_CPP_API_KEY_PLACEHOLDER,
    LLAMA_CPP_BASE_URL,
    LLAMA_CPP_TEMPLATE_OPTIONS,
    MAX_CLARIFICATION_LENGTH,
    MIN_ADVICE_QUOTE_LENGTH,
    MODEL_MAX_RETRIES,
    MODEL_NAME,
    MODEL_TEMPERATURE,
    OPENROUTER_API_KEY_ENV,
    OPENROUTER_BASE_URL,
    STOP_MESSAGES,
    SYSTEM_PROMPT,
    SUMMARY_PROMPT,
    USE_LLAMA_CPP,
    StopReason,
)
from .http_transport import tool_http_session
from .logger import TrajectoryLogger, save_runs
from .safety import LoopDetector, SafetyLimits
from .tools import TOOLS, RouteCoordinates, WebSearchScope, country_name, driver_registration
from .web_search import SearXNGCache, use_searxng_cache


Status = Literal[
    "ok", "clarification", "unsupported_route", "unsupported_request", "incomplete",
    "max_steps", "timeout", "loop_detected", "invalid_tool_call", "error",
]


class AgentState(MessagesState):
    step_count: int
    stop_reason: StopReason | None
    response: dict
    synthesis: str
    next_action: str | None


class Advice(BaseModel):
    topic: str
    instruction: str
    source: str
    quote: str | None = None


class ModelResearch(BaseModel):
    answer: str = ""
    rules_by_country: dict[str, list[Advice]] = Field(default_factory=dict)
    trip_documents: list[Advice] = Field(default_factory=list)


    @field_validator("rules_by_country", mode="before")
    @classmethod
    def accept_country_rows(cls, value: object) -> object:
        # Деякі моделі подають ту саму пам’ятку як рядки з явним кодом країни.
        if isinstance(value, list):
            grouped = {}
            for row in value:
                if not isinstance(row, dict) or not isinstance(row.get("country_code"), str):
                    raise ValueError("Потрібен код країни для кожного рядка.")
                items = row.get("rules", row.get("items"))
                if not isinstance(items, list):
                    raise ValueError("Потрібен список правил країни.")
                grouped.setdefault(row["country_code"].upper(), []).extend(items)
            return grouped
        return value


class CountryRules(BaseModel):
    country_code: str
    country: str
    items: list[Advice]


class BorderCrossing(BaseModel):
    from_country: str
    to_country: str
    from_checkpoint: str | None = None
    to_checkpoint: str | None = None
    coordinates: tuple[float, float] | None = None
    sources: list[str]


class Waypoint(BaseModel):
    city: str
    country_code: str
    coordinates: tuple[float, float] | None = None
    source_url: str | None = None


class RoadRoute(BaseModel):
    corridor_id: str
    origin: str
    destination: str
    waypoints: list[Waypoint]
    country_codes: list[str]
    countries: list[str]
    border_crossings: list[BorderCrossing]
    navigation_note: str
    distance_km: float | None = None
    duration_seconds: float | None = None
    country_sequence: list[str | None] | None = None


class TripRequirements(BaseModel):
    country_codes: list[str]
    vehicle_registration: str | None = None
    documents: list[Advice]
    covered_country_codes: list[str] = Field(default_factory=list)
    border_crossings: list[BorderCrossing]
    departure_check: str


class FuelBudget(BaseModel):
    distance_km: float
    liters_per_100_km: float
    price_per_liter: float
    liters: float
    cost: float
    currency: str


class CalendarDate(BaseModel):
    iso_date: date
    year: int
    month: int
    day: int
    season: str


class DateCheck(BaseModel):
    current_date: CalendarDate
    target_date: CalendarDate | None = None


class WebSource(BaseModel):
    url: str
    title: str
    snippet: str
    coordinates: RouteCoordinates | None = None


class WebSearchResult(BaseModel):
    query: str
    searched_on: str
    summary: str
    results: list[WebSource]
    provider: Literal["openrouter", "searxng", "wikipedia"] | None = None
    research_scope: WebSearchScope | None = None


class AgentResponse(BaseModel):
    """Факти у відповіді заповнюються результатами інструментів."""

    status: Status
    answer: str
    confidence: float = Field(ge=0, le=1, description="Частка покритих перевірок, яку можна виміряти.")
    sources: list[str]
    sources_checked_on: str | None
    route: RoadRoute | None
    country_rules: list[CountryRules]
    trip_requirements: TripRequirements | None
    fuel_budget: FuelBudget | None
    missing_evidence: list[str]
    web_searches: list[WebSearchResult] = Field(default_factory=list)
    date_checks: list[DateCheck] = Field(default_factory=list)


class OpenRouterConfigurationError(RuntimeError):
    """Конфігурації недостатньо для запуску через OpenRouter."""


def create_chat_model(*, limits: SafetyLimits = SafetyLimits()) -> Runnable:
    if USE_LLAMA_CPP:
        model = ChatOpenAI(
            model=MODEL_NAME,
            base_url=LLAMA_CPP_BASE_URL,
            api_key=LLAMA_CPP_API_KEY_PLACEHOLDER,
            extra_body={"chat_template_kwargs": LLAMA_CPP_TEMPLATE_OPTIONS},
            use_responses_api=False,
            temperature=MODEL_TEMPERATURE,
            timeout=limits.timeout_seconds,
            max_retries=MODEL_MAX_RETRIES,
        )
    else:
        api_key = os.environ.get(OPENROUTER_API_KEY_ENV, "").strip()
        if not api_key:
            raise OpenRouterConfigurationError("Додайте OPENROUTER_API_KEY до середовища процесу.")
        try:
            model = ChatOpenAI(
                model=MODEL_NAME,
                api_key=api_key,
                base_url=OPENROUTER_BASE_URL,
                use_responses_api=False,
                temperature=MODEL_TEMPERATURE,
                timeout=limits.timeout_seconds,
                max_retries=MODEL_MAX_RETRIES,
                extra_body={"provider": {"require_parameters": True}},
            )
        except ValidationError:
            raise OpenRouterConfigurationError("Перевірте конфігурацію OpenRouter і середовище.") from None
    return model.bind_tools(TOOLS).configurable_alternatives(
        ConfigurableField(id="travel_model_mode"), default_key="tools",
        summary=model.bind(response_format={"type": "json_object"}),
    )


def _observation(message: ToolMessage) -> dict:
    body = message.content
    if message.status == "success" and isinstance(body, str):
        body = json.loads(body)
    return {
        "name": message.name,
        "tool_call_id": message.tool_call_id,
        "status": message.status,
        "result": body,
    }


def _registration(query: str) -> str | None:
    """Приймай код тільки в явній декларації реєстрації, окремо від країн маршруту."""
    declarations = re.split(r"[.!?;\n]", query)
    codes = set()
    for clause in declarations:
        if re.search(r"\b(?:не|not|або|or)\b[^,]{0,45}(?:реєстрац|register)|(?:реєстрац\w*|register\w*)[^,]{0,18}\b(?:не|not|або|or)\b", clause, re.I):
            continue
        matches = re.finditer(
            r"\b(?:реєстраці[яїєю]+(?:\s+(?:авто|автомобіля))?|registered\s+in|registration(?:\s+country)?)\s*[:=–-]?\s*",
            clause, re.I,
        )
        for match in matches:
            value = clause[match.end():]
            code = re.match(r"([A-Z]{2})\b", value)
            if code:
                codes.add(code[1])
            else:
                for language in ("en", "uk"):
                    for iso, name in Locale(language).territories.items():
                        if len(iso) == 2 and re.match(re.escape(name) + r"\b", value, re.I):
                            codes.add(iso)
                            break
        if re.search(r"\b(?:з|із|зі)\s+українською\s+реєстрацією\b", clause, re.I):
            codes.add("UA")
    if len(codes) == 1:
        code = codes.pop()
        if code in Locale("en").territories:
            return code
    return None


def _turn_query(state: AgentState) -> str:
    return next((m.text for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


def build_graph(model: Runnable, limits: SafetyLimits, trace: TrajectoryLogger):
    """Створи окремий граф і лічильник повторів для одного запиту."""
    detector = LoopDetector(limits.max_repeats)
    tool_node = ToolNode(TOOLS)
    search_cache: SearXNGCache = {}

    async def agent(state: AgentState, config: RunnableConfig) -> dict:
        if state["step_count"] >= limits.max_steps:
            return {"stop_reason": "max_steps"}

        step = state["step_count"] + 1
        registration = _registration(_turn_query(state))
        prompt = SYSTEM_PROMPT + f"\nПідтверджена країна реєстрації авто: {registration or 'невідома; не припускай її'}."
        near_deadline = limits.timeout_seconds is not None and trace.elapsed_ms >= 750 * limits.timeout_seconds
        final_step = step > 1 and (step == limits.max_steps or near_deadline)
        # Після пошуку модель окремо оцінює зібрані факти перед наступною дією.
        reports_ready = False
        for previous in reversed(state["messages"]):
            if not isinstance(previous, ToolMessage):
                break
            observation = _observation(previous)
            if observation["status"] != "success":
                continue
            data = observation["result"]
            reports_ready |= previous.name == "get_driving_rules" or (
                previous.name == "web_search" and data.get("provider") in {"searxng", "openrouter"}
            ) or (previous.name == "plan_route" and data.get("status") in {"unsupported_route", "error"})
        summary_mode = final_step or (reports_ready and not state.get("next_action"))
        if summary_mode:
            prompt = SUMMARY_PROMPT + "\nСхема JSON для підсумку: " + json.dumps(ModelResearch.model_json_schema(), ensure_ascii=False)
            if final_step:
                prompt += f"\n{LAST_STEP_PROMPT}"
            else:
                prompt += (
                    "\nЯкщо для явно запитаної частини бракує даних і її ще можна перевірити, "
                    "дозволено повернути JSON з єдиним полем next_action та конкретною дією. "
                    "Після помилки маршруту передай повідомлення водієві."
                )
            observations = []
            for previous in reversed(state["messages"]):
                if isinstance(previous, HumanMessage):
                    break
                if isinstance(previous, ToolMessage):
                    observations.append(_observation(previous))
            facts = {"query": _turn_query(state), "vehicle_registration": registration,
                     "observations": list(reversed(observations))}
            messages = [SystemMessage(content=prompt), HumanMessage(content=json.dumps(facts, ensure_ascii=False))]
        else:
            if state.get("next_action"):
                prompt += f"\nЗаверши цю частину запиту: {state['next_action']}"
            messages = [SystemMessage(content=prompt), *state["messages"]]
        inputs = [
            message.model_dump(
                mode="json", include={"type", "content", "name", "tool_calls", "tool_call_id"}, exclude_none=True,
            )
            for message in messages
        ]
        with trace.step(step, "agent", inputs) as event:
            mode = "summary" if summary_mode else "tools"
            event["model_mode"] = mode
            reply = await model.with_config(tags=["nostream"], configurable={"travel_model_mode": mode}).ainvoke(messages, config)
            if not isinstance(reply, AIMessage):
                raise TypeError("Модель має повернути AIMessage.")

            event["tool_calls"] = reply.tool_calls
            event["output"] = {
                "text": reply.text,
                "invalid_tool_calls": reply.invalid_tool_calls,
                "finish_reason": reply.response_metadata.get("finish_reason"),
                "usage": reply.usage_metadata,
            }

            stop: StopReason | None = None
            if reply.invalid_tool_calls:
                stop = "invalid_tool_call"
            elif any(detector.observe(call["name"], call["args"]) for call in reply.tool_calls):
                # Якщо виявлено повтор у пакеті викликів, увесь пакет пропускається.
                stop = "loop_detected"
            if not reply.tool_calls and not stop:
                if summary_mode and not final_step:
                    try:
                        decision = json.loads(reply.text.strip().removeprefix("```json").removesuffix("```"))
                    except ValueError:
                        decision = None
                    if isinstance(decision, dict) and isinstance(decision.get("next_action"), str) and decision["next_action"].strip():
                        return {"next_action": decision["next_action"], "synthesis": "", "step_count": step, "stop_reason": None}
                return {"synthesis": reply.text, "next_action": None, "step_count": step, "stop_reason": None}
            return {"messages": [reply], "synthesis": "", "next_action": None, "step_count": step, "stop_reason": stop}

    async def tools(state: AgentState, config: RunnableConfig) -> dict:
        calls = state["messages"][-1].tool_calls
        with trace.step(state["step_count"], "tools", {"tool_call_ids": [call["id"] for call in calls]}) as event:
            event["tool_calls"] = calls
            token = driver_registration.set(_registration(_turn_query(state)))
            try:
                with use_searxng_cache(search_cache):
                    async with tool_http_session():
                        update = await tool_node.ainvoke(state, config)
            finally:
                driver_registration.reset(token)
            event["output"] = [_observation(message) for message in update["messages"]]
        return update

    def route(state: AgentState) -> Literal["agent", "tools", "publish_reply"]:
        if state["stop_reason"] is not None:
            return "publish_reply"
        if state.get("next_action"):
            return "agent"
        last = state["messages"][-1]
        return "tools" if not state.get("synthesis") and isinstance(last, AIMessage) and last.tool_calls else "publish_reply"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("publish_reply", _publish_reply)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route)
    graph.add_edge("tools", "agent")
    graph.add_edge("publish_reply", END)
    return graph.compile()


def _search_report(data: dict, reports: list[WebSearchResult]) -> WebSearchResult | None:
    if data["status"] != "ok":
        return None
    report = WebSearchResult.model_validate(data)
    reports.append(report)
    return report


def _numbers_in(text: str) -> set[str]:
    return {value.replace(",", ".") for value in re.findall(r"\d+(?:[.,]\d+)?", text)}


def _supported_advice(items: list[Advice], reports: list[WebSearchResult]) -> list[Advice]:
    snippets: dict[str, list[str]] = {}
    for report in reports:
        for source in report.results:
            snippets.setdefault(source.url, []).append(" ".join(source.snippet.split()))
    return [
        item for item in items
        if (quote := " ".join((item.quote or "").split()))
        and len(quote) >= MIN_ADVICE_QUOTE_LENGTH
        and _numbers_in(item.instruction) <= _numbers_in(quote)
        and any(quote in snippet for snippet in snippets.get(item.source, []))
    ]


def _document_checks(code: str, documents: list[Advice]) -> tuple[bool, bool]:
    """Шукай країну і предмет перевірки в тій самій цитованій фразі."""
    names = "|".join(re.escape(country_name(code, lang)) for lang in ("en", "uk"))
    applicable = [
        sentence for item in documents for sentence in re.split(r"[.!?;\n]", item.quote or "")
        if re.search(rf"(?<!\w)(?:{names})(?!\w)", sentence, re.I)
    ]
    identity = r"\b(?:passports?|licen[cs]e|registration certificate|identity card|паспорт\w*|посвідчен\w*|техпаспорт\w*|свідоцтв\w*)"
    insurance = r"\b(?:insurance|green card|страх\w*|зелен\w*\s+карт\w*)"
    return (any(re.search(identity, s, re.I) for s in applicable),
            any(re.search(insurance, s, re.I) for s in applicable))


def _assemble_response(
    observations: list[dict], stop_reason: StopReason | None, model_text: str, query: str = "",
) -> AgentResponse:
    route = None
    model_text = model_text.strip()
    try:
        synthesis = ModelResearch.model_validate_json(
            model_text.removeprefix("```json").removesuffix("```").strip()
        )
    except ValidationError:
        synthesis = ModelResearch(answer=model_text)

    rule_evidence: dict[str, tuple[str, list[WebSearchResult]]] = {}
    trip_evidence: dict[tuple[tuple[str, ...], str | None], list[WebSearchResult]] = {}
    fuel = None
    route_issue = None
    route_issue_status: Status = "unsupported_route"
    web_searches = []
    research_searches = []
    search_issue = None
    date_checks: list[DateCheck] = []
    date_issue = None

    for observation in observations:
        if observation["status"] != "success":
            continue
        data = observation["result"]
        trip_scope = None
        trip_report = None
        match observation["name"]:
            case "plan_route":
                route = RoadRoute.model_validate(data) if data["status"] == "ok" else None
                route_issue = data.get("message")
                if data["status"] == "needs_transit_point":
                    route_issue_status = "clarification"
                elif data["status"] == "error":
                    route_issue_status = "error"
                else:
                    route_issue_status = "unsupported_route"
            case "get_driving_rules":
                for item in data["rules"]:
                    report = _search_report(item["evidence"], research_searches)
                    _, reports = rule_evidence.setdefault(item["country_code"], (item["country"], []))
                    if report is not None:
                        reports.append(report)
                if trip_data := data.get("trip_requirements"):
                    trip_scope = tuple(trip_data["country_codes"]), trip_data["vehicle_registration"]
                    trip_report = _search_report(trip_data["evidence"], research_searches)
            case "estimate_fuel_budget":
                fuel = FuelBudget.model_validate(data)
            case "get_current_date" | "web_search" if "current_date" in data or data.get("kind") == "calendar":
                date_issue = data.get("message")
                if data["status"] == "ok":
                    check = DateCheck.model_validate(data)
                    if check not in date_checks:
                        date_checks.append(check)
            case "web_search":
                report = _search_report(data, web_searches)
                scope = data.get("research_scope")
                if scope is None:
                    search_issue = data.get("message")
                elif scope["kind"] == "driving_rules":
                    code = scope["country_codes"][0]
                    _, reports = rule_evidence.setdefault(code, (country_name(code), []))
                    if report is not None:
                        reports.append(report)
                elif scope["kind"] == "trip_requirements":
                    trip_scope = tuple(scope["country_codes"]), scope.get("vehicle_registration")
                    trip_report = report

        if trip_scope is not None:
            reports = trip_evidence.setdefault(trip_scope, [])
            if trip_report is not None:
                reports.append(trip_report)

    needed_codes = route.country_codes if route else list(rule_evidence)
    coverage = []
    missing = []
    checked_dates = []
    for code in needed_codes:
        country, reports = rule_evidence.get(code, ("", []))
        items = _supported_advice(synthesis.rules_by_country.get(code, []), reports)
        if items:
            coverage.append(CountryRules(country_code=code, country=country, items=items))
            checked_dates.extend(report.searched_on for report in reports)
        else:
            missing.append(f"Підтверджені відомості ПДР для {code}")

    trip = None
    if trip_evidence or (route and len(needed_codes) > 1):
        registration = _registration(query)
        codes = tuple(needed_codes) if route else max((scope[0] for scope in trip_evidence), key=len)
        reports = [
            report for (scope_codes, scope_registration), candidates in trip_evidence.items()
            if scope_codes == codes and scope_registration in (None, registration)
            for report in candidates
        ]
        documents = _supported_advice(synthesis.trip_documents, reports)
        covered = []
        for code in codes:
            identity, insurance = _document_checks(code, documents)
            if identity and insurance:
                covered.append(code)
            elif not identity and not insurance:
                missing.append(f"Документи та страхування для {code}")
            elif not insurance:
                missing.append(f"Страхування для {code}")
            else:
                missing.append(f"Документи для {code}")
        if documents:
            trip = TripRequirements(
                country_codes=list(codes), covered_country_codes=covered,
                vehicle_registration=registration, documents=documents,
                border_crossings=route.border_crossings if route else [],
                departure_check="Перед виїздом перевірте актуальні вимоги й режим роботи переходів за джерелами.",
            )
            checked_dates.extend(report.searched_on for report in reports)
        if registration is None:
            missing.append("Країна реєстрації авто. Укажіть, наприклад, «реєстрація авто: UA».")
    if route and route.country_sequence and None in route.country_sequence:
        missing.append("Дані про країни для частини геометрії маршруту")
    if search_issue:
        missing.append(search_issue)
    if date_issue:
        missing.append(date_issue)

    sources = [item.source for country in coverage for item in country.items]
    if route:
        sources.extend(link for border in route.border_crossings for link in border.sources)
    if trip:
        sources.extend(item.source for item in trip.documents)
        sources.extend(link for border in trip.border_crossings for link in border.sources)
    sources_checked_on = max(checked_dates, default=None)
    if route:
        sources.extend(waypoint.source_url for waypoint in route.waypoints if waypoint.source_url)
    sources.extend(source.url for search in web_searches for source in search.results)

    checks_complete = len(coverage) + int(trip is not None) + int(fuel is not None) + len(web_searches)
    checks_complete += int(bool(date_checks))
    status: Status = "ok"
    if route:
        country_names = dict(zip(route.country_codes, route.countries))
        sequence = route.country_sequence if route.country_sequence is not None else route.country_codes
        countries = " → ".join(country_names.get(code, "невизначена ділянка") for code in sequence)
        answer = (
            f"Автомобільний маршрут {route.origin} → {route.destination}. Країни в порядку руху — {countries}. "
            "Перед виїздом звірте правила, платні ділянки та автомобільні переходи за джерелами."
        )
    elif route_issue:
        status, answer = route_issue_status, route_issue
    elif coverage or trip:
        answer = "Зібрано відомості про правила й документи з результатів пошуку. Звірте джерела на дату поїздки."
    elif fuel:
        answer = "Розраховано витрати на пальне за вашими даними."
    elif web_searches:
        answer = web_searches[-1].summary or synthesis.answer.strip() or "Знайдено джерела за пошуковим запитом."
    elif search_issue:
        status, answer = "incomplete", search_issue
    elif date_issue:
        status, answer = "incomplete", date_issue
    elif missing:
        status, answer = "incomplete", "Для запитаних відомостей бракує підтвердження в результатах пошуку."
    elif date_checks:
        current = date_checks[-1].current_date
        answer = f"Сьогодні {current.iso_date} ({current.season})."
    else:
        status = "clarification"
        answer = "Уточніть міста маршруту, країну для перевірки ПДР або вихідні дані бюджету."

    planned_dates = dict.fromkeys(
        f"{check.target_date.iso_date} ({check.target_date.season})"
        for check in date_checks if check.target_date is not None
    )
    if planned_dates:
        answer += f" Розраховані дати поїздки — {', '.join(planned_dates)}."

    if missing and status == "ok":
        status = "incomplete"
        answer += " Частину потрібних перевірок ще не зібрано."
    if stop_reason is not None:
        status = stop_reason
        answer = STOP_MESSAGES[stop_reason] + (f" Часткові дані. {answer}" if checks_complete or route else "")
    elif status in {"ok", "incomplete", "clarification"}:
        question = synthesis.answer.strip()
        if (
            len(question) <= MAX_CLARIFICATION_LENGTH
            and question.endswith("?")
            and question.count("?") == 1
            and "\n" not in question
        ):
            if status == "clarification":
                answer = question
            else:
                status = "incomplete"
                missing.append("Уточнення від водія")
                answer += f" {question}"

    total_checks = checks_complete + len(missing)
    return AgentResponse(
        status=status,
        answer=answer,
        confidence=round(checks_complete / total_checks, 2) if total_checks else 0.0,
        sources=list(dict.fromkeys(sources)),
        sources_checked_on=sources_checked_on,
        route=route,
        country_rules=coverage,
        trip_requirements=trip,
        fuel_budget=fuel,
        missing_evidence=missing,
        web_searches=[*web_searches, *research_searches],
        date_checks=date_checks,
    )


def _publish_reply(state: AgentState) -> dict:
    """Опублікуй однаковий перевірений результат для Studio і CLI."""
    last = state["messages"][-1]
    recent = []
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage):
            recent.append(_observation(message))
    text = state.get("synthesis", "")
    response = _assemble_response(list(reversed(recent)), state["stop_reason"], text, _turn_query(state))
    reply = AIMessage(content=response.model_dump_json(indent=2))
    messages = [RemoveMessage(id=last.id), reply] if isinstance(last, AIMessage) and last.id else [reply]
    return {"messages": messages, "response": response.model_dump(mode="json")}


async def run_agent(
    query: str, model: Runnable, *, limits: SafetyLimits = SafetyLimits(), model_name: str = MODEL_NAME,
) -> tuple[AgentResponse, dict]:
    """Виконай граф з одним дедлайном і поверни результат та всі події."""
    trace = TrajectoryLogger(query)
    deadline = asyncio.timeout(limits.timeout_seconds)
    stop_reason = None
    error_type = None
    result = None
    try:
        async with deadline:
            graph = build_graph(model, limits, trace)
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content=query)], "step_count": 0, "stop_reason": None},
                {"recursion_limit": 2 * limits.max_steps + 3},
            )
            stop_reason = result["stop_reason"]
    except TimeoutError as error:
        stop_reason = "timeout" if deadline.expired() else "error"
        error_type = type(error).__name__
    except Exception as error:
        stop_reason = "error"
        error_type = type(error).__name__

    agent_events = [event for event in trace.events if event["node_name"] == "agent"]
    tool_events = [event for event in trace.events if event["node_name"] == "tools"]
    observations = [item for event in tool_events for item in (event["output"] or [])]
    last_output = agent_events[-1]["output"] if agent_events else None
    model_text = last_output["text"] if last_output else ""

    steps = len(agent_events)
    if stop_reason:
        with trace.step(steps, "guard" if stop_reason != "error" else "error", {"reason": stop_reason}) as event:
            event["output"] = {"message": STOP_MESSAGES[stop_reason], "error": error_type}
    with trace.step(steps, "finalize", {"completed_observations": len(observations)}) as event:
        if result is None:
            response = _assemble_response(observations, stop_reason, model_text, query)
        else:
            response = AgentResponse.model_validate(result["response"])
        serialized = response.model_dump(mode="json")
        event["output"] = {"status": response.status, "missing_evidence": response.missing_evidence}

    return response, {
        "run_id": trace.run_id,
        "query": trace.query,
        "model": model_name,
        "started_at": trace.started_at,
        "status": response.status,
        "steps": steps,
        "elapsed_ms": trace.elapsed_ms,
        "limits": {
            "max_steps": limits.max_steps,
            "timeout_seconds": limits.timeout_seconds,
            "max_repeats": limits.max_repeats,
        },
        "tool_calls": [
            call for event in tool_events if event["output"] is not None for call in event["tool_calls"]
        ],
        "events": trace.events,
        "result": serialized,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ReAct-агент для поїздок власним авто.")
    parser.add_argument("query", help="Запит українською мовою")
    parser.add_argument("--debug", action="store_true", help="Вимкнути дедлайн графа й тайм-аут виклику моделі.")
    options = parser.parse_args()
    if not options.query.strip():
        parser.error("Запит має містити текст.")
    limits = SafetyLimits.for_launch(debug=options.debug)
    try:
        model = create_chat_model(limits=limits)
    except OpenRouterConfigurationError as error:
        parser.error(str(error))

    response, trace = asyncio.run(run_agent(options.query.strip(), model, limits=limits))
    save_runs([{"kind": "manual", **trace}])
    print(response.model_dump_json(indent=2), flush=True)
    return int(response.status not in {"ok", "incomplete", "clarification"})


if __name__ == "__main__":
    raise SystemExit(main())
