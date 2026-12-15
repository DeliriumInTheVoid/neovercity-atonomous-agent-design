"""Зовнішній граф обох режимів. Переривання на рівні батьківського графа."""

import json
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .react import Limits, build_react, choose_catalog, run_react, system_prompt
from .schemas import Plan, ReplanDecision
from .shopping import describe_order, observe, shopping_answer, shortlist
from .tools import dumps, place_order

PLAN_PROMPT = """Склади стислий план виконання запиту для ReAct. Поверни Plan через виклик функції.
Одна проста задача або уточнення = один крок. Для підбору й порівняння заплануй спочатку підбір,
потім порівняння готових варіантів. Виконавець сам вибере інструменти. Не додавай крок для підсумку.
Для підбору навушників із доставкою створи чотири послідовні кроки по одному на product_search,
price_compare, stock_check, shipping_cost. У кожному вкажи дію для всіх кандидатів.
Замовлення раніше вибраного товару потребує лише одного кроку. Згоду запитає граф."""
REPLAN_PROMPT = """Оціни результати виконавця для початкового запиту та поверни ReplanDecision через виклик функції.
continue — виконати наступний із remaining, якщо він ще потрібен.
replan — замінити решту кроків у updated_steps, якщо спостереження потребує іншого підходу.
finish — коли мету досягнуто, потрібне уточнення або вичерпані варіанти. Заповни answer українською.
Інакше answer = "". Без replan передавай updated_steps = []. Не повторюй уже виконаний крок.
Для повного підбору навушників врахуй book. Потрібні ціни, залишки та доставка до вказаного міста.
Якщо модель розпродана в усіх магазинах, переплануй невиконані дії для доступних альтернатив.
Не змінюй обов'язкові вимоги. Не додавай замовлення без явного запиту. Не вигадуй цін і кодів."""


class Request(TypedDict):
    query: str
    mode: Literal["react", "plan"]


class State(Request, total=False):
    catalog: str
    book: dict
    history: list[dict]
    run_id: str
    status: str
    offers: list[dict]
    new_search: bool
    remaining: list[str]
    completed: list[dict]
    events: list[dict]
    answer: str
    proposal: dict | None
    decision: dict | None


def context(state: State):
    return {key: state[key] for key in ("query", "catalog", "book", "history", "offers", "completed", "remaining")}


def structured(model, schema, instruction, state):
    runnable = model.with_structured_output(schema, method="function_calling")
    messages = [SystemMessage(content=system_prompt(state["catalog"]) + "\n" + instruction),
                HumanMessage(content=dumps(context(state)))]
    for attempt in range(2):
        try:
            result = runnable.invoke(messages)
            if not isinstance(result, schema):
                raise ValueError(f"Виклич {schema.__name__} з аргументами за схемою.")
            if isinstance(result, ReplanDecision) and result.action == "continue" and not state["remaining"]:
                raise ValueError("План вичерпано. Обери finish або replan.")
            return result
        except (ValueError, OutputParserException) as exc:
            if attempt:
                raise ValueError(f"Отримано дві некоректні відповіді {schema.__name__}.") from exc
            messages.append(HumanMessage(content=f"Виправ формат. {str(exc)[:500]}"))


def validate_request(state: Request):
    if state["mode"] not in ("react", "plan") or not 1 <= len(state["query"].strip()) <= 3000:
        raise ValueError("Оберіть react або plan та передайте запит довжиною 1–3000 символів.")


def start(state: State):
    validate_request(state)
    previous = state.get("catalog", "pc" if state.get("offers") else "shop")
    catalog = choose_catalog(state["query"], previous)
    same = catalog == previous
    return {
        "catalog": catalog, "book": state.get("book", {}) if same else {},
        "run_id": uuid4().hex, "status": "running", "remaining": [state["query"]], "events": [],
        "completed": [], "history": state.get("history", []) if same else [],
        "offers": state.get("offers", []) if same else [],
        "new_search": False, "answer": "", "proposal": None, "decision": None,
    }


def route_result(state: State) -> str:
    if state["status"] == "approval":
        return "place_order"
    if state["status"] == "running":
        return "replanner"
    return "finish"


def catalog_answer(state: State) -> str:
    """Фінальні ціни й доплати беремо з каталогу. Текст LLM лишається в журналі."""
    if state.get("catalog") == "shop" and state["status"] == "finished":
        return shopping_answer(state["book"], state["offers"], state["events"], state["answer"])
    tools = [e for e in state["events"] if e["node"] == "tools" and e["result"]["status"] == "ok"]
    offers = state["offers"]
    if state["status"] != "finished" or not any(
        e["name"] in ("find_builds", "compare_builds") for e in tools
    ):
        return state["answer"]
    searches = [e for e in tools if e["name"] == "find_builds"]
    if not offers:
        if searches and not searches[-1]["result"]["data"]["builds"]:
            details = searches[-1]["result"]["data"]
            low, high = details["lowest_uah"], details["highest_uah"]
            limits = f" Діапазон каталогу за цими вимогами — {low}–{high} грн." if low else ""
            return details["reason"] + limits + " Яку умову можна переглянути?"
        return state["answer"]
    if not searches:
        compared = {row["build_id"] for e in tools if e["name"] == "compare_builds"
                    for row in e["result"]["data"]["comparison"]}
        offers = [b for b in offers if b["build_id"] in compared]
    best = max(offers, key=lambda b: (len(b["matches"]), b["score"], -b["total_uah"]))
    lines = ["Навчальний каталог · системний блок без ОС і периферії."]
    for i, b in enumerate(offers):
        delta = b["total_uah"] - offers[i - 1]["total_uah"] if i else 0
        diff = f" (+{delta} грн до попередньої)" if i else ""
        matches = " · побажання: " + ", ".join(b["matches"]) if b["matches"] else ""
        lines.append(f"{i+1}. {b['build_id']} — {b['total_uah']} грн{diff} · {b['score']} балів{matches}")
    lines.append(f"Рекомендую {best['build_id']} за збігом побажань і балами для ваших задач.")
    if best != offers[0]:
        saving = best["total_uah"] - offers[0]["total_uah"]
        lines.append(f"З {offers[0]['build_id']} можна заощадити {saving} грн.")
    if searches:
        unverified = searches[-1]["result"]["data"].get("unverified", [])
        if unverified:
            lines.append("Не перевірено за каталогом — " + ", ".join(unverified))
    for event in tools:
        if event["name"] == "search_knowledge":
            doc = event["result"]["data"]["documents"][0]
            lines.append(f"[{doc['id']}] {doc['text']}")
    lines.append("Для навчального замовлення напишіть «Замов» і код обраної збірки.")
    return "\n".join(lines)


def finish(state: State):
    answer = catalog_answer(state)
    history = [*state["history"], {"query": state["query"], "answer": answer}]
    return {"history": history[-5:], "answer": answer,
            "events": [*state["events"], {"node": "finish", "status": state["status"]}]}


def build_graph(model, knowledge, orders_db: Path, checkpointer, limits=Limits(), *, studio=False):
    react = build_react(model, knowledge, limits)

    def planner(state: State):
        plan = structured(model, Plan, PLAN_PROMPT, state)
        return {"remaining": plan.steps, "events": [{"node": "planner", **plan.model_dump()}]}

    def executor(state: State):
        step, *remaining = state["remaining"]
        prompt = context(state)
        prompt.pop("remaining")
        prompt["instruction"] = "Виконай лише current_step. Інші кроки виконає інший виклик."
        prompt["current_step"] = step
        result = run_react(react, prompt, state["offers"], limits, new_search=state["new_search"])
        stop = result["stop"]
        answer = result.get("answer", "")
        observations = [e for e in result["events"] if e["node"] == "tools"]
        book, offers = state["book"], result["offers"]
        if state["catalog"] == "shop":
            book = observe(book, observations)
            offers = shortlist(book)
        done = {"step": step, "observations": observations, "answer": answer}
        events = [*state["events"], {"node": "executor", "step": step}, *result["events"],
                  {"node": "react_end", "stop": stop, "steps": result["steps"], "answer": answer}]
        if stop == "approval":
            proposal = result["proposal"]
            details = describe_order(proposal) if "product_id" in proposal else (
                f"{proposal['build_id']} за {proposal['total_uah']} грн"
            )
            answer = f"Підтвердіть або відхиліть навчальне замовлення.\n{details}"
            events.append({"node": "interrupt" if studio else "interrupt_before", "next": "place_order",
                           "request_id": state["run_id"]})
        elif stop != "finished":
            answer = f"ReAct зупинено ({stop}). Замовлення не виконано."
        elif state["mode"] == "plan":
            stop = "running"
        return {"remaining": remaining, "completed": [*state["completed"], done], "events": events,
                "book": book, "offers": offers, "new_search": result["new_search"], "status": stop,
                "answer": answer, "proposal": result.get("proposal")}

    def replanner(state: State):
        decision = structured(model, ReplanDecision, REPLAN_PROMPT, state)
        events = [*state["events"], {"node": "replanner", **decision.model_dump()}]
        if decision.action == "finish":
            return {"status": "finished", "answer": decision.answer, "remaining": [], "events": events}
        if len(state["completed"]) >= 10:
            return {"status": "plan_limit", "answer": "Досягнуто ліміту в 10 кроків плану.", "events": events}
        remaining = decision.updated_steps if decision.action == "replan" else state["remaining"]
        return {"remaining": remaining, "events": events}

    def review(state: State):
        # У Studio рішення надходить через Resume. Записуємо його окремо від замовлення.
        prompt = {"request_id": state["run_id"], "proposal": state["proposal"], "actions": ["approve", "reject"]}
        while True:
            decision = interrupt(prompt)
            if (isinstance(decision, dict) and decision.get("request_id") == state["run_id"]
                    and decision.get("action") in ("approve", "reject")):
                return {"decision": {"action": decision["action"], "request_id": state["run_id"]}}
            prompt = {**prompt, "error": "Передайте action та request_id поточної пропозиції."}

    def checkout(state: State):
        if not state.get("decision"):
            raise ValueError("Потрібне рішення людини.")
        output = json.loads(place_order(orders_db, state["run_id"], state["proposal"],
                                        state["decision"], state["offers"]))
        event = {"node": "place_order", "decision": state["decision"], "result": output}
        events = [*state["events"], event]
        if output.get("retryable"):
            # Рішення вже в checkpoint. Після усунення проблеми доступний resume.
            raise RuntimeError(output["error"])
        if output["status"] == "error":
            return {"status": "expired", "remaining": [], "offers": [], "book": {}, "proposal": None,
                    "answer": f"Замовлення не створено. {output['error']} Потрібен новий підбір і підтвердження.",
                    "events": events}
        status = output["data"]["result"]
        answer = "Відхилено. Замовлення не створено."
        if status == "simulated_order":
            answer = f"Навчальне замовлення {state['run_id']} записане локально. Оплати та доставки немає."
        return {"status": status, "answer": answer, "remaining": [], "events": events}

    graph = StateGraph(State, input_schema=Request)
    for name, node in (("start", start), ("planner", planner), ("executor", executor), ("replanner", replanner),
                       ("place_order", checkout), ("finish", finish)):
        graph.add_node(name, node)
    graph.add_edge(START, "start")
    graph.add_conditional_edges("start", lambda s: "planner" if s["mode"] == "plan" else "executor",
                                ["planner", "executor"])
    graph.add_edge("planner", "executor")
    if studio:
        graph.add_node("review", review)
        graph.add_edge("review", "place_order")
    graph.add_conditional_edges("executor", route_result, {
        "place_order": "review" if studio else "place_order", "replanner": "replanner", "finish": "finish",
    })
    graph.add_conditional_edges("replanner", lambda s: "executor" if s["status"] == "running" else "finish",
                                ["executor", "finish"])
    graph.add_edge("place_order", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer, interrupt_before=[] if studio else ["place_order"])
