"""LangGraph: supervisor, умовні ребра й дві окремі точки зупинки."""

from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .guardrails import Blocked, clean
from .model import instruction
from .support import Case, Support, decide, finish, question, task_text


class Ticket(TypedDict):
    ticket: str


class Answer(TypedDict):
    status: str
    answer: str


class GraphCase(Case, total=False):
    tool_calls: int


def build_graph(support: Support, *, checkpointer=None):
    def start(state):
        # Новий тікет у тому самому потоці не успадковує попередню згоду.
        initial = dict(route="", order={}, choice="", proposal={}, decision="", tool_calls=0, answer="")
        try:
            return {**initial, "ticket": clean(state.get("ticket")), "status": "new"}
        except Blocked as exc:
            return {**initial, "ticket": "", **finish("blocked", str(exc))}

    def guarded(node):
        def step(state):
            # На Resume сервер може створити новий граф. Ліміт діє на весь тікет.
            support.calls = state["tool_calls"]
            try:
                update = node(state)
            except Blocked as exc:
                update = finish("blocked", str(exc))
            return {**update, "tool_calls": support.calls}
        return step

    def ask(role, state):
        return support.choose(role, [
            {"role": "system", "content": instruction(role)},
            {"role": "user", "content": task_text(state)},
        ])

    def supervisor(state):
        # Після вибору клієнта можлива лише перевірка оплати в billing.
        role = "billing" if state.get("status") == "verify" else ask("triage", state)
        with support.trace.span("handoff") as span:
            span["target"] = role
        return {"route": role}

    def specialist(role):
        def work(state):
            return support.handle(role, ask(role, state), state)
        return work

    def pause(state):
        prompt = question(state)
        # На resume вузол стартує знову. До interrupt немає викликів MCP.
        return decide(prompt, interrupt(prompt))

    def after_work(state):
        return {"offer": "customer", "approval": "operator"}.get(state["status"], END)

    graph = StateGraph(GraphCase, input_schema=Ticket, output_schema=Answer)
    graph.add_node("input_guardrail", start)
    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges("input_guardrail", lambda s: END if s["status"] == "blocked" else "supervisor",
                                ["supervisor", END])
    graph.add_node("supervisor", guarded(supervisor))
    roles = ["orders", "billing", "tech"]
    graph.add_conditional_edges("supervisor", lambda s: END if s["status"] == "blocked" else s["route"],
                                [*roles, END])
    for role in roles:
        graph.add_node(role, guarded(specialist(role)))
        graph.add_conditional_edges(role, after_work, ["customer", "operator", END])
    graph.add_node("customer", guarded(pause))
    graph.add_node("operator", guarded(pause))
    graph.add_node("refund", guarded(support.settle))
    graph.add_conditional_edges("customer", lambda s: "supervisor" if s["status"] == "verify" else END,
                                ["supervisor", END])
    graph.add_conditional_edges("operator", lambda s: "refund" if s["status"] == "approved" else END,
                                ["refund", END])
    graph.add_edge("refund", END)
    return graph.compile(checkpointer=checkpointer)


def run(ticket: str, support: Support, respond) -> Case:
    graph = build_graph(support, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": uuid4().hex}}
    result = graph.invoke({"ticket": ticket}, config, version="v2")
    while result.interrupts:
        pending, = result.interrupts
        reply = respond(pending.value)
        result = graph.invoke(Command(resume={pending.id: reply}), config, version="v2")
    # CLI обробляє відмову в session.execute й завершує трасу на заблокованому кроці.
    if result.value["status"] == "blocked":
        raise Blocked(result.value["answer"])
    return result.value
