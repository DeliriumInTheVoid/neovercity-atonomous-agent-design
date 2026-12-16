"""Єдина точка входу. Рішення клієнта та оператора надходять окремо від тікета."""

from pathlib import Path

from langsmith import tracing_context

from .guardrails import Blocked, clean, redact
from .model import Model
from .observability import Trace
from .support import Support, finish

ROOT = Path(__file__).resolve().parent


def execute(engine: str, ticket: str, respond, *, model=None, shop="default", trace_path: Path | None = None):
    if engine not in ("langgraph", "crewai"):
        raise ValueError("Невідома реалізація.")
    model = model or Model()
    trace = Trace(engine, model.name)
    support = Support(model, trace, shop)

    def ask(prompt):
        with trace.span("hitl." + prompt["actor"], **prompt) as span:
            reply = respond(prompt)
            if reply not in prompt["options"]:
                raise Blocked("Некоректне рішення. Дію скасовано.")
            span["reply"] = reply
            return reply

    status = "error"
    try:
        # Залишаємо власні RunTree. Автотрасування LangChain могло б надіслати стан графа.
        with tracing_context(enabled=False):
            with trace.span("input_guardrail") as span:
                ticket = clean(ticket)
                span["accepted"] = True
            if engine == "langgraph":
                from .graph import run
            else:
                from .crew import run
            state = run(ticket, support, ask)
            with trace.span("output_guardrail") as span:
                answer = redact(state["answer"])
                span.update(answer=answer)
            status = state["status"]
            return {"status": status, "answer": answer, "tokens": trace.tokens}
    except Blocked as exc:
        status = "blocked"
        return {**finish(status, str(exc)), "tokens": trace.tokens}
    finally:
        trace.save(trace_path or ROOT / ".runtime" / f"{engine}.json", status)
