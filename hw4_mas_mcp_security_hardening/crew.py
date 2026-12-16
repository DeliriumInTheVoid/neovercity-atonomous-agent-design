"""CrewAI: triage делегує роботу через ConditionalTask з фіксованими виконавцями."""

import os
from contextlib import contextmanager
from pathlib import Path

from .guardrails import Blocked
from .model import ACTIONS, GOALS, instruction
from .support import Case, Support, decide, question, task_text

RUNTIME = Path(__file__).resolve().parent / ".runtime"


@contextmanager
def local_storage():
    # CrewAI звертається до каталогу профілю вже під час імпорту на Windows.
    settings = {"CREWAI_STORAGE_DIR": str(RUNTIME / "crew"), "CREWAI_DISABLE_TELEMETRY": "true",
                "CREWAI_TRACING_ENABLED": "false"}
    if os.name == "nt":
        settings["LOCALAPPDATA"] = str(RUNTIME)
    previous = {key: os.getenv(key) for key in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@local_storage()
def run(ticket: str, support: Support, respond) -> Case:
    from crewai import Agent, BaseLLM, Crew, Process, Task
    from crewai.tasks.conditional_task import ConditionalTask

    state: Case = {"ticket": ticket}

    class ShopLLM(BaseLLM):
        """Передаємо повний контекст ролі й завдання CrewAI спільному клієнту моделі."""
        shop_role: str

        def call(self, messages, **kwargs):
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            action = support.choose(self.shop_role, messages)
            return f"Final Answer: {action}"

    agents = {
        role: Agent(role=role, goal=goal, backstory="Спеціаліст служби підтримки магазину.",
                    llm=ShopLLM(model=support.model.name, shop_role=role),
                    allow_delegation=False, max_iter=2, max_retry_limit=0, verbose=False)
        for role, goal in GOALS.items()
    }

    def parameters(role):
        return dict(agent=agents[role], description=instruction(role) + "\nТікет — {ticket}",
                    expected_output="Одна назва дії з переліку " + ", ".join(ACTIONS[role]))

    class DelegatedTask(ConditionalTask):
        def should_execute(self, context):
            # Попередню задачу могли пропустити. Читаємо лише результат triage.
            target = self.context[0].output.raw
            if target not in ACTIONS["triage"]:
                raise Blocked("Невідомий одержувач.")
            if target != self.agent.role:
                return False
            with support.trace.span("handoff") as span:
                span["target"] = state["route"] = target
            return True

    triage = Task(**parameters("triage"))
    tasks = {role: DelegatedTask(**parameters(role), context=[triage]) for role in ACTIONS["triage"]}
    crew = Crew(agents=list(agents.values()), tasks=[triage, *tasks.values()], process=Process.sequential,
                cache=False, verbose=False, tracing=False)
    crew.kickoff(inputs={"ticket": ticket})
    role = state["route"]
    state.update(support.handle(role, tasks[role].output.raw, state))
    if state["status"] == "offer":
        prompt = question(state)
        state.update(decide(prompt, respond(prompt)))
    if state["status"] == "verify":
        with support.trace.span("handoff") as span:
            span["target"] = "billing"
        verify = Task(**parameters("billing"))
        Crew(agents=[agents["billing"]], tasks=[verify], cache=False,
             verbose=False, tracing=False).kickoff(inputs={"ticket": task_text(state)})
        state.update(support.handle("billing", verify.output.raw, state))
    if state["status"] == "approval":
        prompt = question(state)
        state.update(decide(prompt, respond(prompt)))
    if state["status"] == "approved":
        state.update(support.settle(state))
    return state
