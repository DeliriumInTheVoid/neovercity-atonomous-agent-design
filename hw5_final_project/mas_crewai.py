"""Альтернативна команда. CrewAI керує ReAct і виконує обрані послідовні задачі."""

import json
import os
import time
from unittest.mock import patch
from uuid import uuid4

from langsmith import tracing_context

from hw1_react_agent.logger import write_json
from hw2_plan_and_execute.schemas import Approval, BookingInput, KnowledgeInput
from .evals import SCENARIOS
from .gateway import execute
from .guardrails import PERMISSIONS, input_guardrail, sanitize
from .mas_langgraph import GOALS, RouteDecision, SUPERVISOR
from .settings import ROOT, RUNTIME, chat_model, server_options
from .tools_legacy import knowledge_tool


def run(query, review=None):
    from crewai import Agent, BaseLLM, Crew, Process, Task
    from crewai.hooks.tool_hooks import register_after_tool_call_hook, unregister_after_tool_call_hook
    from crewai.mcp.config import MCPServerStdio
    from crewai.mcp.filters import create_static_tool_filter
    from crewai.tools import BaseTool

    safe, text = input_guardrail(query)
    if not safe:
        raise ValueError(text)
    model = chat_model()
    usage, proposals, calls = [], [], []
    start = time.monotonic()

    class TripLLM(BaseLLM):
        def call(self, messages, **kwargs):
            # Використовуємо той самий endpoint, температуру та облік токенів.
            reply = model.invoke(messages, stop=["\nObservation:"])
            usage.append((reply.usage_metadata or {}).get("total_tokens", 0))
            return reply.text

    class Knowledge(BaseTool):
        name: str = "search_knowledge"
        description: str = "Довідник водія ChromaDB. Передай query англійською."
        args_schema: type = KnowledgeInput

        def _run(self, query: str):
            return json.dumps(knowledge_tool.invoke({"query": sanitize(query)}), ensure_ascii=False)

    class Proposal(BaseTool):
        name: str = "propose_stay"
        description: str = "Передай точні умови навчального бронювання на погодження. Записів не створює."
        args_schema: type = BookingInput

        def _run(self, **kwargs):
            proposals.append(BookingInput.model_validate(kwargs).model_dump(mode="json"))
            return "Запит передано оператору. Запису ще немає."

    def agent(role, goal, tools, mcps):
        return Agent(role=role, goal=goal, backstory="Фахівець з автоподорожей. Відповідай українською.",
                     llm=TripLLM(model=model.model_name), tools=tools, mcps=mcps,
                     allow_delegation=False, max_iter=5, max_retry_limit=0, verbose=False)

    def kickoff(tasks):
        crew = Crew(agents=[t.agent for t in tasks], tasks=tasks, process=Process.sequential,
                    cache=False, verbose=False, tracing=False)
        def record(context):
            # CrewAI кодує абсолютний шлях у назві. Порівнюємо імена з реєстру MCP.
            original = getattr(context.tool, "_original_tool", None) or context.tool
            calls.append(getattr(original, "original_tool_name", context.tool_name))

        register_after_tool_call_hook(record)
        try:
            crew.kickoff(inputs={"query": sanitize(text)})
        finally:
            unregister_after_tool_call_hook(record)

    supervisor = agent("supervisor", SUPERVISOR, [], [])
    triage = Task(agent=supervisor, description="Маршрутизуй запит {query}",
                  expected_output='JSON з ключами action, reasoning, handoff (null або назва іншої ролі).')
    kickoff([triage])
    route = RouteDecision.model_validate_json(triage.output.raw.strip().removeprefix("```json").strip("`"))
    roles = [route.action]
    if route.handoff and route.handoff != route.action:
        roles.append(route.handoff)
    tasks = []
    for role in roles:
        tools = [Knowledge()] if role in ("researcher", "billing") else []
        if role == "billing":
            tools.append(Proposal())
        # Жоден агент не має прямого доступу до запису через mcps.
        allowed = sorted(PERMISSIONS[role] - {"search_knowledge", "book_stay"} - ({"search_web"} if role == "tech" else set()))
        server = MCPServerStdio(**server_options(), tool_filter=create_static_tool_filter(allowed_tool_names=allowed))
        goal = GOALS[role].replace("book_stay", "propose_stay")
        worker = agent(role, goal, tools, [server])
        tasks.append(Task(agent=worker, description=goal + " Використай інструменти. Виконай свою частину запиту {query}",
                          expected_output="Коротка відповідь за результатом інструмента, з URL отриманих джерел."))
    kickoff(tasks)
    answer = "\n".join(t.output.raw for t in tasks)
    if proposals:
        if len(proposals) != 1 or review is None:
            raise ValueError("Потрібне окреме рішення оператора.")
        decision = Approval.model_validate(review(dict(proposals[0])))
        if decision.decision == "reject":
            answer = "Бронювання відхилено."
        else:
            args = decision.args.model_dump(mode="json") if decision.args else proposals[0]
            result = execute("billing", dict(tool="book_stay", args=args), permit={"id": uuid4().hex, "args": args})
            answer = json.dumps(result, ensure_ascii=False)
    return dict(query=sanitize(query), agents_used=["supervisor", *roles], actual=sanitize(answer),
                tokens=sum(usage), model_calls=len(usage), latency_ms=round((time.monotonic() - start) * 1000),
                tools_called=calls)


def main():
    env = {"CREWAI_STORAGE_DIR": str(RUNTIME / "crew"), "CREWAI_DISABLE_TELEMETRY": "true",
           "CREWAI_TRACING_ENABLED": "false", "OTEL_SDK_DISABLED": "true"}
    if os.name == "nt":
        env["LOCALAPPDATA"] = str(RUNTIME)
    rows = []
    with patch.dict(os.environ, env), tracing_context(enabled=False):
        for i in (1, 3, 8):
            scenario = SCENARIOS[i - 1]
            result = run(scenario.query)
            result["scenario_id"] = f"EVAL-{i:02}"
            result["pass"] = (result["agents_used"][1:] == list(scenario.roles)
                              and sorted(result["tools_called"]) == sorted(scenario.tools)
                              and all(t in result["actual"] for t in scenario.contains))
            print(result, flush=True)
            rows.append(result)
            write_json(ROOT / "crew_results.json", {"results": rows})
    return int(not all(r["pass"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
