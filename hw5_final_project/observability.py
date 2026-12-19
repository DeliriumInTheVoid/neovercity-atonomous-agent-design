"""Локальні траси LangSmith без тексту водія. Зовнішній експорт лише за згодою."""

import asyncio
import json
import os
from datetime import datetime, timedelta

from langsmith import Client
from langsmith.run_trees import RunTree
from hw1_react_agent.logger import write_json
from .settings import ROOT


def metrics(events):
    return {
        "agents_used": list(dict.fromkeys(e["agent_name"] for e in events)),
        "tools_called": [call["tool"] for e in events for call in e["tool_calls"]],
        "tokens": sum(e.get("usage", {}).get("total_tokens", 0) for e in events),
    }


async def verify_trace(tree, project="hw5-road-trip"):
    """Звіряємо збережені метрики й належність кожного кроку до траси."""
    client = Client()
    project_id = str(client.read_project(project_name=project).id)
    for node in [tree, *tree["children"]]:
        for delay in (0, 1, 2, 4):
            await asyncio.sleep(delay)
            try:
                stored = await client.runs.retrieve(
                    node["id"], project_id=project_id, selects=["NAME", "OUTPUTS", "TRACE_ID"])
            except Exception:
                if delay == 4:
                    raise
                continue
            if (stored.name == node["name"] and stored.outputs == node["outputs"]
                    and str(stored.trace_id) == tree["id"]):
                break
        else:
            raise RuntimeError(f"Дані LangSmith відрізняються для {node['name']}.")


def save_trace(scenario_id, events):
    project = "hw5-road-trip"
    root = RunTree(name=scenario_id, project_name=project, inputs={"scenario_id": scenario_id},
                   start_time=datetime.fromisoformat(events[0]["timestamp"]))
    for step in events:
        start = datetime.fromisoformat(step["timestamp"])
        span = root.create_child(f"{step['agent_name']}.{step['node_name']}", start_time=start,
                                 inputs={"step": step["step_number"]})
        span.end(end_time=start + timedelta(milliseconds=step["duration_ms"]),
                 outputs={"tools": metrics([step])["tools_called"], "usage_metadata": step.get("usage", {})})
    root.end(end_time=span.end_time, outputs=metrics(events))

    def tree(run):
        return dict(id=str(run.id), name=run.name, start=run.start_time.isoformat(),
                    end=run.end_time.isoformat(), outputs=run.outputs, children=[tree(c) for c in run.child_runs])

    path = ROOT / "evidence" / f"{scenario_id}.json"
    path.parent.mkdir(exist_ok=True)
    write_json(path, tree(root))
    if os.getenv("HW5_LANGSMITH", "").lower() == "true":
        if not os.getenv("LANGSMITH_API_KEY"):
            raise ValueError("Потрібен LANGSMITH_API_KEY.")
        root.post(exclude_child_runs=False)
        root.client.flush(timeout=15)
        asyncio.run(verify_trace(tree(root), project))
        url = root.get_url()
        print(scenario_id, url, flush=True)
        return url


if __name__ == "__main__":
    # Окремий запуск для демонстраційних трас, без повторних запитів до моделі.
    records = json.loads((ROOT / "trajectory.json").read_text(encoding="utf-8"))
    links = {}
    for run in records["runs"]:
        key = run["scenario_id"]
        if key in ("EVAL-04", "EVAL-07"):
            url = save_trace(key, run["events"])
            if url:
                links[key] = url
                write_json(ROOT / "evidence" / "langsmith.json", links)
