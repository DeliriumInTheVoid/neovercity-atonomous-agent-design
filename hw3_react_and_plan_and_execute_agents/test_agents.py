"""Відтворювані сценарії. Тільки модель замінено чергою контрольованих відповідей."""

import json
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from .__main__ import chat
from .react import Limits
from .schemas import Plan, ReplanDecision
from .session import execute, open_graph, snapshot
from .test_tools import SPEC


class Model:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def bind_tools(self, tools):
        assert len(tools) in (4, 7)
        return self

    def with_structured_output(self, schema, *, method):
        assert method == "function_calling"
        return SimpleNamespace(invoke=lambda messages: schema.model_validate(self.invoke(messages)))

    def invoke(self, messages):
        self.calls.append(messages)
        result = next(self.outputs)
        return result() if callable(result) else result


def request(name="find_builds", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "test-call"}])


def select_pc(graph):
    selected = execute(graph, "buyer", "ask", query="Ігрова збірка", mode="react")
    return selected.values["offers"][1]["build_id"]


def test_react_cycle_and_observation(tmp_path):
    model = Model(request(**SPEC), AIMessage(content="Варіанти підібрано."))
    with open_graph(tmp_path, model=model) as graph:
        result = execute(graph, "p1", "ask", query="Ігровий ПК", mode="react")
        assert result.values["status"] == "finished" and not result.next
        tool = model.calls[1][-1]
        assert isinstance(tool, ToolMessage) and tool.tool_call_id == "test-call"
        assert json.loads(tool.content)["data"]["builds"] == result.values["offers"]


def test_price_differences_come_from_catalog(tmp_path):
    model = Model(request(**SPEC, unverified=["білий корпус"]), AIMessage(content="Доплата 1350 грн"))
    with open_graph(tmp_path, model=model) as graph:
        state = execute(graph, "p1", "ask", query="Ігровий ПК", mode="react").values
        assert "1350 грн" not in state["answer"] and "+1300 грн" in state["answer"]
        assert "білий корпус" in state["answer"]


def test_rag_is_optional_for_react(tmp_path):
    class Reference:
        def search(self, query):
            return {"documents": [{"id": "psu", "text": query}]}

    model = Model(AIMessage(content="Який бюджет?"),
                  request("search_knowledge", query="Блок живлення"), AIMessage(content="Див. psu"))
    with open_graph(tmp_path, model=model, knowledge=Reference()) as graph:
        simple = execute(graph, "guide", "ask", query="Потрібен ПК", mode="react").values
        assert all(e["node"] != "tools" for e in simple["events"])
        rag = execute(graph, "guide", "ask", query="Який БЖ?", mode="react").values
        assert [e["name"] for e in rag["events"] if e["node"] == "tools"] == ["search_knowledge"]


def test_stale_selection_after_failed_search(tmp_path):
    with open_graph(tmp_path, model=Model(request(**SPEC), AIMessage(content="Вибір."))) as graph:
        old = select_pc(graph)
    model = Model(request(tasks=["gaming"], max_uah=1500), AIMessage(content="Немає."),
                  request("place_order", build_id=old), AIMessage(content="Оберіть інший ПК."))
    with open_graph(tmp_path, model=model) as graph:
        state = execute(graph, "buyer", "ask", query="Зміни бюджет до 1500 грн", mode="react").values
        assert not state["offers"]
        assert not execute(graph, "buyer", "ask", query=f"Замов {old}", mode="react").next
    assert not (tmp_path / "orders.db").exists()


@pytest.mark.parametrize(("limit", "stop"), [(1, "max_steps"), (10, "repeat")])
def test_loop_guards(tmp_path, limit, stop):
    model = Model(request(**SPEC), request(**dict(reversed(list(SPEC.items())))))
    with open_graph(tmp_path, model=model, limits=Limits(max_steps=limit)) as graph:
        result = execute(graph, "t", "ask", query="Підбери ПК", mode="react")
        assert result.values["status"] == stop
        assert sum(e["node"] == "tools" for e in result.values["events"]) == 1


def test_timeout_during_model_call(tmp_path):
    def slow():
        time.sleep(0.15)
        return AIMessage(content="Запізно")

    with open_graph(tmp_path, model=Model(slow), limits=Limits(timeout=0.01)) as graph:
        result = execute(graph, "t", "ask", query="Підбери ПК", mode="react")
        assert result.values["status"] == "timeout"


def test_replan_continue_finish(tmp_path):
    model = Model(
        {"steps": ["Пошук", "Старий крок"]},
        request(**SPEC), AIMessage(content="Є пропозиції."),
        {"action": "replan", "updated_steps": ["Перевір пам’ять", "Підсумуй"]},
        AIMessage(content="У всіх є 32 ГБ."), {"action": "continue"},
        AIMessage(content="Підсумок."), {"action": "finish", "answer": "Готово."},
    )
    with open_graph(tmp_path, model=model) as graph:
        state = execute(graph, "p", "ask", query="Підбір ПК").values
        assert [c["step"] for c in state["completed"]] == ["Пошук", "Перевір пам’ять", "Підсумуй"]
        assert [c["action"] for c in state["events"] if c["node"] == "replanner"] == ["replan", "continue", "finish"]
        assert state["status"] == "finished"


def test_invalid_plan_retry_and_ambiguity(tmp_path):
    model = Model({"steps": []}, {"steps": ["Уточни бюджет"]},
                  AIMessage(content="Який бюджет?"), {"action": "finish", "answer": "Який бюджет?"})
    with open_graph(tmp_path, model=model) as graph:
        result = execute(graph, "test", "ask", query="Потрібен ПК")
        assert result.values["answer"] == "Який бюджет?" and not result.values["offers"]


def test_invalid_query_does_not_block_thread(tmp_path):
    with open_graph(tmp_path, model=Model(AIMessage(content="Який бюджет?"))) as graph:
        with pytest.raises(ValueError):
            execute(graph, "p", "ask", query="   ")
        assert not snapshot(graph, "p").next
        assert not execute(graph, "p", "ask", query="Потрібен ПК", mode="react").next


def test_no_results_answer_rejects_invented_offers(tmp_path):
    model = Model(request(tasks=["gaming"], max_uah=1000), AIMessage(content="Замов PC-11111111"))
    with open_graph(tmp_path, model=model) as graph:
        state = execute(graph, "p", "ask", query="Ігровий до 1000", mode="react").values
        assert "Немає збірок" in state["answer"] and "PC-" not in state["answer"]


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_checkpoint_memory_and_approval(tmp_path, action):
    with open_graph(tmp_path, model=Model(request(**SPEC), AIMessage(content="Готово."))) as graph:
        code = select_pc(graph)
    model = Model({"steps": ["Замов одну збірку"]}, request("place_order", build_id=code))
    with open_graph(tmp_path, model=model) as graph:
        pending = execute(graph, "buyer", "ask", query=f"Замов {code}")
        assert pending.next == ("place_order",)
        assert code in model.calls[0][-1].content
        assert pending.values["proposal"]["build_id"] == code
        assert len(pending.values["history"]) == 1
        assert not snapshot(graph, "other").values
        token = pending.values["run_id"]
        with pytest.raises(ValueError):
            execute(graph, "buyer", "resume")
        with pytest.raises(ValueError):
            execute(graph, "buyer", "approve", request_id="old")
        with pytest.raises(ValueError):
            execute(graph, "buyer", "ask", query="Інший запит")
        assert not (tmp_path / "orders.db").exists()
    with open_graph(tmp_path, model=Model()) as graph:
        assert snapshot(graph, "buyer").next == ("place_order",)
        done = execute(graph, "buyer", action, request_id=token)
        assert not done.next and len(done.values["history"]) == 2
        assert done.values["status"] == ("simulated_order" if action == "approve" else "rejected")
        with pytest.raises(ValueError):
            execute(graph, "buyer", "approve", request_id=token)
    if action == "approve":
        with closing(sqlite3.connect(tmp_path / "orders.db")) as db:
            assert db.execute("SELECT request_id FROM orders").fetchall() == [(token,)]
    else:
        assert not (tmp_path / "orders.db").exists()


def test_no_order_for_unsolicited_or_unknown_build(tmp_path):
    premature = request("place_order", build_id="PC-12345678")
    with open_graph(tmp_path, model=Model(premature, AIMessage(content="Оберіть збірку."))) as graph:
        state = execute(graph, "new", "ask", query="Замов ПК", mode="react")
        assert not state.next and state.values["proposal"] is None
        assert not (tmp_path / "orders.db").exists()


def test_retry_failed_order_does_not_need_new_approval(tmp_path):
    with open_graph(tmp_path, model=Model(request(**SPEC), AIMessage(content="Є."))) as graph:
        code = select_pc(graph)
    with open_graph(tmp_path, model=Model(request("place_order", build_id=code))) as graph:
        state = execute(graph, "buyer", "ask", mode="react", query=f"Замов {code}")
        token = state.values["run_id"]
        # Каталог замість файлу імітує тимчасову неможливість запису.
        db_path = tmp_path / "orders.db"
        db_path.mkdir()
        with pytest.raises(RuntimeError, match="SQLite|OperationalError"):
            execute(graph, "buyer", "approve", request_id=token)
        db_path.rmdir()
        with pytest.raises(ValueError):
            execute(graph, "buyer", "reject", request_id=token)
        assert execute(graph, "buyer", "resume").values["status"] == "simulated_order"


def test_chat_keeps_pending_order_on_exit(tmp_path, monkeypatch, capsys):
    with open_graph(tmp_path, model=Model(request(**SPEC), AIMessage(content="Вибір."))) as graph:
        code = select_pc(graph)
    entries = iter([f"Замов {code}", "так", "/exit", "reject", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(entries))
    with open_graph(tmp_path, model=Model(request("place_order", build_id=code))) as graph:
        chat(graph, "buyer", tmp_path, "react")
        assert snapshot(graph, "buyer").next == ("place_order",)
        assert "Рішення ще не записано" in capsys.readouterr().out
    with open_graph(tmp_path, model=Model()) as graph:
        chat(graph, "buyer", tmp_path, "react")
        state = snapshot(graph, "buyer").values
        assert state["status"] == "rejected"
        trace = json.loads((tmp_path / state["run_id"] / "trajectory.json").read_text(encoding="utf-8"))
        assert trace["decision"]["action"] == "reject"
        assert not (tmp_path / "orders.db").exists()
