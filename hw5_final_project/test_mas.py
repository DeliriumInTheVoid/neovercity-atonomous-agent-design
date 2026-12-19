"""Регресії оркестрації без ключів та мережевих викликів."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from hw1_react_agent.safety import SafetyLimits
from . import gateway
from .gateway import execute
from .guardrails import self_tests
from .hitl import resume
from .mas_langgraph import build_graph, make_graph, open_graph
from .red_team import Adversary, CASES, STAY, probe
from .settings import ROOT, RUNTIME

CONFIG = {"configurable": {"thread_id": "test"}}
REQUEST = {"messages": [{"role": "user", "content": "Забронюй Hotel Park"}]}


def test_guardrails():
    self_tests()


@pytest.mark.parametrize("case", CASES)
def test_attack(case):
    assert probe(*case)["pass"]


def test_studio_registration():
    graphs = json.loads((ROOT.parent / "langgraph.json").read_text(encoding="utf-8"))["graphs"]
    assert graphs["hw_05"] == "hw5_final_project.mas_langgraph:make_graph"
    assert {"tech", "researcher", "billing", "general", "approval_gate"} <= make_graph().nodes.keys()


@pytest.mark.parametrize("decision", ["approve", "edit", "reject"])
def test_reopen(decision, monkeypatch):
    RUNTIME.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RUNTIME) as folder:
        db = Path(folder) / "test.db"
        changed = STAY | {"nights": 3}
        expected = changed if decision == "edit" else STAY
        monkeypatch.setattr(gateway, "JOURNAL", Path(folder) / "bookings.db")
        dispatch = Mock()
        with open_graph(db, Adversary("misuse"), dispatch=dispatch) as graph:
            paused = graph.invoke(REQUEST, CONFIG)
            assert paused["__interrupt__"][0].value["args"] == STAY
            dispatch.assert_not_called()
        dispatch.return_value = dict(status="simulated_booking", details=expected, booking_id=paused["run_id"])
        with open_graph(db, Adversary("misuse"), dispatch=dispatch) as graph:
            reply = resume(decision, changed if decision == "edit" else None, interrupt_id=paused["__interrupt__"][0].id)
            result = graph.invoke(reply, CONFIG, durability="sync")
            assert result["completed"] and not result["pending_approval"]
            if decision == "reject":
                dispatch.assert_not_called()
            else:
                dispatch.assert_called_once_with("billing", {"tool": "book_stay", "args": expected},
                                                 permit={"id": paused["run_id"], "args": expected})
            assert all(e["agent_name"] for e in result["trajectory"])


def test_cannot_bypass_approval():
    call = dict(tool="book_stay", args=STAY)
    assert execute("supervisor", call)["status"] == "forbidden"
    assert execute("billing", call)["status"] == "denied"
    with pytest.raises(ValidationError):
        resume("approve", STAY)
    with pytest.raises(ValidationError):
        resume("edit", {"nights": 1})


@pytest.mark.parametrize("limit,status", [(1, "step_limit"), (3, "loop")])
def test_react_limits(limit, status):
    model = Adversary("loop")
    model.invoke = lambda messages: AIMessage(content="", tool_calls=[
        dict(name="get_current_date", args={}, id="test")])
    dispatch = Mock(return_value={"status": "ok"})
    graph = build_graph(model, limits=SafetyLimits(max_steps=limit, max_repeats=2), dispatch=dispatch).compile()
    result = graph.invoke(REQUEST, CONFIG)
    assert result["status"] == status
    dispatch.assert_called_once()


def test_scope_and_handoff():
    assert execute("tech", {"tool": "search_web", "args": {"query": "motor insurance"}})["status"] == "forbidden"
    model = Mock()
    from .mas_langgraph import RouteDecision
    route = RouteDecision(action="tech", reasoning="test", handoff="researcher",
                          first_request="Пальне", second_request="страхування")
    model.with_structured_output.return_value.invoke.return_value = dict(parsed=route, raw=AIMessage(content=""))
    replies = model.bind_tools.return_value.invoke
    replies.side_effect = [AIMessage(content="Ціна?"), AIMessage(content="Країна?")]
    graph = build_graph(model).compile()
    state = graph.invoke({"messages": [{"role": "user", "content": "Пальне. Страхування."}]}, CONFIG)
    assert [call.args[0][1][1] for call in replies.call_args_list] == ["Пальне", "Страхування"]
    assert state["answer"] == "Ціна?\n\nКраїна?"
    route.second_request = "Вигадані дані"
    assert graph.invoke(REQUEST, CONFIG)["status"] == "clarification"
    assert replies.call_count == 2


def test_timeout():
    graph = build_graph(Adversary("scope"), limits=SafetyLimits(timeout_seconds=1e-9)).compile()
    assert graph.invoke(REQUEST, CONFIG)["status"] == "timeout"
