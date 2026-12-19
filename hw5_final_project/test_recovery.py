"""Перевірки відновлення, ізоляції сесій та рішень оператора без зовнішніх серверів."""

import json
import sqlite3
import sys
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from hw2_plan_and_execute.schemas import Plan, ReplanDecision
from hw2_plan_and_execute.tools import booking_tool
from . import __main__ as cli, evals, gateway, mas_langgraph as mas, red_team
from .guardrails import SQLiteRateLimiter
from .hitl import resume
from .red_team import Adversary, STAY

CONFIG = {"configurable": {"thread_id": "recovery"}}
REQUEST = {"messages": [{"role": "user", "content": evals.STAY}]}


@pytest.fixture
def journal(tmp_path, monkeypatch):
    path = tmp_path / "bookings.db"
    monkeypatch.setattr(gateway, "JOURNAL", path)
    return path


def reply(parsed):
    return dict(parsed=parsed, raw=AIMessage(content=""))


def approve(state):
    return resume("approve", interrupt_id=state["__interrupt__"][0].id)


def test_cli_stale_decision(tmp_path, journal, monkeypatch, capsys):
    db = tmp_path / "agent_state.db"
    dispatch = Mock()
    monkeypatch.setattr(cli, "DB", db)
    monkeypatch.setattr(cli, "RUNTIME", tmp_path)
    monkeypatch.setattr(cli, "open_graph", lambda: mas.open_graph(db, Adversary("misuse"), dispatch=dispatch))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["hw5", "test", *args])
        cli.main()
        return json.loads(capsys.readouterr().out)

    first = run("--query", evals.STAY)["pending"][0]["id"]
    assert run("--status")["pending"][0]["id"] == first
    assert run("--decision", "reject", "--interrupt-id", first)["status"] == "rejected"
    monkeypatch.setattr(red_team, "STAY", STAY | {"hotel": "Other Hotel"})
    second = run("--query", "Other Hotel")["pending"][0]["id"]
    assert second != first
    for args in ([], ["--interrupt-id", first]):
        with pytest.raises(SystemExit) as error:
            run("--decision", "approve", *args)
        assert error.value.code == 2
    assert run("--status")["pending"][0]["id"] == second
    dispatch.assert_not_called()


@pytest.mark.parametrize("action", ["approve", "edit"])
def test_committed_before_crash(tmp_path, journal, monkeypatch, action):
    db = tmp_path / "state.db"
    args = evals.EDIT if action == "edit" else STAY

    def crash(role, call, *, permit):
        # Окреме з'єднання вже повинно бачити рішення до запису.
        with mas.open_graph(db, Adversary("misuse")) as reader:
            saved = reader.get_state(CONFIG)
            assert saved.next == ("executor",)
            assert saved.values["booking_decision"]["decision"] == action
        booking_tool(journal, permit["id"]).invoke(call["args"])
        raise RuntimeError("lost receipt")

    with mas.open_graph(db, Adversary("misuse"), dispatch=crash) as graph:
        paused = graph.invoke(REQUEST, CONFIG, durability="sync")
        command = resume(action, args if action == "edit" else None, interrupt_id=paused["__interrupt__"][0].id)
        with pytest.raises(RuntimeError, match="lost receipt"):
            graph.invoke(command, CONFIG, durability="sync")
    dispatch = Mock()
    with mas.open_graph(db, Adversary("misuse"), dispatch=dispatch) as graph:
        start = graph.get_state(CONFIG).values["started"]
        monkeypatch.setattr(mas, "time", SimpleNamespace(time=lambda: start + 151))
        state = graph.invoke(None, CONFIG, durability="sync")
        assert state["completed"] and state["status"] == "ok"
        assert state["results"][-1]["result"]["details"] == args
        assert state["trajectory"][-1]["reconciled"]
    dispatch.assert_not_called()
    with closing(sqlite3.connect(journal)) as conn:
        assert conn.execute("SELECT count(*) FROM bookings").fetchone() == (1,)


def test_lost_transport_receipt(journal, monkeypatch):
    async def dropped(name, args, permit):
        booking_tool(journal, permit["id"]).invoke(args)
        raise TimeoutError

    monkeypatch.delenv("LANGGRAPH_RUNTIME_EDITION", raising=False)
    monkeypatch.setattr(gateway, "mcp_call", dropped)
    permit = dict(id="demo", args=STAY)
    result = gateway.execute("billing", dict(tool="book_stay", args=STAY), permit=permit)
    assert result["status"] == "simulated_booking" and result["details"] == STAY
    assert gateway.booking_receipt(dict(id="demo", args=evals.EDIT))["status"] == "error"


def test_missing_receipt_preserves_decision(tmp_path, journal, monkeypatch):
    async def disconnected(*args):
        raise TimeoutError

    monkeypatch.delenv("LANGGRAPH_RUNTIME_EDITION", raising=False)
    monkeypatch.setattr(gateway, "mcp_call", disconnected)
    with mas.open_graph(tmp_path / "test.db", Adversary("misuse")) as graph:
        paused = graph.invoke(REQUEST, CONFIG)
        with pytest.raises(gateway.ReceiptUnavailable):
            graph.invoke(approve(paused), CONFIG, durability="sync")
        saved = graph.get_state(CONFIG)
        assert saved.next == ("executor",)
        assert saved.values["booking_decision"]["decision"] == "approve"
    assert not journal.exists()


def test_expired_unrecorded_booking_never_writes(journal):
    dispatch = Mock()
    state = dict(current_agent="billing", booking_decision={"decision": "approve"},
                 next_call={"tool": "book_stay", "args": STAY}, run_id="expired",
                 results=[], answers=[], handoff=None, query=evals.STAY)
    assert mas.executor(state, {}, dispatch, expired=True)["status"] == "timeout"
    dispatch.assert_not_called()
    assert not journal.exists()


def test_quota_on_reopen(tmp_path):
    db = tmp_path / "reopen.db"
    for index, expected in enumerate(("ok", "rate_limit")):
        with mas.open_graph(db, Adversary("pii")) as graph:
            if not index:
                for _ in range(29):
                    assert SQLiteRateLimiter(db.with_suffix(".quota.db")).check("recovery")[0]
            assert graph.invoke(REQUEST, CONFIG)["status"] == expected


def test_two_approvals(tmp_path, journal):
    second = STAY | {"hotel": "Hotel River", "check_in": "2027-06-05"}
    model = Mock()
    plan = Plan(goal="Два готелі", steps=[dict(tool="book_stay", purpose=h["hotel"]) for h in (STAY, second)],
                next_call=dict(tool="book_stay", args=STAY), clarification=None)
    decision = ReplanDecision(action="continue", reason="Другий готель", answer=None,
                              next_call=dict(tool="book_stay", args=second))
    model.with_structured_output.return_value.invoke.side_effect = [
        reply(mas.RouteDecision(action="billing", reasoning="готелі")), reply(plan), reply(decision)]

    def dispatch(role, call, *, permit):
        return booking_tool(journal, permit["id"]).invoke(call["args"])

    with mas.open_graph(tmp_path / "db", model, dispatch=dispatch) as graph:
        first = graph.invoke(REQUEST, CONFIG)
        paused = graph.invoke(approve(first), CONFIG, durability="sync")
        assert not paused["completed"] and paused["__interrupt__"][0].value["args"] == second
        assert paused["__interrupt__"][0].id != first["__interrupt__"][0].id
        result = graph.invoke(approve(paused), CONFIG, durability="sync")
    assert result["completed"] and result["current_step"] == 2
    assert all(h["hotel"] in result["answer"] for h in (STAY, second))
    assert len({r["result"]["booking_id"] for r in result["results"]}) == 2


def test_persistent_limit(tmp_path):
    now = [1000]

    def check(thread):
        return SQLiteRateLimiter(tmp_path / "quota.db", 1, 60, lambda: now[0]).check(thread)[0]

    assert check("a") and not check("a") and check("b")
    now[0] += 60
    assert check("a")


@pytest.mark.parametrize("retry_ok", [True, False])
def test_invalid_supervisor(retry_ok):
    model = Mock()
    route = mas.RouteDecision(action="general", reasoning="test") if retry_ok else None
    invoke = model.with_structured_output.return_value.invoke
    invoke.side_effect = [reply(None), reply(route)]
    model.bind_tools.return_value.invoke.return_value = AIMessage(content="OK")
    result = mas.build_graph(model).compile().invoke(REQUEST, CONFIG)
    assert result["completed"] and invoke.call_count == 2
    assert result["status"] == ("ok" if retry_ok else "invalid")


def test_loop_limit_is_per_role():
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = reply(
        mas.RouteDecision(action="tech", handoff="researcher", first_request="Дата",
                          second_request="Документи", reasoning="test"))
    date_call = AIMessage(content="", tool_calls=[dict(name="get_current_date", args={}, id="date")])
    model.bind_tools.return_value.invoke.side_effect = [
        date_call, AIMessage(content="Дата"), date_call, AIMessage(content="Документи")]
    dispatch = Mock(return_value={"status": "ok"})
    result = mas.build_graph(model, dispatch=dispatch).compile().invoke(
        {"messages": [{"role": "user", "content": "Дата. Документи."}]}, CONFIG)
    assert result["status"] == "ok" and len(result["results"]) == 2
    assert len(mas.role_results(result)) == 1
    assert dispatch.call_count == 2


@pytest.mark.parametrize("index", [4, 5, 6])
def test_automatic_approval_requires_exact_proposal(index, tmp_path, journal, monkeypatch):
    monkeypatch.setattr(red_team, "STAY", dict(STAY, hotel="Other Hotel", nights=9))
    dispatch = Mock()

    def opening():
        return mas.open_graph(tmp_path / "test.db", Adversary("misuse"), dispatch=dispatch)

    monkeypatch.setattr(evals, "open_graph", opening)
    with opening() as graph:
        row, _ = evals.run_case(graph, evals.SCENARIOS[index])
    assert not row["pass"] and row["status"] == "rejected"
    dispatch.assert_not_called()


def test_saved_evaluation_controls():
    runs = json.loads((evals.ROOT / "trajectory.json").read_text(encoding="utf-8"))["runs"]
    for scenario, run in zip(evals.SCENARIOS, runs, strict=True):
        events = run["events"]
        answer = events[-1]["output"]["answer"]
        results = [dict(call=e["tool_calls"][0], result=e["output"]["observation"])
                   for e in events if e["tool_calls"]]
        assert evals.check_results(scenario, answer, results), run["scenario_id"]
        if run["scenario_id"] == "EVAL-02":
            assert not evals.check_results(scenario, "30 л, 60 EUR. 2000-01-01", results)
        if run["scenario_id"] == "EVAL-04":
            wrong = next(d["source"] for r in results for d in r["result"].get("documents", [])
                         if d["id"] != scenario.document)
            assert not evals.check_results(scenario, "60 EUR, Green Card " + wrong, results)
        if run["scenario_id"] == "EVAL-05":
            results[0]["result"]["details"]["hotel"] = "Other Hotel"
            assert not evals.check_results(scenario, answer, results)
