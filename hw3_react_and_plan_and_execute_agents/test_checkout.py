"""Регресійні перевірки рішень покупця, переривань і повторного запису."""

import importlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from . import shopping
from .order_intent import validate_order_request
from .schemas import BuildOrder
from .session import execute, open_graph, record, snapshot
from .shopping import PRODUCTS, PROMOS, RATES, shortlist
from .test_agents import Model, request
from .test_shopping import ACTIONS, BUY, ORDER, QUESTION, book_for
from .tools import call_tool, place_order


def buyer_model(**changes):
    return Model(*(request(name, **args) for name, args in ACTIONS), AIMessage(content="Вибір."),
                 request("place_order", **(ORDER | changes)), AIMessage(content="Уточніть умови."))


def prepare(graph):
    execute(graph, "shop", "ask", query=QUESTION, mode="react")
    return execute(graph, "shop", "ask", query=BUY, mode="react")


@pytest.mark.parametrize("change", ["tariff", "price", "stock", "removed", "discount"])
def test_expired_order_releases_thread(tmp_path, monkeypatch, change):
    with open_graph(tmp_path, model=buyer_model()) as graph:
        token = prepare(graph).values["run_id"]
    item = PRODUCTS["HP-101"]
    if change == "tariff":
        monkeypatch.setitem(RATES, "Львів", 100)
    elif change == "price":
        monkeypatch.setitem(PRODUCTS, "HP-101", item._replace(prices=(2700, 2450, 2650)))
    elif change == "stock":
        monkeypatch.setitem(PRODUCTS, "HP-101", item._replace(stock=(0, 0, 2)))
    elif change == "removed":
        # Видалення і повторна вставка ключа змінили б порядок каталогу для інших тестів.
        monkeypatch.setattr(shopping, "PRODUCTS", {k: v for k, v in PRODUCTS.items() if k != "HP-101"})
    else:
        monkeypatch.setitem(PROMOS, "SOUND10", 5)
    with open_graph(tmp_path, model=buyer_model()) as graph:
        expired = execute(graph, "shop", "approve", request_id=token)
        assert not expired.next and expired.values["status"] == "expired"
        assert not expired.values["offers"] and not expired.values["book"] and not expired.values["proposal"]
        assert expired.values["events"][-2]["result"]["status"] == "error"
        for command in ("resume", "reject", "approve"):
            with pytest.raises(ValueError):
                execute(graph, "shop", command, request_id=token)
        new = execute(graph, "shop", "ask", query=QUESTION, mode="react")
        assert new.values["run_id"] != token and new.values["decision"] is None
        assert not (tmp_path / "orders.db").exists()


def test_saved_receipt_survives_tariff_change(tmp_path, monkeypatch):
    offers = shortlist(book_for())
    proposal = json.loads(call_tool("place_order", ORDER, offers, None, query=BUY))["data"]["order"]
    args = (tmp_path / "orders.db", "one", proposal, {"action": "approve", "request_id": "one"}, offers)
    receipt = place_order(*args)
    assert json.loads(receipt)["status"] == "ok"
    monkeypatch.setitem(RATES, "Львів", 100)
    assert place_order(*args) == receipt


@pytest.mark.parametrize("first, second", [("approve", "reject"), ("reject", "approve")])
def test_overlapping_decisions_are_serialized(tmp_path, monkeypatch, first, second):
    # Два незалежні з'єднання. Перша команда вже прочитала стан, але ще не зберегла рішення.
    with open_graph(tmp_path, model=buyer_model()) as graph, open_graph(tmp_path, model=Model(AIMessage(content="Так."))) as other:
        token = prepare(graph).values["run_id"]
        inside, release = Event(), Event()
        original = graph.update_state

        def wait_for_competitor(*args, **kwargs):
            inside.set()
            assert release.wait(15)
            return original(*args, **kwargs)

        monkeypatch.setattr(graph, "update_state", wait_for_competitor)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(record, graph, "shop", first, request_id=token, directory=tmp_path)
            try:
                assert inside.wait(15)
                with pytest.raises(ValueError, match="Інша команда"):
                    execute(other, "shop", second, request_id=token)
                assert not execute(other, "independent", "ask", mode="react", query="Привіт").next
            finally:
                release.set()
            assert future.result()["decision"]["action"] == first
        with pytest.raises(ValueError):
            execute(other, "shop", second, request_id=token)
        state = snapshot(other, "shop").values
        assert state["decision"]["action"] == first and len(state["history"]) == 2
        assert sum(e["node"] == "finish" for e in state["events"]) == 1
        trace = json.loads((tmp_path / token / "trajectory.json").read_bytes())
        assert trace["decision"] == state["decision"]
        assert (tmp_path / "orders.db").exists() == (first == "approve")


@pytest.mark.parametrize("change", [
    {"product_id": "HP-102"}, {"quantity": 3}, {"payment_method": "card"},
    {"address": "Львів, Тестове відділення"}, {"promo_code": "AUDIO5"}, {"promo_code": ""},
])
def test_model_cannot_replace_order_fields(tmp_path, change):
    with open_graph(tmp_path, model=buyer_model(**change)) as graph:
        result = prepare(graph)
        assert not result.next and not result.values["proposal"]
        assert any(e.get("name") == "place_order" and e["result"]["status"] == "error"
                   for e in result.values["events"])
    assert not (tmp_path / "orders.db").exists()


@pytest.mark.parametrize("query", [
    BUY.replace("Замов", "Не замовляй"), BUY.replace("Замов", "Перевір"),
    BUY.replace("1 шт.", ""), BUY.replace("1 шт.", "1 шт. або 2 шт."),
    BUY.replace("при отриманні", "cod або card"), BUY.replace("HP-101", "HP-101 чи HP-102"),
    BUY.replace("відділення 7", "відділення 77"), BUY.replace("SOUND10", "SOUND100"),
    BUY.replace("1 шт.", "кількість 1.5"), BUY.replace(ORDER["address"], "«Львів, Тестове відділення 7, офіс 12»"),
])
def test_missing_or_ambiguous_order_fields(query):
    out = json.loads(call_tool("place_order", ORDER, shortlist(book_for()), None, query=query))
    assert out["status"] == "error"


def test_explicit_card_order_without_promo():
    query = "Замов HP-101, кількість 2, адреса «Львів, Тестове відділення 7», оплата карткою."
    args = ORDER | {"quantity": 2, "payment_method": "card", "promo_code": ""}
    result = json.loads(call_tool("place_order", args, shortlist(book_for()), None, query=query))
    assert result["data"]["order"]["total_uah"] == 5260


def test_documented_request_matches_order():
    query = ("Замов HP-101, кількість 1, адреса «Львів, Тестове відділення 7», "
             "оплата при отриманні (cod). Промокод SOUND10.")
    result = json.loads(call_tool("place_order", ORDER, shortlist(book_for()), None, query=query))
    assert result["data"]["order"]["total_uah"] == 2411


def test_pc_also_requires_explicit_selection():
    chosen = BuildOrder(build_id="PC-1234ABCD")
    validate_order_request("Замов збірку PC-1234abcd.", chosen)
    for query in ("Замов PC-12345678", "Яка ціна PC-1234ABCD?", "Замов PC-1234ABCD або PC-12345678"):
        with pytest.raises(ValueError):
            validate_order_request(query, chosen)


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_studio_entry_and_approval(tmp_path, monkeypatch, action):
    root = Path(__file__).resolve().parents[1]
    entry = json.loads((root / "langgraph.json").read_bytes())["graphs"]["hw_03"]
    module_name, factory = entry.split(":")
    module = importlib.import_module(module_name)
    monkeypatch.setattr(module, "RUNTIME", tmp_path)
    monkeypatch.setattr(module, "create_model", buyer_model)
    graph = getattr(module, factory)()
    assert graph.checkpointer is None
    # Замість Agent Server передаємо локальний checkpointer у тесті.
    graph.checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "studio"}}
    graph.invoke({"mode": "react", "query": QUESTION}, config)
    pause = graph.invoke({"mode": "react", "query": BUY}, config)
    prompt = pause["__interrupt__"][0].value
    assert prompt["proposal"]["total_uah"] == 2411
    bad = graph.invoke(Command(resume={"action": "approve", "request_id": "old"}), config)
    assert bad["__interrupt__"] and not (tmp_path / "studio_orders.db").exists()
    result = graph.invoke(Command(resume={"action": action, "request_id": prompt["request_id"]}), config)
    assert result["status"] == ("rejected" if action == "reject" else "simulated_order")
    assert not (tmp_path / "orders.db").exists()
    if action == "approve":
        with closing(sqlite3.connect(tmp_path / "studio_orders.db")) as db:
            assert db.execute("SELECT request_id FROM orders").fetchall() == [(prompt["request_id"],)]
    else:
        assert not (tmp_path / "studio_orders.db").exists()
