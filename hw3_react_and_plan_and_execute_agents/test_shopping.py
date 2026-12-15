"""Варіант 7. Сценарії магазину з реальними інструментами й локальними сховищами."""

import json
import sqlite3
from contextlib import closing

import chromadb
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from .demo import QUESTION
from .knowledge import KnowledgeBase
from .schemas import DiscountCalculator, PlaceOrder, PriceCompare, ProductSearch, ShippingCost, StockCheck
from .session import execute, open_graph, snapshot
from .shopping import observe, shopping_answer, shortlist
from .test_agents import Model, request
from .tools import SCHEMAS, call_tool, place_order


IDS = ["HP-101", "HP-102", "HP-103", "HP-104"]
SEARCH = {"query": "бездротові навушники", "category": "headphones", "max_price": 3000}
STORES = ["Audio", "Bit", "City"]
ORDER = {"product_id": "HP-101", "quantity": 1, "address": "Львів, Тестове відділення 7",
         "payment_method": "cod", "promo_code": "SOUND10"}
BUY = "Замов HP-101, 1 шт., Львів, Тестове відділення 7, при отриманні, SOUND10"
ACTIONS = [
    ("product_search", SEARCH),
    ("price_compare", {"product_id": IDS, "stores": STORES}),
    ("stock_check", {"product_id": IDS, "store": "all"}),
    ("shipping_cost", {"product_id": IDS[:3], "city": "Львів"}),
]


def tool(name, args, offers=None):
    return json.loads(call_tool(name, args, offers or [], None, "shop"))


def book_for(actions=ACTIONS):
    events = [{"name": name, "result": tool(name, args)} for name, args in actions]
    return observe({}, events)


def test_shopping_contract():
    assert set(SCHEMAS) == {a[0] for a in ACTIONS} | {"discount_calculator", "place_order", "search_knowledge"}
    assert StockCheck(product_id="hp-101", store="Audio").ids == ["HP-101"]
    assert PlaceOrder(**ORDER).quantity == 1


@pytest.mark.parametrize(("schema", "args"), [
    (ProductSearch, SEARCH | {"max_price": 0}), (ProductSearch, SEARCH | {"query": "  "}),
    (ProductSearch, SEARCH | {"category": "phones"}), (PriceCompare, {"product_id": [], "stores": STORES}),
    (PriceCompare, {"product_id": IDS, "stores": ["Bit", "Bit"]}),
    (StockCheck, {"product_id": ["HP-101", "hp-101"], "store": "all"}),
    (StockCheck, {"product_id": "HP-101", "store": "unknown"}),
    (ShippingCost, {"product_id": "HP-101", "city": "Львів, 3"}),
    (DiscountCalculator, {"price": -1, "promo_code": "SOUND10"}),
    (DiscountCalculator, {"price": 100, "promo_code": "!"}),
    (PlaceOrder, ORDER | {"quantity": 0}), (PlaceOrder, ORDER | {"quantity": True}),
    (PlaceOrder, ORDER | {"quantity": "1"}), (PlaceOrder, ORDER | {"address": "Львів"}),
    (PlaceOrder, ORDER | {"payment_method": "cash?"}), (PlaceOrder, ORDER | {"approved": True}),
    (PlaceOrder, ORDER | {"total_uah": 1}), (PlaceOrder, ORDER | {"product_id": "PC-12345678"}),
])
def test_shop_validation(schema, args):
    with pytest.raises(ValidationError):
        schema.model_validate(args)


def test_products_by_category_name_and_price():
    assert [p["product_id"] for p in tool("product_search", SEARCH)["data"]["products"]] == IDS
    assert not tool("product_search", SEARCH | {"max_price": 1889})["data"]["products"]
    assert [p["product_id"] for p in tool("product_search", SEARCH | {"query": "Orbi Flow"})["data"]["products"]] == ["HP-103"]
    assert not tool("product_search", SEARCH | {"query": "телевізор"})["data"]["products"]
    assert not tool("product_search", SEARCH | {"query": "Навушники HP-999"})["data"]["products"]


def test_cheapest_available_store_and_shipping():
    book = book_for()
    assert book["prices"]["HP-101"]["Bit"] == 2450 and book["stock"]["HP-101"]["Bit"] == 0
    assert [(o["product_id"], o["store"], o["total_uah"]) for o in shortlist(book)] == [
        ("HP-101", "Audio", 2670), ("HP-103", "City", 2370), ("HP-102", "Bit", 1970)
    ]
    assert [o["product_id"] for o in shortlist(book | {"max_price": 1970})] == ["HP-102"]
    assert shortlist(book | {"max_price": 1969}) == []


def test_never_join_stores_or_mix_cities():
    book = book_for(ACTIONS[:2] + [("stock_check", {"product_id": IDS, "store": "Bit"}), ACTIONS[-1]])
    assert "HP-101" not in [o["product_id"] for o in shortlist(book)]
    change = tool("shipping_cost", {"product_id": "HP-101", "city": "Київ"})
    changed = observe(book_for(), [{"name": "shipping_cost", "result": change}])
    assert [o["total_uah"] for o in shortlist(changed)] == [2660]
    unknown = tool("shipping_cost", {"product_id": "HP-101", "city": "Тестове"})
    assert not shortlist(observe(changed, [{"name": "shipping_cost", "result": unknown}]))


def test_only_observed_facts_are_ranked():
    for i in range(4):
        assert not shortlist(book_for(ACTIONS[:i] + ACTIONS[i+1:]))


@pytest.mark.parametrize("mode", ["react", "plan"])
def test_followup_uses_current_observations(tmp_path, mode):
    outputs = [*(request(name, **args) for name, args in ACTIONS), AIMessage(content="Варіанти.")]
    questions = [
        ("Чи є HP-105 в Audio?", "stock_check", {"store": "Audio"}, "Audio 1 шт."),
        ("Яка ціна HP-105?", "price_compare", {"stores": ["City"]}, "City 3490 грн"),
        ("Скільки коштує доставка HP-105 до Києва?", "shipping_cost", {"city": "Київ"}, "Київ — 70 грн"),
    ]
    for question, name, args, _ in questions:
        if mode == "plan":
            outputs.append({"steps": [question]})
        outputs.extend([request(name, product_id="HP-105", **args), AIMessage(content="Дані отримано.")])
        if mode == "plan":
            outputs.append({"action": "finish", "answer": "Вигадана відповідь 9000 грн."})
    with open_graph(tmp_path, model=Model(*outputs)) as graph:
        original = execute(graph, "shop", "ask", query=QUESTION, mode="react").values
        for question, _, _, expected in questions:
            result = execute(graph, "shop", "ask", query=question, mode=mode).values
            assert expected in result["answer"] and "HP-105" in result["answer"]
            assert "HP-101" not in result["answer"] and "9000" not in result["answer"]
            assert result["offers"] == original["offers"] and result["book"] == original["book"]
            assert result["history"][-1]["answer"] == result["answer"]


def render(actions):
    events = [{"node": "tools", "name": name, "result": tool(name, args)} for name, args in actions]
    book = observe({}, events)
    return shopping_answer(book, shortlist(book), events, "Неперевірений текст.")


def test_partial_stock_cannot_prove_sold_out():
    actions = [
        ("product_search", SEARCH | {"query": "Vira Air"}),
        ("price_compare", {"product_id": "HP-101", "stores": ["Bit"]}),
    ]
    for store in ("Bit", "all"):
        text = render([*actions, ("stock_check", {"product_id": "HP-101", "store": store})])
        assert "немає в наявності" not in text and "Неповні дані" in text
    assert "4 шт." in text
    assert "немає в наявності" in render([
        ("product_search", SEARCH | {"query": "Vira Pro"}),
        ("stock_check", {"product_id": "HP-104", "store": "all"}),
    ])


def test_failed_search_is_distinct_from_empty_or_recovered_search():
    invalid = ("product_search", SEARCH | {"max_price": "3000"})
    failed = render([invalid])
    assert "max_price" in failed and "немає товарів" not in failed
    assert "немає товарів" in render([("product_search", SEARCH | {"max_price": 100})])
    assert render([invalid, *ACTIONS]) == render(ACTIONS)
    assert render([*ACTIONS, invalid]) == failed
    assert "HP-999" in render([("stock_check", {"product_id": "HP-999", "store": "all"})])


@pytest.mark.parametrize(("name", "args"), [
    ("price_compare", {"product_id": "HP-999", "stores": STORES}),
    ("stock_check", {"product_id": IDS, "store": "X"}),
    ("shipping_cost", {"product_id": IDS, "city": "Тестове"}),
    ("discount_calculator", {"price": 2500, "promo_code": "EXPIRED"}),
    ("place_order", ORDER | {"product_id": "HP-104"}),
    ("place_order", ORDER | {"quantity": 5}),
    ("place_order", ORDER | {"address": "Київ, тест 7"}),
    ("place_order", ORDER | {"promo_code": "EXPIRED"}),
])
def test_error_envelope(name, args):
    result = tool(name, args, shortlist(book_for()))
    assert result["status"] == "error" and result["error"] and "data" not in result


def test_discount_before_shipping_and_tampered_total(tmp_path):
    data = tool("discount_calculator", {"price": 2590, "promo_code": "sound10"})["data"]
    assert data["final_uah"] == 2331
    offers = shortlist(book_for())
    proposal = tool("place_order", ORDER | {"quantity": 2}, offers)["data"]["order"]
    assert proposal["total_uah"] == 2 * 2331 + 80
    decision = {"action": "approve", "request_id": "demo"}
    db = tmp_path / "orders.db"
    assert json.loads(place_order(db, "demo", proposal | {"total_uah": 1}, decision, offers))["status"] == "error"
    assert not db.exists()


def test_audio_rag_in_chroma():
    kb = KnowledgeBase(chromadb.EphemeralClient())
    for query, key in [("активне шумозаглушення ANC", "audio-anc"), ("гарантія на навушники", "audio-warranty"),
                       ("кодеки Bluetooth AAC LDAC", "audio-codecs")]:
        data = kb.search(query)
        assert data["count"] >= 8 and data["documents"][0]["id"] == key


def test_replan_sold_out_and_recover_shipment(tmp_path):
    model = Model(
        {"steps": ["Пошук", "Ціни", "Наявність", "Доставка всіх"]},
        request("product_search", **SEARCH), AIMessage(content="Кандидати."), {"action": "continue"},
        request("price_compare", **ACTIONS[1][1]), AIMessage(content="Ціни."), {"action": "continue"},
        request("stock_check", **ACTIONS[2][1]), AIMessage(content="HP-104 розпродано."),
        {"action": "replan", "updated_steps": ["Доставка доступних альтернатив без HP-104"]},
        request("shipping_cost", **ACTIONS[3][1]), AIMessage(content="Готово."),
        {"action": "finish", "answer": "Помилкова ціна 1 грн"},
    )
    with open_graph(tmp_path, model=model) as graph:
        state = execute(graph, "shop", "ask", query=QUESTION).values
        assert state["completed"][-1]["step"] == "Доставка доступних альтернатив без HP-104"
        assert state["offers"] == shortlist(book_for())
        assert "2590 + 80 = 2670" in state["answer"] and "Помилкова" not in state["answer"]
        assert "немає в наявності" in state["answer"]


def test_replacement_keeps_reason_but_not_old_offer(tmp_path):
    model = Model(
        request("product_search", **(SEARCH | {"query": "Vira Pro"})),
        request("stock_check", product_id="HP-104", store="all"),
        request("product_search", **(SEARCH | {"query": "Vira"})),
        request("price_compare", product_id="HP-101", stores=STORES),
        request("stock_check", product_id="HP-101", store="all"),
        request("shipping_cost", product_id="HP-101", city="Львів"), AIMessage(content="Готово."),
    )
    with open_graph(tmp_path, model=model) as graph:
        state = execute(graph, "swap", "ask", query="Навушники Vira Pro чи Vira Air", mode="react").values
        assert [x["product_id"] for x in state["offers"]] == ["HP-101"]
        assert "немає в наявності" in state["answer"] and "Неповні дані" not in state["answer"]


def test_price_change_blocks_confirmation_of_old_city(tmp_path):
    model = Model(*(request(name, **args) for name, args in ACTIONS), AIMessage(content="Готово."),
                  request("shipping_cost", product_id="HP-101", city="Київ"),
                  request("place_order", **ORDER), AIMessage(content="Перевірте нову пропозицію."))
    with open_graph(tmp_path, model=model) as graph:
        execute(graph, "move", "ask", query=QUESTION, mode="react")
        result = execute(graph, "move", "ask", query=BUY, mode="react")
        assert not result.next and result.values["proposal"] is None
        assert result.values["offers"][0]["city"] == "Київ"


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_shop_hitl_after_restart(tmp_path, action):
    model = Model(*(request(name, **args) for name, args in ACTIONS), AIMessage(content="Готово."))
    with open_graph(tmp_path, model=model) as graph:
        response = execute(graph, "shop", "ask", query=QUESTION, mode="react")
        assert len(response.values["offers"]) == 3
    with open_graph(tmp_path, model=Model(request("place_order", **ORDER))) as graph:
        pause = execute(graph, "shop", "ask", query=BUY, mode="react")
        assert pause.next == ("place_order",)
        assert pause.values["proposal"]["total_uah"] == 2411 and "2411" in pause.values["answer"]
        token = pause.values["run_id"]
        assert not (tmp_path / "orders.db").exists()
    with open_graph(tmp_path, model=Model()) as graph:
        assert snapshot(graph, "shop").values["proposal"] == pause.values["proposal"]
        with pytest.raises(ValueError):
            execute(graph, "shop", "approve", request_id="old")
        done = execute(graph, "shop", action, request_id=token)
        assert not done.next
    if action == "reject":
        assert done.values["status"] == "rejected" and not (tmp_path / "orders.db").exists()
    else:
        with closing(sqlite3.connect(tmp_path / "orders.db")) as db:
            assert [json.loads(row[0]) for row in db.execute("SELECT build FROM orders")] == [pause.values["proposal"]]
