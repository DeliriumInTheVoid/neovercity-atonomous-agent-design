"""Єдина межа перевірки аргументів та JSON-результатів для обох агентів."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import ValidationError

from .catalog import compare_builds, find_builds
from .order_intent import validate_order_request
from .schemas import (
    BuildOrder, CompareBuilds, DiscountCalculator, FindBuilds, PlaceOrder, PriceCompare,
    ProductSearch, SearchKnowledge, ShippingCost, StockCheck,
)
from .shopping import discount_calculator, order_quote, price_compare, product_search, shipping_cost, stock_check


SHOP = {
    "product_search": (ProductSearch, product_search), "price_compare": (PriceCompare, price_compare),
    "stock_check": (StockCheck, stock_check), "shipping_cost": (ShippingCost, shipping_cost),
    "discount_calculator": (DiscountCalculator, discount_calculator),
}
SCHEMAS = {**{name: pair[0] for name, pair in SHOP.items()},
           "search_knowledge": SearchKnowledge, "place_order": PlaceOrder}
PC_SCHEMAS = {"find_builds": FindBuilds, "compare_builds": CompareBuilds,
              "search_knowledge": SearchKnowledge, "place_order": BuildOrder}


def definitions(schemas):
    return [
        {"type": "function", "function": {"name": name, "description": schema.__doc__,
                                          "parameters": schema.model_json_schema()}}
        for name, schema in schemas.items()
    ]


TOOLS = definitions(SCHEMAS)
PC_TOOLS = definitions(PC_SCHEMAS)


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def ok(data: dict) -> str:
    return dumps({"status": "ok", "data": data})


def error(message: str) -> str:
    return dumps({"status": "error", "error": message})


def preview_order(build_id: str, offers: list[dict]) -> dict:
    for offer in offers:
        if offer.get("build_id") == build_id:
            return {"approval_required": True, "build": offer}
    raise ValueError("Оберіть одну збірку з останнього підбору цього діалогу.")


def call_tool(name: str, args: dict, offers: list[dict], knowledge, catalog=None, query=None) -> str:
    """Від LLM приймаємо лише аргументи схеми. Запис до БД тут недоступний."""
    if catalog is None:
        catalog = "pc" if name in ("find_builds", "compare_builds") or "build_id" in args else "shop"
    schemas = PC_SCHEMAS if catalog == "pc" else SCHEMAS
    if name not in schemas:
        return error("Невідомий інструмент.")
    try:
        params = schemas[name].model_validate(args)
        if isinstance(params, (BuildOrder, PlaceOrder)) and query is not None:
            validate_order_request(query, params)
        if name in SHOP:
            return ok(SHOP[name][1](params))
        if isinstance(params, FindBuilds):
            return ok(find_builds(params))
        if isinstance(params, CompareBuilds):
            return ok(compare_builds(offers, params.build_ids))
        if isinstance(params, BuildOrder):
            return ok(preview_order(params.build_id, offers))
        if isinstance(params, PlaceOrder):
            return ok({"approval_required": True, "order": order_quote(params, offers)})
        try:
            return ok(knowledge.search(params.query))
        except Exception as exc:
            # Не передаємо моделі адреси, заголовки або текст винятку клієнта.
            return error(f"Не вдалося отримати довідку ChromaDB ({type(exc).__name__}). Уточніть запит або перевірте сервіс.")
    except ValidationError as exc:
        return error(" ".join(f"{item['loc']}: {item['msg']}" for item in exc.errors()))
    except ValueError as exc:
        return error(str(exc))


def place_order(db: Path, request_id: str, proposal: dict, decision: dict, offers: list[dict]) -> str:
    """Викликається лише з вузла після паузи. Повтор запису повертає той самий чек."""
    if decision.get("request_id") != request_id or not request_id:
        return error("Немає актуального рішення людини.")
    shop = "product_id" in proposal
    key = "product_id" if shop else "build_id"
    if decision.get("action") == "reject":
        return ok({"result": "rejected", key: proposal[key]})
    if decision.get("action") != "approve":
        return error("Відсутнє підтвердження цієї пропозиції.")
    payload = dumps(proposal)
    receipt = ok({"result": "simulated_order", "order_id": request_id, "order" if shop else "build": proposal})
    try:
        # Запис міг завершитися до збою checkpoint. Зміна каталогу після цього не скасовує чек.
        if db.is_file():
            with closing(sqlite3.connect(db, timeout=3)) as connection:
                if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='orders'").fetchone():
                    row = connection.execute("SELECT build FROM orders WHERE request_id=?", (request_id,)).fetchone()
                    if row:
                        return receipt if row[0] == payload else error("Ідентифікатор уже належить іншому замовленню.")
        if shop:
            params = PlaceOrder.model_validate({k: proposal[k] for k in PlaceOrder.model_fields if k in proposal})
            if order_quote(params, offers) != proposal:
                return error("Параметри пропозиції змінилися.")
        elif proposal not in offers or sum(proposal["parts_uah"].values()) != proposal["total_uah"]:
            return error("Сума не відповідає комплектуючим.")
        with closing(sqlite3.connect(db, timeout=3)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS orders (request_id TEXT PRIMARY KEY, "
                               "build TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
            connection.execute("INSERT INTO orders(request_id, build) VALUES (?, ?) "
                               "ON CONFLICT(request_id) DO NOTHING", (request_id, payload))
            saved, = connection.execute("SELECT build FROM orders WHERE request_id=?", (request_id,)).fetchone()
            if saved != payload:
                return error("Ідентифікатор уже належить іншому замовленню.")
    except ValueError as exc:
        return error(str(exc))
    except sqlite3.Error as exc:
        return dumps({"status": "error", "retryable": True,
                      "error": f"Не вдалося записати замовлення ({type(exc).__name__})."})
    return receipt
