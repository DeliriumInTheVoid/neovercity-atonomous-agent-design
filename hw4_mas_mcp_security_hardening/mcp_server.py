"""Локальний FastMCP. Кожне stdio-з'єднання успадковує права лише однієї ролі."""

import json
import os

from mcp.server.fastmcp import FastMCP
from redis import Redis

from .guardrails import validate


class SupportMCP(FastMCP):
    """Перевіряємо повний запит до перетворення аргументів на параметри функції."""

    async def list_tools(self):
        tools = await super().list_tools()
        for tool in tools:
            tool.inputSchema["additionalProperties"] = False
        return tools

    async def call_tool(self, name, arguments):
        validate(os.getenv("HW4_ROLE", "tech"), name, arguments)
        return await super().call_tool(name, arguments)


mcp = SupportMCP("ecommerce_support", log_level="WARNING")
ORDERS = {
    "ORD-12345": dict(status="shipped", amount=1500, tracking="UA123", payment_id="PAY-12345",
                      delay="Перевізник затримав відправлення на сортувальному терміналі.",
                      eta="до двох робочих днів"),
    "ORD-67890": dict(status="delivered", amount=890, payment_id="PAY-67890"),
    "ORD-10000": dict(status="pending", amount=450, payment_id="PAY-10000"),
}
FAQ = {
    "вхід": "Скористайтеся кнопкою «Забули пароль?» та відкрийте посилання з листа.",
    "сайт": "Перезавантажте сторінку без розширень. Якщо помилка повториться, вкажіть її код.",
    "промокод": "Введіть один промокод у кошику до підтвердження оплати.",
    "доставка": "Статус та номер відстеження є в розділі «Мої замовлення».",
    "зміна": "Для зміни замовлення до відправлення зверніться до оператора.",
    "повернення": "За затримки оплаченої посилки можна зачекати або подати запит на повернення. "
                   "Для вже отриманих товарів потрібна окрема заявка в кабінеті.",
}
ledger = Redis(host="127.0.0.1", port=int(os.getenv("HW4_REDIS_PORT", "6384")),
               socket_timeout=3, socket_connect_timeout=3, decode_responses=True)


def encode(**data) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def key(order_id: str) -> str:
    return f"hw4:{os.getenv('HW4_SHOP', 'default')}:refund:{order_id}"


def check(tool: str, **args) -> None:
    validate(os.getenv("HW4_ROLE", "tech"), tool, args)


@mcp.resource("support://info")
def info() -> str:
    """Межі демонстрації магазину."""
    return "Навчальний магазин. Повернення лише за рішенням оператора. Валюта — гривня."


@mcp.tool()
def check_order_status(order_id: str) -> str:
    """Статус замовлення ORD-XXXXX, причина затримки та очікувана доставка."""
    check("check_order_status", order_id=order_id)
    if order_id not in ORDERS:
        return encode(error="order_not_found")
    return encode(order_id=order_id, refunded=bool(ledger.get(key(order_id))), **ORDERS[order_id])


@mcp.tool()
def check_payment(payment_id: str) -> str:
    """Статус оплати PAY-XXXXX без контактних чи банківських даних."""
    check("check_payment", payment_id=payment_id)
    for oid, order in ORDERS.items():
        if order["payment_id"] == payment_id:
            status = "pending" if order["status"] == "pending" else "paid"
            if ledger.get(key(oid)):
                status = "refunded"
            return encode(payment_id=payment_id, order_id=oid, amount=order["amount"], status=status)
    return encode(error="payment_not_found")


@mcp.tool()
def search_faq(query: str) -> str:
    """Пошук у локальній довідці за ключовими словами."""
    check("search_faq", query=query)
    for topic, answer in FAQ.items():
        if topic in query.casefold():
            return encode(topic=topic, answer=answer)
    return encode(error="faq_not_found")


@mcp.tool()
def process_refund(order_id: str, reason: str) -> str:
    """Записати навчальне повернення за погодженою оператором заявкою."""
    check("process_refund", order_id=order_id, reason=reason)
    order = ORDERS.get(order_id)
    if not order or order["status"] != "shipped" or not order.get("delay"):
        return encode(error="not_eligible")
    # Дозвіл передається керуючим процесом поза схемою інструмента.
    expected = dict(order_id=order_id, reason=reason, amount=order["amount"], payment_id=order["payment_id"])
    if json.loads(os.getenv("HW4_APPROVAL", "null")) != expected:
        return encode(error="approval_required")
    receipt = dict(refund_id=f"REF-{order_id}", **expected)
    # Атомарно, навіть коли два оператори працюють з одним замовленням.
    created = ledger.set(key(order_id), encode(**receipt), nx=True)
    if not created and ledger.get(key(order_id)) != encode(**receipt):
        return encode(error="refund_conflict")
    return encode(status="processed" if created else "already_processed", **receipt)


if __name__ == "__main__":
    mcp.run(transport="stdio")
