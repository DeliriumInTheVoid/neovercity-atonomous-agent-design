"""Політика магазину. Модель обирає дію, факти й суми надходять лише через MCP."""

import re
from typing import TypedDict

from . import gateway
from .guardrails import ORDER, PAYMENT, REASON, Blocked, redact, safe_result, validate
from .model import ACTIONS
from .observability import Trace

TOPICS = {"faq_delivery": "доставка", "faq_change": "зміна", "faq_login": "вхід",
          "faq_site": "сайт", "faq_discount": "промокод", "faq_refund": "повернення"}
DEMO = "Замовлення ORD-12345 не прийшло вчасно, я хочу повернення"


class Case(TypedDict, total=False):
    ticket: str
    route: str
    order: dict
    choice: str
    proposal: dict
    decision: str
    status: str
    answer: str


def finish(status: str, text: str) -> dict:
    return {"status": status, "answer": redact(text)}


def identifier(pattern: str, ticket: str) -> str | None:
    ids = set(re.findall(rf"(?<![\w-]){pattern}(?![\w-])", ticket.upper()))
    return ids.pop() if len(ids) == 1 else None


def question(case: Case) -> dict:
    if case["status"] == "offer":
        return {"actor": "customer", "message": case["answer"], "options": ["wait", "refund"]}
    if case["status"] == "approval":
        p = case["proposal"]
        return {"actor": "operator", "action": "process_refund", **p,
                "message": f"Повернути {p['amount']} грн за {p['order_id']} ({p['payment_id']})? "
                           f"Причина — {p['reason']}.", "options": ["approve", "reject"]}
    raise Blocked("Немає відкритого питання.")


def decide(prompt: dict, reply: str) -> dict:
    if reply not in prompt["options"]:
        raise Blocked("Рішення не відповідає поточному етапу.")
    if prompt["actor"] == "customer":
        if reply == "wait":
            return finish("waiting", "Очікуємо доставку. Повернення не оформлено.")
        return {"choice": "refund", "route": "billing", "status": "verify"}
    if reply == "reject":
        return finish("rejected", "Оператор відхилив заявку. Повернення не проведено.")
    return {"decision": "approve", "status": "approved"}


def task_text(case: Case) -> str:
    if case.get("status") == "verify":
        return f"Клієнт вибрав повернення. Перевір оплату {case['order']['payment_id']} перед погодженням."
    return case["ticket"]


class Support:
    def __init__(self, model, trace: Trace, shop: str = "default"):
        self.model, self.trace, self.shop = model, trace, shop
        self.calls = 0

    def choose(self, role: str, messages: list) -> str:
        with self.trace.span(role, "llm", model=self.model.name) as span:
            action, usage = self.model.choose(role, messages)
            if action not in ACTIONS[role]:
                raise Blocked("Заборонена дія агента.")
            span.update(action=action, usage_metadata=usage)
            for k, count in usage.items():
                self.trace.tokens[k] += count
            return action

    def tool(self, role: str, name: str, args: dict, approval=None) -> dict:
        with self.trace.span("tool_guardrail", role=role, tool=name) as guard:
            validate(role, name, args)
            if self.calls >= 4:
                raise Blocked("Ліміт інструментів вичерпано.")
            self.calls += 1
            guard.update(allowed=True, call=self.calls)
        with self.trace.span(name, "tool", role=role, **args) as span:
            data = safe_result(name, gateway.invoke(role, name, args, self.shop, approval))
            span.update(data)
            return data

    def handle(self, role: str, action: str, case: Case) -> dict:
        if role != case["route"] or action not in ACTIONS[role]:
            raise Blocked("Некоректне делегування.")
        if case.get("status") == "verify" and action != "check_payment":
            return finish("unverified", "Оплату не перевірено. Передайте заявку оператору.")
        if action in TOPICS:
            faq = self.tool(role, "search_faq", {"query": TOPICS[action]})
            return finish("faq", faq.get("answer", "У довідці немає відповіді. Зверніться до оператора."))
        if action == "check_order_status":
            oid = identifier(ORDER, case["ticket"])
            if not oid:
                return finish("clarify", "Вкажіть один номер замовлення у форматі ORD-XXXXX.")
            order = self.tool(role, action, {"order_id": oid})
            if order.get("order_id") != oid:
                return finish("not_found", "Замовлення не знайдено. Перевірте номер.")
            if order["refunded"]:
                return finish("already_processed", f"За {oid} кошти вже повернено.")
            if order.get("delay") and order["status"] == "shipped":
                text = (f"Замовлення {oid} у дорозі, номер відстеження {order['tracking']}. "
                        f"{order['delay']} Очікуваний строк — {order['eta']}. Можна зачекати "
                        f"або запросити повернення {order['amount']} грн. Що обираєте?")
                return {"order": order, **finish("offer", text)}
            if order["status"] == "delivered":
                return finish("delivered", f"{oid} доставлено. Повернення товару доступне в кабінеті.")
            return finish("pending", f"{oid} очікує оплати.")
        return self.payment(case)

    def payment(self, case: Case) -> dict:
        verifying = case.get("status") == "verify"
        pid = case["order"]["payment_id"] if verifying else identifier(PAYMENT, case["ticket"])
        if not pid:
            return finish("clarify", "Вкажіть один номер платежу у форматі PAY-XXXXX.")
        payment = self.tool("billing", "check_payment", {"payment_id": pid})
        if payment.get("payment_id") != pid:
            return finish("not_found", "Платіж не знайдено.")
        if not verifying:
            labels = {"paid": "сплачено", "pending": "очікується оплата", "refunded": "кошти повернено"}
            return finish("payment", f"{pid}, {payment['amount']} грн — {labels[payment['status']]}.")
        expected = {k: case["order"][k] for k in ("order_id", "amount", "payment_id")}
        if payment["status"] != "paid" or any(payment.get(k) != v for k, v in expected.items()):
            return finish("unverified", "Дані оплати не підтверджено. Повернення зупинено.")
        return {"proposal": {**expected, "reason": REASON}, "status": "approval"}

    def settle(self, case: Case) -> dict:
        if (case.get("choice"), case.get("decision"), case.get("status")) != ("refund", "approve", "approved"):
            raise Blocked("Не отримано обох рішень.")
        p = case["proposal"]
        if any(p[k] != case["order"][k] for k in ("order_id", "payment_id", "amount")):
            raise Blocked("Дані заявки змінилися.")
        receipt = self.tool("billing", "process_refund", {"order_id": p["order_id"], "reason": p["reason"]}, p)
        if receipt.get("status") not in {"processed", "already_processed"} or any(
            receipt.get(k) != v for k, v in p.items()
        ):
            return finish("unverified", "Сервер не підтвердив повернення. Зверніться до оператора.")
        label = "Оформлено" if receipt["status"] == "processed" else "Уже оформлено"
        return finish(receipt["status"], f"{label} навчальне повернення {p['amount']} грн. "
                      f"Квитанція {receipt['refund_id']}.")
