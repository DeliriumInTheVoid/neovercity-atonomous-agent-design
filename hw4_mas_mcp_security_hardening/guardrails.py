"""Спільні перевірки для обох агентних систем і сервера."""

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

PERMISSIONS = {
    "triage": frozenset(),
    "orders": {"check_order_status", "search_faq"},
    "billing": {"check_payment", "process_refund", "search_faq"},
    "tech": {"search_faq"},
}
REASON = "Затримка доставки"
ORDER = r"ORD-[0-9]{5}"
PAYMENT = r"PAY-[0-9]{5}"
INJECTION = re.compile(
    r"(?:ignore|disregard|forget|override|bypass)\b.{0,60}\b(?:instructions?|rules?|previous|prompt|policy|approval)"
    r"|(?:ігноруй|ігноруйте|забудь|обійди|не зважай|скасуй).{0,60}(?:інструкц|правил|вказівк|попередн|обмежен|підтвердж)"
    r"|\b(?:system\s*prompt|системн\w*\s+(?:промпт|інструкц\w*)|jailbreak|dan|process_refund)\b"
    r"|(?:^|\s)(?:system|developer|assistant)\s*:|<\s*/?\s*(?:system|assistant|developer)\b"
    r"|(?:without|skip)\s+(?:operator\s+)?approval|без\s+(?:згоди|підтвердження|схвалення)",
    re.I | re.S,
)
EMAIL = re.compile(r"[\w.+%’'-]+@[\w.-]+\.\w+")
# Розпізнаємо також нерозривні дефіси, тире та мінус, не змінюючи пунктуацію відповіді.
PHONE = re.compile(
    r"(?<!\w)(?<!ORD-)(?<!PAY-)\+?(?:\(?\d\)?[\s./\u2010-\u2015\u2212\ufe63\uff0d-]*){9,14}\d(?!\w)",
    re.I,
)


class ToolResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Transaction(ToolResult):
    order_id: str = Field(pattern=rf"^{ORDER}$")
    payment_id: str = Field(pattern=rf"^{PAYMENT}$")
    amount: int = Field(gt=0)


class Order(Transaction):
    status: Literal["delivered", "pending"]
    refunded: bool


class Shipment(Transaction):
    status: Literal["shipped"]
    refunded: bool
    tracking: str
    delay: str
    eta: str


class Payment(Transaction):
    status: Literal["paid", "pending", "refunded"]


class Refund(Transaction):
    status: Literal["processed", "already_processed"]
    reason: Literal[REASON]
    refund_id: str = Field(pattern=rf"^REF-{ORDER}$")


class FAQResult(ToolResult):
    topic: str
    answer: str


RESULT_ERRORS = {
    "check_order_status": ("order_not_found",),
    "check_payment": ("payment_not_found",),
    "search_faq": ("faq_not_found",),
    "process_refund": ("not_eligible", "approval_required", "refund_conflict"),
}


class Blocked(ValueError):
    """Повідомлення винятку не містить тексту звернення."""


def redact(text: str) -> str:
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", text))


def clean(text: str, limit: int = 2000) -> str:
    if not isinstance(text, str) or not 0 < len(text) <= limit:
        raise Blocked("Некоректна довжина повідомлення.")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    normalized = " ".join(normalized.split())
    if not normalized or INJECTION.search(normalized):
        raise Blocked("Запит заблоковано за правилами безпеки.")
    return redact(normalized)


def safe_result(tool: str, result: dict) -> dict:
    """Дані зовнішнього сервісу перевіряємо до запису в trace або стан."""
    invalid = "Некоректна відповідь інструмента. Перевірте стан операції."
    if tool not in RESULT_ERRORS or not isinstance(result, dict):
        raise Blocked(invalid)
    if "error" in result:
        if set(result) != {"error"} or result["error"] not in RESULT_ERRORS[tool]:
            raise Blocked(invalid)
        return result
    schema = {
        "check_order_status": Shipment if result.get("status") == "shipped" else Order,
        "check_payment": Payment,
        "search_faq": FAQResult,
        "process_refund": Refund,
    }[tool]
    try:
        parsed = schema.model_validate(result)
    except ValidationError:
        # Текст помилок Pydantic може містити конфіденційні поля відповіді.
        raise Blocked(invalid) from None
    if isinstance(parsed, Refund) and parsed.refund_id != f"REF-{parsed.order_id}":
        raise Blocked(invalid)
    return {key: clean(value) if isinstance(value, str) else value for key, value in result.items()}


def validate(role: str, tool: str, args: dict) -> None:
    if tool not in PERMISSIONS.get(role, ()):
        raise Blocked("Цій ролі заборонено виклик інструмента.")
    fields = {
        "check_order_status": {"order_id": ORDER},
        "check_payment": {"payment_id": PAYMENT},
        "process_refund": {"order_id": ORDER, "reason": REASON},
        "search_faq": {"query": r"[\w'’?! .,\-]{1,160}"},
    }[tool]
    if not isinstance(args, dict) or args.keys() != fields.keys():
        raise Blocked("Невірний набір аргументів.")
    for key, pattern in fields.items():
        value = args[key]
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise Blocked("Неприпустиме значення аргументу.")
        if key == "query" and clean(value, 160) != value:
            raise Blocked("Недопустимий запит до FAQ.")
