"""Звірка запропонованого замовлення з явними полями поточного повідомлення."""

import re

from .schemas import BuildOrder, PlaceOrder
from .shopping import PROMOS


def validate_order_request(query: str, params: BuildOrder | PlaceOrder) -> None:
    text = query.casefold()
    intent = r"\b(?:замов|замовте|замовляю|хочу замовити|оформ(?:и|іть) замовлення)\b|^\s*(?:please )?(?:order|buy)\b"
    denied = r"\bне\s+(?:хочу|треба|потрібно|замов\w*|оформ\w*)\b"
    if not re.search(intent, text) or re.search(denied, text):
        raise ValueError("Потрібне пряме прохання «Замов» і код товару.")
    code = params.build_id if isinstance(params, BuildOrder) else params.product_id
    codes = set(re.findall(r"\b(?:hp-\d+|pc-[a-z0-9]+)\b", text))
    if codes != {code.casefold()}:
        raise ValueError("Вкажіть один код із пропозиції. Він має збігатися із замовленням.")
    if isinstance(params, BuildOrder):
        return

    # Номер відділення та цифри коду товару не є кількістю.
    address = re.escape(params.address.casefold())
    quoted = re.findall(r'[«“"]([^»”"]+,[^»”"]+)[»”"]', text)
    if quoted and quoted != [params.address.casefold()]:
        raise ValueError("Адреса має збігатися з усім текстом у лапках.")
    text, count = re.subn(rf"(?<!\w){address}(?=\s*(?:$|[,;.»”\"\n]|оплат))", " ", text)
    if count != 1:
        raise ValueError("Вкажіть точну адресу з містом через кому в поточному запиті.")
    amounts = re.findall(r"\b(?:кількість|кількістю|к-сть|qty)\s*[:=]?\s*(\d+)\b(?![.,]\d)", text)
    amounts += re.findall(r"(?<![\w-])(?<!\d[.,])(\d+)\s*(?:шт\w*|пар[аиу]?|одиниц\w*|pcs)\b", text)
    if set(amounts) != {str(params.quantity)}:
        raise ValueError("Уточніть кількість у запиті, наприклад «1 шт.» або «кількість 2».")

    methods = {"cod": r"\b(?:cod|при отриманні|післяплат\w*|накладен\w* платеж\w*)\b",
               "card": r"\b(?:card|картк\w*|картою)\b"}
    if {key for key, pattern in methods.items() if re.search(pattern, text)} != {params.payment_method}:
        raise ValueError("Уточніть один спосіб оплати в запиті (cod або card).")

    promos = {p for p in PROMOS if re.search(rf"\b{re.escape(p.casefold())}\b", text)}
    promos.update(p.upper() for p in re.findall(r"\b(?:промокод(?:ом)?|promo_code)\s*[:=]?\s*[«\"]?([a-z0-9]+)\b", text))
    if promos != ({params.promo_code.upper()} if params.promo_code else set()):
        raise ValueError("Промокод має точно відповідати запиту покупця.")
