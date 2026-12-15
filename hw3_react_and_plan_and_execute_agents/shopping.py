"""Варіант 7. Магазини, моделі й тарифи вигадані. Ціни в цілих гривнях."""

import re
from copy import deepcopy
from typing import NamedTuple

from .schemas import DiscountCalculator, PlaceOrder, PriceCompare, ProductSearch, ShippingCost, StockCheck


class Headphones(NamedTuple):
    name: str
    rating: int
    anc: bool
    codec: str
    prices: tuple[int, int, int]
    stock: tuple[int, int, int]
    wireless: bool = True


STORES = ("Audio", "Bit", "City")
PRODUCTS = {
    "HP-101": Headphones("Vira Air", 92, True, "AAC", (2590, 2450, 2650), (4, 0, 2)),
    "HP-102": Headphones("Luno Mini", 84, False, "AAC", (1990, 1890, 1950), (6, 3, 2)),
    "HP-103": Headphones("Orbi Flow", 88, True, "SBC", (2390, 2490, 2290), (2, 2, 1)),
    "HP-104": Headphones("Vira Pro", 96, True, "LDAC", (2850, 2890, 2900), (0, 0, 0)),
    "HP-105": Headphones("Orbi Max", 98, True, "LDAC", (3400, 3500, 3490), (1, 1, 0)),
    "HP-106": Headphones("Luno Wire", 76, False, "аналог", (890, 790, 870), (3, 5, 0), False),
}
RATES = {"Львів": 80, "Київ": 70, "Одеса": 95, "Дніпро": 90, "Харків": 100}
PROMOS = {"SOUND10": 10, "AUDIO5": 5}


def product_search(params: ProductSearch) -> dict:
    query = params.query.casefold()
    wireless = any(word in query for word in ("бездрот", "wireless", "bluetooth", "tws"))
    wired = not wireless and any(word in query for word in ("дротов", "wired"))
    tokens = set(re.findall(r"[\w-]+", query))
    codes = {t.upper() for t in tokens if t.startswith("hp-")}
    if codes - PRODUCTS.keys():
        return {"products": [], "max_price": params.max_price}
    models = {t for item in PRODUCTS.values() for t in item.name.lower().split()}
    named = tokens & (models | {key.lower() for key in PRODUCTS})
    if not (wireless or wired or named or "навуш" in query or "headphone" in query or "anc" in tokens):
        return {"products": [], "max_price": params.max_price}
    products = []
    for code, item in PRODUCTS.items():
        if min(item.prices) > params.max_price or (wireless and not item.wireless) or (wired and item.wireless):
            continue
        if named and not named <= {*item.name.lower().split(), code.lower()}:
            continue
        if "anc" in tokens and not item.anc:
            continue
        if (tokens & {"ldac", "aac", "sbc"}) - {item.codec.lower()}:
            continue
        products.append({"product_id": code, "name": item.name, "rating": item.rating, "anc": item.anc,
                         "codec": item.codec, "wireless": item.wireless, "from_uah": min(item.prices)})
    return {"products": products, "max_price": params.max_price}


def selected(params):
    for code in params.ids:
        if code not in PRODUCTS:
            raise ValueError(f"У каталозі немає {code}.")
        yield code, PRODUCTS[code]


def price_compare(params: PriceCompare) -> dict:
    return {"prices": {code: {s: item.prices[STORES.index(s)] for s in params.stores}
                       for code, item in selected(params)}}


def stock_check(params: StockCheck) -> dict:
    stores = STORES if params.store == "all" else [params.store]
    return {"stock": {code: {s: item.stock[STORES.index(s)] for s in stores} for code, item in selected(params)}}


def shipping_cost(params: ShippingCost) -> dict:
    if params.city not in RATES:
        raise ValueError("Немає тарифу. Доступні міста — " + ", ".join(RATES))
    return {"city": params.city, "shipping": {code: RATES[params.city] for code, _ in selected(params)}}


def discount_calculator(params: DiscountCalculator) -> dict:
    if params.promo_code not in PROMOS:
        raise ValueError("Невідомий промокод.")
    percent = PROMOS[params.promo_code]
    discount = (params.price * percent + 50) // 100
    return {"price": params.price, "percent": percent, "discount_uah": discount, "final_uah": params.price - discount}


def observe(book: dict, events: list[dict]) -> dict:
    """Накопичуємо тільки спостережені дані інструментів, зокрема між кроками плану."""
    book = deepcopy(book)
    for event in events:
        result = event["result"]
        if event["name"] == "product_search":
            book = {}
        if event["name"] == "shipping_cost" and result["status"] == "error":
            book.pop("city", None)
            book.pop("shipping", None)
        if result["status"] != "ok":
            continue
        data = result["data"]
        if event["name"] == "product_search":
            book = {**data, "prices": {}, "stock": {}, "shipping": {}}
        if not book.get("products"):
            continue
        candidates = {p["product_id"] for p in book["products"]}
        for field in ("prices", "stock"):
            for code, values in data.get(field, {}).items():
                if code in candidates:
                    book[field].setdefault(code, {}).update(values)
        shipping = {k: v for k, v in data.get("shipping", {}).items() if k in candidates}
        if shipping:
            if data["city"] != book.get("city"):
                book.update(city=data["city"], shipping={})
            book["shipping"].update(shipping)
    return book


def shortlist(book: dict) -> list[dict]:
    """Для кожної моделі перевіряємо ціну та кількість в одному й тому самому магазині."""
    offers = []
    for product in book.get("products", []):
        code = product["product_id"]
        shipping = book.get("shipping", {}).get(code)
        if shipping is None:
            continue
        available = [(price, store) for store, price in book["prices"].get(code, {}).items()
                     if book["stock"].get(code, {}).get(store, 0) > 0]
        if not available:
            continue
        price, store = min(available)
        if price + shipping <= book["max_price"]:
            offers.append({**product, "store": store, "stock": book["stock"][code][store], "city": book["city"],
                           "price": price, "shipping_uah": shipping, "total_uah": price + shipping})
    return sorted(offers, key=lambda x: (-x["rating"], x["total_uah"], x["product_id"]))[:3]


def order_quote(params: PlaceOrder, offers: list[dict]) -> dict:
    """Повторна перевірка пропозиції при створенні запиту та після рішення людини."""
    offer = next((o for o in offers if o.get("product_id") == params.product_id), None)
    if not offer:
        raise ValueError("Оберіть товар із перевіреної пропозиції останнього пошуку.")
    if params.address.partition(",")[0].casefold() != offer["city"].casefold():
        raise ValueError("Місто змінилося. Спочатку перерахуйте доставку.")
    product = PRODUCTS.get(params.product_id)
    if product is None or offer["store"] not in STORES:
        raise ValueError("Товар або магазин більше не доступний.")
    index = STORES.index(offer["store"])
    if params.quantity > min(offer["stock"], product.stock[index]):
        raise ValueError("Недостатній залишок у вибраному магазині.")
    if product.prices[index] != offer["price"] or RATES.get(offer["city"]) != offer["shipping_uah"]:
        raise ValueError("Ціна або тариф змінилися. Повторіть підбір.")
    subtotal = offer["price"] * params.quantity
    discount = 0
    if params.promo_code:
        discount = discount_calculator(DiscountCalculator(price=subtotal, promo_code=params.promo_code))["discount_uah"]
    return {**params.model_dump(), "store": offer["store"], "name": product.name, "price": offer["price"],
            "discount_uah": discount, "shipping_uah": offer["shipping_uah"],
            "total_uah": subtotal - discount + offer["shipping_uah"]}


def describe_order(proposal: dict) -> str:
    payment = "при отриманні" if proposal["payment_method"] == "cod" else "картка (імітація)"
    return (f"{proposal['product_id']} · {proposal['name']} · {proposal['store']}\n"
            f"{proposal['quantity']} × {proposal['price']} грн − {proposal['discount_uah']} грн знижки"
            f" + {proposal['shipping_uah']} грн доставки = {proposal['total_uah']} грн\n"
            f"{proposal['address']} · оплата {payment}")


def detail_answer(events: list[dict], offers: list[dict], answer: str) -> str:
    """Окремі уточнення стосуються поточних викликів, зокрема товарів поза підбором."""
    lines = []
    for event in events:
        result = event["result"]
        if result["status"] == "error":
            lines.append(result["error"])
            continue
        data = result["data"]
        for field, unit in (("prices", "грн"), ("stock", "шт.")):
            for code, stores in data.get(field, {}).items():
                details = " / ".join(f"{store} {value} {unit}" for store, value in stores.items())
                lines.append(f"{code} · {details}")
        for code, rate in data.get("shipping", {}).items():
            line = f"{code} · доставка у місто {data['city']} — {rate} грн"
            offer = next((o for o in offers if o["product_id"] == code and o["city"] == data["city"]), None)
            if offer:
                line += f" · разом із товаром у {offer['store']} — {offer['total_uah']} грн"
            lines.append(line)
        if event["name"] == "discount_calculator":
            lines.append(f"Знижка {data['percent']}% — {data['discount_uah']} грн. "
                         f"До сплати без доставки — {data['final_uah']} грн.")
    return "\n".join(lines) or answer


def shopping_answer(book: dict, offers: list[dict], events: list[dict], answer: str) -> str:
    tools = [e for e in events if "name" in e and "result" in e]
    search = next((e for e in reversed(tools) if e["name"] == "product_search"), None)
    if search is None:
        return detail_answer(tools, offers, answer)
    if search["result"]["status"] == "error":
        return "Не вдалося виконати пошук. " + search["result"]["error"]
    if not book.get("products"):
        return "За цим запитом немає товарів. Уточніть назву або верхню межу ціни."
    lines = [f"Навчальний каталог · ліміт із доставкою {book['max_price']} грн"]
    # Після пошуку альтернативи можна пояснити відмову від попередньої моделі.
    # Для розрахунку нової ціни беремо тільки свіжі дані з book.
    checked = {}
    for event in tools:
        if event["name"] == "stock_check" and event["result"]["status"] == "ok":
            for code, values in event["result"]["data"]["stock"].items():
                checked.setdefault(code, {}).update(values)
    sold_out = {code for code, values in checked.items() if len(values) == len(STORES) and not any(values.values())}
    for code in sorted(sold_out - {p["product_id"] for p in book["products"]}):
        lines.append(f"{code} {PRODUCTS[code].name} · немає в наявності у трьох магазинах")
    missing = []
    for product in book["products"]:
        code = product["product_id"]
        prices, stock = book["prices"].get(code, {}), book["stock"].get(code, {})
        stores = [f"{s} {prices.get(s, '—')} грн ({stock.get(s, '?')} шт.)" for s in STORES if s in prices or s in stock]
        line = f"{code} {product['name']} · " + (" / ".join(stores) or f"від {product['from_uah']} грн")
        if code in sold_out:
            line += " · немає в наявності" if prices else " · немає в наявності у трьох магазинах"
        elif not prices or not prices.keys() <= stock.keys() or not any(stock.values()):
            missing.append(code)
        elif any(count and store not in prices for store, count in stock.items()) or code not in book.get("shipping", {}):
            missing.append(code)
        elif min(prices[s] for s in prices if stock[s]) + book["shipping"][code] > book["max_price"]:
            line += " · перевищує бюджет із доставкою"
        lines.append(line)
    if missing:
        lines.append("Неповні дані про ціни, залишки або доставку для " + ", ".join(missing) + ".")
    if offers:
        lines.append(f"Перевірені пропозиції · {book['city']}")
        for i, row in enumerate(offers, start=1):
            lines.append(f"{i}. {row['product_id']} {row['name']} · {row['store']} · {row['rating']}/100 · "
                         f"{row['price']} + {row['shipping_uah']} = {row['total_uah']} грн")
        winner = offers[0]
        lines.append(f"Рекомендую {winner['name']} за найвищим навчальним рейтингом серед перевірених варіантів."
                     f" Залишок бюджету — {book['max_price'] - winner['total_uah']} грн.")
    else:
        lines.append("Немає підтвердженої пропозиції в межах бюджету.")
    if not book.get("city"):
        lines.append("Для доставки вкажіть місто — " + ", ".join(RATES) + ".")
    for event in tools:
        if event["name"] in ("price_compare", "stock_check", "shipping_cost") and event["result"]["status"] == "error":
            lines.append(event["result"]["error"])
        if event.get("name") == "search_knowledge" and event["result"]["status"] == "ok":
            doc = event["result"]["data"]["documents"][0]
            lines.append(f"[{doc['id']}] {doc['text']}")
    return "\n".join(lines)
