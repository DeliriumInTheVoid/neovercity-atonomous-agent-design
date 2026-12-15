"""Контракти Shopping Agent, конфігуратора ПК і планувальника."""

import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


Workload = Literal["office", "gaming", "coding", "editing", "3d", "ai"]


class FindBuilds(StrictInput):
    """Підібрати до трьох сумісних системних блоків з навчального каталогу в межах бюджету."""

    max_uah: int = Field(gt=0, description="Верхня межа в цілих гривнях включно. Не вигадуй бюджет.")
    tasks: list[Workload] = Field(min_length=1, max_length=6, description="Задачі ПК, editing означає відеомонтаж.")
    min_uah: int = Field(default=0, ge=0, description="Нижня межа включно. Для «до» залиш 0.")
    cpu: Literal["any", "AMD", "Intel"] = Field(default="any", description="Обов’язковий бренд CPU.")
    gpu: Literal["any", "AMD", "NVIDIA", "integrated"] = Field(default="any", description="Обов’язкова графіка.")
    min_ram_gb: int = Field(default=0, ge=0, description="Вимога до оперативної пам’яті, ГБ.")
    min_vram_gb: int = Field(default=0, ge=0, description="Мінімальний обсяг дискретної відеопам’яті, ГБ.")
    min_ssd_gb: int = Field(default=0, ge=0, description="Мінімальний SSD, ГБ. 1 ТБ = 1000 ГБ.")
    wifi: bool = Field(default=False, description="True, якщо Wi-Fi обов’язковий.")
    quiet: bool = Field(default=False, description="True, якщо потрібен тихий комплект корпусу й охолодження.")
    prefer: list[Literal["AMD CPU", "Intel CPU", "AMD GPU", "NVIDIA GPU", "quiet", "wifi"]] = Field(
        default_factory=list, description="М’які побажання без обов’язкової фільтрації."
    )
    unverified: list[str] = Field(default_factory=list, max_length=8, description="Вимоги поза схемою, наприклад FPS, колір чи конкретна модель GPU.")

    @field_validator("tasks", "prefer")
    @classmethod
    def unique(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("Вилучіть дублікати.")
        return values

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.min_uah > self.max_uah:
            raise ValueError("Нижня межа бюджету перевищує верхню.")
        if self.gpu == "integrated" and self.min_vram_gb:
            raise ValueError("Вбудована графіка без окремої VRAM.")
        return self


def normalize_id(value: str) -> str:
    if not re.fullmatch(r"PC-[0-9A-F]{8}", value.upper()):
        raise ValueError("Потрібен код формату PC-1234ABCD з останньої пропозиції.")
    return value.upper()


class CompareBuilds(StrictInput):
    """Порівняти ціни й компоненти двох або трьох ПК з останньої пропозиції."""

    build_ids: list[str] = Field(min_length=2, max_length=3, description="Різні коди PC-XXXXXXXX.")

    @field_validator("build_ids")
    @classmethod
    def identifiers(cls, values):
        ids = [normalize_id(value) for value in values]
        if len(set(ids)) != len(ids):
            raise ValueError("Потрібні різні збірки.")
        return ids


class SearchKnowledge(StrictInput):
    """Знайти в ChromaDB поради про навушники, ANC, кодеки, гарантію та комплектуючі ПК."""

    query: str = Field(min_length=2, max_length=240, description="Короткий запит українською, без особистих даних.")

    @field_validator("query")
    @classmethod
    def meaningful(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Вкажіть тему пошуку словами.")
        return value


class BuildOrder(StrictInput):
    """Запросити згоду на навчальне замовлення однієї раніше запропонованої збірки за вибором користувача."""

    build_id: str = Field(description="Точний код PC-XXXXXXXX, який користувач вибрав із пропозиції.")

    @field_validator("build_id")
    @classmethod
    def identifier(cls, value):
        return normalize_id(value)


class ProductSearch(StrictInput):
    """Знайти всі моделі навушників до граничної ціни, включно з резервними кандидатами."""

    query: str = Field(min_length=2, max_length=120, description="Тип або назва навушників, без міста і бюджету.")
    category: Literal["headphones", "навушники"] = Field(description="Категорія headphones.")
    max_price: int = Field(gt=0, description="Верхня межа в цілих гривнях включно.")

    @field_validator("query")
    @classmethod
    def has_text(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Потрібні назва або тип товару.")
        return value


def product_code(value: str) -> str:
    if not re.fullmatch(r"HP-\d{3}", value.upper()):
        raise ValueError("Очікується код формату HP-001.")
    return value.upper()


class ProductSelection(StrictInput):
    product_id: str | list[str] = Field(description="Один код HP-XXX або список кодів усіх кандидатів з пошуку.")

    @field_validator("product_id")
    @classmethod
    def check_ids(cls, value):
        if isinstance(value, str):
            return product_code(value)
        codes = [product_code(item) for item in value]
        if not 1 <= len(codes) <= 10 or len(set(codes)) != len(codes):
            raise ValueError("Вкажіть від 1 до 10 різних товарів.")
        return codes

    @property
    def ids(self) -> list[str]:
        return [self.product_id] if isinstance(self.product_id, str) else self.product_id


Store = Literal["Audio", "Bit", "City"]


class PriceCompare(ProductSelection):
    """Порівняти ціни в кількох магазинах. Наявність перевіряється окремо."""

    stores: list[Store] = Field(min_length=1, max_length=3, description="Магазини Audio, Bit, City.")

    @field_validator("stores")
    @classmethod
    def distinct(cls, stores):
        if len(stores) != len(set(stores)):
            raise ValueError("Магазини не мають повторюватись.")
        return stores


class StockCheck(ProductSelection):
    """Перевірити залишок у конкретному магазині або у всіх одразу."""

    store: Literal["Audio", "Bit", "City", "all"] = Field(description="Для всіх магазинів передай all.")

    @field_validator("store", mode="before")
    @classmethod
    def store_name(cls, value):
        return "all" if value == "усі" else value


class ShippingCost(ProductSelection):
    """Вартість однієї посилки до міста незалежно від магазину."""

    city: str = Field(min_length=2, max_length=45, description="Місто доставки українською у називному відмінку.")

    @field_validator("city")
    @classmethod
    def city_name(cls, value):
        if not re.fullmatch(r"[А-Яа-яІіЇїЄєҐґ'’ -]+", value) or not value[0].isalpha():
            raise ValueError("Вкажіть назву міста без адреси.")
        return value.title()


class DiscountCalculator(StrictInput):
    """Розрахувати знижку за промокодом на суму товарів без доставки."""

    price: int = Field(gt=0, description="Ціна в цілих гривнях до знижки.")
    promo_code: str = Field(min_length=3, max_length=20, description="Код покупця, наприклад SOUND10.")

    @field_validator("promo_code")
    @classmethod
    def code(cls, value):
        if not re.fullmatch("[A-Z0-9]+", value.upper()):
            raise ValueError("Промокод має містити латинські літери або цифри.")
        return value.upper()


class PlaceOrder(StrictInput):
    """Підготувати навчальне замовлення з останніх перевірених пропозицій. Згоду запитає граф."""

    product_id: str = Field(description="Один обраний код HP-XXX.")
    quantity: int = Field(ge=1, le=10, description="Кількість одиниць за запитом покупця.")
    address: str = Field(min_length=8, max_length=120, description="Вигадана адреса з запиту у форматі Місто, пункт видачі.")
    payment_method: Literal["cod", "card"] = Field(description="cod — при отриманні, card — симуляція картки.")
    promo_code: str = Field(default="", max_length=20, description="Лише явно наданий покупцем код, інакше порожній рядок.")

    @field_validator("product_id")
    @classmethod
    def check_id(cls, value):
        return product_code(value)

    @field_validator("address")
    @classmethod
    def destination(cls, value):
        city, _, point = value.partition(",")
        if not city.isalpha() or len(point.strip()) < 3 or not value.isprintable():
            raise ValueError("Вкажіть місто й умовний пункт видачі через кому.")
        return value


class Plan(StrictInput):
    """Послідовність конкретних доручень для ReAct."""

    steps: list[str] = Field(min_length=1, max_length=6, description="Кроки в порядку виконання.")

    @field_validator("steps")
    @classmethod
    def concrete(cls, values):
        if not all(values):
            raise ValueError("Кожен крок має містити завдання.")
        return values


class ReplanDecision(StrictInput):
    """Оцінка виконаного кроку й рішення про решту плану."""

    action: Literal["continue", "replan", "finish"]
    updated_steps: list[str] = Field(default_factory=list, description="Лише для replan. Нова решта плану.")
    answer: str = Field(default="", description="Лише для finish. Підсумок або уточнення українською.")

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.action == "replan":
            Plan(steps=self.updated_steps)
        elif self.updated_steps:
            raise ValueError("Змінити кроки можна лише в replan.")
        if (self.action == "finish") != bool(self.answer):
            raise ValueError("Підсумок потрібен лише для finish.")
        return self
