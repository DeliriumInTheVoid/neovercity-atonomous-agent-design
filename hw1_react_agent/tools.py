"""Інструменти ReAct з Pydantic v2 валідацією."""

import asyncio
import re
from calendar import monthrange
from contextvars import ContextVar
from functools import wraps
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from babel import Locale
from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationInfo, field_validator, model_validator
from shapely.errors import ShapelyError
from shapely.geometry import Point

from .constants import (
    BORDER_COORDINATE_PRECISION,
    FUEL_ROUNDING_UNIT,
    MAX_CITY_NAME_LENGTH,
    MAX_FUEL_DISTANCE_KM,
    MAX_FUEL_LITERS_PER_100_KM,
    MAX_FUEL_PRICE_PER_LITER,
    MAX_LATITUDE,
    MAX_LONGITUDE,
    MAX_REFINED_QUERY_LENGTH,
    MAX_RULE_COUNTRIES,
    MAX_SEARCH_QUERY_LENGTH,
    MAX_VIA_POINTS,
    MIN_CITY_NAME_LENGTH,
    MIN_SEARCH_QUERY_LENGTH,
    NORTHERN_HEMISPHERE_SEASONS,
    SEARCH_LANGUAGE_PATTERN,
)
from .routing import RouteNotFound, RoutingUnavailable, country_polygons, country_sections, request_route
from .web_search import WikipediaLanguage, search_web


def _io_tool(schema):
    """Один опис інструмента для синхронного CLI-виклику й асинхронного графа."""
    def decorate(coroutine):
        @wraps(coroutine)
        def invoke(*args, **kwargs):
            return asyncio.run(coroutine(*args, **kwargs))

        return StructuredTool.from_function(func=invoke, coroutine=coroutine, args_schema=schema)
    return decorate


# У графі це значення надходить тільки з повідомлення водія.
driver_registration: ContextVar[str | None] = ContextVar("driver_registration")


def country_name(code: str, language: str = "uk") -> str:
    return Locale(language).territories.get(code, code)


def _country_code(value: str) -> str:
    code = value.strip().upper()
    if not re.fullmatch(r"[A-Z]{2}", code):
        raise ValueError("Потрібен дволітерний код країни (наприклад, UA або ME).")
    return code


def _country_codes(values: list[str]) -> list[str]:
    codes = [_country_code(value) for value in values]
    if len(codes) != len(set(codes)):
        raise ValueError("Кожна країна має з’являтися у списку один раз.")
    return codes


class ToolInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class RouteCoordinates(ToolInput):
    latitude: float = Field(ge=-MAX_LATITUDE, le=MAX_LATITUDE, strict=True, description="Широта в градусах.")
    longitude: float = Field(ge=-MAX_LONGITUDE, le=MAX_LONGITUDE, strict=True, description="Довгота в градусах.")
    source_url: HttpUrl | None = Field(default=None, description="Посилання на сторінку з координатами, якщо вона є.")
    country_code: str | None = Field(default=None, description="Код країни точки, якщо його вказав водій.")

    @field_validator("country_code")
    @classmethod
    def valid_country_code(cls, value: str | None) -> str | None:
        return _country_code(value) if value is not None else None


class TransitPoint(ToolInput):
    city: str = Field(
        min_length=MIN_CITY_NAME_LENGTH, max_length=MAX_CITY_NAME_LENGTH,
        description="Назва проміжного міста або точки.",
    )
    coordinates: RouteCoordinates = Field(description="Координати проміжної точки та джерело.")


class RouteInput(ToolInput):
    origin: str = Field(description="Місто виїзду, наприклад Дніпро.")
    destination: str = Field(description="Місто призначення, наприклад Будва.")
    origin_coordinates: RouteCoordinates = Field(description="Точка виїзду від водія або з результату web_search.")
    destination_coordinates: RouteCoordinates = Field(description="Точка призначення від водія або з web_search.")
    via_country: str | None = Field(
        default=None,
        description="Якщо водій назвав обов’язкову країну маршруту, передайте її код, наприклад RO або HU.",
    )
    via_points: list[TransitPoint] = Field(
        default_factory=list, max_length=MAX_VIA_POINTS,
        description="Проміжні точки в порядку руху з відомими координатами.",
    )

    @field_validator("origin", "destination")
    @classmethod
    def valid_city_name(cls, value: str) -> str:
        if len(value) > MAX_CITY_NAME_LENGTH or sum(char.isalpha() for char in value) < MIN_CITY_NAME_LENGTH:
            raise ValueError(f"Вкажіть назву міста від {MIN_CITY_NAME_LENGTH} літер і до {MAX_CITY_NAME_LENGTH} символів.")
        return value

    @field_validator("via_country")
    @classmethod
    def valid_transit(cls, value: str | None) -> str | None:
        return _country_code(value) if value is not None else None


class DrivingRulesInput(ToolInput):
    country_codes: list[str] = Field(
        min_length=1, max_length=MAX_RULE_COUNTRIES,
        description="Коди всіх потрібних країн у порядку руху, наприклад [UA, RO, RS, ME].",
    )
    include_trip_requirements: bool = Field(
        default=False,
        description="Для міжнародної поїздки окремо знайти джерела щодо документів і страхування.",
    )
    vehicle_registration: str | None = Field(
        default=None, description="Дволітерний код країни реєстрації авто, якщо його повідомив водій.",
    )
    refined_query: str | None = Field(
        default=None, min_length=MIN_SEARCH_QUERY_LENGTH, max_length=MAX_REFINED_QUERY_LENGTH,
        description="Точний запит однією мовою про одне правило для однієї країни.",
    )

    @field_validator("country_codes")
    @classmethod
    def valid_country_codes(cls, values: list[str]) -> list[str]:
        return _country_codes(values)

    @field_validator("include_trip_requirements")
    @classmethod
    def valid_trip_request(cls, value: bool, info: ValidationInfo) -> bool:
        if value and "country_codes" in info.data and len(info.data["country_codes"]) < 2:
            raise ValueError("Для міжнародної поїздки потрібні щонайменше дві країни.")
        return value

    @field_validator("vehicle_registration")
    @classmethod
    def valid_registration(cls, value: str | None) -> str | None:
        return _country_code(value) if value is not None else None

    @field_validator("refined_query")
    @classmethod
    def valid_refinement(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and "country_codes" in info.data and len(info.data["country_codes"]) != 1:
            raise ValueError("Точний пошуковий запит застосовується до однієї країни.")
        return value


class FuelBudgetInput(ToolInput):
    distance_km: float = Field(
        gt=0, le=MAX_FUEL_DISTANCE_KM, strict=True,
        description="Відстань у кілометрах із даних водія або його навігатора.",
    )
    liters_per_100_km: float = Field(
        gt=0, le=MAX_FUEL_LITERS_PER_100_KM, strict=True,
        description="Витрата автомобіля в літрах на 100 км, яку назвав водій.",
    )
    price_per_liter: float = Field(
        gt=0, le=MAX_FUEL_PRICE_PER_LITER, strict=True,
        description="Ціна одного літра пального, яку задав водій.",
    )
    currency: str = Field(description="Валюта ціни, наприклад EUR, UAH, RON, HUF або RSD.")

    @field_validator("currency")
    @classmethod
    def valid_currency(cls, value: str) -> str:
        value = value.upper()
        if value not in Locale("en").currencies:
            raise ValueError("Укажіть код валюти, наприклад EUR.")
        return value


@_io_tool(RouteInput)
async def plan_route(
    origin: str,
    destination: str,
    origin_coordinates: RouteCoordinates,
    destination_coordinates: RouteCoordinates,
    via_country: str | None = None,
    via_points: list[TransitPoint] | None = None,
) -> dict:
    """Побудуй автомобільний маршрут у локальному openrouteservice.

    Повертає відстань, час, країни в порядку проїзду та координати перетинів меж.
    У country_sequence значення null позначає ділянку без однозначних даних про країну.
    Передай координати водія або координати й посилання з web_search.
    Якщо ORS оминув обов’язкову країну, додай проміжну точку в цій країні.
    Для пам’яток ПДР і документів передай country_codes в get_driving_rules.
    """
    stops = [
        (origin, origin_coordinates),
        *((point.city, point.coordinates) for point in via_points or []),
        (destination, destination_coordinates),
    ]

    try:
        polygons = country_polygons()
        if via_country is not None and via_country not in polygons:
            return {
                "status": "unsupported_route",
                "message": f"У поточних даних меж відсутня країна {country_name(via_country)}.",
            }

        waypoints = []
        for name, coordinates in stops:
            point = (coordinates.longitude, coordinates.latitude)
            location = Point(point)
            matches = [code for code, polygon in polygons.items() if polygon.covers(location)]
            if len(matches) != 1 or (coordinates.country_code and coordinates.country_code != matches[0]):
                return {
                    "status": "unsupported_route",
                    "message": f"Точка для «{name}» не відповідає країні міста або покриттю карти.",
                }
            waypoints.append({
                "city": name,
                "country_code": matches[0],
                "coordinates": point,
                "source_url": str(coordinates.source_url) if coordinates.source_url else None,
            })
        if waypoints[0]["coordinates"] == waypoints[-1]["coordinates"]:
            return {"status": "unsupported_route", "message": "Укажіть різні точки виїзду й призначення."}

        route = await request_route([waypoint["coordinates"] for waypoint in waypoints])
        sections = country_sections(route.line, polygons)
    except RouteNotFound as error:
        return {"status": "unsupported_route", "message": str(error)}
    except RoutingUnavailable as error:
        return {"status": "error", "message": str(error)}
    except ShapelyError:
        return {"status": "error", "message": "Не вдалося зіставити геометрію маршруту з межами країн."}

    sequence = [code for code, _ in sections]
    codes = list(dict.fromkeys(code for code in sequence if code is not None))
    if via_country is not None and via_country not in codes:
        return {
            "status": "needs_transit_point",
            "via_country": via_country,
            "message": f"Маршрут оминув країну {country_name(via_country)}. Додайте проміжну точку в цій країні.",
        }

    crossings = [
        {
            "from_country": before,
            "to_country": after,
            "coordinates": [round(value, BORDER_COORDINATE_PRECISION) for value in coordinates],
            "from_checkpoint": None,
            "to_checkpoint": None,
            "sources": [],
        }
        for (before, _), (after, coordinates) in zip(sections, sections[1:])
        if before is not None and after is not None
    ]
    return {
        "status": "ok",
        "corridor_id": "ors",
        "origin": origin,
        "destination": destination,
        "waypoints": waypoints,
        "distance_km": route.distance_km,
        "duration_seconds": route.duration_seconds,
        "country_codes": codes,
        "country_sequence": sequence,
        "countries": [country_name(code) for code in codes],
        "border_crossings": crossings,
        "navigation_note": (
            "Час у дорозі розрахував ORS. За координатами перетинів меж перевірте "
            "в навігаторі назви та актуальний режим роботи пунктів пропуску."
        ),
    }


@_io_tool(DrivingRulesInput)
async def get_driving_rules(
    country_codes: list[str],
    include_trip_requirements: bool = False,
    vehicle_registration: str | None = None,
    refined_query: str | None = None,
) -> dict:
    """Знайди джерела про ПДР легкового авто в зазначених країнах.

    Передай усі country_codes з plan_route. Для документів міжнародної поїздки
    додай include_trip_requirements та відому країну реєстрації. Використовуй
    лише правила, для яких знайдений уривок і посилання. Перевір evidence.status
    для кожної країни окремо, зокрема при загальному статусі incomplete.
    Якщо загальна видача не містить конкретного правила, повтори пошук для
    однієї країни з refined_query про одне питання, бажано місцевою мовою.
    """
    vehicle_registration = driver_registration.get(vehicle_registration)
    names = [country_name(code, "en") for code in country_codes]
    queries = [refined_query] if refined_query is not None else [
        f"{name} official road rules for passenger cars speed limits daytime lights winter tyres motorway tolls"
        for name in names
    ]
    if include_trip_requirements:
        registration = f" {country_name(vehicle_registration, 'en')} registered car" if vehicle_registration else ""
        queries.append(f"{' '.join(names)} official cross-border car travel documents motor insurance{registration}")
    semaphore = asyncio.Semaphore(3)

    async def search(query: str) -> dict:
        async with semaphore:
            return await search_web(query)

    async with asyncio.TaskGroup() as group:
        pending = [group.create_task(search(query)) for query in queries]
    searches = [task.result() for task in pending]
    statuses = {result["status"] for result in searches}
    if "ok" in statuses:
        status = "ok" if statuses == {"ok"} else "incomplete"
    else:
        status = "error" if "error" in statuses else "no_results"
    return {
        "status": status,
        "rules": [
            {"country_code": code, "country": country_name(code), "evidence": result}
            for code, result in zip(country_codes, searches)
        ],
        "trip_requirements": {
            "country_codes": country_codes,
            "vehicle_registration": vehicle_registration,
            "evidence": searches[-1],
        } if include_trip_requirements else None,
    }


@tool(args_schema=FuelBudgetInput)
def estimate_fuel_budget(
    distance_km: float, liters_per_100_km: float, price_per_liter: float, currency: str,
) -> dict:
    """Оціни кількість і вартість пального за даними водія.

    Викликай, коли водій задав кілометраж, витрату, ціну за літр і валюту.
    Наприклад 400 км, 7,5 л/100 км і 2 EUR/л. Якщо даних бракує, попроси їх.
    Результат стосується пального.
    """
    liters = Decimal(str(distance_km)) * Decimal(str(liters_per_100_km)) / 100
    price = liters * Decimal(str(price_per_liter))
    return {
        "status": "ok",
        "distance_km": distance_km,
        "liters_per_100_km": liters_per_100_km,
        "price_per_liter": price_per_liter,
        "liters": float(liters.quantize(FUEL_ROUNDING_UNIT, rounding=ROUND_HALF_UP)),
        "cost": float(price.quantize(FUEL_ROUNDING_UNIT, rounding=ROUND_HALF_UP)),
        "currency": currency,
    }


DateOffsetUnit = Literal["days", "weeks", "months", "years"]


class CurrentDateInput(ToolInput):
    offset: int = Field(default=0, ge=0, strict=True, description="Кількість одиниць часу від сьогодні.")
    unit: DateOffsetUnit = Field(default="days", description="Одиниця відліку (days, weeks, months або years).")

    @field_validator("unit", mode="before")
    @classmethod
    def normalize_unit(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value


def _date_details(value: date) -> dict:
    return {
        "iso_date": value.isoformat(),
        "year": value.year,
        "month": value.month,
        "day": value.day,
        "season": NORTHERN_HEMISPHERE_SEASONS[(value.month % 12) // 3],
    }


def get_current_date(offset: int = 0, unit: DateOffsetUnit = "days") -> dict:
    """Поверни сьогоднішню локальну дату, рік, місяць, число й сезон.

    Для поїздки «через тиждень» передай offset=1, unit="weeks". Для «через місяць»
    передай offset=1, unit="months" і використай target_date. Місяці та роки
    рахуються за календарем. Якщо потрібного числа немає, береться останній день місяця.
    Для сьогодні або визначення поточного року викликай без аргументів.
    """
    today = date.today()
    target = None
    if offset:
        try:
            if unit in {"months", "years"}:
                months = 12 * offset if unit == "years" else offset
                year, month_index = divmod(today.year * 12 + today.month - 1 + months, 12)
                month = month_index + 1
                target = date(year, month, min(today.day, monthrange(year, month)[1]))
            else:
                target = today + timedelta(**{unit: offset})
        except (OverflowError, ValueError):
            return {"status": "error", "message": "Дата виходить за межі підтримуваного календаря."}
    return {
        "status": "ok",
        "current_date": _date_details(today),
        "target_date": _date_details(target) if target is not None else None,
    }


class WebSearchScope(ToolInput):
    kind: Literal["driving_rules", "trip_requirements"] = Field(
        description="Пошук правила для однієї країни або документів для міжнародного маршруту.",
    )
    country_codes: list[str] = Field(
        min_length=1, max_length=MAX_RULE_COUNTRIES,
        description="Код країни для ПДР або всі коди маршруту в порядку руху для документів.",
    )
    vehicle_registration: str | None = Field(
        default=None, description="Відомий код країни реєстрації авто для пошуку документів.",
    )

    @field_validator("country_codes")
    @classmethod
    def valid_scope_countries(cls, value: list[str], info: ValidationInfo) -> list[str]:
        codes = _country_codes(value)
        if info.data.get("kind") == "driving_rules" and len(codes) != 1:
            raise ValueError("Пошук одного правила має стосуватися однієї країни.")
        if info.data.get("kind") == "trip_requirements" and len(codes) < 2:
            raise ValueError("Для пошуку документів потрібні всі країни міжнародного маршруту.")
        return codes

    @field_validator("vehicle_registration")
    @classmethod
    def valid_scope_registration(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        if info.data.get("kind") == "driving_rules":
            raise ValueError("Код реєстрації авто стосується пошуку документів.")
        return _country_code(value)


class WebSearchInput(ToolInput):
    query: str | None = Field(default=None,
        min_length=MIN_SEARCH_QUERY_LENGTH, max_length=MAX_SEARCH_QUERY_LENGTH,
        description="Короткий запит про одне питання однією мовою, без персональних даних водія.",
    )
    wikipedia_language: WikipediaLanguage | None = Field(
        default=None,
        description="Мова статті Вікіпедії (uk, en, ru), якщо шукаєте координати міста.",
    )
    search_language: str | None = Field(
        default=None, pattern=SEARCH_LANGUAGE_PATTERN,
        description="Код мови фрази для загального пошуку SearXNG, наприклад uk, en або hu.",
    )
    research_scope: WebSearchScope | None = Field(
        default=None, description="Країна для перевірки правила або повний маршрут для перевірки документів.",
    )

    calendar: CurrentDateInput | None = Field(default=None, description="Локальний календар замість пошуку: {} для сьогодні або offset і unit для дати поїздки.")

    @model_validator(mode="after")
    def check_operation(self):
        if self.calendar is None and self.query is None:
            raise ValueError("Задайте пошукову фразу або calendar.")
        if self.calendar is not None and any((self.query, self.wikipedia_language, self.search_language, self.research_scope)):
            raise ValueError("Для календаря передавайте лише calendar.")
        return self

    @field_validator("research_scope")
    @classmethod
    def valid_research_scope(cls, value: WebSearchScope | None, info: ValidationInfo) -> WebSearchScope | None:
        if value is not None and info.data.get("wikipedia_language") is not None:
            raise ValueError("Пошук координат у Вікіпедії використовує лише wikipedia_language.")
        return value

    @field_validator("query")
    @classmethod
    def valid_query(cls, value: str | None) -> str | None:
        if value is not None and not any(char.isalnum() for char in value):
            raise ValueError("Пошуковий запит має містити слово або число.")
        return value


@_io_tool(WebSearchInput)
async def web_search(
    query: str | None = None,
    wikipedia_language: WikipediaLanguage | None = None,
    search_language: str | None = None,
    research_scope: WebSearchScope | None = None,
    calendar: CurrentDateInput | None = None,
) -> dict:
    """Знайди публічні джерела в інтернеті про поїздку власним авто.

    Використовуй, коли водій просить пошук або актуальні дані й посилання.
    Для календарної дати передай лише calendar, наприклад {"offset": 1, "unit": "weeks"}.
    Для загального пошуку сформулюй фразу однією мовою та вкажи код у search_language.
    Для правила передай research_scope з kind="driving_rules" і кодом однієї країни.
    Для документів міжнародної поїздки вкажи всі країни маршруту в query та research_scope
    з kind="trip_requirements", а також код реєстрації авто, якщо його відомо.
    Для координат передай назву міста й країну в query та вибери wikipedia_language.
    Вікіпедія повертає координати статей, які можна передати в plan_route.
    Повертає дату пошуку та до трьох джерел. Стисло підсумуй відомості зі знайдених джерел.
    """
    if calendar is not None:
        return {"kind": "calendar", **get_current_date(calendar.offset, calendar.unit)}
    if research_scope is not None and research_scope.kind == "trip_requirements":
        confirmed = driver_registration.get(research_scope.vehicle_registration)
        if research_scope.vehicle_registration not in (None, confirmed):
            return {"status": "error", "message": "Водій не підтвердив зазначену країну реєстрації.", "research_scope": research_scope.model_dump()}
        research_scope = research_scope.model_copy(update={"vehicle_registration": confirmed})
    result = await search_web(query, wikipedia_language, search_language=search_language)
    if research_scope is not None:
        return result | {"research_scope": research_scope.model_dump(mode="json")}
    return result


TOOLS = [plan_route, get_driving_rules, estimate_fuel_budget, web_search]
