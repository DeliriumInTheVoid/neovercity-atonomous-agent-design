"""Чотири інструменти для незалежного агента ДЗ 2."""

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from functools import partial
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from langchain_core.tools import StructuredTool
from shapely.errors import ShapelyError

from .knowledge import KnowledgeBase
from .routing import RouteNotFound, RoutingUnavailable, country_polygons, country_sections, request_route
from .schemas import BookingInput, KnowledgeInput, Place, RouteInput, WebInput


def plan_route(origin: Place, destination: Place, via: list[Place] | None = None) -> dict:
    """Обчислити автомобільний маршрут за підтвердженими координатами."""
    waypoints = [Place.model_validate(point) for point in (origin, *(via or []), destination)]
    try:
        route = request_route([(point.longitude, point.latitude) for point in waypoints])
    except (RoutingUnavailable, RouteNotFound) as error:
        return {"status": "error", "message": str(error)}

    result = {
        "status": "ok",
        "waypoints": [point.model_dump(mode="json") for point in waypoints],
        "distance_km": round(route.distance_km, 2),
        "duration_minutes": round(route.duration_seconds / 60, 1),
        "source": "openrouteservice",
    }
    try:
        sections = country_sections(route.line, country_polygons())
    except (RoutingUnavailable, ShapelyError):
        return {**result, "status": "partial", "message": "Геометрія меж недоступна для визначення країн."}
    result["countries"] = [country for country, _ in sections]
    result["border_crossings"] = [
        {"from": previous, "to": country, "longitude": round(x, 6), "latitude": round(y, 6)}
        for (previous, _), (country, (x, y)) in zip(sections, sections[1:])
        if previous is not None and country is not None
    ]
    if not sections or any(country is None for country, _ in sections):
        result.update(status="partial", message="Частина маршруту лежить поза набором полігонів або на спільній межі.")
    return result


def _wikipedia_coordinates(query: str, language: str) -> list[dict]:
    code = "en" if language == "auto" else language.split("-")[0]
    response = httpx.get(
        f"https://{code}.wikipedia.org/w/api.php",
        params={
            "action": "query", "generator": "search", "gsrsearch": query, "gsrnamespace": 0,
            "gsrlimit": 5, "prop": "coordinates|info", "coprimary": "primary", "inprop": "url",
            "format": "json", "formatversion": 2,
        },
        headers={"User-Agent": os.getenv("WIKIPEDIA_USER_AGENT") or "HW2RoadTrip/0.1 (educational coursework)"},
        timeout=15,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])
    hits = []
    for page in sorted(pages, key=lambda item: item.get("index", 0)):
        coordinates = page.get("coordinates")
        if coordinates and coordinates[0].get("globe", "earth") == "earth":
            point = Place(label=page["title"], longitude=coordinates[0]["lon"], latitude=coordinates[0]["lat"])
            hits.append({"url": page["fullurl"], "coordinates": point.model_dump()})
    return hits[:3]


def search_web(query: str, language: str = "auto", mode: str = "web") -> dict:
    """Пошук актуальних джерел або координат населеного пункту."""
    provider = "Wikipedia" if mode == "coordinates" else "SearXNG"
    try:
        if mode == "coordinates":
            hits = _wikipedia_coordinates(query, language)
        else:
            port = os.getenv("HW2_SEARXNG_PORT") or "8086"
            url = os.getenv("HW2_SEARXNG_URL") or f"http://127.0.0.1:{port}"
            response = httpx.get(
                f"{url.rstrip('/')}/search",
                params={"q": query, "format": "json", "language": language},
                timeout=20,
            )
            response.raise_for_status()
            by_url = {}
            for hit in response.json()["results"]:
                link = hit.get("url", "")
                parsed = urlsplit(link)
                if parsed.scheme in ("http", "https") and parsed.netloc:
                    snippet = unescape(re.sub(r"<[^>]+>", "", hit.get("content") or ""))
                    by_url.setdefault(link, {"url": link, "title": str(hit.get("title") or "")[:200], "snippet": snippet[:900]})
                if len(by_url) == 3:
                    break
            hits = list(by_url.values())
    except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError) as error:
        return {"status": "error", "provider": provider, "message": f"Пошук недоступний ({type(error).__name__})."}
    return {"status": "ok" if hits else "no_results", "provider": provider, "query": query, "sources": hits}


def book_stay(path: Path, operation_id: str, hotel: str, check_in: date, nights: int, total_eur: float) -> dict:
    """Записати навчальне бронювання в локальний журнал SQLite після підтвердження."""
    path.parent.mkdir(parents=True, exist_ok=True)
    details = BookingInput(hotel=hotel, check_in=check_in, nights=nights, total_eur=total_eur)
    payload = details.model_dump_json()
    with closing(sqlite3.connect(path, autocommit=False)) as database, database:
        database.execute(
            "CREATE TABLE IF NOT EXISTS bookings (id TEXT PRIMARY KEY, details TEXT NOT NULL, recorded_at TEXT NOT NULL)"
        )
        database.execute(
            "INSERT INTO bookings VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
            (operation_id, payload, datetime.now(timezone.utc).isoformat()),
        )
        stored, = database.execute("SELECT details FROM bookings WHERE id = ?", (operation_id,)).fetchone()
    if stored != payload:
        return {"status": "error", "message": "Цей крок вже записано з іншими параметрами."}
    return {"status": "simulated_booking", "booking_id": operation_id, "details": json.loads(stored)}


def read_only_tools(knowledge: KnowledgeBase) -> dict[str, StructuredTool]:
    return {
        tool.name: tool
        for tool in (
            StructuredTool.from_function(knowledge.search_knowledge, args_schema=KnowledgeInput),
            StructuredTool.from_function(search_web, args_schema=WebInput),
            StructuredTool.from_function(plan_route, args_schema=RouteInput),
        )
    }


def booking_tool(path: Path, operation_id: str) -> StructuredTool:
    return StructuredTool.from_function(
        partial(book_stay, path, operation_id),
        name="book_stay",
        description=book_stay.__doc__,
        args_schema=BookingInput,
    )
