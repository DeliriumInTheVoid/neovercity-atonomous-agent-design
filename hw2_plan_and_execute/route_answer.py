"""Відповідь про маршрут із вимірів ORS і окремо підписаних джерел."""

import re


URL = re.compile(r"https?://[^\s<>()\[\]]+", re.IGNORECASE)
MEASURE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(км|хв(?:илин\w*)?|год(?:ин\w*)?|km|min)\b", re.IGNORECASE)
ROAD_CLAIM = re.compile(
    r"\b(?:[A-ZА-Я]-?\d{1,4}|перекрит\w*|ремонт\w*|дорожн\w+\s+роб\w*)\b", re.IGNORECASE,
)
ROUTE_FIELD = re.compile(
    r"^[-*•\s]*(?:відстань|тривалість|країни|перетин кордону|час у дорозі)\**\s*[:—]", re.IGNORECASE,
)


def _measures(text: str) -> set[tuple[str, float]]:
    values = set()
    for value, unit in MEASURE.findall(text.lower()):
        number = float(value.replace(",", "."))
        if unit.startswith("год"):
            number *= 60
        values.add(("km" if unit in {"км", "km"} else "min", round(number, 4)))
    return values


def _conclusions(summary: str, requested: set[tuple[str, float]], measured: set[tuple[str, float]]) -> str:
    # Посилання, твердження про дороги та атрибуцію ORS подаємо окремо за даними інструментів.
    margins = {
        (unit, round(abs(limit - actual), 4))
        for unit, limit in requested for metric, actual in measured if unit == metric
    }
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", summary)
    text = URL.sub("", text)
    conclusions = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        part = part.strip()
        if not re.search(r"\w", part) or part.endswith(":") or ROAD_CLAIM.search(part):
            continue
        values = _measures(part)
        if values - (measured | requested | margins):
            continue
        if not values.intersection(requested | margins) and (
            ROUTE_FIELD.match(part)
            or re.search(r"\b(?:ORS|openrouteservice|маршрутизатор\w*)\b", part, re.IGNORECASE)
            or {unit for unit, _ in values} == {"km", "min"}
        ):
            continue
        conclusions.append(part)
    return "\n".join(conclusions)


def route_answer(
    results: list[dict], web_sources: list[str] | None = None, *, summary: str = "", questions: list[str] | None = None,
) -> str:
    routes = []
    sections = []
    coordinate_sources = {}
    web_hits = {}
    searched_web = False
    references = {}
    measured = set()
    for observation in results:
        result = observation["result"]
        for source in result.get("sources", []):
            if "coordinates" in source:
                point = source["coordinates"]
                coordinate_sources[(point["longitude"], point["latitude"])] = source["url"]

    for observation in results:
        call, result = observation["call"], observation["result"]
        tool = call["tool"]
        if tool == "book_stay" or result["status"] == "duplicate":
            continue
        if result["status"] == "error":
            sections.append(f"{tool} — {result['message']}")
        elif tool == "plan_route":
            measured.update({("km", result["distance_km"]), ("min", result["duration_minutes"])})
            places = " → ".join(point["label"] for point in result["waypoints"])
            lines = [
                f"Маршрут {places}",
                f"OpenRouteService розрахував {result['distance_km']:g} км, орієнтовно {result['duration_minutes']:g} хв.",
            ]
            if result.get("countries"):
                countries = " → ".join(country or "невідомо" for country in result["countries"])
                lines.append(f"За локальними полігонами маршрут проходить через {countries}.")
            for crossing in result.get("border_crossings", []):
                lines.append(
                    f"Геометричний перетин {crossing['from']} → {crossing['to']} "
                    f"({crossing['latitude']}, {crossing['longitude']})."
                )
            if result.get("message"):
                lines.append(result["message"])
            for point in result["waypoints"]:
                url = coordinate_sources.get((point["longitude"], point["latitude"]))
                if url:
                    lines.append(f"Координати {point['label']} — {url}")
            routes.append("\n".join(lines))
        elif tool == "search_web":
            if result["provider"] == "SearXNG":
                searched_web = True
                for source in result["sources"]:
                    web_hits.setdefault(source["url"], source)
        elif tool == "search_knowledge":
            documents = result["documents"]
            selected = [doc for doc in documents if doc["source"] in summary]
            for doc in selected or documents[:1]:
                references[doc["source"]] = doc["title"]
    if references:
        sections.append("Довідкові джерела\n" + "\n".join(f"{title} — {url}" for url, title in references.items()))
    if searched_web:
        urls = web_hits if web_sources is None else dict.fromkeys(web_sources)
        citations = [
            f"{web_hits[url]['title']} — {url}\n{web_hits[url]['snippet']}".rstrip()
            for url in urls if url in web_hits
        ]
        if citations:
            sections.append("Витяги з вебджерел (дати подій вказані в самих джерелах)\n" + "\n".join(citations))
        else:
            sections.append("У знайдених вебматеріалах немає підтвердження запитаних відомостей.")
    conclusion = _conclusions(summary, _measures("\n".join(questions or [])), measured)
    return "\n\n".join(part for part in [conclusion, *routes, *sections] if part)
