"""Локальний openrouteservice та країни вздовж геометрії маршруту."""

import csv
import json
import os
from dataclasses import dataclass
from functools import cache
import httpx
from itertools import pairwise
from math import isfinite
from typing import Iterator
from .http_transport import send_json

from shapely import STRtree, make_valid, prepare
from shapely.errors import ShapelyError
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
from shapely.geometry.base import BaseGeometry

from .constants import (
    BORDER_GEOMETRY_FILENAME,
    BORDER_IDS_FILENAME,
    BORDERS_DIR,
    INTERSECTION_TOLERANCE,
    ORS_DEFAULT_PORT,
    ORS_LOCAL_BASE_URL,
    ORS_ROUTE_ENDPOINT,
    ORS_ROUTE_NOT_FOUND_CODES,
    ORS_TIMEOUT_SECONDS,
)


Coordinates = tuple[float, float]
CountrySection = tuple[str | None, Coordinates]


class RouteNotFound(Exception):
    """ORS не знайшов шлях або не зміг прив’язати точку до дороги."""


class RoutingUnavailable(Exception):
    """Недоступний сервіс маршрутизації або дані для аналізу маршруту."""


@dataclass(frozen=True, slots=True)
class RoutedPath:
    line: LineString
    distance_km: float
    duration_seconds: float


async def request_route(waypoints: list[Coordinates]) -> RoutedPath:
    port = os.environ.get("ORS_PORT", "").strip() or ORS_DEFAULT_PORT
    base_url = os.environ.get("ORS_BASE_URL", "").strip() or ORS_LOCAL_BASE_URL.format(port=port)
    body = {
        "coordinates": waypoints,
        "instructions": False,
        "geometry_simplify": False,
        "units": "m",
        "options": {"avoid_features": ["ferries"]},
    }
    try:
        request = httpx.Request(
            "POST", f"{base_url.rstrip('/')}{ORS_ROUTE_ENDPOINT}",
            json=body,
            headers={"Content-Type": "application/json", "Accept": "application/geo+json"},
        )
        payload = await send_json(request, timeout=ORS_TIMEOUT_SECONDS)
    except httpx.HTTPStatusError as error:
        try:
            code = error.response.json()["error"]["code"]
        except (KeyError, OSError, TypeError, ValueError):
            code = None
        if code in ORS_ROUTE_NOT_FOUND_CODES:
            raise RouteNotFound("ORS не знайшов автомобільний маршрут між заданими містами.") from error
        raise RoutingUnavailable(f"ORS відхилив запит маршруту (HTTP {error.response.status_code}).") from error
    except (httpx.RequestError, OSError) as error:
        raise RoutingUnavailable("Не вдалося з’єднатися з openrouteservice. Перевірте, чи готовий контейнер ORS.") from error
    except ValueError as error:
        raise RoutingUnavailable("Некоректна адреса або відповідь openrouteservice.") from error

    try:
        feature = payload["features"][0]
        geometry = shape(feature["geometry"])
        summary = feature["properties"]["summary"]
        distance = float(summary["distance"])
        duration = float(summary["duration"])
        if not isinstance(geometry, LineString) or not geometry.is_valid or not geometry.length > 0:
            raise ValueError("Потрібна непорожня лінія маршруту.")
        if not all(isfinite(value) and value > 0 for value in (distance, duration)):
            raise ValueError("Некоректна відстань або тривалість маршруту.")
    except (AttributeError, IndexError, KeyError, OverflowError, ShapelyError, TypeError, ValueError) as error:
        raise RoutingUnavailable("ORS повернув некоректну геометрію або метрики маршруту.") from error
    return RoutedPath(geometry, distance / 1000, duration)


@cache
def country_polygons() -> dict[str, Polygon | MultiPolygon]:
    try:
        with (BORDERS_DIR / BORDER_IDS_FILENAME).open(encoding="utf-8-sig", newline="") as file:
            codes = {row["name"]: row["iso_code_cca2"] for row in csv.DictReader(file)}
        with (BORDERS_DIR / BORDER_GEOMETRY_FILENAME).open(encoding="utf-8-sig") as file:
            features = json.load(file)["features"]
        polygons = {}
        for feature in features:
            code = codes[feature["properties"]["name"]]
            polygon = shape(feature["geometry"])
            if not polygon.is_valid:
                polygon = make_valid(polygon, method="structure", keep_collapsed=False)
            if not isinstance(polygon, (Polygon, MultiPolygon)) or polygon.is_empty or code in polygons:
                raise ValueError(f"Некоректний полігон країни {code}.")
            prepare(polygon)
            polygons[code] = polygon
        if not polygons:
            raise ValueError("Файл меж не містить країн.")
    except (AttributeError, KeyError, OSError, ShapelyError, TypeError, ValueError) as error:
        raise RoutingUnavailable("Не вдалося прочитати межі країн з maps/borders.") from error
    return polygons


def _intersection_points(geometry: BaseGeometry) -> Iterator[Point]:
    if geometry.is_empty:
        return
    if isinstance(geometry, Point):
        yield geometry
    elif isinstance(geometry, LineString):
        # Ділянка вздовж межі має початок і кінець.
        yield Point(geometry.coords[0])
        yield Point(geometry.coords[-1])
    else:
        for part in geometry.geoms:
            yield from _intersection_points(part)


def country_sections(line: LineString, polygons: dict[str, Polygon | MultiPolygon]) -> list[CountrySection]:
    """Країни у порядку руху, з None на ділянках без однозначного покриття."""
    points = [
        point
        for polygon in polygons.values()
        for point in _intersection_points(line.intersection(polygon.boundary))
    ]
    cuts = [0.0, line.length]
    if points:
        segments = [LineString((a, b)) for a, b in pairwise(line.coords) if a != b]
        offsets = []
        offset = 0.0
        for segment in segments:
            offsets.append(offset)
            offset += segment.length
        index = STRtree(segments)
        for point in points:
            # Той самий перетин може зустрітися кілька разів на маршруті.
            for position in index.query(point, predicate="dwithin", distance=INTERSECTION_TOLERANCE):
                along_route = offsets[position] + segments[position].project(point)
                cuts.append(min(along_route, line.length))

    sections: list[CountrySection] = []
    for start, end in pairwise(sorted(cuts)):
        if end - start <= INTERSECTION_TOLERANCE:
            continue
        midpoint = line.interpolate((start + end) / 2)
        matches = [code for code, polygon in polygons.items() if polygon.contains(midpoint)]
        country = matches[0] if len(matches) == 1 else None
        if not sections or sections[-1][0] != country:
            point = line.interpolate(start)
            sections.append((country, (point.x, point.y)))
    return sections
