"""Окремі перевірки інструментів без мережі."""

import asyncio
import json
import os
import unittest
from datetime import date
from io import StringIO
import httpx
from threading import Lock
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
from shapely.geometry import box

from . import agent, routing, studio, tools, web_search
from .agent import _assemble_response
from .tools import estimate_fuel_budget, get_driving_rules, plan_route


class PlanRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.polygons = {
            code: box(index, 0, index + 1, 1)
            for index, code in enumerate(("UA", "HU", "HR", "BA", "ME"))
        }
        borders = patch.object(tools, "country_polygons", return_value=self.polygons)
        borders.start()
        self.addCleanup(borders.stop)

    @staticmethod
    def route_args(start: float = 0.5, finish: float = 4.5, **overrides) -> dict:
        return {
            "origin": "Дніпро",
            "destination": "Будва",
            "origin_coordinates": {"latitude": 0.5, "longitude": start},
            "destination_coordinates": {"latitude": 0.5, "longitude": finish},
            **overrides,
        }

    @staticmethod
    def ors_response(coordinates: list[list[float]]) -> dict:
        return {
            "features": [{
                "geometry": {"type": "LineString", "coordinates": coordinates},
                "properties": {"summary": {"distance": 2272300, "duration": 94200}},
            }],
        }

    def test_dnipro_to_budva_has_ordered_countries_and_road_crossings(self) -> None:
        with patch.object(routing, "send_json", return_value=self.ors_response([[0.5, 0.5], [4.5, 0.5]])) as send:
            route = plan_route.invoke(self.route_args(destination=" Будва "))

        request = send.call_args.args[0]
        self.assertTrue(str(request.url).endswith("/v2/directions/driving-car/geojson"))
        payload = json.loads(request.content)
        self.assertEqual(payload["coordinates"], [[0.5, 0.5], [4.5, 0.5]])
        self.assertEqual(payload["options"]["avoid_features"], ["ferries"])
        self.assertEqual(route["status"], "ok")
        self.assertEqual(route["country_codes"], ["UA", "HU", "HR", "BA", "ME"])
        self.assertEqual(route["country_sequence"], route["country_codes"])
        self.assertAlmostEqual(route["distance_km"], 2272.3)
        self.assertEqual(route["duration_seconds"], 94200)
        self.assertEqual(route["waypoints"][0]["city"], "Дніпро")
        self.assertEqual(route["waypoints"][-1]["city"], "Будва")
        self.assertEqual(
            [point["coordinates"] for point in route["border_crossings"]],
            [[1.0, 0.5], [2.0, 0.5], [3.0, 0.5], [4.0, 0.5]],
        )
        self.assertIsNone(route["border_crossings"][0]["from_checkpoint"])

    def test_return_route_reverses_hungarian_crossings(self) -> None:
        via = {"city": "Сегед", "coordinates": {"latitude": 0.5, "longitude": 1.5}}
        with patch.object(routing, "send_json", return_value=self.ors_response([[4.5, 0.5], [1.5, 0.5], [0.5, 0.5]])) as send:
            route = plan_route.invoke(self.route_args(
                4.5, 0.5, origin="Budva", destination="Dnipro", via_country=" hu ", via_points=[via],
            ))

        self.assertEqual(json.loads(send.call_args.args[0].content)["coordinates"][1], [1.5, 0.5])
        self.assertEqual(route["country_codes"], ["ME", "BA", "HR", "HU", "UA"])
        self.assertEqual(route["border_crossings"][-1]["coordinates"], [1.0, 0.5])

    def test_short_domestic_route_has_no_border(self) -> None:
        with patch.object(routing, "send_json", return_value=self.ors_response([[0.25, 0.5], [0.5, 0.5]])):
            route = plan_route.invoke(self.route_args(0.25, 0.5, destination="Умань"))

        self.assertEqual(route["country_codes"], ["UA"])
        self.assertEqual(route["border_crossings"], [])

    def test_route_without_coordinates_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            plan_route.invoke({"origin": "Тіват", "destination": "Будва"})

    def test_missing_transit_country_requires_a_waypoint(self) -> None:
        with patch.object(routing, "send_json", return_value=self.ors_response([[0.25, 0.5], [0.5, 0.5]])):
            route = plan_route.invoke(self.route_args(0.25, 0.5, via_country="HU"))
        self.assertEqual(route["status"], "needs_transit_point")
        self.assertEqual(route["via_country"], "HU")

    def test_wikipedia_coordinates_are_passed_to_ors(self) -> None:
        source = "https://en.wikipedia.org/wiki/Tivat"
        wikipedia = {"query": {"pages": [{
            "title": "Tivat",
            "fullurl": source,
            "coordinates": [{"lat": 0.5, "lon": 4.25, "globe": "earth"}],
        }]}}
        with patch.object(web_search, "send_json", return_value=wikipedia) as wiki_request:
            search = tools.web_search.invoke({"query": "Tivat Montenegro", "wikipedia_language": "en"})

        url = urlsplit(str(wiki_request.call_args.args[0].url))
        self.assertEqual(url.netloc, "en.wikipedia.org")
        self.assertEqual(parse_qs(url.query)["prop"], ["coordinates|info"])
        self.assertEqual(search["provider"], "wikipedia")
        point = search["results"][0]["coordinates"]
        with patch.object(routing, "send_json", return_value=self.ors_response([[4.25, 0.5], [4.5, 0.5]])) as send:
            route = plan_route.invoke(self.route_args(origin="Тіват", origin_coordinates=point))

        self.assertEqual(json.loads(send.call_args.args[0].content)["coordinates"][0], [4.25, 0.5])
        self.assertEqual(route["waypoints"][0]["source_url"], source)
        self.assertEqual(route["country_codes"], ["ME"])

    def test_unavailable_transit_has_no_route(self) -> None:
        for code in ("BG", "RO"):
            with self.subTest(country=code):
                result = plan_route.invoke(self.route_args(via_country=code))
                self.assertEqual(result["status"], "unsupported_route")
                self.assertNotIn("country_codes", result)

    def test_route_keeps_repeated_crossings_and_flags_missing_polygon(self) -> None:
        self.polygons.pop("HR")
        coordinates = [[0.5, 0.5], [1.5, 0.5], [0.5, 0.5], [4.5, 0.5]]
        with patch.object(routing, "send_json", return_value=self.ors_response(coordinates)):
            route = plan_route.invoke(self.route_args())

        self.assertEqual(route["country_sequence"], ["UA", "HU", "UA", "HU", None, "BA", "ME"])
        self.assertEqual(route["country_codes"], ["UA", "HU", "BA", "ME"])
        self.assertEqual(
            [(crossing["from_country"], crossing["to_country"]) for crossing in route["border_crossings"]],
            [("UA", "HU"), ("HU", "UA"), ("UA", "HU"), ("BA", "ME")],
        )

    def test_unavailable_ors_reports_an_error(self) -> None:
        with patch.object(routing, "send_json", side_effect=httpx.ConnectError("connection refused")):
            route = plan_route.invoke(self.route_args())

        self.assertEqual(route["status"], "error")
        self.assertNotIn("country_codes", route)

    def test_missing_city_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "назву міста"):
            plan_route.invoke(self.route_args(origin="  "))


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_searxng_spaces_uncached_http_starts(self) -> None:
        now = 100.0
        starts = []
        durations = iter((0.25, 1.5, 0.0))

        def advance(seconds: float) -> None:
            nonlocal now
            now += seconds

        def send(_request, *, timeout):
            starts.append(now)
            advance(next(durations))
            return {"results": []}

        with (
            patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "searxng"}),
            patch.object(web_search, "SEARXNG_MIN_REQUEST_INTERVAL_SECONDS", 1.0),
            patch.object(web_search, "_searxng_next_request_at", None),
            patch.object(web_search, "monotonic", side_effect=lambda: now),
            patch.object(web_search, "sleep", side_effect=advance) as wait,
            patch.object(web_search, "send_json", side_effect=send),
            web_search.use_searxng_cache({}),
        ):
            await web_search.search_web("First search")
            cached = await web_search.search_web("First search")
            self.assertTrue(cached["cached"])
            self.assertEqual(now, 100.25)
            await web_search.search_web("Second search")
            await web_search.search_web("Third search")

        self.assertEqual(starts, [100.0, 101.0, 102.5])
        wait.assert_called_once_with(0.75)

    def test_returns_search_annotations_as_sources(self) -> None:
        message = {
            "content": "Огляд знайденого джерела.",
            "annotations": [{
                "type": "url_citation",
                "url_citation": {
                    "title": "Приклад джерела",
                    "url": "https://example.org/roads",
                    "content": "Знайдений уривок.",
                },
            }],
        }
        response = {"choices": [{"message": message}]}
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "WEB_SEARCH_BACKEND": "openrouter"}):
            with patch.object(web_search, "send_json", return_value=response) as send:
                result = tools.web_search.invoke({"query": "Офіційні відомості щодо оплати доріг"})

        request = json.loads(send.call_args.args[0].content)
        self.assertEqual(request["tools"][0]["type"], "openrouter:web_search")
        self.assertEqual(request["tools"][0]["parameters"]["max_uses"], 1)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["provider"], "openrouter")
        self.assertEqual(result["results"], [{
            "title": "Приклад джерела",
            "url": "https://example.org/roads",
            "snippet": "Знайдений уривок.",
        }])

    def test_searxng_returns_sources_with_no_openrouter_key(self) -> None:
        query = "Віньєтка в Угорщині"
        hit = {"title": "Дорожні збори", "url": "https://example.org/tolls", "content": "Уривок видачі."}
        unavailable = [["google cse", "too many requests"]]
        response = {"results": [hit, hit], "unresponsive_engines": unavailable}
        environment = {
            "WEB_SEARCH_BACKEND": "searxng",
            "SEARXNG_URL": "http://127.0.0.1:8084",
            "OPENROUTER_API_KEY": "",
        }
        with patch.dict(os.environ, environment):
            with patch.object(web_search, "send_json", return_value=response) as send:
                result = tools.web_search.invoke({"query": query})

        request = urlsplit(str(send.call_args.args[0].url))
        self.assertEqual((request.netloc, request.path), ("127.0.0.1:8084", "/search"))
        self.assertEqual(parse_qs(request.query), {"q": [query], "format": ["json"], "categories": ["general"]})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["provider"], "searxng")
        self.assertEqual(result["unresponsive_engines"], unavailable)
        self.assertEqual(result["results"], [{"title": hit["title"], "url": hit["url"], "snippet": hit["content"]}])

    def test_ukrainian_toll_query_is_corrected_and_uses_requested_language(self) -> None:
        query = "Угорщина матріца для легкового авто автобани вартість 2025"
        corrected_query = "Угорщина матриця для легкового авто автобани вартість 2025"
        response = {"results": [{"url": "https://example.org/vignette"}]}
        with (
            patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "searxng", "SEARXNG_URL": "http://127.0.0.1:8084"}),
            patch.object(web_search, "send_json", return_value=response) as send,
        ):
            result = tools.web_search.invoke({"query": query, "search_language": "uk"})

        params = parse_qs(urlsplit(str(send.call_args.args[0].url)).query)
        self.assertEqual(params["q"], [corrected_query])
        self.assertEqual(params["language"], ["uk"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["query"], corrected_query)

    def test_vignette_term_is_localized_for_ukrainian_search(self) -> None:
        cases = (
            ("uk-UA", "Угорщина e-matrica 2027 ціна", "Угорщина електронна віньєтка 2027 ціна"),
            ("uk", "e-matrica ціна site:e-matrica.hu", "електронна віньєтка ціна site:e-matrica.hu"),
            ("hu", "Magyarország e-matrica 2027 ára", "Magyarország e-matrica 2027 ára"),
        )
        with patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "searxng"}):
            for language, query, expected in cases:
                with (
                    self.subTest(language=language, query=query),
                    patch.object(web_search, "_searxng_search", return_value={"status": "ok"}) as search,
                ):
                    tools.web_search.invoke({"query": query, "search_language": language})
                    search.assert_called_once_with(expected, language)


class DrivingRulesTests(unittest.TestCase):
    @staticmethod
    def search_result(query: str) -> dict:
        return {
            "status": "ok", "query": query, "searched_on": "2026-12-06", "summary": "", "provider": "searxng",
            "results": [{
                "title": "Тестове джерело", "url": "https://example.org/traffic",
                "snippet": "Seat belts must be worn by every passenger.",
            }],
        }

    def test_rules_are_ordered_and_reference_sources(self) -> None:
        with patch.object(tools, "search_web", side_effect=self.search_result):
            result = get_driving_rules.invoke({"country_codes": [" ua ", "rO", "rs", "ME"]})

        self.assertEqual(result["status"], "ok")
        self.assertEqual([country["country_code"] for country in result["rules"]], ["UA", "RO", "RS", "ME"])
        self.assertIn("Serbia", result["rules"][2]["evidence"]["query"])
        self.assertIn("Montenegro", result["rules"][3]["evidence"]["query"])

    def test_rules_for_new_country_are_searched(self) -> None:
        with patch.object(tools, "search_web", return_value={"status": "no_results"}) as search:
            result = get_driving_rules.invoke({"country_codes": ["PT"]})
        self.assertIn("Portugal", search.call_args.args[0])
        self.assertEqual(result["status"], "no_results")
        self.assertEqual(result["rules"][0]["evidence"]["status"], "no_results")

    def test_failed_refinement_reports_searxng_engine_reasons(self) -> None:
        query = "Montenegro driving rules speed limits alcohol passenger car"
        unavailable = [["duckduckgo", "CAPTCHA"], ["google cse", "Suspended: too many requests"]]
        response = {"results": [], "unresponsive_engines": unavailable}
        with (
            patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "searxng"}),
            patch.object(web_search, "send_json", return_value=response),
        ):
            result = get_driving_rules.invoke({"country_codes": ["ME"], "refined_query": query})

        evidence = result["rules"][0]["evidence"]
        self.assertEqual(result["status"], "error")
        self.assertEqual(evidence["status"], "error")
        self.assertEqual(evidence["provider"], "searxng")
        self.assertEqual(evidence["query"], query)
        self.assertEqual(evidence["unresponsive_engines"], unavailable)

    def test_mixed_country_search_outcomes_are_incomplete(self) -> None:
        def search_result(query: str) -> dict:
            if query.startswith("Montenegro "):
                return {"status": "error", "message": "Пошук тимчасово недоступний."}
            return self.search_result(query)

        with patch.object(tools, "search_web", side_effect=search_result):
            result = get_driving_rules.invoke({"country_codes": ["UA", "ME"]})

        self.assertEqual(result["status"], "incomplete")
        self.assertEqual([rule["evidence"]["status"] for rule in result["rules"]], ["ok", "error"])

    def test_response_keeps_only_advice_backed_by_a_quote_and_source(self) -> None:
        with patch.object(tools, "search_web", side_effect=self.search_result):
            result = get_driving_rules.invoke({"country_codes": ["ME"]})
        supported = {
            "topic": "Паски безпеки", "instruction": "Пристебніть усіх пасажирів.",
            "quote": "Seat belts must be worn by every passenger.", "source": "https://example.org/traffic",
        }
        synthesis = json.dumps({"rules_by_country": {"ME": [
            supported,
            supported | {"source": "https://example.org/other"},
            supported | {"quote": "This sentence was not returned by the tool."},
        ]}})
        observation = {"name": "get_driving_rules", "status": "success", "result": result}
        response = _assemble_response([observation], None, synthesis)
        self.assertEqual([item.model_dump() for item in response.country_rules[0].items], [supported])

    def test_refined_search_preserves_earlier_evidence(self) -> None:
        with patch.object(tools, "search_web", side_effect=self.search_result):
            initial = get_driving_rules.invoke({"country_codes": ["ME"]})
        query = "Чорногорія ПДР паски безпеки офіційні правила"
        with patch.object(tools, "search_web", return_value={"status": "no_results"}) as search:
            refined = get_driving_rules.invoke({"country_codes": ["ME"], "refined_query": query})
        search.assert_called_once_with(query)
        observations = [
            {"name": "get_driving_rules", "status": "success", "result": result}
            for result in (initial, refined)
        ]
        synthesis = json.dumps({"rules_by_country": {"ME": [{
            "topic": "Паски безпеки",
            "instruction": "Пристебніть усіх пасажирів.",
            "quote": "Seat belts must be worn by every passenger.",
            "source": "https://example.org/traffic",
        }]}})
        response = _assemble_response(observations, None, synthesis)
        self.assertEqual(response.status, "ok")
        self.assertEqual(response.country_rules[0].country_code, "ME")

    def test_duplicate_country_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "один раз"):
            get_driving_rules.invoke({"country_codes": [" me ", "ME"]})


class SearchRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_searxng_serializes_and_reuses_requests_across_tool_calls(self) -> None:
        repeated_query = "Montenegro official passenger car rules"
        other_query = "Bosnia and Herzegovina official passenger car rules"
        requests = []
        active = peak = 0
        lock = Lock()

        async def send(request, *, timeout):
            nonlocal active, peak
            query = parse_qs(urlsplit(str(request.url)).query)["q"][0]
            with lock:
                requests.append(query)
                active += 1
                peak = max(peak, active)
            try:
                await asyncio.sleep(0.02)
                payload = {
                    "results": [{"url": "https://example.org/rules"}] if query == other_query else [],
                    "unresponsive_engines": [["duckduckgo", "CAPTCHA"]],
                }
                return payload
            finally:
                with lock:
                    active -= 1

        async def model(messages):
            if messages[0].content.startswith(agent.SUMMARY_PROMPT):
                observations = json.loads(messages[-1].text)["observations"]
                if len(observations) == 3:
                    return AIMessage(content='{"next_action":"Повтори пошук."}')
                return AIMessage(content='{"answer":"Готово."}')
            completed = sum(isinstance(message, ToolMessage) for message in messages)
            if completed == 0:
                return AIMessage(content="", tool_calls=[
                    {"name": "get_driving_rules", "id": "rules", "args": {
                        "country_codes": ["ME"], "refined_query": repeated_query,
                    }},
                    {"name": "web_search", "id": "duplicate", "args": {"query": repeated_query}},
                    {"name": "web_search", "id": "other", "args": {"query": other_query}},
                ])
            if completed == 3:
                return AIMessage(content="", tool_calls=[
                    {"name": "web_search", "id": "retry", "args": {"query": f"  {repeated_query}  "}},
                ])
            return AIMessage(content='{"answer": "Готово."}')

        with (
            patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "searxng"}),
            patch.object(web_search, "SEARXNG_MIN_REQUEST_INTERVAL_SECONDS", 0.0),
            patch.object(web_search, "_searxng_next_request_at", None),
            patch.object(web_search, "send_json", side_effect=send),
        ):
            for count in (1, 2):
                _, trace = await agent.run_agent("Перевір ПДР.", RunnableLambda(model))
                self.assertEqual(requests.count(repeated_query), count)
                self.assertEqual(requests.count(other_query), count)
                retry = next(
                    observation["result"]
                    for event in trace["events"] if event["node_name"] == "tools"
                    for observation in event["output"] if observation["tool_call_id"] == "retry"
                )
                self.assertTrue(retry["cached"])
                self.assertEqual(retry["unresponsive_engines"], [["duckduckgo", "CAPTCHA"]])
        self.assertEqual(peak, 1)


class ScopedSearchEvidenceTests(unittest.TestCase):
    def test_scoped_web_search_supplies_evidence_for_the_selected_country(self) -> None:
        query = "Bosnia and Herzegovina seat belts official rules"
        with patch.object(tools, "search_web", side_effect=lambda query, *_args, **_kwargs: DrivingRulesTests.search_result(query)):
            report = tools.web_search.invoke({
                "query": query,
                "research_scope": {"kind": "driving_rules", "country_codes": [" ba "]},
            })
        item = {
            "topic": "Паски безпеки", "instruction": "Пристебніть усіх пасажирів.",
            "source": "https://example.org/traffic", "quote": "Seat belts must be worn by every passenger.",
        }
        missing = {"status": "error"}
        observations = [
            {"name": "get_driving_rules", "status": "success", "result": {"rules": [
                {"country_code": "BA", "country": "Боснія і Герцеговина", "evidence": missing},
                {"country_code": "ME", "country": "Чорногорія", "evidence": missing},
            ]}},
            {"name": "web_search", "status": "success", "result": report},
        ]
        response = _assemble_response(observations, None, json.dumps({"rules_by_country": {"BA": [item], "ME": [item]}}))
        self.assertEqual([rule.country_code for rule in response.country_rules], ["BA"])
        self.assertEqual(response.missing_evidence, ["Підтверджені відомості ПДР для ME"])
        self.assertEqual(response.web_searches[0].research_scope.country_codes, ["BA"])

    def test_documentary_web_search_requires_the_complete_route_and_keeps_successful_sources(self) -> None:
        route = {
            "status": "ok", "corridor_id": "ors", "origin": "Спліт", "destination": "Будва", "waypoints": [],
            "country_codes": ["HR", "BA", "ME"], "countries": ["Хорватія", "Боснія і Герцеговина", "Чорногорія"],
            "border_crossings": [], "navigation_note": "",
        }
        item = {
            "topic": "Документи", "instruction": "Візьміть свідоцтво про реєстрацію.",
            "source": "https://example.org/documents", "quote": "Carry the vehicle registration certificate.",
        }
        evidence = {
            "status": "ok", "query": "cross-border travel documents", "searched_on": "2026-12-07",
            "summary": "", "provider": "searxng", "results": [{
                "url": item["source"], "title": "Документи", "snippet": item["quote"],
            }],
        }
        partial_scope = {"kind": "trip_requirements", "country_codes": ["HR", "BA"]}
        full_scope = {"kind": "trip_requirements", "country_codes": route["country_codes"]}
        observations = [
            {"name": "plan_route", "status": "success", "result": route},
            {"name": "web_search", "status": "success", "result": evidence | {"research_scope": partial_scope}},
        ]
        synthesis = json.dumps({"trip_documents": [item]})
        partial = _assemble_response(observations, None, synthesis)
        self.assertIsNone(partial.trip_requirements)
        self.assertIn("Документи та страхування для BA", partial.missing_evidence)

        observations += [
            {"name": "web_search", "status": "success", "result": evidence | {"research_scope": full_scope}},
            {"name": "web_search", "status": "success", "result": {"status": "error", "research_scope": full_scope}},
        ]
        complete = _assemble_response(observations, None, synthesis)
        self.assertEqual(complete.trip_requirements.country_codes, route["country_codes"])
        self.assertEqual([document.model_dump() for document in complete.trip_requirements.documents], [item])


class TripRequirementsTests(unittest.TestCase):
    def test_document_search_uses_supplied_registration(self) -> None:
        with patch.object(tools, "search_web", side_effect=DrivingRulesTests.search_result):
            result = get_driving_rules.invoke({
                "country_codes": ["UA", "HU", "RS", "ME"], "include_trip_requirements": True,
                "vehicle_registration": "UA",
            })["trip_requirements"]
        self.assertEqual(result["vehicle_registration"], "UA")
        self.assertIn("Ukraine registered car", result["evidence"]["query"])
        self.assertNotIn("border_crossings", result)

    def test_malformed_code_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "дволітерний код"):
            get_driving_rules.invoke({"country_codes": ["UKR", "ME"], "include_trip_requirements": True})


class SubmissionRegressionTests(unittest.IsolatedAsyncioTestCase):
    def test_registered_tools_and_invalid_calendar_inputs(self):
        self.assertEqual(len(tools.TOOLS), 4)
        for registered in tools.TOOLS:
            self.assertTrue(registered.args_schema.__pydantic_decorators__.field_validators)
        for args in ({}, {"calendar": {"offset": -1}}, {"calendar": {}, "query": "Budva"}):
            with self.subTest(args=args), self.assertRaises(ValidationError):
                tools.web_search.invoke(args)

    def test_registration_requires_a_driver_statement(self):
        for text, expected in (
            ("Дніпро → Будва через UA.", None), ("Авто з українською реєстрацією", "UA"),
            ("Моє авто не з українською реєстрацією.", None), ("реєстрація авто: PL", "PL"),
            ("My car is registered in Germany.", "DE"), ("реєстрація: UA або PL", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(agent._registration(text), expected)

    def test_country_rows_are_normalized_and_unsupported_numbers_are_rejected(self):
        report = DrivingRulesTests.search_result("Montenegro")
        source = report["results"][0]
        source["snippet"] = "The local example specifies a limit of 50."
        base = {"topic": "Приклад", "source": source["url"], "quote": source["snippet"]}
        rows = [{"country_code": "ME", "rules": [
            {**base, "instruction": "Ліміт 50."}, {**base, "instruction": "Ліміти 50 і 130."},
        ]}]
        observation = {"name": "get_driving_rules", "status": "success", "result": {"rules": [
            {"country_code": "ME", "country": "Чорногорія", "evidence": report},
        ]}}
        response = _assemble_response([observation], None, json.dumps({"rules_by_country": rows}))
        self.assertEqual([item.instruction for item in response.country_rules[0].items], ["Ліміт 50."])

    def test_document_scope_requires_both_topics_in_country_specific_quotes(self):
        def advice(quote):
            return agent.Advice(topic="Документи", instruction="Перевірка", source="https://example.org", quote=quote)
        docs = [advice("In Ukraine carry the vehicle registration certificate. Montenegro welcomes visitors.")]
        self.assertEqual(agent._document_checks("ME", docs), (False, False))
        self.assertEqual(agent._document_checks("UA", docs), (True, False))
        docs.append(advice("In Ukraine show motor insurance when asked."))
        self.assertEqual(agent._document_checks("UA", docs), (True, True))

    async def test_unknown_registration_is_never_used_for_document_search(self):
        query = "Подорож із Дніпра до Будви."
        quote = "In Ukraine carry your vehicle registration certificate."
        args = {"country_codes": ["UA", "ME"], "include_trip_requirements": True, "vehicle_registration": "UA"}

        async def model(messages):
            if messages[0].content.startswith(agent.SUMMARY_PROMPT):
                return AIMessage(content=json.dumps({"trip_documents": [{
                    "topic": "Документ", "instruction": "Свідоцтво про реєстрацію",
                    "source": "https://example.org/traffic", "quote": quote,
                }]}))
            return AIMessage(content="", tool_calls=[{"name": "get_driving_rules", "id": "docs", "args": args}])

        def search(phrase):
            report = DrivingRulesTests.search_result(phrase)
            report["results"][0]["snippet"] = quote
            return report

        with patch.object(tools, "search_web", side_effect=search) as lookup:
            response, _ = await agent.run_agent(query, RunnableLambda(model))
        self.assertTrue(all("registered car" not in call.args[0] for call in lookup.call_args_list))
        self.assertIsNone(response.trip_requirements.vehicle_registration)
        self.assertNotIn("ME", response.trip_requirements.covered_country_codes)
        self.assertLess(response.confidence, 1)
        self.assertEqual(response.status, "incomplete")

    async def test_deadline_closes_active_search_and_cancels_waiting_country(self):
        received = asyncio.Event()
        disconnected = asyncio.Event()
        requests = []

        async def serve(reader, writer):
            try:
                requests.append(await reader.readuntil(b"\r\n\r\n"))
                received.set()
                await reader.read()
            finally:
                writer.close()
                await writer.wait_closed()
                disconnected.set()

        def model(_messages):
            return AIMessage(content="", tool_calls=[{
                "name": "get_driving_rules", "id": "country-search", "args": {"country_codes": ["UA", "ME"]},
            }])

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with (
                patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "searxng", "SEARXNG_URL": f"http://127.0.0.1:{port}"}),
                patch.object(web_search, "_searxng_next_request_at", None),
            ):
                response, trace = await agent.run_agent("ПДР", RunnableLambda(model), limits=agent.SafetyLimits(timeout_seconds=1))
                self.assertEqual(response.status, "timeout")
                self.assertTrue(received.is_set())
                await asyncio.wait_for(disconnected.wait(), timeout=1)
                self.assertEqual(len(requests), 1)
                self.assertFalse(web_search._searxng_lock.locked())
                self.assertEqual(trace["tool_calls"], [])

    async def test_research_summary_can_request_an_outstanding_fuel_calculation(self):
        modes = []
        async def model(messages, config):
            mode = config["configurable"]["travel_model_mode"]
            modes.append(mode)
            if len(modes) == 1:
                return AIMessage(content="", tool_calls=[{
                    "name": "get_driving_rules", "args": {"country_codes": ["ME"]}, "id": "rules",
                }])
            if len(modes) == 2:
                return AIMessage(content='{"next_action":"Розрахуй заданий водієм бюджет."}')
            if len(modes) == 3:
                return await StudioReplyTests._fuel_model(messages)
            return AIMessage(content='{"answer":"Бюджет обчислено."}')

        with patch.object(tools, "search_web", side_effect=DrivingRulesTests.search_result):
            response, trace = await agent.run_agent("ПДР і бюджет", RunnableLambda(model))
        self.assertEqual(modes, ["tools", "summary", "tools", "tools"])
        self.assertEqual(response.fuel_budget.cost, 60)
        self.assertEqual([call["name"] for call in trace["tool_calls"]], ["get_driving_rules", "estimate_fuel_budget"])

    async def test_studio_and_cli_publish_the_same_validated_result(self):
        query = "Оціни пальне."
        async def model(messages):
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content='{"answer":"invented total 999 EUR"}')
            return await StudioReplyTests._fuel_model(messages)
        runnable = RunnableLambda(model)
        cli, _ = await agent.run_agent(query, runnable)
        with patch.object(studio, "create_chat_model", return_value=runnable):
            result = await studio.make_graph().ainvoke({"messages": [HumanMessage(content=query)]})
        self.assertEqual(json.loads(result["messages"][-1].text), cli.model_dump(mode="json"))
        self.assertNotIn("invented", result["messages"][-1].text)
        self.assertEqual(cli.fuel_budget.cost, 60)

    def test_tc004_rejects_empty_rules_and_documents(self):
        from .test_runner import _assess_case
        from .testing_constants import SCENARIOS
        expected = next(s["expected"] for s in SCENARIOS if s["test_id"] == "TC-004")
        response = _assemble_response([{
            "name": "plan_route", "status": "success", "result": {
                "status": "ok", "corridor_id": "ors", "origin": "Дніпро", "destination": "Будва",
                "country_codes": ["UA", "HU", "ME"], "countries": ["Україна", "Угорщина", "Чорногорія"],
                "distance_km": 1800, "duration_seconds": 12000, "border_crossings": [], "waypoints": [],
                "navigation_note": "",
            },
        }], None, "")
        failures = _assess_case(response, {"tool_calls": []}, expected)
        self.assertTrue(any("ПДР" in item for item in failures))
        self.assertTrue(any("документів" in item for item in failures))


class FuelBudgetTests(unittest.TestCase):
    def test_fuel_budget_uses_the_supplied_values(self) -> None:
        result = estimate_fuel_budget.invoke({
            "distance_km": 400, "liters_per_100_km": 7.5, "price_per_liter": 2, "currency": " eur ",
        })

        self.assertEqual((result["liters"], result["cost"], result["currency"]), (30.0, 60.0, "EUR"))

    def test_negative_distance_and_unknown_currency_are_rejected(self) -> None:
        for override in ({"distance_km": -50}, {"currency": "xyz"}):
            with self.subTest(override=override):
                data = {"distance_km": 400, "liters_per_100_km": 7.5, "price_per_liter": 2, "currency": "EUR"}
                with self.assertRaises(ValidationError):
                    estimate_fuel_budget.invoke(data | override)


class CurrentDateTests(unittest.IsolatedAsyncioTestCase):
    def test_current_date_without_offset_contains_calendar_details(self) -> None:
        with patch.object(tools, "date", wraps=date) as local_date:
            local_date.today.return_value = date(2026, 11, 30)
            result = tools.web_search.invoke({"calendar": {}})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["current_date"], {
            "iso_date": "2026-11-30", "year": 2026, "month": 11, "day": 30, "season": "осінь",
        })
        self.assertIsNone(result["target_date"])

    def test_month_and_year_offsets_use_the_last_valid_day(self) -> None:
        cases = (
            (date(2028, 1, 31), "months", "2028-02-29"),
            (date(2028, 2, 29), "years", "2029-02-28"),
        )
        for today, unit, expected in cases:
            with self.subTest(unit=unit), patch.object(tools, "date", wraps=date) as local_date:
                local_date.today.return_value = today
                result = tools.web_search.invoke({"calendar": {"offset": 1, "unit": unit}})
                self.assertEqual(result["target_date"]["iso_date"], expected)

    async def test_relative_date_is_returned_by_the_agent_graph(self) -> None:
        async def model(messages):
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content='{"answer": "Дату поїздки визначено."}')
            return AIMessage(content="", tool_calls=[{
                "name": "web_search", "args": {"calendar": {"offset": 1, "unit": "weeks"}}, "id": "trip-date",
            }])

        with patch.object(tools, "date", wraps=date) as local_date:
            local_date.today.return_value = date(2026, 12, 28)
            response, trace = await agent.run_agent("Коли буде поїздка через тиждень?", RunnableLambda(model))

        self.assertEqual(response.status, "ok")
        self.assertIn("2027-01-04", response.answer)
        self.assertEqual(response.date_checks[0].target_date.iso_date, date(2027, 1, 4))
        self.assertEqual(response.date_checks[0].target_date.season, "зима")
        self.assertEqual([call["name"] for call in trace["tool_calls"]], ["web_search"])


class AgentStepBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_last_model_step_requests_summary_after_search_failure(self) -> None:
        async def model(messages):
            if messages[0].content.startswith(agent.SUMMARY_PROMPT):
                self.assertIn(agent.LAST_STEP_PROMPT, messages[0].content)
                return AIMessage(content='{"answer": "ПДР Чорногорії поки не підтверджені."}')
            return AIMessage(content="", tool_calls=[{
                "name": "get_driving_rules", "args": {"country_codes": ["ME"]}, "id": "rules-me",
            }])

        failure = {"status": "error", "unresponsive_engines": [["duckduckgo", "CAPTCHA"]]}
        with patch.object(tools, "search_web", return_value=failure) as search:
            response, trace = await agent.run_agent(
                "Які ПДР у Чорногорії?", RunnableLambda(model), limits=agent.SafetyLimits(max_steps=2),
            )

        search.assert_called_once()
        self.assertEqual(response.status, "incomplete")
        self.assertEqual(trace["steps"], 2)
        self.assertEqual(len(trace["tool_calls"]), 1)


class StudioReplyTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def _fuel_model(messages):
        return AIMessage(content="", tool_calls=[{
            "name": "estimate_fuel_budget", "id": f"fuel-{len(messages)}",
            "args": {"distance_km": 400, "liters_per_100_km": 7.5, "price_per_liter": 2, "currency": "EUR"},
        }])

    async def test_step_limit_publishes_partial_answer_to_chat_stream(self) -> None:
        with (
            patch.object(studio, "create_chat_model", return_value=RunnableLambda(self._fuel_model)),
            patch.object(studio, "SafetyLimits", return_value=agent.SafetyLimits(max_steps=1)),
        ):
            graph = studio.make_graph()

        streamed_reply = None
        state = None
        async for namespace, mode, update in graph.astream(
            {"messages": [HumanMessage(content="Розрахуй витрати на пальне.")]},
            stream_mode=["messages", "values"], subgraphs=True,
        ):
            if mode == "values":
                if not namespace:
                    state = update
            else:
                message, metadata = update
                if isinstance(message, AIMessage) and metadata.get("langgraph_node") == "publish_reply":
                    streamed_reply = message

        self.assertEqual(state["stop_reason"], "max_steps")
        final = state["messages"][-1]
        self.assertIsInstance(final, AIMessage)
        self.assertIn("Досягнуто ліміту кроків", final.content)
        self.assertIsNotNone(streamed_reply)
        self.assertEqual(streamed_reply.content, final.content)

    async def test_loop_guard_removes_the_unexecuted_tool_call_from_chat_history(self) -> None:
        with patch.object(studio, "create_chat_model", return_value=RunnableLambda(self._fuel_model)):
            result = await studio.make_graph().ainvoke({"messages": [HumanMessage(content="Розрахуй пальне.")]})

        self.assertEqual(result["stop_reason"], "loop_detected")
        messages = result["messages"]
        completed = [message.tool_call_id for message in messages if isinstance(message, ToolMessage)]
        calls = [call['id'] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
        self.assertEqual(calls, completed)
        self.assertIsInstance(messages[-1], AIMessage)
        self.assertIn("повторення", messages[-1].content)


class CliTests(unittest.TestCase):
    def test_partial_answer_keeps_its_status_and_exits_successfully(self) -> None:
        response = _assemble_response([], None, "").model_copy(update={
            "status": "incomplete", "missing_evidence": ["ПДР для однієї з країн"],
        })
        with (
            patch("sys.argv", ["agent", "План поїздки"]),
            patch.object(agent, "create_chat_model"),
            patch.object(agent, "run_agent", return_value=(response, {})),
            patch.object(agent, "save_runs"),
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            self.assertEqual(agent.main(), 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["status"], "incomplete")
        self.assertEqual(payload["missing_evidence"], response.missing_evidence)


if __name__ == "__main__":
    unittest.main()
