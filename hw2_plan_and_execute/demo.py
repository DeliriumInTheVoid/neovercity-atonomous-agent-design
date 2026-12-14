"""Два процеси з реальним Qdrant і тестовими відповідями LLM, ORS, Вікіпедії та SearXNG."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from pydantic import ValidationError
from shapely.geometry import box

from .__main__ import open_graph, run_session
from .schemas import Approval
from .settings import RUNTIME_DIR
from .tools import booking_tool


BUDAPEST = {"label": "Budapest", "longitude": 19.04, "latitude": 47.50}
SZEGED = {"label": "Szeged", "longitude": 20.14, "latitude": 46.25}
BOOKING = {"hotel": "Навчальний готель", "check_in": "2027-06-10", "nights": 2, "total_eur": 120}
BOOKING_THREADS = ("approve", "reject", "edit")


def model_response(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    schema = body["tools"][0]["function"]["name"]
    query = body["messages"][-1]["content"]
    if schema == "Plan":
        if query == "Що перевірити щодо Зеленої картки перед автоподорожжю?":
            steps = [("search_knowledge", "Знайти довідку зі страхування")]
            args = {"query": "what Green Card proves motor insurance abroad"}
        elif query.startswith("Забронюй"):
            steps = [("book_stay", "Підготувати бронювання")]
            args = BOOKING
        else:
            steps = [
                ("search_web", "Знайти координати Сегеда"),
                ("plan_route", "Розрахувати маршрут"),
                ("search_web", "Перевірити дорожні роботи"),
            ]
            args = {"query": "Szeged Hungary", "mode": "coordinates", "language": "en"}
        data = {
            "goal": query, "steps": [{"tool": tool, "purpose": purpose} for tool, purpose in steps],
            "next_call": {"tool": steps[0][0], "args": args}, "clarification": None,
        }
    else:
        observations = json.loads(query)["results"]
        last = observations[-1]["result"]
        data = {"action": "finish", "reason": "Заплановані дані зібрано.", "updated_steps": [], "next_call": None, "answer": None}
        if last.get("provider") == "Wikipedia":
            data.update(action="continue", next_call={
                "tool": "plan_route", "args": {"origin": BUDAPEST, "destination": last["sources"][0]["coordinates"]},
            })
        elif last.get("source") == "openrouteservice":
            assert last.get("countries") == ["HU"], last
            data.update(
                action="replan",
                reason="Уточнити пошук робіт за країною розрахованого маршруту.",
                updated_steps=[{"tool": "search_web", "purpose": "Перевірити повідомлення оператора для M5"}],
                next_call={"tool": "search_web", "args": {"query": f'{last["countries"][0]} M5 roadworks', "language": "en"}},
            )
        elif observations[-1]["call"]["tool"] == "search_knowledge":
            assert last["status"] == "ok", last
            data["answer"] = f"Перевірте покриття всіх країн зі страховиком. Джерело {last['documents'][0]['source']}"
        elif last["status"] == "simulated_booking":
            data["answer"] = f"Навчальне бронювання записано. Сума {last['details']['total_eur']} EUR."
        else:
            data["answer"] = f"Тестовий маршрут має {observations[1]['result']['distance_km']} км. Дорожні роботи не підтверджено."

    return httpx.Response(200, json={
        "id": "course-fixture", "object": "chat.completion", "created": 0, "model": "course-fixture",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{
                "id": "call_fixture", "type": "function",
                "function": {"name": schema, "arguments": json.dumps(data, ensure_ascii=False)},
            }],
        }}],
    })


def search_response(url, *, params, **_kwargs) -> httpx.Response:
    if url.endswith("/w/api.php"):
        assert params["gsrsearch"] == "Szeged Hungary"
        body = {"query": {"pages": [{
            "title": "Szeged", "fullurl": "https://en.wikipedia.org/wiki/Szeged",
            "coordinates": [{"lat": SZEGED["latitude"], "lon": SZEGED["longitude"]}],
        }]}}
    else:
        assert url.endswith("/search") and params["q"] == "HU M5 roadworks"
        body = {"results": []}
    return httpx.Response(200, json=body, request=httpx.Request("GET", url))


def route_response(url, *, json, **_kwargs) -> httpx.Response:
    assert url.endswith("/v2/directions/driving-car/geojson")
    assert json["coordinates"] == [(19.04, 47.50), (20.14, 46.25)]
    return httpx.Response(200, json={"features": [{
        "geometry": {"type": "LineString", "coordinates": json["coordinates"]},
        "properties": {"summary": {"distance": 170000, "duration": 6600}},
    }]}, request=httpx.Request("POST", url))


def run_phase(output: Path, phase: str) -> dict:
    db = output / "agent_state.db"
    bookings_db = output / "agent_state.bookings.db"
    with httpx.Client(transport=httpx.MockTransport(model_response)) as client:
        model = ChatOpenAI(
            model="course-fixture", api_key="fixture", base_url="https://fixture.invalid/v1",
            http_client=client, use_responses_api=False, max_retries=0,
        )
        # Підміняємо HTTP лише в інструментах, щоб клієнт Qdrant міг перевірити версію сервера.
        with (
            # Тестовий прямокутник охоплює обидві точки. Реальні полігони для демо не потрібні.
            patch("hw2_plan_and_execute.tools.country_polygons", return_value={"HU": box(19, 46, 21, 48)}),
            patch("hw2_plan_and_execute.tools.httpx", get=search_response, HTTPError=httpx.HTTPError),
            patch(
                "hw2_plan_and_execute.routing.httpx", post=route_response,
                HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
            ),
            open_graph(db, model=model) as graph,
        ):
            if phase == "before":
                route = run_session(
                    graph, "route", query="Знайди маршрут Будапешт [19.04, 47.50] — Сегед і перевір дорожні роботи.",
                    pause=True,
                )
                assert route["status"] == "paused" and route["completed_steps"] == 1
                assert route["next_nodes"] == ["replanner"] and len(route["plan"]) == 3
                knowledge = run_session(graph, "knowledge", query="Що перевірити щодо Зеленої картки перед автоподорожжю?")
                rag = knowledge["results"][0]["result"]
                assert knowledge["completed_steps"] == 1 and knowledge["status"] == "finished"
                assert rag["collection_size"] == 10 and len(rag["documents"]) == 3
                assert rag["documents"][0]["id"] == "motor-insurance"
                bookings = {
                    thread: run_session(graph, thread, query="Забронюй Навчальний готель на 2027-06-10, 2 ночі, 120 EUR.")
                    for thread in BOOKING_THREADS
                }
                assert all(item["status"] == "awaiting_approval" for item in bookings.values())
                assert all(item["interrupts"][0]["args"] == BOOKING for item in bookings.values())
                assert not bookings_db.exists()
                assert run_session(graph, "unknown")["status"] == "missing"
                return {"pid": os.getpid(), "route": route, "knowledge": knowledge, "bookings": bookings, "booking_writes": 0}

            restored = run_session(graph, "route")
            assert restored["status"] == "paused" and restored["completed_steps"] == 1
            route = run_session(graph, "route", resume=True)
            assert route["status"] == "finished" and route["completed_steps"] == 3
            assert [item["call"]["tool"] for item in route["results"]] == ["search_web", "plan_route", "search_web"]
            assert [item["action"] for item in route["decisions"]] == ["continue", "replan", "finish"]
            assert route["results"][1]["result"]["countries"] == ["HU"]
            assert route["completed"] and route["current_step"] == 3
            assert run_session(graph, "knowledge")["completed_steps"] == 1
            ids = {thread: run_session(graph, thread)["interrupts"][0]["id"] for thread in BOOKING_THREADS}
            try:
                graph.invoke(
                    Command(resume={ids["edit"]: {"decision": "edit", "args": {**BOOKING, "nights": 0}}}),
                    {"configurable": {"thread_id": "edit"}},
                )
            except ValidationError:
                assert run_session(graph, "edit")["status"] == "awaiting_approval"
            else:
                raise AssertionError("Некоректне редагування мало бути відхилене.")
            rejected = run_session(
                graph, "reject", resume=True, interrupt_id=ids["reject"],
                approval=Approval(decision="reject", reason="Змінилися плани"),
            )
            assert rejected["status"] == "rejected" and not bookings_db.exists()
            approved = run_session(graph, "approve", resume=True, interrupt_id=ids["approve"], approval=Approval(decision="approve"))
            edited = run_session(
                graph, "edit", resume=True, interrupt_id=ids["edit"],
                approval=Approval(decision="edit", args={**BOOKING, "nights": 3, "total_eur": 170}),
            )
            assert approved["results"][0]["result"]["details"] == BOOKING
            assert edited["results"][0]["result"]["details"] == {**BOOKING, "nights": 3, "total_eur": 170}
            approved_id = approved["results"][0]["result"]["booking_id"]
            replay = booking_tool(bookings_db, approved_id)
            assert replay.invoke(BOOKING)["booking_id"] == approved_id
            assert replay.invoke({**BOOKING, "nights": 5})["status"] == "error"
            with closing(sqlite3.connect(bookings_db)) as connection:
                rows = dict(connection.execute("SELECT id, details FROM bookings"))
            assert set(rows) == {
                approved["results"][0]["result"]["booking_id"],
                edited["results"][0]["result"]["booking_id"],
            }
            return {
                "pid": os.getpid(), "restored": restored, "route": route,
                "bookings": {"approve": approved, "reject": rejected, "edit": edited}, "booking_writes": len(rows),
                "invalid_edit_preserved_interrupt": True, "booking_retry_was_idempotent": True,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUNTIME_DIR / f"demo-{uuid4().hex[:8]}")
    parser.add_argument("--phase", choices=["before", "after"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.phase:
        print(json.dumps(run_phase(output, args.phase), ensure_ascii=False))
        return

    output.mkdir(parents=True, exist_ok=False)
    result = {
        "model": "OpenAI-compatible fixture",
        "http_services": "Wikipedia, ORS, SearXNG fixtures",
        "borders": "Synthetic HU rectangle for the test route",
        "knowledge": "Qdrant + FastEmbed (all-MiniLM-L6-v2)",
    }
    for phase in ("before", "after"):
        process = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", __spec__.name, "--output-dir", str(output), "--phase", phase],
            check=True, stdout=subprocess.PIPE, encoding="utf-8",
        )
        result[phase] = json.loads(process.stdout)
    assert result["before"]["pid"] != result["after"]["pid"]
    assert result["before"]["route"]["run_id"] == result["after"]["route"]["run_id"]
    (output / "demo_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Демонстрацію пройдено. Артефакти збережено в {output}")


if __name__ == "__main__":
    main()
