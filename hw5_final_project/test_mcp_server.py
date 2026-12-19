"""Перевірки асинхронних примітивів SDK без мережі."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from . import mcp_server
from .mcp_server import mcp
from .settings import RUNTIME

STAY = dict(hotel="Hotel Park", check_in="2027-06-02", nights=2, total_eur=140)
FUEL = dict(distance_km=400, liters_per_100_km=7.5, price_per_liter=2, currency="eur")


async def call(name, **args):
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


class ServerTests(IsolatedAsyncioTestCase):
    async def test_tools(self):
        tools = await mcp.list_tools()
        assert {t.name for t in tools} == {"get_current_date", "estimate_fuel_budget", "plan_route",
                                           "search_web", "book_stay"}
        assert all(t.description and t.inputSchema for t in tools)

    async def test_fuel(self):
        data = await call("estimate_fuel_budget", **FUEL)
        assert (data["liters"], data["cost"], data["currency"]) == (30, 60, "EUR")

    async def test_invalid_currency(self):
        assert (await call("estimate_fuel_budget", **(FUEL | {"currency": "xxx-invalid"})))["status"] == "error"

    async def test_calendar(self):
        assert (await call("get_current_date", offset=2))["target_date"]["iso_date"]

    async def test_invalid_route(self):
        point = dict(label="Чоп", latitude=48.4, longitude=22.2)
        assert (await call("plan_route", origin=point, destination=point))["status"] == "error"

    async def test_invalid_search(self):
        assert (await call("search_web", query=" "))["status"] == "error"

    async def test_booking_denied(self):
        with patch.dict("os.environ", HW5_APPROVED_STAY="{}"):
            assert (await call("book_stay", **STAY))["status"] == "denied"

    async def test_exact_permit_and_replay(self):
        RUNTIME.mkdir(exist_ok=True)
        permit = json.dumps({"args": STAY, "id": "test"})
        with TemporaryDirectory(dir=RUNTIME) as temp, patch.dict("os.environ", HW5_APPROVED_STAY=permit):
            db = Path(temp) / "test.db"
            with patch.object(mcp_server, "JOURNAL", db):
                assert (await call("book_stay", **(STAY | {"nights": 3})))["status"] == "denied"
                assert not db.exists()
                for _ in range(2):
                    assert (await call("book_stay", **STAY))["status"] == "simulated_booking"
                with closing(sqlite3.connect(db)) as conn:
                    assert conn.execute("SELECT count(*) FROM bookings").fetchone()[0] == 1

    async def test_resources(self):
        assert "trip://guide/scope" in {str(r.uri) for r in await mcp.list_resources()}
        assert "UA" in list(await mcp.read_resource("trip://guide/scope"))[0].content

    async def test_prompts(self):
        assert "trip_reply" in {p.name for p in await mcp.list_prompts()}
        prompt = await mcp.get_prompt("trip_reply", {"topic": "дороги"})
        assert "дороги" in prompt.messages[0].content.text
