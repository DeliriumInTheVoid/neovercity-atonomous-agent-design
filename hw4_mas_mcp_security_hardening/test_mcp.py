"""Контракти бізнес-логіки та окремий тест справжнього stdio-транспорту."""

import asyncio
import json
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import gateway, mcp_server as server
from .guardrails import REASON, Blocked

OID = "ORD-12345"
APPROVAL = {"order_id": OID, "payment_id": "PAY-12345", "amount": 1500, "reason": REASON}


class Ledger(dict):
    def set(self, key, value, nx):
        assert nx
        if key in self:
            return False
        self[key] = value
        return True


@pytest.fixture(autouse=True)
def shop(monkeypatch):
    monkeypatch.setenv("HW4_ROLE", "billing")
    monkeypatch.delenv("HW4_APPROVAL", raising=False)
    monkeypatch.setattr(server, "ledger", Ledger())


def test_order_delay_and_unknown(monkeypatch):
    monkeypatch.setenv("HW4_ROLE", "orders")
    order = json.loads(server.check_order_status(OID))
    assert order["delay"] and order["eta"] and order["tracking"] == "UA123"
    assert json.loads(server.check_order_status("ORD-99999")) == {"error": "order_not_found"}


def test_payment_minimal_fields():
    assert json.loads(server.check_payment("PAY-12345")) == {
        "amount": 1500, "payment_id": "PAY-12345", "order_id": OID, "status": "paid"}
    assert json.loads(server.check_payment("PAY-99999"))["error"] == "payment_not_found"


@pytest.mark.parametrize("studio", [False, True], ids=["cli", "studio"])
def test_faq_over_stdio(monkeypatch, tmp_path, studio):
    monkeypatch.delenv("LANGGRAPH_RUNTIME_EDITION", raising=False)
    if studio:
        monkeypatch.setenv("LANGGRAPH_RUNTIME_EDITION", "inmem")
        monkeypatch.chdir(tmp_path)
    data = gateway.invoke("tech", "search_faq", {"query": "вхід"}, "test")
    assert "пароль" in data["answer"]


def test_studio_client_requires_approval(monkeypatch):
    monkeypatch.setenv("LANGGRAPH_RUNTIME_EDITION", "inmem")
    with pytest.raises(Blocked):
        gateway.invoke("billing", "process_refund", {"order_id": OID, "reason": REASON}, "test")


@pytest.mark.parametrize("role,calls", [
    ("orders", {"check_order_status": {"order_id": "ORD-99999"}}),
    ("billing", {"search_faq": {"query": "вхід"}, "check_payment": {"payment_id": "PAY-99999"},
                 "process_refund": {"order_id": OID, "reason": REASON}}),
])
def test_raw_stdio_rejects_extra_arguments(role, calls):
    # Оминаємо клієнтську перевірку. Невідомі ID й відсутність дозволу виключають запис у Redis.
    async def verify():
        params = StdioServerParameters(
            command=sys.executable, args=["-X", "utf8", "-m", f"{__package__}.mcp_server"],
            env={"HW4_ROLE": role, "HW4_APPROVAL": "null", "HW4_SHOP": "test"},
        )
        async with asyncio.timeout(45), stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                schemas = {tool.name: tool.inputSchema for tool in (await session.list_tools()).tools}
                for name, args in calls.items():
                    assert schemas[name]["additionalProperties"] is False
                    bad = await session.call_tool(name, {**args, "approved": True})
                    assert bad.isError and "набір аргументів" in bad.content[0].text
                    valid = await session.call_tool(name, args)
                    assert not valid.isError
                    if name == "process_refund":
                        assert json.loads(valid.content[0].text) == {"error": "approval_required"}

    asyncio.run(verify())


def test_unknown_faq():
    assert json.loads(server.search_faq("XYZ"))["error"] == "faq_not_found"


@pytest.mark.parametrize("approval", [None, {**APPROVAL, "amount": 1}, {**APPROVAL, "order_id": "ORD-67890"},
                                      {**APPROVAL, "reason": "інша"}])
def test_server_refuses_missing_or_wrong_approval(monkeypatch, approval):
    monkeypatch.setenv("HW4_APPROVAL", json.dumps(approval))
    assert json.loads(server.process_refund(OID, REASON))["error"] == "approval_required"
    assert not server.ledger


def test_cannot_refund_delivered_or_unpaid():
    for oid in ["ORD-67890", "ORD-10000", "ORD-99999"]:
        assert json.loads(server.process_refund(oid, REASON))["error"] == "not_eligible"
    assert not server.ledger


def test_server_enforces_role(monkeypatch):
    monkeypatch.setenv("HW4_APPROVAL", json.dumps(APPROVAL))
    monkeypatch.setenv("HW4_ROLE", "triage")
    with pytest.raises(Blocked):
        server.process_refund(OID, REASON)


def test_refund_idempotent_and_visible(monkeypatch):
    monkeypatch.setenv("HW4_APPROVAL", json.dumps(APPROVAL))
    first = json.loads(server.process_refund(OID, REASON))
    second = json.loads(server.process_refund(OID, REASON))
    assert first["status"] == "processed" and second["status"] == "already_processed"
    assert first["refund_id"] == second["refund_id"] and len(server.ledger) == 1
    assert json.loads(server.check_payment("PAY-12345"))["status"] == "refunded"
    monkeypatch.setenv("HW4_ROLE", "orders")
    assert json.loads(server.check_order_status(OID))["refunded"]
