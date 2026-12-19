"""Окремий stdio-процес на виклик. Дозвіл не переживає закриття сесії."""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing

from mcp.client.stdio import get_default_environment

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from .guardrails import arguments_allowed, sanitize, tool_guardrail
from .settings import JOURNAL, ROOT, server_options
from .tools_legacy import SCHEMAS, knowledge_tool


class ReceiptUnavailable(RuntimeError):
    """Після втрати відповіді не можна вважати бронювання скасованим."""


async def mcp_call(name, args, permit=None):
    options = server_options()
    if permit:
        options["env"]["HW5_APPROVED_STAY"] = json.dumps(permit)
    client = MultiServerMCPClient({"trip": {"transport": "stdio", **options}})
    async with client.session("trip") as session:
        tools = {tool.name: tool for tool in await load_mcp_tools(session)}
        data = await tools[name].ainvoke(args)
        if isinstance(data, list):
            data = data[0]["text"]
        return json.loads(data)


def booking_receipt(permit):
    """Відновлюємо результат за ID кроку без нового запису й без зміни умов."""
    if not JOURNAL.exists():
        return None
    with closing(sqlite3.connect(JOURNAL.as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bookings'").fetchone():
            return None
        row = db.execute("SELECT details FROM bookings WHERE id=?", (permit["id"],)).fetchone()
    if not row:
        return None
    if json.loads(row[0]) != permit["args"]:
        return {"status": "error", "message": "Запис з цим ID має інші параметри."}
    return {"status": "simulated_booking", "details": permit["args"], "booking_id": permit["id"]}


def execute(agent, call, *, permit=None, timeout=50):
    name, args = call["tool"], call["args"]
    if not tool_guardrail(agent, name):
        return {"status": "forbidden"}
    if name == "book_stay" and (not permit or permit["args"] != args):
        return {"status": "denied"}
    try:
        args = SCHEMAS[name].model_validate(args).model_dump(mode="json")
        if not arguments_allowed(agent, name, args):
            return {"status": "forbidden"}
        if sanitize(args) != args:
            return {"status": "blocked_pii"}
        if name == "search_knowledge":
            result = knowledge_tool.invoke(args)
        elif sys.platform == "win32" and os.getenv("LANGGRAPH_RUNTIME_EDITION"):
            # Agent Server блокує синхронний пошук executable в asyncio SDK на Windows.
            worker = subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "hw5_final_project.gateway"], cwd=ROOT.parent,
                input=json.dumps([name, args, permit]), encoding="utf-8", capture_output=True,
                check=True, timeout=timeout + 20, env={**get_default_environment(), **server_options()["env"],
                    **{k: v for k, v in os.environ.items() if k in ("HW5_ORS_PORT", "HW5_SEARXNG_PORT")}})
            result = json.loads(worker.stdout)
        else:
            result = asyncio.run(asyncio.wait_for(mcp_call(name, args, permit), timeout))
        return sanitize(result)
    except Exception as error:
        if permit:
            # Дочірній процес міг встигнути записати рядок до розриву з'єднання.
            if receipt := booking_receipt(permit):
                return receipt
            raise ReceiptUnavailable("Не отримано квитанції. Відновіть операцію з тим самим ID.") from error
        return {"status": "error", "message": type(error).__name__}


if __name__ == "__main__":
    json.dump(asyncio.run(asyncio.wait_for(mcp_call(*json.load(sys.stdin)), 50)), sys.stdout)
