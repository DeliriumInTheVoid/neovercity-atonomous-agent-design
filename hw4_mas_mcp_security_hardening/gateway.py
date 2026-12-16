"""Межа між координатором і окремим процесом FastMCP."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from langchain_mcp_adapters.tools import load_mcp_tools
from langsmith import tracing_context
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from .guardrails import Blocked, validate

# Сервер Studio може запускатися з іншого каталогу. Шлях визначаємо до запуску asyncio.
COURSE_ROOT = Path(__file__).parents[1]


async def request(role: str, name: str, args: dict, shop: str, approval: dict | None = None) -> dict:
    validate(role, name, args)
    if name == "process_refund" and (
        not approval or any(approval.get(k) != v for k, v in args.items())
    ):
        raise Blocked("Потрібна згода оператора на цю операцію.")
    params = StdioServerParameters(
        command=sys.executable, args=["-X", "utf8", "-m", f"{__package__}.mcp_server"],
        cwd=COURSE_ROOT,
        env={"HW4_SHOP": shop, "HW4_ROLE": role, "HW4_APPROVAL": json.dumps(approval),
             "HW4_REDIS_PORT": os.getenv("HW4_REDIS_PORT", "6384")},
    )
    async with asyncio.timeout(45), stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            tools = {t.name: t for t in await load_mcp_tools(session)}
            with tracing_context(enabled=False):
                data = await tools[name].ainvoke(args)
    return decode_result(data)


def decode_result(data) -> dict:
    """Усі чотири інструменти повертають один JSON-об'єкт у текстовому блоці."""
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0].get("text")
    if isinstance(data, str):
        try:
            result = json.loads(data)
        except (ValueError, RecursionError):
            pass
        else:
            if isinstance(result, dict):
                return result
    raise Blocked("Некоректний формат відповіді інструмента.")


def invoke(role: str, name: str, args: dict, shop: str, approval: dict | None = None) -> dict:
    params = (role, name, args, shop, approval)
    if sys.platform != "win32" or not os.getenv("LANGGRAPH_RUNTIME_EDITION"):
        return asyncio.run(request(*params))

    # У Windows MCP SDK викликає shutil.which всередині asyncio. Agent Server
    # забороняє це навіть у циклі робочого потоку. Ізолюємо клієнт у процесі.
    worker = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", f"{__package__}.gateway"],
        cwd=COURSE_ROOT, timeout=60, input=json.dumps(params), capture_output=True, encoding="utf-8",
        env={**get_default_environment(), "HW4_REDIS_PORT": os.getenv("HW4_REDIS_PORT", "6384")},
    )
    if worker.returncode == 2:
        raise Blocked("Виклик MCP заблоковано.")
    if worker.returncode:
        raise RuntimeError("Помилка виконання клієнта MCP.")
    return decode_result(worker.stdout)


if __name__ == "__main__":
    try:
        json.dump(asyncio.run(request(*json.load(sys.stdin))), sys.stdout)
    except Blocked:
        raise SystemExit(2) from None
