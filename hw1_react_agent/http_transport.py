"""Скасовувані HTTP-запити інструментів у межах одного запуску."""

from contextlib import asynccontextmanager
from contextvars import ContextVar

import httpx


_client: ContextVar[httpx.AsyncClient | None] = ContextVar("travel_http_client", default=None)


@asynccontextmanager
async def tool_http_session(transport: httpx.AsyncBaseTransport | None = None):
    current = _client.get()
    if transport is None and current is not None:
        yield current
        return
    async with httpx.AsyncClient(transport=transport, follow_redirects=True) as client:
        token = _client.set(client)
        try:
            yield client
        finally:
            _client.reset(token)


async def send_json(request: httpx.Request, *, timeout: float) -> dict:
    async with tool_http_session() as client:
        request.extensions["timeout"] = httpx.Timeout(timeout).as_dict()
        response = await client.send(request)
        response.raise_for_status()
        return response.json()
