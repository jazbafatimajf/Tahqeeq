"""Unit tests for OpenAlex authentication fallback and secret masking."""

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.services.paper_sources import OPENALEX_URL, PaperSourceClient, _mask_secret, request_with_retry


@pytest.mark.asyncio
async def test_openalex_uses_api_key_over_mailto():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"results": []})

    settings = Settings(
        openalex_api_key="super-secret-oa-key",
        openalex_mailto="user@example.com",
    )
    client_wrapper = PaperSourceClient(settings)
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, headers=client_wrapper.headers) as client:
        await client_wrapper._search_openalex(client, "memory", 5)

    assert captured["headers"].get("authorization") == "Bearer super-secret-oa-key"
    assert "mailto" not in captured["params"]
    assert "api_key" not in captured["params"]
    assert "mailto:" not in captured["headers"].get("user-agent", "")


@pytest.mark.asyncio
async def test_openalex_falls_back_to_mailto_when_no_api_key():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"results": []})

    settings = Settings(
        openalex_api_key="",
        openalex_mailto="fallback@example.com",
    )
    client_wrapper = PaperSourceClient(settings)
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, headers=client_wrapper.headers) as client:
        await client_wrapper._search_openalex(client, "memory", 5)

    assert "authorization" not in captured["headers"]
    assert captured["params"].get("mailto") == "fallback@example.com"


@pytest.mark.asyncio
async def test_openalex_sends_neither_when_both_unset():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"results": []})

    settings = Settings(openalex_api_key="", openalex_mailto="")
    client_wrapper = PaperSourceClient(settings)
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, headers=client_wrapper.headers) as client:
        await client_wrapper._search_openalex(client, "memory", 5)

    assert "authorization" not in captured["headers"]
    assert "mailto" not in captured["params"]


@pytest.mark.asyncio
async def test_openalex_error_masks_api_key():
    secret = "my-secret-openalex-key-123"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": f"Invalid key {secret}"})

    settings = Settings(openalex_api_key=secret, openalex_mailto="")
    client_wrapper = PaperSourceClient(settings)
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, headers=client_wrapper.headers) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await request_with_retry(
                client,
                "GET",
                OPENALEX_URL,
                params={"search": "test", "api_key": secret},
                max_attempts=1,
                secret=secret,
            )

    err_str = str(exc_info.value)
    assert secret not in err_str
    assert "api_key=***" in err_str
    assert secret not in str(exc_info.value.request.url)
    assert _mask_secret(f"Bearer {secret}", secret) == "Bearer ***"
