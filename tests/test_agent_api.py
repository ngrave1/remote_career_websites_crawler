"""Exercise API -> graph -> real Gateway -> scripted model -> HTTP tools offline."""

import asyncio
import json
import unittest
from contextlib import AsyncExitStack
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from openai import APIConnectionError

from agents.ExtractionAgent.src.gateway import app, config


class ScriptedModel:
    def __init__(self):
        self.calls = []
        self.tools = []
        self.mode = "normal"

    def bind_tools(self, tools):
        self.tools = tools
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.mode == "unavailable":
            raise APIConnectionError(request=httpx.Request("POST", "http://llm.test/v1"))
        if self.mode == "slow":
            await asyncio.sleep(1)
        if isinstance(messages[-1], HumanMessage) or self.mode == "loop":
            return AIMessage(content="", tool_calls=[{
                "name": "inspect_json_url",
                "args": {"url": "https://example.test/api/jobs"},
                "id": "fetch-list",
            }])
        if messages[-1].tool_call_id == "fetch-list":
            observation = json.loads(messages[-1].content)
            return AIMessage(content="", tool_calls=[{
                "name": "inspect_json_response",
                "args": {
                    "response_id": observation["response_id"],
                    "path": ["data", "items"],
                },
                "id": "inspect-list",
            }])
        return AIMessage(content="Найдена 1 вакансия. Пагинация не проверена.")


class AgentApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = AsyncExitStack()
        await self.stack.__aenter__()
        await self.stack.enter_async_context(app.router.lifespan_context(app))
        self.gateway = app.state.inference_gateway
        self.model = ScriptedModel()
        self.gateway.llm = self.model
        self.site_requests = []

        def site(request):
            self.site_requests.append(request)
            return httpx.Response(200, json={
                "data": {"items": [{"id": 42, "name": "ML Engineer"}]},
            })

        site_client = await self.stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.MockTransport(site))
        )
        app.state.http_client = site_client
        self.api = await self.stack.enter_async_context(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://api.test",
        ))

    async def asyncTearDown(self):
        await self.stack.aclose()

    async def test_graph_calls_gateway_and_returns_tool_results_to_model(self):
        response = await self.api.post(
            "/inspect_page/", json={"url": "https://example.test/careers"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["llm_calls"], 3)
        self.assertEqual(result["tool_calls"], 2)
        self.assertIn("1 вакансия", result["answer"])
        self.assertEqual(len(self.site_requests), 1)
        self.assertIsInstance(self.model.calls[0][0], SystemMessage)
        self.assertIsInstance(self.model.calls[0][1], HumanMessage)
        self.assertIsInstance(self.model.calls[1][-1], ToolMessage)
        self.assertEqual(len(self.model.tools), 6)

    async def test_concurrent_requests_share_gateway_but_not_artifacts(self):
        responses = await asyncio.gather(*[
            self.api.post("/inspect_page/", json={"url": "https://example.test/careers"})
            for _ in range(2)
        ])
        self.assertTrue(all(r.status_code == 200 for r in responses))
        self.assertIs(app.state.inference_gateway, self.gateway)
        identifiers = {
            json.loads(messages[-1].content)["response_id"]
            for messages in self.model.calls
            if isinstance(messages[-1], ToolMessage)
            and messages[-1].tool_call_id == "fetch-list"
        }
        self.assertEqual(len(identifiers), 2)

    async def test_invalid_input_does_not_call_llm(self):
        response = await self.api.post("/inspect_page/", json={"url": "invalid"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.model.calls, [])

    async def test_recursion_limit_has_explicit_http_error(self):
        self.model.mode = "loop"
        with patch.object(config, "recursion_limit", 2):
            response = await self.api.post(
                "/inspect_page/", json={"url": "https://example.test/careers"}
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("лимита шагов", response.json()["detail"])

    async def test_inference_connection_error_becomes_502(self):
        self.model.mode = "unavailable"
        with self.assertLogs("inference_gateway.gateway", level="ERROR"):
            response = await self.api.post(
                "/inspect_page/", json={"url": "https://example.test/careers"}
            )
        self.assertEqual(response.status_code, 502)

    async def test_total_timeout_becomes_504_and_gateway_remains_usable(self):
        self.gateway.queue = asyncio.Semaphore(1)
        self.model.mode = "slow"
        with patch.object(config, "investigation_timeout_s", 0.01):
            response = await self.api.post(
                "/inspect_page/", json={"url": "https://example.test/careers"}
            )
        self.assertEqual(response.status_code, 504)
        self.model.mode = "normal"
        response = await asyncio.wait_for(
            self.api.post(
                "/inspect_page/", json={"url": "https://example.test/careers"}
            ),
            timeout=1,
        )
        self.assertEqual(response.status_code, 200)

    async def test_lifespan_closes_inference_transports(self):
        await self.stack.aclose()
        self.assertTrue(self.gateway._http_async_client.is_closed)
        self.assertTrue(self.gateway._http_client.is_closed)


if __name__ == "__main__":
    unittest.main()
