"""Offline tests: no inference server, browser installation or external network."""

import asyncio
import unittest

import httpx

from agents.ExtractionAgent.src.executor import validate_json_list
from agents.ExtractionAgent.src.schemas import JsonListConfig
from agents.ExtractionAgent.src.tools import ExtractionTools


HTML = """<!doctype html><html><head><title>Careers</title>
<script src="/app.js"></script>
<script type="application/ld+json">{"@type":"JobPosting","title":"ML Engineer"}</script>
<script>secret_script_text</script></head><body>
<a class="job" href="/jobs/42">ML Engineer</a></body></html>"""
PAYLOAD = {"data": {"items": [{"id": 42, "name": "ML Engineer"}]}}


class ExtractionToolsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []

        def handler(request):
            self.requests.append(request)
            if request.url.path == "/start":
                return httpx.Response(302, headers={"location": "/careers/"})
            if request.url.path == "/careers/":
                return httpx.Response(200, text=HTML, headers={"content-type": "text/html"})
            if request.url.path == "/api":
                return httpx.Response(200, json=PAYLOAD)
            if request.url.path == "/broken-json":
                return httpx.Response(200, text="{broken", headers={"content-type": "application/json"})
            return httpx.Response(404)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.tools = ExtractionTools(self.client)
        self.config = JsonListConfig(
            api_url="https://example.test/api", items_path=["data", "items"],
            id_field="id", title_field="name", query_params={"limit": 11},
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_html_redirect_json_ld_and_selector(self):
        result = await self.tools.inspect_http_page("https://example.test/start")
        self.assertEqual(result["url"], "https://example.test/careers/")
        self.assertEqual(result["links"][0]["url"], "https://example.test/jobs/42")
        self.assertEqual(result["json_ld"][0]["title"], "ML Engineer")
        self.assertNotIn("secret_script_text", result["text_preview"])
        matches = self.tools.test_selector(result["response_id"], "a.job", "href")
        self.assertEqual(matches, {"count": 1, "samples": ["/jobs/42"]})

    async def test_stored_json_can_be_inspected_without_refetching(self):
        result = await self.tools.inspect_json_url("https://example.test/api")
        nested = self.tools.inspect_json_response(result["response_id"], ["data", "items"])
        self.assertEqual(nested["type"], "list")
        self.assertEqual(nested["count"], 1)
        self.assertEqual(len(self.requests), 1)

    async def test_validation_replays_query_params(self):
        report = await self.tools.validate_json_config(self.config)
        self.assertTrue(report["valid"])
        self.assertEqual(report["records_checked"], 1)
        self.assertEqual(self.requests[-1].url.params["limit"], "11")

    async def test_http_and_invalid_json_errors_are_visible(self):
        with self.assertRaises(httpx.HTTPStatusError):
            await self.tools.inspect_http_page("https://example.test/missing")
        config = self.config.model_copy(update={"api_url": "https://example.test/broken-json"})
        report = await self.tools.validate_json_config(config)
        self.assertFalse(report["valid"])
        self.assertTrue(report["errors"])

    async def test_response_and_artifact_limits(self):
        small = ExtractionTools(self.client, max_body_bytes=10)
        with self.assertRaisesRegex(ValueError, "size limit"):
            await small.inspect_http_page("https://example.test/careers/")
        one = ExtractionTools(self.client, max_artifacts=1)
        await one.inspect_json_url("https://example.test/api")
        with self.assertRaisesRegex(ValueError, "artifact limit"):
            await one.inspect_json_url("https://example.test/api")

    async def test_artifacts_are_scoped_to_investigation(self):
        result = await self.tools.inspect_json_url("https://example.test/api")
        other = ExtractionTools(self.client)
        with self.assertRaisesRegex(ValueError, "Unknown response_id"):
            other.inspect_json_response(result["response_id"])

    async def test_cancellation_is_not_converted_to_validation_failure(self):
        async def cancelled(*args, **kwargs):
            raise asyncio.CancelledError
        self.tools._fetch = cancelled
        with self.assertRaises(asyncio.CancelledError):
            await self.tools.validate_json_config(self.config)

    async def test_tool_schemas_can_be_bound_by_langchain(self):
        tools = self.tools.as_langchain_tools()
        self.assertEqual(len(tools), 6)
        validate = next(tool for tool in tools if tool.name == "validate_json_config")
        result = await validate.ainvoke({"source_config": self.config.model_dump(mode="json")})
        self.assertTrue(result["valid"])

    async def test_browser_arguments_checked_before_launch(self):
        with self.assertRaises(ValueError):
            await self.tools.inspect_browser_page("file:///tmp/example.html")
        with self.assertRaises(ValueError):
            await self.tools.inspect_browser_page("https://example.test", observe_seconds=11)

    def test_bad_mappings_and_duplicate_ids_are_rejected(self):
        for payload in [
            {}, {"data": {"items": {}}}, {"data": {"items": []}},
            {"data": {"items": [{"id": True, "name": "ML"}]}},
            {"data": {"items": [{"id": 1, "name": " "}]}},
            {"data": {"items": [{"id": 1, "name": "A"}, {"id": 1, "name": "B"}]}},
        ]:
            with self.subTest(payload=payload):
                report = validate_json_list(payload, self.config)
                self.assertFalse(report.valid)
                self.assertTrue(report.errors)


if __name__ == "__main__":
    unittest.main()
