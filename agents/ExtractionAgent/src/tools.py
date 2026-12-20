import asyncio
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin
from uuid import uuid4

import httpx
from bs4 import BeautifulSoup

from .executor import resolve_path, validate_json_list
from .schemas import JsonListConfig, ValidationReport


@dataclass(frozen=True)
class ResponseArtifact:
    url: str
    status: int
    content_type: str
    body: str
    method: str = "GET"


def _preview(value: Any, depth: int = 0) -> Any:
    """Keep JSON previews bounded even when records contain long descriptions."""
    if depth >= 4 and isinstance(value, (dict, list)):
        return f"<{type(value).__name__}: {len(value)} entries>"
    if isinstance(value, dict):
        result = {key: _preview(item, depth + 1) for key, item in list(value.items())[:20]}
        encoded = json.dumps(result, ensure_ascii=False)
        return result if len(encoded) <= 2500 else {"truncated_json": encoded[:2500]}
    if isinstance(value, list):
        return [_preview(item, depth + 1) for item in value[:2]]
    return value[:400] if isinstance(value, str) else value


class ExtractionTools:
    """One instance per investigation. The caller owns and closes the HTTP client."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        max_body_bytes: int = 2_000_000,
        max_artifacts: int = 32,
    ):
        if max_body_bytes < 1 or max_artifacts < 1:
            raise ValueError("Artifact limits must be positive")
        self.client = client
        self.max_body_bytes = max_body_bytes
        self.max_artifacts = max_artifacts
        self._artifacts: dict[str, ResponseArtifact] = {}

    def _store(self, artifact: ResponseArtifact) -> str:
        if len(self._artifacts) >= self.max_artifacts:
            raise ValueError("Investigation artifact limit reached")
        if len(artifact.body.encode("utf-8")) > self.max_body_bytes:
            raise ValueError("Response exceeds the artifact size limit")
        response_id = uuid4().hex
        self._artifacts[response_id] = artifact
        return response_id

    def _get(self, response_id: str) -> ResponseArtifact:
        if response_id not in self._artifacts:
            raise ValueError("Unknown response_id for this investigation")
        return self._artifacts[response_id]

    async def _fetch(
        self, url: str, params: dict[str, str | int] | None = None
    ) -> str:
        if httpx.URL(url).scheme not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are supported")
        async with asyncio.timeout(30):
            async with self.client.stream(
                "GET", url, params=params, follow_redirects=True
            ) as response:
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > self.max_body_bytes:
                        raise ValueError("HTTP response exceeds the size limit")
                text = body.decode(response.encoding or "utf-8", errors="replace")
                return self._store(ResponseArtifact(
                    url=str(response.url),
                    status=response.status_code,
                    content_type=response.headers.get("content-type", ""),
                    body=text,
                ))

    def _html_summary(self, response_id: str) -> dict[str, Any]:
        artifact = self._get(response_id)
        soup = BeautifulSoup(artifact.body, "html.parser")
        json_ld = []
        errors = []
        for script in soup.select('script[type="application/ld+json"]')[:2]:
            try:
                json_ld.append(_preview(json.loads(script.get_text())))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON-LD: {exc.msg}")
        links = [
            {"url": urljoin(artifact.url, a["href"]),
             "text": a.get_text(" ", strip=True)[:160]}
            for a in soup.select("a[href]")[:40]
        ]
        scripts = [urljoin(artifact.url, s["src"])
                   for s in soup.select("script[src]")[:20]]
        title = soup.title.get_text(" ", strip=True) if soup.title else None
        for element in soup.select("script, style, noscript"):
            element.decompose()
        return {
            "response_id": response_id,
            "url": artifact.url,
            "status": artifact.status,
            "content_type": artifact.content_type,
            "title": title,
            "text_preview": soup.get_text(" ", strip=True)[:3000],
            "links": links,
            "scripts": scripts,
            "json_ld": json_ld,
            "errors": errors,
        }

    async def inspect_http_page(self, url: str) -> dict[str, Any]:
        """Fetch a public HTML page and inspect links, text, scripts and JSON-LD."""
        response_id = await self._fetch(url)
        artifact = self._get(response_id)
        if "html" not in artifact.content_type.lower():
            raise ValueError("Expected HTML; use inspect_json_url for JSON endpoints")
        return self._html_summary(response_id)

    async def inspect_json_url(self, url: str) -> dict[str, Any]:
        """Fetch a public GET JSON endpoint and return a bounded preview."""
        response_id = await self._fetch(url)
        return self.inspect_json_response(response_id)

    def inspect_json_response(
        self, response_id: str, path: list[str] | None = None
    ) -> dict[str, Any]:
        """Inspect a stored JSON response, optionally following object keys."""
        artifact = self._get(response_id)
        value = resolve_path(json.loads(artifact.body), path or [])
        return {
            "response_id": response_id,
            "url": artifact.url,
            "method": artifact.method,
            "status": artifact.status,
            "path": path or [],
            "type": type(value).__name__,
            "count": len(value) if isinstance(value, (list, dict)) else None,
            "preview": _preview(value),
        }

    def test_selector(
        self, response_id: str, selector: str, attribute: str | None = None
    ) -> dict[str, Any]:
        """Test a CSS selector against stored HTML, returning at most five samples."""
        soup = BeautifulSoup(self._get(response_id).body, "html.parser")
        elements = soup.select(selector)
        return {
            "count": len(elements),
            "samples": [
                _preview(element.get(attribute) if attribute
                         else element.get_text(" ", strip=True))
                for element in elements[:5]
            ],
        }

    async def validate_json_config(self, source_config: JsonListConfig) -> dict[str, Any]:
        """Refetch a GET JSON list and validate IDs/titles; not pagination or details."""
        try:
            response_id = await self._fetch(
                str(source_config.api_url), source_config.query_params
            )
            payload = json.loads(self._get(response_id).body)
            report = validate_json_list(payload, source_config)
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            return ValidationReport(valid=False, errors=[str(exc)]).model_dump()
        return {**report.model_dump(), "response_id": response_id}

    async def inspect_browser_page(
        self, url: str, ready_selector: str | None = None, observe_seconds: float = 3
    ) -> dict[str, Any]:
        """Render a public page and capture up to ten JSON Fetch/XHR responses.

        Requires the browser extra and Chromium. No clicks, login or CAPTCHA bypass.
        The observation window is bounded and does not guarantee complete coverage.
        """
        if httpx.URL(url).scheme not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are supported")
        if not 0 <= observe_seconds <= 10:
            raise ValueError("observe_seconds must be between 0 and 10")
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Install extractionagent[browser] and run playwright install chromium"
            ) from exc

        captured = []
        errors: list[str] = []
        async with asyncio.timeout(60):
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=True)
                try:
                    page = await browser.new_page()
                    page.set_default_timeout(15_000)

                    def capture(response):
                        if (
                            len(captured) < 10
                            and response.request.resource_type in {"xhr", "fetch"}
                            and "json" in response.headers.get("content-type", "").lower()
                        ):
                            captured.append(response)

                    page.on("response", capture)
                    navigation = await page.goto(url, wait_until="domcontentloaded")
                    if navigation is not None and navigation.status >= 400:
                        raise ValueError(f"Browser navigation HTTP {navigation.status}")
                    if ready_selector:
                        await page.locator(ready_selector).first.wait_for(state="visible")
                    await asyncio.sleep(observe_seconds)
                    page.remove_listener("response", capture)
                    dom_id = self._store(ResponseArtifact(
                        url=page.url,
                        status=navigation.status if navigation else 200,
                        content_type="text/html",
                        body=await page.content(),
                    ))
                    observations = []
                    for response in captured:
                        try:
                            length = response.headers.get("content-length")
                            if length and int(length) > self.max_body_bytes:
                                raise ValueError("Browser JSON response exceeds the size limit")
                            async with asyncio.timeout(5):
                                body = await response.body()
                            if len(body) > self.max_body_bytes:
                                raise ValueError("Browser JSON response exceeds the size limit")
                            response_id = self._store(ResponseArtifact(
                                url=response.url, status=response.status,
                                content_type=response.headers.get("content-type", ""),
                                body=body.decode("utf-8", errors="replace"),
                                method=response.request.method,
                            ))
                            summary = self.inspect_json_response(response_id)
                            summary.pop("preview")
                            observations.append(summary)
                        except Exception as exc:
                            errors.append(f"{response.url}: {type(exc).__name__}: {exc}"[:500])
                    return {
                        "page": self._html_summary(dom_id),
                        "json_responses": observations,
                        "capture_errors": errors,
                        "capture_limit": 10,
                    }
                finally:
                    await browser.close()

    def as_langchain_tools(self) -> list:
        """Expose methods as tools while retaining one shared artifact store."""
        from langchain_core.tools import StructuredTool

        asynchronous = [self.inspect_http_page, self.inspect_json_url,
                        self.inspect_browser_page, self.validate_json_config]
        synchronous = [self.inspect_json_response, self.test_selector]
        return [StructuredTool.from_function(coroutine=fn) for fn in asynchronous] + [
            StructuredTool.from_function(func=fn) for fn in synchronous
        ]
