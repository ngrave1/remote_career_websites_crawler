import asyncio
import logging
import httpx

from time import perf_counter
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from .config import config

logger = logging.getLogger(__name__)

class InferenceGateway:
    def __init__(self):

        self.queue = asyncio.Semaphore(config.concurrency)
        self._http_client = httpx.Client()
        self._http_async_client = httpx.AsyncClient()

        self.llm = ChatOpenAI(
            base_url=config.base_url,
            api_key="local",
            model=config.model,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
            max_retries=0,
            use_responses_api=False,
            http_client=self._http_client,
            http_async_client=self._http_async_client,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False,
                },
            }
        )
    
    async def generate(
            self,
            messages: list[BaseMessage],
            task_name: str,
            tools: list[BaseTool] | None,
    ):
        queued_at = perf_counter()
        try:
            await asyncio.wait_for(
                self.queue.acquire(),
                timeout=config.queue_timeout_s
            )
        except TimeoutError:
            logger.warning(
                "inference_queue_timeout task=%s",
                task_name,
            )
            raise

        started_at = perf_counter()
            
        try:
            model = (
                self.llm.bind_tools(tools)
                if tools
                else self.llm
            )
            async with asyncio.timeout(
                config.request_timeout_s
            ):
                answer = await model.ainvoke(messages)

            logger.info(
                "inference_success task=%s "
                "queue_s=%.3f request_s=%.3f usage=%s",
                task_name,
                started_at - queued_at,
                perf_counter() - started_at,
                answer.usage_metadata,
            )
            return answer
        
        except asyncio.CancelledError:
            logger.info("inference_cancelled task=%s", task_name)
            raise
        except Exception:
            logger.exception(
                "inference_failed task=%s request_s=%.3f",
                task_name,
                perf_counter() - started_at,
            )
            raise
        
        finally:
            self.queue.release()

    async def aclose(self):
        """Close the HTTP transports owned by this gateway at application shutdown."""
        try:
            await self._http_async_client.aclose()
        finally:
            self._http_client.close()
