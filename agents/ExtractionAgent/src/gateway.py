import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from openai import APIConnectionError, APIStatusError, APITimeoutError

from inference_gateway.gateway import InferenceGateway

from .config import config
from .extract import create_graph
from .schemas import InspectPageRequest
from .tools import ExtractionTools

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(timeout=30) as client:
        app.state.http_client = client
        app.state.inference_gateway = InferenceGateway()
        try:
            yield
        finally:
            await app.state.inference_gateway.aclose()


app = FastAPI(lifespan=lifespan)


@app.post("/inspect_page/")
async def inspect_page(
    body: InspectPageRequest,
    request: Request,
):
    tools = ExtractionTools(request.app.state.http_client)
    graph = create_graph(request.app.state.inference_gateway, tools)

    try:
        async with asyncio.timeout(config.investigation_timeout_s):
            result = await graph.ainvoke(
                {"messages": [HumanMessage(
                    content=(
                        f"Исследуй карьерный сайт {body.url}. "
                        "Найди источник списка вакансий и проверь правила извлечения. "
                        "В ответе укажи наблюдения, результат проверки и ограничения."
                    ),
                )]},
                config={"recursion_limit": config.recursion_limit},
            )
        messages = result["messages"]
        return {
            "url": str(body.url),
            "answer": messages[-1].content,
            "llm_calls": sum(isinstance(m, AIMessage) for m in messages),
            "tool_calls": sum(
                len(m.tool_calls) for m in messages if isinstance(m, AIMessage)
            ),
        }
    except GraphRecursionError as exc:
        raise HTTPException(
            status_code=422, detail="Агент достиг лимита шагов исследования",
        ) from exc
    except (APITimeoutError, TimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=504, detail="Истекло время ожидания модели или исследования",
        ) from exc
    except (APIConnectionError, APIStatusError) as exc:
        raise HTTPException(
            status_code=502, detail="Ошибка обращения к inference-серверу",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Сайт вернул HTTP {exc.response.status_code}",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail="Не удалось загрузить страницу",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
