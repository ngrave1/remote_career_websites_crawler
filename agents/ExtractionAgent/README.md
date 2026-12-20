# ExtractionAgent: инструменты исследования источников

Первичная реализация инструментов и ограниченного цикла исследования в LangGraph.
Структура существующих каталогов сохранена. При установке пакет `src` доступен
под именем `extraction_agent` благодаря настройкам сборки в `pyproject.toml`.

## Установка

Из корня репозитория:

```bash
uv sync --package extractionagent
```

Для браузерного инструмента дополнительно:

```bash
uv sync --package extractionagent --extra browser
uv run --package extractionagent --extra browser playwright install chromium
```

При запуске примеров с браузером также передавайте `--extra browser` в `uv run`,
чтобы uv сохранил необязательную зависимость в окружении.

## Использование

Запускайте Python в окружении пакета через `uv run --package extractionagent python`.
Пример кода приложения (URL замените на реальный карьерный сайт):

```python
import asyncio
import httpx
from extraction_agent.tools import ExtractionTools
from extraction_agent.schemas import JsonListConfig


async def main():
    async with httpx.AsyncClient(timeout=30) as client:
        tools = ExtractionTools(client)
        page = await tools.inspect_http_page("https://example.com/careers")
        print(page)

        # Для JS-страницы при установленном browser extra:
        # browser = await tools.inspect_browser_page("https://example.com/careers")
        # for response in browser["json_responses"]:
        #     print(response)
        #     print(tools.inspect_json_response(response["response_id"]))

        # Конфигурация строится по наблюдаемому запросу и реальному JSON:
        # source = JsonListConfig(
        #     api_url="https://example.com/api/jobs",
        #     items_path=["data", "items"], id_field="id", title_field="name",
        # )
        # print(await tools.validate_json_config(source))


asyncio.run(main())
```

## HTTP API агента

Запустите vLLM отдельно. Его OpenAI API по умолчанию ожидается на
`http://localhost:8000/v1`, имя модели — `home-llm`.
Из корня репозитория запустите агентский API на другом порту:

```bash
uv run --package extractionagent --env-file .env uvicorn extraction_agent.gateway:app --host 127.0.0.1 --port 8001
```

Для использования Chromium установите его по инструкции выше и добавьте
`--extra browser` к команде `uv run`.

Пример запроса в bash:

```bash
curl http://127.0.0.1:8001/inspect_page/ \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://career.rwb.ru"}'
```

В PowerShell:

```powershell
$body = @{ url = "https://career.rwb.ru" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/inspect_page/" -ContentType "application/json" -Body $body
```

Последовательность обработки: endpoint создаёт `ExtractionTools` и граф на запрос,
граф вызывает общий `InferenceGateway`, LLM выбирает инструменты, `ToolNode`
исполняет их и возвращает наблюдения модели. Если tool calls отсутствуют, граф
завершается. Gateway и HTTP-клиент создаются в lifespan один раз на процесс,
закрываются при завершении приложения. Не запускайте несколько workers, если
нужно сохранить единый процессный semaphore для всех запросов.

Ответ содержит `url`, `answer` (финальное содержимое сообщения LLM), `llm_calls`
и `tool_calls`. Это сообщение модели, а не проверенный `InvestigationResult`:
программное условие обязательной успешной валидации ещё не реализовано.
Полные артефакты и история не сохраняются после запроса.

`AGENTS_RECURSION_LIMIT` (по умолчанию 10) ограничивает шаги графа;
`AGENTS_INVESTIGATION_TIMEOUT_S` (по умолчанию 300) — время всего исследования.
Ограничение шагов не является отдельным бюджетом количества tool calls, поскольку
модель может запросить несколько инструментов за шаг.
Настройки vLLM задаются через `INFERENCE_BASE_URL`, `INFERENCE_MODEL` и остальные
поля `InferenceConfig`. Явный `--env-file .env` загружает переменные из корня и при
установке пакетов в окружение.

Коды ошибок: 422 — неверный вход, конфигурация или превышение шагов;
502 — недоступность/ошибка inference-сервера или HTTP-источника;
504 — таймаут исследования, ожидания Gateway либо запроса.
Текущий API предназначен для локального запуска; авторизация и проверка разрешённых
сетевых адресов для внешних клиентов не реализованы.

## Доступные операции

- `inspect_http_page(url)` — HTML: заголовок, фрагмент текста, ссылки, скрипты,
  JSON-LD и ID полного ответа. Ссылки разрешаются относительно конечного URL
  после redirect. HTML `<base>` пока не учитывается.
- `inspect_json_url(url)` — GET JSON с сохранением ответа и кратким примером.
- `inspect_json_response(response_id, path)` — просмотр уже полученного JSON.
  `path=["data", "items"]` проходит только по ключам объектов; для массивов
  возвращаются первые две записи. Нового сетевого запроса нет.
- `test_selector(response_id, selector, attribute)` — число CSS-совпадений и
  первые пять значений текста либо атрибута. Относительные атрибуты `href`
  возвращаются как есть.
- `inspect_browser_page(url, ready_selector, observe_seconds)` — Chromium:
  отрисованный DOM и сводки до десяти JSON-ответов Fetch/XHR. Их содержимое
  просматривается отдельно через `inspect_json_response`. При ошибке захвата
  возвращается `capture_errors`. Поле `method` отличает GET от POST.
- `validate_json_config(source_config)` — новый GET-запрос с query-параметрами,
  проверка списка, ID и названий первых двадцати записей. Пустой список не
  подтверждает конфигурацию. Пагинация, детали и полнота списка не проверяются.

`as_langchain_tools()` возвращает шесть `StructuredTool` для `bind_tools` или
`ToolNode`. Все они используют одно хранилище текущего экземпляра. В аргументе
проверки используется имя `source_config`: имя `config` зарезервировано LangChain.
Сам метод не вызывает модель и не запускает агентский цикл.

## Ограничения

Полные ответы хранятся в памяти экземпляра (не в messages): до 32 артефактов
по 2 MB UTF-8. Создавайте экземпляр на исследование и освобождайте его после
завершения. Ничего не сохраняется на диск автоматически.

HTTP-загрузка ограничена по размеру декодированного тела и общим сроком 30 секунд.
Браузерная операция ограничена 60 секундами, окно наблюдения — от 0 до 10 секунд.
Окно может пропустить поздние запросы; нет автоматических кликов, прокрутки,
авторизации и обхода CAPTCHA. GET-проверка не умеет воспроизводить POST, cookies
браузера и заголовки авторизации. Для таких источников пока нужен `needs_review`.

Размер сохраняемого browser body проверяется, но Playwright получает тело целиком
до проверки, если сервер не прислал Content-Length. Это не жёсткий лимит памяти
самого Chromium. Браузерные URL и DOM не являются доверенными инструкциями.

Используйте инструменты на разрешённом списке источников, соблюдая robots.txt,
условия сайта и ограничения частоты. Самостоятельного планировщика запросов,
автоматической проверки robots.txt и ограничения доменов в этой версии нет.

Ошибки HTTP и неверных селекторов видимы вызывающему коду. Проверка конфигурации
возвращает `valid=False` при ожидаемых ошибках сети/данных. Отмена не подавляется.

## Офлайн-проверки

Из корня после установки зависимостей:

```bash
python -m unittest discover -s tests -p test_extraction_tools.py -v
python -m unittest discover -s tests -p test_agent_api.py -v
```

Тесты используют HTTPX MockTransport и подменённую модель, не обращаясь к сайтам,
GPU или браузеру. API-тесты проходят через реальный граф и InferenceGateway.
Проверку реального Chromium и реального API нужно выполнять отдельно.
