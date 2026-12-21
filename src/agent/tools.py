"""Инструменты (tools) для агента.

Здесь собираются функции, которые агент может вызывать самостоятельно:

- ``web_search`` — поиск в интернете (DuckDuckGo, без API-ключа);
- ``append_to_google_sheet`` — запись строк в Google Sheets (заготовка).

Агент использует их через ``create_agent(model=..., tools=[...])``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Настройки поиска
# ---------------------------------------------------------------------------

DDG_SEARCH_URL = "https://html.duckduckgo.com/html/"
DEFAULT_MAX_RESULTS = 5
REQUEST_TIMEOUT = 15.0


def _parse_ddg_results(html: str, max_results: int) -> list[dict[str, str]]:
    """Разбирает HTML выдачи DuckDuckGo в список результатов.

    Делает простой парсинг через ``httpx`` + регулярные выражения,
    чтобы не тянуть тяжёлые зависимости (bs4/lxml). Если появится
    ``duckduckgo-search`` — можно заменить на него.
    """
    import re

    results: list[dict[str, str]] = []

    # Ищем все ссылки результатов напрямую (без обёртки в блоки,
    # т.к. вложенные </div> ломают regex на блоки).
    link_pattern = re.compile(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        flags=re.DOTALL,
    )

    for match in link_pattern.finditer(html):
        url = match.group(1)
        title = re.sub(r"<[^>]+>", "", match.group(2)).strip()

        # Ищем сниппет рядом со ссылкой (в пределах ~500 символов после неё)
        search_area = html[match.end() : match.end() + 800]
        snippet_match = re.search(
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            search_area,
            flags=re.DOTALL,
        )
        snippet = ""
        if snippet_match:
            snippet = re.sub(r"<[^>]+>", "", snippet_match.group(1)).strip()

        results.append({"title": title, "url": url, "snippet": snippet})

        if len(results) >= max_results:
            break

    return results


async def _ddg_search(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    """Асинхронный запрос к DuckDuckGo HTML-выдаче."""
    try:
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; AgentBot/1.0)"},
        ) as client:
            resp = await client.post(
                DDG_SEARCH_URL,
                data={"q": query, "kl": "ru-ru"},  # русская локаль выдачи
            )
            resp.raise_for_status()
            return _parse_ddg_results(resp.text, max_results)
    except httpx.HTTPError as exc:
        logger.warning("DuckDuckGo search failed: %s", exc)
        return []


@tool
async def web_search(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> dict[str, Any]:
    """Ищет информацию в интернете через DuckDuckGo.

    Используй этот инструмент, когда нужно найти свежие новости, факты,
    документацию или ответы на вопросы, которых может не быть в модели.

    Args:
        query: Поисковый запрос (короткая строка).
        max_results: Максимальное число результатов (по умолчанию 5).

    Returns:
        Словарь с ключом ``results`` — список найденных страниц,
        каждая содержит ``title``, ``url`` и ``snippet``.
        Если ничего не найдено — пустой список.
    """
    results = await _ddg_search(query, max_results)
    return {"query": query, "results": results}


# ---------------------------------------------------------------------------
# Google Sheets (заготовка — понадобится gspread + сервисный аккаунт)
# ---------------------------------------------------------------------------

# @tool
# async def append_to_google_sheet(
#     spreadsheet_id: str,
#     sheet_name: str,
#     rows: list[list[str]],
# ) -> dict[str, Any]:
#     """Записывает строки в Google Таблицу.
#
#     Args:
#         spreadsheet_id: ID таблицы из URL (между /d/ и /edit).
#         sheet_name: Название листа (вкладки).
#         rows: Список строк, каждая — список ячеек.
#
#     Returns:
#         {"updated": len(rows)} при успехе или {"error": "..."}.
#     """
#     import gspread
#     from google.oauth2.service_account import Credentials
#
#     creds = Credentials.from_service_account_file(
#         "service_account.json",
#         scopes=["https://www.googleapis.com/auth/spreadsheets"],
#     )
#     gc = gspread.authorize(creds)
#
#     sheet = gc.open_by_key(spreadsheet_id).worksheet(sheet_name)
#     sheet.append_rows(rows, value_input_option="USER_ENTERED")
#     return {"updated": len(rows)}


# ---------------------------------------------------------------------------
# Список всех инструментов для агента
# ---------------------------------------------------------------------------

ALL_TOOLS: list[Any] = [web_search]


def get_tools(names: list[str] | None = None) -> list[Any]:
    """Возвращает список tools по именам (или все, если names=None).

    Удобно для выбора инструментов в зависимости от контекста.
    """
    if names is None:
        return ALL_TOOLS
    mapping = {t.name: t for t in ALL_TOOLS}
    selected = []
    for name in names:
        if name not in mapping:
            logger.warning("Tool '%s' not found, skipping.", name)
            continue
        selected.append(mapping[name])
    return selected


if __name__ == "__main__":
    # Быстрая проверка: uv run python -m agent.tools "что такое LangGraph"
    import sys

    async def _test() -> None:
        q = sys.argv[1] if len(sys.argv) > 1 else "hermes mistral 7b"
        result = await web_search.ainvoke({"query": q})
        print(f"Запрос: {result['query']}")
        for i, r in enumerate(result["results"], 1):
            print(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet'][:120]}...")

    asyncio.run(_test())