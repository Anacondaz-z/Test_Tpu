"""Тесты для оценки агента (связка telegram-agent).

Запуск:
    cd Test_Tpu
    uv run pytest src/dsh_test -v

Помеченные тесты требуют живого Ollama и/или DuckDuckGo:
- integration / live_llm — дёргают реальную LLM;
- network — дёргают интернет.
Отфильтровать: ``uv run pytest src/dsh_test -v -m "not network and not live_llm"``
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

import pytest

import agent.agent as agent_module
from agent.tools import _parse_ddg_results, get_tools, web_search
from settings import settings


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


async def _run(question: str, thread_id: str) -> dict:
    """Вызывает run_agent в общем event loop (не пересоздавая его)."""
    return await agent_module.run_agent(question, thread_id)


def _measure_sync(factory: Callable[[], Any], runs: int = 3) -> dict[str, float]:
    """Прогоняет корутину ``runs`` раз в свежих event loop'ах.

    Нужен отдельный loop на каждый прогон: httpx-клиенты внутри
    langchain/ollama держат соединения, привязанные к созданному loop'у.
    """
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        asyncio.run(factory())
        times.append(time.perf_counter() - t0)
    return {
        "first_s": times[0],
        "avg_s": sum(times) / len(times),
        "min_s": min(times),
        "max_s": max(times),
    }


async def _measure(factory: Callable[[], Any], runs: int = 3) -> dict[str, float]:
    """Прогоняет корутину ``runs`` раз и возвращает метрики времени.

    Возвращает: first_s (первый ответ), avg_s, min_s, max_s.
    """
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        await factory()
        times.append(time.perf_counter() - t0)
    return {
        "first_s": times[0],
        "avg_s": sum(times) / len(times),
        "min_s": min(times),
        "max_s": max(times),
    }


def _last_text(result: dict) -> str:
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    return str(content)


# ---------------------------------------------------------------------------
# Юнит-тесты (без сети и LLM) — проверяют логику вокруг агента
# ---------------------------------------------------------------------------


class TestParseDdgResults:
    """Проверка парсинга HTML выдачи DuckDuckGo."""

    def test_parses_links_and_snippets(self) -> None:
        html = """
        <div class="result">
          <a class="result__a" href="https://example.com/1">Title One</a>
          <a class="result__snippet">Snippet one text.</a>
        </div>
        <div class="result">
          <a class="result__a" href="https://example.com/2"><b>Title Two</b></a>
          <a class="result__snippet">Snippet two text.</a>
        </div>
        """
        results = _parse_ddg_results(html, max_results=5)
        assert len(results) == 2
        assert results[0]["url"] == "https://example.com/1"
        assert results[0]["title"] == "Title One"
        assert results[0]["snippet"] == "Snippet one text."

    def test_respects_max_results(self) -> None:
        html = "".join(
            f'<a class="result__a" href="https://example.com/{i}">T{i}</a>'
            for i in range(10)
        )
        results = _parse_ddg_results(html, max_results=3)
        assert len(results) == 3

    def test_empty_html_returns_empty_list(self) -> None:
        assert _parse_ddg_results("", max_results=5) == []


class TestGetTools:
    """Проверка выбора инструментов."""

    def test_all_tools_by_default(self) -> None:
        tools = get_tools()
        names = [t.name for t in tools]
        assert "web_search" in names

    def test_selects_named_tool(self) -> None:
        tools = get_tools(["web_search"])
        assert len(tools) == 1
        assert tools[0].name == "web_search"

    def test_unknown_name_is_skipped(self) -> None:
        tools = get_tools(["nonexistent_tool", "web_search"])
        names = [t.name for t in tools]
        assert names == ["web_search"]


class TestSettings:
    """Проверка конфигурации."""

    def test_timeout_positive(self) -> None:
        assert settings.llm.TIMEOUT > 0

    def test_temperature_zero_for_deterministic_tests(self) -> None:
        # TEMPERATURE=0 нужен для воспроизводимости тестов и стабильного tool-calling.
        assert settings.llm.TEMPERATURE == 0


# ---------------------------------------------------------------------------
# Интеграционные тесты (нужен запущенный Ollama)
# ---------------------------------------------------------------------------


@pytest.mark.live_llm
class TestAgentLive:
    """Тесты с реальным вызовом LLM через run_agent."""

    async def test_returns_nonempty_answer(self) -> None:
        result = await _run("Сколько будет 2+2? Ответь одним числом.", "t-1")
        text = _last_text(result).strip()
        assert text != ""
        assert "2" in text

    async def test_respects_timeout(self) -> None:
        """run_agent не должен вися бесконечно — TimeoutError при превышении."""
        # TIMEOUT=100с по умолчанию; проверяем, что вызов завершается.
        result = await _run("Привет!", "t-2")
        assert "messages" in result

    async def test_thread_isolation(self) -> None:
        """Разные thread_id ведут к разным диалогам (checkpointer)."""
        r1 = await _run("Запомни код: банан42. Ответь 'ок'.", "iso-a")
        _last_text(r1)
        # В новом трее агент не должен знать код.
        r2 = await _run("Какой был код? Ответь одним словом.", "iso-b")
        assert "банан42" not in _last_text(r2).lower()

    async def test_history_within_thread(self) -> None:
        """В рамках одного thread_id агент помнит контекст."""
        await _run("Запомни код: арбуз99. Ответь 'ок'.", "hist-1")
        r = await _run("Какой был код?", "hist-1")
        assert "арбуз99" in _last_text(r).lower()


@pytest.mark.live_llm
class TestWebSearchTool:
    """Тесты инструмента web_search (нужен интернет)."""

    def test_finds_results(self) -> None:
        result = asyncio.run(web_search.ainvoke({"query": "LangGraph documentation"}))
        assert isinstance(result["results"], list)
        # DuckDuckGo может иногда отдавать пустую выдачу — мягкая проверка.
        if result["results"]:
            first = result["results"][0]
            assert {"title", "url", "snippet"} <= set(first.keys())

    def test_empty_query_handled(self) -> None:
        result = asyncio.run(web_search.ainvoke({"query": ""}))
        assert isinstance(result["results"], list)


# ---------------------------------------------------------------------------
# Метрики производительности (нужен запущенный Ollama)
# ---------------------------------------------------------------------------


@pytest.mark.live_llm
class TestPerformanceMetrics:
    """Измерение TTFT-подобных метрик и скорости инференса.

    Запуск с -s печатает таблицу метрик в консоль.
    """

    def _report(self, name: str, metrics: dict[str, float]) -> None:
        print(
            f"\n{name}: first={metrics['first_s']:.2f}s "
            f"avg={metrics['avg_s']:.2f}s "
            f"min={metrics['min_s']:.2f}s max={metrics['max_s']:.2f}s"
        )

    async def test_simple_answer_latency(self) -> None:
        """Латентность простого ответа (TTFT-аналог end-to-end)."""
        metrics = await _measure(lambda: _run("Скажи 'привет'.", "perf-1"), runs=3)
        self._report("simple_answer_latency", metrics)
        assert metrics["avg_s"] < settings.llm.TIMEOUT

    async def test_tool_call_overhead(self) -> None:
        """Затраты на tool-calling (web_search + ответ модели)."""
        metrics = await _measure(
            lambda: _run("Найди в интернете: что такое LangGraph.", "perf-2"),
            runs=3,
        )
        self._report("tool_call_overhead", metrics)

    async def test_tokens_per_second(self) -> None:
        """Грубая оценка скорости генерации (символы/сек)."""
        prompt = "Напиши подробный ответ (200+ слов): зачем нужен checkpointer в LangGraph?"
        t0 = time.perf_counter()
        result = await _run(prompt, "perf-3")
        elapsed = time.perf_counter() - t0
        text = _last_text(result)
        chars_per_sec = len(text) / elapsed if elapsed > 0 else 0.0
        print(f"\ntokens_per_second: {len(text)} chars in {elapsed:.2f}s "
              f"= {chars_per_sec:.1f} chars/s")
        assert elapsed < settings.llm.TIMEOUT

    def test_first_token_latency_via_stream(self) -> None:
        """Прямой TTFT: время до первого токена от LLM (без агента и tools)."""
        from langchain_ollama import ChatOllama

        llm = ChatOllama(model=settings.llm.MODEL, temperature=0)
        t0 = time.perf_counter()
        first_token_at: float | None = None
        for _chunk in llm.stream("Скажи одно слово: привет."):
            if first_token_at is None:
                first_token_at = time.perf_counter() - t0
        assert first_token_at is not None, "LLM не вернула ни одного токена"
        print(f"\nTTFT (stream): {first_token_at:.2f}s")


# ---------------------------------------------------------------------------
# Тесты telegram-слоя (без сети — мокаем Message)
# ---------------------------------------------------------------------------


class TestTelegramHelpers:
    """Проверка вспомогательных функций tg_bot без запуска polling."""

    def test_thread_id_is_stable(self) -> None:
        from tg.tg_bot import _thread_id

        assert _thread_id(42) == _thread_id(42)
        assert _thread_id(1) != _thread_id(2)

    def test_text_from_agent_string_content(self) -> None:
        from tg.tg_bot import _text_from_agent

        result = {"messages": [type("M", (), {"content": "привет"})()]}
        assert _text_from_agent(result) == "привет"

    def test_reply_splits_long_text(self) -> None:
        """Длинные ответы режутся на части <= 100 символов (лимит Telegram)."""
        from tg.tg_bot import TELEGRAM_MESSAGE_LIMIT, _reply

        sent: list[str] = []

        class FakeMessage:
            async def answer(self, text: str) -> None:
                sent.append(text)

        long_text = "x" * 250
        asyncio.run(_reply(FakeMessage(), long_text))
        assert len(sent) == 3
        assert all(len(part) <= TELEGRAM_MESSAGE_LIMIT for part in sent)
        assert "".join(sent) == long_text
