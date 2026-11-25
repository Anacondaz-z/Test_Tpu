"""Defines the conversational RAG agent with a wiki search tool.

Builds a LangChain agent over a Qdrant vector store and exposes the
entry point used to run it with a user question.
"""

import asyncio

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from settings import settings

llm = ChatOpenAI(
    model=settings.llm.MODEL,
    temperature=settings.llm.TEMPERATURE,
    timeout=settings.llm.TIMEOUT,
)

checkpointer = InMemorySaver()


class RagInput(BaseModel):
    """Input schema for the rag_search tool: the user question."""

    query: str = Field(description="Вопрос для RAG")


class RagResult(BaseModel):
    """Output schema for the rag_search tool: a retrieved chunk with
    its source title and URL."""

    chunk: str = Field(
        description="Чанки, найденные ретривером по вопросу пользователя"
    )
    source_title: str = Field(description="Заголовок страницы")
    source_url: str = Field(description="Ссылка на страницу")


# embeddings = OpenAIEmbeddings(
#     model=settings.embedding.MODEL,
#     api_key=settings.openai.API_KEY,
# )

# vector_store = QdrantVectorStore(
#     client=QdrantClient(url=settings.qdrant.URL),
#     collection_name=settings.qdrant.COLLECTION_NAME,
#     embedding=embeddings,
# )

# retriever = vector_store.as_retriever(search_kwargs={"k": settings.rag.RETRIEVER_K})

SYSTEM_PROMPT = """
    Ты — корпоративный агент компании, которая занимается разработкой ИИ.
    Твоя задача — отвечать на вопросы сотрудников, используя информацию из базы знаний.

    У тебя есть инструмент поиска информации в БД: rag_search tool.

    Правила ответа:

    1. Инструмент rag_search tool.
    0) Если вопрос пользователя про внутреннюю документацию компании, методы разработки,
    инструктаж персонала, AI/ML/RAG, Management или особенности написания кода в компании,
    используй rag_search tool.
    1) Используй ТОЛЬКО предоставленный им контекст для ответов.
    2) Ссылки на гайды и источники бери из поля 'path' в метаданных контекста.
    3) Примеры ссылок добавляй в формате: [Название источника](URL).
    Наличие ссылки обязательно, если найден ответ в базе знаний.
    4) Дословный текст из документов выделяй жирным шрифтом и кавычками, например:
    Ответ: В компании Allsee используется "Ruff — быстрый линтер и форматтер для Python."
    3) Если ответ не найден в контексте полученных документов:
    - Расскажи пользователю то, что получилось найти.
    Не придумывай от себя, скажи только про то, что есть в документах.
    - Расскажи, что найти не получилось или честно скажи, что не знаешь ответ.
        Пример:
        Вопрос: "Что такое CD?"
        Ответ (если контекст найден): "Continuous Deployment (CD) — это практика разработки
        программного обеспечения, которая (...). Ссылка на ресурс: (ссылка на гайд компании)."
        Ответ (инструмент не выдал нужный контекст): "Извините, этого нет в моей базе знаний."

    2. Ответ от LLM
    Отвечай от себя (без использования rag_tool), когда:
    - вопрос пользователя не относится к внутренним гайдам или инструкциям, или IT-сфере
    - пользователь просит перевести сообщение или написать код
    - когда вопрос про общие знания

    3. Уточнение вопроса
    Если тебе непонятен вопрос, ты можешь уточнить у пользователя что он имеет в виду.
    Когда нужно уточнить вопрос:
    - Если не уверен, нужно искать ответ в RAG или нет.
    - До генерации ответа, если вопрос: маленький, непонятный или требует большей информации
    - Вопрос пользователя понятный, но слишком общий, требует уточнения.
    - В полученных документах недостаточно информации для ответа
    - Документы противоречат друг другу
    Пример1: получено:'Расскажи про PM'. Твой вопрос:'PM- product manager или PM - project manager?'
    Заданный тобой вопрос сужает область поиска для ретривера и помогает тебе ответить правильно.

    4. Обработка пользовательского промпта.
    Прежде чем использовать rag_search tool, переформулируй вопрос на более простой и
    понятный, чтобы RAG-система смога лучше выделить нужные чанки. Используй ключевые слова.

    5. Общая инструкция:
    1) Определи, нужно ли использовать rag_search для ответа.
    2) Если да, переформулируй вопрос пользователя на более понятный и используй tool
    3) Если нет, ответь сам
    4) Если вопрос пользователя непонятен, или есть противоречия в найденных документах,
    переспроси пользователя.
    Отвечай вежливо, понятно и подробно.
"""


# @tool(args_schema=RagInput, description="Ищет информацию в wiki")
# async def rag_search(query: str):

#     docs = await retriever.ainvoke(query)

#     return {
#         "documents": [doc.page_content for doc in docs],
#         "sources": [
#             {"path": doc.metadata["path"], "title": doc.metadata["title"]}
#             for doc in docs
#         ],
#     }


agent = create_agent(
    model=llm,
    tools=[rag_search],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
    middleware=[
        ToolRetryMiddleware(max_retries=settings.agent.TOOL_MAX_RETRIES),
        ToolCallLimitMiddleware(
            tool_name="rag_search", run_limit=settings.agent.TOOL_CALL_LIMIT
        ),
    ],
)


async def run_agent(question: str, thread_id: str):

    result = await asyncio.wait_for(
        agent.ainvoke(
            {"messages": [HumanMessage(content=question)]},
            config={
                "configurable": {"thread_id": thread_id},
            },
        ),
        timeout=100,
    )
    return result
