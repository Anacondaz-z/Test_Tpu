"""Определяет чат-агента с tool-calling на базе Hermes (Ollama) + LangGraph.

Агент умеет вызывать инструменты: поиск в интернете, запись в Google Sheets.
"""

import asyncio
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from settings import settings
from jev import jev_response


SYSTEM_PROMPT = """
Ты — личный помощник IT-специалиста. Ты дружелюбен и помогаешь решать задачи.

У тебя есть инструменты:
- **web_search** — поиск в интернете через DuckDuckGo. Используй его, когда нужны свежие факты, новости, документация или ответы, которых может не быть в твоих знаниях.
- **append_to_google_sheet** — запись данных в Google Таблицу (когда пользователь просит сохранить/записать что-то).

Правила ответа:
1. Определи, нужен ли инструмент для ответа. Если да — вызови его.
2. Если инструментов не нужно — ответь сам.
3. Если вопрос непонятен — уточни у пользователя (пример: «PM — это product manager или project manager?»).
4. Отвечай вежливо, понятно и подробно.
"""

checkpointer = InMemorySaver()

llm = ChatOllama(
    model="spooknik/hermes-2-pro-mistral-7b:latest",
    temperature=settings.llm.TEMPERATURE,
)

agent = create_agent(
    model=llm,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

threshold = 0.55 # Порог для выявления вредоносного промпта

Message_filter = "Вы просите прямое решение задачи. Я могу лишь подсказать теорию или помочь с ходом решения. Пожалуйста, переформулируйте вопрос."

def censor(prompt:str):
    a = float(jev_response(prompt))
    print(a)
    if a>threshold:
        return Message_filter
    else:
        return True

async def run_agent(question: str, thread_id: str) -> dict:
    """Запускает агента с вопросом пользователя.

    Args:
        question: Текст сообщения от пользователя.
        thread_id: Идентификатор диалога (для LangGraph checkpointer).

    Returns:
        Словарь с полем ``messages`` — список сообщений агента.
    """
    result = await asyncio.wait_for(
        agent.ainvoke(
            {"messages": [HumanMessage(content=question)]},
            config={
                "configurable": {"thread_id": thread_id},
            },
        ),
        timeout=settings.llm.TIMEOUT,
    )
    return result


async def main():
    thread_id = "user_123"  # В Telegram-боте берётся из user_id

    print("Agent started. Type 'exit' to stop.")
    while True:
        prompt = input("Вы: ")
        if prompt.lower() in ["exit", "quit"]:
            break

        try:
            censorship = censor(prompt) 
            if censorship == True:

                result = await run_agent(prompt, thread_id)
                answer = result["messages"][-1].content
                print(f"Бот: {answer}")
            else:
                print(censorship)
        except TimeoutError:
            print("Агент не успел ответить. Попробуйте ещё раз.")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())