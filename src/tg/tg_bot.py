"""Простой Telegram-бот: /start, /ping и сообщения уходят в run_agent.

Положи файл в Allsee_Bot_Rep и запускай из корня проекта:
    uv run python tg_bot.py

Токен: переменная TELEGRAM_BOT_TOKEN или вставь его в TOKEN ниже.
Нужны aiogram 3 и уже существующий агент (Qdrant, .env с ключами LLM).
"""

from __future__ import annotations

import asyncio
import logging
import os
from uuid import uuid4

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from agent.react_agent import run_agent

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "7882286658:AAFkrB2UVvBnKRs3wIv1mHEJt0nOdlwgVJc")
TELEGRAM_MESSAGE_LIMIT = 100

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

dp = Dispatcher()
_threads: dict[int, str] = {}


def _thread_id(user_id: int) -> str:
    if user_id not in _threads:
        _threads[user_id] = str(user_id)
    return _threads[user_id]


def _text_from_agent(result: dict) -> str:
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    return str(content)


async def _reply(message: Message, text: str) -> None:
    if not text.strip():
        await message.answer("Агент вернул пустой ответ.")
        return
    for start in range(0, len(text), TELEGRAM_MESSAGE_LIMIT):
        await message.answer(text[start : start + TELEGRAM_MESSAGE_LIMIT])


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот Allsee.\n"
        "Напиши вопрос — я спрошу агента.\n\n"
        "/ping — проверить, что бот жив\n"
        "/reset — начать диалог заново"
    )


@dp.message(Command("ping"))
async def cmd_ping(message: Message) -> None:
    await message.answer("pong")


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    if message.from_user is None:
        return
    _threads[message.from_user.id] = f"{message.from_user.id}-{uuid4()}"
    await message.answer("Диалог сброшен.")


@dp.message(F.text)
async def handle_text(message: Message) -> None:
    if message.from_user is None or not message.text:
        return

    await message.bot.send_chat_action(
        chat_id=message.chat.id,
        action=ChatAction.TYPING,
    )

    try:
        result = await run_agent(message.text, _thread_id(message.from_user.id))
        await _reply(message, _text_from_agent(result))
    except TimeoutError:
        await message.answer("Агент не успел ответить. Попробуйте ещё раз.")
    except Exception:
        logger.exception("Agent call failed")
        await message.answer("Не получилось получить ответ. Попробуйте позже.")


async def main() -> None:
    bot = Bot(token=TOKEN)
    logger.info("Telegram bot started (polling)")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
