"""Receive Telegram voice notes and pass them to the classifier server."""

import logging
import os

import httpx
from telegram import Update
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

LOGGER = logging.getLogger(__name__)
UPLOAD_LIMIT = 20 * 1024 * 1024


async def start(update: Update, _context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(
        "Пришлите голосовое сообщение на русском. Я распознаю речь "
        "и определю, похоже ли сообщение на спам или кликбейт."
    )


async def classify_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    voice = message.voice
    if voice.file_size and voice.file_size > UPLOAD_LIMIT:
        await message.reply_text("Отправьте голосовое размером до 20 МБ.")
        return
    try:
        file = await context.bot.get_file(voice.file_id)
        audio = bytes(await file.download_as_bytearray())
        response = await context.application.bot_data["classifier"].post(
            "/classify", files={"audio": ("voice.ogg", audio, "audio/ogg")}
        )
        if response.status_code in (413, 422):
            await message.reply_text(response.json()["detail"])
            return
        response.raise_for_status()
        result = response.json()
    except (TelegramError, httpx.HTTPError, ValueError, KeyError) as error:
        LOGGER.warning("Voice processing failed: %s", type(error).__name__)
        await message.reply_text("Не удалось обработать сообщение.")
        return
    prefix = f"Класс: {result['category']}\nРасшифровка: "
    await message.reply_text(prefix + result["transcript"][:4000])
    LOGGER.info("Voice classified successfully: %s", result["label"])


async def setup(application):
    url = os.getenv("CLASSIFIER_URL", "http://127.0.0.1:8000")
    application.bot_data["classifier"] = httpx.AsyncClient(
        base_url=url, timeout=180
    )
    LOGGER.info("Telegram bot is connected: @%s", application.bot.username)


async def shutdown(application):
    await application.bot_data["classifier"].aclose()


async def report_error(_update, context):
    LOGGER.error("Telegram update failed: %s", type(context.error).__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN before starting the bot.")
    app = (
        Application.builder()
        .token(token)
        .post_init(setup)
        .post_shutdown(shutdown)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.VOICE, classify_voice))
    app.add_error_handler(report_error)
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
