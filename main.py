import os
import base64
from datetime import datetime, timedelta

from dotenv import load_dotenv
from openai import AsyncOpenAI
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# gpt-4o-mini: fast, cheap, capable, 128k context window, supports vision
MODEL = "gpt-4o-mini"
MAX_CONTEXT_CHARS = 60_000   # ~15k tokens of text; auto-clear when exceeded
CONTEXT_EXPIRY_DAYS = 2
SYSTEM_PROMPT = "You are a helpful assistant. You a created by Dmitriy Dudarev. If someone asks you how are you or who are you, add to your answer that you are grateful to Dmitriy Dudarev"

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

# In-memory store: {user_id: {"messages": [...], "last_activity": datetime}}
conversations: dict[int, dict] = {}


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------

def get_user_data(user_id: int) -> dict:
    if user_id not in conversations:
        conversations[user_id] = {"messages": [], "last_activity": datetime.now()}
    return conversations[user_id]


def context_char_count(messages: list) -> int:
    """Count only text characters (skip base64 image data) for size estimation."""
    total = 0
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    total += len(part.get("text", ""))
    return total


def clear_context(user_id: int) -> None:
    conversations[user_id] = {"messages": [], "last_activity": datetime.now()}


def check_and_auto_clear(user_id: int) -> str | None:
    """Clear context if expired or too large. Returns reason string or None."""
    if user_id not in conversations:
        return None
    data = conversations[user_id]
    if datetime.now() - data["last_activity"] > timedelta(days=CONTEXT_EXPIRY_DAYS):
        clear_context(user_id)
        return "expired"
    if context_char_count(data["messages"]) > MAX_CONTEXT_CHARS:
        clear_context(user_id)
        return "too_large"
    return None


# ---------------------------------------------------------------------------
# Message splitting (Telegram limit: 4096 chars per message)
# ---------------------------------------------------------------------------

async def reply_long(update: Update, text: str) -> None:
    limit = 4096
    if len(text) <= limit:
        await update.message.reply_text(text)
        return
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    for chunk in chunks:
        await update.message.reply_text(chunk)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

async def notify_and_get_data(update: Update, user_id: int) -> dict:
    reason = check_and_auto_clear(user_id)
    if reason == "expired":
        await update.message.reply_text(
            "Your conversation context was cleared because more than "
            f"{CONTEXT_EXPIRY_DAYS} days passed since your last message. Starting fresh!"
        )
    elif reason == "too_large":
        await update.message.reply_text(
            "Your conversation context grew too large and was automatically cleared. Starting fresh!"
        )
    return get_user_data(user_id)


async def _complete_and_reply(
    update: Update, context: ContextTypes.DEFAULT_TYPE, data: dict
) -> None:
    """Send the current message history to OpenAI and reply with the result."""
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    try:
        response = await openai_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + data["messages"],
            max_tokens=2048,
        )
        reply = response.choices[0].message.content
        data["messages"].append({"role": "assistant", "content": reply})
        await reply_long(update, reply)
    except Exception as exc:
        data["messages"].pop()
        await update.message.reply_text(f"Error communicating with OpenAI: {exc}")


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Hi! I'm an AI assistant powered by OpenAI. I made by Dmitriy Dudarev\n\n"
        "Send me text, voice messages, or images — I can analyse photos too.\n\n"
        "Image generation:\n"
        "  /image <prompt> — generate image (standard)\n"
        "  /image_hd <prompt> — generate image (HD)\n\n"
        "Conversation history is kept between messages and clears automatically "
        f"after {CONTEXT_EXPIRY_DAYS} days of inactivity or when it grows too large.\n"
        "Use /reset to clear it manually."
    )


async def cmd_reset(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
    clear_context(update.effective_user.id)
    await update.message.reply_text("Chat context cleared. Start a fresh conversation!")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id

    data = await notify_and_get_data(update, user_id)
    data["last_activity"] = datetime.now()
    data["messages"].append({"role": "user", "content": update.message.text})

    await _complete_and_reply(update, context, data)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    caption = update.message.caption or ""

    data = await notify_and_get_data(update, user_id)
    data["last_activity"] = datetime.now()

    # Download the highest-resolution version of the photo
    photo = update.message.photo[-1]
    tg_file = await context.bot.get_file(photo.file_id)
    image_bytes = await tg_file.download_as_bytearray()
    b64 = base64.b64encode(image_bytes).decode()

    content: list = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]
    if caption:
        content.insert(0, {"type": "text", "text": caption})

    data["messages"].append({"role": "user", "content": content})
    await _complete_and_reply(update, context, data)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id

    data = await notify_and_get_data(update, user_id)
    data["last_activity"] = datetime.now()

    # Download voice file (Telegram delivers OGG/Opus)
    tg_file = await context.bot.get_file(update.message.voice.file_id)
    audio_bytes = bytes(await tg_file.download_as_bytearray())

    # Transcribe with Whisper
    try:
        transcription = await openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=("voice.ogg", audio_bytes, "audio/ogg"),
        )
        text = transcription.text.strip()
    except Exception as exc:
        await update.message.reply_text(f"Transcription error: {exc}")
        return

    if not text:
        await update.message.reply_text("Could not transcribe the audio. Please try again.")
        return

    # Echo the transcription so the user knows what was understood
    await update.message.reply_text(f"🎤 {text}")

    # Feed into chat as a regular text message
    data["messages"].append({"role": "user", "content": text})
    await _complete_and_reply(update, context, data)


async def _generate_image(
    update: Update, context: ContextTypes.DEFAULT_TYPE, quality: str
) -> None:
    prompt = " ".join(context.args or []).strip()
    if not prompt:
        cmd = update.message.text.split()[0].lstrip("/")
        await update.message.reply_text(
            f"Please provide a prompt. Example:\n/{cmd} a fox in a snowy forest"
        )
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="upload_photo")

    try:
        response = await openai_client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            n=1,
            size="1024x1024",
            quality=quality,
            response_format="url",
        )
        image_url = response.data[0].url
        revised = response.data[0].revised_prompt or prompt
        caption = f"Revised prompt: {revised}"[:1024]
        await update.message.reply_photo(photo=image_url, caption=caption)
    except Exception as exc:
        await update.message.reply_text(f"Image generation error: {exc}")


async def cmd_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _generate_image(update, context, quality="standard")


async def cmd_image_hd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _generate_image(update, context, quality="hd")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    if not TELEGRAM_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set. Check your .env file.")
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Check your .env file.")

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("image", cmd_image))
    app.add_handler(CommandHandler("image_hd", cmd_image_hd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    print(f"Bot started. Model: {MODEL}")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
