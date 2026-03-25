import os
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, filters, ContextTypes
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool
from app.agent import graph_builder


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Olá! Sou seu assistente nutricional.\n"
        "Me diga o que você comeu e eu calculo as calorias!"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    thread_id = str(update.effective_user.id)
    user_message = update.message.text

    config = {"configurable": {"thread_id": thread_id}}

    result = await context.bot_data["graph"].ainvoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )

    response = result["messages"][-1].content
    await update.message.reply_text(response)


async def post_init(application):
    pool = AsyncConnectionPool(
        conninfo=os.environ["DATABASE_URL"],
        open=False,
    )
    await pool.open()

    checkpointer = AsyncPostgresSaver(pool)

    application.bot_data["pool"] = pool
    application.bot_data["graph"] = graph_builder.compile(
        checkpointer=checkpointer
    )


async def post_shutdown(application):
    pool = application.bot_data.get("pool")
    if pool:
        await pool.close()


def main():
    app = ApplicationBuilder().token(os.environ["TELEGRAM_BOT_TOKEN"]).post_init(post_init).post_shutdown(post_shutdown).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT &~ filters.COMMAND, handle_message))

    print("Bot do Telegram inicializado!")
    app.run_polling()

if __name__ == "__main__":
    main()