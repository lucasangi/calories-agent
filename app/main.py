import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.agent import graph_builder
from app.schemas import ChatRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncPostgresSaver.from_conn_string(
        os.environ["DATABASE_URL"]
    ) as checkpointer:
        await checkpointer.setup()
        app.state.graph = graph_builder.compile(checkpointer=checkpointer)
        yield


app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest):
    config = {"configurable": {"thread_id": request.thread_id}}

    result = await app.state.graph.ainvoke(
        {"messages": [{"role": "user", "content": request.message}]},
        config=config
    )

    return {"message": result["messages"][-1].content}
