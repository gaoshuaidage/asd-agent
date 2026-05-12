import json
import logging
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, AIMessageChunk, BaseMessage, AIMessage
from schemas import ChatRequest, ChatRole
import agent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["chat"])


# ──────────────────────────────────────────────
# SSE 事件格式化辅助函数
# ──────────────────────────────────────────────
def _sse_event(data: str, event: str = "message") -> str:
    event_data = {
        "event": event,
        "message_id": "",
        "conversation_id": "",
        "answer": data
    }
    payload = json.dumps(event_data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"

def _sse_done() -> str:
    return "event: done\ndata: {}\n\n"

def _sse_error(msg: str) -> str:
    payload = json.dumps({"error": msg}, ensure_ascii=False)
    return f"event: error\ndata: {payload}\n\n"

def create_messages(request: ChatRequest) -> list[BaseMessage]:
    messages = []
    for message in request.messages:
        if message.owner == ChatRole.AI:
            messages.append(AIMessage(content = message.text))
        elif message.owner == ChatRole.USER:
            messages.append(HumanMessage(content=message.text))
    return messages

async def _stream_agent(request: ChatRequest) -> AsyncGenerator[str, None]:
    astream = agent.miya_agent.astream(
        input={"messages": create_messages(request)},
        stream_mode="messages",
        context=agent.Context(
            astral=request.astral,
            knowledge=request.knowledge,
            userPersona=request.userPersona,
            horoscopeTips=request.horoscopeTips,
            systemPrompt=request.systemPrompt,
        ),
    )
    try:
        async for stream_data in astream:
            chunk, _metadata = stream_data
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                yield _sse_event(chunk.content, event="message")
        yield _sse_done()
    except Exception as e:
        logger.exception("agent stream error: %s", e)
        yield _sse_error(str(e))
    finally:
        await astream.aclose()  # 客户端断开或异常时，确保 astream 资源释放

# ──────────────────────────────────────────────
# 路由
# ──────────────────────────────────────────────
@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    logger.info(f"chat stream request: {request}")
    return StreamingResponse(
        _stream_agent(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # 关闭 Nginx 缓冲，保证实时推送
            "Connection": "keep-alive",
        },
    )
