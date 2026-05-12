import logging
import pickle
import time
from enum import Enum
from random import choice
from typing import Callable, Any, Awaitable

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import dynamic_prompt, ModelRequest, wrap_tool_call, before_agent
from langchain.agents.middleware.types import _CallableWithStateAndRuntime, AgentMiddleware, wrap_model_call, \
    ModelResponse
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command
from openai import BaseModel
from pydantic import Field
import json, hashlib, asyncio

from config import settings
from prompt import *
from contextlib import asynccontextmanager
from langchain_mcp_adapters.client import MultiServerMCPClient

from schemas import Knowledge, AstralPhenomenaEnum
import redis.asyncio as redis_asyncio
from cache import RedisToolCallCache, CACHE_OP_TIMEOUT

logger = logging.getLogger(__name__)

# ==================== 全局状态 ====================
constellation_tools = []
miya_agent = None
_mcp_client = None  # 保持连接
_redis_client: redis_asyncio.Redis | None = None
tool_cache: RedisToolCallCache | None = None

MCP_CONFIG = {
    "constellation": {
        "transport": "streamable_http",
        "url": "https://dashscope.aliyuncs.com/api/v1/mcps/market-cmapi011529/mcp",
        "headers": {
            "Authorization": "Bearer sk-f4d45efb02ff4ef0972d4a64fc3c324f",
        },
    }
}

@asynccontextmanager
async def mcp_lifespan(app=None):
    global constellation_tools, miya_agent, _mcp_client, _redis_client, tool_cache

    # 初始化Redis
    _redis_client = redis_asyncio.from_url(
        settings.REDIS_URL,
        password=settings.REDIS_PASSWORD,
        decode_responses=False,
        health_check_interval=30,)
    try:
        await asyncio.wait_for(_redis_client.ping(), timeout=2.0)
        logger.info("redis connected")
    except Exception as e:
        logger.error(f"redis ping failed: {e}. Cache will degrade silently.")
    # mcp缓存工具类
    tool_cache = RedisToolCallCache(
        client=_redis_client,
        prefix=settings.TOOL_CACHE_PREFIX,
        ttl_seconds=settings.TOOL_CACHE_TTL,
        op_timeout=CACHE_OP_TIMEOUT,
    )
    # 初始化 MCP
    client = MultiServerMCPClient(MCP_CONFIG)
    _mcp_client = client
    constellation_tools = await client.get_tools()
    logger.info(f"MCP tools loaded: {len(constellation_tools)} tools")
    # 构造agent
    miya_agent = create_miya_agent()
    try:
        yield  # 保持连接直到应用关闭
    finally:
        try:
            if _redis_client is not None:
                await _redis_client.close()
                logger.info("redis closed")
        except Exception as e:
            logger.warning(f"redis close error: {e}")

# 默认的星象
DEFAULT_ASTRAL = AstralPhenomenaEnum.WIND_ELEMENT

class Context(BaseModel):
    astral: AstralPhenomenaEnum
    knowledge: Knowledge | None = Field(default=None)  # 知识库
    userPersona: str | None = Field(default=None)  # 用户画像
    horoscopeTips: str | None = Field(default=None)  # 星座运势
    systemPrompt: str | None = Field(default=None)  # 外部传入系统提示词

# 初始化模型配置
model = init_chat_model(
    model=settings.LLM_MODEL,
    model_provider=settings.LLM_PROVIDER,
    base_url=settings.LLM_BASE_URL,
    api_key=settings.LLM_API_KEY,
    extra_body={
        "thinking": {"type": "disabled"}, #  Manually disable deep thinking
    },
)

# ==================== Redis 工具调用缓存 ====================
@before_agent
def dynamic_replace_message(state: AgentState, runtime: Runtime) -> Any:
    context: Context = runtime.context
    # 获取用户最后一次发送的消息
    messages: list[HumanMessage] = state.get("messages")
    original_content = messages[-1].content

    # 存在对应的知识
    knowledge_text = ""
    if context.knowledge:
        knowledge_text = f"{context.knowledge.index}\r\n{context.knowledge.knowledge}"
    # 星座信息同样作为知识
    if context.horoscopeTips:
        if knowledge_text:
            knowledge_text += "\r\n星座分析结果\r\n" + context.horoscopeTips
        else:
            knowledge_text = context.horoscopeTips

    # 知识不存在
    if not knowledge_text:
        knowledge_text = "无"

    # 存在用户画像
    user_persona = "无"
    if context.userPersona:
        user_persona = context.userPersona

    # 构造新的消息文本
    wrapped_content = f"[参考知识]\r\n{knowledge_text}\r\n[用户画像]\r\n{user_persona}\r\n[用户提问]\r\n{original_content}"
    # 创建新的 HumanMessage 对象
    new_message = HumanMessage(content=wrapped_content)
    logger.info(f"new human message to model: {new_message}")
    # 更新消息列表
    new_messages = messages[:-1] + [new_message]
    return {"messages": new_messages}

@dynamic_prompt
def inject_prompt(request: ModelRequest) -> SystemMessage:
    context: Context = request.runtime.context
    if context.systemPrompt and context.systemPrompt.strip():
        return SystemMessage(content=context.systemPrompt)
    # 获取用户当前的星象枚举
    astral = context.astral
    if not astral:
        astral = DEFAULT_ASTRAL
    return SystemMessage(content=BASE_PROMPT.get(astral))

def _is_successful_result(result: ToolMessage | Command) -> bool:
    if isinstance(result, ToolMessage):
        if getattr(result, "status", None) == "error":
            return False
        content = result.content if isinstance(result.content, str) else ""
        if content == "tool call failed":
            return False
    return True

@wrap_tool_call
async def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    # 记录工具调用时间
    start_time = time.time()
    tool_name = request.tool_call["name"]
    tool_args = request.tool_call["args"]
    # 工具名称 + 参数
    logger.info(f"executing tool: {tool_name}")
    logger.info(f"arguments: {tool_args}")
    # 尝试从缓存中查询
    cache_key = tool_cache.make_key(tool_name, tool_args) if tool_cache else None
    # 查缓存(最多等 1s,超时/异常视为未命中)
    if cache_key is not None:
        cached = await tool_cache.get(cache_key)
        if cached is not None:
            logger.info(
                "tool cache HIT, name=%s, duration=%.4fs",
                tool_name, time.time() - start_time,
            )
            return cached

    try:
        result = await handler(request)
        logger.info("tool completed successfully, duration: {0:.2f}s".format(time.time() - start_time))
        # 添加缓存
        if cache_key is not None and _is_successful_result(result):
            await tool_cache.set(cache_key, result)
        return result
    except Exception as e:
        logger.error(f"tool failed: {tool_name}", exc_info=e)
        # 自定义错误异常
        return ToolMessage(
            content="tool call failed",
            tool_call_id=request.tool_call.get("id", ""),
        )

# 星座相关关键词
ZODIAC_SIGNS = [
    # 中文
    "白羊", "金牛", "双子", "巨蟹", "狮子", "处女",
    "天秤", "天蝎", "射手", "摩羯", "水瓶", "双鱼",
    # 英文
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

def _is_constellation_related(text: str) -> bool:
    # if not text:
    #     return False
    # lowered = text.lower()
    # return any(kw.lower() in lowered for kw in ZODIAC_SIGNS)
    # 返回False不提供工具给模型
    return False

@wrap_model_call
async def conditional_tools(
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
) -> ModelResponse:
    # 从后往前找最近一条HumanMessage
    last_user_msg = next(
        (m for m in reversed(request.messages) if isinstance(m, HumanMessage)),
        None,
    )
    user_text = ""
    if last_user_msg is not None:
        content = last_user_msg.content
        if isinstance(content, str):
            user_text = content
        elif isinstance(content, list):
            user_text = " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
    if not _is_constellation_related(user_text):
        logger.info("query not constellation-related, stripping tools")
        request.tools = []
    else:
        logger.info("query is constellation-related, keeping tools")
    return await handler(request)

def create_miya_agent():
    # 创建agent
    agent = create_agent(
        model,
        name="Miya-Agent",
        middleware=[inject_prompt],
        context_schema=Context
    )
    return agent
