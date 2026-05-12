import asyncio
import hashlib
import json
import logging
import pickle
from typing import Any

import redis.asyncio as redis_asyncio

logger = logging.getLogger(__name__)

# 缓存相关超时/TTL
CACHE_OP_TIMEOUT = 1.0  # get / set 最多等 1 秒

class RedisToolCallCache:
    def __init__(
        self,
        client: redis_asyncio.Redis,
        prefix: str = "MIYA:TOOL_CACHE:",
        ttl_seconds: int = 3600,
        op_timeout: float = CACHE_OP_TIMEOUT,
    ):
        self.client = client
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self.op_timeout = op_timeout

    @staticmethod
    def _hash_args(args: dict) -> str:
        try:
            normalized = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            normalized = repr(args)
        return hashlib.md5(normalized.encode("utf-8")).hexdigest()

    def make_key(self, tool_name: str, args: dict) -> str:
        return f"{self.prefix}{tool_name}:{self._hash_args(args)}"

    async def get(self, key: str) -> Any | None:
        try:
            raw = await asyncio.wait_for(self.client.get(key), timeout=self.op_timeout)
        except asyncio.TimeoutError:
            logger.warning(f"cache get timeout (>{self.op_timeout}s), bypass, key={key}")
            return None
        except Exception as e:
            logger.warning(f"cache get failed, bypass: {e}")
            return None

        if raw is None:
            return None
        try:
            return pickle.loads(raw)
        except Exception as e:
            logger.warning(f"cache deserialize failed, key={key}: {e}")
            return None

    async def set(self, key: str, value: Any) -> None:
        try:
            payload = pickle.dumps(value)
        except Exception as e:
            logger.warning(f"cache serialize failed, skip set: {e}")
            return
        try:
            await asyncio.wait_for(
                self.client.set(key, payload, ex=self.ttl_seconds),
                timeout=self.op_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(f"cache set timeout (>{self.op_timeout}s), skip, key={key}")
        except Exception as e:
            logger.warning(f"cache set failed, skip: {e}")