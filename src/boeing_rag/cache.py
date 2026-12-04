from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from boeing_rag.config import Settings

try:
    import redis
except ImportError:  # pragma: no cover
    redis = None


logger = logging.getLogger(__name__)


class ResponseCache:
    def __init__(self, settings: Settings) -> None:
        self.ttl_seconds = max(settings.query_cache_ttl_seconds, 1)
        self.client = None
        if not settings.redis_url or redis is None:
            return
        try:
            client = redis.Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=0.3,
                socket_timeout=0.3,
                decode_responses=True,
            )
            client.ping()
            self.client = client
        except Exception as exc:
            logger.warning(
                "Redis unavailable (%s); query cache disabled",
                type(exc).__name__,
            )

    @staticmethod
    def make_key(
        question: str,
        filters: dict[str, Any],
        top_k: int | None,
    ) -> str:
        payload = json.dumps(
            {
                "question": question,
                "filters": filters,
                "top_k": top_k,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"rag:query:{digest}"

    def get(self, key: str) -> dict[str, Any] | None:
        if self.client is None:
            return None
        try:
            value = self.client.get(key)
            return json.loads(value) if value else None
        except Exception:
            logger.exception("Redis query cache read failed")
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.client is None:
            return
        try:
            self.client.setex(
                key,
                self.ttl_seconds,
                json.dumps(value, ensure_ascii=False),
            )
        except Exception:
            logger.exception("Redis query cache write failed")
