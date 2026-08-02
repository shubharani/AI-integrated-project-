import logging

import redis
from redis.exceptions import RedisError

from app.config import Settings, settings

logger = logging.getLogger(__name__)


class RedisService:
    """Reusable Redis-backed cache service.

    This class is intentionally infrastructure-focused and independent from
    business rules so it can be composed by multiple services (RAG, memory,
    agents, etc.) without coupling domain logic to Redis details.
    """

    def __init__(self, app_settings: Settings | None = None) -> None:
        """Create a RedisService.

        Args:
            app_settings: Optional injected application settings. If omitted,
                the shared app settings instance is used.
        """
        self._settings = app_settings or settings
        self._client: redis.Redis[str] | None = None

    def get(self, key: str) -> str | None:
        """Return the cached value for a key, or ``None`` when unavailable."""
        client = self._get_client()
        if client is None:
            return None

        try:
            return client.get(key)
        except RedisError:
            logger.exception("redis.get_failed", extra={"key": key})
            return None

    def set(self, key: str, value: str, ttl: int = 3600) -> None:
        """Store a key-value pair with an optional TTL in seconds."""
        client = self._get_client()
        if client is None:
            return

        try:
            client.set(name=key, value=value, ex=ttl)
        except RedisError:
            logger.exception(
                "redis.set_failed",
                extra={"key": key, "ttl": ttl},
            )

    def delete(self, key: str) -> None:
        """Delete a key from cache if it exists."""
        client = self._get_client()
        if client is None:
            return

        try:
            client.delete(key)
        except RedisError:
            logger.exception("redis.delete_failed", extra={"key": key})

    def exists(self, key: str) -> bool:
        """Return ``True`` when a key exists in cache, else ``False``."""
        client = self._get_client()
        if client is None:
            return False

        try:
            return bool(client.exists(key))
        except RedisError:
            logger.exception("redis.exists_failed", extra={"key": key})
            return False

    def clear(self) -> None:
        """Remove all keys from the configured Redis database."""
        client = self._get_client()
        if client is None:
            return

        try:
            client.flushdb()
        except RedisError:
            logger.exception("redis.clear_failed")

    def _get_client(self) -> redis.Redis[str] | None:
        """Build and memoize the Redis client lazily.

        Returns ``None`` when client creation fails.
        """
        if self._client is not None:
            return self._client

        try:
            redis_url = self._settings.REDIS_URL
            decode_responses = self._settings.REDIS_DECODE_RESPONSES
            socket_timeout = self._settings.REDIS_SOCKET_TIMEOUT
            connect_timeout = self._settings.REDIS_SOCKET_CONNECT_TIMEOUT

            if redis_url:
                self._client = redis.Redis.from_url(
                    redis_url,
                    decode_responses=decode_responses,
                    socket_timeout=socket_timeout,
                    socket_connect_timeout=connect_timeout,
                )
            else:
                self._client = redis.Redis(
                    host=self._settings.REDIS_HOST,
                    port=self._settings.REDIS_PORT,
                    db=self._settings.REDIS_DB,
                    password=self._settings.REDIS_PASSWORD or None,
                    decode_responses=decode_responses,
                    socket_timeout=socket_timeout,
                    socket_connect_timeout=connect_timeout,
                )

            return self._client
        except (RedisError, ValueError):
            logger.exception("redis.client_init_failed")
            return None