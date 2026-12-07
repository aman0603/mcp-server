"""API key authentication and tenant isolation helpers."""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, status

from backend.config import Settings, get_settings

API_KEY_HEADER = "X-API-Key"
PUBLIC_PATHS = ("/health", "/docs", "/redoc", "/openapi.json")


class AuthenticationError(HTTPException):
    """Raised when a request is missing or carries an invalid API key."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)


class AuthorizationError(HTTPException):
    """Raised when a request is authenticated but not allowed to act."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=status.HTTP_403_FORBIDDEN, detail=detail)


def resolve_tenant(api_key: str | None, settings: Settings | None = None) -> str:
    """Resolve the tenant for an API key.

    When authentication is disabled every request runs under the default tenant.
    Unknown or missing keys raise 401 so callers cannot silently share a tenant.
    """
    cfg = settings or get_settings()
    if not cfg.auth_enabled:
        return cfg.default_tenant_id

    if not api_key:
        raise AuthenticationError("Missing API key")

    configured: dict[str, str] = cfg.api_keys or {}
    for known_key, tenant_id in configured.items():
        if hmac.compare_digest(known_key, api_key):
            return tenant_id

    raise AuthenticationError("Invalid API key")


def request_tenant(request: Request, settings: Settings | None = None) -> str:
    """Return the tenant bound to the request by the auth middleware."""
    cfg = settings or get_settings()
    tenant = getattr(request.state, "tenant_id", None)
    if tenant:
        return str(tenant)
    if not cfg.auth_enabled:
        return cfg.default_tenant_id
    raise AuthenticationError("Missing API key")


def is_public_path(path: str) -> bool:
    """Return True when a request path must stay reachable without credentials."""
    return path in PUBLIC_PATHS or path.startswith("/docs") or path.startswith("/redoc")
