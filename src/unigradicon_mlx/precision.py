"""Precision tiers and MLX buffer-cache helpers for uniGradICON / multiGradICON."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

type Precision = Literal["source-fp32", "fast-fp16"]

PRECISION_TIERS: Final[tuple[Precision, ...]] = ("source-fp32", "fast-fp16")
_CACHE_LIMIT_ENV: Final = "MEDMLX_MLX_CACHE_LIMIT_MB"
_MIB: Final = 1024 * 1024
_GIB: Final = 1024 * 1024 * 1024


def parse_precision(value: str) -> Precision:
    """Validate and normalize a precision tier name."""
    if value == "source-fp32":
        return "source-fp32"
    if value == "fast-fp16":
        return "fast-fp16"
    from medmlx_core.errors import InvalidInputError

    allowed = ", ".join(PRECISION_TIERS)
    raise InvalidInputError(f"precision must be one of ({allowed}), got {value!r}")


def _parse_cache_limit_env() -> tuple[bool, int | None]:
    """Return ``(is_set, limit_bytes)`` for ``MEDMLX_MLX_CACHE_LIMIT_MB``."""
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    if raw is None or not raw.strip():
        return False, None
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return True, None
    if not (text.isascii() and text.isdigit()):
        from medmlx_core.errors import InvalidInputError

        raise InvalidInputError(
            f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or 'unlimited'; got {raw!r}"
        )
    return True, int(text) * _MIB


def apply_cache_limit(mx: MlxRuntime, *, limit_bytes: int | None = None) -> int | None:
    """Apply ``medmlx_core``'s RAM-adaptive cache cap (or ``MEDMLX_MLX_CACHE_LIMIT_MB``)."""
    from medmlx_core.runtime import apply_default_cache_limit

    return apply_default_cache_limit(mx, limit_bytes=limit_bytes)


def resolve_run_cache_limit(default_limit_bytes: int) -> int | None:
    """Resolve the per-run cache cap, honoring explicit ``MEDMLX_MLX_CACHE_LIMIT_MB`` overrides."""
    is_set, env_limit = _parse_cache_limit_env()
    if is_set:
        return env_limit
    return default_limit_bytes
