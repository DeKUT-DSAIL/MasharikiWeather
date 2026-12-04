"""
Extraction Resilience, HTTP Client, Atomic I/O, Caching, and Coverage Inspection.

Provides thread-safe checkpointing/manifest caching (schema_version=2),
token-bucket rate limiting, exponential backoff with UTC Retry-After handling,
fail-fast HTTP client utilities, atomic Parquet/Zarr/file writers, safe ZIP
unpacking, sub-daily Zarr coverage and internal gap detection, source-aware
progress bars, and zero-network pre-flight extraction estimation for
MasharikiWeather.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import uuid
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import numpy as np
import pandas as pd
import xarray as xr

T = TypeVar("T")

logger = logging.getLogger("MasharikiWeather.Extract.Resilience")

TAHMO_MAX_WORKERS_CAP: int = 16
GHCN_MAX_WORKERS_CAP: int = 24
MAX_WORKERS_CAP: int = TAHMO_MAX_WORKERS_CAP

SOURCE_MAX_WORKERS_CAPS: Dict[str, Optional[int]] = {
    "tahmo": TAHMO_MAX_WORKERS_CAP,
    "ghcn": GHCN_MAX_WORKERS_CAP,
    "ghcnd": GHCN_MAX_WORKERS_CAP,
    "ghcn_daily": GHCN_MAX_WORKERS_CAP,
    "ghcn_hourly": GHCN_MAX_WORKERS_CAP,
}

CACHE_MANIFEST_SCHEMA_VERSION: int = 2
DEFAULT_HTTP_TIMEOUT: float = 30.0
DEFAULT_EARTHACCESS_TIMEOUT: float = 120.0

_WARNED_LEGACY_MANIFEST_LOCK = threading.Lock()
_WARNED_LEGACY_MANIFEST_DIRS: Set[Path] = set()

_PRUNE_LOCKS_GUARD = threading.Lock()
_PRUNE_LOCKS: Dict[Path, threading.Lock] = {}


def _get_package_version() -> str:
    """Resolve the installed MasharikiWeather package version without eager heavy imports."""
    try:
        from masharikiweather import __version__ as pkg_version

        if pkg_version:
            return str(pkg_version)
    except Exception:
        pass
    try:
        from importlib.metadata import version as _pkg_meta_version

        return str(_pkg_meta_version("masharikiweather"))
    except Exception:
        return "0.0.0"


def get_default_user_agent() -> str:
    """Return the honest MasharikiWeather HTTP User-Agent header string."""
    return f"MasharikiWeather/{_get_package_version()}"


def clamp_max_workers(
    max_workers: Optional[int],
    *,
    default: int = 4,
    max_cap: Optional[int] = None,
    source: str = "",
) -> int:
    """
    Clamp thread-pool concurrency to [1, effective_cap] with explicit warnings.

    TAHMO is capped at 16, GHCN sources are capped at 24, and other sources
    (e.g., IMERG, ERA5, reanalysis, satellite) scale without a 16-worker cap
    unless ``max_cap`` is explicitly supplied.

    Args:
        max_workers: Requested worker thread count, or None to use default.
        default: Fallback worker count when max_workers is None.
        max_cap: Optional explicit upper bound on concurrent workers. If None,
            looks up ``SOURCE_MAX_WORKERS_CAPS`` for ``source``.
        source: Optional source name for cap lookup and warning messages.

    Returns:
        Bounded integer worker count (>= 1).
    """
    if max_workers is None:
        return default
    val = int(max_workers)
    src_key = source.lower().strip()
    src_note = f" for {source}" if source else ""
    if val < 1:
        msg = f"Requested max_workers={val} is below minimum (1){src_note}; clamping to 1."
        warnings.warn(msg, UserWarning, stacklevel=2)
        logger.warning(msg)
        return 1
    effective_cap = max_cap if max_cap is not None else SOURCE_MAX_WORKERS_CAPS.get(src_key)
    if effective_cap is not None and val > effective_cap:
        msg = f"Requested max_workers={val} exceeds maximum allowed ({effective_cap}){src_note}; capping to {effective_cap}."
        warnings.warn(msg, UserWarning, stacklevel=2)
        logger.warning(msg)
        return effective_cap
    return val


SOURCE_PROGRESS_PROFILES: Dict[str, Dict[str, str]] = {
    "tahmo": {"unit": "station", "label": "TAHMO stations"},
    "ghcn": {"unit": "station", "label": "GHCN stations"},
    "ghcnd": {"unit": "station", "label": "GHCN stations"},
    "cds_insitu": {"unit": "chunk", "label": "CDS in-situ chunks"},
    "era5": {"unit": "chunk", "label": "ERA5 chunks"},
    "era5_arco": {"unit": "chunk", "label": "ERA5 ARCO chunks"},
    "imerg": {"unit": "granule", "label": "IMERG granules"},
    "cams": {"unit": "chunk", "label": "CAMS chunks"},
    "merra2": {"unit": "chunk", "label": "MERRA-2 chunks"},
    "open_meteo": {"unit": "tile", "label": "Open-Meteo tiles"},
    "nasa_power": {"unit": "tile", "label": "NASA POWER tiles"},
    "pvgis": {"unit": "tile", "label": "PVGIS tiles"},
    "sarah3": {"unit": "granule", "label": "SARAH-3 granules"},
    "tropomi": {"unit": "granule", "label": "TROPOMI granules"},
    "landsaf": {"unit": "granule", "label": "LANDSAF granules"},
}

_SOURCE_ALIASES: Dict[str, str] = {
    "ghcnd": "ghcn",
    "ghcn_daily": "ghcn",
    "ghcn_hourly": "ghcn",
    "cds-insitu": "cds_insitu",
    "cds": "cds_insitu",
    "insitu": "cds_insitu",
    "copernicus_cams": "cams",
    "nasa_merra2": "merra2",
    "openmeteo": "open_meteo",
    "power": "nasa_power",
}


class _NoOpProgressBar:
    """Minimal no-op fallback progress bar when tqdm is unavailable."""

    def __init__(
        self,
        iterable: Optional[Iterable[T]] = None,
        *,
        total: Optional[int] = None,
        initial: int = 0,
        desc: Optional[str] = None,
        unit: str = "it",
        disable: bool = False,
        **kwargs: Any,
    ) -> None:
        self._iterable = iterable
        self.total = total
        self.n = initial
        self.desc = desc
        self.unit = unit
        self.disable = disable

    def __iter__(self) -> Iterator[T]:
        if self._iterable is None:
            return iter(())
        for item in self._iterable:
            yield item
            self.n += 1

    def __enter__(self) -> _NoOpProgressBar:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        self.close()
        return False

    def update(self, n: int = 1) -> None:
        self.n += n

    def set_description(self, desc: Optional[str] = None, refresh: bool = True) -> None:
        self.desc = desc

    def set_postfix(self, ordered_dict: Optional[Dict[str, Any]] = None, refresh: bool = True, **kwargs: Any) -> None:
        return None

    def refresh(self) -> None:
        return None

    def write(self, s: str, file: Any = None, end: str = "\n", nolock: bool = False) -> None:
        return None

    def close(self) -> None:
        return None


def _normalize_source_name(source: str) -> str:
    """Delegate source name normalization lazily to registry.normalize_source_name."""
    try:
        from .registry import normalize_source_name as _registry_normalize

        return _registry_normalize(source)
    except ImportError:
        src = source.lower().strip()
        return _SOURCE_ALIASES.get(src, src)


def make_progress_bar(
    iterable: Optional[Iterable[T]] = None,
    *,
    source: str = "base",
    unit: Optional[str] = None,
    total: Optional[int] = None,
    initial: int = 0,
    desc: Optional[str] = None,
    show_progress: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Create a source-aware tqdm progress bar with a no-op fallback.

    Args:
        iterable: Optional iterable to wrap.
        source: Source identifier used to look up unit and label defaults.
        unit: Explicit unit override (e.g., "station", "chunk", "granule").
        total: Expected number of iterations.
        initial: Initial counter value.
        desc: Explicit description override.
        show_progress: If False, disables progress bar output.
        **kwargs: Additional keyword arguments forwarded to tqdm.

    Returns:
        Configured tqdm progress bar or _NoOpProgressBar fallback.
    """
    raw_source = source.lower().strip()
    norm_source = _normalize_source_name(source)
    profile = SOURCE_PROGRESS_PROFILES.get(raw_source) or SOURCE_PROGRESS_PROFILES.get(
        norm_source, {"unit": "item", "label": f"{source} items"}
    )

    resolved_unit = unit if unit is not None else profile["unit"]
    resolved_desc = desc if desc is not None else profile["label"]

    tqdm_kwargs = dict(kwargs)
    tqdm_kwargs.setdefault("dynamic_ncols", True)
    tqdm_kwargs["disable"] = not show_progress

    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        return _NoOpProgressBar(
            iterable=iterable,
            total=total,
            initial=initial,
            desc=resolved_desc,
            unit=resolved_unit,
            **tqdm_kwargs,
        )

    return _tqdm(
        iterable=iterable,
        total=total,
        initial=initial,
        desc=resolved_desc,
        unit=resolved_unit,
        **tqdm_kwargs,
    )


class RateLimiter:
    """
    Thread-safe token-bucket rate limiter with context manager support.

    Args:
        requests_per_second: Sustained request rate (> 0).
        burst: Maximum token burst capacity (>= 1).
    """

    def __init__(self, requests_per_second: float, burst: int = 1) -> None:
        if requests_per_second <= 0:
            raise ValueError(f"requests_per_second must be > 0, got {requests_per_second}")
        if burst < 1:
            raise ValueError(f"burst must be >= 1, got {burst}")

        self.requests_per_second = float(requests_per_second)
        self.burst = int(burst)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: int = 1) -> float:
        """
        Block until the requested number of tokens are available.

        Args:
            tokens: Number of tokens to consume (1 <= tokens <= burst).

        Returns:
            Total sleep duration in seconds incurred while waiting.
        """
        if tokens < 1 or tokens > self.burst:
            raise ValueError(f"tokens must be in [1, {self.burst}], got {tokens}")

        total_waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(float(self.burst), self._tokens + elapsed * self.requests_per_second)
                self._last_refill = now

                if self._tokens >= tokens:
                    self._tokens -= float(tokens)
                    return total_waited

                deficit = float(tokens) - self._tokens
                wait_seconds = deficit / self.requests_per_second

            time.sleep(wait_seconds)
            total_waited += wait_seconds

    def __enter__(self) -> RateLimiter:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        return False


def _lookup_header_case_insensitive(headers: Any, target_name: str) -> Optional[str]:
    """Retrieve a header value case-insensitively from dict-like or email.message headers."""
    if not headers:
        return None
    target_lower = target_name.lower()
    if hasattr(headers, "get"):
        for candidate in (target_name, target_lower, target_name.upper()):
            val = headers.get(candidate)
            if val is not None:
                return str(val)
    if hasattr(headers, "items"):
        try:
            for k, v in headers.items():
                if str(k).lower() == target_lower and v is not None:
                    return str(v)
        except Exception:
            pass
    return None


def _extract_retry_after_seconds(exc: BaseException) -> Optional[float]:
    """
    Parse HTTP Retry-After header from an exception's response or direct headers.

    Supports both ``requests.HTTPError`` (``exc.response.headers``) and
    ``urllib.error.HTTPError`` (``exc.headers``), parsing numeric delta-seconds
    and RFC 7231 HTTP-date values (interpreting naive parsed dates explicitly as UTC).
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        headers = getattr(exc, "headers", None)
    if not headers:
        return None

    raw_val = _lookup_header_case_insensitive(headers, "Retry-After")
    if raw_val is None:
        return None

    text = str(raw_val).strip()
    if not text:
        return None

    try:
        seconds = float(text)
        if math.isfinite(seconds):
            return max(0.0, seconds)
        return None
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(text)
        if target_dt is None:
            return None
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=timezone.utc)
        now_ts = time.time()
        return max(0.0, target_dt.timestamp() - now_ts)
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_http_status_code(exc: BaseException) -> Optional[int]:
    """Extract an integer HTTP status code from a requests, urllib, or custom exception."""
    response = getattr(exc, "response", None)
    candidates = [
        getattr(response, "status_code", None) if response is not None else None,
        getattr(response, "status", None) if response is not None else None,
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
    ]
    for cand in candidates:
        if isinstance(cand, int) and not isinstance(cand, bool):
            return cand
    return None


def _is_non_retryable_exception(exc: BaseException) -> bool:
    """
    Return True for deterministic errors that must fail fast without retrying:
    - SSL / TLS certificate or handshake errors (``SSLError``)
    - Credential / authentication configuration errors (``CredentialsError``)
    - Non-429 HTTP 4xx client errors (400..499 excluding 429)
    """
    seen: Set[int] = set()
    cur: Optional[BaseException] = exc
    depth = 0
    while cur is not None and id(cur) not in seen and depth < 8:
        seen.add(id(cur))
        depth += 1

        if isinstance(cur, ssl.SSLError):
            return True

        mro_names = {cls.__name__ for cls in type(cur).__mro__}
        if "SSLError" in mro_names or "CredentialsError" in mro_names:
            return True

        status_code = _extract_http_status_code(cur)
        if status_code is not None and 400 <= status_code < 500 and status_code != 429:
            return True

        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def retry_with_backoff(
    func: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    retry_on: Tuple[Type[BaseException], ...] = (Exception,),
    rate_limiter: Optional[RateLimiter] = None,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> T:
    """
    Execute a callable with exponential backoff, jitter, and Retry-After handling.

    Deterministic client/configuration failures (``SSLError``, ``CredentialsError``,
    and non-429 4xx HTTP errors) always fail fast on the first attempt without
    sleeping or retrying, even when ``retry_on`` matches a broad base exception.

    Args:
        func: Zero-argument callable to execute.
        max_retries: Maximum number of retry attempts after the initial call.
        base_delay: Initial backoff delay in seconds.
        max_delay: Maximum backoff delay cap in seconds.
        jitter: If True, applies randomized multiplicative jitter in [0.5, 1.0].
        retry_on: Tuple of exception classes that trigger a retry.
        rate_limiter: Optional RateLimiter acquired before each attempt.
        on_retry: Optional callback invoked as on_retry(attempt, exc, sleep_seconds).

    Returns:
        Return value of func().
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")

    attempt = 0
    while True:
        if rate_limiter is not None:
            rate_limiter.acquire()
        try:
            return func()
        except retry_on as exc:
            if _is_non_retryable_exception(exc) or attempt >= max_retries:
                raise

            delay = min(max_delay, base_delay * (2 ** attempt))
            if jitter:
                delay = delay * (0.5 + 0.5 * random.random())

            retry_after = _extract_retry_after_seconds(exc)
            if retry_after is not None:
                delay = min(max_delay, max(delay, retry_after))

            if on_retry is not None:
                on_retry(attempt + 1, exc, delay)

            time.sleep(delay)
            attempt += 1


def _extract_response_body_snippet(resp: Any, max_chars: int = 500) -> str:
    """Safely extract a compact error response body snippet for diagnostics."""
    body = ""
    try:
        raw_text = getattr(resp, "text", None)
        if isinstance(raw_text, str) and raw_text.strip():
            body = raw_text.strip()
        else:
            raw_content = getattr(resp, "content", None)
            if isinstance(raw_content, (bytes, bytearray)) and raw_content:
                body = bytes(raw_content[: max_chars * 2]).decode("utf-8", errors="replace").strip()
    except Exception:
        return ""
    if len(body) > max_chars:
        return body[:max_chars] + "..."
    return body


def http_get_bytes(
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    session: Optional[Any] = None,
    max_retries: int = 3,
    rate_limiter: Optional[RateLimiter] = None,
    verify: Union[bool, str, Path] = True,
) -> bytes:
    """
    Fetch raw bytes from an HTTP/HTTPS endpoint via ``requests.Session`` with
    structured retries, rate limiting, and honest MasharikiWeather User-Agent.

    Fails fast on non-429 4xx responses, ``SSLError``, and ``CredentialsError``.
    Retries HTTP 429, 5xx, connection, and timeout failures using
    ``retry_with_backoff`` while preserving response error body details in
    raised ``requests.HTTPError`` messages.

    Args:
        url: Target HTTP/HTTPS URL.
        params: Optional query string parameters.
        headers: Optional request headers merged over the default User-Agent.
        timeout: Connection and read timeout in seconds.
        session: Optional existing ``requests.Session`` to reuse (not closed).
        max_retries: Maximum retry attempts after the initial call.
        rate_limiter: Optional ``RateLimiter`` acquired before each attempt.
        verify: TLS verification flag or path to a custom CA bundle.

    Returns:
        Response payload as ``bytes``.
    """
    import requests

    req_headers: Dict[str, str] = {"User-Agent": get_default_user_agent()}
    if headers:
        req_headers.update(headers)

    verify_arg: Union[bool, str] = str(verify) if isinstance(verify, Path) else verify

    owned_session = session is None
    active_session = requests.Session() if owned_session else session

    def _do_get() -> bytes:
        resp = active_session.get(
            url,
            params=params,
            headers=req_headers,
            timeout=timeout,
            verify=verify_arg,
        )
        status_code = getattr(resp, "status_code", 200)
        if isinstance(status_code, int) and status_code >= 400:
            reason = str(getattr(resp, "reason", "") or "").strip()
            body_snippet = _extract_response_body_snippet(resp)
            status_part = f"HTTP {status_code}" + (f" {reason}" if reason else "")
            if body_snippet:
                msg = f"{status_part} for {url}: {body_snippet}"
            else:
                msg = f"{status_part} for {url}"
            raise requests.HTTPError(msg, response=resp)
        content = getattr(resp, "content", b"")
        return bytes(content)

    try:
        return retry_with_backoff(
            _do_get,
            max_retries=max_retries,
            retry_on=(requests.RequestException, ConnectionError, TimeoutError, OSError),
            rate_limiter=rate_limiter,
        )
    finally:
        if owned_session:
            active_session.close()


_EARTHACCESS_TIMEOUT_LOCK = threading.Lock()
_EARTHACCESS_TIMEOUT_TLS = threading.local()
_EARTHACCESS_TIMEOUT_REFCOUNT: int = 0
_EARTHACCESS_ORIG_SESSION_REQUEST: Optional[Callable[..., Any]] = None
_EARTHACCESS_PATCHED_SESSIONS: Dict[int, List[Any]] = {}


def _validate_positive_finite_timeout(timeout: float) -> float:
    """Validate that ``timeout`` is a strictly positive finite float."""
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"timeout must be a finite number > 0, got {timeout!r}")
    return float(timeout)


def _active_thread_timeout() -> Optional[float]:
    """Return the innermost active timeout for the current thread, if any."""
    stack: Optional[List[float]] = getattr(_EARTHACCESS_TIMEOUT_TLS, "stack", None)
    if stack:
        return stack[-1]
    return None


def configure_http_session_timeout(
    session: Any,
    *,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> Any:
    """
    Wrap ``session.request`` so calls without an explicit ``timeout`` keyword
    always enforce ``timeout`` seconds.

    Parameters
    ----------
    session : Any
        A ``requests.Session``-compatible object exposing a callable ``request``
        method.
    timeout : float, default DEFAULT_HTTP_TIMEOUT
        Positive finite connect/read timeout in seconds.

    Returns
    -------
    Any
        The same ``session`` instance with default-timeout enforcement attached.

    Raises
    ------
    ValueError
        If ``timeout`` is non-finite or not strictly positive.
    """
    validated_timeout = _validate_positive_finite_timeout(timeout)
    orig_request = getattr(session, "_mw_orig_request", None) or session.request
    setattr(session, "_mw_orig_request", orig_request)

    def _wrapped_request(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = validated_timeout
        return orig_request(*args, **kwargs)

    session.request = _wrapped_request
    return session


@contextlib.contextmanager
def earthaccess_timeout_scope(
    timeout: float = DEFAULT_EARTHACCESS_TIMEOUT,
) -> Iterator[None]:
    """
    Thread-safe context manager enforcing an explicit HTTP timeout across
    ``requests.Session`` and active ``earthaccess`` sessions.

    Uses a lock-protected global refcount with a per-thread timeout stack so
    concurrent or nested scopes with different timeouts remain isolated and
    restore all original request methods without leaking attributes onto
    ``requests.Session`` instances.

    Parameters
    ----------
    timeout : float, default DEFAULT_EARTHACCESS_TIMEOUT
        Positive finite HTTP timeout in seconds.

    Yields
    ------
    None
        Active scope with default HTTP timeouts enforced for the current thread.

    Raises
    ------
    ValueError
        If ``timeout`` is non-finite or not strictly positive.
    """
    global _EARTHACCESS_TIMEOUT_REFCOUNT, _EARTHACCESS_ORIG_SESSION_REQUEST

    validated_timeout = _validate_positive_finite_timeout(timeout)

    import requests

    stack: Optional[List[float]] = getattr(_EARTHACCESS_TIMEOUT_TLS, "stack", None)
    if stack is None:
        stack = []
        _EARTHACCESS_TIMEOUT_TLS.stack = stack
    stack.append(validated_timeout)

    touched_session_ids: List[int] = []
    refcount_acquired: bool = False
    try:
        with _EARTHACCESS_TIMEOUT_LOCK:
            # 1. Inspect active earthaccess sessions BEFORE patching requests.Session.request
            earthaccess_mod = sys.modules.get("earthaccess")
            if earthaccess_mod is not None:
                seen_in_scope: Set[int] = set()
                for holder in (
                    getattr(earthaccess_mod, "__auth__", None),
                    getattr(earthaccess_mod, "__store__", None),
                ):
                    if holder is None:
                        continue
                    for attr_name in ("_session", "_requests_session", "session"):
                        sess = getattr(holder, attr_name, None)
                        if sess is None or not callable(getattr(sess, "request", None)):
                            continue
                        sid = id(sess)
                        if sid in seen_in_scope:
                            continue
                        seen_in_scope.add(sid)

                        sess_dict = getattr(sess, "__dict__", {})
                        has_own_request = isinstance(sess_dict, dict) and "request" in sess_dict
                        # Real requests.Session instances inheriting requests.Session.request
                        # are handled cleanly by the class-level shim with zero __dict__ mutation.
                        if (
                            isinstance(sess, requests.Session)
                            and not has_own_request
                            and type(sess).request is requests.Session.request
                        ):
                            continue

                        if sid in _EARTHACCESS_PATCHED_SESSIONS:
                            _EARTHACCESS_PATCHED_SESSIONS[sid][3] += 1
                        else:
                            orig_bound = sess.request
                            orig_dict_attr = sess_dict["request"] if has_own_request else None

                            def _bound_req(
                                *args: Any,
                                _orig: Callable[..., Any] = orig_bound,
                                **kwargs: Any,
                            ) -> Any:
                                active = _active_thread_timeout()
                                if active is not None and kwargs.get("timeout") is None:
                                    kwargs["timeout"] = active
                                return _orig(*args, **kwargs)

                            sess.request = _bound_req
                            _EARTHACCESS_PATCHED_SESSIONS[sid] = [
                                sess,
                                orig_dict_attr,
                                has_own_request,
                                1,
                            ]
                        touched_session_ids.append(sid)

            # 2. Refcounted class-level shim on requests.Session.request
            if _EARTHACCESS_TIMEOUT_REFCOUNT == 0:
                orig_session_request = requests.Session.request
                _EARTHACCESS_ORIG_SESSION_REQUEST = orig_session_request

                def _thread_aware_session_request(
                    self_sess: Any,
                    *args: Any,
                    _orig_request: Callable[..., Any] = orig_session_request,
                    **kwargs: Any,
                ) -> Any:
                    active = _active_thread_timeout()
                    if active is not None and kwargs.get("timeout") is None:
                        kwargs["timeout"] = active
                    return _orig_request(self_sess, *args, **kwargs)

                requests.Session.request = _thread_aware_session_request  # type: ignore[method-assign]
            _EARTHACCESS_TIMEOUT_REFCOUNT += 1
            refcount_acquired = True

        yield
    finally:
        stack.pop()
        with _EARTHACCESS_TIMEOUT_LOCK:
            for sid in reversed(touched_session_ids):
                entry = _EARTHACCESS_PATCHED_SESSIONS.get(sid)
                if entry is None:
                    continue
                entry[3] -= 1
                if entry[3] <= 0:
                    sess_obj, orig_dict_attr, had_own_attr, _ = entry
                    if had_own_attr:
                        sess_obj.request = orig_dict_attr
                    elif "request" in getattr(sess_obj, "__dict__", {}):
                        delattr(sess_obj, "request")
                    del _EARTHACCESS_PATCHED_SESSIONS[sid]

            if refcount_acquired and _EARTHACCESS_TIMEOUT_REFCOUNT > 0:
                _EARTHACCESS_TIMEOUT_REFCOUNT -= 1
                if (
                    _EARTHACCESS_TIMEOUT_REFCOUNT == 0
                    and _EARTHACCESS_ORIG_SESSION_REQUEST is not None
                ):
                    requests.Session.request = _EARTHACCESS_ORIG_SESSION_REQUEST  # type: ignore[method-assign]
                    _EARTHACCESS_ORIG_SESSION_REQUEST = None


# =====================================================================
# Atomic I/O Writers & Safe ZIP Unpacking
# =====================================================================


def atomic_write_file(
    data_or_writer: Union[bytes, bytearray, memoryview, str, Callable[[Path], Any]],
    target_path: Union[str, Path],
    *,
    encoding: str = "utf-8",
) -> Path:
    """
    Atomically write bytes, text, or a custom writer callback to ``target_path``.

    Stages output into a sibling UUID ``.tmp`` file inside ``target_path.parent``
    (never ``/tmp``) and swaps it into place via ``os.replace``. On any failure,
    cleans up the temporary file without modifying an existing ``target_path``.

    Args:
        data_or_writer: Raw bytes, text string, or callable accepting the staged
            temporary ``Path`` and writing to it.
        target_path: Final destination file path.
        encoding: Text encoding when ``data_or_writer`` is a ``str``.

    Returns:
        Resolved ``Path`` to ``target_path``.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.{uuid.uuid4().hex}.tmp"

    try:
        if callable(data_or_writer):
            data_or_writer(tmp_path)
        elif isinstance(data_or_writer, (bytes, bytearray, memoryview)):
            with open(tmp_path, "wb") as fh:
                fh.write(data_or_writer)
                fh.flush()
        elif isinstance(data_or_writer, str):
            with open(tmp_path, "w", encoding=encoding) as fh:
                fh.write(data_or_writer)
                fh.flush()
        else:
            raise TypeError(
                f"data_or_writer must be bytes, str, or callable(Path), got {type(data_or_writer).__name__}"
            )
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return target


def atomic_write_parquet(
    df: pd.DataFrame,
    target_path: Union[str, Path],
    **to_parquet_kwargs: Any,
) -> Path:
    """
    Atomically write a pandas DataFrame to a Parquet file via sibling UUID ``.tmp``.

    Stages inside ``target_path.parent`` (never ``/tmp``) and swaps via
    ``os.replace``. Existing ``target_path`` is preserved intact on failure.

    Args:
        df: DataFrame to serialize.
        target_path: Final Parquet destination path.
        **to_parquet_kwargs: Extra keyword arguments forwarded to ``df.to_parquet``.

    Returns:
        ``Path`` to the written Parquet file.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.{uuid.uuid4().hex}.tmp"

    try:
        df.to_parquet(tmp_path, **to_parquet_kwargs)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return target


def atomic_write_zarr(
    ds: xr.Dataset,
    target_path: Union[str, Path],
    **to_zarr_kwargs: Any,
) -> Path:
    """
    Atomically write an xarray Dataset to a Zarr directory store with rollback.

    Stages into a sibling UUID ``.tmp.zarr`` directory inside ``target_path.parent``
    (never ``/tmp``), defaults ``zarr_format=3`` with ``consolidated=False`` to
    avoid Zarr v3 consolidated metadata warnings, and performs an atomic sibling
    backup + ``os.replace`` swap with automatic rollback if replacement fails.

    Args:
        ds: Dataset to persist.
        target_path: Final Zarr store directory path.
        **to_zarr_kwargs: Extra keyword arguments forwarded to ``ds.to_zarr``.

    Returns:
        ``Path`` to the written Zarr store.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.{uuid.uuid4().hex}.tmp.zarr"

    write_kwargs = dict(to_zarr_kwargs)
    write_kwargs.setdefault("mode", "w")
    write_kwargs.setdefault("zarr_format", 3)
    if write_kwargs.get("zarr_format") in (3, None):
        write_kwargs.setdefault("consolidated", False)

    backup_path: Optional[Path] = None
    try:
        ds.to_zarr(tmp_path, **write_kwargs)
        if target.exists():
            backup_path = target.parent / f"{target.name}.{uuid.uuid4().hex}.bak.zarr"
            os.replace(target, backup_path)
        try:
            os.replace(tmp_path, target)
        except BaseException:
            if backup_path is not None and backup_path.exists() and not target.exists():
                try:
                    os.replace(backup_path, target)
                except OSError:
                    pass
            raise
        if backup_path is not None and backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)
    except BaseException:
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)
        raise

    return target


def unpack_if_zip(
    path: Union[str, Path],
    dest_dir: Optional[Union[str, Path]] = None,
) -> List[Path]:
    """
    Inspect ``path`` and safely unpack it if it is a ZIP archive.

    Guards against Zip Slip path traversal attacks by validating every archive
    member's resolved destination stays strictly within ``dest_dir`` before
    extracting any file atomically. If ``path`` is not a ZIP archive, returns
    ``[Path(path)]`` unchanged.

    Args:
        path: Local file path to inspect or unpack.
        dest_dir: Optional extraction destination directory (defaults to
            ``Path(path).parent``).

    Returns:
        List of extracted file paths (or ``[Path(path)]`` when not a ZIP).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a ZIP member attempts path traversal outside ``dest_dir``.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Cannot inspect or unpack missing path: {src}")
    if not src.is_file() or not zipfile.is_zipfile(src):
        return [src]

    out_dir = Path(dest_dir) if dest_dir is not None else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()

    extracted: List[Path] = []
    with zipfile.ZipFile(src, "r") as zf:
        members_to_extract: List[Tuple[zipfile.ZipInfo, Path]] = []
        for info in zf.infolist():
            member_name = info.filename
            if info.is_dir():
                continue
            member_rel = Path(member_name)
            if member_rel.is_absolute() or ".." in member_rel.parts:
                raise ValueError(f"Unsafe path traversal detected in ZIP member: {member_name!r}")
            dest_path = (out_root / member_rel).resolve()
            if not dest_path.is_relative_to(out_root) or dest_path == out_root:
                raise ValueError(f"Unsafe path traversal detected in ZIP member: {member_name!r}")
            members_to_extract.append((info, dest_path))

        for info, dest_path in members_to_extract:
            def _write_member(tmp_file: Path, _info: zipfile.ZipInfo = info) -> None:
                with zf.open(_info, "r") as src_fh, open(tmp_file, "wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)

            atomic_write_file(_write_member, dest_path)
            extracted.append(dest_path)

    return extracted


# =====================================================================
# Manifest Checkpointing & Strict Cache
# =====================================================================


@dataclass
class ExtractionManifestSummary:
    """Summary statistics for a cached extraction run."""

    source: str
    request_hash: str
    cache_dir: Path
    total: int
    completed: int
    cached_hits: int
    newly_fetched: int
    empty: int
    failed: int
    failed_items: Dict[str, str]
    elapsed_seconds: float


def _canonicalize_value(val: Any) -> Any:
    """Convert arbitrary request parameter values into deterministic JSON-serializable structures."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, (datetime, date, pd.Timestamp)):
        return pd.Timestamp(val).isoformat()
    if hasattr(val, "lat_min") and hasattr(val, "lat_max") and hasattr(val, "lon_min") and hasattr(val, "lon_max"):
        return {
            "lat_max": float(val.lat_max),
            "lat_min": float(val.lat_min),
            "lon_max": float(val.lon_max),
            "lon_min": float(val.lon_min),
        }
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v) for k, v in sorted(val.items(), key=lambda item: str(item[0]))}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(v) for v in val]
    if isinstance(val, (set, frozenset)):
        items = [_canonicalize_value(v) for v in val]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    return str(val)


DEFAULT_CACHE_TTL_DAYS: float = 7.0
_KEY_EXPLICIT_DATE_RE = re.compile(r"(?:\d{8}_\d{8}|^\d{4}-\d{2}$)")

_STRICT_PEER_KEYS: Tuple[str, ...] = (
    "bbox",
    "stations",
    "levels",
    "chosen",
    "variables",
    "version",
    "harmonize",
    "dataset",
    "include_quality_flags",
    "integrate_radiation",
    "data_format",
    "stream",
    "chunking",
    "save_zarr",
    "save_parquet",
    "parquet_name",
    "zarr_name",
    "cds_arco_url",
    "arco_url",
    "regrid_wave",
    "allow_legacy",
    "time_interval",
    "resolution",
    "format",
    "apply_qc",
    "parquet_layout",
    "dataset_name",
    "region",
    "country_codes",
    "countries",
    "max_days_per_request",
    "max_years",
    "chunk_days",
    "auto_switch",
    "transition_date",
    "data_levels",
    "pressure_levels",
    "merge_pressure_single",
)


def compute_parameter_hash(params: Dict[str, Any], *, length: int = 12) -> str:
    """
    Compute a deterministic hexadecimal SHA-256 prefix for request parameters.

    Suitable for embedding into output and chunk filenames so requests
    with different ``bbox``, ``stations``, ``variables``, ``levels``, ``format``,
    or ``dataset`` never collide on disk.

    Args:
        params: Mapping of parameter names to arbitrary values.
        length: Hex digest prefix length in [6, 64].

    Returns:
        Deterministic lowercase hexadecimal digest string.
    """
    clamped = max(6, min(64, int(length)))
    canonical = _canonicalize_value(params)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:clamped]


def _compute_request_hash(source: str, request_params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Compute deterministic 16-character SHA-256 prefix from source and canonicalized parameters."""
    canonical_params = _canonicalize_value(request_params)
    payload = {
        "source": _normalize_source_name(source),
        "params": canonical_params,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return digest, canonical_params


def _sanitize_key(key: str) -> str:
    """Convert an arbitrary partition key into a filesystem-safe stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key).strip())
    if not cleaned:
        cleaned = "item"
    if len(cleaned) > 120:
        suffix = hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned[:100]}_{suffix}"
    return cleaned


def _is_manifest_v2(manifest: Any) -> bool:
    """Return True only if manifest declares schema_version >= CACHE_MANIFEST_SCHEMA_VERSION."""
    if not isinstance(manifest, dict):
        return False
    version = manifest.get("schema_version", 1)
    return isinstance(version, int) and not isinstance(version, bool) and version >= CACHE_MANIFEST_SCHEMA_VERSION


def _warn_legacy_manifest_once(directory: Path, found_version: Any) -> None:
    """Log an informative warning once per cache directory when rejecting a pre-v2 manifest."""
    resolved = directory.resolve()
    with _WARNED_LEGACY_MANIFEST_LOCK:
        if resolved in _WARNED_LEGACY_MANIFEST_DIRS:
            return
        _WARNED_LEGACY_MANIFEST_DIRS.add(resolved)
    logger.warning(
        "Ignoring pre-v2 ExtractionCache manifest (schema_version=%r) in %s; "
        "partitions will be recomputed under schema_version=%d.",
        found_version,
        resolved,
        CACHE_MANIFEST_SCHEMA_VERSION,
    )


def _get_prune_thread_lock(source_root: Path) -> threading.Lock:
    """Return a shared per-source-directory thread lock for concurrent prune_expired calls."""
    resolved = source_root.resolve()
    with _PRUNE_LOCKS_GUARD:
        lock = _PRUNE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PRUNE_LOCKS[resolved] = lock
        return lock


class ExtractionCache:
    """
    Thread-safe, manifest-backed extraction checkpoint cache (``schema_version=2``).

    Partitions are stored under:
        Path(output_dir) / ".extract_cache" / <source> / <request_hash>
    alongside a ``manifest.json`` tracking ``"pending"``, ``"completed"``,
    ``"empty"``, and ``"failed"`` partition states. Pre-v2 manifests are
    rejected automatically so unclipped or cross-bbox legacy caches cannot
    poison new extractions.
    """

    schema_version: int = CACHE_MANIFEST_SCHEMA_VERSION

    def __init__(
        self,
        output_dir: Union[str, Path],
        source: str,
        request_params: Dict[str, Any],
        resume: bool = True,
        overwrite: bool = False,
        cache_ttl_days: Optional[float] = DEFAULT_CACHE_TTL_DAYS,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.source = _normalize_source_name(source)
        self.resume = bool(resume)
        self.overwrite = bool(overwrite)
        self.cache_ttl_days = cache_ttl_days
        self.request_hash, canonical_params = _compute_request_hash(self.source, request_params)
        self._canonical_params: Dict[str, Any] = canonical_params
        self.cache_dir = self.output_dir / ".extract_cache" / self.source / self.request_hash
        self.manifest_path = self.cache_dir / "manifest.json"
        self._lock = threading.RLock()
        self._start_time = time.monotonic()
        self._cached_hits: Set[str] = set()
        self._newly_fetched: Set[str] = set()

        if self.cache_ttl_days is not None and self.cache_ttl_days > 0:
            self.prune_expired(max_age_days=self.cache_ttl_days)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._manifest: Dict[str, Any] = self._init_manifest(canonical_params)

    def _init_manifest(self, canonical_params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.resume and not self.overwrite and self.manifest_path.is_file():
                try:
                    with open(self.manifest_path, "r", encoding="utf-8") as fh:
                        loaded = json.load(fh)
                    if isinstance(loaded, dict) and isinstance(loaded.get("partitions"), dict):
                        if _is_manifest_v2(loaded):
                            return loaded
                        _warn_legacy_manifest_once(self.cache_dir, loaded.get("schema_version", 1))
                except (OSError, json.JSONDecodeError):
                    pass

            manifest = {
                "schema_version": CACHE_MANIFEST_SCHEMA_VERSION,
                "source": self.source,
                "request_hash": self.request_hash,
                "request_params": canonical_params,
                "updated_at": time.time(),
                "partitions": {},
            }
            ds_tier = canonical_params.get("dataset")
            if isinstance(ds_tier, str) and ds_tier.strip():
                manifest["dataset"] = ds_tier.strip()
            self._write_manifest_locked(manifest)
            return manifest

    def _write_manifest_locked(self, manifest: Optional[Dict[str, Any]] = None) -> None:
        target = manifest if manifest is not None else self._manifest
        target["schema_version"] = CACHE_MANIFEST_SCHEMA_VERSION
        target["updated_at"] = time.time()
        payload = json.dumps(target, indent=2, sort_keys=True)
        atomic_write_file(payload, self.manifest_path)

    def _set_partition_locked(
        self,
        key: str,
        status: Literal["pending", "completed", "empty", "failed"],
        rel_path: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        self._manifest["partitions"][str(key)] = {
            "status": status,
            "path": rel_path,
            "error": error,
        }
        self._write_manifest_locked()

    def _is_peer_manifest_compatible(self, peer_params: Dict[str, Any], key: str) -> bool:
        """
        Return True only if a sibling cache manifest is strictly compatible for
        partition ``key``.

        Enforces exact equality across all scientific and provenance parameters
        (``bbox``, ``stations``, ``levels``, ``chosen``, ``variables``,
        ``version``, ``harmonize``, ``dataset``, ``data_format``, ``stream``,
        ``chunking``, ``save_zarr``, ``cds_arco_url``, plus format/QC/layout
        keys) AND requires explicit ``start_date`` / ``end_date`` equality even
        when ``key`` matches ``_KEY_EXPLICIT_DATE_RE``.
        """
        if not isinstance(peer_params, dict):
            return False

        for strict_key in _STRICT_PEER_KEYS:
            if strict_key in self._canonical_params or strict_key in peer_params:
                if self._canonical_params.get(strict_key) != peer_params.get(strict_key):
                    return False

        # Explicit date bounds MUST always match even when _KEY_EXPLICIT_DATE_RE matches key.
        _ = _KEY_EXPLICIT_DATE_RE.search(str(key))
        return (
            peer_params.get("start_date") == self._canonical_params.get("start_date")
            and peer_params.get("end_date") == self._canonical_params.get("end_date")
        )

    def _promote_from_peer_caches_locked(self, key: str) -> bool:
        """Search sibling v2 request hashes for a strictly compatible completed ``key``."""
        source_root = self.output_dir / ".extract_cache" / self.source
        if not source_root.is_dir():
            return False

        for peer_dir in sorted(source_root.iterdir()):
            if not peer_dir.is_dir() or peer_dir.name == self.request_hash:
                continue
            peer_manifest_path = peer_dir / "manifest.json"
            if not peer_manifest_path.is_file():
                continue
            try:
                with open(peer_manifest_path, "r", encoding="utf-8") as fh:
                    peer_manifest = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue

            if not _is_manifest_v2(peer_manifest):
                _warn_legacy_manifest_once(peer_dir, peer_manifest.get("schema_version", 1) if isinstance(peer_manifest, dict) else None)
                continue

            if not self._is_peer_manifest_compatible(peer_manifest.get("request_params", {}), key):
                continue

            entry = peer_manifest.get("partitions", {}).get(str(key))
            if not entry or entry.get("status") != "completed":
                continue

            rel_path = entry.get("path")
            if not rel_path:
                continue
            src_target = peer_dir / rel_path
            if not src_target.exists():
                continue

            dest_name = Path(rel_path).name
            dest_target = self.cache_dir / dest_name
            try:
                if src_target.is_file() and src_target.stat().st_size > 0:
                    tmp_dest = self.cache_dir / f"{dest_name}.{uuid.uuid4().hex}.tmp"
                    try:
                        try:
                            os.link(src_target, tmp_dest)
                        except OSError:
                            shutil.copy2(src_target, tmp_dest)
                        os.replace(tmp_dest, dest_target)
                    except BaseException:
                        tmp_dest.unlink(missing_ok=True)
                        raise
                    self._set_partition_locked(key, "completed", rel_path=dest_name, error=None)
                    return True
                if src_target.is_dir() and any(src_target.iterdir()):
                    tmp_dir = self.cache_dir / f"{dest_name}.{uuid.uuid4().hex}.tmp"
                    backup_dir: Optional[Path] = None
                    try:
                        shutil.copytree(src_target, tmp_dir)
                        if dest_target.exists():
                            backup_dir = self.cache_dir / f"{dest_name}.{uuid.uuid4().hex}.bak"
                            os.replace(dest_target, backup_dir)
                        try:
                            os.replace(tmp_dir, dest_target)
                        except BaseException:
                            if backup_dir is not None and backup_dir.exists() and not dest_target.exists():
                                os.replace(backup_dir, dest_target)
                            raise
                        if backup_dir is not None and backup_dir.exists():
                            shutil.rmtree(backup_dir, ignore_errors=True)
                    except BaseException:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        raise
                    self._set_partition_locked(key, "completed", rel_path=dest_name, error=None)
                    return True
            except OSError:
                continue

        return False

    def prune_expired(self, max_age_days: float = DEFAULT_CACHE_TTL_DAYS) -> int:
        """
        Thread- and process-safely remove sibling request-hash cache directories
        older than ``max_age_days``.
        """
        if max_age_days <= 0:
            return 0
        source_root = self.output_dir / ".extract_cache" / self.source
        if not source_root.is_dir():
            return 0

        thread_lock = _get_prune_thread_lock(source_root)
        lock_file_path = source_root / ".prune.lock"

        with self._lock, thread_lock:
            if not source_root.is_dir():
                return 0

            lock_fh = None
            flock_acquired = False
            try:
                try:
                    lock_fh = open(lock_file_path, "a+", encoding="utf-8")
                    if os.name == "posix":
                        import fcntl

                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                        flock_acquired = True
                    elif os.name == "nt":
                        import msvcrt

                        lock_fh.seek(0)
                        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
                        flock_acquired = True
                except OSError:
                    pass

                cutoff = time.time() - (float(max_age_days) * 86400.0)
                removed = 0
                for peer_dir in list(source_root.iterdir()):
                    if not peer_dir.is_dir() or peer_dir.name == self.request_hash:
                        continue
                    manifest_p = peer_dir / "manifest.json"
                    updated_at: Optional[float] = None
                    if manifest_p.is_file():
                        try:
                            with open(manifest_p, "r", encoding="utf-8") as fh:
                                data = json.load(fh)
                            if isinstance(data, dict) and isinstance(data.get("updated_at"), (int, float)):
                                updated_at = float(data["updated_at"])
                        except (OSError, json.JSONDecodeError):
                            pass
                    if updated_at is None:
                        try:
                            updated_at = peer_dir.stat().st_mtime
                        except OSError:
                            continue
                    if updated_at < cutoff:
                        shutil.rmtree(peer_dir, ignore_errors=True)
                        removed += 1
                return removed
            finally:
                if lock_fh is not None:
                    try:
                        if flock_acquired:
                            if os.name == "posix":
                                import fcntl

                                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                            elif os.name == "nt":
                                import msvcrt

                                lock_fh.seek(0)
                                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                    try:
                        lock_fh.close()
                    except OSError:
                        pass

    def is_done(self, key: str) -> bool:
        """
        Return True if ``key`` is completed (locally or in a strictly compatible
        v2 peer hash) or explicitly marked ``"empty"``.

        Pre-v2 manifests and ``"failed"`` partitions always return False.
        """
        if not self.resume or self.overwrite:
            return False
        with self._lock:
            if not _is_manifest_v2(self._manifest):
                _warn_legacy_manifest_once(self.cache_dir, self._manifest.get("schema_version", 1))
                return False
            entry = self._manifest["partitions"].get(str(key))
            if not entry:
                if self._promote_from_peer_caches_locked(key):
                    entry = self._manifest["partitions"].get(str(key))
                else:
                    return False
            if not entry:
                return False
            status = entry.get("status")
            if status == "empty":
                return True
            if status != "completed":
                return False
            rel_path = entry.get("path")
            if not rel_path:
                return False
            target = self.cache_dir / rel_path
            if target.is_file():
                return target.stat().st_size > 0
            if target.is_dir():
                return any(target.iterdir())
            return False

    def get_status(self, key: str) -> Optional[str]:
        """Return the recorded status string for ``key`` ('pending', 'completed', 'empty', 'failed') or None."""
        with self._lock:
            entry = self._manifest["partitions"].get(str(key))
            if not entry:
                return None
            status = entry.get("status")
            return str(status) if status is not None else None

    def get_path(self, key: str) -> Optional[Path]:
        """Return the cached file or directory Path for a completed ``key`` if present."""
        with self._lock:
            if not _is_manifest_v2(self._manifest):
                return None
            entry = self._manifest["partitions"].get(str(key))
            if not entry and self.resume and not self.overwrite:
                if self._promote_from_peer_caches_locked(key):
                    entry = self._manifest["partitions"].get(str(key))
            if not entry or entry.get("status") != "completed":
                return None
            rel_path = entry.get("path")
            if not rel_path:
                return None
            target = self.cache_dir / rel_path
            return target if target.exists() else None

    def save_parquet(self, key: str, df: pd.DataFrame) -> Path:
        """Atomically write a DataFrame as Parquet and mark partition completed."""
        safe_stem = _sanitize_key(key)
        filename = f"{safe_stem}.parquet"
        target = self.cache_dir / filename
        atomic_write_parquet(df, target)
        with self._lock:
            self._newly_fetched.add(str(key))
            self._set_partition_locked(key, "completed", rel_path=filename, error=None)
        return target

    def import_parquet(self, key: str, src_path: Union[str, Path]) -> Path:
        """Atomically import an existing Parquet file into the cache and mark partition completed."""
        src = Path(src_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source Parquet file does not exist: {src}")
        if src.stat().st_size <= 0:
            raise ValueError(f"Source Parquet file is empty (0 bytes): {src}")

        safe_stem = _sanitize_key(key)
        filename = f"{safe_stem}.parquet"
        target = self.cache_dir / filename
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if src.resolve() != target.resolve():
            tmp_dest = self.cache_dir / f"{filename}.{uuid.uuid4().hex}.tmp"
            try:
                try:
                    os.link(src, tmp_dest)
                except OSError:
                    shutil.copy2(src, tmp_dest)
                os.replace(tmp_dest, target)
            except BaseException:
                tmp_dest.unlink(missing_ok=True)
                raise
        with self._lock:
            self._set_partition_locked(key, "completed", rel_path=filename, error=None)
        return target

    def save_dataset(
        self,
        key: str,
        ds: xr.Dataset,
        fmt: Literal["netcdf", "zarr"] = "netcdf",
    ) -> Path:
        """Atomically write an xarray Dataset as NetCDF or Zarr and mark partition completed."""
        safe_stem = _sanitize_key(key)
        if fmt == "zarr":
            filename = f"{safe_stem}.zarr"
            target = self.cache_dir / filename
            atomic_write_zarr(ds, target, mode="w", zarr_format=3, consolidated=False)
            with self._lock:
                self._newly_fetched.add(str(key))
                self._set_partition_locked(key, "completed", rel_path=filename, error=None)
            return target

        filename = f"{safe_stem}.nc"
        target = self.cache_dir / filename
        atomic_write_file(lambda tmp: ds.to_netcdf(tmp), target)
        with self._lock:
            self._newly_fetched.add(str(key))
            self._set_partition_locked(key, "completed", rel_path=filename, error=None)
        return target

    def save_bytes(self, key: str, data: bytes, suffix: str = ".bin") -> Path:
        """Atomically write raw bytes and mark partition completed."""
        norm_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        safe_stem = _sanitize_key(key)
        filename = f"{safe_stem}{norm_suffix}"
        target = self.cache_dir / filename
        atomic_write_file(data, target)
        with self._lock:
            self._newly_fetched.add(str(key))
            self._set_partition_locked(key, "completed", rel_path=filename, error=None)
        return target

    def load_parquet(self, key: str) -> pd.DataFrame:
        """Load a cached Parquet partition for key."""
        path = self.get_path(key)
        if path is None:
            raise FileNotFoundError(f"No cached Parquet partition found for key '{key}' in {self.cache_dir}")
        return pd.read_parquet(path)

    def load_dataset(self, key: str, **kwargs: Any) -> xr.Dataset:
        """Load a cached NetCDF or Zarr dataset partition for key."""
        path = self.get_path(key)
        if path is None:
            raise FileNotFoundError(f"No cached Dataset partition found for key '{key}' in {self.cache_dir}")
        if path.is_dir() or path.suffix == ".zarr":
            return _open_zarr_v3_first(path, **kwargs)
        return xr.open_dataset(path, **kwargs)

    def mark_empty(self, key: str) -> None:
        """Mark partition as empty (confirmed 200 OK query with zero records returned)."""
        with self._lock:
            self._set_partition_locked(key, "empty", rel_path=None, error=None)

    def mark_failed(self, key: str, error: Union[str, Exception]) -> None:
        """Mark partition as failed with its error description (never treated as done/empty)."""
        with self._lock:
            self._set_partition_locked(key, "failed", rel_path=None, error=str(error))

    def get_failed(self) -> Dict[str, str]:
        """Return a mapping of failed partition keys to their error descriptions."""
        with self._lock:
            return {
                k: str(v.get("error") or "")
                for k, v in self._manifest["partitions"].items()
                if v.get("status") == "failed"
            }

    def record_hit(self, key: str) -> None:
        """Record a cache hit for summary accounting."""
        with self._lock:
            self._cached_hits.add(str(key))

    def summary(self) -> ExtractionManifestSummary:
        """Return an ExtractionManifestSummary snapshot of cache state."""
        with self._lock:
            partitions = self._manifest["partitions"]
            total = len(partitions)
            completed = sum(1 for v in partitions.values() if v.get("status") == "completed")
            empty = sum(1 for v in partitions.values() if v.get("status") == "empty")
            failed_items = {
                k: str(v.get("error") or "")
                for k, v in partitions.items()
                if v.get("status") == "failed"
            }
            return ExtractionManifestSummary(
                source=self.source,
                request_hash=self.request_hash,
                cache_dir=self.cache_dir,
                total=total,
                completed=completed,
                cached_hits=len(self._cached_hits),
                newly_fetched=len(self._newly_fetched),
                empty=empty,
                failed=len(failed_items),
                failed_items=failed_items,
                elapsed_seconds=max(0.0, time.monotonic() - self._start_time),
            )

    def cleanup(self, keep_on_failure: bool = True) -> bool:
        """
        Remove the cache directory if no failures occurred (or keep_on_failure is False).

        Returns:
            True if the cache directory was removed, False otherwise.
        """
        with self._lock:
            failed = self.get_failed()
            if failed and keep_on_failure:
                return False
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir, ignore_errors=True)
                return True
            return False


# =====================================================================
# Pre-Flight Dry-Run Estimation
# =====================================================================


@dataclass
class ExtractionEstimate:
    """Pre-flight dry-run estimate of extraction workload, size, and duration."""

    source: str
    unit_name: str
    num_units: int
    estimated_requests: int
    estimated_size_mb: float
    estimated_duration_seconds: float
    warnings: List[str] = field(default_factory=list)
    summary_text: str = ""


def _parse_bbox_dims(bbox: Optional[Union[Any, Sequence[float]]]) -> Tuple[float, float]:
    """Return (lat_span, lon_span) in degrees without network calls."""
    if bbox is None:
        return 73.0, 70.0  # Continental Africa default span
    if hasattr(bbox, "lat_min") and hasattr(bbox, "lat_max") and hasattr(bbox, "lon_min") and hasattr(bbox, "lon_max"):
        return max(0.1, float(bbox.lat_max) - float(bbox.lat_min)), max(0.1, float(bbox.lon_max) - float(bbox.lon_min))
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        lat_min, lon_min, lat_max, lon_max = [float(x) for x in bbox]
        return max(0.1, lat_max - lat_min), max(0.1, lon_max - lon_min)
    return 10.0, 10.0


def estimate_extraction(
    source: str,
    start_date: Union[str, datetime, date, pd.Timestamp],
    end_date: Union[str, datetime, date, pd.Timestamp],
    bbox: Optional[Union[Any, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    stations: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    chunk_days: int = 5,
    use_arco: Optional[bool] = None,
) -> ExtractionEstimate:
    """
    Estimate extraction units, API requests, payload size, and duration without network calls.

    Args:
        source: Data source identifier.
        start_date: Start timestamp of extraction range.
        end_date: End timestamp of extraction range.
        bbox: Optional spatial bounding box or [lat_min, lon_min, lat_max, lon_max].
        variables: Optional requested variable sequence.
        stations: Optional explicit station identifier sequence.
        levels: Optional pressure levels sequence (hPa).
        chunk_days: Temporal chunk size in days for chunked extractors.
        use_arco: Optional flag indicating cloud ARCO preference for ERA5.

    Returns:
        ExtractionEstimate containing pre-flight metrics and warnings.
    """
    raw_source = source.lower().strip()
    norm_source = _normalize_source_name(source)
    t_start = pd.Timestamp(start_date)
    t_end = pd.Timestamp(end_date)
    n_days = max(1, int((t_end - t_start).days) + 1)
    lat_span, lon_span = _parse_bbox_dims(bbox)
    area_deg2 = lat_span * lon_span
    n_vars = max(1, len(variables)) if variables else 5
    n_levels = max(1, len(levels)) if levels else 1
    safe_chunk_days = max(1, int(chunk_days))

    profile = SOURCE_PROGRESS_PROFILES.get(raw_source) or SOURCE_PROGRESS_PROFILES.get(
        norm_source, {"unit": "chunk", "label": f"{source} chunks"}
    )
    unit_name = profile["unit"]
    warnings_list: List[str] = []

    if norm_source in ("tahmo", "ghcn", "ghcnd"):
        if stations is not None:
            num_units = max(1, len(stations))
        else:
            num_units = max(1, min(600, int(round(area_deg2 * 0.15))))
            warnings_list.append(
                "Station count is estimated from bounding box area because remote station catalog was not queried."
            )
        if norm_source == "tahmo":
            req_per_station = max(1, math.ceil(n_days / 30))
            estimated_requests = num_units * req_per_station
            estimated_size_mb = round(num_units * n_days * n_vars * 0.005, 3)
            estimated_duration_seconds = round(estimated_requests * 0.35, 2)
        else:
            estimated_requests = num_units
            estimated_size_mb = round(num_units * n_days * n_vars * 0.002, 3)
            estimated_duration_seconds = round(estimated_requests * 0.25, 2)

    elif norm_source == "cds_insitu":
        num_units = max(1, math.ceil(n_days / safe_chunk_days))
        estimated_requests = num_units
        estimated_size_mb = round(n_days * n_vars * 0.5, 3)
        estimated_duration_seconds = round(num_units * 15.0, 2)

    elif norm_source in ("era5", "era5_arco"):
        num_units = max(1, math.ceil(n_days / safe_chunk_days))
        estimated_requests = num_units
        grid_pts = max(1.0, (lat_span / 0.25) * (lon_span / 0.25))
        bytes_per_val = 4.0
        estimated_size_mb = round((grid_pts * n_days * 24.0 * n_vars * n_levels * bytes_per_val) / (1024.0 ** 2), 3)
        arco_mode = bool(use_arco) or norm_source == "era5_arco" or raw_source == "era5_arco"
        if arco_mode:
            estimated_duration_seconds = round(num_units * 3.0 + estimated_size_mb * 0.1, 2)
        else:
            estimated_duration_seconds = round(num_units * 45.0 + estimated_size_mb * 0.2, 2)
            if num_units > 10:
                warnings_list.append(
                    f"CDS ERA5 request spans {num_units} chunks; queue latency may be significant. "
                    "Consider use_arco=True or a larger chunk_days."
                )

    elif norm_source == "imerg":
        num_units = n_days * 48
        estimated_requests = num_units
        grid_pts = max(1.0, (lat_span / 0.1) * (lon_span / 0.1))
        estimated_size_mb = round((grid_pts * num_units * n_vars * 4.0) / (1024.0 ** 2), 3)
        estimated_duration_seconds = round(num_units * 0.4, 2)

    elif norm_source in ("cams", "merra2"):
        num_units = max(1, math.ceil(n_days / safe_chunk_days))
        estimated_requests = num_units
        grid_pts = max(1.0, (lat_span / 0.5) * (lon_span / 0.5))
        estimated_size_mb = round((grid_pts * n_days * 8.0 * n_vars * n_levels * 4.0) / (1024.0 ** 2), 3)
        estimated_duration_seconds = round(num_units * 12.0, 2)

    elif norm_source in ("open_meteo", "nasa_power", "pvgis"):
        num_units = max(1, math.ceil(lat_span / 2.0) * math.ceil(lon_span / 2.0))
        estimated_requests = num_units * max(1, math.ceil(n_days / 365))
        estimated_size_mb = round(num_units * n_days * n_vars * 0.004, 3)
        estimated_duration_seconds = round(estimated_requests * 0.5, 2)

    else:
        num_units = n_days
        estimated_requests = num_units
        grid_pts = max(1.0, (lat_span / 0.05) * (lon_span / 0.05))
        estimated_size_mb = round((grid_pts * n_days * n_vars * 4.0) / (1024.0 ** 2), 3)
        estimated_duration_seconds = round(num_units * 2.0, 2)

    if n_days > 365:
        warnings_list.append(f"Requested temporal span ({n_days} days) exceeds 1 year; consider splitting by year.")
    if estimated_size_mb > 2048.0:
        warnings_list.append(
            f"Estimated payload size ({estimated_size_mb:.1f} MB) exceeds 2 GB; verify available disk space."
        )

    lines = [
        f"Extraction dry-run estimate for '{norm_source}':",
        f"  Date range: {t_start.date().isoformat()} to {t_end.date().isoformat()} ({n_days} days)",
        f"  Units: {num_units} {unit_name}(s)",
        f"  Estimated requests: {estimated_requests}",
        f"  Estimated size: {estimated_size_mb:.2f} MB",
        f"  Estimated duration: {estimated_duration_seconds:.1f} s",
    ]
    if warnings_list:
        lines.append("  Warnings:")
        for w in warnings_list:
            lines.append(f"    - {w}")

    return ExtractionEstimate(
        source=norm_source,
        unit_name=unit_name,
        num_units=num_units,
        estimated_requests=estimated_requests,
        estimated_size_mb=estimated_size_mb,
        estimated_duration_seconds=estimated_duration_seconds,
        warnings=warnings_list,
        summary_text="\n".join(lines),
    )


# =====================================================================
# System Memory, Worker Budget & Streaming Parquet/Zarr Utilities
# =====================================================================


def _get_macos_available_memory_mb() -> Optional[float]:
    """Query available RAM on macOS via vm_stat without requiring psutil."""
    try:
        proc = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        page_size = 4096
        m_page = re.search(r"page size of (\d+) bytes", proc.stdout)
        if m_page:
            page_size = int(m_page.group(1))
        pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative"):
            m_val = re.search(rf"{re.escape(label)}:\s+(\d+)", proc.stdout)
            if m_val:
                pages += int(m_val.group(1))
        if pages > 0:
            return float(pages * page_size) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def _get_windows_available_memory_mb() -> Optional[float]:
    """Query available physical RAM on Windows via GlobalMemoryStatusEx without psutil."""
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return float(stat.ullAvailPhys) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def get_available_memory_mb() -> Optional[float]:
    """
    Return currently available system RAM in megabytes, or None if unavailable.

    Checks Linux ``/proc/meminfo``, falls back to ``psutil.virtual_memory()``
    when installed, and uses native macOS (``vm_stat``), Windows
    (``GlobalMemoryStatusEx``), or POSIX ``os.sysconf`` fallbacks so macOS and
    Windows hosts operate cleanly without requiring ``psutil``.
    """
    proc_meminfo = Path("/proc/meminfo")
    if proc_meminfo.is_file():
        try:
            mem_free_kb = 0.0
            buffers_kb = 0.0
            cached_kb = 0.0
            with open(proc_meminfo, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / 1024.0
                    elif line.startswith("MemFree:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            mem_free_kb = float(parts[1])
                    elif line.startswith("Buffers:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            buffers_kb = float(parts[1])
                    elif line.startswith("Cached:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            cached_kb = float(parts[1])
            fallback_kb = mem_free_kb + buffers_kb + cached_kb
            if fallback_kb > 0.0:
                return fallback_kb / 1024.0
        except (OSError, ValueError):
            pass

    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    except Exception:
        pass

    if sys.platform == "darwin":
        mac_mb = _get_macos_available_memory_mb()
        if mac_mb is not None:
            return mac_mb
    elif sys.platform == "win32":
        win_mb = _get_windows_available_memory_mb()
        if win_mb is not None:
            return win_mb
    elif not sys.platform.startswith("linux") and hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            if isinstance(page_size, int) and isinstance(avail_pages, int) and page_size > 0 and avail_pages > 0:
                return float(page_size * avail_pages) / (1024.0 * 1024.0)
        except (OSError, ValueError):
            pass

    return None


def allocate_worker_budget(
    num_sources: int,
    requested_max_workers: Optional[int] = None,
    *,
    max_cap: Optional[int] = None,
    default: int = 4,
) -> Tuple[int, int]:
    """
    Split a worker budget across concurrent sources.

    Bounds ``outer_workers`` to ``min(num_sources, 4)`` while allowing
    non-capped sources (e.g., IMERG) to scale beyond 16 when ``max_cap`` is None.

    Args:
        num_sources: Number of concurrent data sources to execute.
        requested_max_workers: Optional user-requested total worker budget.
        max_cap: Optional upper bound on total concurrent workers.
        default: Default worker budget when ``requested_max_workers`` is None.

    Returns:
        Tuple of ``(outer_workers, per_source_workers)``.
    """
    total_budget = clamp_max_workers(
        requested_max_workers,
        default=default,
        max_cap=max_cap,
        source="multi_source",
    )
    outer_workers = max(1, min(int(num_sources), 4))
    per_source_workers = max(1, total_budget // outer_workers)
    return outer_workers, per_source_workers


def _align_table_to_schema(table: Any, target_schema: Any) -> Any:
    """Align a PyArrow Table to a unified target schema, padding missing columns with nulls."""
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for stream_merge_parquet(). Install it with: pip install pyarrow"
        ) from exc

    if table.schema.equals(target_schema):
        return table

    col_names = set(table.column_names)
    arrays = []
    for fld in target_schema:
        if fld.name in col_names:
            col = table.column(fld.name)
            if not col.type.equals(fld.type):
                col = col.cast(fld.type)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(table.num_rows, type=fld.type))
    return pa.Table.from_arrays(arrays, schema=target_schema)


def stream_merge_parquet(
    parquet_paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    *,
    batch_size: int = 20,
    delete_inputs: bool = False,
) -> Path:
    """
    Merge multiple Parquet files into one output file with bounded memory usage.

    Unifies schemas across heterogeneous station/partition files and streams
    row groups in batches via ``pyarrow.parquet.ParquetWriter``, writing
    atomically through a sibling temporary file and invoking ``gc.collect()``
    per batch.

    Args:
        parquet_paths: Input Parquet file paths to merge.
        output_path: Destination merged Parquet file path.
        batch_size: Number of input files processed before running garbage collection.
        delete_inputs: If True, removes input files after successful merge.

    Returns:
        Path to the merged Parquet file.

    Raises:
        ImportError: If ``pyarrow`` is not installed.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for stream_merge_parquet(). Install it with: pip install pyarrow"
        ) from exc

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid_paths = [Path(p) for p in parquet_paths if Path(p).is_file() and Path(p).stat().st_size > 0]

    tmp_path = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex}.tmp")
    if not valid_paths:
        try:
            pq.write_table(pa.table({}), tmp_path)
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_path

    schemas = [pq.read_schema(p) for p in valid_paths]
    try:
        unified_schema = pa.unify_schemas(schemas, promote_options="permissive")
    except TypeError:
        unified_schema = pa.unify_schemas(schemas)

    step = max(1, int(batch_size))
    try:
        with pq.ParquetWriter(tmp_path, unified_schema, compression="snappy") as writer:
            for start_idx in range(0, len(valid_paths), step):
                batch = valid_paths[start_idx : start_idx + step]
                for p in batch:
                    tbl = pq.read_table(p)
                    aligned = _align_table_to_schema(tbl, unified_schema)
                    writer.write_table(aligned)
                    del tbl, aligned
                gc.collect()
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if delete_inputs:
        out_resolved = out_path.resolve()
        for p in valid_paths:
            if p.resolve() != out_resolved and p.exists():
                p.unlink(missing_ok=True)

    return out_path


def _open_zarr_v3_first(zarr_path: Union[str, Path], **kwargs: Any) -> xr.Dataset:
    """
    Lazily open a Zarr store trying Zarr v3 cleanly before Zarr v2 fallback.

    Always defaults ``chunks={}`` to avoid eager loading into RAM and
    passes ``consolidated=False`` for Zarr v3 stores to suppress consolidated
    metadata warnings.
    """
    zp = Path(zarr_path)
    open_kwargs = dict(kwargs)
    open_kwargs.setdefault("chunks", {})

    if "consolidated" in open_kwargs or "zarr_format" in open_kwargs:
        return xr.open_zarr(str(zp), **open_kwargs)

    is_v3_marker = (zp / "zarr.json").is_file()
    if is_v3_marker:
        return xr.open_zarr(str(zp), consolidated=False, **open_kwargs)

    # Try Zarr v3 / unconsolidated open cleanly before Zarr v2 fallback
    v3_err: Optional[Exception] = None
    try:
        return xr.open_zarr(str(zp), consolidated=False, **open_kwargs)
    except Exception as exc:
        v3_err = exc

    try:
        return xr.open_zarr(str(zp), zarr_format=2, **open_kwargs)
    except Exception:
        try:
            return xr.open_zarr(str(zp), **open_kwargs)
        except Exception:
            if v3_err is not None:
                raise v3_err
            raise


def append_to_zarr(
    ds: xr.Dataset,
    store_path: Union[str, Path],
    *,
    append_dim: str = "time",
    chunks: Optional[Dict[str, int]] = None,
) -> Path:
    """
    Write (atomically on initial creation) or append an xarray Dataset to a Zarr store.

    Uses ``zarr_format=3`` with ``consolidated=False`` on creation to avoid
    Zarr v3 consolidated metadata warnings.

    Args:
        ds: Dataset to write or append.
        store_path: Target Zarr store directory path.
        append_dim: Dimension along which to append when the store already exists.
        chunks: Optional chunking dictionary applied before writing.

    Returns:
        Path to the target Zarr store.
    """
    target = Path(store_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ds_to_write = ds.chunk(chunks) if chunks else ds

    if not target.exists() or not any(target.iterdir()):
        return atomic_write_zarr(ds_to_write, target, mode="w", zarr_format=3, consolidated=False)

    append_kwargs: Dict[str, Any] = {"mode": "a", "append_dim": append_dim}
    if (target / "zarr.json").is_file():
        append_kwargs["consolidated"] = False
    ds_to_write.to_zarr(target, **append_kwargs)
    return target


# =====================================================================
# Sub-Daily Zarr Coverage & Internal Gap Detection
# =====================================================================


def _to_utc_naive_timestamp(val: Any) -> pd.Timestamp:
    """Convert any timestamp-like object into a tz-naive UTC ``pd.Timestamp``."""
    ts = pd.Timestamp(val)
    if pd.isna(ts):
        raise ValueError(f"Cannot convert NaT/null value to UTC timestamp: {val!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _infer_temporal_step(
    timestamps: pd.DatetimeIndex,
    expected_freq: Optional[Union[str, pd.Timedelta]] = None,
) -> Optional[pd.Timedelta]:
    """Infer the regular temporal step size from a sorted unique DatetimeIndex."""
    if expected_freq is not None:
        step = pd.Timedelta(expected_freq)
        if step <= pd.Timedelta(0):
            raise ValueError(f"expected_freq must be strictly positive, got {expected_freq!r}")
        return step
    if len(timestamps) < 2:
        return None
    diffs = timestamps[1:] - timestamps[:-1]
    pos_diffs = diffs[diffs > pd.Timedelta(0)]
    if len(pos_diffs) == 0:
        return None
    return pd.Timedelta(pos_diffs.min())


def _detect_internal_gaps(
    timestamps: pd.DatetimeIndex,
    step: Optional[pd.Timedelta],
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Detect all missing inclusive ``(gap_start, gap_end)`` intervals inside a
    sorted unique ``pd.DatetimeIndex`` given expected cadence ``step``.

    Mathematical specification:
    Given sorted timestamps t_0 < t_1 < ... < t_{N-1} and cadence dt > 0,
    whenever t_{i+1} - t_i > dt, the missing inclusive interval is
    [t_i + dt, t_{i+1} - dt] (or [t_i + dt, t_{i+1} - 1us] for sub-2*dt
    irregular gaps).
    """
    if step is None or step <= pd.Timedelta(0) or len(timestamps) < 2:
        return []
    gaps: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    # Small tolerance avoids floating/ns rounding jitter while catching any >= 1 step omission
    threshold = step + pd.Timedelta(microseconds=1)
    for i in range(len(timestamps) - 1):
        t_prev = pd.Timestamp(timestamps[i])
        t_next = pd.Timestamp(timestamps[i + 1])
        diff = t_next - t_prev
        if diff > threshold:
            gap_start = t_prev + step
            gap_end = t_next - step
            if gap_end < gap_start:
                gap_end = t_next - pd.Timedelta(microseconds=1)
            if gap_start <= gap_end:
                gaps.append((gap_start, gap_end))
    return gaps


class ZarrCoverage(tuple):
    """
    Four-element tuple ``(min_time, max_time, data_vars, bbox)`` carrying
    exact sub-daily tz-naive UTC bounds plus ``timestamps``, ``freq``, and
    ``internal_gaps`` attributes.

    Fully backward-compatible with ``ex_min, ex_max, ex_vars, ex_bbox = cov``.
    """

    min_time: pd.Timestamp
    max_time: pd.Timestamp
    data_vars: Set[str]
    bbox: Optional[Tuple[float, float, float, float]]
    timestamps: pd.DatetimeIndex
    freq: Optional[pd.Timedelta]
    internal_gaps: List[Tuple[pd.Timestamp, pd.Timestamp]]

    def __new__(
        cls,
        min_time: pd.Timestamp,
        max_time: pd.Timestamp,
        data_vars: Set[str],
        bbox: Optional[Tuple[float, float, float, float]],
        *,
        timestamps: Optional[pd.DatetimeIndex] = None,
        freq: Optional[pd.Timedelta] = None,
        internal_gaps: Optional[List[Tuple[pd.Timestamp, pd.Timestamp]]] = None,
    ) -> ZarrCoverage:
        obj = super().__new__(cls, (min_time, max_time, data_vars, bbox))
        obj.min_time = min_time
        obj.max_time = max_time
        obj.data_vars = data_vars
        obj.bbox = bbox
        obj.timestamps = timestamps if timestamps is not None else pd.DatetimeIndex([min_time, max_time]).unique().sort_values()
        obj.freq = freq
        obj.internal_gaps = list(internal_gaps) if internal_gaps is not None else []
        return obj


def inspect_zarr_coverage(
    zarr_path: Union[str, Path],
    *,
    expected_freq: Optional[Union[str, pd.Timedelta]] = None,
) -> Optional[ZarrCoverage]:
    """
    Lazily inspect a local Zarr store for exact sub-daily temporal, variable,
    spatial, and internal-gap coverage.

    Tries Zarr v3 cleanly before Zarr v2 fallback with ``chunks={}``. Preserves
    exact tz-naive UTC ``pd.Timestamp`` min/max bounds (no date truncation) and
    identifies internal temporal gaps using ``expected_freq`` or the inferred
    cadence.

    Args:
        zarr_path: Local path to the Zarr store directory.
        expected_freq: Optional expected cadence (e.g., ``"1h"``, ``"30min"``,
            ``"1D"``) used to detect internal temporal gaps.

    Returns:
        ``ZarrCoverage`` 4-tuple ``(min_time, max_time, data_vars, bbox)`` with
        ``.timestamps``, ``.freq``, and ``.internal_gaps`` attributes, or
        ``None`` if the store is missing, empty, or lacks a valid time coord.
    """
    zp = Path(zarr_path)
    if not zp.exists() or not zp.is_dir() or not any(zp.iterdir()):
        return None
    try:
        with _open_zarr_v3_first(zp, chunks={}) as ds:
            if "time" not in ds.coords or ds.sizes.get("time", 0) == 0:
                return None
            raw_times = pd.to_datetime(ds["time"].values, utc=True)
            t_index = pd.DatetimeIndex(raw_times).tz_localize(None).dropna().unique().sort_values()
            if len(t_index) == 0:
                return None

            min_time = pd.Timestamp(t_index[0])
            max_time = pd.Timestamp(t_index[-1])
            step = _infer_temporal_step(t_index, expected_freq=expected_freq)
            internal_gaps = _detect_internal_gaps(t_index, step)

            data_vars = {str(v) for v in ds.data_vars}
            lat_name = "lat" if "lat" in ds.coords else ("latitude" if "latitude" in ds.coords else None)
            lon_name = "lon" if "lon" in ds.coords else ("longitude" if "longitude" in ds.coords else None)
            bbox_tuple: Optional[Tuple[float, float, float, float]] = None
            if lat_name and lon_name and ds.sizes.get(lat_name, 0) > 0 and ds.sizes.get(lon_name, 0) > 0:
                lats = np.asarray(ds[lat_name].values, dtype=float)
                lons = np.asarray(ds[lon_name].values, dtype=float)
                bbox_tuple = (float(np.nanmin(lats)), float(np.nanmin(lons)), float(np.nanmax(lats)), float(np.nanmax(lons)))

            return ZarrCoverage(
                min_time,
                max_time,
                data_vars,
                bbox_tuple,
                timestamps=t_index,
                freq=step,
                internal_gaps=internal_gaps,
            )
    except Exception:
        return None


def _is_midnight(ts: pd.Timestamp) -> bool:
    """Return True if timestamp falls exactly on 00:00:00.000000."""
    return ts.hour == 0 and ts.minute == 0 and ts.second == 0 and ts.microsecond == 0 and ts.nanosecond == 0


def _infer_fallback_step_from_bounds(
    s_ts: pd.Timestamp,
    e_ts: pd.Timestamp,
    ex_min: pd.Timestamp,
    ex_max: pd.Timestamp,
) -> pd.Timedelta:
    """Infer a sensible step size when only min/max bounds (no full index or freq) are supplied."""
    pts = (s_ts, e_ts, ex_min, ex_max)
    if all(_is_midnight(t) for t in pts):
        return pd.Timedelta(days=1)
    if all(t.minute == 0 and t.second == 0 and t.microsecond == 0 and t.nanosecond == 0 for t in pts):
        return pd.Timedelta(hours=1)
    if all(t.minute in (0, 30) and t.second == 0 and t.microsecond == 0 and t.nanosecond == 0 for t in pts):
        return pd.Timedelta(minutes=30)
    if all(t.second == 0 and t.microsecond == 0 and t.nanosecond == 0 for t in pts):
        return pd.Timedelta(minutes=1)
    return pd.Timedelta(microseconds=1)


def compute_missing_zarr_windows(
    req_start: Any,
    req_end: Any,
    existing_min: Optional[Union[pd.Timestamp, ZarrCoverage]] = None,
    existing_max: Optional[pd.Timestamp] = None,
    *,
    existing_timestamps: Optional[Sequence[Any]] = None,
    freq: Optional[Union[str, pd.Timedelta]] = None,
    coverage: Optional[ZarrCoverage] = None,
) -> Tuple[List[Tuple[pd.Timestamp, pd.Timestamp]], bool]:
    """
    Compute all uncovered sub-daily temporal intervals (head, internal gaps, and
    tail) for an existing Zarr store relative to ``[req_start, req_end]``.

    Preserves exact tz-naive UTC ``pd.Timestamp`` bounds without truncating to
    whole days. Supports both the legacy 4-argument form
    ``(req_start, req_end, ex_min, ex_max)`` and rich coverage inputs
    (``ZarrCoverage``, ``existing_timestamps``, and/or ``freq``).

    Mathematical specification:
    Given requested interval [s_ts, e_ts] and existing timestamps T subset [ex_min, ex_max]
    with cadence dt:
      - Head gap (if s_ts < ex_min): [s_ts, min(e_ts, ex_min - dt)] (needs_rebuild=True)
      - Internal gaps (clipped to [s_ts, e_ts]): all [g_s, g_e] in T with gap > dt (needs_rebuild=True)
      - Tail gap (if e_ts > ex_max): [max(s_ts, ex_max + dt), e_ts] (append-safe if alone)

    Returns:
        ``(deltas, needs_rebuild)`` where ``deltas`` is a chronological list of
        missing ``(start_ts, end_ts)`` UTC-naive intervals and ``needs_rebuild``
        is True whenever head or internal gaps prevent simple ``append_to_zarr``.
    """
    s_ts = _to_utc_naive_timestamp(req_start)
    e_ts = _to_utc_naive_timestamp(req_end)
    if s_ts > e_ts:
        raise ValueError(f"req_start ({s_ts}) cannot exceed req_end ({e_ts})")

    cov_obj: Optional[ZarrCoverage] = coverage
    if isinstance(existing_min, ZarrCoverage):
        cov_obj = existing_min
        ex_min_val: Optional[pd.Timestamp] = cov_obj.min_time
        ex_max_val: Optional[pd.Timestamp] = cov_obj.max_time
    elif cov_obj is not None:
        ex_min_val = _to_utc_naive_timestamp(existing_min) if existing_min is not None else cov_obj.min_time
        ex_max_val = _to_utc_naive_timestamp(existing_max) if existing_max is not None else cov_obj.max_time
    else:
        ex_min_val = _to_utc_naive_timestamp(existing_min) if existing_min is not None else None
        ex_max_val = _to_utc_naive_timestamp(existing_max) if existing_max is not None else None

    ts_index: Optional[pd.DatetimeIndex] = None
    if existing_timestamps is not None:
        raw_t = pd.to_datetime(list(existing_timestamps), utc=True)
        ts_index = pd.DatetimeIndex(raw_t).tz_localize(None).dropna().unique().sort_values()
        if len(ts_index) > 0:
            if ex_min_val is None:
                ex_min_val = pd.Timestamp(ts_index[0])
            if ex_max_val is None:
                ex_max_val = pd.Timestamp(ts_index[-1])
    elif cov_obj is not None:
        ts_index = cov_obj.timestamps

    if ex_min_val is None or ex_max_val is None:
        return [(s_ts, e_ts)], True

    # Determine temporal step
    step: Optional[pd.Timedelta] = None
    if freq is not None:
        step = pd.Timedelta(freq)
        if step <= pd.Timedelta(0):
            raise ValueError(f"freq must be strictly positive, got {freq!r}")
    elif ts_index is not None and len(ts_index) >= 2:
        step = _infer_temporal_step(ts_index)
    elif cov_obj is not None and cov_obj.freq is not None:
        step = cov_obj.freq

    if step is None:
        step = _infer_fallback_step_from_bounds(s_ts, e_ts, ex_min_val, ex_max_val)

    deltas: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    needs_rebuild = False

    # 1. Head gap (requires rebuild because Zarr append_dim cannot prepend)
    if s_ts < ex_min_val:
        needs_rebuild = True
        if e_ts < ex_min_val:
            head_end = e_ts
        else:
            head_end = ex_min_val - step
            if head_end < s_ts:
                head_end = min(e_ts, ex_min_val - pd.Timedelta(microseconds=1))
        if s_ts <= head_end:
            deltas.append((s_ts, head_end))

    # 2. Internal gaps clipped to [s_ts, e_ts] (requires rebuild)
    if ts_index is not None and len(ts_index) >= 2:
        raw_internal_gaps = _detect_internal_gaps(ts_index, step)
    elif cov_obj is not None:
        raw_internal_gaps = cov_obj.internal_gaps
    else:
        raw_internal_gaps = []

    for g_start, g_end in raw_internal_gaps:
        clipped_start = max(s_ts, g_start)
        clipped_end = min(e_ts, g_end)
        if clipped_start <= clipped_end:
            deltas.append((clipped_start, clipped_end))
            needs_rebuild = True

    # 3. Tail gap (append-safe when neither head nor internal gaps exist)
    if e_ts > ex_max_val:
        tail_start = max(s_ts, ex_max_val + step)
        if tail_start <= e_ts:
            deltas.append((tail_start, e_ts))

    return deltas, needs_rebuild


__all__ = [
    "TAHMO_MAX_WORKERS_CAP",
    "GHCN_MAX_WORKERS_CAP",
    "MAX_WORKERS_CAP",
    "SOURCE_MAX_WORKERS_CAPS",
    "CACHE_MANIFEST_SCHEMA_VERSION",
    "DEFAULT_HTTP_TIMEOUT",
    "DEFAULT_EARTHACCESS_TIMEOUT",
    "get_default_user_agent",
    "clamp_max_workers",
    "get_available_memory_mb",
    "allocate_worker_budget",
    "stream_merge_parquet",
    "append_to_zarr",
    "ZarrCoverage",
    "inspect_zarr_coverage",
    "compute_missing_zarr_windows",
    "SOURCE_PROGRESS_PROFILES",
    "make_progress_bar",
    "RateLimiter",
    "retry_with_backoff",
    "http_get_bytes",
    "configure_http_session_timeout",
    "earthaccess_timeout_scope",
    "atomic_write_file",
    "atomic_write_parquet",
    "atomic_write_zarr",
    "unpack_if_zip",
    "compute_parameter_hash",
    "ExtractionManifestSummary",
    "ExtractionCache",
    "ExtractionEstimate",
    "estimate_extraction",
]
