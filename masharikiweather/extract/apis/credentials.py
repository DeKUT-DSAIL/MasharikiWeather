"""
Credentials and Authentication Management for MasharikiWeather APIs.

Provides a unified Bring Your Own Key (BYOK) credential manager that discovers
authentication secrets from direct parameters, environment variables,
local .env files, configuration files (~/.cdsapirc, ~/.netrc, HF token cache),
and Google Colab userdata as a last resort.
"""

from __future__ import annotations

import logging
import netrc
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import pandas as pd
from dotenv import dotenv_values

logger = logging.getLogger("MasharikiWeather.Extract.Credentials")

DEFAULT_CDS_URL: str = "https://cds.climate.copernicus.eu/api"

_TAHMO_KEY_ALIASES: Tuple[str, ...] = ("TAHMO_API_KEY", "TAHMO_KEY")
_TAHMO_SECRET_ALIASES: Tuple[str, ...] = ("TAHMO_API_SECRET", "TAHMO_SECRET")

_CDS_KEY_ALIASES: Tuple[str, ...] = ("CDSAPI_KEY", "CDS_API_KEY", "CDS_KEY")
_CDS_URL_ALIASES: Tuple[str, ...] = ("CDSAPI_URL", "CDS_API_URL", "CDS_URL")

_EARTHDATA_USER_ALIASES: Tuple[str, ...] = ("EARTHDATA_USERNAME", "EARTHDATA_USER")
_EARTHDATA_PASS_ALIASES: Tuple[str, ...] = ("EARTHDATA_PASSWORD", "EARTHDATA_PASS")
_EARTHDATA_TOKEN_ALIASES: Tuple[str, ...] = ("EARTHDATA_TOKEN", "EDL_TOKEN")

_HF_TOKEN_ALIASES: Tuple[str, ...] = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN")


class CredentialsError(Exception):
    """Raised when required API credentials cannot be located."""

    def __init__(self, service: str, message: str, resolution_hints: Optional[List[str]] = None) -> None:
        """Initialize CredentialsError with service identifier, diagnostic explanation, and resolution guidance."""
        self.service = service
        self.resolution_hints = resolution_hints or []
        hint_text = "\n".join(f"  - {h}" for h in self.resolution_hints)
        full_msg = f"Credentials missing or invalid for '{service}': {message}"
        if self.resolution_hints:
            full_msg += f"\nHow to provide credentials:\n{hint_text}"
        super().__init__(full_msg)


def _clean_str(val: Optional[Any]) -> Optional[str]:
    """Return a stripped non-empty string, or None when absent or blank."""
    if val is None:
        return None
    text = str(val).strip()
    return text if text else None


def _first_value(mapping: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    """Return the first non-empty stripped value from mapping matching keys in order."""
    for key in keys:
        val = _clean_str(mapping.get(key))
        if val is not None:
            return val
    return None


def _first_env(keys: Sequence[str]) -> Optional[str]:
    """Return the first non-empty stripped environment variable matching keys in order."""
    for key in keys:
        val = _clean_str(os.environ.get(key))
        if val is not None:
            return val
    return None


def _dedupe_paths(paths: Iterable[Path]) -> List[Path]:
    """Deduplicate filesystem paths while preserving original precedence order."""
    seen: set[Path] = set()
    unique: List[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def parse_date(date_val: Union[str, datetime, date, pd.Timestamp]) -> pd.Timestamp:
    """
    Parse date or timestamp input into a normalized timezone-naive UTC pandas Timestamp.

    Delegates to :func:`masharikiweather.extract.apis.base.parse_utc_naive`, converting
    timezone-aware inputs via UTC before dropping tzinfo.

    Parameters
    ----------
    date_val : Union[str, datetime, date, pd.Timestamp]
        Input temporal representation.

    Returns
    -------
    pd.Timestamp
        Timezone-naive UTC pandas Timestamp representation.
    """
    from .base import parse_utc_naive

    return parse_utc_naive(date_val)


def parse_date_range(
    start_date: Union[str, datetime, date, pd.Timestamp],
    end_date: Union[str, datetime, date, pd.Timestamp],
    *,
    inclusive_date_only: bool = True,
    hourly_end: bool = False,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Validate and return normalized UTC-naive start and end timestamps ensuring start <= end.

    Delegates to :func:`masharikiweather.extract.apis.base.parse_date_bounds`. When
    ``inclusive_date_only=True`` (the default), date-only ``end_date`` inputs such as
    ``date(2024, 1, 15)`` or ``"2024-01-15"`` expand to ``23:59:59.999999`` (or
    ``23:00:00`` when ``hourly_end=True``), while explicit timestamps preserve precision.

    Mathematical docstring:
    Temporal interval: [t_start, t_end] in UTC-naive coordinates with t_start <= t_end.

    Parameters
    ----------
    start_date : Union[str, datetime, date, pd.Timestamp]
        Initial timestamp or date.
    end_date : Union[str, datetime, date, pd.Timestamp]
        Terminal timestamp or date.
    inclusive_date_only : bool, default=True
        Expand date-only ``end_date`` values to end of day.
    hourly_end : bool, default=False
        When expanding date-only ``end_date``, expand to ``23:00:00`` instead of
        ``23:59:59.999999``.

    Returns
    -------
    Tuple[pd.Timestamp, pd.Timestamp]
        Normalized (start_timestamp, end_timestamp).
    """
    from .base import parse_date_bounds

    return parse_date_bounds(
        start_date,
        end_date,
        inclusive_date_only=inclusive_date_only,
        hourly_end=hourly_end,
    )


def _parse_env_file(path: Union[str, Path]) -> Dict[str, str]:
    """
    Parse a key=value .env file using python-dotenv.

    Supports ``export KEY=VAL``, single/double quotes, and inline ``#`` comments.
    """
    env_path = Path(path).expanduser().resolve()
    if not env_path.is_file():
        return {}

    raw = dotenv_values(env_path)
    parsed: Dict[str, str] = {}
    for key, val in raw.items():
        if not key or val is None:
            continue
        clean_key = str(key).strip()
        clean_val = str(val).strip()
        if clean_key:
            parsed[clean_key] = clean_val
    return parsed


def _parse_cdsapirc(path: Union[str, Path]) -> Dict[str, str]:
    """
    Parse standard CDS API configuration file (~/.cdsapirc).

    Expected format:
      url: https://cds.climate.copernicus.eu/api
      key: <cds-api-key>
    """
    rc_path = Path(path).expanduser().resolve()
    if not rc_path.is_file():
        return {}

    parsed: Dict[str, str] = {}
    with open(rc_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                parsed[k.strip().lower()] = v.strip().strip("'\"")
    return parsed


class CredentialsManager:
    """
    Discovers, verifies, and manages credentials across supported weather and satellite services.
    Adheres to Bring Your Own Key (BYOK) architecture.
    """

    @classmethod
    def _get_colab_secret(cls, key: str) -> Optional[str]:
        r"""
        Safely retrieve secret from Google Colab userdata when executing within Colab.

        Logs a warning when Colab secret retrieval fails (e.g., ``NotebookAccessError``
        or ``SecretNotFoundError``) instead of silently swallowing access errors.

        Mathematical docstring:
        f: key \in String -> secret \in String \cup {None}

        Parameters
        ----------
        key : str
            Secret identifier name.

        Returns
        -------
        Optional[str]
            Discovered secret value if running in Colab and present, else None.
        """
        try:
            from google.colab import userdata
        except ImportError:
            return None

        try:
            val = userdata.get(key)
        except Exception as exc:
            logger.warning(
                "Colab userdata lookup failed for secret '%s' (%s): %s",
                key,
                type(exc).__name__,
                exc,
            )
            return None

        return _clean_str(val)

    @classmethod
    def _get_first_colab_secret(cls, keys: Sequence[str]) -> Optional[str]:
        """Return the first available secret from Colab userdata matching keys in order."""
        for key in keys:
            val = cls._get_colab_secret(key)
            if val is not None:
                return val
        return None

    @classmethod
    def _get_candidate_env_paths(
        cls,
        env_file: Optional[Union[str, Path]] = None,
        env_var: Optional[str] = None,
    ) -> List[Path]:
        """
        Generate ordered, deduplicated candidate search paths for .env files.

        Precedence order:
        1. Explicit ``env_file`` parameter (strictly highest priority).
        2. Environment variable override ``env_var`` (e.g., ``TAHMO_ENV_FILE``), if set.
        3. ``.env`` in the current working directory.
        4. ``.env`` in the user's home directory.
        """
        candidates: List[Path] = []
        if env_file is not None:
            candidates.append(Path(env_file).expanduser().resolve())
        if env_var:
            override = _clean_str(os.environ.get(env_var))
            if override is not None:
                candidates.append(Path(override).expanduser().resolve())
        candidates.append((Path.cwd() / ".env").resolve())
        candidates.append((Path.home() / ".env").resolve())
        return _dedupe_paths(candidates)

    @classmethod
    def _get_netrc_candidate_paths(cls) -> List[Path]:
        """
        Generate ordered, deduplicated netrc candidate paths across POSIX and Windows.

        Precedence order:
        1. ``$NETRC`` environment variable, if set.
        2. ``$HOME/.netrc`` (when ``HOME`` is set) and ``~/.netrc``.
        3. ``%USERPROFILE%/_netrc`` (Windows convention) and ``~/_netrc``.
        """
        candidates: List[Path] = []
        netrc_env = _clean_str(os.environ.get("NETRC"))
        if netrc_env is not None:
            candidates.append(Path(netrc_env).expanduser().resolve())

        home_env = _clean_str(os.environ.get("HOME"))
        if home_env is not None:
            candidates.append((Path(home_env).expanduser() / ".netrc").resolve())
        candidates.append((Path.home() / ".netrc").resolve())

        userprofile = _clean_str(os.environ.get("USERPROFILE"))
        if userprofile is not None:
            candidates.append((Path(userprofile).expanduser() / "_netrc").resolve())
        candidates.append((Path.home() / "_netrc").resolve())

        return _dedupe_paths(candidates)

    @classmethod
    def _get_hf_token_file_paths(cls) -> List[Path]:
        """Generate ordered, deduplicated local HuggingFace token file candidate paths."""
        candidates: List[Path] = []
        hf_token_path = _clean_str(os.environ.get("HF_TOKEN_PATH"))
        if hf_token_path is not None:
            candidates.append(Path(hf_token_path).expanduser().resolve())

        hf_home = _clean_str(os.environ.get("HF_HOME"))
        if hf_home is not None:
            candidates.append((Path(hf_home).expanduser() / "token").resolve())

        candidates.append((Path.home() / ".cache" / "huggingface" / "token").resolve())
        return _dedupe_paths(candidates)

    @classmethod
    def get_tahmo_credentials(
        cls,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
    ) -> Dict[str, str]:
        """
        Discover TAHMO DataHub credentials.

        Requires paired ``api_key`` and ``api_secret`` from the SAME source; never mixes
        a key from one source with a secret from another.

        Resolution precedence:
        1. Direct ``api_key`` and ``api_secret`` arguments (paired).
        2. Environment variables ``TAHMO_API_KEY``/``TAHMO_KEY`` and
           ``TAHMO_API_SECRET``/``TAHMO_SECRET`` (paired).
        3. Local ``.env`` files (explicit ``env_file`` > ``TAHMO_ENV_FILE`` >
           ``./.env`` > ``~/.env``), requiring both key and secret in the same file.
        4. Google Colab ``userdata`` (paired), probed only after local sources.

        Mathematical docstring:
        Output authentication mapping: {'api_key': str, 'api_secret': str}

        Returns
        -------
        Dict[str, str]
            Dictionary containing 'api_key' and 'api_secret'.
        """
        hints = [
            "Pass explicitly: get_tahmo_credentials(api_key='...', api_secret='...')",
            "Set environment variables: export TAHMO_API_KEY='...' and export TAHMO_API_SECRET='...'",
            "Provide an optional env_file argument or create a .env file containing both TAHMO_API_KEY and TAHMO_API_SECRET.",
        ]

        arg_key = _clean_str(api_key)
        arg_secret = _clean_str(api_secret)
        if arg_key and arg_secret:
            return {"api_key": arg_key, "api_secret": arg_secret}
        if arg_key or arg_secret:
            raise CredentialsError(
                "TAHMO DataHub",
                "Partial direct credentials provided: both api_key and api_secret must be supplied from the same source.",
                hints,
            )

        env_key = _first_env(_TAHMO_KEY_ALIASES)
        env_secret = _first_env(_TAHMO_SECRET_ALIASES)
        if env_key and env_secret:
            return {"api_key": env_key, "api_secret": env_secret}
        if env_key or env_secret:
            logger.warning(
                "Ignoring incomplete TAHMO environment credentials; both key and secret must be set together."
            )

        candidate_paths = cls._get_candidate_env_paths(env_file=env_file, env_var="TAHMO_ENV_FILE")
        for path in candidate_paths:
            if path.is_file():
                parsed = _parse_env_file(path)
                k = _first_value(parsed, _TAHMO_KEY_ALIASES)
                s = _first_value(parsed, _TAHMO_SECRET_ALIASES)
                if k and s:
                    return {"api_key": k, "api_secret": s}
                if k or s:
                    logger.warning(
                        "Ignoring incomplete TAHMO credentials in '%s'; both key and secret must reside in the same file.",
                        path,
                    )

        colab_key = cls._get_first_colab_secret(_TAHMO_KEY_ALIASES)
        colab_secret = cls._get_first_colab_secret(_TAHMO_SECRET_ALIASES)
        if colab_key and colab_secret:
            return {"api_key": colab_key, "api_secret": colab_secret}

        raise CredentialsError("TAHMO DataHub", "Missing API key or API secret.", hints)

    @classmethod
    def get_cds_credentials(
        cls,
        url: Optional[str] = None,
        key: Optional[str] = None,
        cds_url: Optional[str] = None,
        cds_key: Optional[str] = None,
        rc_file: Optional[Union[str, Path]] = None,
        cds_rc_file: Optional[Union[str, Path]] = None,
        env_file: Optional[Union[str, Path]] = None,
    ) -> Dict[str, str]:
        """
        Discover Copernicus Climate Data Store (CDS) credentials.

        Resolution precedence:
        1. Direct function arguments (``key``/``cds_key``, ``url``/``cds_url``).
        2. Environment variables ``CDSAPI_KEY`` / ``CDS_API_KEY`` / ``CDS_KEY`` and
           ``CDSAPI_URL`` / ``CDS_API_URL`` / ``CDS_URL``.
        3. Explicit ``rc_file`` / ``cds_rc_file`` if provided.
        4. Explicit ``env_file`` if provided.
        5. Default CDS RC files (``$CDSAPI_RC`` then ``~/.cdsapirc``) when no explicit
           ``rc_file`` was given.
        6. Remaining local ``.env`` candidates (``CDS_ENV_FILE``, ``./.env``, ``~/.env``).
        7. Google Colab ``userdata`` (probed only after local sources).

        Raises :class:`CredentialsError` when no CDS API key can be discovered.

        Mathematical docstring:
        Output authentication mapping: {'url': str, 'key': str}

        Returns
        -------
        Dict[str, str]
            Dictionary containing non-empty 'url' and 'key'.
        """
        arg_url = _clean_str(url) or _clean_str(cds_url)
        arg_key = _clean_str(key) or _clean_str(cds_key)
        env_url = _first_env(_CDS_URL_ALIASES)

        if arg_key:
            return {"url": arg_url or env_url or DEFAULT_CDS_URL, "key": arg_key}

        env_key = _first_env(_CDS_KEY_ALIASES)
        if env_key:
            return {"url": arg_url or env_url or DEFAULT_CDS_URL, "key": env_key}

        explicit_rc = rc_file or cds_rc_file
        if explicit_rc is not None:
            rc_path = Path(explicit_rc).expanduser().resolve()
            if rc_path.is_file():
                parsed_rc = _parse_cdsapirc(rc_path)
                found_key = _clean_str(parsed_rc.get("key"))
                found_url = _clean_str(parsed_rc.get("url"))
                if found_key:
                    return {"url": arg_url or env_url or found_url or DEFAULT_CDS_URL, "key": found_key}

        if env_file is not None:
            env_path = Path(env_file).expanduser().resolve()
            if env_path.is_file():
                parsed_env = _parse_env_file(env_path)
                found_key = _first_value(parsed_env, _CDS_KEY_ALIASES)
                found_url = _first_value(parsed_env, _CDS_URL_ALIASES)
                if found_key:
                    return {"url": arg_url or env_url or found_url or DEFAULT_CDS_URL, "key": found_key}

        if explicit_rc is None:
            rc_candidates: List[Path] = []
            cdsapi_rc_env = _clean_str(os.environ.get("CDSAPI_RC"))
            if cdsapi_rc_env is not None:
                rc_candidates.append(Path(cdsapi_rc_env).expanduser().resolve())
            rc_candidates.append((Path.home() / ".cdsapirc").resolve())

            for rc_path in _dedupe_paths(rc_candidates):
                if rc_path.is_file():
                    parsed_rc = _parse_cdsapirc(rc_path)
                    found_key = _clean_str(parsed_rc.get("key"))
                    found_url = _clean_str(parsed_rc.get("url"))
                    if found_key:
                        return {"url": arg_url or env_url or found_url or DEFAULT_CDS_URL, "key": found_key}

        candidate_paths = cls._get_candidate_env_paths(env_file=env_file, env_var="CDS_ENV_FILE")
        for path in candidate_paths:
            if path.is_file():
                parsed_env = _parse_env_file(path)
                found_key = _first_value(parsed_env, _CDS_KEY_ALIASES)
                found_url = _first_value(parsed_env, _CDS_URL_ALIASES)
                if found_key:
                    return {"url": arg_url or env_url or found_url or DEFAULT_CDS_URL, "key": found_key}

        colab_key = cls._get_first_colab_secret(_CDS_KEY_ALIASES)
        if colab_key:
            colab_url = arg_url or env_url or cls._get_first_colab_secret(_CDS_URL_ALIASES) or DEFAULT_CDS_URL
            return {"url": colab_url, "key": colab_key}

        hints = [
            "Export environment variable: export CDSAPI_KEY='your-cds-api-key' (or CDS_API_KEY / CDS_KEY)",
            "Add your key to ~/.cdsapirc (or set CDSAPI_RC): url: https://cds.climate.copernicus.eu/api and key: <your-cds-api-key>",
            "Add CDSAPI_KEY=<your-cds-api-key> to a .env file or pass env_file=...",
            "Pass cds_key='your-cds-api-key' directly to the extractor or method.",
            "Consult the official Copernicus CDS User Guide: https://cds.climate.copernicus.eu/user-guide",
        ]
        raise CredentialsError("Copernicus CDS", "Missing CDS API key.", hints)

    @classmethod
    def get_cds_api_key(
        cls,
        key: Optional[str] = None,
        rc_file: Optional[Union[str, Path]] = None,
        env_file: Optional[Union[str, Path]] = None,
    ) -> str:
        """
        Discover Copernicus CDS API key string from direct argument, environment, RC file, .env, or Colab.

        Parameters
        ----------
        key : Optional[str]
            Directly provided CDS API key.
        rc_file : Optional[Union[str, Path]]
            Custom path to .cdsapirc file.
        env_file : Optional[Union[str, Path]]
            Optional path to .env file.

        Returns
        -------
        str
            Discovered CDS API key string.
        """
        creds = cls.get_cds_credentials(key=key, rc_file=rc_file, env_file=env_file)
        return creds["key"]

    @classmethod
    def get_earthdata_credentials(
        cls,
        username: Optional[str] = None,
        password: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
    ) -> Dict[str, str]:
        """
        Discover NASA Earthdata / Earth Access credentials.

        Requires paired username and password from the SAME source (or a standalone bearer
        token) and probes all local environment variables and files before Colab userdata.

        Resolution precedence:
        1. Direct ``username``/``password`` (paired) or ``token`` arguments.
        2. Environment variables ``EARTHDATA_USERNAME``/``EARTHDATA_USER``,
           ``EARTHDATA_PASSWORD``/``EARTHDATA_PASS``, ``EARTHDATA_TOKEN``/``EDL_TOKEN``.
        3. Explicit ``env_file`` argument if provided.
        4. Netrc files (``$NETRC``, ``$HOME/.netrc``, ``~/.netrc``, ``%USERPROFILE%/_netrc``,
           ``~/_netrc``).
        5. Remaining ``.env`` candidates (``EARTHDATA_ENV_FILE``, ``./.env``, ``~/.env``).
        6. Google Colab ``userdata`` (probed only after local sources).

        Mathematical docstring:
        Output authentication mapping: {'username': str, 'password': str} (and optional 'token': str)

        Returns
        -------
        Dict[str, str]
            Dictionary containing credentials.
        """
        hints = [
            "Pass explicitly: get_earthdata_credentials(username='...', password='...') or get_earthdata_credentials(token='...')",
            "Set environment variables: export EARTHDATA_USERNAME='...' and export EARTHDATA_PASSWORD='...' (or export EARTHDATA_TOKEN='...')",
            "Configure $NETRC, ~/.netrc, or %USERPROFILE%\\_netrc with machine urs.earthdata.nasa.gov login <username> password <password>",
            "Provide an optional env_file argument or create a .env file with EARTHDATA_USERNAME and EARTHDATA_PASSWORD.",
            "Register for a free NASA Earthdata account at https://urs.earthdata.nasa.gov/",
        ]

        arg_user = _clean_str(username)
        arg_pwd = _clean_str(password)
        arg_tok = _clean_str(token)
        if arg_user and arg_pwd:
            res = {"username": arg_user, "password": arg_pwd}
            if arg_tok:
                res["token"] = arg_tok
            return res
        if arg_tok and not arg_user and not arg_pwd:
            return {"token": arg_tok, "username": "", "password": arg_tok}
        if arg_user or arg_pwd:
            if arg_tok:
                return {"token": arg_tok, "username": arg_user or "", "password": arg_pwd or arg_tok}
            raise CredentialsError(
                "NASA Earthdata / IMERG",
                "Partial direct credentials provided: both username and password must be supplied from the same source.",
                hints,
            )

        env_user = _first_env(_EARTHDATA_USER_ALIASES)
        env_pwd = _first_env(_EARTHDATA_PASS_ALIASES)
        env_tok = _first_env(_EARTHDATA_TOKEN_ALIASES)
        if env_user and env_pwd:
            res = {"username": env_user, "password": env_pwd}
            if env_tok:
                res["token"] = env_tok
            return res
        if env_tok:
            return {"token": env_tok, "username": "", "password": env_tok}
        if env_user or env_pwd:
            logger.warning(
                "Ignoring incomplete Earthdata environment credentials; both username and password must be set together."
            )

        if env_file is not None:
            env_path = Path(env_file).expanduser().resolve()
            if env_path.is_file():
                parsed = _parse_env_file(env_path)
                u = _first_value(parsed, _EARTHDATA_USER_ALIASES)
                p = _first_value(parsed, _EARTHDATA_PASS_ALIASES)
                t = _first_value(parsed, _EARTHDATA_TOKEN_ALIASES)
                if u and p:
                    res = {"username": u, "password": p}
                    if t:
                        res["token"] = t
                    return res
                if t:
                    return {"token": t, "username": "", "password": t}

        for netrc_path in cls._get_netrc_candidate_paths():
            if netrc_path.is_file():
                try:
                    parsed_netrc = netrc.netrc(str(netrc_path))
                    auth = parsed_netrc.authenticators("urs.earthdata.nasa.gov")
                    if not auth:
                        auth = parsed_netrc.authenticators("default")
                    if auth:
                        u, _, p = auth
                        u_clean = _clean_str(u)
                        p_clean = _clean_str(p)
                        if u_clean and p_clean:
                            return {"username": u_clean, "password": p_clean}
                except Exception as exc:
                    logger.warning("Failed to parse netrc file '%s': %s", netrc_path, exc)

        candidate_paths = cls._get_candidate_env_paths(env_file=env_file, env_var="EARTHDATA_ENV_FILE")
        for path in candidate_paths:
            if path.is_file():
                parsed = _parse_env_file(path)
                u = _first_value(parsed, _EARTHDATA_USER_ALIASES)
                p = _first_value(parsed, _EARTHDATA_PASS_ALIASES)
                t = _first_value(parsed, _EARTHDATA_TOKEN_ALIASES)
                if u and p:
                    res = {"username": u, "password": p}
                    if t:
                        res["token"] = t
                    return res
                if t:
                    return {"token": t, "username": "", "password": t}
                if u or p:
                    logger.warning(
                        "Ignoring incomplete Earthdata credentials in '%s'; both username and password must reside in the same file.",
                        path,
                    )

        colab_user = cls._get_first_colab_secret(_EARTHDATA_USER_ALIASES)
        colab_pwd = cls._get_first_colab_secret(_EARTHDATA_PASS_ALIASES)
        colab_tok = cls._get_first_colab_secret(_EARTHDATA_TOKEN_ALIASES)
        if colab_user and colab_pwd:
            res = {"username": colab_user, "password": colab_pwd}
            if colab_tok:
                res["token"] = colab_tok
            return res
        if colab_tok:
            return {"token": colab_tok, "username": "", "password": colab_tok}

        raise CredentialsError("NASA Earthdata / IMERG", "Missing Earthdata username/password or token.", hints)

    @classmethod
    def get_hf_token(
        cls,
        token: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
    ) -> Optional[str]:
        """
        Discover a HuggingFace Hub access token.

        Resolution precedence:
        1. Direct ``token`` argument.
        2. Environment variables ``HF_TOKEN`` or ``HUGGINGFACE_HUB_TOKEN``.
        3. Local ``.env`` candidates (explicit ``env_file`` > ``HF_ENV_FILE`` >
           ``./.env`` > ``~/.env``).
        4. Local HuggingFace token files (``$HF_TOKEN_PATH``, ``$HF_HOME/token``,
           ``~/.cache/huggingface/token``).
        5. Google Colab ``userdata`` (``HF_TOKEN``, ``HUGGINGFACE_HUB_TOKEN``).

        Parameters
        ----------
        token : Optional[str]
            Directly provided HuggingFace access token.
        env_file : Optional[Union[str, Path]]
            Optional path to a .env file.

        Returns
        -------
        Optional[str]
            Discovered token string if present, else None.
        """
        direct = _clean_str(token)
        if direct is not None:
            return direct

        env_tok = _first_env(_HF_TOKEN_ALIASES)
        if env_tok is not None:
            return env_tok

        candidate_paths = cls._get_candidate_env_paths(env_file=env_file, env_var="HF_ENV_FILE")
        for path in candidate_paths:
            if path.is_file():
                parsed = _parse_env_file(path)
                found = _first_value(parsed, _HF_TOKEN_ALIASES)
                if found is not None:
                    return found

        for tok_path in cls._get_hf_token_file_paths():
            if tok_path.is_file():
                try:
                    raw_tok = tok_path.read_text(encoding="utf-8", errors="ignore")
                    cleaned = _clean_str(raw_tok)
                    if cleaned is not None:
                        return cleaned
                except Exception as exc:
                    logger.warning("Failed to read HuggingFace token file '%s': %s", tok_path, exc)

        return cls._get_first_colab_secret(_HF_TOKEN_ALIASES)

    @classmethod
    def inspect_status(cls, env_file: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Inspect discovery status for all supported data provider credentials.
        Returns a dictionary mapping service name to discovery status and masked details.

        Mathematical docstring:
        f: Optional[Path] -> Dict[str, Dict[str, Any]]
        """
        services: Dict[str, Dict[str, Any]] = {}

        # TAHMO DataHub
        try:
            t_creds = cls.get_tahmo_credentials(env_file=env_file)
            services["TAHMO DataHub"] = {
                "available": True,
                "api_key_preview": t_creds["api_key"][:4] + "..." if len(t_creds["api_key"]) > 4 else "present",
            }
        except Exception as e:
            services["TAHMO DataHub"] = {"available": False, "error": str(e)}

        # Copernicus CDS
        try:
            c_creds = cls.get_cds_credentials(env_file=env_file)
            services["Copernicus CDS"] = {
                "available": True,
                "api_url": c_creds.get("url", DEFAULT_CDS_URL),
            }
        except Exception as e:
            services["Copernicus CDS"] = {"available": False, "error": str(e)}

        # NASA Earthdata
        try:
            e_creds = cls.get_earthdata_credentials(env_file=env_file)
            services["NASA Earthdata"] = {
                "available": True,
                "username": e_creds.get("username", "present") or "token",
            }
        except Exception as e:
            services["NASA Earthdata"] = {"available": False, "error": str(e)}

        # HuggingFace Hub
        hf_tok = cls.get_hf_token(env_file=env_file)
        if hf_tok:
            services["HuggingFace Hub"] = {
                "available": True,
                "token_preview": hf_tok[:4] + "..." if len(hf_tok) > 4 else "present",
            }
        else:
            services["HuggingFace Hub"] = {
                "available": False,
                "error": "No HuggingFace token found in environment, .env, local cache, or Colab userdata.",
            }

        return services


def get_credentials(service: str, **kwargs: Any) -> Dict[str, Any]:
    """
    Unified entry point to discover and retrieve credentials for an external service.

    Parameters
    ----------
    service : str
        Service identifier ('tahmo', 'earthdata', 'imerg', 'cds', 'era5', 'cds_insitu',
        'huggingface', 'hf').
    **kwargs : Any
        Direct credential arguments and aliases passed directly to the service retriever.
        Supported keywords:
        - TAHMO: api_key, api_secret, env_file
        - CDS/ERA5/In-Situ: key, url, cds_key, cds_url, rc_file, cds_rc_file, env_file
        - Earthdata/IMERG: username, password, token, env_file
        - HuggingFace: token, env_file

    Returns
    -------
    Dict[str, Any]
        Credentials dictionary for the requested service.
    """
    srv = service.strip().lower()
    if srv in ("tahmo", "tahmo_datahub"):
        return CredentialsManager.get_tahmo_credentials(
            api_key=kwargs.get("api_key"),
            api_secret=kwargs.get("api_secret"),
            env_file=kwargs.get("env_file"),
        )
    elif srv in ("earthdata", "imerg", "nasa", "earth_access"):
        return CredentialsManager.get_earthdata_credentials(
            username=kwargs.get("username") or kwargs.get("user"),
            password=kwargs.get("password") or kwargs.get("pwd"),
            token=kwargs.get("token"),
            env_file=kwargs.get("env_file"),
        )
    elif srv in ("cds", "era5", "copernicus", "cds_insitu"):
        return CredentialsManager.get_cds_credentials(
            url=kwargs.get("url"),
            key=kwargs.get("key"),
            cds_url=kwargs.get("cds_url"),
            cds_key=kwargs.get("cds_key"),
            rc_file=kwargs.get("rc_file"),
            cds_rc_file=kwargs.get("cds_rc_file"),
            env_file=kwargs.get("env_file"),
        )
    elif srv in ("huggingface", "hf", "huggingface_hub"):
        tok = CredentialsManager.get_hf_token(
            token=kwargs.get("token"),
            env_file=kwargs.get("env_file"),
        )
        if not tok:
            raise CredentialsError(
                "HuggingFace Hub",
                "Missing HuggingFace access token.",
                [
                    "Set environment variable: export HF_TOKEN='hf_...'",
                    "Add HF_TOKEN='hf_...' to a .env file or pass env_file=...",
                    "Store token at ~/.cache/huggingface/token or $HF_HOME/token.",
                ],
            )
        return {"token": tok}
    else:
        raise ValueError(
            f"Unknown service '{service}'. Supported: 'tahmo', 'earthdata', 'imerg', 'cds', 'era5', 'cds_insitu', 'huggingface', 'hf'."
        )


get_cds_api_key = CredentialsManager.get_cds_api_key
get_hf_token = CredentialsManager.get_hf_token
