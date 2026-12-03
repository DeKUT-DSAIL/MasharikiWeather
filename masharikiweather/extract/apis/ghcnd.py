"""
GHCN Pipeline for MasharikiWeather (GHCN-Daily & GHCN-Hourly).

Unified NOAA Global Historical Climatology Network extraction engine supporting:
- NOAA GHCN-Daily (GHCN-D) via AWS S3 Open Data Parquet (with PyArrow predicate
  pushdown) and NOAA NCEI per-station CSV fallback.
- NOAA GHCN-Hourly (GHCNh) via NCEI annual Parquet/PSV and full period-of-record
  archives with companion ``*_Quality_Code`` filtering.
- Spatial bounding-box intersection and regional station discovery.
- Physical unit harmonization, quality-control sanitization prior to derived
  variables, tz-naive UTC canonical wide/semi-wide outputs, and atomic writes.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import gc
import io
import logging
import os
import pathlib
import shutil
import warnings
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
    HAS_PYARROW = False

from .base import (
    AFRICA_BBOX,
    BaseStationExtractor,
    SpatialBoundingBox,
    clamp_max_workers,
    parse_date_bounds,
    parse_spatial_bbox,
    parse_utc_naive,
)
from .registry import SourceRegistry, register_source
from .resilience import (
    ExtractionEstimate,
    RateLimiter,
    _extract_http_status_code,
    atomic_write_file,
    atomic_write_parquet,
    compute_parameter_hash,
    get_available_memory_mb,
    http_get_bytes,
    stream_merge_parquet,
)
from .storage import MetadataCatalogWriter
from .units import canonicalize_variable_name, get_aggregation_method

logger = logging.getLogger("MasharikiWeather.GHCN")


# =====================================================================
# 1. African Regional Definitions & Lexicons
# =====================================================================

DEFAULT_KENYA_BOUNDS: Dict[str, float] = {
    "min_lat": -4.9,
    "max_lat": 5.0,
    "min_lon": 33.5,
    "max_lon": 42.0,
}

AFRICAN_REGIONS: Dict[str, List[str]] = {
    "kenya": ["KE"],
    "ke": ["KE"],
    "east_africa": ["KE", "TZ", "UG", "RW", "BY", "ET", "ER", "SO", "DJ", "SS"],
    "west_africa": [
        "NI", "GH", "SG", "IV", "ML", "UV", "NG", "GV", "PU",
        "BN", "TO", "LI", "SL", "GA", "CD",
    ],
    "southern_africa": [
        "SF", "ZI", "ZA", "MZ", "BC", "WA", "LT", "WZ", "MI", "AO",
    ],
    "north_africa": ["EG", "AG", "MO", "TS", "LY", "SU", "WI"],
    "central_africa": ["CG", "CF", "CM", "GB", "CT", "CD", "EK"],
}

CONTINENT_REGIONS: Dict[str, List[str]] = {
    "africa": list({c for cs in AFRICAN_REGIONS.values() for c in cs}),
    "all_africa": list({c for cs in AFRICAN_REGIONS.values() for c in cs}),
    "europe": [
        "NL", "GM", "FR", "UK", "IT", "SP", "BE", "SW", "SZ", "AU", "PL",
        "NO", "FI", "DA", "EI", "PO", "GR", "HU", "CZ", "LO", "RO", "BU",
        "HR", "SI", "BK", "EN", "LG", "LH", "MD", "AL", "IC", "LU", "MT",
    ],
    "north_america": [
        "US", "CA", "MX", "GL", "CU", "JM", "HA", "DR", "BF", "BH",
        "CS", "GT", "HO", "ES", "NU", "PM",
    ],
    "south_america": [
        "BR", "AR", "CI", "CO", "PE", "VE", "BL", "EC", "PA", "UY",
        "GY", "SR", "GF",
    ],
    "asia": [
        "CH", "IN", "JA", "KS", "KN", "ID", "TH", "VM", "RP", "MY",
        "PK", "BG", "SA", "AE", "TU", "IS", "IR", "IZ", "KU", "QA",
        "OM", "YE", "SY", "LE", "JO",
    ],
    "oceania": ["AS", "NZ", "FJ", "PP", "NC", "VA", "WS", "TO"],
}

GLOBAL_REGIONS: Dict[str, List[str]] = {
    **AFRICAN_REGIONS,
    **CONTINENT_REGIONS,
}


# Standard GHCN-Daily Lexicon mapping aliases to (NOAA element, unit conversion)
GHCNDailyLexicon: Dict[str, Tuple[str, Callable[[Any], Any]]] = {
    # 1. Temperature metrics (tenths of degC -> degC)
    "2m_temperature_max": ("TMAX", lambda x: x / 10.0),
    "2m_temperature_maximum": ("TMAX", lambda x: x / 10.0),
    "t2m_max": ("TMAX", lambda x: x / 10.0),
    "tmax": ("TMAX", lambda x: x / 10.0),
    "max_temp": ("TMAX", lambda x: x / 10.0),
    "maximum_temperature": ("TMAX", lambda x: x / 10.0),
    "2m_temperature_min": ("TMIN", lambda x: x / 10.0),
    "2m_temperature_minimum": ("TMIN", lambda x: x / 10.0),
    "t2m_min": ("TMIN", lambda x: x / 10.0),
    "tmin": ("TMIN", lambda x: x / 10.0),
    "min_temp": ("TMIN", lambda x: x / 10.0),
    "minimum_temperature": ("TMIN", lambda x: x / 10.0),
    "2m_temperature": ("TAVG", lambda x: x / 10.0),
    "t2m_avg": ("TAVG", lambda x: x / 10.0),
    "t2m_mean": ("TAVG", lambda x: x / 10.0),
    "tavg": ("TAVG", lambda x: x / 10.0),
    "t2m": ("TAVG", lambda x: x / 10.0),
    "temperature": ("TAVG", lambda x: x / 10.0),
    "temp": ("TAVG", lambda x: x / 10.0),
    "tobs": ("TOBS", lambda x: x / 10.0),
    "obs_temp": ("TOBS", lambda x: x / 10.0),
    "observation_temp": ("TOBS", lambda x: x / 10.0),
    "observation_temperature": ("TOBS", lambda x: x / 10.0),
    # 2. Daily rainfall & multi-day precipitation (tenths of mm -> mm)
    "total_precipitation": ("PRCP", lambda x: x / 10.0),
    "tp": ("PRCP", lambda x: x / 10.0),
    "prcp": ("PRCP", lambda x: x / 10.0),
    "precipitation": ("PRCP", lambda x: x / 10.0),
    "precip": ("PRCP", lambda x: x / 10.0),
    "pr": ("PRCP", lambda x: x / 10.0),
    "rain": ("PRCP", lambda x: x / 10.0),
    "rainfall": ("PRCP", lambda x: x / 10.0),
    "multiday_precipitation": ("MDPR", lambda x: x / 10.0),
    "mdpr": ("MDPR", lambda x: x / 10.0),
    "multi_day_prcp": ("MDPR", lambda x: x / 10.0),
    "multi_day_rain": ("MDPR", lambda x: x / 10.0),
    "multiday_rain": ("MDPR", lambda x: x / 10.0),
    "multiday_precipitation_days": ("DAPR", lambda x: x),
    "dapr": ("DAPR", lambda x: x),
    "multi_day_days": ("DAPR", lambda x: x),
    "multiday_days": ("DAPR", lambda x: x),
    # 3. Evaporation (tenths of mm -> mm)
    "evaporation": ("EVAP", lambda x: x / 10.0),
    "evap": ("EVAP", lambda x: x / 10.0),
    "pan_evap": ("EVAP", lambda x: x / 10.0),
    "pan_evaporation": ("EVAP", lambda x: x / 10.0),
    # 4. Wind speed, wind direction, wind gusts & humidity
    "ws10m": ("AWND", lambda x: x / 10.0),
    "awnd": ("AWND", lambda x: x / 10.0),
    "wind_speed": ("AWND", lambda x: x / 10.0),
    "wind": ("AWND", lambda x: x / 10.0),
    "ws": ("AWND", lambda x: x / 10.0),
    "awdr": ("AWDR", lambda x: x),
    "wind_direction": ("AWDR", lambda x: x),
    "wind_from_direction": ("AWDR", lambda x: x),
    "wind_speed_of_gust": ("WSFG", lambda x: x / 10.0),
    "wsfg": ("WSFG", lambda x: x / 10.0),
    "wind_gust": ("WSFG", lambda x: x / 10.0),
    "gust": ("WSFG", lambda x: x / 10.0),
    "peak_gust": ("WSFG", lambda x: x / 10.0),
    "rhav": ("RHAV", lambda x: x),
    "relative_humidity": ("RHAV", lambda x: x),
    # 5. Diagnostic weather type indicators
    "thunderstorm_indicator": ("WT03", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "wt03": ("WT03", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "thunder": ("WT03", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "thunderstorm": ("WT03", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "dust_haze_indicator": ("WT08", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "wt08": ("WT08", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "dust_haze": ("WT08", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "harmattan_haze": ("WT08", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "haze": ("WT08", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    "smoke": ("WT08", lambda x: np.where(pd.notna(x), 1.0, np.nan)),
    # 6. Derived diurnal temperature range
    "dtr": ("DTR", lambda x: x),
    "diurnal_range": ("DTR", lambda x: x),
    "diurnal_temperature_range": ("DTR", lambda x: x),
    # 7. Snow (SNOW in mm; SNWD converted mm -> m to match canonical unit)
    "snow": ("SNOW", lambda x: x),
    "snowfall": ("SNOW", lambda x: x),
    "sf": ("SNOW", lambda x: x),
    "snwd": ("SNWD", lambda x: x / 1000.0),
    "snow_depth": ("SNWD", lambda x: x / 1000.0),
}

# Standard GHCN-Hourly Lexicon mapping aliases to (column name, unit conversion)
GHCNHourlyLexicon: Dict[str, Tuple[str, Callable[[Any], Any]]] = {
    "2m_temperature": ("temperature", lambda x: x),
    "t2m": ("temperature", lambda x: x),
    "temperature": ("temperature", lambda x: x),
    "temp": ("temperature", lambda x: x),
    "t": ("temperature", lambda x: x),
    "2m_dewpoint_temperature": ("dew_point_temperature", lambda x: x),
    "d2m": ("dew_point_temperature", lambda x: x),
    "dew_point_temperature": ("dew_point_temperature", lambda x: x),
    "dew_point": ("dew_point_temperature", lambda x: x),
    "dewpoint": ("dew_point_temperature", lambda x: x),
    "td": ("dew_point_temperature", lambda x: x),
    "ws10m": ("wind_speed", lambda x: x),
    "wind_speed": ("wind_speed", lambda x: x),
    "wind": ("wind_speed", lambda x: x),
    "ws": ("wind_speed", lambda x: x),
    "wind_direction": ("wind_direction", lambda x: x),
    "wind_from_direction": ("wind_direction", lambda x: x),
    "direction": ("wind_direction", lambda x: x),
    "wd": ("wind_direction", lambda x: x),
    "wind_speed_of_gust": ("wind_gust", lambda x: x),
    "wind_gust": ("wind_gust", lambda x: x),
    "gust": ("wind_gust", lambda x: x),
    "total_precipitation": ("precipitation", lambda x: x),
    "tp": ("precipitation", lambda x: x),
    "precipitation": ("precipitation", lambda x: x),
    "prcp": ("precipitation", lambda x: x),
    "precip": ("precipitation", lambda x: x),
    "pr": ("precipitation", lambda x: x),
    "rain": ("precipitation", lambda x: x),
    "rh": ("relative_humidity", lambda x: x),
    "relative_humidity": ("relative_humidity", lambda x: x),
    "10m_u_component_of_wind": ("u10m", lambda x: x),
    "u10m": ("u10m", lambda x: x),
    "u10": ("u10m", lambda x: x),
    "10m_v_component_of_wind": ("v10m", lambda x: x),
    "v10m": ("v10m", lambda x: x),
    "v10": ("v10m", lambda x: x),
    "surface_pressure": ("station_level_pressure", lambda x: x * 100.0),
    "station_level_pressure": ("station_level_pressure", lambda x: x * 100.0),
    "stp": ("station_level_pressure", lambda x: x * 100.0),
    "sp": ("station_level_pressure", lambda x: x * 100.0),
    "mean_sea_level_pressure": ("sea_level_pressure", lambda x: x * 100.0),
    "sea_level_pressure": ("sea_level_pressure", lambda x: x * 100.0),
    "slp": ("sea_level_pressure", lambda x: x * 100.0),
    "mslp": ("sea_level_pressure", lambda x: x * 100.0),
}

_GHCN_LOCAL_CANONICAL_ALIASES: Dict[str, str] = {
    "station_level_pressure": "surface_pressure",
    "observation_temperature": "2m_temperature",
}


def _canonicalize_ghcn_variable(name: str) -> str:
    """
    Canonicalize a GHCN variable name or alias via ``SourceRegistry.get("ghcn")``
    first, falling back to ``units.canonicalize_variable_name``.

    Shape contract: scalar string -> canonical variable name string.
    """
    raw = str(name).strip()
    if not raw:
        return raw
    try:
        ghcn_spec = SourceRegistry.get("ghcn")
        matched = SourceRegistry._match_variable_in_spec(ghcn_spec, raw)
        if matched is not None:
            return matched.canonical_name
    except Exception:
        pass
    clean = raw.lower().replace("-", "_").replace(" ", "_")
    if clean in _GHCN_LOCAL_CANONICAL_ALIASES:
        return _GHCN_LOCAL_CANONICAL_ALIASES[clean]
    return canonicalize_variable_name(raw)


def _get_ghcn_aggregation_method(name: str, *, default: str = "mean") -> str:
    """
    Resolve the physically conservative aggregation method for a GHCN variable
    via ``SourceRegistry.get("ghcn")`` first, falling back to
    ``units.get_aggregation_method``.

    Shape contract: scalar string -> aggregation operator name string.
    """
    raw = str(name).strip()
    if not raw:
        return default
    try:
        ghcn_spec = SourceRegistry.get("ghcn")
        matched = SourceRegistry._match_variable_in_spec(ghcn_spec, raw)
        if matched is not None:
            return matched.aggregation
    except Exception:
        pass
    return get_aggregation_method(raw, default=default)  # type: ignore[arg-type]


def resolve_daily_variable(var_name: str) -> Tuple[str, Callable[[Any], Any], str]:
    """
    Resolve a user field name (case-insensitive) to ``(noaa_element, unit_converter, canonical_var_name)``.

    Shape contract: scalar string -> 3-tuple of ``(element_code, vectorized_fn, canonical_key)``.
    """
    clean = str(var_name).strip().lower().replace("-", "_").replace(" ", "_")
    if clean in GHCNDailyLexicon:
        elem, conv = GHCNDailyLexicon[clean]
        return elem, conv, clean

    try:
        spec = SourceRegistry.resolve_variable("ghcn", clean)
    except Exception:
        spec = None
    if spec is not None:
        for candidate in (spec.canonical_name, *spec.aliases):
            cand_clean = str(candidate).strip().lower().replace("-", "_").replace(" ", "_")
            if cand_clean in GHCNDailyLexicon:
                elem, conv = GHCNDailyLexicon[cand_clean]
                return elem, conv, clean

    upper = str(var_name).strip().upper()
    tenth_div = {"TMAX", "TMIN", "TAVG", "AWND", "PRCP", "MDPR", "EVAP", "TOBS", "WSFG"}
    if upper in tenth_div:
        return upper, (lambda x: x / 10.0), upper.lower()
    if upper == "SNWD":
        return upper, (lambda x: x / 1000.0), upper.lower()
    if upper in {"DAPR", "SNOW", "WT03", "WT08", "DTR", "AWDR", "RHAV"}:
        return upper, (lambda x: x), upper.lower()
    return upper, (lambda x: x), clean


def resolve_hourly_variable(var_name: str) -> Tuple[str, Callable[[Any], Any], str]:
    """
    Resolve a user field name (case-insensitive) to ``(ghcnh_column, unit_converter, canonical_var_name)``.

    Shape contract: scalar string -> 3-tuple of ``(source_column, vectorized_fn, canonical_key)``.
    """
    clean = str(var_name).strip().lower().replace("-", "_").replace(" ", "_")
    if clean in GHCNHourlyLexicon:
        col, conv = GHCNHourlyLexicon[clean]
        return col, conv, clean

    try:
        spec = SourceRegistry.resolve_variable("ghcn", clean)
    except Exception:
        spec = None
    if spec is not None:
        for candidate in (spec.canonical_name, *spec.aliases):
            cand_clean = str(candidate).strip().lower().replace("-", "_").replace(" ", "_")
            if cand_clean in GHCNHourlyLexicon:
                col, conv = GHCNHourlyLexicon[cand_clean]
                return col, conv, clean

    return clean, (lambda x: x), clean


def calculate_relative_humidity(temperature: pd.Series, dew_point: pd.Series) -> pd.Series:
    """
    Compute relative humidity (%) from air temperature and dew point in degC
    using the WMO CIMO Magnus formulation.

    Shape contract: ``(T,) x (T,) -> (T,)`` in ``[0.0, 100.0]``.
    """
    t = pd.to_numeric(temperature, errors="coerce")
    td = pd.to_numeric(dew_point, errors="coerce")
    a = 17.625
    b = 243.04
    alpha = (a * t) / (b + t)
    beta = (a * td) / (b + td)
    rh = 100.0 * np.exp(beta - alpha)
    return pd.Series(np.clip(rh, 0.0, 100.0), index=temperature.index)


# =====================================================================
# 2. Quality Control & Physical Plausibility Sanitization
# =====================================================================

_HOURLY_BAD_QUALITY_CODES: Set[str] = {
    "2",
    "2.0",
    "3",
    "3.0",
    "6",
    "6.0",
    "7",
    "7.0",
    "X",
    "E",
    "R",
    "F",
    "W",
    "BAD",
    "FAIL",
    "FAILED",
    "SUSPECT",
    "ERRONEOUS",
}


def clean_daily_dataframe(df: pd.DataFrame, apply_qc: bool = True) -> pd.DataFrame:
    """
    Apply meteorological plausibility checks to daily observation rows.

    Enforces:
    - Sentinel removal: ``[-9999, 9999, -999.9, 999.9]`` (preserves valid ``99.9 mm``)
    - Temperature range (TMAX, TMIN, TAVG, TOBS): ``[-25.0, 55.0] degC``
    - Daily precipitation (PRCP): ``[0.0, 500.0] mm``
    - Multi-day precipitation (MDPR, multiday_rain): ``[0.0, 1500.0] mm``
    - Multi-day duration (DAPR, multiday_days): ``[1.0, 365.0] days``
    - Wind speed and gusts (AWND, WSFG): ``[0.0, 80.0] m/s``
    - Pan evaporation (EVAP): ``[0.0, 50.0] mm``
    - Diurnal temperature range (DTR): ``[0.0, 40.0] degC``

    Shape contract: ``(N_rows, C_cols) -> (N_valid, C_cols)``.
    """
    if not apply_qc or df.empty or "observation" not in df.columns:
        return df

    clean = df.copy()
    obs = pd.to_numeric(clean["observation"], errors="coerce")
    var = (
        clean["variable"].astype(str).str.lower()
        if "variable" in clean.columns
        else pd.Series("", index=clean.index)
    )

    invalid_sentinel = obs.isin([-9999, 9999, -999.9, 999.9])
    clean.loc[invalid_sentinel, "observation"] = np.nan

    is_dtr = var.str.contains("dtr|diurnal", regex=True)
    is_mdpr = var.str.contains(
        "mdpr|multi_day_prcp|multi_day_rain|multiday_rain|multiday_precipitation(?!_days)",
        regex=True,
    )
    is_dapr = var.str.contains(
        "dapr|multi_day_days|multiday_days|multiday_precipitation_days",
        regex=True,
    )
    is_temp = var.str.contains("t2m|tmax|tmin|tavg|temp|tobs", regex=True) & ~is_dtr
    is_prcp = var.str.contains(r"^pr$|tp|prcp|rain|precip", regex=True) & ~is_mdpr & ~is_dapr
    is_wdir = var.str.contains("awdr|wind_dir|wind_from_dir", regex=True)
    is_wind = var.str.contains("ws|wind|awnd|gust", regex=True) & ~is_wdir
    is_rh = var.str.contains(r"^rh$|rhav|relative_humidity", regex=True)
    is_evap = var.str.contains("evap", regex=True)

    clean.loc[is_temp & ((obs < -25.0) | (obs > 55.0)), "observation"] = np.nan
    clean.loc[is_mdpr & ((obs < 0.0) | (obs > 1500.0)), "observation"] = np.nan
    clean.loc[is_prcp & ((obs < 0.0) | (obs > 500.0)), "observation"] = np.nan
    clean.loc[is_dapr & ((obs < 1.0) | (obs > 365.0)), "observation"] = np.nan
    clean.loc[is_wdir & ((obs < 0.0) | (obs > 360.0)), "observation"] = np.nan
    clean.loc[is_wind & ((obs < 0.0) | (obs > 80.0)), "observation"] = np.nan
    clean.loc[is_rh & ((obs < 0.0) | (obs > 100.0)), "observation"] = np.nan
    clean.loc[is_evap & ((obs < 0.0) | (obs > 50.0)), "observation"] = np.nan
    clean.loc[is_dtr & ((obs < 0.0) | (obs > 40.0)), "observation"] = np.nan

    return clean.dropna(subset=["observation"])


def _apply_hourly_quality_codes(df: pd.DataFrame, apply_qc: bool = True) -> pd.DataFrame:
    """
    Mask GHCN-Hourly observation values whose companion ``*_Quality_Code`` column
    indicates suspect or erroneous telemetry (codes 2, 3, 6, 7, X, E, R, F, W).

    Shape contract: ``(N_rows, C_cols) -> (N_rows, C_cols)``.
    """
    if not apply_qc or df.empty:
        return df

    clean = df.copy()
    col_lookup = {str(c).lower(): c for c in clean.columns}

    for col in list(clean.columns):
        col_str = str(col)
        if col_str.lower().endswith("_quality_code"):
            continue
        q_col = col_lookup.get(f"{col_str.lower()}_quality_code")
        if q_col is None:
            continue
        q_norm = clean[q_col].astype(str).str.strip().str.upper()
        bad_mask = q_norm.isin(_HOURLY_BAD_QUALITY_CODES)
        if bad_mask.any():
            clean.loc[bad_mask, col] = np.nan
    return clean


def clean_hourly_dataframe(df: pd.DataFrame, apply_qc: bool = True) -> pd.DataFrame:
    """
    Apply meteorological plausibility checks to GHCN-Hourly observations.

    Enforces:
    - Companion ``*_Quality_Code`` filtering (when ``apply_qc=True``)
    - Temperature range: ``[-15.0, 55.0] degC``
    - Dew point range: ``[-25.0, 35.0] degC`` with ``Td <= T + 0.5`` consistency
    - Wind speed range: ``[0.0, 45.0] m/s``
    - Wind direction range: ``[0.0, 360.0] deg`` (removes sentinel 999)
    - Precipitation range: ``[0.0, 250.0] mm/hr``

    Shape contract: ``(N_rows, C_cols) -> (N_rows, C_cols)``.
    """
    if not apply_qc or df.empty:
        return df

    clean = _apply_hourly_quality_codes(df, apply_qc=True)

    if "temperature" in clean.columns:
        t = pd.to_numeric(clean["temperature"], errors="coerce")
        clean.loc[(t < -15.0) | (t > 55.0) | t.isin([-9999, 9999, -99.9, 99.9]), "temperature"] = np.nan

    if "dew_point_temperature" in clean.columns:
        td = pd.to_numeric(clean["dew_point_temperature"], errors="coerce")
        clean.loc[(td < -25.0) | (td > 35.0) | td.isin([-9999, 9999, -99.9, 99.9]), "dew_point_temperature"] = np.nan
        td = pd.to_numeric(clean["dew_point_temperature"], errors="coerce")

        if "temperature" in clean.columns:
            t = pd.to_numeric(clean["temperature"], errors="coerce")
            inconsistent = (td > (t + 0.5)) & t.notna() & td.notna()
            corrupted_temp = (t < 0.0) & (td > 5.0)
            clean.loc[corrupted_temp, "temperature"] = np.nan
            clean.loc[inconsistent & (~corrupted_temp), "dew_point_temperature"] = np.nan

    if "wind_speed" in clean.columns:
        ws = pd.to_numeric(clean["wind_speed"], errors="coerce")
        clean.loc[(ws < 0.0) | (ws > 45.0) | ws.isin([-9999, 9999, 99.9]), "wind_speed"] = np.nan

    if "wind_direction" in clean.columns:
        wd = pd.to_numeric(clean["wind_direction"], errors="coerce")
        clean.loc[(wd < 0.0) | (wd > 360.0) | (wd == 999), "wind_direction"] = np.nan

    if "precipitation" in clean.columns:
        p = pd.to_numeric(clean["precipitation"], errors="coerce")
        clean.loc[(p < 0.0) | (p > 250.0) | p.isin([-9999, 9999]), "precipitation"] = np.nan

    return clean


# =====================================================================
# 3. Caching, S3 Listing, Vectorization & Deduplication Helpers
# =====================================================================

_MUTABLE_CACHE_MAX_AGE_S: float = 24 * 60 * 60


def _is_cache_fresh(path: str, max_age_s: Optional[float] = None) -> bool:
    if not os.path.isfile(path) or os.path.getsize(path) <= 0:
        return False
    if max_age_s is None:
        return True
    return (datetime.now().timestamp() - os.path.getmtime(path)) < max_age_s


def _is_http_404(exc: BaseException) -> bool:
    """Return True if exception represents an HTTP 404 Not Found response."""
    return _extract_http_status_code(exc) == 404


def _list_s3_prefix_keys(
    bucket: str,
    prefix: str,
    *,
    rate_limiter: Optional[RateLimiter] = None,
) -> List[str]:
    """
    List S3 Parquet keys using AWS public XML REST API via ``http_get_bytes``,
    paginating across continuation tokens when results exceed 1,000 keys.

    Returns an empty list on confirmed HTTP 404 or empty XML listing; propagates
    transient HTTP 429/5xx, timeout, and connection failures.
    """
    from urllib.parse import quote

    keys: List[str] = []
    continuation_token: Optional[str] = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    while True:
        url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={quote(prefix, safe='/')}"
        if continuation_token:
            url += f"&continuation-token={quote(continuation_token, safe='')}"
        try:
            payload = http_get_bytes(url, timeout=20.0, max_retries=3, rate_limiter=rate_limiter)
        except Exception as exc:
            if _is_http_404(exc):
                return []
            raise

        root = ET.fromstring(payload)
        for item in root.findall("s3:Contents", ns):
            key = item.find("s3:Key", ns)
            if key is not None and key.text and key.text.endswith(".parquet"):
                keys.append(key.text)

        is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=ns)
        next_token = root.findtext("s3:NextContinuationToken", default="", namespaces=ns)
        if str(is_truncated).strip().lower() == "true" and next_token:
            continuation_token = next_token
        else:
            break
    return keys


def _extract_q_flag(val: Any) -> str:
    """Safely extract quality flag from NOAA attribute string (e.g. ',,S,' -> 'S')."""
    if val is None or pd.isna(val):
        return ""
    val_str = str(val).strip()
    if not val_str or val_str.lower() in ("nan", "none"):
        return ""
    parts = val_str.split(",")
    return parts[1].strip() if len(parts) > 1 else ""


def _parse_ghcn_bounds(
    bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]],
) -> Optional[Tuple[float, float, float, float]]:
    """
    Normalize heterogeneous bounding-box inputs to ``(min_lat, max_lat, min_lon, max_lon)``.
    """
    if bounds is None:
        return None
    if isinstance(bounds, SpatialBoundingBox):
        return (bounds.lat_min, bounds.lat_max, bounds.lon_min, bounds.lon_max)
    if isinstance(bounds, dict):
        if all(k in bounds for k in ("min_lat", "max_lat", "min_lon", "max_lon")):
            return (
                float(bounds["min_lat"]),
                float(bounds["max_lat"]),
                float(bounds["min_lon"]),
                float(bounds["max_lon"]),
            )
        if all(k in bounds for k in ("lat_min", "lat_max", "lon_min", "lon_max")):
            return (
                float(bounds["lat_min"]),
                float(bounds["lat_max"]),
                float(bounds["lon_min"]),
                float(bounds["lon_max"]),
            )
    parsed = parse_spatial_bbox(bounds)
    if parsed is None:
        return None
    return (parsed.lat_min, parsed.lat_max, parsed.lon_min, parsed.lon_max)


def _bounds_to_dict(
    bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]],
) -> Optional[Dict[str, float]]:
    """Convert any supported bounds input to legacy ``{'min_lat', 'max_lat', 'min_lon', 'max_lon'}`` dict."""
    parsed = _parse_ghcn_bounds(bounds)
    if parsed is None:
        return None
    min_lat, max_lat, min_lon, max_lon = parsed
    return {
        "min_lat": min_lat,
        "max_lat": max_lat,
        "min_lon": min_lon,
        "max_lon": max_lon,
    }


def _build_variable_activeness_pivots(
    sub_var: pd.DataFrame,
    station_ids: Sequence[str],
    *,
    include_gust: bool = False,
) -> pd.DataFrame:
    """
    Vectorized replacement for row-by-row ``iterrows()`` variable inventory pivots.

    Shape contract:
        Input ``sub_var``: ``(N_station_vars, >=6)`` with ``['ID', 'variable', 'status', 'coverage_window', 'is_active', 'LAST_YEAR']``.
        Output: ``(N_stations, C_summary)`` indexed/keyed by ``ID``.
    """
    st_list = list(dict.fromkeys(str(s) for s in station_ids))
    if not st_list:
        return pd.DataFrame(columns=["ID"])

    result = pd.DataFrame({"ID": st_list})

    spec_map: List[Tuple[str, str, bool]] = [
        ("rain", "rain", True),
        ("tmax", "tmax", True),
        ("tmin", "tmin", True),
        ("tavg", "tavg", False),
        ("wind", "wind", True),
        ("multi_day_prcp", "mdpr", True),
        ("pan_evaporation", "evap", True),
        ("obs_temp", "obs_temp", False),
    ]
    if include_gust:
        spec_map.append(("wind_gust", "gust", False))

    if sub_var is None or sub_var.empty:
        for _, prefix, has_win in spec_map:
            result[f"{prefix}_status"] = "Not Recorded"
            if has_win:
                result[f"{prefix}_window"] = "None"
        result["active_variables"] = "None"
        result["ended_variables"] = "None"
        return result

    work = sub_var.drop_duplicates(subset=["ID", "variable"], keep="first")
    status_piv = work.pivot(index="ID", columns="variable", values="status")
    win_piv = work.pivot(index="ID", columns="variable", values="coverage_window")

    for var_key, prefix, has_win in spec_map:
        if var_key in status_piv.columns:
            mapped_status = result["ID"].map(status_piv[var_key]).fillna("Not Recorded")
        else:
            mapped_status = pd.Series("Not Recorded", index=result.index)
        result[f"{prefix}_status"] = mapped_status

        if has_win:
            if var_key in win_piv.columns:
                mapped_win = result["ID"].map(win_piv[var_key]).fillna("None")
            else:
                mapped_win = pd.Series("None", index=result.index)
            result[f"{prefix}_window"] = mapped_win

    act_df = work[work["is_active"].astype(bool)]
    if not act_df.empty:
        act_map = act_df.groupby("ID", sort=False)["variable"].agg(", ".join)
        result["active_variables"] = result["ID"].map(act_map).fillna("None")
    else:
        result["active_variables"] = "None"

    end_df = work[~work["is_active"].astype(bool)].copy()
    if not end_df.empty:
        end_df["_ended_label"] = end_df["variable"].astype(str) + " (" + end_df["LAST_YEAR"].astype(str) + ")"
        end_map = end_df.groupby("ID", sort=False)["_ended_label"].agg(", ".join)
        result["ended_variables"] = result["ID"].map(end_map).fillna("None")
    else:
        result["ended_variables"] = "None"

    return result


def _circular_mean_deg(series: pd.Series) -> float:
    """Compute circular mean in ``[0, 360)`` degrees, ignoring NaNs."""
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    rad = np.deg2rad(vals % 360.0)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)


def _is_wind_direction_var(name: str) -> bool:
    """Return True if variable identifier represents angular wind direction."""
    low = str(name).strip().lower()
    return low in {"wd", "wind_dir", "wind_direction", "wind_from_direction", "wdir"}


def _deduplicate_long_observations(
    df: pd.DataFrame,
    *,
    time_col: str = "time",
    station_col: str = "station",
    variable_col: str = "variable",
    value_col: str = "observation",
) -> pd.DataFrame:
    """
    Deduplicate ``(time, station, variable)`` tuples using physically conservative
    aggregation (``sum`` with ``min_count=1`` for accumulated precipitation, ``max`` for gusts,
    circular mean for wind direction, ``mean`` for states).

    Shape contract: ``(N_raw, C_cols) -> (N_unique, C_cols)``.
    """
    if df.empty:
        return df
    key_cols = [c for c in (time_col, station_col, variable_col) if c in df.columns]
    if len(key_cols) < 3 or not df.duplicated(subset=key_cols).any():
        return df

    work = df.copy()
    meta_cols = [c for c in work.columns if c not in {time_col, station_col, variable_col, value_col}]
    grouped_parts: List[pd.DataFrame] = []

    for var_val, grp in work.groupby(variable_col, sort=False):
        var_str = str(var_val)
        method = _get_ghcn_aggregation_method(var_str, default="mean")
        if _is_wind_direction_var(var_str) or method == "circular_mean":
            val_agg: Any = _circular_mean_deg
        elif method == "sum":
            val_agg = lambda s: s.sum(min_count=1)
        elif method in ("max", "min"):
            val_agg = method
        else:
            val_agg = "mean"
        agg_spec: Dict[str, Any] = {value_col: val_agg}
        for mc in meta_cols:
            agg_spec[mc] = "first"
        agg_df = grp.groupby([time_col, station_col, variable_col], as_index=False, sort=False).agg(agg_spec)
        grouped_parts.append(agg_df)

    out = pd.concat(grouped_parts, ignore_index=True)
    return out[df.columns]


# =====================================================================
# 4. Base Pipeline Architecture
# =====================================================================


class _GHCNBase:
    """Shared station discovery, bounds intersection, and async runner base for GHCNDaily/GHCNHourly."""

    DEFAULT_KENYA_BOUNDS: Dict[str, float] = DEFAULT_KENYA_BOUNDS

    def __init__(
        self,
        stations: Optional[Sequence[str]] = None,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        verbose: bool = True,
        async_workers: int = 16,
        fetch_mode: str = "auto",
        apply_qc: bool = True,
        min_year: Optional[int] = None,
        active_only: bool = False,
    ) -> None:
        self.cache_dir = cache_dir
        self.verbose = verbose
        self.async_workers = async_workers
        self.fetch_mode = fetch_mode
        self.apply_qc = apply_qc
        self.min_year = min_year
        self.active_only = active_only
        os.makedirs(self.cache_dir, exist_ok=True)

        self.stations = self._resolve_station_selection(
            stations=stations,
            region=region,
            countries=countries,
            country_codes=country_codes,
            bounds=bounds,
            cache_dir=cache_dir,
            min_year=min_year,
            active_only=active_only,
        )

    @classmethod
    def _resolve_station_selection(
        cls,
        *,
        stations: Optional[Sequence[str]] = None,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        min_year: Optional[int] = None,
        active_only: bool = False,
    ) -> List[str]:
        """
        Resolve station list with strict intersection semantics:
        - When both explicit ``stations`` and spatial/regional filters (``bounds``,
          ``region``, ``countries``, ``country_codes``) are provided, returns their
          exact intersection.
        - When explicit ``stations`` are provided without spatial/regional filters,
          preserves those exact stations without expanding or dropping.
        """
        explicit_set: Optional[Set[str]] = (
            {str(s).strip() for s in stations if str(s).strip()}
            if stations is not None
            else None
        )

        discovered_set: Optional[Set[str]] = None
        if region or countries or country_codes:
            disc_func = getattr(cls, "get_stations", cls.get_african_stations)
            disc_df = disc_func(
                region=region,
                countries=countries,
                country_codes=country_codes,
                bounds=bounds,
                cache_dir=cache_dir,
                min_year=min_year,
                active_only=active_only,
            )
            id_col = "ID" if "ID" in disc_df.columns else ("GHCN_ID" if "GHCN_ID" in disc_df.columns else "Station_ID")
            discovered_set = set(disc_df[id_col].dropna().astype(str).tolist()) if id_col in disc_df.columns else set()
        elif bounds is not None:
            discovered_set = set(cls.get_stations_bbox(bounds, cache_dir=cache_dir))

        if explicit_set is not None and discovered_set is not None:
            selected = explicit_set & discovered_set
        elif explicit_set is not None:
            selected = explicit_set
        elif discovered_set is not None:
            selected = discovered_set
        else:
            selected = set()

        return sorted(selected)

    @classmethod
    def get_station_metadata(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """Load and return the raw GHCN station metadata catalog."""
        raise NotImplementedError

    @classmethod
    def get_stations(
        cls,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        include_inventory: bool = True,
        min_year: Optional[int] = None,
        active_only: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Discover and filter GHCN stations by region, country, or spatial bounds."""
        raise NotImplementedError

    @classmethod
    def get_stations_bbox(
        cls,
        bounds: Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str],
        cache_dir: str = "./ghcn_cache",
    ) -> List[str]:
        """Return station IDs falling inside ``bounds``."""
        parsed = _parse_ghcn_bounds(bounds)
        if parsed is None:
            return []
        min_lat, max_lat, min_lon, max_lon = parsed
        meta = cls.get_station_metadata(cache_dir)
        sub = meta[
            (meta["LAT"] >= min_lat)
            & (meta["LAT"] <= max_lat)
            & (meta["LON"] >= min_lon)
            & (meta["LON"] <= max_lon)
        ]
        return sub["ID"].dropna().astype(str).tolist()

    @classmethod
    def get_african_stations(
        cls,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        include_inventory: bool = True,
        min_year: Optional[int] = None,
        active_only: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Discover African GHCN stations across East, West, North, Southern, and Central Africa.
        Defaults to all Africa if no regional filters are provided.
        """
        if region is None and countries is None and country_codes is None and bounds is None:
            region = "africa"
        return cls.get_stations(
            region=region,
            countries=countries,
            country_codes=country_codes,
            bounds=bounds,
            cache_dir=cache_dir,
            include_inventory=include_inventory,
            min_year=min_year,
            active_only=active_only,
            **kwargs,
        )

    def _run_async(self, coro: Any) -> Any:
        """Execute async tasks safely across scripts and Jupyter/Colab notebooks."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        return asyncio.run(coro)

    def get_stations_dataframe(self, include_inventory: bool = True) -> pd.DataFrame:
        """
        Return DataFrame of configured stations with coordinates, elevation, name,
        and optional observation lifecycle coverage.
        """
        meta = self.get_station_metadata(self.cache_dir)
        id_col = "ID" if "ID" in meta.columns else ("Station_ID" if "Station_ID" in meta.columns else "GHCN_ID")
        lat_col = "LAT" if "LAT" in meta.columns else ("Latitude" if "Latitude" in meta.columns else "LATITUDE")
        lon_col = "LON" if "LON" in meta.columns else ("Longitude" if "Longitude" in meta.columns else "LONGITUDE")
        elev_col = "ELEV" if "ELEV" in meta.columns else ("Elevation" if "Elevation" in meta.columns else "ELEVATION")
        name_col = "NAME" if "NAME" in meta.columns else ("Station_name" if "Station_name" in meta.columns else "NAME")

        meta_sub = meta[meta[id_col].isin(set(self.stations))].copy()
        meta_sub["latitude"] = pd.to_numeric(meta_sub[lat_col], errors="coerce")
        meta_sub["longitude"] = pd.to_numeric(meta_sub[lon_col], errors="coerce")
        meta_sub["elevation"] = pd.to_numeric(meta_sub[elev_col], errors="coerce") if elev_col in meta_sub.columns else np.nan
        meta_sub["name"] = meta_sub[name_col] if name_col in meta_sub.columns else ""
        meta_sub = meta_sub.dropna(subset=["latitude", "longitude"])

        meta_sub["station"] = meta_sub[id_col].astype(str)
        meta_sub["lat_lon_label"] = (
            np.round(meta_sub["latitude"], 3).astype(str)
            + "_"
            + np.round(meta_sub["longitude"], 3).astype(str)
        )

        if include_inventory and hasattr(self, "get_station_inventory"):
            try:
                inv_df = self.get_station_inventory(cache_dir=self.cache_dir)  # type: ignore[attr-defined]
                meta_sub = meta_sub.merge(inv_df, left_on="station", right_on="ID", how="left")
            except Exception as exc:
                msg = f"Failed to load GHCN station inventory in get_stations_dataframe: {exc}"
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

        cols = [
            "station",
            "name",
            "latitude",
            "longitude",
            "elevation",
            "lat_lon_label",
            "data_start_year",
            "data_end_year",
            "data_coverage",
            "status",
            "has_precipitation",
            "prcp_coverage",
            "has_temperature",
            "temp_coverage",
            "elements_available",
        ]
        available_cols = [c for c in cols if c in meta_sub.columns]
        return meta_sub[available_cols].reset_index(drop=True)


# =====================================================================
# 5. GHCN-Daily Engine
# =====================================================================


class GHCNDaily(_GHCNBase):
    """NOAA GHCN-Daily ingestion engine (S3 Parquet + NCEI CSV fallback)."""

    S3_BUCKET: str = "noaa-ghcn-pds"
    HTTP_BASE_URL: str = "https://noaa-ghcn-pds.s3.amazonaws.com"
    NCEI_ACCESS_URL: str = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access"
    COUNTRY_CODES_URL: str = "https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-countries.txt"
    _BY_STATION_THRESHOLD: int = 200

    @classmethod
    def get_station_metadata(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """Load and atomically cache official NOAA GHCN-Daily station list."""
        os.makedirs(cache_dir, exist_ok=True)
        meta_path = os.path.join(cache_dir, "ghcnd-stations.txt")

        if not os.path.exists(meta_path) or os.path.getsize(meta_path) == 0:
            url = f"{cls.HTTP_BASE_URL}/ghcnd-stations.txt"
            payload = http_get_bytes(url, timeout=30.0, max_retries=3)
            atomic_write_file(payload, meta_path)

        df = pd.read_fwf(
            meta_path,
            widths=[11, 9, 10, 7, 3, 31, 4, 4, 6],
            names=["ID", "LAT", "LON", "ELEV", "STATE", "NAME", "GSN", "HCN", "WMO"],
        )
        df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
        df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
        df["ELEV"] = pd.to_numeric(df["ELEV"], errors="coerce")
        return df

    @classmethod
    def get_country_metadata(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """Load and parse official NOAA country code definitions from ghcnd-countries.txt."""
        os.makedirs(cache_dir, exist_ok=True)
        c_path = os.path.join(cache_dir, "ghcnd-countries.txt")

        if not os.path.exists(c_path) or os.path.getsize(c_path) == 0:
            urls = [
                cls.COUNTRY_CODES_URL,
                "https://www1.ncdc.noaa.gov/pub/data/ghcn/daily/ghcnd-countries.txt",
            ]
            last_err: Optional[Exception] = None
            for url in urls:
                try:
                    payload = http_get_bytes(url, timeout=15.0, max_retries=2)
                    atomic_write_file(payload, c_path)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    continue
            if last_err is not None:
                logger.warning("Failed to download GHCN country metadata: %s", last_err)

        countries: List[Dict[str, str]] = []
        if os.path.exists(c_path):
            with open(c_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(line.strip()) >= 3:
                        code = line[:2].strip()
                        name = line[3:].strip()
                        if code and name:
                            countries.append({"country_code": code, "country_name": name})
        return pd.DataFrame(countries)

    @classmethod
    def _load_raw_inventory(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """
        Download (if absent) and parse ``ghcnd-inventory.txt`` with safe numeric coercion.

        Coerces ``LAT``, ``LON``, ``FIRST_YEAR``, and ``LAST_YEAR`` using
        ``errors="coerce"`` and drops malformed rows lacking valid station IDs
        or integer year bounds.
        """
        os.makedirs(cache_dir, exist_ok=True)
        inv_txt = os.path.join(cache_dir, "ghcnd-inventory.txt")
        if not os.path.exists(inv_txt) or os.path.getsize(inv_txt) == 0:
            url = f"{cls.HTTP_BASE_URL}/ghcnd-inventory.txt"
            payload = http_get_bytes(url, timeout=60.0, max_retries=3)
            atomic_write_file(payload, inv_txt)

        colspecs = [(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)]
        names = ["ID", "LAT", "LON", "ELEMENT", "FIRST_YEAR", "LAST_YEAR"]
        df = pd.read_fwf(inv_txt, colspecs=colspecs, names=names)

        df["ID"] = df["ID"].astype(str).str.strip()
        df["ELEMENT"] = df["ELEMENT"].astype(str).str.strip()
        df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
        df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
        df["FIRST_YEAR"] = pd.to_numeric(df["FIRST_YEAR"], errors="coerce")
        df["LAST_YEAR"] = pd.to_numeric(df["LAST_YEAR"], errors="coerce")

        df = df.dropna(subset=["ID", "ELEMENT", "FIRST_YEAR", "LAST_YEAR"]).copy()
        df = df[(df["ID"] != "") & (df["ID"].str.lower() != "nan")].copy()
        df["FIRST_YEAR"] = df["FIRST_YEAR"].astype(int)
        df["LAST_YEAR"] = df["LAST_YEAR"].astype(int)
        return df

    @classmethod
    def get_station_inventory(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """
        Load official NOAA GHCN-Daily station inventory with observation date ranges,
        element availability, and operational lifecycle windows.
        """
        os.makedirs(cache_dir, exist_ok=True)
        summary_parquet = os.path.join(cache_dir, "ghcnd_station_inventory.parquet")
        if os.path.exists(summary_parquet):
            try:
                df_p = pd.read_parquet(summary_parquet)
                if "first_year" not in df_p.columns and "data_start_year" in df_p.columns:
                    df_p["first_year"] = df_p["data_start_year"]
                if "last_year" not in df_p.columns and "data_end_year" in df_p.columns:
                    df_p["last_year"] = df_p["data_end_year"]
                if "elements" not in df_p.columns and "elements_available" in df_p.columns:
                    df_p["elements"] = df_p["elements_available"]
                return df_p
            except Exception as exc:
                logger.warning("Corrupt station inventory parquet at %s (%s); rebuilding.", summary_parquet, exc)

        df = cls._load_raw_inventory(cache_dir=cache_dir)

        agg_overall = (
            df.groupby("ID", as_index=False)
            .agg(
                data_start_year=("FIRST_YEAR", "min"),
                data_end_year=("LAST_YEAR", "max"),
                elements_available=("ELEMENT", lambda x: ", ".join(sorted(x.unique()))),
            )
        )

        prcp_df = (
            df[df["ELEMENT"] == "PRCP"]
            .groupby("ID", as_index=False)
            .agg(prcp_start_year=("FIRST_YEAR", "min"), prcp_end_year=("LAST_YEAR", "max"))
        )
        prcp_df["has_precipitation"] = True

        tmax_df = (
            df[df["ELEMENT"] == "TMAX"]
            .groupby("ID", as_index=False)
            .agg(tmax_start_year=("FIRST_YEAR", "min"), tmax_end_year=("LAST_YEAR", "max"))
        )
        tmax_df["has_temperature"] = True

        st_summary = agg_overall.merge(prcp_df, on="ID", how="left").merge(tmax_df, on="ID", how="left")
        st_summary["has_precipitation"] = st_summary["has_precipitation"].fillna(False).astype(bool)
        st_summary["has_temperature"] = st_summary["has_temperature"].fillna(False).astype(bool)

        st_summary["data_coverage"] = (
            st_summary["data_start_year"].astype(str) + " - " + st_summary["data_end_year"].astype(str)
        )
        st_summary["status"] = np.where(
            st_summary["data_end_year"] >= 2024,
            "Active",
            "Historical (ended " + st_summary["data_end_year"].astype(str) + ")",
        )

        prcp_s_str = st_summary["prcp_start_year"].fillna(0).astype(int).astype(str)
        prcp_e_str = st_summary["prcp_end_year"].fillna(0).astype(int).astype(str)
        st_summary["prcp_coverage"] = np.where(
            st_summary["has_precipitation"],
            prcp_s_str + " - " + prcp_e_str,
            "None",
        )

        tmax_s_str = st_summary["tmax_start_year"].fillna(0).astype(int).astype(str)
        tmax_e_str = st_summary["tmax_end_year"].fillna(0).astype(int).astype(str)
        st_summary["temp_coverage"] = np.where(
            st_summary["has_temperature"],
            tmax_s_str + " - " + tmax_e_str,
            "None",
        )

        st_summary["first_year"] = st_summary["data_start_year"]
        st_summary["last_year"] = st_summary["data_end_year"]
        st_summary["elements"] = st_summary["elements_available"]

        try:
            atomic_write_parquet(st_summary, summary_parquet, index=False)
        except Exception as exc:
            logger.warning("Failed to cache station inventory parquet at %s: %s", summary_parquet, exc)
        return st_summary

    @classmethod
    def get_variable_inventory(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """
        Load per-station, per-variable NOAA GHCN-Daily inventory.
        Tracks each meteorological variable independently with start year, end year,
        coverage window, and active status.
        """
        os.makedirs(cache_dir, exist_ok=True)
        var_parquet = os.path.join(cache_dir, "ghcnd_variable_inventory.parquet")
        if os.path.exists(var_parquet):
            try:
                return pd.read_parquet(var_parquet)
            except Exception as exc:
                logger.warning("Corrupt variable inventory parquet at %s (%s); rebuilding.", var_parquet, exc)

        df = cls._load_raw_inventory(cache_dir=cache_dir)

        elem_map = {
            "PRCP": "rain",
            "TMAX": "tmax",
            "TMIN": "tmin",
            "TAVG": "tavg",
            "AWND": "wind",
            "MDPR": "multi_day_prcp",
            "DAPR": "multi_day_days",
            "EVAP": "pan_evaporation",
            "TOBS": "obs_temp",
            "WSFG": "wind_gust",
            "WT03": "thunder",
            "WT08": "dust_haze",
            "SNWD": "snow_depth",
            "SNOW": "snowfall",
        }

        df_var = df[df["ELEMENT"].isin(elem_map.keys())].copy()
        df_var["variable"] = df_var["ELEMENT"].map(elem_map)
        df_var["is_active"] = df_var["LAST_YEAR"] >= 2024
        df_var["coverage_window"] = df_var["FIRST_YEAR"].astype(str) + " - " + df_var["LAST_YEAR"].astype(str)
        df_var["status"] = np.where(
            df_var["is_active"],
            "Active (thru " + df_var["LAST_YEAR"].astype(str) + ")",
            "Ended " + df_var["LAST_YEAR"].astype(str),
        )
        try:
            atomic_write_parquet(df_var, var_parquet, index=False)
        except Exception as exc:
            logger.warning("Failed to cache variable inventory parquet at %s: %s", var_parquet, exc)
        return df_var

    @classmethod
    def get_stations_variable_activeness(
        cls,
        region: Optional[Union[str, List[str]]] = None,
        countries: Optional[Union[str, List[str]]] = None,
        stations: Optional[List[str]] = None,
        cache_dir: str = "./ghcn_cache",
    ) -> pd.DataFrame:
        """
        Produce a station table with independent activeness columns for each variable
        using vectorized inventory pivots.
        """
        if isinstance(region, (list, tuple, set)):
            stations = list(region)
            region = None

        st_meta = cls.get_african_stations(
            region=region,
            countries=countries,
            cache_dir=cache_dir,
            include_inventory=False,
        )
        if stations:
            st_meta = st_meta[st_meta["ID"].isin(set(stations))].copy()

        if st_meta.empty:
            return pd.DataFrame()

        var_inv = cls.get_variable_inventory(cache_dir=cache_dir)
        sub_var = var_inv[var_inv["ID"].isin(set(st_meta["ID"].astype(str)))]

        pivots = _build_variable_activeness_pivots(
            sub_var,
            st_meta["ID"].astype(str).tolist(),
            include_gust=True,
        )

        base_df = pd.DataFrame(
            {
                "ID": st_meta["ID"].astype(str).values,
                "station": st_meta["ID"].astype(str).values,
                "name": st_meta["NAME"].values if "NAME" in st_meta.columns else "",
                "country": st_meta["country_name"].values if "country_name" in st_meta.columns else "",
                "latitude": st_meta["LAT"].values if "LAT" in st_meta.columns else np.nan,
                "longitude": st_meta["LON"].values if "LON" in st_meta.columns else np.nan,
                "elevation": st_meta["ELEV"].values if "ELEV" in st_meta.columns else np.nan,
            }
        )
        return base_df.merge(pivots, on="ID", how="left")

    @classmethod
    def get_stations(
        cls,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        include_inventory: bool = True,
        min_year: Optional[int] = None,
        active_only: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Discover and filter GHCN-Daily stations globally or by region.
        """
        meta = cls.get_station_metadata(cache_dir=cache_dir).copy()
        country_meta = cls.get_country_metadata(cache_dir=cache_dir)

        meta["country_code"] = meta["ID"].astype(str).str[:2]
        if not country_meta.empty:
            meta = meta.merge(country_meta, on="country_code", how="left")

        target_codes: Set[str] = set()

        if region:
            reg_clean = region.strip().lower().replace("-", "_").replace(" ", "_")
            if reg_clean in GLOBAL_REGIONS:
                target_codes.update(GLOBAL_REGIONS[reg_clean])
            else:
                available = list(GLOBAL_REGIONS.keys())
                raise ValueError(f"Unknown region '{region}'. Available presets: {available}")

        if countries:
            if isinstance(countries, str):
                countries = [countries]
            for c in countries:
                c_clean = c.strip()
                if len(c_clean) == 2:
                    target_codes.add(c_clean.upper())
                else:
                    c_low = c_clean.lower()
                    if not country_meta.empty:
                        matched = country_meta[
                            country_meta["country_name"].str.lower().str.contains(c_low, regex=False)
                        ]
                        if not matched.empty:
                            target_codes.update(matched["country_code"].tolist())
                            continue
                    target_codes.add(c_clean.upper())

        if country_codes:
            if isinstance(country_codes, str):
                country_codes = [country_codes]
            target_codes.update([cc.upper() for cc in country_codes])

        if target_codes:
            meta = meta[meta["country_code"].isin(target_codes)].copy()

        parsed_bounds = _parse_ghcn_bounds(bounds)
        if parsed_bounds is not None:
            min_lat, max_lat, min_lon, max_lon = parsed_bounds
            meta = meta[
                (meta["LAT"] >= min_lat)
                & (meta["LAT"] <= max_lat)
                & (meta["LON"] >= min_lon)
                & (meta["LON"] <= max_lon)
            ].copy()

        if include_inventory and not meta.empty:
            try:
                inv_df = cls.get_station_inventory(cache_dir=cache_dir)
                meta = meta.merge(inv_df, on="ID", how="left")
                meta["status"] = "Historical (ended " + meta["last_year"].fillna(0).astype(int).astype(str) + ")"
                meta.loc[meta["last_year"] >= 2024, "status"] = "Active"
                meta.loc[meta["last_year"].isna(), "status"] = "Unknown"

                var_inv = cls.get_variable_inventory(cache_dir=cache_dir)
                sub_var = var_inv[var_inv["ID"].isin(set(meta["ID"].astype(str)))]
                var_df = _build_variable_activeness_pivots(
                    sub_var,
                    meta["ID"].astype(str).tolist(),
                    include_gust=False,
                )
                meta = meta.merge(var_df, on="ID", how="left")
            except Exception as exc:
                msg = f"Failed to enrich GHCN-Daily stations with inventory metadata: {exc}"
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if active_only:
            min_year = min_year or 2020

        if min_year is not None and "last_year" in meta.columns:
            meta = meta[meta["last_year"] >= min_year].copy()

        if "last_year" in meta.columns:
            meta = meta.sort_values(by=["last_year", "NAME"], ascending=[False, True]).reset_index(drop=True)
        else:
            meta = meta.reset_index(drop=True)

        return meta

    def _read_parquet_bytes(
        self,
        data: bytes,
        station_batch: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Read S3 GHCN-Daily Parquet bytes with PyArrow predicate pushdown when available."""
        cols = ["ID", "DATE", "DATA_VALUE", "Q_FLAG"]
        if HAS_PYARROW:
            read_kwargs: Dict[str, Any] = {"columns": cols}
            if station_batch is not None:
                read_kwargs["filters"] = [("ID", "in", list(station_batch))]
            tbl = pq.read_table(io.BytesIO(data), **read_kwargs)
            return tbl.to_pandas()

        df = pd.read_parquet(io.BytesIO(data), columns=cols)
        if station_batch is not None and not df.empty:
            df = df[df["ID"].isin(set(station_batch))].copy()
        return df

    async def _fetch_parquet_keys(
        self,
        keys: List[str],
        *,
        station_batch: Optional[Sequence[str]] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> List[pd.DataFrame]:
        """Download and decode S3 Parquet keys with bounded concurrency and predicate pushdown."""
        if not keys:
            return []
        active_sem = semaphore if semaphore is not None else asyncio.Semaphore(self.async_workers)

        async def _fetch_one(key: str) -> Optional[pd.DataFrame]:
            url = f"{self.HTTP_BASE_URL}/{key}"
            async with active_sem:
                try:
                    data = await asyncio.to_thread(http_get_bytes, url, timeout=30.0, max_retries=3)
                except Exception as exc:
                    if _is_http_404(exc):
                        return None
                    raise
            if not data:
                return None
            return await asyncio.to_thread(self._read_parquet_bytes, data, station_batch)

        results = await asyncio.gather(*(_fetch_one(k) for k in keys), return_exceptions=True)
        frames: List[pd.DataFrame] = []
        for res in results:
            if isinstance(res, BaseException):
                raise res
            if isinstance(res, pd.DataFrame) and not res.empty:
                frames.append(res)
        return frames

    async def _fetch_station_element(self, station: str, element: str) -> pd.DataFrame:
        prefix = f"parquet/by_station/STATION={station}/ELEMENT={element}/"
        cache_file = os.path.join(self.cache_dir, f"d_{station}_{element}.parquet")

        if _is_cache_fresh(cache_file, max_age_s=_MUTABLE_CACHE_MAX_AGE_S):
            try:
                return await asyncio.to_thread(pd.read_parquet, cache_file)
            except Exception as exc:
                logger.warning("Corrupt GHCN station cache %s (%s); re-fetching.", cache_file, exc)

        keys = await asyncio.to_thread(_list_s3_prefix_keys, self.S3_BUCKET, prefix)
        if not keys:
            return pd.DataFrame()
        frames = await self._fetch_parquet_keys(keys)
        if frames:
            combined = pd.concat(frames, ignore_index=True)
            await asyncio.to_thread(atomic_write_parquet, combined, cache_file, index=False)
            return combined
        return pd.DataFrame()

    async def _fetch_year_element(
        self,
        year: int,
        element: str,
        stations: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetch a GHCN-Daily ``by_year`` Parquet partition, filtering via PyArrow
        predicate pushdown ``filters=[("ID", "in", station_batch)]`` when ``stations``
        are specified.
        """
        prefix = f"parquet/by_year/YEAR={year}/ELEMENT={element}/"
        max_age = _MUTABLE_CACHE_MAX_AGE_S if year >= datetime.now().year else None
        station_batch = sorted({str(s) for s in stations}) if stations is not None else None
        if station_batch is not None:
            batch_hash = compute_parameter_hash({"stations": station_batch}, length=10)
            cache_file = os.path.join(self.cache_dir, f"d_year_{year}_{element}_{batch_hash}.parquet")
        else:
            cache_file = os.path.join(self.cache_dir, f"d_year_{year}_{element}.parquet")

        if _is_cache_fresh(cache_file, max_age_s=max_age):
            try:
                if HAS_PYARROW and station_batch is not None:
                    tbl = await asyncio.to_thread(
                        pq.read_table,
                        cache_file,
                        columns=["ID", "DATE", "DATA_VALUE", "Q_FLAG"],
                        filters=[("ID", "in", station_batch)],
                    )
                    return tbl.to_pandas()
                return await asyncio.to_thread(pd.read_parquet, cache_file)
            except Exception as exc:
                logger.warning("Corrupt GHCN year cache %s (%s); re-fetching.", cache_file, exc)

        keys = await asyncio.to_thread(_list_s3_prefix_keys, self.S3_BUCKET, prefix)
        if not keys:
            return pd.DataFrame()
        frames = await self._fetch_parquet_keys(keys, station_batch=station_batch)
        if frames:
            combined = pd.concat(frames, ignore_index=True)
            await asyncio.to_thread(atomic_write_parquet, combined, cache_file, index=False)
            return combined
        return pd.DataFrame()

    async def _fetch_ncei_station(self, station: str) -> pd.DataFrame:
        """Download full station history directly from NOAA NCEI access endpoint."""
        cache_file = os.path.join(self.cache_dir, f"ncei_{station}.parquet")
        if _is_cache_fresh(cache_file, max_age_s=_MUTABLE_CACHE_MAX_AGE_S):
            try:
                return await asyncio.to_thread(pd.read_parquet, cache_file)
            except Exception as exc:
                logger.warning("Corrupt NCEI station cache %s (%s); re-fetching.", cache_file, exc)

        url = f"{self.NCEI_ACCESS_URL}/{station}.csv"
        try:
            data = await asyncio.to_thread(http_get_bytes, url, timeout=30.0, max_retries=3)
        except Exception as exc:
            if _is_http_404(exc):
                return pd.DataFrame()
            raise

        if not data:
            return pd.DataFrame()

        df = await asyncio.to_thread(pd.read_csv, io.BytesIO(data), low_memory=False)
        if not df.empty:
            await asyncio.to_thread(atomic_write_parquet, df, cache_file, index=False)
        return df

    def get_coverage_summary(
        self,
        variables: Optional[List[str]] = None,
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
    ) -> pd.DataFrame:
        """
        Inspect cached observation date ranges, record counts, and availability
        status across configured stations.

        Shape contract: ``(N_stations * V_vars, 8)``.
        """
        vars_to_check = variables or ["tp", "t2m_max", "t2m_min"]
        st_df = self.get_stations_dataframe()
        dt_start = parse_utc_naive(start_date) if start_date else None
        dt_end = parse_utc_naive(end_date) if end_date else None

        records: List[Dict[str, Any]] = []
        for _, row in st_df.iterrows():
            st = row["station"]
            for v in vars_to_check:
                elem, _, can_v = resolve_daily_variable(v)
                cache_file = os.path.join(self.cache_dir, f"d_{st}_{elem}.parquet")
                if os.path.exists(cache_file):
                    try:
                        df_c = pd.read_parquet(cache_file)
                        if not df_c.empty:
                            df_c["time"] = pd.to_datetime(df_c["DATE"].astype(str), format="%Y%m%d", errors="coerce")
                            total_cnt = len(df_c)
                            min_d = df_c["time"].min()
                            max_d = df_c["time"].max()
                            if dt_start is not None and dt_end is not None:
                                sub = df_c[(df_c["time"] >= dt_start) & (df_c["time"] <= dt_end)]
                                win_cnt = len(sub)
                            else:
                                win_cnt = total_cnt
                            if pd.notna(max_d):
                                status = "Active" if max_d.year >= 2025 else f"Historical (ended {max_d.year})"
                            else:
                                status = "Unknown"
                            records.append({
                                "station": st,
                                "name": row.get("name", ""),
                                "variable": can_v,
                                "total_records": total_cnt,
                                "first_recorded": min_d.strftime("%Y-%m-%d") if pd.notna(min_d) else "",
                                "last_recorded": max_d.strftime("%Y-%m-%d") if pd.notna(max_d) else "",
                                "records_in_window": win_cnt,
                                "status": status,
                            })
                            continue
                    except Exception as exc:
                        logger.warning("Failed reading coverage parquet %s: %s", cache_file, exc)
                records.append({
                    "station": st,
                    "name": row.get("name", ""),
                    "variable": can_v,
                    "total_records": 0,
                    "first_recorded": "None",
                    "last_recorded": "None",
                    "records_in_window": 0,
                    "status": "Not downloaded / Unavailable",
                })
        return pd.DataFrame(records)

    def validate_station_coverage(
        self,
        variables: Optional[List[str]] = None,
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
    ) -> pd.DataFrame:
        """
        Validate observation date ranges and element availability for configured stations.
        """
        st_df = self.get_stations_dataframe(include_inventory=True)
        dt_start_yr = parse_utc_naive(start_date).year if start_date else 1980
        dt_end_yr = parse_utc_naive(end_date).year if end_date else datetime.now().year

        vars_to_check = variables or ["tp", "t2m_max", "t2m_min"]
        needs_rain = any(
            str(v).lower() in ("tp", "prcp", "rain", "precipitation", "rainfall", "total_precipitation")
            for v in vars_to_check
        )
        needs_temp = any(
            str(v).lower()
            in (
                "t2m", "tmax", "tmin", "t2m_max", "t2m_min", "temperature", "temp",
                "tavg", "2m_temperature", "2m_temperature_max", "2m_temperature_min",
            )
            for v in vars_to_check
        )

        reports: List[Dict[str, Any]] = []
        for _, row in st_df.iterrows():
            st = row["station"]
            name = row.get("name", "")
            start_yr = row.get("data_start_year")
            end_yr = row.get("data_end_year")
            status = row.get("status", "Unknown")
            cov = row.get("data_coverage", "Unknown")
            elems = str(row.get("elements_available", ""))
            has_p = bool(row.get("has_precipitation", False))
            has_t = bool(row.get("has_temperature", False))
            prcp_cov = str(row.get("prcp_coverage", "None"))
            temp_cov = str(row.get("temp_coverage", "None"))

            in_window = True
            validity = "Valid"

            if pd.isna(end_yr) or pd.isna(start_yr):
                in_window = False
                validity = "No NOAA Inventory Records"
            elif end_yr < dt_start_yr:
                in_window = False
                validity = f"Historical (Ended in {int(end_yr)} < {dt_start_yr})"
            elif start_yr > dt_end_yr:
                in_window = False
                validity = f"Future / Late start (Begins {int(start_yr)} > {dt_end_yr})"

            elem_ok = True
            if needs_rain and not has_p:
                elem_ok = False
                validity = "Precipitation (PRCP) Not Recorded"
            elif needs_temp and not has_t:
                elem_ok = False
                validity = "Temperature (TMAX/TMIN) Not Recorded"

            reports.append({
                "station": st,
                "name": name,
                "data_coverage": cov,
                "data_start_year": int(start_yr) if pd.notna(start_yr) else None,
                "data_end_year": int(end_yr) if pd.notna(end_yr) else None,
                "status": status,
                "is_reporting_in_window": in_window,
                "has_requested_elements": elem_ok,
                "prcp_coverage": prcp_cov,
                "temp_coverage": temp_cov,
                "validity_status": validity,
                "elements_available": elems,
            })
        return pd.DataFrame(reports)

    def validate_variable_activeness(
        self,
        variables: Optional[List[str]] = None,
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
    ) -> pd.DataFrame:
        """
        Validate operational date ranges and sensor activeness per ``(station, variable)``.
        """
        st_df = self.get_stations_dataframe(include_inventory=False)
        dt_start_yr = parse_utc_naive(start_date).year if start_date else 1980
        dt_end_yr = parse_utc_naive(end_date).year if end_date else datetime.now().year

        vars_to_check = variables or ["tp", "t2m_max", "t2m_min"]
        var_inv = self.get_variable_inventory(cache_dir=self.cache_dir)
        sub_var = var_inv[var_inv["ID"].isin(set(self.stations))]
        grouped = {k: v for k, v in sub_var.groupby("ID")} if not sub_var.empty else {}

        reports: List[Dict[str, Any]] = []
        for _, row in st_df.iterrows():
            st = row["station"]
            name = row.get("name", "")
            s_vars = grouped.get(st, pd.DataFrame())

            for v in vars_to_check:
                elem, _, can_v = resolve_daily_variable(v)

                if can_v in {"dtr", "diurnal_range", "diurnal_temperature_range"} or elem == "DTR":
                    tmax_m = s_vars[s_vars["ELEMENT"] == "TMAX"] if not s_vars.empty else pd.DataFrame()
                    tmin_m = s_vars[s_vars["ELEMENT"] == "TMIN"] if not s_vars.empty else pd.DataFrame()
                    if not tmax_m.empty and not tmin_m.empty:
                        first_yr = max(int(tmax_m["FIRST_YEAR"].iloc[0]), int(tmin_m["FIRST_YEAR"].iloc[0]))
                        last_yr = min(int(tmax_m["LAST_YEAR"].iloc[0]), int(tmin_m["LAST_YEAR"].iloc[0]))
                        is_active = last_yr >= 2024
                        cov = f"{first_yr} - {last_yr}"
                        lifecycle = f"Derived (thru {last_yr})" if is_active else f"Derived (ended {last_yr})"
                        if first_yr > last_yr:
                            q_status = "No overlapping TMAX/TMIN window"
                            in_window = False
                        elif last_yr < dt_start_yr:
                            q_status = f"Decommissioned (temp ended {last_yr} < query start {dt_start_yr})"
                            in_window = False
                        elif first_yr > dt_end_yr:
                            q_status = f"Late Start (begins {first_yr} > query end {dt_end_yr})"
                            in_window = False
                        elif last_yr < dt_end_yr:
                            q_status = f"Partial derived (temp ended {last_yr} during query window)"
                            in_window = True
                        else:
                            q_status = f"Active derived (available through {last_yr})"
                            in_window = True
                        reports.append({
                            "station": st,
                            "name": name,
                            "variable": can_v,
                            "element": "DTR",
                            "first_year": first_yr,
                            "last_year": last_yr,
                            "coverage_window": cov,
                            "sensor_lifecycle": lifecycle,
                            "query_status": q_status,
                            "is_reporting_in_window": in_window,
                        })
                        continue

                var_match = pd.DataFrame()
                if not s_vars.empty:
                    var_match = s_vars[s_vars["variable"] == can_v]
                    if var_match.empty:
                        var_match = s_vars[s_vars["ELEMENT"] == elem]

                if not var_match.empty:
                    first_yr = int(var_match["FIRST_YEAR"].iloc[0])
                    last_yr = int(var_match["LAST_YEAR"].iloc[0])
                    is_active = bool(var_match["is_active"].iloc[0])
                    cov = f"{first_yr} - {last_yr}"
                    lifecycle = f"Active (thru {last_yr})" if is_active else f"Ended {last_yr}"

                    if last_yr < dt_start_yr:
                        q_status = f"Decommissioned (ended {last_yr} < query start {dt_start_yr})"
                        in_window = False
                    elif first_yr > dt_end_yr:
                        q_status = f"Late Start (begins {first_yr} > query end {dt_end_yr})"
                        in_window = False
                    elif last_yr < dt_end_yr:
                        q_status = f"Partial (sensor ended {last_yr} during query window)"
                        in_window = True
                    else:
                        q_status = f"Active (available through {last_yr})"
                        in_window = True
                else:
                    first_yr, last_yr = None, None
                    cov = "None"
                    lifecycle = "Not Recorded"
                    q_status = "Variable not observed at this station"
                    in_window = False

                reports.append({
                    "station": st,
                    "name": name,
                    "variable": can_v,
                    "element": elem,
                    "first_year": first_yr,
                    "last_year": last_yr,
                    "coverage_window": cov,
                    "sensor_lifecycle": lifecycle,
                    "query_status": q_status,
                    "is_reporting_in_window": in_window,
                })
        return pd.DataFrame(reports)

    async def _fetch(
        self,
        variables: List[str],
        start_date: Optional[Union[str, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, datetime, pd.Timestamp]] = None,
        format: str = "long",
        column_key: str = "station",
        apply_qc: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Internal async fetch of GHCN-Daily observations across configured stations.

        Applies quality-control sanitization to raw elements BEFORE deriving
        ``t2m`` (row-wise backfill where ``TAVG`` is missing) and ``dtr``.

        Shape contract:
        - ``format="long"``: ``(N_records, 8)`` with tz-naive UTC ``time``.
        - ``format="wide"``: ``(T_timestamps, N_stations * C_vars)`` with tz-naive
          UTC ``time`` index and 2-level ``MultiIndex(['station_id', 'parameter'])``.
        """
        if not self.stations:
            raise ValueError("No stations configured.")

        qc_active = self.apply_qc if apply_qc is None else apply_qc
        raw_start = start_date if start_date is not None else "1980-01-01"
        if end_date is not None:
            dt_start, dt_end = parse_date_bounds(raw_start, end_date, inclusive_date_only=True)
        else:
            dt_start = parse_utc_naive(raw_start)
            dt_end = parse_utc_naive(pd.Timestamp.now("UTC"))

        semaphore = asyncio.Semaphore(self.async_workers)

        elem_map: Dict[str, Tuple[str, Callable[[Any], Any]]] = {}
        requested_vars: List[str] = []
        needs_derived_t2m = False
        needs_derived_dtr = False
        t2m_aliases = {"2m_temperature", "t2m", "t2m_avg", "t2m_mean", "tavg", "temperature", "temp"}
        dtr_aliases = {"dtr", "diurnal_range", "diurnal_temperature_range"}

        for v in variables:
            elem, conv, can_v = resolve_daily_variable(v)
            requested_vars.append(can_v)
            if can_v in t2m_aliases:
                needs_derived_t2m = True
            if can_v in dtr_aliases:
                needs_derived_dtr = True
            if elem != "DTR":
                elem_map[can_v] = (elem, conv)

        if needs_derived_t2m or needs_derived_dtr:
            has_tmax = any(elem == "TMAX" for elem, _ in elem_map.values())
            has_tmin = any(elem == "TMIN" for elem, _ in elem_map.values())
            if not has_tmax:
                elem_map["_tmax_helper"] = ("TMAX", lambda x: x / 10.0)
            if not has_tmin:
                elem_map["_tmin_helper"] = ("TMIN", lambda x: x / 10.0)

        raw_frames: List[pd.DataFrame] = []
        ncei_needed_stations: Set[str] = set()
        s3_errors: Dict[str, BaseException] = {}

        if self.fetch_mode != "ncei":
            use_by_station = len(self.stations) <= self._BY_STATION_THRESHOLD
            if use_by_station:
                async def _fetch_st(st: str, el: str) -> pd.DataFrame:
                    async with semaphore:
                        return await self._fetch_station_element(st, el)

                tasks = [(_fetch_st(st, elem), v, st) for v, (elem, _) in elem_map.items() for st in self.stations]
                results = await asyncio.gather(*(t[0] for t in tasks), return_exceptions=True)

                fetched_stations: Set[str] = set()
                for (_, v, st), res in zip(tasks, results):
                    if isinstance(res, BaseException):
                        s3_errors[st] = res
                        continue
                    if isinstance(res, pd.DataFrame) and not res.empty:
                        df_part = res.copy()
                        df_part["variable"] = v
                        df_part["DATA_VALUE"] = elem_map[v][1](pd.to_numeric(df_part["DATA_VALUE"], errors="coerce"))
                        raw_frames.append(df_part)
                        fetched_stations.add(st)

                ncei_needed_stations = (set(self.stations) - fetched_stations) | set(s3_errors.keys())
            else:
                years = list(range(dt_start.year, dt_end.year + 1))
                station_batches = [
                    self.stations[i : i + self._BY_STATION_THRESHOLD]
                    for i in range(0, len(self.stations), self._BY_STATION_THRESHOLD)
                ]

                async def _fetch_yr(yr: int, el: str, st_batch: List[str]) -> pd.DataFrame:
                    async with semaphore:
                        return await self._fetch_year_element(yr, el, stations=st_batch)

                tasks_yr = [
                    (_fetch_yr(yr, elem, st_batch), v, st_batch)
                    for st_batch in station_batches
                    for v, (elem, _) in elem_map.items()
                    for yr in years
                ]
                results_yr = await asyncio.gather(*(t[0] for t in tasks_yr), return_exceptions=True)

                for (_, v, st_batch), res in zip(tasks_yr, results_yr):
                    if isinstance(res, BaseException):
                        raise res
                    if isinstance(res, pd.DataFrame) and not res.empty:
                        st_set = set(st_batch)
                        df_part = res[res["ID"].isin(st_set)].copy()
                        if not df_part.empty:
                            df_part["variable"] = v
                            df_part["DATA_VALUE"] = elem_map[v][1](pd.to_numeric(df_part["DATA_VALUE"], errors="coerce"))
                            raw_frames.append(df_part)
        else:
            ncei_needed_stations = set(self.stations)

        if ncei_needed_stations:
            async def _fetch_ncei(st: str) -> pd.DataFrame:
                async with semaphore:
                    return await self._fetch_ncei_station(st)

            ncei_list = sorted(ncei_needed_stations)
            ncei_tasks = [(_fetch_ncei(st), st) for st in ncei_list]
            ncei_results = await asyncio.gather(*(t[0] for t in ncei_tasks), return_exceptions=True)

            for (_, st), res in zip(ncei_tasks, ncei_results):
                if isinstance(res, BaseException):
                    raise res
                if isinstance(res, pd.DataFrame) and not res.empty:
                    df_ncei = res.copy()
                    df_ncei["DATE"] = df_ncei["DATE"].astype(str).str.replace("-", "", regex=False)
                    added_for_st = False
                    for v, (elem, unit_conv) in elem_map.items():
                        if elem in df_ncei.columns:
                            sub = pd.DataFrame()
                            sub["ID"] = df_ncei["STATION"]
                            sub["DATE"] = df_ncei["DATE"]
                            sub["DATA_VALUE"] = unit_conv(pd.to_numeric(df_ncei[elem], errors="coerce"))
                            flag_col = f"{elem}_ATTRIBUTES"
                            if flag_col in df_ncei.columns:
                                sub["Q_FLAG"] = df_ncei[flag_col].apply(_extract_q_flag)
                            else:
                                sub["Q_FLAG"] = ""
                            sub["variable"] = v
                            valid_sub = sub.dropna(subset=["DATA_VALUE"])
                            if not valid_sub.empty:
                                # Drop any prior S3 rows for (st, v) so NCEI fallback replaces
                                # rather than duplicating extensive variables (e.g., PRCP)
                                pruned_frames: List[pd.DataFrame] = []
                                for existing_df in raw_frames:
                                    if (
                                        "ID" in existing_df.columns
                                        and "variable" in existing_df.columns
                                    ):
                                        keep_mask = ~(
                                            (existing_df["ID"].astype(str) == str(st))
                                            & (existing_df["variable"].astype(str) == str(v))
                                        )
                                        if bool(keep_mask.all()):
                                            pruned_frames.append(existing_df)
                                        elif bool(keep_mask.any()):
                                            pruned_frames.append(existing_df.loc[keep_mask].copy())
                                    else:
                                        pruned_frames.append(existing_df)
                                raw_frames = pruned_frames
                                raw_frames.append(valid_sub)
                                added_for_st = True
                    if added_for_st:
                        s3_errors.pop(st, None)
                elif st in s3_errors:
                    raise s3_errors[st]
        if s3_errors:
            first_err = next(iter(s3_errors.values()))
            raise first_err

        if not raw_frames:
            empty_long = pd.DataFrame(
                columns=["time", "lat", "lon", "elev", "station", "observation", "variable", "lat_lon"]
            )
            if format.lower() == "wide":
                return to_wide(empty_long, column_key=column_key)
            return empty_long

        df = pd.concat(raw_frames, ignore_index=True)
        df = df[df["Q_FLAG"].isna() | (df["Q_FLAG"] == "") | (df["Q_FLAG"] == " ")].copy()
        df["time"] = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["time", "DATA_VALUE"]).copy()
        if getattr(df["time"].dt, "tz", None) is not None:
            df["time"] = df["time"].dt.tz_convert("UTC").dt.tz_localize(None)

        df = df[(df["time"] >= dt_start) & (df["time"] <= dt_end)].copy()

        meta = self.get_station_metadata(self.cache_dir)[["ID", "LAT", "LON", "ELEV"]].drop_duplicates("ID")
        df = df.merge(meta, on="ID", how="left").rename(
            columns={"LAT": "lat", "LON": "lon", "ELEV": "elev", "ID": "station", "DATA_VALUE": "observation"}
        )

        # Run quality control sanitization on raw elements BEFORE deriving t2m / dtr
        df = clean_daily_dataframe(df, apply_qc=qc_active)
        df = _deduplicate_long_observations(df)

        tmax_var_names = [v for v, (el, _) in elem_map.items() if el == "TMAX"]
        tmin_var_names = [v for v, (el, _) in elem_map.items() if el == "TMIN"]

        # Row-wise backfill of t2m where direct TAVG is absent or NaN
        if needs_derived_t2m:
            target_t2m_name = next((v for v in requested_vars if v in t2m_aliases), "t2m")
            tmax_sub = (
                df[df["variable"].isin(tmax_var_names)][["time", "station", "lat", "lon", "elev", "observation"]]
                .rename(columns={"observation": "tmax_val"})
            )
            tmin_sub = (
                df[df["variable"].isin(tmin_var_names)][["time", "station", "observation"]]
                .rename(columns={"observation": "tmin_val"})
            )
            if not tmax_sub.empty and not tmin_sub.empty:
                derived = tmax_sub.merge(tmin_sub, on=["time", "station"], how="inner")
                derived["observation"] = (derived["tmax_val"] + derived["tmin_val"]) / 2.0
                derived["variable"] = target_t2m_name
                derived = derived[["time", "lat", "lon", "elev", "station", "observation", "variable"]]

                existing_tavg = df[df["variable"] == target_t2m_name][["time", "station"]].drop_duplicates()
                if not existing_tavg.empty:
                    derived = derived.merge(existing_tavg, on=["time", "station"], how="left", indicator=True)
                    derived = derived[derived["_merge"] == "left_only"].drop(columns=["_merge"])

                if not derived.empty:
                    df = pd.concat([df, derived], ignore_index=True)

        # Derive DTR from QC-sanitized TMAX and TMIN
        if needs_derived_dtr:
            target_dtr_name = next((v for v in requested_vars if v in dtr_aliases), "dtr")
            tmax_sub = (
                df[df["variable"].isin(tmax_var_names)][["time", "station", "lat", "lon", "elev", "observation"]]
                .rename(columns={"observation": "tmax_val"})
            )
            tmin_sub = (
                df[df["variable"].isin(tmin_var_names)][["time", "station", "observation"]]
                .rename(columns={"observation": "tmin_val"})
            )
            if not tmax_sub.empty and not tmin_sub.empty:
                derived_dtr = tmax_sub.merge(tmin_sub, on=["time", "station"], how="inner")
                derived_dtr["observation"] = derived_dtr["tmax_val"] - derived_dtr["tmin_val"]
                derived_dtr["variable"] = target_dtr_name
                derived_dtr = derived_dtr[["time", "lat", "lon", "elev", "station", "observation", "variable"]]
                derived_dtr = clean_daily_dataframe(derived_dtr, apply_qc=qc_active)
                if not derived_dtr.empty:
                    df = pd.concat([df, derived_dtr], ignore_index=True)

        df = df[~df["variable"].astype(str).str.startswith("_")].copy()
        if requested_vars:
            df = df[df["variable"].isin(set(requested_vars))].copy()

        df = _deduplicate_long_observations(df)

        if df.empty:
            empty_long = pd.DataFrame(
                columns=["time", "lat", "lon", "elev", "station", "observation", "variable", "lat_lon"]
            )
            if format.lower() == "wide":
                return to_wide(empty_long, column_key=column_key)
            return empty_long

        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df["elev"] = pd.to_numeric(df["elev"], errors="coerce")
        df["lat_lon"] = np.where(
            df["lat"].notna() & df["lon"].notna(),
            np.round(df["lat"], 3).astype(str) + "_" + np.round(df["lon"], 3).astype(str),
            "nan_nan",
        )
        long_df = df[["time", "lat", "lon", "elev", "station", "observation", "variable", "lat_lon"]].reset_index(
            drop=True
        )

        if format.lower() == "wide":
            return to_wide(long_df, column_key=column_key)
        return long_df


# =====================================================================
# 6. GHCN-Hourly Engine
# =====================================================================


class GHCNHourly(_GHCNBase):
    """NOAA GHCN-Hourly ingestion engine (by-year Parquet/PSV + POR fallback)."""

    BASE_URL: str = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network"
    METADATA_URL: str = (
        "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh-station-list.csv"
    )
    COUNTRIES_URL: str = (
        "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcn-countries.txt"
    )

    def __init__(
        self,
        stations: Optional[Sequence[str]] = None,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        verbose: bool = True,
        async_workers: int = 16,
        fetch_mode: str = "auto",
        access_method: str = "auto",
        apply_qc: bool = True,
        min_year: Optional[int] = None,
        active_only: bool = False,
        **kwargs: Any,
    ) -> None:
        self.cache_dir = cache_dir
        self.verbose = verbose
        self.async_workers = async_workers
        self.fetch_mode = fetch_mode or access_method
        self.access_method = (access_method or fetch_mode or "auto").lower()
        self.apply_qc = apply_qc
        self.min_year = min_year
        self.active_only = active_only
        os.makedirs(self.cache_dir, exist_ok=True)

        self.station_alias_map: Dict[str, str] = {}
        self.requested_stations = list(stations or [])

        resolved_stations: Optional[List[str]] = None
        if stations is not None:
            resolved_stations = []
            for s in stations:
                canon_id, meta = self.resolve_station(s, cache_dir=cache_dir)
                resolved_stations.append(canon_id)
                self.station_alias_map[str(s).upper()] = canon_id
                self.station_alias_map[canon_id] = str(s).upper()
                if meta.get("icao"):
                    self.station_alias_map[str(meta["icao"]).upper()] = canon_id

        self.stations = self._resolve_station_selection(
            stations=resolved_stations,
            region=region,
            countries=countries,
            country_codes=country_codes,
            bounds=bounds,
            cache_dir=cache_dir,
            min_year=min_year,
            active_only=active_only,
        )

    @classmethod
    def resolve_station(cls, query: str, cache_dir: str = "./ghcn_cache") -> Tuple[str, Dict[str, Any]]:
        """
        Resolve an ICAO airport code, WMO ID, or GHCN_ID to its official NOAA GHCN_ID.
        """
        clean = str(query).strip().upper()
        if clean.startswith("GHCNH_"):
            clean = clean[6:]

        try:
            meta = cls.get_station_metadata(cache_dir=cache_dir)
        except Exception:
            return clean, {}

        id_col = "ID" if "ID" in meta.columns else "GHCN_ID"

        m = meta[meta[id_col].astype(str).str.upper() == clean]
        if not m.empty:
            row = m.iloc[0]
            return str(row[id_col]), {
                "name": str(row.get("NAME", "")),
                "icao": str(row.get("ICAO", "")),
                "wmo": str(row.get("WMO_ID", "")),
            }

        if "ICAO" in meta.columns:
            m = meta[meta["ICAO"].astype(str).str.upper() == clean]
            if not m.empty:
                row = m.iloc[0]
                return str(row[id_col]), {
                    "name": str(row.get("NAME", "")),
                    "icao": str(row.get("ICAO", "")),
                    "wmo": str(row.get("WMO_ID", "")),
                }

        if "WMO_ID" in meta.columns:
            clean_wmo = clean.replace(".0", "")
            m = meta[meta["WMO_ID"].astype(str).str.strip().str.replace(".0", "", regex=False) == clean_wmo]
            if not m.empty:
                row = m.iloc[0]
                return str(row[id_col]), {
                    "name": str(row.get("NAME", "")),
                    "icao": str(row.get("ICAO", "")),
                    "wmo": str(row.get("WMO_ID", "")),
                }

        m = meta[meta[id_col].astype(str).str.upper().str.endswith(clean)]
        if not m.empty:
            row = m.iloc[0]
            return str(row[id_col]), {
                "name": str(row.get("NAME", "")),
                "icao": str(row.get("ICAO", "")),
                "wmo": str(row.get("WMO_ID", "")),
            }

        return clean, {}

    @classmethod
    def get_station_metadata(cls, cache_dir: str = "./ghcn_cache") -> pd.DataFrame:
        """Load and atomically cache official NOAA GHCN-Hourly station list."""
        os.makedirs(cache_dir, exist_ok=True)
        meta_path = os.path.join(cache_dir, "ghcnh-station-list.csv")

        if not os.path.exists(meta_path) or os.path.getsize(meta_path) == 0:
            payload = http_get_bytes(cls.METADATA_URL, timeout=30.0, max_retries=3)
            atomic_write_file(payload, meta_path)

        df = pd.read_csv(meta_path)
        col_rename = {
            "GHCN_ID": "ID",
            "Station_ID": "ID",
            "NAME": "NAME",
            "Station_name": "NAME",
            "LATITUDE": "LAT",
            "Latitude": "LAT",
            "LONGITUDE": "LON",
            "Longitude": "LON",
            "ELEVATION": "ELEV",
            "Elevation": "ELEV",
        }
        for old_c, new_c in col_rename.items():
            if old_c in df.columns and new_c not in df.columns:
                df[new_c] = df[old_c]

        df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
        df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
        df["ELEV"] = pd.to_numeric(df["ELEV"], errors="coerce")

        if "ISO_CODE" in df.columns:
            df["country_code"] = df["ISO_CODE"].fillna(df["ID"].astype(str).str[:2])
        else:
            df["country_code"] = df["ID"].astype(str).str[:2]
        return df

    @classmethod
    def get_stations(
        cls,
        region: Optional[str] = None,
        countries: Optional[Union[str, List[str]]] = None,
        country_codes: Optional[Union[str, List[str]]] = None,
        bounds: Optional[Union[SpatialBoundingBox, Dict[str, float], Sequence[float], str]] = None,
        cache_dir: str = "./ghcn_cache",
        include_inventory: bool = True,
        min_year: Optional[int] = None,
        active_only: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Discover and filter GHCN-Hourly stations worldwide or by region.
        Applies ``active_only`` / ``min_year`` when lifecycle end-year columns
        are present, or emits a warning when the hourly catalog lacks them.
        """
        meta = cls.get_station_metadata(cache_dir=cache_dir).copy()
        if "country_code" not in meta.columns:
            if "ISO_CODE" in meta.columns:
                meta["country_code"] = meta["ISO_CODE"].fillna(meta["ID"].astype(str).str[:2])
            else:
                meta["country_code"] = meta["ID"].astype(str).str[:2]

        country_meta = GHCNDaily.get_country_metadata(cache_dir=cache_dir)

        target_codes: Set[str] = set()
        if region:
            reg_clean = region.strip().lower().replace("-", "_").replace(" ", "_")
            if reg_clean in GLOBAL_REGIONS:
                target_codes.update(GLOBAL_REGIONS[reg_clean])
            else:
                available = list(GLOBAL_REGIONS.keys())
                raise ValueError(f"Unknown region '{region}'. Available presets: {available}")

        if country_codes:
            if isinstance(country_codes, str):
                country_codes = [country_codes]
            target_codes.update([cc.upper() for cc in country_codes])

        if countries:
            if isinstance(countries, str):
                countries = [countries]
            for c in countries:
                c_clean = c.strip()
                if len(c_clean) == 2:
                    target_codes.add(c_clean.upper())
                else:
                    c_low = c_clean.lower()
                    if not country_meta.empty:
                        matched = country_meta[
                            country_meta["country_name"].str.lower().str.contains(c_low, regex=False)
                        ]
                        if not matched.empty:
                            target_codes.update(matched["country_code"].tolist())
                    matched_ids = meta[
                        meta["NAME"].astype(str).str.upper().str.contains(c_clean.upper(), regex=False)
                    ]["ID"].tolist()
                    target_codes.update([str(m)[:2] for m in matched_ids])

        if target_codes:
            iso_col = meta["ISO_CODE"] if "ISO_CODE" in meta.columns else pd.Series(index=meta.index, dtype=str)
            meta = meta[
                meta["country_code"].isin(target_codes)
                | meta["ID"].astype(str).str[:2].isin(target_codes)
                | iso_col.isin(target_codes)
            ].copy()

        parsed_bounds = _parse_ghcn_bounds(bounds)
        if parsed_bounds is not None:
            min_lat, max_lat, min_lon, max_lon = parsed_bounds
            meta = meta[
                (meta["LAT"] >= min_lat)
                & (meta["LAT"] <= max_lat)
                & (meta["LON"] >= min_lon)
                & (meta["LON"] <= max_lon)
            ].copy()

        effective_min_year = (min_year if min_year is not None else 2020) if active_only else min_year
        if effective_min_year is not None:
            end_yr_col = next(
                (
                    col
                    for col in ("last_year", "LAST_YEAR", "end_year", "END_YEAR", "POR_END", "END_DATE")
                    if col in meta.columns
                ),
                None,
            )
            if end_yr_col is not None:
                raw_vals = meta[end_yr_col]
                numeric_yr = pd.to_numeric(raw_vals, errors="coerce")
                if numeric_yr.isna().all():
                    dt_vals = pd.to_datetime(raw_vals, errors="coerce")
                    numeric_yr = dt_vals.dt.year
                meta = meta[numeric_yr >= effective_min_year].copy()
            else:
                msg = (
                    "GHCN-Hourly station catalog lacks lifecycle end-year columns; "
                    f"active_only={active_only} / min_year={min_year} filter cannot be applied."
                )
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)

        return meta.reset_index(drop=True)

    async def _fetch_station_year(self, station: str, year: int, access_method: str = "auto") -> pd.DataFrame:
        """
        Fetch hourly observations for a station in a specific year.
        Supports by-year Parquet and by-year PSV with atomic local caching.
        """
        cache_pq = os.path.join(self.cache_dir, f"h_{station}_{year}.parquet")
        cache_psv = os.path.join(self.cache_dir, f"h_{station}_{year}.psv")
        max_age = _MUTABLE_CACHE_MAX_AGE_S if year >= datetime.now().year else None

        if _is_cache_fresh(cache_pq, max_age_s=max_age):
            try:
                return await asyncio.to_thread(pd.read_parquet, cache_pq)
            except Exception as exc:
                logger.warning("Corrupt GHCNh parquet cache %s (%s); re-fetching.", cache_pq, exc)
        if _is_cache_fresh(cache_psv, max_age_s=max_age):
            try:
                return await asyncio.to_thread(pd.read_csv, cache_psv, sep="|", low_memory=False)
            except Exception as exc:
                logger.warning("Corrupt GHCNh PSV cache %s (%s); re-fetching.", cache_psv, exc)

        pq_url = f"{self.BASE_URL}/hourly/access/by-year/{year}/parquet/GHCNh_{station}_{year}.parquet"
        psv_url = f"{self.BASE_URL}/hourly/access/by-year/{year}/psv/GHCNh_{station}_{year}.psv"

        if access_method in ("by_year_psv", "psv"):
            urls_to_try = [(psv_url, False)]
        elif access_method in ("by_year_parquet", "parquet"):
            urls_to_try = [(pq_url, True)]
        else:
            urls_to_try = [(pq_url, True), (psv_url, False)] if HAS_PYARROW else [(psv_url, False), (pq_url, True)]

        def _fetch_sync() -> pd.DataFrame:
            last_transient_err: Optional[Exception] = None
            for url, is_parquet in urls_to_try:
                try:
                    data = http_get_bytes(url, timeout=30.0, max_retries=3)
                except Exception as exc:
                    if _is_http_404(exc):
                        continue
                    last_transient_err = exc
                    continue

                if not data:
                    continue

                if is_parquet:
                    try:
                        return pd.read_parquet(io.BytesIO(data))
                    except Exception as exc:
                        logger.warning("Failed decoding GHCNh Parquet from %s (%s)", url, exc)
                        last_transient_err = exc
                        continue
                else:
                    return pd.read_csv(io.BytesIO(data), sep="|", low_memory=False)

            if last_transient_err is not None:
                raise last_transient_err
            return pd.DataFrame()

        df = await asyncio.to_thread(_fetch_sync)
        if not df.empty:
            def _write_cache() -> None:
                if HAS_PYARROW:
                    try:
                        atomic_write_parquet(df, cache_pq, index=False)
                        return
                    except Exception:
                        pass
                atomic_write_file(lambda p: df.to_csv(p, sep="|", index=False), cache_psv)

            await asyncio.to_thread(_write_cache)
        return df

    async def _fetch_station_por(self, station: str) -> pd.DataFrame:
        """Fetch Period-of-Record hourly telemetry via NCEI by-station PSV endpoint."""
        cache_pq = os.path.join(self.cache_dir, f"h_por_{station}.parquet")
        cache_psv = os.path.join(self.cache_dir, f"h_por_{station}.psv")

        if _is_cache_fresh(cache_pq, max_age_s=_MUTABLE_CACHE_MAX_AGE_S):
            try:
                return await asyncio.to_thread(pd.read_parquet, cache_pq)
            except Exception as exc:
                logger.warning("Corrupt GHCNh POR parquet cache %s (%s); re-fetching.", cache_pq, exc)
        if _is_cache_fresh(cache_psv, max_age_s=_MUTABLE_CACHE_MAX_AGE_S):
            try:
                return await asyncio.to_thread(pd.read_csv, cache_psv, sep="|", low_memory=False)
            except Exception as exc:
                logger.warning("Corrupt GHCNh POR PSV cache %s (%s); re-fetching.", cache_psv, exc)

        url = f"{self.BASE_URL}/hourly/access/by-station/GHCNh_{station}_por.psv"
        try:
            data = await asyncio.to_thread(http_get_bytes, url, timeout=90.0, max_retries=3)
        except Exception as exc:
            if _is_http_404(exc):
                return pd.DataFrame()
            raise

        if not data:
            return pd.DataFrame()

        df = await asyncio.to_thread(pd.read_csv, io.BytesIO(data), sep="|", low_memory=False)
        if not df.empty:
            def _write_cache() -> None:
                if HAS_PYARROW:
                    try:
                        atomic_write_parquet(df, cache_pq, index=False)
                        return
                    except Exception:
                        pass
                atomic_write_file(lambda p: df.to_csv(p, sep="|", index=False), cache_psv)

            await asyncio.to_thread(_write_cache)
        return df

    async def _fetch(
        self,
        variables: List[str],
        start_date: Optional[Union[str, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, datetime, pd.Timestamp]] = None,
        format: str = "long",
        column_key: str = "station",
        apply_qc: Optional[bool] = None,
        access_method: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Internal async fetch of GHCN-Hourly observations across configured stations.

        Applies companion ``*_Quality_Code`` filtering and plausibility checks prior
        to deriving wind components and relative humidity.

        Shape contract:
        - ``format="long"``: ``(N_records, 8+)`` with tz-naive UTC ``time``.
        - ``format="wide"``: ``(T_timestamps, N_stations * C_vars)`` with tz-naive
          UTC ``time`` index and 2-level ``MultiIndex(['station_id', 'parameter'])``.
        """
        if not self.stations:
            raise ValueError("No stations configured.")

        method = (access_method or self.access_method or "auto").lower()
        qc_active = self.apply_qc if apply_qc is None else apply_qc
        raw_start = start_date if start_date is not None else "2020-01-01"
        if end_date is not None:
            dt_start, dt_end = parse_date_bounds(raw_start, end_date, inclusive_date_only=True)
        else:
            dt_start = parse_utc_naive(raw_start)
            dt_end = parse_utc_naive(pd.Timestamp.now("UTC"))
        years = list(range(dt_start.year, dt_end.year + 1))

        semaphore = asyncio.Semaphore(self.async_workers)
        frames: List[pd.DataFrame] = []

        if method in ("by_station", "by_station_psv"):
            async def _bounded_por(st: str) -> pd.DataFrame:
                async with semaphore:
                    return await self._fetch_station_por(st)

            tasks = [(_bounded_por(st), st) for st in self.stations]
            results = await asyncio.gather(*(t[0] for t in tasks), return_exceptions=True)
            for res in results:
                if isinstance(res, BaseException):
                    raise res
                if isinstance(res, pd.DataFrame) and not res.empty:
                    frames.append(res)
        else:
            async def _bounded_year(st: str, yr: int) -> pd.DataFrame:
                async with semaphore:
                    return await self._fetch_station_year(st, yr, access_method=method)

            tasks_yr = [(_bounded_year(st, yr), st) for st in self.stations for yr in years]
            results_yr = await asyncio.gather(*(t[0] for t in tasks_yr), return_exceptions=True)
            year_frames: List[Tuple[str, pd.DataFrame]] = []
            year_errors: Dict[str, BaseException] = {}
            for (_, st), res in zip(tasks_yr, results_yr):
                if isinstance(res, BaseException):
                    year_errors[st] = res
                    continue
                if isinstance(res, pd.DataFrame) and not res.empty:
                    year_frames.append((st, res))

            if method == "auto":
                seen_stations = {
                    str(r["STATION"].iloc[0])
                    for _, r in year_frames
                    if "STATION" in r.columns and not r.empty
                }
                missing_stations = (set(self.stations) - seen_stations) | set(year_errors.keys())
                if missing_stations:
                    async def _fallback_por(st: str) -> pd.DataFrame:
                        async with semaphore:
                            return await self._fetch_station_por(st)

                    por_tasks = [(_fallback_por(st), st) for st in sorted(missing_stations)]
                    por_results = await asyncio.gather(*(t[0] for t in por_tasks), return_exceptions=True)
                    for (_, st), res in zip(por_tasks, por_results):
                        if isinstance(res, BaseException):
                            raise res
                        if isinstance(res, pd.DataFrame) and not res.empty:
                            # Authoritative POR replaces prior per-year S3 frames for this station
                            # so overlapping years never double extensive variables (e.g., precip)
                            year_frames = [(s, f) for s, f in year_frames if s != st]
                            year_frames.append((st, res))
                            if "STATION" not in res.columns or st in set(res["STATION"].astype(str)):
                                year_errors.pop(st, None)
            if year_errors:
                raise next(iter(year_errors.values()))
            frames.extend(f for _, f in year_frames)

        if not frames:
            empty_long = pd.DataFrame(
                columns=["time", "lat", "lon", "elev", "station", "observation", "variable", "lat_lon"]
            )
            if format.lower() == "wide":
                return to_wide(empty_long, column_key=column_key)
            return empty_long

        df = pd.concat(frames, ignore_index=True)
        try:
            parsed_dates = pd.to_datetime(df["DATE"], utc=True, errors="coerce", format="mixed")
        except TypeError:
            parsed_dates = pd.to_datetime(df["DATE"], utc=True, errors="coerce")
        df["DATE"] = parsed_dates.dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.dropna(subset=["DATE"]).copy()
        df = df[(df["DATE"] >= dt_start) & (df["DATE"] <= dt_end)].copy()

        # Filter companion *_Quality_Code flags and plausibility bounds BEFORE derived variables
        df = clean_hourly_dataframe(df, apply_qc=qc_active)

        if "wind_direction" in df.columns and "wind_speed" in df.columns:
            rad = np.radians(pd.to_numeric(df["wind_direction"], errors="coerce"))
            ws = pd.to_numeric(df["wind_speed"], errors="coerce")
            df["u10m"] = -np.sin(rad) * ws
            df["v10m"] = -np.cos(rad) * ws

        needs_rh = any(
            resolve_hourly_variable(v)[0] == "relative_humidity"
            or resolve_hourly_variable(v)[2] in {"rh", "relative_humidity"}
            for v in variables
        )
        if needs_rh:
            if "relative_humidity" not in df.columns or df["relative_humidity"].isna().all():
                if "temperature" in df.columns and "dew_point_temperature" in df.columns:
                    df["relative_humidity"] = calculate_relative_humidity(
                        df["temperature"], df["dew_point_temperature"]
                    )

        for coord_col in ("LATITUDE", "LONGITUDE", "ELEVATION"):
            if coord_col not in df.columns:
                df[coord_col] = np.nan
            else:
                df[coord_col] = pd.to_numeric(df[coord_col], errors="coerce")

        long_frames: List[pd.DataFrame] = []
        for v in variables:
            col_name, unit_conv, can_v = resolve_hourly_variable(v)
            target_col = col_name if col_name in df.columns else (can_v if can_v in df.columns else None)
            if target_col is not None and target_col in df.columns:
                sub = df[["DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "STATION", target_col]].copy()
                sub = sub.rename(
                    columns={
                        "DATE": "time",
                        "LATITUDE": "lat",
                        "LONGITUDE": "lon",
                        "ELEVATION": "elev",
                        "STATION": "station",
                        target_col: "observation",
                    }
                )
                sub["observation"] = unit_conv(pd.to_numeric(sub["observation"], errors="coerce"))
                sub["variable"] = can_v
                long_frames.append(sub.dropna(subset=["observation"]))

        if not long_frames:
            empty_long = pd.DataFrame(
                columns=["time", "lat", "lon", "elev", "station", "observation", "variable", "lat_lon"]
            )
            if format.lower() == "wide":
                return to_wide(empty_long, column_key=column_key)
            return empty_long

        res_df = pd.concat(long_frames, ignore_index=True).reset_index(drop=True)
        res_df["lat"] = pd.to_numeric(res_df["lat"], errors="coerce")
        res_df["lon"] = pd.to_numeric(res_df["lon"], errors="coerce")
        res_df["elev"] = pd.to_numeric(res_df["elev"], errors="coerce")
        res_df["lat_lon"] = np.where(
            res_df["lat"].notna() & res_df["lon"].notna(),
            np.round(res_df["lat"], 3).astype(str) + "_" + np.round(res_df["lon"], 3).astype(str),
            "nan_nan",
        )

        res_df["ghcn_id"] = res_df["station"]
        if self.station_alias_map:
            res_df["station"] = res_df["station"].apply(lambda s: self.station_alias_map.get(s, s))

        res_df = _deduplicate_long_observations(res_df)
        res_df.attrs["station_aliases"] = self.station_alias_map

        if format.lower() == "wide":
            return to_wide(res_df, column_key=column_key)
        return res_df


# =====================================================================
# 7. Canonical Wide Reshaping
# =====================================================================


def to_wide(
    df: pd.DataFrame,
    index_col: str = "time",
    column_key: str = "station",
    value_col: str = "observation",
    aggfunc: Any = None,
) -> pd.DataFrame:
    """
    Pivot a long observation DataFrame into a canonical 2-level MultiIndex table.

    Shape contract:
    - Input: ``(N_records, >=4)`` with temporal, station, variable/parameter, and value columns.
    - Output: ``(T_timestamps, N_stations * C_parameters)`` with tz-naive UTC
      ``DatetimeIndex`` named ``'time'`` and 2-level column ``MultiIndex``
      with level names ``['station_id', 'parameter']``.
    """
    empty_wide = pd.DataFrame(
        index=pd.DatetimeIndex([], name="time"),
        columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
    )
    if df is None or df.empty:
        return empty_wide

    df_clean = df.copy()
    if index_col not in df_clean.columns and "date" in df_clean.columns:
        index_col = "date"
    if index_col not in df_clean.columns:
        return empty_wide

    t_utc = pd.to_datetime(df_clean[index_col], utc=True, errors="coerce")
    df_clean["time"] = t_utc.dt.tz_convert("UTC").dt.tz_localize(None)
    df_clean = df_clean.dropna(subset=["time"]).copy()
    if df_clean.empty:
        return empty_wide

    if column_key == "lat_lon" and "lat_lon" in df_clean.columns:
        col_target = "lat_lon"
    elif "station_id" in df_clean.columns:
        col_target = "station_id"
    elif "station" in df_clean.columns:
        col_target = "station"
    else:
        return empty_wide

    var_col = "variable" if "variable" in df_clean.columns else ("parameter" if "parameter" in df_clean.columns else None)
    val_col = value_col if value_col in df_clean.columns else ("value" if "value" in df_clean.columns else df_clean.columns[-1])

    if var_col is None:
        df_clean["_param"] = "value"
        var_col = "_param"

    df_clean[col_target] = df_clean[col_target].astype(str)
    df_clean[var_col] = df_clean[var_col].astype(str)

    if isinstance(aggfunc, dict):
        parts: List[pd.DataFrame] = []
        for var_name, func in aggfunc.items():
            sub_df = df_clean[df_clean[var_col] == var_name]
            if not sub_df.empty:
                parts.append(
                    to_wide(sub_df, index_col="time", column_key=column_key, value_col=val_col, aggfunc=func)
                )
        if not parts:
            return empty_wide
        wide = pd.concat(parts, axis=1)
    elif aggfunc is None:
        # Physically conservative aggregation per variable (sum with min_count=1 for precip, max for gust, circular mean for direction, mean for states)
        parts = []
        for var_name, grp in df_clean.groupby(var_col, sort=False):
            var_str = str(var_name)
            method = _get_ghcn_aggregation_method(var_str, default="mean")
            if _is_wind_direction_var(var_str) or method == "circular_mean":
                fn: Any = _circular_mean_deg
            elif method == "sum":
                fn = lambda s: s.sum(min_count=1)
            elif method in ("max", "min"):
                fn = method
            else:
                fn = "mean"
            piv = grp.pivot_table(
                index="time",
                columns=[col_target, var_col],
                values=val_col,
                aggfunc=fn,
            )
            parts.append(piv)
        wide = pd.concat(parts, axis=1) if parts else empty_wide
    else:
        wide = df_clean.pivot_table(
            index="time",
            columns=[col_target, var_col],
            values=val_col,
            aggfunc=aggfunc,
        )

    if wide.empty:
        return empty_wide

    if isinstance(wide.index, pd.DatetimeIndex) and wide.index.tz is not None:
        wide.index = wide.index.tz_convert("UTC").tz_localize(None)
    wide.index = pd.DatetimeIndex(wide.index, name="time")
    if not isinstance(wide.columns, pd.MultiIndex):
        wide.columns = pd.MultiIndex.from_tuples(
            [(str(c), "value") for c in wide.columns],
            names=["station_id", "parameter"],
        )
    else:
        wide.columns.names = ["station_id", "parameter"]

    return wide.sort_index(axis=0).sort_index(axis=1)


# =====================================================================
# 8. Unified BaseStationExtractor & SourceRegistry Integration
# =====================================================================


def _build_default_ghcn_parameters() -> List[Dict[str, Any]]:
    """Build canonical GHCN parameter catalog aligned with ``SourceRegistry``."""
    spec = SourceRegistry.get("ghcn")
    records: List[Dict[str, Any]] = []
    for var_spec in spec.variables.values():
        records.append({
            "parameter_id": var_spec.canonical_name,
            "parameter": var_spec.canonical_name,
            "canonical_name": var_spec.canonical_name,
            "standard_name": var_spec.cf_standard_name or var_spec.canonical_name,
            "units": var_spec.canonical_unit,
            "physical_type": var_spec.physical_type,
            "resampling_method": var_spec.aggregation,
            "description": var_spec.description,
            "source": "ghcn",
        })
    return records


def _build_ghcn_supported_variables() -> Set[str]:
    """Collect all valid GHCN variable names, aliases, and NOAA element codes."""
    pool: Set[str] = set()
    spec = SourceRegistry.get("ghcn")
    for key, var_spec in spec.variables.items():
        pool.add(key)
        pool.add(key.lower())
        pool.add(var_spec.canonical_name)
        pool.add(var_spec.canonical_name.lower())
        for alias in var_spec.aliases:
            pool.add(alias)
            pool.add(alias.lower())
            pool.add(alias.lower().replace("-", "_"))
    pool.update(GHCNDailyLexicon.keys())
    pool.update(GHCNHourlyLexicon.keys())
    pool.update({
        "TMAX", "TMIN", "TAVG", "PRCP", "MDPR", "DAPR", "EVAP",
        "AWND", "AWDR", "WSFG", "TOBS", "RHAV", "SNOW", "SNWD", "WT03", "WT08", "DTR",
    })
    return pool


DEFAULT_GHCN_PARAMETERS: List[Dict[str, Any]] = _build_default_ghcn_parameters()
_GHCN_SUPPORTED_VARIABLES: Set[str] = _build_ghcn_supported_variables()


@register_source(SourceRegistry.get("ghcn"), overwrite=True)
class GHCNExtractor(BaseStationExtractor):
    """
    NOAA Global Historical Climatology Network (GHCN) Extraction Engine.

    Implements ``BaseStationExtractor`` and registers with ``SourceRegistry`` for
    both GHCN-Daily and GHCN-Hourly ground observations.
    """

    extractor_name: str = "ghcnd"
    network_name: str = "ghcn"
    modality: Literal["station", "gridded", "point", "static"] = "station"
    supported_variables: Optional[Set[str]] = _GHCN_SUPPORTED_VARIABLES

    def __init__(
        self,
        output_dir: Union[str, pathlib.Path] = "./mashariki-data/obs/ghcn",
        resolution: str = "daily",
        region: Optional[str] = "africa",
        stations: Optional[Sequence[str]] = None,
        apply_qc: bool = True,
        max_workers: Optional[int] = None,
        show_progress: bool = True,
        resume: bool = True,
        overwrite: bool = False,
        keep_cache: bool = False,
    ) -> None:
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.resolution = resolution
        self.region = region
        self.stations = [str(s).strip() for s in stations] if stations is not None else None
        self.apply_qc = apply_qc
        self.max_workers = clamp_max_workers(max_workers, default=4, source="ghcnd")
        self.show_progress = bool(show_progress)
        self.resume = bool(resume)
        self.overwrite = bool(overwrite)
        self.keep_cache = bool(keep_cache)

    def get_stations(
        self,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Discover GHCN station metadata filtered by optional ``bbox`` or region."""
        parsed_bbox = self.parse_bbox(bbox) if bbox is not None else None
        bounds_dict = _bounds_to_dict(parsed_bbox)
        cls: Union[type[GHCNDaily], type[GHCNHourly]] = (
            GHCNHourly if self.resolution.lower().startswith("hour") else GHCNDaily
        )
        region_arg = kwargs.pop("region", None if bounds_dict is not None else self.region)
        cache_dir = str(kwargs.pop("cache_dir", self.output_dir / "cache"))
        return cls.get_stations(
            region=region_arg,
            bounds=bounds_dict,
            cache_dir=cache_dir,
            **kwargs,
        )

    @staticmethod
    def _to_canonical_semi_wide(
        df: pd.DataFrame,
        *,
        harmonize: bool = True,
        requested_vars: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """
        Convert a fetched GHCN long or wide DataFrame into canonical semi-wide
        Parquet format ``['time', 'station_id', <vars>]`` with tz-naive UTC ``time``.

        Shape contract:
            Input: long ``(N_records, >=4)`` or wide ``(T, N_stations * C_vars)``.
            Output: ``(T * N_stations, 2 + C_vars)`` with columns ``['time', 'station_id', ...vars]``.
        """
        canon_cols: List[str] = []
        if requested_vars:
            for v in requested_vars:
                c_name = _canonicalize_ghcn_variable(v) if harmonize else str(v)
                if c_name not in canon_cols:
                    canon_cols.append(c_name)

        if df is None or df.empty:
            empty_df = pd.DataFrame(columns=["time", "station_id"] + canon_cols)
            empty_df["time"] = pd.to_datetime(empty_df["time"])
            return empty_df

        if isinstance(df.columns, pd.MultiIndex):
            stacked = df.stack(level=0, future_stack=True)
            stacked.index.names = ["time", "station_id"]
            semi = stacked.reset_index()
        else:
            work = df.copy()
            if "station" in work.columns and "station_id" not in work.columns:
                work = work.rename(columns={"station": "station_id"})
            if "variable" in work.columns and "observation" in work.columns:
                work["time"] = pd.to_datetime(work["time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
                if harmonize:
                    work["variable"] = work["variable"].map(lambda x: _canonicalize_ghcn_variable(str(x)))
                work = _deduplicate_long_observations(
                    work,
                    time_col="time",
                    station_col="station_id",
                    variable_col="variable",
                    value_col="observation",
                )
                semi = work.pivot(index=["time", "station_id"], columns="variable", values="observation").reset_index()
                semi.columns.name = None
            else:
                semi = work

        if "time" in semi.columns:
            semi["time"] = pd.to_datetime(semi["time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
        if "station_id" in semi.columns:
            semi["station_id"] = semi["station_id"].astype(str)

        if harmonize:
            rename_map: Dict[str, str] = {}
            for col in semi.columns:
                if col not in ("time", "station_id"):
                    canon = _canonicalize_ghcn_variable(str(col))
                    if canon != col:
                        rename_map[col] = canon
            if rename_map:
                semi = semi.rename(columns=rename_map)
            if semi.columns.duplicated().any():
                dedup_cols: Dict[str, Any] = {}
                for col_name in dict.fromkeys(semi.columns):
                    col_slice = semi.loc[:, semi.columns == col_name]
                    if col_slice.shape[1] == 1:
                        dedup_cols[col_name] = col_slice.iloc[:, 0]
                    else:
                        acc = col_slice.iloc[:, 0]
                        for j in range(1, col_slice.shape[1]):
                            acc = acc.combine_first(col_slice.iloc[:, j])
                        dedup_cols[col_name] = acc
                semi = pd.DataFrame(dedup_cols, index=semi.index)

        var_cols = [c for c in semi.columns if c not in ("time", "station_id")]
        ordered_cols = ["time", "station_id"] + sorted(dict.fromkeys(var_cols))
        semi = semi[ordered_cols].sort_values(by=["time", "station_id"]).reset_index(drop=True)
        return semi

    @staticmethod
    def _harmonize_long_frame(df: pd.DataFrame, *, harmonize: bool = True) -> pd.DataFrame:
        """Ensure tz-naive UTC ``time``, canonical ``station_id``, and optional canonical variable names."""
        if df is None or df.empty:
            empty = pd.DataFrame(
                columns=["time", "lat", "lon", "elev", "station_id", "station", "observation", "variable", "lat_lon"]
            )
            empty["time"] = pd.to_datetime(empty["time"])
            return empty
        out = df.copy()
        if "time" in out.columns:
            out["time"] = pd.to_datetime(out["time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
        if "station" in out.columns and "station_id" not in out.columns:
            out["station_id"] = out["station"].astype(str)
        if harmonize and "variable" in out.columns:
            out["variable"] = out["variable"].map(lambda x: _canonicalize_ghcn_variable(str(x)))
            out = _deduplicate_long_observations(out)
        return out

    def _cleanup_caches(self, cache: Any, *, keep_cache: bool) -> None:
        """Clean both ExtractionCache and temporary raw GHCN cache when ``keep_cache=False``."""
        if keep_cache:
            return
        has_failures = bool(cache.get_failed())
        cache.cleanup(keep_on_failure=True)
        raw_cache = self.output_dir / "cache"
        if not has_failures and raw_cache.exists():
            shutil.rmtree(raw_cache, ignore_errors=True)

    def extract(
        self,
        start_date: Union[str, datetime, pd.Timestamp],
        end_date: Union[str, datetime, pd.Timestamp],
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        variables: Optional[Sequence[str]] = None,
        stations: Optional[Sequence[str]] = None,
        format: str = "wide",
        save_parquet: bool = True,
        show_progress: Optional[bool] = None,
        resume: Optional[bool] = None,
        overwrite: Optional[bool] = None,
        keep_cache: Optional[bool] = None,
        dry_run: bool = False,
        harmonize: bool = True,
        generate_metadata: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, pathlib.Path, ExtractionEstimate]:
        """
        Execute GHCN observation extraction and optionally persist canonical Parquet.

        Shape contract:
        - ``save_parquet=True``: writes canonical semi-wide Parquet
          ``(T_rows, 2 + C_vars)`` with columns ``['time', 'station_id', <vars>]``
          and returns its ``Path``.
        - ``save_parquet=False, format='wide'``: returns ``(T_timestamps, N_stations * C_vars)``
          DataFrame with tz-naive UTC ``time`` index and 2-level
          ``MultiIndex(['station_id', 'parameter'])`` columns.
        - ``save_parquet=False, format='long'``: returns normalized long DataFrame.
        - ``dry_run=True``: returns ``ExtractionEstimate`` without network calls.
        """
        eff_progress = self.show_progress if show_progress is None else bool(show_progress)
        eff_resume = self.resume if resume is None else bool(resume)
        eff_overwrite = self.overwrite if overwrite is None else bool(overwrite)
        eff_keep_cache = self.keep_cache if keep_cache is None else bool(keep_cache)

        parsed_bbox = self.parse_bbox(bbox) if bbox is not None else None
        target_bounds = _bounds_to_dict(parsed_bbox)

        explicit_stations: Optional[List[str]] = (
            [str(s).strip() for s in stations if str(s).strip()]
            if stations is not None
            else (list(self.stations) if self.stations is not None else None)
        )

        res_str = self.resolution.lower()
        is_hourly = res_str.startswith("hour")
        ghcn_cls: Union[type[GHCNDaily], type[GHCNHourly]] = GHCNHourly if is_hourly else GHCNDaily
        ghcn_cache_dir = str(self.output_dir / "cache")
        allowed_fetch_keys = {"column_key", "access_method"} if is_hourly else {"column_key"}
        fetch_kwargs = {k: v for k, v in kwargs.items() if k in allowed_fetch_keys}

        t_range = self.validate_temporal_range(start_date, end_date)
        validated_stations: Optional[List[str]] = explicit_stations
        if explicit_stations:
            if is_hourly and not dry_run:
                validated_stations = [
                    GHCNHourly.resolve_station(s, cache_dir=ghcn_cache_dir)[0] for s in explicit_stations
                ]
            elif is_hourly and dry_run:
                meta_path = pathlib.Path(ghcn_cache_dir) / "ghcnh-station-list.csv"
                if meta_path.is_file() and meta_path.stat().st_size > 0:
                    validated_stations = [
                        GHCNHourly.resolve_station(s, cache_dir=ghcn_cache_dir)[0] for s in explicit_stations
                    ]
                else:
                    validated_stations = [
                        s
                        for s in explicit_stations
                        if not (len(s) == 4 and s.isalpha()) and not (len(s) == 5 and s.isdigit())
                    ]
            if validated_stations:
                self.validate_stations(validated_stations, strict=True)
        if variables is not None:
            self.validate_variables(variables, strict=True)
        self.validate_temporal_bounds(t_range, strict=False)

        vars_to_fetch = (
            list(variables)
            if variables is not None
            else (
                ["temperature", "dew_point_temperature", "wind_speed", "precipitation"]
                if is_hourly
                else ["t2m_max", "t2m_min", "precipitation"]
            )
        )

        if dry_run:
            return self.estimate_extraction(
                start_date=t_range.start,
                end_date=t_range.end,
                bbox=parsed_bbox,
                variables=vars_to_fetch,
                stations=explicit_stations,
            )

        # Resolve station list upfront (intersecting explicit stations & bbox if both provided;
        # never defaulting to AFRICA_BBOX when explicit stations are passed without bbox).
        if explicit_stations is not None:
            station_inputs = validated_stations if validated_stations is not None else explicit_stations
            if target_bounds is not None:
                resolved_inst = ghcn_cls(
                    stations=station_inputs,
                    region=None,
                    bounds=target_bounds,
                    cache_dir=ghcn_cache_dir,
                    apply_qc=self.apply_qc,
                    async_workers=self.max_workers,
                )
                resolved_stations = list(resolved_inst.stations)
            elif is_hourly:
                resolved_stations = list(dict.fromkeys(station_inputs))
            else:
                resolved_stations = list(dict.fromkeys(explicit_stations))
        else:
            if target_bounds is not None:
                resolved_stations = sorted(set(ghcn_cls.get_stations_bbox(target_bounds, cache_dir=ghcn_cache_dir)))
            else:
                disc = ghcn_cls.get_african_stations(region=self.region or "africa", cache_dir=ghcn_cache_dir)
                id_col = "ID" if "ID" in disc.columns else ("GHCN_ID" if "GHCN_ID" in disc.columns else "Station_ID")
                resolved_stations = sorted(disc[id_col].dropna().astype(str).unique().tolist())

        s_str = t_range.start.strftime("%Y%m%d")
        e_str = t_range.end.strftime("%Y%m%d")
        param_hash = compute_parameter_hash(
            {
                "start_date": t_range.start.isoformat(),
                "end_date": t_range.end.isoformat(),
                "bbox": parsed_bbox,
                "stations": sorted(resolved_stations),
                "variables": vars_to_fetch,
                "resolution": res_str,
                "region": self.region if explicit_stations is None and parsed_bbox is None else None,
                "apply_qc": self.apply_qc,
                "harmonize": harmonize,
                "version": "v2",
            },
            length=12,
        )
        out_file = self.output_dir / f"ghcn_{res_str}_{s_str}_{e_str}_{param_hash}.parquet"

        cache = self.create_cache(
            self.output_dir,
            request_params={
                "start_date": t_range.start.isoformat(),
                "end_date": t_range.end.isoformat(),
                "bbox": parsed_bbox,
                "variables": vars_to_fetch,
                "stations": sorted(resolved_stations),
                "resolution": self.resolution,
                "region": self.region if explicit_stations is None and parsed_bbox is None else None,
                "format": "semi_wide_parquet" if save_parquet else format.lower(),
                "save_parquet": bool(save_parquet),
                "apply_qc": self.apply_qc,
                "harmonize": harmonize,
                "version": "v2",
            },
            resume=eff_resume,
            overwrite=eff_overwrite,
        )

        if save_parquet and eff_resume and not eff_overwrite and out_file.exists() and cache.is_done("ghcn_data"):
            cache.record_hit("ghcn_data")
            if generate_metadata:
                self._safe_generate_metadata(bbox=parsed_bbox, station_ids=resolved_stations)
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            return out_file

        if cache.is_done("ghcn_data") and not save_parquet:
            cache.record_hit("ghcn_data")
            if cache.get_status("ghcn_data") == "empty":
                self._cleanup_caches(cache, keep_cache=eff_keep_cache)
                return to_wide(pd.DataFrame()) if format.lower() == "wide" else self._harmonize_long_frame(pd.DataFrame(), harmonize=harmonize)
            cached_df = cache.load_parquet("ghcn_data")
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            if format.lower() == "wide":
                if isinstance(cached_df.columns, pd.MultiIndex):
                    cached_df.columns.names = ["station_id", "parameter"]
                    if isinstance(cached_df.index, pd.DatetimeIndex) and cached_df.index.tz is not None:
                        cached_df.index = cached_df.index.tz_convert("UTC").tz_localize(None)
                    cached_df.index.name = "time"
                    return cached_df
                return to_wide(cached_df)
            return self._harmonize_long_frame(cached_df, harmonize=harmonize)

        if not resolved_stations:
            cache.mark_empty("ghcn_data")
            if save_parquet:
                empty_semi = self._to_canonical_semi_wide(
                    pd.DataFrame(), harmonize=harmonize, requested_vars=vars_to_fetch
                )
                atomic_write_parquet(empty_semi, out_file, index=False)
                self._cleanup_caches(cache, keep_cache=eff_keep_cache)
                return out_file
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            return to_wide(pd.DataFrame()) if format.lower() == "wide" else self._harmonize_long_frame(pd.DataFrame(), harmonize=harmonize)

        avail_mb = get_available_memory_mb()
        batch_size = 10 if (avail_mb is not None and avail_mb < 8000.0) else 25

        # Batch resolved stations whenever count exceeds batch_size (even when stations=None originally)
        if len(resolved_stations) > batch_size:
            batch_paths: List[pathlib.Path] = []
            batch_frames: List[pd.DataFrame] = []
            with self.progress_bar(
                total=len(resolved_stations),
                unit="station",
                show_progress=eff_progress,
            ) as pbar:
                for batch_idx in range(0, len(resolved_stations), batch_size):
                    batch_stations = resolved_stations[batch_idx : batch_idx + batch_size]
                    batch_key = f"batch_{batch_idx:04d}"
                    pbar.set_postfix(resolution=self.resolution, batch=batch_idx // batch_size + 1)

                    if cache.is_done(batch_key):
                        cache.record_hit(batch_key)
                        if cache.get_status(batch_key) != "empty":
                            cached_p = cache.get_path(batch_key)
                            if cached_p is not None:
                                if save_parquet:
                                    batch_paths.append(cached_p)
                                else:
                                    batch_frames.append(pd.read_parquet(cached_p))
                        pbar.update(len(batch_stations))
                        continue

                    ghcn_batch = ghcn_cls(
                        region=None,
                        stations=batch_stations,
                        bounds=target_bounds,
                        cache_dir=ghcn_cache_dir,
                        apply_qc=self.apply_qc,
                        async_workers=self.max_workers,
                    )
                    try:
                        batch_long = ghcn_batch._run_async(
                            ghcn_batch._fetch(
                                variables=vars_to_fetch,
                                start_date=t_range.start,
                                end_date=t_range.end,
                                format="long",
                                apply_qc=self.apply_qc,
                                **fetch_kwargs,
                            )
                        )
                    except Exception as exc:
                        cache.mark_failed(batch_key, exc)
                        raise

                    if batch_long.empty:
                        cache.mark_empty(batch_key)
                    else:
                        if save_parquet:
                            semi_batch = self._to_canonical_semi_wide(
                                batch_long, harmonize=harmonize, requested_vars=vars_to_fetch
                            )
                            saved_batch = cache.save_parquet(batch_key, semi_batch)
                            batch_paths.append(saved_batch)
                            del semi_batch
                        else:
                            norm_long = self._harmonize_long_frame(batch_long, harmonize=harmonize)
                            cache.save_parquet(batch_key, norm_long)
                            batch_frames.append(norm_long)

                    del batch_long, ghcn_batch
                    gc.collect()
                    pbar.update(len(batch_stations))

            if save_parquet:
                if batch_paths:
                    stream_merge_parquet(
                        batch_paths,
                        out_file,
                        batch_size=batch_size,
                        delete_inputs=False,
                    )
                    cache.save_bytes("ghcn_data", out_file.name.encode("utf-8"), suffix=".done")
                else:
                    empty_semi = self._to_canonical_semi_wide(
                        pd.DataFrame(), harmonize=harmonize, requested_vars=vars_to_fetch
                    )
                    atomic_write_parquet(empty_semi, out_file, index=False)
                    cache.mark_empty("ghcn_data")
                if generate_metadata:
                    self._safe_generate_metadata(bbox=parsed_bbox, station_ids=resolved_stations)
                self._cleanup_caches(cache, keep_cache=eff_keep_cache)
                return out_file

            if not batch_frames:
                cache.mark_empty("ghcn_data")
                self._cleanup_caches(cache, keep_cache=eff_keep_cache)
                return to_wide(pd.DataFrame()) if format.lower() == "wide" else self._harmonize_long_frame(pd.DataFrame(), harmonize=harmonize)

            combined_long = pd.concat(batch_frames, ignore_index=True)
            combined_long = _deduplicate_long_observations(combined_long)
            if format.lower() == "wide":
                wide_df = to_wide(combined_long)
                cache.save_parquet("ghcn_data", wide_df)
                self._cleanup_caches(cache, keep_cache=eff_keep_cache)
                return wide_df
            cache.save_parquet("ghcn_data", combined_long)
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            return combined_long

        ghcn_inst = ghcn_cls(
            region=None,
            stations=resolved_stations,
            bounds=target_bounds,
            cache_dir=ghcn_cache_dir,
            apply_qc=self.apply_qc,
            async_workers=self.max_workers,
        )

        total_units = len(resolved_stations)
        with self.progress_bar(
            total=total_units,
            unit="station",
            show_progress=eff_progress,
        ) as pbar:
            pbar.set_postfix(resolution=self.resolution, phase="fetching")
            try:
                raw_long = ghcn_inst._run_async(
                    ghcn_inst._fetch(
                        variables=vars_to_fetch,
                        start_date=t_range.start,
                        end_date=t_range.end,
                        format="long",
                        apply_qc=self.apply_qc,
                        **fetch_kwargs,
                    )
                )
            except Exception as exc:
                cache.mark_failed("ghcn_data", exc)
                raise

            n_stations_done = (
                int(raw_long["station"].nunique())
                if not raw_long.empty and "station" in raw_long.columns
                else total_units
            )
            pbar.set_postfix(resolution=self.resolution, stations=n_stations_done)
            pbar.update(total_units)

        norm_long = self._harmonize_long_frame(raw_long, harmonize=harmonize)

        if norm_long.empty:
            cache.mark_empty("ghcn_data")
            if save_parquet:
                empty_semi = self._to_canonical_semi_wide(
                    pd.DataFrame(), harmonize=harmonize, requested_vars=vars_to_fetch
                )
                atomic_write_parquet(empty_semi, out_file, index=False)
                self._cleanup_caches(cache, keep_cache=eff_keep_cache)
                return out_file
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            return to_wide(pd.DataFrame()) if format.lower() == "wide" else norm_long

        if save_parquet:
            semi_df = self._to_canonical_semi_wide(
                norm_long, harmonize=harmonize, requested_vars=vars_to_fetch
            )
            cache.save_parquet("ghcn_data", semi_df)
            atomic_write_parquet(semi_df, out_file, index=False)
            del semi_df, norm_long, raw_long
            gc.collect()
            if generate_metadata:
                self._safe_generate_metadata(bbox=parsed_bbox, station_ids=resolved_stations)
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            return out_file

        if format.lower() == "wide":
            wide_df = to_wide(norm_long)
            cache.save_parquet("ghcn_data", wide_df)
            if generate_metadata:
                self._safe_generate_metadata(bbox=parsed_bbox, station_ids=resolved_stations)
            self._cleanup_caches(cache, keep_cache=eff_keep_cache)
            return wide_df

        cache.save_parquet("ghcn_data", norm_long)
        if generate_metadata:
            self._safe_generate_metadata(bbox=parsed_bbox, station_ids=resolved_stations)
        self._cleanup_caches(cache, keep_cache=eff_keep_cache)
        return norm_long

    def _safe_generate_metadata(
        self,
        *,
        bbox: Optional[SpatialBoundingBox] = None,
        station_ids: Optional[Sequence[str]] = None,
    ) -> None:
        """Best-effort metadata catalog write during extract(generate_metadata=True)."""
        try:
            self.generate_metadata_catalogs(bbox=bbox)
        except Exception as exc:
            logger.warning(
                "GHCN metadata generation failed for resolution=%s (stations=%d): %s",
                self.resolution,
                len(station_ids or ()),
                exc,
            )

    def generate_metadata_catalogs(
        self,
        stations_df: Optional[pd.DataFrame] = None,
        output_dir: Optional[Union[str, pathlib.Path]] = None,
        bbox: Optional[SpatialBoundingBox] = None,
    ) -> Tuple[pathlib.Path, pathlib.Path]:
        """
        Generate standardized ``installation.parquet`` and ``parameters.parquet``
        metadata catalogs via ``MetadataCatalogWriter``.

        Shape contract:
            installation: ``(N_stations, 8 + C_extra)`` -> ``{meta_dir}/installation.parquet``
            parameters: ``(N_parameters, 8 + C_extra)`` -> ``{meta_dir}/parameters.parquet``
        """
        meta_dir = pathlib.Path(output_dir) if output_dir is not None else (self.output_dir / "metadata")
        meta_dir.mkdir(parents=True, exist_ok=True)

        if stations_df is None:
            bounds_dict = _bounds_to_dict(bbox)
            cls: Union[type[GHCNDaily], type[GHCNHourly]] = (
                GHCNHourly if self.resolution.lower().startswith("hour") else GHCNDaily
            )
            try:
                stations_df = cls.get_stations(
                    region=self.region,
                    bounds=bounds_dict,
                    cache_dir=str(self.output_dir / "cache"),
                )
            except Exception as exc:
                logger.warning("Dynamic GHCN station lookup exception (%s); using fallback schema.", exc)
                stations_df = pd.DataFrame()

        prepared_stations: Optional[pd.DataFrame] = None
        if stations_df is not None and not stations_df.empty:
            work = stations_df.copy()
            if "country_name" in work.columns and "country" not in work.columns:
                work["country"] = work["country_name"]
            if "element_count" in work.columns and "sensor_count" not in work.columns:
                work["sensor_count"] = pd.to_numeric(work["element_count"], errors="coerce")

            for yr_col, date_col, suffix in (
                ("first_year", "start_date", "-01-01"),
                ("last_year", "end_date", "-12-31"),
            ):
                if yr_col in work.columns and date_col not in work.columns:
                    yr_num = pd.to_numeric(work[yr_col], errors="coerce")
                    yr_str = yr_num.dropna().astype(int).astype(str) + suffix
                    parsed_dates = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns]")
                    if not yr_str.empty:
                        parsed_dates.loc[yr_str.index] = pd.to_datetime(yr_str, errors="coerce")
                    work[date_col] = parsed_dates
            prepared_stations = work

        writer = MetadataCatalogWriter(root_dir=self.output_dir)
        return writer.write_catalogs(
            source_key="ghcn",
            stations_df=prepared_stations,
            parameters_df=DEFAULT_GHCN_PARAMETERS,
            network=f"ghcn_{self.resolution.lower()}",
            merge=True,
            output_dir=meta_dir,
        )


__all__ = [
    "AFRICAN_REGIONS",
    "CONTINENT_REGIONS",
    "DEFAULT_GHCN_PARAMETERS",
    "DEFAULT_KENYA_BOUNDS",
    "GHCNDaily",
    "GHCNDailyLexicon",
    "GHCNExtractor",
    "GHCNHourly",
    "GHCNHourlyLexicon",
    "GLOBAL_REGIONS",
    "clean_daily_dataframe",
    "clean_hourly_dataframe",
    "resolve_daily_variable",
    "resolve_hourly_variable",
    "to_wide",
]
