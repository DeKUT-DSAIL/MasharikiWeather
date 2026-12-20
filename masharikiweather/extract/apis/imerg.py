"""
NASA IMERG GPM Satellite Precipitation Extraction Engine.

Downloads and processes NASA Global Precipitation Measurement (GPM) Integrated
Multi-satellitE Retrievals for GPM (IMERG) half-hourly and daily products.
Features automated, non-interactive Earthdata authentication, spatial granule
subsetting, CF-compliant time and WGS 84 coordinate normalization, physical
unit harmonization, and atomic local Zarr group compilation.
"""

from __future__ import annotations

import calendar
import gc
import inspect
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import xarray as xr

from .base import (
    AFRICA_BBOX,
    BaseGriddedExtractor,
    SpatialBoundingBox,
    VariableNotAvailableError,
    enforce_wgs84_crs,
    parse_date_bounds,
    parse_utc_naive,
)
from .credentials import CredentialsError, CredentialsManager
from .registry import SourceRegistry, SourceSpec, register_source
from . import resilience as _resilience_mod
from .resilience import (
    DEFAULT_EARTHACCESS_TIMEOUT,
    ExtractionEstimate,
    _open_zarr_v3_first,
    append_to_zarr,
    atomic_write_zarr,
    clamp_max_workers,
    compute_missing_zarr_windows,
    earthaccess_timeout_scope,
    get_available_memory_mb,
    inspect_zarr_coverage,
    retry_with_backoff,
)
from .storage import PathResolver
from .units import DEFAULT_SENTINEL_VALUES, convert_dataset_units

try:
    from .resilience import get_process_rss_mb as _resilience_get_process_rss_mb
except ImportError:
    _resilience_get_process_rss_mb = None


def get_process_rss_mb() -> Optional[float]:
    """Return current process RSS in megabytes via ``resilience.get_process_rss_mb``."""
    fn = getattr(_resilience_mod, "get_process_rss_mb", _resilience_get_process_rss_mb)
    if callable(fn):
        try:
            return fn()
        except Exception:
            return None
    return None

logger = logging.getLogger("MasharikiWeather.IMERG")

IMERG_EPOCH = datetime(1980, 1, 6)
SKIP_VARS: Set[str] = {
    "nv",
    "lonv",
    "latv",
    "time_bnds",
    "lon_bnds",
    "lat_bnds",
    "lat",
    "lon",
    "time",
    "spatial_ref",
}
DEFAULT_ZARR_CHUNKS: Dict[str, int] = {"time": 48, "lat": 100, "lon": 100}
WEEKLY_ZARR_CHUNKS: Dict[str, int] = {"time": 336, "lat": 100, "lon": 100}
DEFAULT_DOWNLOAD_MAX_THREADS: int = 8
DEFAULT_MAX_CONCURRENT_YEARS: int = 4
IMERG_MAX_MONTHLY_COMPILE_STEPS: int = 1488
IMERG_MAX_MONTHLY_DAILY_STEPS: int = 31
IMERG_COMPILE_RAM_FRACTION: float = 0.25
IMERG_COMPILE_FALLBACK_RAM_MB: float = 512.0
IMERG_COMPILE_OVERHEAD_FACTOR: float = 3.0
IMERG_DEFAULT_UNSPECIFIED_VAR_COUNT: int = 6
IMERG_RESUME_BBOX_TOLERANCE_DEG: float = 0.04
DEFAULT_EARTHACCESS_TIMEOUT_SECONDS: float = DEFAULT_EARTHACCESS_TIMEOUT

# NASA GPM IMERG Operational Transition (V07 to V08):
# The IMERG V07 Final Run (GPM_3IMERGHH) operational data processing terminated
# around October 2025. For dates beginning November 1, 2025 onwards, precipitation
# data is drawn directly from the IMERG Late Run stream (GPM_3IMERGHHL).
IMERG_TRANSITION_DATE = datetime(2025, 10, 1)
IMERG_FINAL_RUN_NAME = "GPM_3IMERGHH"
IMERG_LATE_RUN_NAME = "GPM_3IMERGHHL"

# Canonical Descriptive Variable Harmonization Registry for IMERG
IMERG_RAW_TO_CANONICAL: Dict[str, str] = {
    "precipitation": "total_precipitation",
    "precipitationCal": "total_precipitation",
    "precipitationUncal": "uncalibrated_precipitation",
    "randomError": "precipitation_error",
    "precipitationQualityIndex": "precipitation_error",
    "HQprecipitation": "high_quality_precipitation",
    "probabilityLiquidPrecipitation": "probability_liquid_precipitation",
}

IMERG_CANONICAL_TO_RAW: Dict[str, str] = {
    "total_precipitation": "precipitationCal",
    "precipitation_rate": "precipitationCal",
    "uncalibrated_precipitation": "precipitationUncal",
    "precipitation_error": "randomError",
    "high_quality_precipitation": "HQprecipitation",
    "probability_liquid_precipitation": "probabilityLiquidPrecipitation",
}

IMERG_VARIABLE_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "precipitation": ("precipitation", "precipitationCal"),
    "precipitationcal": ("precipitationCal", "precipitation"),
    "total_precipitation": ("precipitation", "precipitationCal"),
    "tp": ("precipitation", "precipitationCal"),
    "precip": ("precipitation", "precipitationCal"),
    "prcp": ("precipitation", "precipitationCal"),
    "pr": ("precipitation", "precipitationCal"),
    "rain": ("precipitation", "precipitationCal"),
    "rainfall": ("precipitation", "precipitationCal"),
    "precipitation_rate": ("precipitation", "precipitationCal"),
    "rain_rate": ("precipitation", "precipitationCal"),
    "rainfall_rate": ("precipitation", "precipitationCal"),
    "precip_rate": ("precipitation", "precipitationCal"),
    "precipitation_intensity": ("precipitation", "precipitationCal"),
    "imerg_rate": ("precipitation", "precipitationCal"),
    "precipitationuncal": ("precipitationUncal",),
    "uncalibrated_precipitation": ("precipitationUncal",),
    "hqprecipitation": ("HQprecipitation",),
    "high_quality_precipitation": ("HQprecipitation",),
    "randomerror": ("randomError",),
    "precipitationqualityindex": ("precipitationQualityIndex", "randomError"),
    "precipitation_error": ("randomError", "precipitationQualityIndex"),
    "probabilityliquidprecipitation": ("probabilityLiquidPrecipitation",),
    "probability_liquid_precipitation": ("probabilityLiquidPrecipitation",),
}

_PRECIPITATION_RATE_KEYS: Set[str] = {
    "precipitation_rate",
    "rain_rate",
    "rainfall_rate",
    "precip_rate",
    "precipitation_intensity",
    "imerg_rate",
}

_DEFAULT_RATE_RAW_KEYS: Set[str] = {
    "precipitation",
    "precipitationCal",
    "precipitationUncal",
    "HQprecipitation",
    "randomError",
    "total_precipitation",
    "precipitation_rate",
    "uncalibrated_precipitation",
    "high_quality_precipitation",
    "precipitation_error",
}

_CF_TIME_UNITS_RE = re.compile(
    r"^\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|d)\s+since\s+(.+?)\s*$",
    re.IGNORECASE,
)
_GRANULE_IMERG_TS_RE = re.compile(r"(\d{8})-S(\d{6})(?:-E\d{6})?")
_GRANULE_ISO_TS_RE = re.compile(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})[T_\-](\d{2})[:]?(\d{2})[:]?(\d{2})")
_STANDARD_CALENDARS: Set[str] = {"", "standard", "gregorian", "proleptic_gregorian", "utc"}


def _build_imerg_supported_variables() -> Set[str]:
    """Build complete IMERG supported variable and alias set from SourceRegistry."""
    spec = SourceRegistry.get("imerg")
    supported: Set[str] = set()
    for key, var_spec in spec.variables.items():
        for token in (key, var_spec.canonical_name, *var_spec.aliases):
            cleaned = str(token).strip()
            if cleaned:
                supported.add(cleaned)
                supported.add(cleaned.lower())
    for extra_key, candidates in IMERG_VARIABLE_CANDIDATES.items():
        supported.add(extra_key)
        for cand in candidates:
            supported.add(cand)
            supported.add(cand.lower())
    return supported


def _normalize_var_key(name: str) -> str:
    """Normalize variable identifier for case- and separator-insensitive lookup."""
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def canonicalize_imerg_variable(var: str) -> str:
    """Map raw IMERG variable name to canonical descriptive name."""
    return IMERG_RAW_TO_CANONICAL.get(var, var)


def imerg_canonical_to_raw(var: str) -> str:
    """Map canonical descriptive name to raw IMERG HDF5 variable name."""
    return IMERG_CANONICAL_TO_RAW.get(var, var)


def resolve_imerg_variables(
    variables: Sequence[str],
    available_vars: Iterable[str],
    *,
    strict: bool = False,
) -> List[str]:
    """
    Resolve requested IMERG variable names or aliases against available HDF5 or Zarr keys.

    Supports both IMERG V07 (``precipitation``) and V06 (``precipitationCal``) names,
    canonical names (``total_precipitation``, ``precipitation_rate``), and common
    shorthand aliases (``tp``, ``precip``, ``imerg_rate``).

    Mathematical docstring:
    Input variables: Sequence of V_req requested variable identifiers.
    Input available_vars: Iterable of V_avail variable names present in the store.
    Output: List of V_resolved <= V_req matched store variable keys in request order.
    """
    avail_list = [str(v) for v in available_vars if str(v) != "spatial_ref"]
    avail_set = set(avail_list)
    avail_lower = {v.lower(): v for v in avail_list}
    resolved: List[str] = []
    missing: List[str] = []

    for req in variables:
        req_str = str(req).strip()
        req_key = _normalize_var_key(req_str)
        candidates: List[str] = []
        if req_str in avail_set:
            candidates.append(req_str)
        for cand in IMERG_VARIABLE_CANDIDATES.get(req_key, ()):
            if cand not in candidates:
                candidates.append(cand)
        mapped = imerg_canonical_to_raw(req_str)
        if mapped not in candidates:
            candidates.append(mapped)
        canon = canonicalize_imerg_variable(req_str)
        if canon not in candidates:
            candidates.append(canon)
        if req_key in _PRECIPITATION_RATE_KEYS and "precipitation_rate" not in candidates:
            candidates.append("precipitation_rate")

        matched = next((c for c in candidates if c in avail_set), None)
        if matched is None:
            matched = avail_lower.get(req_key)
        if matched is None:
            for cand in candidates:
                matched = avail_lower.get(cand.lower())
                if matched is not None:
                    break

        if matched is not None:
            if matched not in resolved:
                resolved.append(matched)
        else:
            missing.append(req_str)
            logger.warning("Requested IMERG variable '%s' not found in granule/store.", req_str)

    if strict and missing:
        raise VariableNotAvailableError(
            f"Requested IMERG variable(s) {missing} could not be resolved against available variables {avail_list}."
        )

    return resolved


def _resolve_imerg_variable_requests(
    variables: Optional[Sequence[str]],
    available_vars: Iterable[str],
    *,
    harmonize: bool,
) -> List[Tuple[str, str, bool]]:
    """
    Resolve requested variables to ``(raw_hdf5_key, output_name, retain_rate)`` tuples.

    Preserves distinct ``precipitation_rate`` (``mm h-1``) alongside depth-accumulated
    ``total_precipitation`` (``mm``) when both or either are requested under harmonization.
    """
    avail_list = [str(v) for v in available_vars if str(v) not in SKIP_VARS]
    if variables is None:
        plans: List[Tuple[str, str, bool]] = []
        for raw_key in avail_list:
            out_name = canonicalize_imerg_variable(raw_key) if harmonize else raw_key
            plans.append((raw_key, out_name, False))
        return plans

    raw_matched = resolve_imerg_variables(variables, avail_list, strict=True)
    plans = []
    seen_outputs: Set[str] = set()
    for req, raw_key in zip(variables, raw_matched) if len(raw_matched) == len(variables) else [
        (req, resolve_imerg_variables([req], avail_list, strict=True)[0]) for req in variables
    ]:
        req_key = _normalize_var_key(str(req))
        is_rate_request = req_key in _PRECIPITATION_RATE_KEYS
        if harmonize:
            out_name = "precipitation_rate" if is_rate_request else canonicalize_imerg_variable(raw_key)
        else:
            out_name = "precipitation_rate" if is_rate_request and str(req).strip() == "precipitation_rate" else raw_key
        if out_name not in seen_outputs:
            seen_outputs.add(out_name)
            plans.append((raw_key, out_name, is_rate_request))
    return plans


def harmonize_imerg_dataset(
    ds: xr.Dataset,
    to_canonical: bool = True,
    *,
    step_seconds: float = 1800.0,
) -> xr.Dataset:
    """
    Harmonize IMERG dataset variables between raw and canonical names and units.

    When ``to_canonical=True``, renames raw HDF5 variable keys to canonical names
    and converts precipitation rate variables mapped to ``total_precipitation`` from
    ``mm h-1`` into accumulated depth ``mm`` over ``step_seconds`` (default 1800 s,
    i.e. half-hourly factor 0.5) via :func:`units.convert_dataset_units`, while
    retaining ``precipitation_rate`` in ``mm h-1``.

    Mathematical docstring:
    Input ds: Gridded Dataset of shape (T_time, Lat, Lon) in raw units (typically mm h-1).
    Output ds: Gridded Dataset of shape (T_time, Lat, Lon) with:
      total_precipitation [mm] = (step_seconds / 3600) * rate [mm h-1]
      precipitation_rate [mm h-1] = rate [mm h-1]
    """
    if not to_canonical:
        rename_map = {k: v for k, v in IMERG_CANONICAL_TO_RAW.items() if k in ds.data_vars and k != v}
        return ds.rename(rename_map) if rename_map else ds

    rename_map = {k: v for k, v in IMERG_RAW_TO_CANONICAL.items() if k in ds.data_vars and k != v}
    renamed = ds.rename(rename_map) if rename_map else ds

    unit_map: Dict[str, str] = {}
    for var_name in renamed.data_vars:
        var_str = str(var_name)
        if var_str == "spatial_ref":
            continue
        existing_unit = str(renamed[var_str].attrs.get("units", "") or "").strip()
        if not existing_unit:
            if var_str in _DEFAULT_RATE_RAW_KEYS:
                unit_map[var_str] = "mm h-1"
            elif var_str == "probability_liquid_precipitation":
                unit_map[var_str] = "%"

    return convert_dataset_units(
        renamed,
        unit_map=unit_map if unit_map else None,
        step_seconds=step_seconds,
    )


_HDF5_INTERNAL_ATTRS = frozenset(
    {
        "DIMENSION_LIST",
        "REFERENCE_LIST",
        "DIMENSION_LABELS",
        "CLASS",
        "NAME",
        "_Netcdf4Dimid",
        "_Netcdf4Coordinates",
        "_FillValue",
        "missing_value",
    }
)


def _decode_hdf5_attr(val: Any) -> Any:
    """Decode HDF5 attribute scalars/bytes/arrays into JSON-safe Python primitives."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if type(val).__name__ in ("Reference", "RegionReference"):
        return None
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, np.ndarray):
        if val.size == 1:
            return _decode_hdf5_attr(val.reshape(-1)[0])
        if val.dtype.kind in ("S", "O"):
            decoded = [_decode_hdf5_attr(item) for item in val.tolist()]
            return None if all(item is None for item in decoded) else [item for item in decoded if item is not None]
        return val.tolist()
    if isinstance(val, (list, tuple)):
        decoded = [_decode_hdf5_attr(item) for item in val]
        return None if all(item is None for item in decoded) else [item for item in decoded if item is not None]
    if isinstance(val, np.generic):
        return val.item()
    return None


def _sanitize_hdf5_attrs(raw_attrs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter out HDF5 internal metadata, duplicate Units tags, and non-JSON values."""
    clean: Dict[str, Any] = {}
    has_lower_units = "units" in raw_attrs and raw_attrs["units"] not in (None, "")
    for ak, av in raw_attrs.items():
        if ak in _HDF5_INTERNAL_ATTRS or av is None:
            continue
        if ak == "Units" and has_lower_units:
            continue
        try:
            json.dumps(av, allow_nan=True)
        except (TypeError, ValueError):
            continue
        clean[ak] = av
    return clean


def _parse_hdf5_time(time_ds: Any) -> pd.Timestamp:
    """
    Parse IMERG HDF5 ``Grid/time`` using CF ``units`` and ``calendar`` attributes.

    Handles both IMERG V06 (``seconds since 1970-01-01 ...``) and IMERG V07
    (``seconds since 1980-01-06 ...``) epochs, falling back to ``1980-01-06``
    only when ``units`` metadata is absent.

    Mathematical docstring:
    Input time_ds: Scalar HDF5 time dataset with numeric value t_raw and optional
                   CF attributes (units, calendar).
    Output: Timezone-naive UTC pd.Timestamp.
    """
    raw_arr = np.asarray(time_ds[:])
    if raw_arr.size == 0:
        raise ValueError("IMERG Grid/time dataset is empty.")
    raw_val = float(raw_arr.reshape(-1)[0])

    units_raw = _decode_hdf5_attr(time_ds.attrs.get("units")) if hasattr(time_ds, "attrs") else None
    cal_raw = _decode_hdf5_attr(time_ds.attrs.get("calendar")) if hasattr(time_ds, "attrs") else None
    cal_str = str(cal_raw).strip().lower() if cal_raw is not None else ""

    if units_raw is not None and str(units_raw).strip():
        units_str = str(units_raw).strip()
        if cal_str and cal_str not in _STANDARD_CALENDARS:
            try:
                decoded = xr.coding.times.decode_cf_datetime(
                    np.array([raw_val], dtype=np.float64),
                    units=units_str,
                    calendar=str(cal_raw).strip(),
                )
                dt_obj = decoded[0]
                if hasattr(dt_obj, "year"):
                    return pd.Timestamp(
                        year=int(dt_obj.year),
                        month=int(dt_obj.month),
                        day=int(dt_obj.day),
                        hour=int(getattr(dt_obj, "hour", 0)),
                        minute=int(getattr(dt_obj, "minute", 0)),
                        second=int(getattr(dt_obj, "second", 0)),
                        microsecond=int(getattr(dt_obj, "microsecond", 0)),
                    )
                return parse_utc_naive(dt_obj)
            except Exception:
                pass

        match = _CF_TIME_UNITS_RE.match(units_str)
        if match:
            unit_tok = match.group(1).lower()
            origin_str = match.group(2).strip()
            if origin_str.upper().endswith(" UTC"):
                origin_str = origin_str[:-4].strip() + "Z"
            origin_ts = parse_utc_naive(origin_str)

            if unit_tok.startswith("s"):
                delta = pd.Timedelta(seconds=raw_val)
            elif unit_tok.startswith("m"):
                delta = pd.Timedelta(minutes=raw_val)
            elif unit_tok.startswith("h"):
                delta = pd.Timedelta(hours=raw_val)
            else:
                delta = pd.Timedelta(days=raw_val)
            return origin_ts + delta

        # Fallback to xarray CF decoder for unusual unit strings
        try:
            decoded = xr.coding.times.decode_cf_datetime(
                np.array([raw_val], dtype=np.float64),
                units=units_str,
                calendar=str(cal_raw).strip() if cal_raw else "standard",
            )
            return parse_utc_naive(decoded[0])
        except Exception:
            pass

    return pd.Timestamp(IMERG_EPOCH) + pd.Timedelta(seconds=raw_val)


def _read_hdf5_timestamp(path: Union[str, Path]) -> Optional[pd.Timestamp]:
    """Read only the scalar timestamp from an IMERG HDF5 granule header."""
    try:
        import h5py
    except ImportError:
        return None
    try:
        with h5py.File(str(path), "r") as f:
            if "Grid" in f and "time" in f["Grid"]:
                return _parse_hdf5_time(f["Grid"]["time"])
    except Exception:
        return None
    return None


def _parse_imerg_granule_timestamp(
    path: Union[str, Path],
    *,
    fallback_to_header: bool = True,
) -> Optional[pd.Timestamp]:
    """
    Extract UTC-naive granule start timestamp from an IMERG HDF5 filename or header.

    Recognizes standard NASA GPM IMERG filenames (``...YYYYMMDD-SHHMMSS-EHHMMSS...``),
    ISO-like timestamps in filenames, and falls back to reading ``Grid/time`` metadata
    from the HDF5 header when filename parsing is inconclusive.
    """
    name = Path(path).name
    m_imerg = _GRANULE_IMERG_TS_RE.search(name)
    if m_imerg:
        date_part, time_part = m_imerg.group(1), m_imerg.group(2)
        try:
            return pd.Timestamp(datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S"))
        except ValueError:
            pass

    m_iso = _GRANULE_ISO_TS_RE.search(name)
    if m_iso:
        try:
            y, mo, d, h, mi, s = (int(g) for g in m_iso.groups())
            return pd.Timestamp(datetime(y, mo, d, h, mi, s))
        except ValueError:
            pass

    if fallback_to_header and Path(path).is_file():
        return _read_hdf5_timestamp(path)
    return None


def _filter_granules_by_time(
    paths: Iterable[Union[str, Path]],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    after_exclusive: Optional[pd.Timestamp] = None,
) -> List[str]:
    """
    Pre-filter IMERG HDF5 granule paths to ``[start_ts, end_ts]`` using parsed timestamps.
    """
    kept: List[str] = []
    for p in paths:
        p_str = str(p)
        ts = _parse_imerg_granule_timestamp(p_str, fallback_to_header=True)
        if ts is None:
            continue
        if ts < start_ts or ts > end_ts:
            continue
        if after_exclusive is not None and ts <= after_exclusive:
            continue
        kept.append(p_str)
    return kept


def _collect_fill_values(attrs: Dict[str, Any]) -> List[float]:
    """Extract numeric fill/missing sentinel values from HDF5 variable attributes."""
    fill_vals: List[float] = [-9999.9, -9999.0]
    for sentinel in DEFAULT_SENTINEL_VALUES:
        f_val = float(sentinel)
        if f_val not in fill_vals:
            fill_vals.append(f_val)

    for key in ("_FillValue", "missing_value", "CodeMissingValue"):
        raw = attrs.get(key)
        if raw is None:
            continue
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        for item in items:
            try:
                num = float(item)
                if np.isfinite(num) and num not in fill_vals:
                    fill_vals.append(num)
            except (TypeError, ValueError):
                continue
    return fill_vals


def _contiguous_index_runs(indices: np.ndarray) -> List[Tuple[int, int]]:
    """Group sorted 1D integer indices into contiguous ``(start, stop)`` half-open slices."""
    if indices.size == 0:
        return []
    sorted_idx = np.sort(indices)
    runs: List[Tuple[int, int]] = []
    run_start = int(sorted_idx[0])
    prev = run_start
    for val in sorted_idx[1:]:
        ival = int(val)
        if ival == prev + 1:
            prev = ival
        else:
            runs.append((run_start, prev + 1))
            run_start = ival
            prev = ival
    runs.append((run_start, prev + 1))
    return runs


def _slice_hdf5_variable_runs(
    h5_ds: Any,
    n_lat: int,
    n_lon: int,
    lat_runs: List[Tuple[int, int]],
    lon_runs: List[Tuple[int, int]],
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Slice 2D/3D HDF5 Grid variable across contiguous lat/lon index runs."""
    arr_shape = h5_ds.shape
    if len(arr_shape) == 3 and arr_shape[1] == n_lon and arr_shape[2] == n_lat:
        lon_blocks = []
        for lon_s, lon_e in lon_runs:
            lat_blocks = [h5_ds[:, lon_s:lon_e, lat_s:lat_e] for lat_s, lat_e in lat_runs]
            lon_blocks.append(lat_blocks[0] if len(lat_blocks) == 1 else np.concatenate(lat_blocks, axis=2))
        arr = lon_blocks[0] if len(lon_blocks) == 1 else np.concatenate(lon_blocks, axis=1)
        return np.transpose(arr, (0, 2, 1)), ("time", "lat", "lon")

    if len(arr_shape) == 3 and arr_shape[1] == n_lat and arr_shape[2] == n_lon:
        lat_blocks = []
        for lat_s, lat_e in lat_runs:
            lon_blocks = [h5_ds[:, lat_s:lat_e, lon_s:lon_e] for lon_s, lon_e in lon_runs]
            lat_blocks.append(lon_blocks[0] if len(lon_blocks) == 1 else np.concatenate(lon_blocks, axis=2))
        arr = lat_blocks[0] if len(lat_blocks) == 1 else np.concatenate(lat_blocks, axis=1)
        return arr, ("time", "lat", "lon")

    if len(arr_shape) == 2 and arr_shape[0] == n_lon and arr_shape[1] == n_lat:
        lon_blocks = []
        for lon_s, lon_e in lon_runs:
            lat_blocks = [h5_ds[lon_s:lon_e, lat_s:lat_e] for lat_s, lat_e in lat_runs]
            lon_blocks.append(lat_blocks[0] if len(lat_blocks) == 1 else np.concatenate(lat_blocks, axis=1))
        arr = lon_blocks[0] if len(lon_blocks) == 1 else np.concatenate(lon_blocks, axis=0)
        return np.transpose(arr, (1, 0)), ("lat", "lon")

    if len(arr_shape) == 2 and arr_shape[0] == n_lat and arr_shape[1] == n_lon:
        lat_blocks = []
        for lat_s, lat_e in lat_runs:
            lon_blocks = [h5_ds[lat_s:lat_e, lon_s:lon_e] for lon_s, lon_e in lon_runs]
            lat_blocks.append(lon_blocks[0] if len(lon_blocks) == 1 else np.concatenate(lon_blocks, axis=1))
        arr = lat_blocks[0] if len(lat_blocks) == 1 else np.concatenate(lat_blocks, axis=0)
        return arr, ("lat", "lon")

    arr = h5_ds[:]
    lat_sub_len = sum(e - s for s, e in lat_runs)
    lon_sub_len = sum(e - s for s, e in lon_runs)
    dims_list: List[str] = []
    for i, s in enumerate(arr.shape):
        if s == lat_sub_len:
            dims_list.append("lat")
        elif s == lon_sub_len:
            dims_list.append("lon")
        elif s == 1:
            dims_list.append("time")
        else:
            dims_list.append(f"dim_{i}")
    return arr, tuple(dims_list)


def _align_chunks_to_dataset(chunks: Dict[str, int], ds: xr.Dataset) -> Dict[str, int]:
    """Map spatial chunk keys ('lat'/'lon' or 'latitude'/'longitude') to dataset dims."""
    aligned: Dict[str, int] = {}
    for k, v in chunks.items():
        if k in ds.dims:
            aligned[k] = int(v)
        elif k == "lat" and "latitude" in ds.dims:
            aligned["latitude"] = int(v)
        elif k == "lon" and "longitude" in ds.dims:
            aligned["longitude"] = int(v)
        elif k == "latitude" and "lat" in ds.dims:
            aligned["lat"] = int(v)
        elif k == "longitude" and "lon" in ds.dims:
            aligned["lon"] = int(v)
    return aligned


def allocate_imerg_year_budget(
    num_years: int,
    concurrent_years: int,
    max_workers: int,
    *,
    avail_mb: Optional[float] = None,
    max_total_download_threads: int = DEFAULT_DOWNLOAD_MAX_THREADS,
    max_concurrent_years: int = DEFAULT_MAX_CONCURRENT_YEARS,
) -> Tuple[int, int, Optional[float]]:
    """
    Partition IMERG download threads and compilation memory across concurrent years.

    Mathematical docstring:
    Given ``N_years`` distinct years, requested concurrency ``C_req``, and worker
    budget ``W_req``:
      C_eff = min(N_years, max(1, C_req), max_concurrent_years)
      W_total = min(max(1, W_req), max_total_download_threads)
      W_year = max(1, W_total // C_eff)
      M_year = avail_mb / C_eff  (when avail_mb > 0, else None)
    Returns ``(C_eff, W_year, M_year)`` satisfying
    ``C_eff * W_year <= max_total_download_threads`` whenever ``C_eff <= max_total_download_threads``.
    """
    eff_concurrent_years = max(
        1,
        min(
            max(1, int(num_years)),
            max(1, int(concurrent_years)),
            max(1, int(max_concurrent_years)),
        ),
    )
    total_dl_budget = max(
        1,
        min(max(1, int(max_workers)), max(1, int(max_total_download_threads))),
    )
    per_year_workers = max(1, total_dl_budget // eff_concurrent_years)
    per_year_avail_mb = (
        float(avail_mb) / eff_concurrent_years
        if (avail_mb is not None and avail_mb > 0.0)
        else None
    )
    return eff_concurrent_years, per_year_workers, per_year_avail_mb


def compute_imerg_compile_batch_size(
    bbox: SpatialBoundingBox,
    time_chunk: int,
    *,
    n_vars: int = 1,
    avail_mb: Optional[float] = None,
    max_steps: int = IMERG_MAX_MONTHLY_COMPILE_STEPS,
    ram_fraction: float = IMERG_COMPILE_RAM_FRACTION,
    overhead_factor: float = IMERG_COMPILE_OVERHEAD_FACTOR,
    grid_resolution_deg: float = 0.1,
    bytes_per_element: int = 4,
    ram_budget_divisor: int = 1,
) -> int:
    """
    Compute a memory-budgeted Zarr compilation batch size aligned to ``time_chunk``.

    Mathematical docstring:
    Given bounding box ``[lat_min, lat_max] x [lon_min, lon_max]`` at grid spacing
    ``d_deg`` (default 0.1 deg), ``N_vars`` variables, element size ``B_elem`` bytes,
    concatenation overhead factor ``k_overhead``, and concurrency divisor ``D >= 1``:
      N_lat = ceil((lat_max - lat_min) / d_deg) + 1
      N_lon = ceil((lon_max - lon_min) / d_deg) + 1
      M_step = (N_lat * N_lon * N_vars * B_elem * k_overhead) / 2^20  [MiB / step]
      M_budget = max(64.0, (avail_mb * ram_fraction) / D)  (or fallback MiB / D if unknown)
    Returns ``T_batch >= 1`` snapped down to a multiple of ``time_chunk`` and
    capped at the largest multiple of ``time_chunk`` <= ``max(time_chunk, max_steps)``.
    If ``floor(M_budget / M_step) < time_chunk``, returns ``max(1, floor(M_budget / M_step))``
    to bound peak concatenation RAM on memory-constrained hosts.
    """
    tc = max(1, int(time_chunk))
    nv = max(1, int(n_vars))
    cap = max(tc, int(max_steps))
    divisor = max(1, int(ram_budget_divisor))
    n_lat = max(1, int(math.ceil(max(0.0, bbox.lat_max - bbox.lat_min) / grid_resolution_deg)) + 1)
    n_lon = max(1, int(math.ceil(max(0.0, bbox.lon_max - bbox.lon_min) / grid_resolution_deg)) + 1)
    step_mb = (n_lat * n_lon * nv * bytes_per_element * overhead_factor) / (1024.0 * 1024.0)
    if avail_mb is None or avail_mb <= 0.0:
        budget_mb = max(64.0, IMERG_COMPILE_FALLBACK_RAM_MB / divisor)
    else:
        budget_mb = max(64.0, (float(avail_mb) * ram_fraction) / divisor)
    raw_steps = int(budget_mb / max(step_mb, 1e-6))
    if raw_steps < tc:
        return max(1, raw_steps)
    max_aligned = max(tc, (cap // tc) * tc)
    return min(max_aligned, (raw_steps // tc) * tc)


def _estimate_hdf5_var_count(
    path: Union[str, Path],
    default: int = IMERG_DEFAULT_UNSPECIFIED_VAR_COUNT,
) -> int:
    """Estimate number of non-coordinate variables inside an IMERG HDF5 Grid group."""
    try:
        import h5py
    except ImportError:
        return default
    try:
        with h5py.File(str(path), "r") as f:
            if "Grid" in f:
                count = len([k for k in f["Grid"].keys() if k not in SKIP_VARS])
                return max(1, count)
    except Exception:
        return default
    return default


def _list_hdf5_files(directory: Path) -> List[Path]:
    """List HDF5 granule files in ``directory`` matching .HDF5/.H5 case-insensitively."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in (".hdf5", ".h5")
    )


# Alias to the thread-safe, refcounted timeout scope in resilience.py
_earthaccess_timeout_scope = earthaccess_timeout_scope


def _extract_granule_filename(granule: Any) -> Optional[str]:
    """Extract expected HDF5 filename from an ``earthaccess`` DataGranule, dict, URL, or path."""
    data_links_fn = getattr(granule, "data_links", None)
    if callable(data_links_fn):
        try:
            links = data_links_fn()
        except Exception:
            links = ()
        for url in links or ():
            if isinstance(url, str) and url.strip():
                parsed_path = urlparse(url.strip()).path
                fname = Path(parsed_path).name
                if fname and "." in fname:
                    return fname

    if isinstance(granule, dict):
        umm = granule.get("umm") if isinstance(granule.get("umm"), dict) else {}
        meta = granule.get("meta") if isinstance(granule.get("meta"), dict) else {}
        for candidate in (
            granule.get("filename"),
            umm.get("GranuleUR"),
            meta.get("native-id"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                name = Path(candidate.strip()).name
                if name.lower().endswith((".hdf5", ".h5")):
                    return name

    if isinstance(granule, (str, Path)):
        raw_s = str(granule).strip()
        if raw_s:
            path_part = urlparse(raw_s).path if "://" in raw_s else raw_s.split("?", 1)[0]
            name = Path(path_part).name
            if name and (name.lower().endswith((".hdf5", ".h5")) or ("/" in raw_s and "." in name)):
                return name

    return None


def _granule_identifier(granule: Any, index: int) -> str:
    """Return a stable human-readable identifier for a granule object."""
    fname = _extract_granule_filename(granule)
    if fname is not None:
        return fname
    if isinstance(granule, dict):
        meta = granule.get("meta") if isinstance(granule.get("meta"), dict) else {}
        umm = granule.get("umm") if isinstance(granule.get("umm"), dict) else {}
        for candidate in (meta.get("native-id"), umm.get("GranuleUR")):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    raw_str = str(granule).strip() if granule is not None else ""
    if raw_str:
        return raw_str
    return f"granule_{index}"


def _validate_single_granule(raw_item: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate a single downloaded IMERG HDF5 granule for existence, non-zero size,
    and HDF5 header readability. Unlinks corrupt or empty files on failure.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required to validate downloaded IMERG HDF5 granules. Install via 'pip install h5py'."
        ) from exc

    if raw_item is None or not str(raw_item).strip():
        return None, "Empty downloaded IMERG granule path."

    p = Path(raw_item)
    if not p.is_file():
        return None, f"Downloaded IMERG granule path does not exist: {p}"
    if p.stat().st_size <= 0:
        p.unlink(missing_ok=True)
        return None, f"Downloaded IMERG granule is empty (0 bytes): {p}"
    if not h5py.is_hdf5(str(p)):
        p.unlink(missing_ok=True)
        return None, f"Downloaded IMERG file failed HDF5 header check (corrupt/HTML payload): {p}"
    try:
        with h5py.File(str(p), "r") as h5f:
            if "Grid" not in h5f or "time" not in h5f["Grid"]:
                raise KeyError("Missing required 'Grid/time' dataset in IMERG HDF5 granule.")
            _ = h5f["Grid"]["time"][:]
    except Exception as exc:
        p.unlink(missing_ok=True)
        return None, f"Downloaded IMERG HDF5 file is truncated or unreadable ({exc}): {p}"
    return str(p), None


def _validate_downloaded_granules_per_item(
    downloaded_batch: Sequence[Any],
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Validate each downloaded IMERG granule independently without aborting valid siblings.

    Returns ``(valid_paths, invalid_entries)`` where each invalid entry is
    ``(raw_path_str, reason)``.
    """
    valid_paths: List[str] = []
    invalid_entries: List[Tuple[str, str]] = []
    for raw_item in downloaded_batch:
        ok_path, err = _validate_single_granule(raw_item)
        if ok_path is not None:
            valid_paths.append(ok_path)
        else:
            invalid_entries.append((str(raw_item), err or "Invalid HDF5 granule."))
    return valid_paths, invalid_entries


def _validate_downloaded_granules(
    downloaded_batch: Sequence[Any],
    expected_count: int,
) -> List[str]:
    """
    Validate that every granule in a downloaded batch exists, is non-empty,
    and passes HDF5 header readability checks prior to cache persistence.
    """
    if len(downloaded_batch) != expected_count:
        raise RuntimeError(
            f"Incomplete IMERG batch download: expected {expected_count} granule(s), "
            f"received {len(downloaded_batch)}."
        )

    validated: List[str] = []
    for raw_item in downloaded_batch:
        ok_path, err = _validate_single_granule(raw_item)
        if ok_path is None:
            raise RuntimeError(err or f"Invalid IMERG granule: {raw_item}")
        validated.append(ok_path)

    return validated


def _call_earthaccess_download(
    earthaccess_mod: Any,
    granule_batch: Sequence[Any],
    month_dir: Path,
    *,
    threads: int,
) -> Sequence[Any]:
    """Invoke ``earthaccess.download`` passing ``threads`` when supported by its signature."""
    pass_threads = False
    try:
        sig = inspect.signature(earthaccess_mod.download)
        for param in sig.parameters.values():
            if param.name == "threads" or param.kind == inspect.Parameter.VAR_KEYWORD:
                pass_threads = True
                break
    except (TypeError, ValueError):
        pass_threads = False

    if pass_threads:
        return earthaccess_mod.download(list(granule_batch), str(month_dir), threads=threads)
    return earthaccess_mod.download(list(granule_batch), str(month_dir))


def _download_granules_with_retry(
    earthaccess_mod: Any,
    granules: Sequence[Any],
    month_dir: Path,
    timeout: float,
    threads: int,
    *,
    rate_limiter: Any = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
    resume: bool = True,
    overwrite: bool = False,
    on_progress: Optional[Callable[[int], None]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Download a batch of IMERG granules with per-granule HDF5 validation and targeted
    retries restricted to missing or corrupt granules.

    Mathematical docstring:
    Input granules: Sequence of N_req granule descriptors.
    Output:
      valid_paths: List of N_ok <= N_req validated local HDF5 paths.
      failed_ids: List of N_fail = N_req - N_ok identifiers that failed all retries.
    """
    valid_paths: List[str] = []
    claimed_resolved: Set[str] = set()
    pending: List[Tuple[int, Any]] = list(enumerate(granules))

    if resume and not overwrite:
        next_pending: List[Tuple[int, Any]] = []
        pre_valid_count = 0
        for idx, g in pending:
            fname = _extract_granule_filename(g)
            if fname is not None:
                cand = month_dir / fname
                if cand.exists():
                    ok_path, _err = _validate_single_granule(cand)
                    if ok_path is not None:
                        resolved = str(Path(ok_path).resolve())
                        if resolved not in claimed_resolved:
                            claimed_resolved.add(resolved)
                            valid_paths.append(ok_path)
                            pre_valid_count += 1
                            continue
            next_pending.append((idx, g))
        if pre_valid_count > 0 and on_progress is not None:
            on_progress(pre_valid_count)
        pending = next_pending

    for attempt in range(max_retries + 1):
        if not pending:
            break

        if rate_limiter is not None:
            rate_limiter.acquire()

        batch_objs = [g for _, g in pending]
        try:
            with earthaccess_timeout_scope(timeout):
                raw_dl = _call_earthaccess_download(
                    earthaccess_mod,
                    batch_objs,
                    month_dir,
                    threads=threads,
                )
        except Exception as exc:
            logger.warning(
                "IMERG download attempt %d/%d failed for %d granule(s): %s",
                attempt + 1,
                max_retries + 1,
                len(pending),
                exc,
            )
            salvaged_count = 0
            next_pending = []
            for idx, g in pending:
                fname = _extract_granule_filename(g)
                if fname is not None:
                    cand = month_dir / fname
                    if cand.exists():
                        ok_path, _err = _validate_single_granule(cand)
                        if ok_path is not None:
                            resolved = str(Path(ok_path).resolve())
                            if resolved not in claimed_resolved:
                                claimed_resolved.add(resolved)
                                valid_paths.append(ok_path)
                                salvaged_count += 1
                                continue
                next_pending.append((idx, g))
            if salvaged_count > 0 and on_progress is not None:
                on_progress(salvaged_count)
            pending = next_pending
        else:
            raw_items = list(raw_dl) if raw_dl is not None else []
            item_results: List[Tuple[Optional[str], Optional[str], bool]] = []
            new_valid_paths: List[str] = []
            for raw_item in raw_items:
                ok_path, err = _validate_single_granule(raw_item)
                if ok_path is not None:
                    resolved = str(Path(ok_path).resolve())
                    if resolved not in claimed_resolved:
                        claimed_resolved.add(resolved)
                        valid_paths.append(ok_path)
                        new_valid_paths.append(ok_path)
                        item_results.append((ok_path, None, True))
                    else:
                        item_results.append((ok_path, None, False))
                else:
                    if err:
                        logger.warning("Invalid IMERG granule in batch: %s", err)
                    item_results.append((None, err, False))

            new_valid_by_name: Dict[str, List[str]] = {}
            for vp in new_valid_paths:
                new_valid_by_name.setdefault(Path(vp).name, []).append(vp)

            consumed_resolved: Set[str] = set()
            named_pending_unmatched: List[Tuple[int, Any]] = []
            opaque_pending: List[Tuple[int, Any]] = []

            for idx, g in pending:
                fname = _extract_granule_filename(g)
                if fname is None:
                    opaque_pending.append((idx, g))
                    continue

                matched_list = new_valid_by_name.get(fname)
                if matched_list:
                    matched_p = matched_list.pop(0)
                    consumed_resolved.add(str(Path(matched_p).resolve()))
                    continue

                cand = month_dir / fname
                if cand.exists():
                    ok_path, _err = _validate_single_granule(cand)
                    if ok_path is not None:
                        resolved = str(Path(ok_path).resolve())
                        if resolved not in claimed_resolved:
                            claimed_resolved.add(resolved)
                            valid_paths.append(ok_path)
                            new_valid_paths.append(ok_path)
                            consumed_resolved.add(resolved)
                            continue

                named_pending_unmatched.append((idx, g))

            unmatched_new_valid = [
                vp for vp in new_valid_paths if str(Path(vp).resolve()) not in consumed_resolved
            ]
            opaque_unmatched: List[Tuple[int, Any]] = []
            if opaque_pending:
                if len(opaque_pending) == len(pending) and len(raw_items) == len(pending):
                    for pos, (idx, g) in enumerate(pending):
                        _ok_path, _err, is_new = item_results[pos]
                        if not is_new:
                            opaque_unmatched.append((idx, g))
                else:
                    matched_opaque_count = min(len(unmatched_new_valid), len(opaque_pending))
                    opaque_unmatched = opaque_pending[matched_opaque_count:]

            next_pending = sorted(
                named_pending_unmatched + opaque_unmatched,
                key=lambda item: item[0],
            )
            newly_completed = len(pending) - len(next_pending)
            if newly_completed > 0 and on_progress is not None:
                on_progress(newly_completed)
            pending = next_pending

        if pending and attempt < max_retries:
            delay = min(base_delay * (2 ** attempt), 60.0)
            logger.info(
                "Retrying %d failed/missing IMERG granule(s) in %.1fs (attempt %d/%d)...",
                len(pending),
                delay,
                attempt + 2,
                max_retries + 1,
            )
            time.sleep(delay)

    failed_ids = [_granule_identifier(g, idx) for idx, g in pending]
    return valid_paths, failed_ids


@dataclass
class IMERGResult:
    """
    Container capturing the status and local artifacts of an IMERG extraction.
    """

    start_date: datetime
    end_date: datetime
    bbox: SpatialBoundingBox
    dataset_name: str
    raw_dir: Path
    zarr_dir: Optional[Path] = None
    files: List[str] = field(default_factory=list)
    failed_months: List[str] = field(default_factory=list)
    failed_granules: List[str] = field(default_factory=list)
    zarr_stores: List[str] = field(default_factory=list)
    zarr_errors: List[str] = field(default_factory=list)
    harmonize: bool = False
    max_workers: int = 4
    requested_variables: Optional[List[str]] = None

    @property
    def ok(self) -> bool:
        """Return True if extraction succeeded without failed months, failed granules, or zarr compilation errors."""
        return not (self.failed_months or self.failed_granules or self.zarr_errors)

    def open(self, variables: Optional[List[str]] = None) -> xr.Dataset:
        """
        Lazily open all converted yearly Zarr stores or HDF5 granules trimmed to ``[start_date, end_date]``.

        Mathematical docstring:
        Output tensor shape: (T_time, Lat, Lon) with T_time clipped to [start_date, end_date]
        and ascending WGS 84 (lat, lon) coordinates.
        """
        eff_vars = list(variables) if variables is not None else self.requested_variables
        if self.zarr_dir and self.zarr_stores:
            return open_imerg_zarr(self.zarr_dir, self.start_date, self.end_date, eff_vars)

        s_ts = parse_utc_naive(self.start_date)
        e_ts = parse_utc_naive(self.end_date)
        all_h5 = sorted(str(f) for f in self.files if str(f).upper().endswith((".HDF5", ".H5")))
        if not all_h5:
            raise RuntimeError(
                "No IMERG granules were downloaded. Check Earthdata credentials, the requested period and "
                f"failed months: {self.failed_months}."
            )

        h5_files = _filter_granules_by_time(all_h5, s_ts, e_ts)
        if not h5_files:
            raise RuntimeError(
                f"No IMERG granules fall within requested period {s_ts}..{e_ts} "
                f"(candidates checked: {len(all_h5)})."
            )

        workers = max(1, int(self.max_workers))
        open_step_seconds = 86400.0 if "DAY" in self.dataset_name.upper() else 1800.0
        use_numpy_batch = _read_hdf5_granule is _ORIGINAL_READ_HDF5_GRANULE

        if use_numpy_batch:
            def _read_arrays_one(p: str) -> _IMERGGranuleArrays:
                return _read_hdf5_granule_arrays(
                    p,
                    bbox=self.bbox,
                    variables=eff_vars,
                    harmonize=self.harmonize,
                    step_seconds=open_step_seconds,
                )

            payloads: Optional[List[_IMERGGranuleArrays]] = None
            try:
                if workers > 1 and len(h5_files) > 1:
                    with ThreadPoolExecutor(max_workers=min(workers, len(h5_files))) as pool:
                        payloads = list(pool.map(_read_arrays_one, h5_files))
                else:
                    payloads = [_read_arrays_one(p) for p in h5_files]

                combined = _compile_imerg_batch_numpy(
                    payloads,
                    harmonize=self.harmonize,
                    yr_start=s_ts,
                    yr_end=e_ts,
                    enforce_crs=True,
                )
            finally:
                if payloads is not None:
                    del payloads
            if combined is None:
                raise RuntimeError(
                    f"No IMERG granules fall within requested period {s_ts}..{e_ts} "
                    f"(candidates checked: {len(all_h5)})."
                )
            return combined

        def _read_one(p: str) -> xr.Dataset:
            return _invoke_read_hdf5_granule(
                p,
                bbox=self.bbox,
                variables=eff_vars,
                harmonize=self.harmonize,
                step_seconds=open_step_seconds,
                enforce_crs=False,
            )

        dsets: Optional[List[xr.Dataset]] = None
        try:
            if workers > 1 and len(h5_files) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(h5_files))) as pool:
                    dsets = list(pool.map(_read_one, h5_files))
            else:
                dsets = [_read_one(p) for p in h5_files]

            combined = xr.concat(
                dsets,
                dim="time",
                data_vars="minimal",
                coords="minimal",
                compat="override",
            ).sortby("time")
        finally:
            if dsets is not None:
                for ds_one in dsets:
                    try:
                        ds_one.close()
                    except Exception:
                        pass
                del dsets
        _, uniq_idx = np.unique(combined.time.values, return_index=True)
        if len(uniq_idx) < combined.sizes["time"]:
            combined = combined.isel(time=np.sort(uniq_idx))
        combined = enforce_wgs84_crs(
            combined,
            standardize_names=False,
            wrap_lon_to_180=True,
            sort_coords=True,
        )
        return combined.sel(time=slice(s_ts, e_ts))

    # Alias for method name consistency across extractors
    open_zarr = open


def _login_earthdata_non_interactive(
    username: Optional[str] = None,
    password: Optional[str] = None,
    token: Optional[str] = None,
    env_file: Optional[Union[str, Path]] = None,
    timeout: float = DEFAULT_EARTHACCESS_TIMEOUT_SECONDS,
) -> Any:
    """
    Authenticate with NASA Earthdata using credentials discovered via BYOK CredentialsManager.
    Guarantees non-interactive operation without prompting for terminal input.
    """
    try:
        import earthaccess
    except ImportError as exc:
        raise ImportError(
            "earthaccess is required for IMERG extraction. Install via 'pip install earthaccess'."
        ) from exc

    creds = CredentialsManager.get_earthdata_credentials(
        username=username, password=password, token=token, env_file=env_file
    )
    if creds.get("username"):
        os.environ["EARTHDATA_USERNAME"] = str(creds["username"])
    if creds.get("password"):
        os.environ["EARTHDATA_PASSWORD"] = str(creds["password"])
    if creds.get("token"):
        os.environ["EARTHDATA_TOKEN"] = str(creds["token"])

    with earthaccess_timeout_scope(timeout):
        auth = earthaccess.login(strategy="environment")
        if not auth.authenticated:
            auth = earthaccess.login(strategy="netrc")
    if not auth.authenticated:
        raise CredentialsError(
            "NASA Earthdata",
            "Authentication failed via environment and netrc.",
            [
                "Verify EARTHDATA_USERNAME and EARTHDATA_PASSWORD (or EARTHDATA_TOKEN) in your environment or .env file.",
                "Ensure your account is active at https://urs.earthdata.nasa.gov/",
            ],
        )
    return auth


@dataclass(slots=True)
class _IMERGGranuleArrays:
    """
    Compact per-granule NumPy payload returned by :func:`_read_hdf5_granule_arrays`.

    Avoids constructing a per-granule ``xarray.Dataset`` or running CRS enforcement
    inside per-granule decode loops.

    Attributes
    ----------
    timestamp : pd.Timestamp
        Timezone-naive UTC granule timestamp.
    lat : np.ndarray
        1D float64 latitude coordinate array of shape ``(N_lat,)``.
    lon : np.ndarray
        1D float64 longitude coordinate array of shape ``(N_lon,)``.
    data : Dict[str, np.ndarray]
        Mapping from output variable name to masked NumPy array of shape
        ``(1, N_lat, N_lon)``, ``(N_lat, N_lon)``, or native sliced shape.
    var_dims : Dict[str, Tuple[str, ...]]
        Mapping from output variable name to dimension name tuple.
    var_attrs : Dict[str, Dict[str, Any]]
        Sanitized per-variable metadata attributes.
    unit_overrides : Dict[str, str]
        Fallback physical unit declarations for variables lacking HDF5 ``units`` metadata.
    global_attrs : Dict[str, Any]
        Optional dataset-level metadata attributes.
    step_seconds : float
        Integration cadence of the granule in seconds (e.g., 1800.0 or 86400.0).
    """

    timestamp: pd.Timestamp
    lat: np.ndarray
    lon: np.ndarray
    data: Dict[str, np.ndarray]
    var_dims: Dict[str, Tuple[str, ...]]
    var_attrs: Dict[str, Dict[str, Any]]
    unit_overrides: Dict[str, str]
    global_attrs: Dict[str, Any]
    step_seconds: float


def _read_hdf5_granule_arrays(
    path: Union[str, Path],
    bbox: Optional[SpatialBoundingBox] = None,
    variables: Optional[Sequence[str]] = None,
    harmonize: bool = False,
    *,
    step_seconds: float = 1800.0,
) -> _IMERGGranuleArrays:
    """
    Read a single IMERG HDF5 granule into compact NumPy arrays without constructing
    an ``xarray.Dataset`` or invoking :func:`enforce_wgs84_crs`.

    Mathematical docstring:
    Input: HDF5 granule path with spatial Grid arrays of shape ``(1, N_lon_full, N_lat_full)``
           or ``(1, N_lat_full, N_lon_full)``.
    Output: ``_IMERGGranuleArrays`` containing:
      - ``lat`` of shape ``(N_lat,)``, ``lon`` of shape ``(N_lon,)``
      - per-variable masked arrays of shape ``(1, N_lat, N_lon)`` or ``(N_lat, N_lon)``
        where sentinel fill values and negative values (< 0) are replaced by ``np.nan``.
      - ``timestamp`` (UTC-naive ``pd.Timestamp``) and ``step_seconds`` (float).
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required to read IMERG granules. Install via 'pip install h5py'.") from exc

    p_str = str(path)
    with h5py.File(p_str, "r") as f:
        grid = f["Grid"]
        lat = np.asarray(grid["lat"][:], dtype=np.float64)
        lon = np.asarray(grid["lon"][:], dtype=np.float64)
        dt = _parse_hdf5_time(grid["time"])

        var_plans = _resolve_imerg_variable_requests(
            variables,
            grid.keys(),
            harmonize=harmonize,
        )
        if not var_plans:
            available = sorted(k for k in grid.keys() if k not in SKIP_VARS)
            raise VariableNotAvailableError(
                f"None of the requested IMERG variables {list(variables) if variables else []} "
                f"were found in {p_str}. Available Grid variables: {available}"
            )

        lon_wrapped = np.where(lon > 180.0, lon - 360.0, lon)

        if bbox is not None:
            lat_mask = (lat >= bbox.lat_min) & (lat <= bbox.lat_max)
            lon_mask = (lon_wrapped >= bbox.lon_min) & (lon_wrapped <= bbox.lon_max)
            lat_indices = np.where(lat_mask)[0]
            lon_indices = np.where(lon_mask)[0]
            if lat_indices.size == 0 or lon_indices.size == 0:
                raise ValueError(
                    f"Bounding box {bbox} matched 0 IMERG grid cells "
                    f"(lat range [{float(np.nanmin(lat)):.2f}, {float(np.nanmax(lat)):.2f}], "
                    f"lon range [{float(np.nanmin(lon_wrapped)):.2f}, {float(np.nanmax(lon_wrapped)):.2f}])."
                )
            lat_runs = _contiguous_index_runs(lat_indices)
            lon_runs = _contiguous_index_runs(lon_indices)
            lat_sub = np.concatenate([lat[s:e] for s, e in lat_runs])
            lon_sub = np.concatenate([lon[s:e] for s, e in lon_runs])
        else:
            lat_runs = [(0, len(lat))]
            lon_runs = [(0, len(lon))]
            lat_sub, lon_sub = lat, lon

        data: Dict[str, np.ndarray] = {}
        var_dims: Dict[str, Tuple[str, ...]] = {}
        var_attrs: Dict[str, Dict[str, Any]] = {}
        unit_overrides: Dict[str, str] = {}

        for raw_key, out_var_name, _is_rate in var_plans:
            h5_ds = grid[raw_key]
            if not isinstance(h5_ds, h5py.Dataset):
                continue

            raw_attrs = {str(ak): _decode_hdf5_attr(av) for ak, av in h5_ds.attrs.items()}
            fill_vals = _collect_fill_values(raw_attrs)

            arr, dims = _slice_hdf5_variable_runs(h5_ds, len(lat), len(lon), lat_runs, lon_runs)
            if np.issubdtype(arr.dtype, np.integer):
                arr_f = arr.astype(np.float32, copy=True)
            else:
                arr_f = np.array(arr, copy=True)

            # Mask _FillValue / missing sentinels and unphysical negative precipitation rates
            mask_invalid = np.zeros(arr_f.shape, dtype=bool)
            finite_mask = np.isfinite(arr_f)
            for fv in fill_vals:
                mask_invalid[finite_mask] |= np.isclose(
                    arr_f[finite_mask], float(fv), rtol=0.0, atol=1e-3
                )
            mask_invalid[finite_mask] |= arr_f[finite_mask] < 0.0
            if np.any(mask_invalid):
                arr_f[mask_invalid] = np.nan

            clean_attrs = _sanitize_hdf5_attrs(raw_attrs)
            data[out_var_name] = arr_f
            var_dims[out_var_name] = dims
            var_attrs[out_var_name] = clean_attrs

            declared_unit = str(raw_attrs.get("units", "") or "").strip()
            if not declared_unit:
                if out_var_name in _DEFAULT_RATE_RAW_KEYS or raw_key in _DEFAULT_RATE_RAW_KEYS:
                    unit_overrides[out_var_name] = "mm h-1"
                elif out_var_name == "probability_liquid_precipitation" or raw_key == "probabilityLiquidPrecipitation":
                    unit_overrides[out_var_name] = "%"

    return _IMERGGranuleArrays(
        timestamp=dt,
        lat=lat_sub,
        lon=lon_sub,
        data=data,
        var_dims=var_dims,
        var_attrs=var_attrs,
        unit_overrides=unit_overrides,
        global_attrs={},
        step_seconds=float(step_seconds),
    )


def _normalize_lat_lon_order(
    lat: np.ndarray,
    lon: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Wrap longitudes to ``[-180, 180]`` and compute ascending sort permutations for ``(lat, lon)``.

    Returns ``(lat_sorted, lon_sorted, lat_order_or_none, lon_order_or_none)`` where
    permutation arrays are ``None`` when the coordinate is already strictly ascending.
    """
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    lon_wrapped = np.where(lon_arr > 180.0, lon_arr - 360.0, lon_arr)

    lat_order: Optional[np.ndarray] = None
    if lat_arr.size > 1 and not bool(np.all(np.diff(lat_arr) >= 0.0)):
        lat_order = np.argsort(lat_arr, kind="mergesort")
        lat_sorted = lat_arr[lat_order]
    else:
        lat_sorted = lat_arr

    lon_order: Optional[np.ndarray] = None
    if lon_wrapped.size > 1 and not bool(np.all(np.diff(lon_wrapped) >= 0.0)):
        lon_order = np.argsort(lon_wrapped, kind="mergesort")
        lon_sorted = lon_wrapped[lon_order]
    else:
        lon_sorted = lon_wrapped

    return lat_sorted, lon_sorted, lat_order, lon_order


def _compile_imerg_batch_numpy(
    granules: Sequence[_IMERGGranuleArrays],
    *,
    harmonize: bool = False,
    seen_timestamps: Optional[Set[pd.Timestamp]] = None,
    yr_start: Optional[pd.Timestamp] = None,
    yr_end: Optional[pd.Timestamp] = None,
    enforce_crs: bool = True,
) -> Optional[xr.Dataset]:
    """
    Compile a batch of decoded IMERG granule NumPy payloads into a single ``xarray.Dataset``
    using pre-allocated ``(T_batch, N_lat, N_lon)`` ``np.float32`` buffers.

    Sorts payloads chronologically by timestamp, deduplicates duplicate timestamps
    (preserving the first occurrence consistently with ``np.unique(..., return_index=True)``),
    fills pre-allocated ``float32`` buffers (leaving missing variables in a granule as
    ``np.nan``), applies physical unit conversion once per distinct ``step_seconds`` cadence
    group (``mm/h * (step_seconds / 3600.0) -> mm`` with non-negative precipitation enforcement),
    and enforces WGS 84 EPSG:4326 CRS metadata once for the compiled batch.

    Mathematical docstring:
    Input: Sequence of M decoded ``_IMERGGranuleArrays`` payloads, each with 2D spatial
           slices of shape ``(N_lat, N_lon)`` (or ``(1, N_lat, N_lon)``).
    Output: Single ``xarray.Dataset`` with tensor shape ``(T_batch, N_lat, N_lon)`` per
            time-varying variable (dtype ``float32``, ``T_batch <= M`` after bounds
            filtering and timestamp deduplication), ascending WGS 84 coordinates
            ``lat`` ``(N_lat,)`` and ``lon`` ``(N_lon,)``, or ``None`` if no valid
            granules remain.
    """
    if not granules:
        return None

    filtered_indexed: List[Tuple[pd.Timestamp, int, _IMERGGranuleArrays]] = []
    for idx, g in enumerate(granules):
        ts = parse_utc_naive(g.timestamp)
        if yr_start is not None and ts < yr_start:
            continue
        if yr_end is not None and ts > yr_end:
            continue
        if seen_timestamps is not None and ts in seen_timestamps:
            continue
        filtered_indexed.append((ts, idx, g))

    if not filtered_indexed:
        return None

    # Stable chronological sort; keep first occurrence on duplicate timestamps
    filtered_indexed.sort(key=lambda item: (item[0], item[1]))
    unique_entries: List[Tuple[pd.Timestamp, _IMERGGranuleArrays]] = []
    batch_seen: Set[pd.Timestamp] = set()
    for ts, _idx, g in filtered_indexed:
        if ts not in batch_seen:
            batch_seen.add(ts)
            unique_entries.append((ts, g))

    if not unique_entries:
        return None

    first_g = unique_entries[0][1]
    ref_lat, ref_lon, _, _ = _normalize_lat_lon_order(first_g.lat, first_g.lon)
    n_lat = int(ref_lat.shape[0])
    n_lon = int(ref_lon.shape[0])
    t_batch = len(unique_entries)

    # Collect union of variables, dims, sanitized attrs, and unit overrides
    var_order: List[str] = []
    var_dims_map: Dict[str, Tuple[str, ...]] = {}
    var_attrs_map: Dict[str, Dict[str, Any]] = {}
    unit_overrides_map: Dict[str, str] = {}
    merged_global_attrs: Dict[str, Any] = {}

    for _ts, g in unique_entries:
        if g.global_attrs:
            for gk, gv in g.global_attrs.items():
                merged_global_attrs.setdefault(gk, gv)
        for v_name in g.data:
            if v_name not in var_dims_map:
                var_order.append(v_name)
                var_dims_map[v_name] = g.var_dims.get(v_name, ("time", "lat", "lon"))
            if v_name not in var_attrs_map or not var_attrs_map[v_name]:
                if v_name in g.var_attrs:
                    var_attrs_map[v_name] = dict(g.var_attrs[v_name])
            if v_name in g.unit_overrides and v_name not in unit_overrides_map:
                unit_overrides_map[v_name] = g.unit_overrides[v_name]

    # Pre-allocate (T_batch, N_lat, N_lon) float32 buffers for time-varying variables
    buffers_3d: Dict[str, np.ndarray] = {}
    static_2d: Dict[str, np.ndarray] = {}
    for v_name in var_order:
        dims = var_dims_map[v_name]
        if "time" in dims and "lat" in dims and "lon" in dims:
            buffers_3d[v_name] = np.full((t_batch, n_lat, n_lon), np.nan, dtype=np.float32)

    for t_idx, (_ts, g) in enumerate(unique_entries):
        g_lat, g_lon, g_lat_order, g_lon_order = _normalize_lat_lon_order(g.lat, g.lon)
        if g_lat.shape != ref_lat.shape or g_lon.shape != ref_lon.shape:
            raise ValueError(
                f"IMERG granule spatial grid mismatch at {g.timestamp}: "
                f"expected ({n_lat}, {n_lon}), got ({g_lat.shape[0]}, {g_lon.shape[0]})."
            )
        if not (np.allclose(g_lat, ref_lat, atol=1e-4) and np.allclose(g_lon, ref_lon, atol=1e-4)):
            raise ValueError(
                f"IMERG granule coordinate alignment mismatch at {g.timestamp}."
            )

        for v_name, raw_arr in g.data.items():
            dims = var_dims_map[v_name]
            arr_f32 = np.asarray(raw_arr, dtype=np.float32)

            if v_name in buffers_3d:
                if arr_f32.ndim == 3 and arr_f32.shape[0] == 1:
                    slice_2d = arr_f32[0]
                elif arr_f32.ndim == 2:
                    slice_2d = arr_f32
                else:
                    raise ValueError(
                        f"Unexpected array shape {arr_f32.shape} for IMERG variable '{v_name}'."
                    )
                if g_lat_order is not None:
                    slice_2d = slice_2d[g_lat_order, :]
                if g_lon_order is not None:
                    slice_2d = slice_2d[:, g_lon_order]
                # Enforce physical non-negativity for all IMERG variables
                if bool(np.any(slice_2d < 0.0)):
                    slice_2d = np.where(slice_2d < 0.0, np.nan, slice_2d).astype(np.float32, copy=False)
                buffers_3d[v_name][t_idx] = slice_2d
            elif v_name not in static_2d:
                arr_static = arr_f32.copy()
                if dims == ("lat", "lon"):
                    if g_lat_order is not None:
                        arr_static = arr_static[g_lat_order, :]
                    if g_lon_order is not None:
                        arr_static = arr_static[:, g_lon_order]
                if bool(np.any(arr_static < 0.0)):
                    arr_static = np.where(arr_static < 0.0, np.nan, arr_static).astype(np.float32, copy=False)
                static_2d[v_name] = arr_static

    data_vars_dict: Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]] = {}
    for v_name in var_order:
        attrs = dict(var_attrs_map.get(v_name, {}))
        if v_name in buffers_3d:
            data_vars_dict[v_name] = (("time", "lat", "lon"), buffers_3d[v_name], attrs)
        elif v_name in static_2d:
            data_vars_dict[v_name] = (var_dims_map[v_name], static_2d[v_name], attrs)

    time_coord = np.array([np.datetime64(ts.to_pydatetime()) for ts, _g in unique_entries])
    ds = xr.Dataset(
        data_vars_dict,
        coords={
            "lat": ("lat", ref_lat),
            "lon": ("lon", ref_lon),
            "time": time_coord,
        },
        attrs=merged_global_attrs,
    )

    if harmonize:
        cadence_groups: Dict[float, List[int]] = {}
        for t_idx, (_ts, g) in enumerate(unique_entries):
            cadence_groups.setdefault(float(g.step_seconds), []).append(t_idx)

        if len(cadence_groups) == 1:
            only_step = next(iter(cadence_groups.keys()))
            ds = convert_dataset_units(
                ds,
                unit_map=unit_overrides_map if unit_overrides_map else None,
                step_seconds=only_step,
            )
        else:
            converted_parts: List[xr.Dataset] = []
            for grp_step, grp_indices in cadence_groups.items():
                ds_part = ds.isel(time=grp_indices)
                ds_part_conv = convert_dataset_units(
                    ds_part,
                    unit_map=unit_overrides_map if unit_overrides_map else None,
                    step_seconds=grp_step,
                )
                converted_parts.append(ds_part_conv)
            ds = xr.concat(
                converted_parts,
                dim="time",
                data_vars="minimal",
                coords="minimal",
                compat="override",
            ).sortby("time")

    if enforce_crs:
        ds = enforce_wgs84_crs(
            ds,
            standardize_names=False,
            wrap_lon_to_180=True,
            sort_coords=True,
        )

    return ds


def _read_hdf5_granule(
    path: Union[str, Path],
    bbox: Optional[SpatialBoundingBox] = None,
    variables: Optional[Sequence[str]] = None,
    harmonize: bool = False,
    *,
    step_seconds: float = 1800.0,
    enforce_crs: bool = True,
) -> xr.Dataset:
    """
    Read a single IMERG HDF5 granule with spatial subsetting, CF time decoding,
    fill/negative masking, optional WGS 84 CRS enforcement, and optional unit harmonization.

    Mathematical docstring:
    Output tensor shape: (T=1, Lat, Lon)
    where:
      Lat in [bbox.lat_min, bbox.lat_max] sorted ascending (when enforce_crs=True)
      Lon in [bbox.lon_min, bbox.lon_max] wrapped to [-180, 180] and sorted ascending
      If harmonize=True and mapped to total_precipitation:
        P_mm = (step_seconds / 3600) * R_{mm/h}  (half-hourly: 0.5 * R_{mm/h})
      If harmonize=True and requested as precipitation_rate:
        R_{mm/h} retained in mm h-1.
    """
    payload = _read_hdf5_granule_arrays(
        path=path,
        bbox=bbox,
        variables=variables,
        harmonize=harmonize,
        step_seconds=step_seconds,
    )

    data_vars: Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]] = {
        v_name: (payload.var_dims[v_name], arr, dict(payload.var_attrs.get(v_name, {})))
        for v_name, arr in payload.data.items()
    }

    ds = xr.Dataset(
        data_vars,
        coords={
            "lat": ("lat", payload.lat),
            "lon": ("lon", payload.lon),
            "time": [np.datetime64(payload.timestamp.to_pydatetime())],
        },
    )

    if enforce_crs:
        ds = enforce_wgs84_crs(
            ds,
            standardize_names=False,
            wrap_lon_to_180=True,
            sort_coords=True,
        )

    if harmonize:
        ds = convert_dataset_units(
            ds,
            unit_map=payload.unit_overrides if payload.unit_overrides else None,
            step_seconds=step_seconds,
        )

    return ds


_ORIGINAL_READ_HDF5_GRANULE = _read_hdf5_granule


def _invoke_read_hdf5_granule(
    path: Union[str, Path],
    *,
    bbox: Optional[SpatialBoundingBox],
    variables: Optional[Sequence[str]],
    harmonize: bool,
    step_seconds: float,
    enforce_crs: bool,
) -> xr.Dataset:
    """Invoke ``_read_hdf5_granule``, passing ``enforce_crs`` only if accepted by its signature."""
    fn = _read_hdf5_granule
    if fn is _ORIGINAL_READ_HDF5_GRANULE:
        return fn(
            path,
            bbox=bbox,
            variables=variables,
            harmonize=harmonize,
            step_seconds=step_seconds,
            enforce_crs=enforce_crs,
        )
    kwargs: Dict[str, Any] = {
        "bbox": bbox,
        "variables": variables,
        "harmonize": harmonize,
    }
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw or "step_seconds" in sig.parameters:
            kwargs["step_seconds"] = step_seconds
        if has_var_kw or "enforce_crs" in sig.parameters:
            kwargs["enforce_crs"] = enforce_crs
    except (TypeError, ValueError):
        kwargs["step_seconds"] = step_seconds
        kwargs["enforce_crs"] = enforce_crs
    return fn(path, **kwargs)


def open_imerg_zarr(
    zarr_dir: Union[str, Path],
    start_date: Union[str, datetime, date, pd.Timestamp],
    end_date: Union[str, datetime, date, pd.Timestamp],
    variables: Optional[List[str]] = None,
) -> xr.Dataset:
    """
    Lazily open and concatenate yearly (or legacy monthly) IMERG Zarr stores.
    """
    s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True)

    root = Path(zarr_dir)
    yearly_stores = sorted(list(root.glob("[0-9][0-9][0-9][0-9].zarr")) + list(root.glob("IMERG_*.zarr")))
    monthly_stores = sorted(root.glob("*/IMERG_*_*.zarr"))
    valid_stores: List[Path] = []

    for st in yearly_stores:
        try:
            stem = st.stem.replace("IMERG_", "")
            if "_" in stem:
                continue
            y = int(stem)
            y_start = datetime(y, 1, 1, 0, 0, 0)
            y_end = datetime(y, 12, 31, 23, 59, 59, 999999)
            if y_start <= e_dt and y_end >= s_dt:
                valid_stores.append(st)
        except Exception:
            continue

    if not valid_stores:
        for st in monthly_stores:
            try:
                parts = st.stem.replace("IMERG_", "").split("_")
                y, m = int(parts[0]), int(parts[1])
                num_days = calendar.monthrange(y, m)[1]
                m_start = datetime(y, m, 1, 0, 0, 0)
                m_end = datetime(y, m, num_days, 23, 59, 59, 999999)
                if m_start <= e_dt and m_end >= s_dt:
                    valid_stores.append(st)
            except Exception:
                continue

    if not valid_stores:
        raise FileNotFoundError(f"No IMERG Zarr stores matching period {s_dt}..{e_dt} in {root}")

    opened_stores: List[xr.Dataset] = []
    dsets: List[xr.Dataset] = []
    try:
        for p in valid_stores:
            raw_store = _open_zarr_v3_first(p, chunks={})
            opened_stores.append(raw_store)
            ds_part = raw_store
            if variables:
                resolved = resolve_imerg_variables(variables, ds_part.data_vars, strict=True)
                keep_vars = list(resolved)
                if "spatial_ref" in ds_part.data_vars and "spatial_ref" not in keep_vars:
                    keep_vars.append("spatial_ref")
                ds_part = ds_part[keep_vars]
            dsets.append(ds_part)

        if len(dsets) == 1:
            combined = dsets[0]
        else:
            combined = xr.concat(
                dsets,
                dim="time",
                data_vars="minimal",
                coords="minimal",
                compat="override",
            )
        combined = combined.sortby("time")
        _, uniq_idx = np.unique(combined.time.values, return_index=True)
        if len(uniq_idx) < combined.sizes["time"]:
            combined = combined.isel(time=np.sort(uniq_idx))
        result_ds = combined.sel(time=slice(s_dt, e_dt))
    except BaseException:
        for raw_store in opened_stores:
            try:
                raw_store.close()
            except Exception:
                pass
        raise

    prev_close = getattr(result_ds, "_close", None)
    distinct_sources = [raw_store for raw_store in opened_stores if raw_store is not result_ds]

    def _close_all_stores() -> None:
        try:
            if callable(prev_close):
                prev_close()
        finally:
            for raw_store in distinct_sources:
                try:
                    raw_store.close()
                except Exception:
                    pass

    if hasattr(result_ds, "set_close"):
        result_ds.set_close(_close_all_stores)
    return result_ds


def _extend_unique(target: List[str], incoming: Sequence[str]) -> None:
    """Append elements from ``incoming`` to ``target`` while preserving order and uniqueness."""
    seen = set(target)
    for item in incoming:
        if item not in seen:
            seen.add(item)
            target.append(item)


def _cleanup_stale_year_zarr_temps(
    zarr_root: Path,
    year: int,
    *,
    include_staging: bool = False,
) -> int:
    """
    Remove stale legacy temporary and backup Zarr directories for ``year``.

    Cleans up ``.{year}.*.tmp.zarr`` and ``.{year}.*.bak.zarr`` siblings inside
    ``zarr_root``, and optionally ``.{year}.staging.zarr``.

    Returns
    -------
    int
        Number of stale directories removed.
    """
    if not zarr_root.exists() or not zarr_root.is_dir():
        return 0
    removed = 0
    patterns: List[str] = [f".{year}.*.tmp.zarr", f".{year}.*.bak.zarr"]
    if include_staging:
        patterns.append(f".{year}.staging.zarr")
    for pattern in patterns:
        for stale_path in sorted(zarr_root.glob(pattern)):
            if stale_path.exists():
                shutil.rmtree(stale_path, ignore_errors=True)
                removed += 1
                logger.info("Removed stale IMERG temporary Zarr store: %s", stale_path)
    return removed


def _inspect_imerg_staging_store(
    staging_path: Path,
    *,
    expected_freq: str,
    box: SpatialBoundingBox,
    variables: Optional[Sequence[str]],
    harmonize: bool,
    yr_start: pd.Timestamp,
    yr_end: pd.Timestamp,
    sample_h5_path: Optional[Union[str, Path]] = None,
) -> Optional[Any]:
    """
    Inspect a deterministic ``.{year}.staging.zarr`` store for resume compatibility.

    Verifies store readability, variable schema compatibility, spatial bounding box
    and lat/lon grid alignment (comparing against ``sample_h5_path`` when available),
    and temporal bounds containment within ``[yr_start, yr_end]``.

    Returns
    -------
    Optional[ZarrCoverage]
        Compatible ``ZarrCoverage`` object if safe to resume appending, or ``None``
        if the staging store is missing, corrupted, or incompatible.
    """
    if not staging_path.exists() or not staging_path.is_dir():
        return None

    cov = inspect_zarr_coverage(staging_path, expected_freq=expected_freq)
    if cov is None:
        return None

    ex_min, ex_max, ex_vars, ex_bbox = cov
    staging_data_vars = {v for v in ex_vars if v != "spatial_ref"}
    if not staging_data_vars:
        return None

    if ex_min < yr_start or ex_max > yr_end:
        return None

    # Validate variable schema compatibility
    if variables is not None:
        try:
            resolve_imerg_variables(variables, staging_data_vars, strict=True)
        except VariableNotAvailableError:
            return None
        if harmonize:
            expected_canon: Set[str] = set()
            for v in variables:
                v_str = str(v).strip()
                v_key = _normalize_var_key(v_str)
                if v_key in _PRECIPITATION_RATE_KEYS:
                    expected_canon.add("precipitation_rate")
                elif v_key in IMERG_VARIABLE_CANDIDATES:
                    raw_cand = IMERG_VARIABLE_CANDIDATES[v_key][0]
                    expected_canon.add(canonicalize_imerg_variable(raw_cand))
                else:
                    mapped_raw = imerg_canonical_to_raw(v_str)
                    expected_canon.add(canonicalize_imerg_variable(mapped_raw))
            if not expected_canon.issubset(staging_data_vars):
                return None
    elif harmonize and "total_precipitation" not in staging_data_vars:
        return None

    # Validate exact spatial grid and expected output variable set against sample HDF5 when available
    if sample_h5_path is not None and Path(sample_h5_path).is_file():
        try:
            import h5py

            with h5py.File(str(sample_h5_path), "r") as h5f:
                grid = h5f["Grid"]
                raw_lat = np.asarray(grid["lat"][:], dtype=np.float64)
                raw_lon = np.asarray(grid["lon"][:], dtype=np.float64)
                lon_wrapped = np.where(raw_lon > 180.0, raw_lon - 360.0, raw_lon)
                lat_idx = np.where((raw_lat >= box.lat_min) & (raw_lat <= box.lat_max))[0]
                lon_idx = np.where((lon_wrapped >= box.lon_min) & (lon_wrapped <= box.lon_max))[0]
                if lat_idx.size == 0 or lon_idx.size == 0:
                    return None
                exp_lat, exp_lon, _, _ = _normalize_lat_lon_order(raw_lat[lat_idx], raw_lon[lon_idx])

                plans = _resolve_imerg_variable_requests(variables, grid.keys(), harmonize=harmonize)
                expected_vars = {out_name for _, out_name, _ in plans}
                if expected_vars and expected_vars != staging_data_vars:
                    return None

            with _open_zarr_v3_first(staging_path, chunks={}) as ds_stg:
                lat_name = "lat" if "lat" in ds_stg.coords else ("latitude" if "latitude" in ds_stg.coords else None)
                lon_name = "lon" if "lon" in ds_stg.coords else ("longitude" if "longitude" in ds_stg.coords else None)
                if lat_name is None or lon_name is None:
                    return None
                stg_lat = np.asarray(ds_stg[lat_name].values, dtype=np.float64)
                stg_lon = np.asarray(ds_stg[lon_name].values, dtype=np.float64)
                if stg_lat.shape != exp_lat.shape or stg_lon.shape != exp_lon.shape:
                    return None
                if not (np.allclose(stg_lat, exp_lat, atol=1e-4) and np.allclose(stg_lon, exp_lon, atol=1e-4)):
                    return None
        except Exception:
            return None
    else:
        if ex_bbox is None:
            return None
        if not (
            ex_bbox[0] <= box.lat_min + IMERG_RESUME_BBOX_TOLERANCE_DEG
            and ex_bbox[1] <= box.lon_min + IMERG_RESUME_BBOX_TOLERANCE_DEG
            and ex_bbox[2] >= box.lat_max - IMERG_RESUME_BBOX_TOLERANCE_DEG
            and ex_bbox[3] >= box.lon_max - IMERG_RESUME_BBOX_TOLERANCE_DEG
        ):
            return None

    return cov


def _resolve_imerg_stage_and_backend(
    stage: Literal["all", "download", "compile"],
    year_backend: Optional[Literal["thread", "process"]],
) -> Tuple[Literal["all", "download", "compile"], Literal["thread", "process"]]:
    """
    Validate ``stage`` and resolve ``year_backend`` defaults.

    When ``year_backend`` is ``None``, defaults to ``"process"`` for ``stage="compile"``
    (CPU/HDF5/Zarr compilation without GIL contention) and ``"thread"`` otherwise.
    """
    if stage not in ("all", "download", "compile"):
        raise ValueError(f"stage must be 'all', 'download', or 'compile', received: {stage!r}")
    if year_backend is None:
        resolved_backend: Literal["thread", "process"] = "process" if stage == "compile" else "thread"
    elif year_backend in ("thread", "process"):
        resolved_backend = year_backend
    else:
        raise ValueError(f"year_backend must be 'thread' or 'process', received: {year_backend!r}")
    return stage, resolved_backend


def _extract_imerg_year_subprocess(payload: Dict[str, Any]) -> IMERGResult:
    """Top-level picklable worker executing single-year IMERG extraction in a spawned process."""
    stage: Literal["all", "download", "compile"] = payload.get("stage", "all")
    ext = IMERGExtractor(
        output_dir=payload["output_dir"],
        dataset_name=payload["dataset_name"],
        version=payload["version"],
        username=payload["username"],
        password=payload["password"],
        token=payload["token"],
        env_file=payload["env_file"],
        max_workers=payload["max_workers"],
        timeout=payload["timeout"],
    )
    return ext._extract_single_path(
        start_date=payload["start_date"],
        end_date=payload["end_date"],
        bbox=payload["bbox"],
        variables=payload["variables"],
        convert_to_zarr=payload["convert_to_zarr"],
        zarr_chunks=payload["zarr_chunks"],
        harmonize=payload["harmonize"],
        username=payload["username"],
        password=payload["password"],
        token=payload["token"],
        env_file=payload["env_file"],
        show_progress=False,
        resume=payload["resume"],
        overwrite=payload["overwrite"],
        keep_cache=payload["keep_cache"],
        download_batch_size=payload["download_batch_size"],
        compile_batch_size=payload["compile_batch_size"],
        stage=stage,
        skip_login=(stage == "compile"),
        worker_max_workers=payload["max_workers"],
        ram_budget_divisor=payload["ram_budget_divisor"],
    )


IMERG_SPEC: SourceSpec = SourceRegistry.get("imerg")


@register_source(IMERG_SPEC, overwrite=True)
class IMERGExtractor(BaseGriddedExtractor):
    """
    NASA IMERG Extraction and Zarr Compilation Pipeline.
    """

    extractor_name: str = "imerg"
    network_name: str = "imerg"
    modality: Literal["station", "gridded", "point", "static"] = "gridded"
    supported_variables: Set[str] = _build_imerg_supported_variables()

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        dataset_name: str = "GPM_3IMERGHH",
        version: str = "07",
        username: Optional[str] = None,
        password: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
        max_workers: int = 4,
        root_dir: Optional[Union[str, Path]] = None,
        timeout: float = DEFAULT_EARTHACCESS_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize NASA IMERG extraction engine and canonical PathResolver storage."""
        self._path_resolver = PathResolver(root_dir=root_dir)
        if output_dir is not None and str(output_dir).strip():
            self.output_dir = Path(output_dir).expanduser()
        else:
            self.output_dir = self._path_resolver.gridded_dir("imerg")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_name = dataset_name
        self.version = version
        self.username = username
        self.password = password
        self.token = token
        self.env_file = env_file
        self.max_workers = clamp_max_workers(max_workers, default=4, max_cap=None, source="imerg")
        self.timeout = max(1.0, float(timeout))

    def _expected_cadence(self) -> str:
        """Return expected temporal cadence string for this IMERG product."""
        return "1D" if "DAY" in self.dataset_name.upper() else "30min"

    def _expected_step_seconds(self) -> float:
        """Return native integration step width in seconds."""
        return 86400.0 if "DAY" in self.dataset_name.upper() else 1800.0

    def extract(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        bbox: Optional[SpatialBoundingBox] = None,
        variables: Optional[Sequence[str]] = None,
        convert_to_zarr: bool = True,
        zarr_chunks: Optional[Dict[str, int]] = None,
        harmonize: bool = False,
        username: Optional[str] = None,
        password: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
        show_progress: bool = True,
        resume: bool = True,
        overwrite: bool = False,
        keep_cache: bool = False,
        dry_run: bool = False,
        download_batch_size: Optional[int] = None,
        compile_batch_size: Optional[int] = None,
        concurrent_years: int = 1,
        year_backend: Optional[Literal["thread", "process"]] = None,
        stage: Literal["all", "download", "compile"] = "all",
    ) -> Union[IMERGResult, ExtractionEstimate]:
        """
        Execute end-to-end or stage-decoupled IMERG search, download, and Zarr compilation.

        Transitions from Final Run (GPM_3IMERGHH) to Late Run (GPM_3IMERGHHL)
        for queries intersecting or following the November 1, 2025 boundary. When
        ``concurrent_years > 1`` and the query spans multiple calendar years, dispatches
        per-year extraction workers concurrently with partitioned download-thread and
        compilation-memory budgets.

        Stage modes:
        - ``stage="all"``: Full remote discovery, download, and Zarr compilation (default).
        - ``stage="download"``: Download and validate raw HDF5 granules to disk without
          compiling Zarr stores; returns an ``IMERGResult`` with populated ``files`` and
          ``zarr_dir=None``.
        - ``stage="compile"``: Skip remote Earthdata authentication, discovery, and download;
          compile Zarr stores solely from locally cached HDF5 granules.

        When ``year_backend`` is ``None``, resolves to ``"process"`` for ``stage="compile"``
        and ``"thread"`` for ``stage="all"`` or ``stage="download"``.

        Mathematical docstring:
        Raw IMERG Rate Variable: 'precipitationCal' / 'precipitation' (mm h-1).
        When harmonize=True and mapped to 'total_precipitation':
          P_mm = (step_seconds / 3600) * R_{mm/h} (half-hourly: 0.5 * R_{mm/h}, daily: 24.0 * R_{mm/h}).
        When harmonize=True and requested as 'precipitation_rate':
          R_{mm/h} is preserved in mm h-1.
        Output Zarr array shape: (T_time, Lat, Lon) in WGS 84 EPSG:4326.
        """
        resolved_stage, resolved_year_backend = _resolve_imerg_stage_and_backend(stage, year_backend)
        if resolved_stage == "compile" and not convert_to_zarr:
            raise ValueError("stage='compile' requires convert_to_zarr=True.")

        box = bbox if bbox is not None else AFRICA_BBOX
        t_range = self.validate_temporal_range(start_date, end_date)
        if variables is not None:
            self.validate_variables(variables, strict=True)
        self.validate_temporal_bounds(t_range, strict=False)
        s_dt = t_range.start.to_pydatetime()
        e_dt = t_range.end.to_pydatetime()

        if dry_run:
            return self.estimate_extraction(
                start_date=start_date,
                end_date=end_date,
                bbox=box,
                variables=variables,
            )

        effective_convert_to_zarr = bool(convert_to_zarr) and resolved_stage != "download"
        years_in_range = list(range(s_dt.year, e_dt.year + 1))
        if int(concurrent_years) > 1 and len(years_in_range) > 1:
            avail_mb = get_available_memory_mb()
            eff_concurrent_years, per_year_workers, _ = allocate_imerg_year_budget(
                len(years_in_range),
                concurrent_years,
                self.max_workers,
                avail_mb=avail_mb,
            )
            year_windows: List[Tuple[int, datetime, datetime]] = [
                (
                    yr,
                    max(s_dt, datetime(yr, 1, 1, 0, 0, 0)),
                    min(e_dt, datetime(yr, 12, 31, 23, 59, 59, 999999)),
                )
                for yr in years_in_range
            ]
            raw_root = self.output_dir / "raw"
            zarr_root = self.output_dir / "zarr"
            raw_root.mkdir(parents=True, exist_ok=True)
            merged = IMERGResult(
                start_date=s_dt,
                end_date=e_dt,
                bbox=box,
                dataset_name=self.dataset_name,
                raw_dir=raw_root,
                zarr_dir=zarr_root if effective_convert_to_zarr else None,
                harmonize=harmonize,
                max_workers=self.max_workers,
                requested_variables=list(variables) if variables is not None else None,
            )
            eff_username = username or self.username
            eff_password = password or self.password
            eff_token = token or self.token
            eff_env_file = env_file or self.env_file

            per_year_results: Dict[int, IMERGResult] = {}
            per_year_errors: Dict[int, str] = {}

            logger.info(
                "Executing multi-year IMERG extraction across %d year(s) "
                "(stage=%s, concurrent_years=%d, per_year_workers=%d, backend=%s)...",
                len(year_windows),
                resolved_stage,
                eff_concurrent_years,
                per_year_workers,
                resolved_year_backend,
            )

            if resolved_year_backend == "thread":
                if resolved_stage != "compile":
                    _login_earthdata_non_interactive(
                        username=eff_username,
                        password=eff_password,
                        token=eff_token,
                        env_file=eff_env_file,
                        timeout=self.timeout,
                    )
                with ThreadPoolExecutor(max_workers=eff_concurrent_years) as pool:
                    future_map = {
                        pool.submit(
                            self._extract_single_path,
                            start_date=yr_start,
                            end_date=yr_end,
                            bbox=box,
                            variables=variables,
                            convert_to_zarr=convert_to_zarr,
                            zarr_chunks=zarr_chunks,
                            harmonize=harmonize,
                            username=eff_username,
                            password=eff_password,
                            token=eff_token,
                            env_file=eff_env_file,
                            show_progress=False,
                            resume=resume,
                            overwrite=overwrite,
                            keep_cache=keep_cache,
                            download_batch_size=download_batch_size,
                            compile_batch_size=compile_batch_size,
                            stage=resolved_stage,
                            skip_login=True,
                            worker_max_workers=per_year_workers,
                            ram_budget_divisor=eff_concurrent_years,
                        ): yr
                        for yr, yr_start, yr_end in year_windows
                    }
                    for fut in as_completed(future_map):
                        yr = future_map[fut]
                        try:
                            per_year_results[yr] = fut.result()
                        except Exception as exc:
                            logger.error("IMERG extraction failed for year %d: %s", yr, exc)
                            per_year_errors[yr] = str(exc)
            else:
                mp_ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=eff_concurrent_years, mp_context=mp_ctx) as pool:
                    future_map_proc = {
                        pool.submit(
                            _extract_imerg_year_subprocess,
                            {
                                "output_dir": str(self.output_dir),
                                "dataset_name": self.dataset_name,
                                "version": self.version,
                                "username": eff_username,
                                "password": eff_password,
                                "token": eff_token,
                                "env_file": str(eff_env_file) if eff_env_file is not None else None,
                                "max_workers": per_year_workers,
                                "timeout": self.timeout,
                                "start_date": yr_start,
                                "end_date": yr_end,
                                "bbox": box,
                                "variables": list(variables) if variables is not None else None,
                                "convert_to_zarr": convert_to_zarr,
                                "zarr_chunks": dict(zarr_chunks) if zarr_chunks is not None else None,
                                "harmonize": harmonize,
                                "resume": resume,
                                "overwrite": overwrite,
                                "keep_cache": keep_cache,
                                "download_batch_size": download_batch_size,
                                "compile_batch_size": compile_batch_size,
                                "stage": resolved_stage,
                                "ram_budget_divisor": eff_concurrent_years,
                            },
                        ): yr
                        for yr, yr_start, yr_end in year_windows
                    }
                    for fut in as_completed(future_map_proc):
                        yr = future_map_proc[fut]
                        try:
                            per_year_results[yr] = fut.result()
                        except Exception as exc:
                            logger.error("IMERG subprocess extraction failed for year %d: %s", yr, exc)
                            per_year_errors[yr] = str(exc)

            for yr in years_in_range:
                if yr in per_year_results:
                    yr_res = per_year_results[yr]
                    _extend_unique(merged.files, yr_res.files)
                    _extend_unique(merged.failed_months, yr_res.failed_months)
                    _extend_unique(merged.failed_granules, yr_res.failed_granules)
                    _extend_unique(merged.zarr_stores, yr_res.zarr_stores)
                    _extend_unique(merged.zarr_errors, yr_res.zarr_errors)
                elif yr in per_year_errors:
                    if effective_convert_to_zarr:
                        _extend_unique(merged.zarr_errors, [f"{yr}: {per_year_errors[yr]}"])
                    else:
                        _extend_unique(merged.failed_months, [str(yr)])

            return merged

        return self._extract_single_path(
            start_date=start_date,
            end_date=end_date,
            bbox=box,
            variables=variables,
            convert_to_zarr=convert_to_zarr,
            zarr_chunks=zarr_chunks,
            harmonize=harmonize,
            username=username,
            password=password,
            token=token,
            env_file=env_file,
            show_progress=show_progress,
            resume=resume,
            overwrite=overwrite,
            keep_cache=keep_cache,
            download_batch_size=download_batch_size,
            compile_batch_size=compile_batch_size,
            stage=resolved_stage,
            skip_login=(resolved_stage == "compile"),
            worker_max_workers=self.max_workers,
            ram_budget_divisor=1,
        )

    def _extract_single_path(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        bbox: Optional[SpatialBoundingBox] = None,
        variables: Optional[Sequence[str]] = None,
        convert_to_zarr: bool = True,
        zarr_chunks: Optional[Dict[str, int]] = None,
        harmonize: bool = False,
        username: Optional[str] = None,
        password: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
        show_progress: bool = True,
        resume: bool = True,
        overwrite: bool = False,
        keep_cache: bool = False,
        download_batch_size: Optional[int] = None,
        compile_batch_size: Optional[int] = None,
        *,
        stage: Literal["all", "download", "compile"] = "all",
        skip_login: bool = False,
        worker_max_workers: Optional[int] = None,
        ram_budget_divisor: int = 1,
    ) -> IMERGResult:
        """Execute single-stream IMERG search, download, and/or Zarr compilation."""
        if stage not in ("all", "download", "compile"):
            raise ValueError(f"stage must be 'all', 'download', or 'compile', received: {stage!r}")
        if stage == "compile" and not convert_to_zarr:
            raise ValueError("stage='compile' requires convert_to_zarr=True.")

        do_download = stage in ("all", "download")
        do_compile = bool(convert_to_zarr) and stage in ("all", "compile")

        box = bbox if bbox is not None else AFRICA_BBOX
        t_range = self.validate_temporal_range(start_date, end_date)
        s_dt = t_range.start.to_pydatetime()
        e_dt = t_range.end.to_pydatetime()
        s_ts = pd.Timestamp(s_dt)
        e_ts = pd.Timestamp(e_dt)

        earthaccess: Any = None
        if do_download:
            import earthaccess as _earthaccess

            earthaccess = _earthaccess
            if not skip_login:
                _login_earthdata_non_interactive(
                    username=username or self.username,
                    password=password or self.password,
                    token=token or self.token,
                    env_file=env_file or self.env_file,
                    timeout=self.timeout,
                )

        raw_root = self.output_dir / "raw"
        zarr_root = self.output_dir / "zarr"
        raw_root.mkdir(parents=True, exist_ok=True)

        eff_workers = max(1, int(worker_max_workers if worker_max_workers is not None else self.max_workers))

        result = IMERGResult(
            start_date=s_dt,
            end_date=e_dt,
            bbox=box,
            dataset_name=self.dataset_name,
            raw_dir=raw_root,
            zarr_dir=zarr_root if do_compile else None,
            harmonize=harmonize,
            max_workers=eff_workers,
            requested_variables=list(variables) if variables is not None else None,
        )

        cache = self.create_cache(
            self.output_dir,
            request_params={
                "start_date": s_dt.isoformat(),
                "end_date": e_dt.isoformat(),
                "bbox": box,
                "variables": list(variables) if variables is not None else None,
                "dataset_name": self.dataset_name,
                "version": self.version,
                "harmonize": harmonize,
                "save_zarr": bool(do_compile),
            },
            resume=resume,
            overwrite=overwrite,
        )
        rate_limiter = self.create_rate_limiter(requests_per_second=4.0, burst=4)

        expected_freq = self._expected_cadence()
        step_delta = pd.Timedelta(expected_freq)

        monthly_windows = t_range.split_by_month()
        years_in_range = sorted({w_s.year for w_s, _ in monthly_windows})
        year_append_after: Dict[int, Optional[pd.Timestamp]] = {}
        year_coverage: Dict[int, Any] = {}
        year_skip_download: Set[int] = set()
        year_rebuild: Set[int] = set()

        if do_compile and resume and not overwrite:
            for yr in years_in_range:
                store_path = zarr_root / f"{yr}.zarr"
                cov = inspect_zarr_coverage(store_path, expected_freq=expected_freq)
                if cov is None:
                    continue
                year_coverage[yr] = cov
                ex_min, ex_max, ex_vars, ex_bbox = cov
                vars_ok = True
                if variables is not None:
                    try:
                        resolve_imerg_variables(variables, ex_vars, strict=True)
                    except VariableNotAvailableError:
                        vars_ok = False
                    if vars_ok and harmonize:
                        expected_canon: Set[str] = set()
                        for v in variables:
                            v_str = str(v).strip()
                            v_key = _normalize_var_key(v_str)
                            if v_key in _PRECIPITATION_RATE_KEYS:
                                expected_canon.add("precipitation_rate")
                            elif v_key in IMERG_VARIABLE_CANDIDATES:
                                raw_cand = IMERG_VARIABLE_CANDIDATES[v_key][0]
                                expected_canon.add(canonicalize_imerg_variable(raw_cand))
                            else:
                                mapped_raw = imerg_canonical_to_raw(v_str)
                                expected_canon.add(canonicalize_imerg_variable(mapped_raw))
                        if not expected_canon.issubset(ex_vars):
                            vars_ok = False
                elif harmonize and "total_precipitation" not in ex_vars:
                    vars_ok = False

                bbox_ok = (
                    ex_bbox is None
                    or (
                        ex_bbox[0] <= box.lat_min + IMERG_RESUME_BBOX_TOLERANCE_DEG
                        and ex_bbox[1] <= box.lon_min + IMERG_RESUME_BBOX_TOLERANCE_DEG
                        and ex_bbox[2] >= box.lat_max - IMERG_RESUME_BBOX_TOLERANCE_DEG
                        and ex_bbox[3] >= box.lon_max - IMERG_RESUME_BBOX_TOLERANCE_DEG
                    )
                )
                if not (vars_ok and bbox_ok):
                    year_rebuild.add(yr)
                    continue
                yr_start = max(s_ts, pd.Timestamp(datetime(yr, 1, 1, 0, 0, 0)))
                yr_end = min(e_ts, pd.Timestamp(datetime(yr, 12, 31, 23, 59, 59, 999999)))
                deltas, needs_rebuild = compute_missing_zarr_windows(
                    yr_start,
                    yr_end,
                    cov,
                    freq=expected_freq,
                )
                if needs_rebuild:
                    year_rebuild.add(yr)
                elif not deltas:
                    logger.info("Yearly IMERG Zarr already covers requested period: %s", store_path)
                    year_skip_download.add(yr)
                else:
                    year_append_after[yr] = ex_max

        avail_mb = get_available_memory_mb()
        chunks = dict(zarr_chunks or DEFAULT_ZARR_CHUNKS)
        time_chunk = max(1, int(chunks.get("time", DEFAULT_ZARR_CHUNKS["time"])))
        download_threads = max(1, min(eff_workers, DEFAULT_DOWNLOAD_MAX_THREADS))

        if do_download:
            logger.info(
                "Searching IMERG granules for %s (%d monthly window(s))...",
                self.dataset_name,
                len(monthly_windows),
            )

            bbox_tuple = box.to_bbox_tuple()
            discovered_total = 0

            with self.progress_bar(
                total=None,
                unit="granule",
                show_progress=show_progress,
            ) as pbar:
                for win_start, win_end in monthly_windows:
                    if win_start.year in year_skip_download:
                        continue
                    append_after = year_append_after.get(win_start.year)
                    if append_after is not None:
                        if pd.Timestamp(win_end) <= append_after:
                            continue
                        next_start = append_after + step_delta
                        if next_start > pd.Timestamp(win_end):
                            continue
                        win_start = max(win_start, next_start)

                    w_start_str = win_start.strftime("%Y-%m-%d %H:%M:%S")
                    w_end_str = win_end.strftime("%Y-%m-%d %H:%M:%S")
                    month_key = f"{win_start.year}_{win_start.month:02d}"

                    # Operational transition handling:
                    # IMERG V07 Final Run (GPM_3IMERGHH) ended around Oct 2025.
                    # Only switch GPM_3IMERGHH to Late Run (GPM_3IMERGHHL) for timestamps >= 2025-10-01.
                    if self.dataset_name == IMERG_FINAL_RUN_NAME and win_start >= IMERG_TRANSITION_DATE:
                        active_dataset = IMERG_LATE_RUN_NAME
                        logger.info(
                            "Requested date %s exceeds IMERG Final Run cutoff; appending Late Run (GPM_3IMERGHHL) records.",
                            win_start.strftime("%Y-%m-%d"),
                        )
                    else:
                        active_dataset = self.dataset_name

                    month_dir = raw_root / active_dataset / str(win_start.year) / f"{win_start.month:02d}"
                    month_dir.mkdir(parents=True, exist_ok=True)

                    if cache.is_done(month_key):
                        existing_files = _filter_granules_by_time(
                            _list_hdf5_files(month_dir),
                            pd.Timestamp(win_start),
                            pd.Timestamp(win_end),
                            after_exclusive=append_after,
                        )
                        if existing_files or cache.get_status(month_key) == "empty":
                            cache.record_hit(month_key)
                            result.files.extend(existing_files)
                            discovered_total += len(existing_files)
                            pbar.total = discovered_total
                            pbar.set_postfix(month=month_key, cached=len(existing_files))
                            pbar.update(len(existing_files))
                            continue

                    logger.info("Searching granules (%s): %s to %s", active_dataset, w_start_str, w_end_str)
                    try:
                        def _do_search() -> Any:
                            with earthaccess_timeout_scope(self.timeout):
                                return earthaccess.search_data(
                                    short_name=active_dataset,
                                    version=self.version,
                                    temporal=(w_start_str, w_end_str),
                                    bounding_box=bbox_tuple,
                                )

                        granules = retry_with_backoff(
                            _do_search,
                            max_retries=3,
                            base_delay=1.0,
                            rate_limiter=rate_limiter,
                        )
                        if not granules:
                            logger.warning(
                                "No granules discovered for %s-%02d (%s)",
                                win_start.year,
                                win_start.month,
                                active_dataset,
                            )
                            result.failed_months.append(f"{win_start.year}-{win_start.month:02d}")
                            if win_start > pd.Timestamp.now("UTC").tz_localize(None):
                                cache.mark_empty(month_key)
                            pbar.set_postfix(month=month_key, granules=0)
                            continue

                        discovered_total += len(granules)
                        pbar.total = discovered_total
                        pbar.refresh()

                        eff_dl_batch_size = (
                            max(1, int(download_batch_size))
                            if download_batch_size is not None
                            else len(granules)
                        )
                        logger.info(
                            "Found %d granules. Downloading to %s in batch(es) of %d (threads=%d)...",
                            len(granules),
                            month_dir,
                            eff_dl_batch_size,
                            download_threads,
                        )
                        downloaded_strs: List[str] = []
                        month_failed_granules: List[str] = []

                        def _on_granule_progress(count: int) -> None:
                            pbar.set_postfix(
                                month=month_key,
                                granules=len(downloaded_strs) + count,
                            )
                            pbar.update(count)

                        for batch_start in range(0, len(granules), eff_dl_batch_size):
                            granule_batch = granules[batch_start : batch_start + eff_dl_batch_size]
                            batch_strs, batch_failed = _download_granules_with_retry(
                                earthaccess_mod=earthaccess,
                                granules=granule_batch,
                                month_dir=month_dir,
                                timeout=self.timeout,
                                threads=download_threads,
                                rate_limiter=rate_limiter,
                                max_retries=3,
                                base_delay=1.0,
                                resume=resume,
                                overwrite=overwrite,
                                on_progress=_on_granule_progress,
                            )
                            downloaded_strs.extend(batch_strs)
                            month_failed_granules.extend(batch_failed)
                            gc.collect()

                        result.files.extend(downloaded_strs)
                        if month_failed_granules:
                            result.failed_granules.extend(month_failed_granules)
                            month_label = f"{win_start.year}-{win_start.month:02d}"
                            if month_label not in result.failed_months:
                                result.failed_months.append(month_label)
                            logger.error(
                                "Download incomplete for %s (%s): %d/%d granule(s) failed after retries.",
                                month_label,
                                active_dataset,
                                len(month_failed_granules),
                                len(granules),
                            )
                            cache.mark_failed(
                                month_key,
                                RuntimeError(
                                    f"{len(month_failed_granules)}/{len(granules)} granule(s) failed: "
                                    f"{month_failed_granules[:5]}"
                                ),
                            )
                        else:
                            cache.save_bytes(month_key, json.dumps(downloaded_strs).encode("utf-8"), suffix=".json")

                    except Exception as e:
                        logger.error("Download error for %d-%02d (%s): %s", win_start.year, win_start.month, active_dataset, e)
                        result.failed_months.append(f"{win_start.year}-{win_start.month:02d}")
                        cache.mark_failed(month_key, e)

        if do_compile:
            zarr_root.mkdir(parents=True, exist_ok=True)
            use_numpy_batch = _read_hdf5_granule is _ORIGINAL_READ_HDF5_GRANULE

            windows_by_year: Dict[int, List[pd.Timestamp]] = {}
            for win_start, _ in monthly_windows:
                windows_by_year.setdefault(win_start.year, []).append(win_start)

            for y, month_starts in sorted(windows_by_year.items()):
                year_prefix = f"{y}-"
                failed_for_year = [
                    m for m in result.failed_months
                    if str(m).startswith(year_prefix) or str(m) == str(y)
                ]
                if do_download and failed_for_year:
                    logger.warning(
                        "Skipping IMERG Zarr compilation/promotion for year %d due to download failures (%s); "
                        "re-run with resume=True to download missing granules and compile.",
                        y,
                        failed_for_year,
                    )
                    continue

                store_path = zarr_root / f"{y}.zarr"
                staging_store_path = zarr_root / f".{y}.staging.zarr"
                zarr_key = f"zarr_{y}"

                if overwrite or not resume:
                    _cleanup_stale_year_zarr_temps(zarr_root, y, include_staging=True)

                if y in year_skip_download and store_path.exists():
                    result.zarr_stores.append(str(store_path))
                    continue

                yr_start = max(s_ts, pd.Timestamp(datetime(y, 1, 1, 0, 0, 0)))
                yr_end = min(e_ts, pd.Timestamp(datetime(y, 12, 31, 23, 59, 59, 999999)))
                append_after = year_append_after.get(y)
                is_appending = append_after is not None and store_path.exists() and y not in year_rebuild

                h5_candidates: List[Tuple[pd.Timestamp, str, str, str]] = []
                for win_start in month_starts:
                    m = win_start.month
                    is_late_override = (
                        self.dataset_name == IMERG_FINAL_RUN_NAME
                        and win_start >= IMERG_TRANSITION_DATE
                    )
                    active_dataset = IMERG_LATE_RUN_NAME if is_late_override else self.dataset_name
                    run_type = "Late" if (is_late_override or "L" in active_dataset.split("_")[-1]) else "Final"
                    m_dir = raw_root / active_dataset / str(y) / f"{m:02d}"
                    if not m_dir.exists():
                        m_dir = self.output_dir / self.dataset_name / str(y) / f"{m:02d}"
                    if m_dir.exists():
                        filtered = _filter_granules_by_time(
                            _list_hdf5_files(m_dir),
                            yr_start,
                            yr_end,
                            after_exclusive=append_after if is_appending else None,
                        )
                        for fp in filtered:
                            g_ts = _parse_imerg_granule_timestamp(fp, fallback_to_header=True)
                            if g_ts is not None:
                                h5_candidates.append((g_ts, fp, run_type, active_dataset))

                # Sort chronologically and pre-deduplicate granule timestamps across months/runs
                h5_candidates.sort(key=lambda item: (item[0], item[1]))
                seen_file_timestamps: Set[pd.Timestamp] = set()
                h5_files_for_year: List[Tuple[pd.Timestamp, str, str, str]] = []
                for g_ts, fp, run_type, ds_name in h5_candidates:
                    if g_ts not in seen_file_timestamps:
                        seen_file_timestamps.add(g_ts)
                        h5_files_for_year.append((g_ts, fp, run_type, ds_name))

                if stage == "compile" and h5_files_for_year:
                    _extend_unique(result.files, [fp for _, fp, _, _ in h5_files_for_year])

                batches_written_to_staging = 0
                resumed_from_staging = False
                staging_preexisting_steps = 0
                staging_cov_resumed: Optional[Any] = None

                try:
                    seen_written_times: Set[pd.Timestamp] = set()
                    if is_appending and y in year_coverage:
                        cov_ts = getattr(year_coverage[y], "timestamps", None)
                        if cov_ts is not None:
                            seen_written_times.update(pd.Timestamp(t) for t in cov_ts)

                    sample_h5_for_staging: Optional[str] = (
                        h5_files_for_year[0][1] if h5_files_for_year else None
                    )
                    if not is_appending and resume and not overwrite and staging_store_path.exists():
                        staging_cov = _inspect_imerg_staging_store(
                            staging_store_path,
                            expected_freq=expected_freq,
                            box=box,
                            variables=variables,
                            harmonize=harmonize,
                            yr_start=yr_start,
                            yr_end=yr_end,
                            sample_h5_path=sample_h5_for_staging,
                        )
                        if staging_cov is not None:
                            staged_times = {pd.Timestamp(t) for t in staging_cov.timestamps}
                            remaining_for_year = [
                                entry for entry in h5_files_for_year if entry[0] not in staged_times
                            ]
                            non_monotonic = any(
                                entry[0] < staging_cov.max_time for entry in remaining_for_year
                            )
                            if non_monotonic:
                                logger.warning(
                                    "Removing non-monotonic IMERG staging store %s and rebuilding from scratch.",
                                    staging_store_path,
                                )
                                shutil.rmtree(staging_store_path, ignore_errors=True)
                            else:
                                seen_written_times.update(staged_times)
                                staging_preexisting_steps = len(staged_times)
                                h5_files_for_year = remaining_for_year
                                resumed_from_staging = True
                                staging_cov_resumed = staging_cov
                                batches_written_to_staging = 1
                                logger.info(
                                    "Resuming IMERG compilation from staging store %s "
                                    "(%d already-compiled step(s), %d remaining granule(s)).",
                                    staging_store_path,
                                    staging_preexisting_steps,
                                    len(h5_files_for_year),
                                )
                        else:
                            logger.warning(
                                "Removing incompatible or corrupted IMERG staging store %s and rebuilding.",
                                staging_store_path,
                            )
                            shutil.rmtree(staging_store_path, ignore_errors=True)

                    if not h5_files_for_year:
                        if resumed_from_staging and staging_store_path.exists() and staging_cov_resumed is not None:
                            staging_deltas, staging_needs_rebuild = compute_missing_zarr_windows(
                                yr_start,
                                yr_end,
                                staging_cov_resumed,
                                freq=expected_freq,
                            )
                            staging_has_gaps = bool(getattr(staging_cov_resumed, "internal_gaps", None))
                            if not staging_deltas and not staging_needs_rebuild and not staging_has_gaps:
                                backup_path: Optional[Path] = None
                                try:
                                    if store_path.exists():
                                        backup_path = zarr_root / f".{y}.{uuid.uuid4().hex}.bak.zarr"
                                        os.replace(store_path, backup_path)
                                    os.replace(staging_store_path, store_path)
                                except BaseException:
                                    if backup_path is not None and backup_path.exists() and not store_path.exists():
                                        try:
                                            os.replace(backup_path, store_path)
                                        except OSError:
                                            pass
                                    raise
                                if backup_path is not None and backup_path.exists():
                                    shutil.rmtree(backup_path, ignore_errors=True)
                                _cleanup_stale_year_zarr_temps(zarr_root, y, include_staging=False)
                                result.zarr_stores.append(str(store_path))
                                cache.save_bytes(zarr_key, str(store_path).encode("utf-8"), suffix=".txt")
                                logger.info("Promoted complete IMERG staging store to: %s", store_path)
                                continue
                            raise FileNotFoundError(
                                f"Incomplete IMERG staging store {staging_store_path} for {y} "
                                f"(missing temporal coverage or internal gaps within "
                                f"{yr_start.isoformat()}..{yr_end.isoformat()}) and no remaining "
                                f"local HDF5 granules found under {raw_root} to complete compilation. "
                                "Staging store preserved for future resume."
                            )
                        if store_path.exists():
                            result.zarr_stores.append(str(store_path))
                            continue
                        if stage == "compile":
                            raise FileNotFoundError(
                                f"No local IMERG HDF5 granules found for {y} within "
                                f"{yr_start.isoformat()}..{yr_end.isoformat()} under {raw_root}. "
                                "Run with stage='download' before stage='compile'."
                            )
                        continue

                    logger.info(
                        "%s %d HDF5 granules into yearly Zarr store: %s",
                        "Appending" if (is_appending or resumed_from_staging) else "Compiling",
                        len(h5_files_for_year),
                        store_path,
                    )

                    wrote_any = resumed_from_staging
                    decode_errors: List[str] = []
                    decode_lock = threading.Lock()
                    total_year_granules = staging_preexisting_steps + len(h5_files_for_year)
                    cumulative_steps_written = staging_preexisting_steps

                    def _item_step_seconds(item_ds_name: str) -> float:
                        ds_upper = item_ds_name.upper()
                        return (
                            86400.0
                            if (
                                "DAY" in ds_upper
                                or ds_upper.endswith("DF")
                                or ds_upper.endswith("DL")
                                or ds_upper.endswith("DE")
                            )
                            else 1800.0
                        )

                    def _decode_item_arrays(
                        item: Tuple[pd.Timestamp, str, str, str],
                    ) -> Optional[_IMERGGranuleArrays]:
                        _g_ts, h5_p, _, item_ds_name = item
                        step_s = _item_step_seconds(item_ds_name)
                        try:
                            payload = _read_hdf5_granule_arrays(
                                h5_p,
                                bbox=box,
                                variables=variables,
                                harmonize=harmonize,
                                step_seconds=step_s,
                            )
                            t_val = parse_utc_naive(payload.timestamp)
                            if t_val < yr_start or t_val > yr_end:
                                return None
                            if append_after is not None and is_appending and t_val <= append_after:
                                return None
                            return payload
                        except Exception as rd_err:
                            logger.warning("Skipping unreadable file %s: %s", h5_p, rd_err)
                            with decode_lock:
                                decode_errors.append(f"{h5_p}: {rd_err}")
                            return None

                    def _decode_item_dataset(
                        item: Tuple[pd.Timestamp, str, str, str],
                    ) -> Optional[xr.Dataset]:
                        _g_ts, h5_p, _, item_ds_name = item
                        step_s = _item_step_seconds(item_ds_name)
                        try:
                            ds_one = _invoke_read_hdf5_granule(
                                h5_p,
                                bbox=box,
                                variables=variables,
                                harmonize=harmonize,
                                step_seconds=step_s,
                                enforce_crs=False,
                            )
                            t_val = parse_utc_naive(ds_one.time.values[0])
                            if t_val < yr_start or t_val > yr_end:
                                ds_one.close()
                                return None
                            if append_after is not None and is_appending and t_val <= append_after:
                                ds_one.close()
                                return None
                            return ds_one
                        except Exception as rd_err:
                            logger.warning("Skipping unreadable file %s: %s", h5_p, rd_err)
                            with decode_lock:
                                decode_errors.append(f"{h5_p}: {rd_err}")
                            return None

                    target_write_path = store_path if is_appending else staging_store_path

                    max_compile_steps = (
                        IMERG_MAX_MONTHLY_DAILY_STEPS
                        if self._expected_cadence() == "1D"
                        else IMERG_MAX_MONTHLY_COMPILE_STEPS
                    )
                    if compile_batch_size is not None:
                        eff_compile_batch_size = max(1, int(compile_batch_size))
                    else:
                        est_n_vars = (
                            len(variables)
                            if variables is not None
                            else _estimate_hdf5_var_count(h5_files_for_year[0][1])
                        )
                        eff_compile_batch_size = compute_imerg_compile_batch_size(
                            bbox=box,
                            time_chunk=time_chunk,
                            n_vars=est_n_vars,
                            avail_mb=avail_mb,
                            max_steps=max_compile_steps,
                            ram_budget_divisor=ram_budget_divisor,
                        )

                    num_batches = (len(h5_files_for_year) + eff_compile_batch_size - 1) // eff_compile_batch_size
                    for batch_idx, batch_start in enumerate(range(0, len(h5_files_for_year), eff_compile_batch_size)):
                        batch_t0 = time.monotonic()
                        batch_items = h5_files_for_year[batch_start : batch_start + eff_compile_batch_size]
                        batch_run_type = batch_items[-1][2]

                        raw_decoded: Any = None
                        payloads: Optional[List[_IMERGGranuleArrays]] = None
                        dsets: Optional[List[xr.Dataset]] = None
                        combined: Optional[xr.Dataset] = None
                        try:
                            if use_numpy_batch:
                                if eff_workers > 1 and len(batch_items) > 1:
                                    with ThreadPoolExecutor(max_workers=min(eff_workers, len(batch_items))) as pool:
                                        raw_decoded = list(pool.map(_decode_item_arrays, batch_items))
                                else:
                                    raw_decoded = [_decode_item_arrays(item) for item in batch_items]

                                payloads = [p for p in raw_decoded if p is not None]
                                del raw_decoded
                                raw_decoded = None

                                if not payloads:
                                    continue

                                combined = _compile_imerg_batch_numpy(
                                    payloads,
                                    harmonize=harmonize,
                                    seen_timestamps=seen_written_times,
                                    yr_start=yr_start,
                                    yr_end=yr_end,
                                    enforce_crs=True,
                                )
                                del payloads
                                payloads = None
                                if combined is None or combined.sizes.get("time", 0) == 0:
                                    continue
                            else:
                                if eff_workers > 1 and len(batch_items) > 1:
                                    with ThreadPoolExecutor(max_workers=min(eff_workers, len(batch_items))) as pool:
                                        raw_decoded = list(pool.map(_decode_item_dataset, batch_items))
                                else:
                                    raw_decoded = [_decode_item_dataset(item) for item in batch_items]

                                dsets = [d for d in raw_decoded if d is not None]
                                del raw_decoded
                                raw_decoded = None

                                if not dsets:
                                    continue

                                combined = xr.concat(
                                    dsets,
                                    dim="time",
                                    data_vars="minimal",
                                    coords="minimal",
                                    compat="override",
                                )
                                for ds_one in dsets:
                                    ds_one.close()
                                del dsets
                                dsets = None

                                _, uniq_idx = np.unique(combined.time.values, return_index=True)
                                if len(uniq_idx) < combined.sizes["time"]:
                                    combined = combined.isel(time=np.sort(uniq_idx))
                                combined = combined.sortby("time").sel(time=slice(yr_start, yr_end))
                                if combined.sizes.get("time", 0) > 0 and seen_written_times:
                                    batch_times = [parse_utc_naive(t) for t in combined.time.values]
                                    keep_idx = [i for i, bt in enumerate(batch_times) if bt not in seen_written_times]
                                    if not keep_idx:
                                        continue
                                    if len(keep_idx) < len(batch_times):
                                        combined = combined.isel(time=keep_idx)
                                if combined.sizes.get("time", 0) == 0:
                                    continue

                                combined = enforce_wgs84_crs(
                                    combined,
                                    standardize_names=False,
                                    wrap_lon_to_180=True,
                                    sort_coords=True,
                                )

                            batch_written_times = [parse_utc_naive(t) for t in combined.time.values]
                            batch_step_count = len(batch_written_times)

                            combined.attrs["source_run"] = batch_run_type
                            combined.attrs["transition_boundary"] = IMERG_TRANSITION_DATE.strftime("%Y-%m-%d")

                            for var in combined.variables:
                                combined[var].encoding.clear()
                                combined[var].attrs.pop("_FillValue", None)
                                combined[var].attrs.pop("missing_value", None)

                            aligned_chunks = _align_chunks_to_dataset(chunks, combined)
                            append_to_zarr(
                                combined,
                                target_write_path,
                                append_dim="time",
                                chunks=aligned_chunks,
                            )
                            wrote_any = True
                            if not is_appending:
                                batches_written_to_staging += 1
                            seen_written_times.update(batch_written_times)
                            cumulative_steps_written += batch_step_count

                            batch_elapsed = time.monotonic() - batch_t0
                            rss_mb = get_process_rss_mb()
                            rss_str = f"RSS={rss_mb:.1f}MB" if rss_mb is not None else "RSS=n/a"
                            pct = (
                                (100.0 * cumulative_steps_written / total_year_granules)
                                if total_year_granules > 0
                                else 100.0
                            )
                            logger.info(
                                "IMERG compile year=%d batch=%d/%d steps=%d cumulative=%d/%d (%.1f%%) "
                                "elapsed=%.2fs %s",
                                y,
                                batch_idx + 1,
                                num_batches,
                                batch_step_count,
                                cumulative_steps_written,
                                total_year_granules,
                                min(100.0, pct),
                                batch_elapsed,
                                rss_str,
                            )
                        finally:
                            if raw_decoded is not None:
                                for item_obj in raw_decoded:
                                    if isinstance(item_obj, xr.Dataset):
                                        try:
                                            item_obj.close()
                                        except Exception:
                                            pass
                                del raw_decoded
                            if dsets is not None:
                                for ds_one in dsets:
                                    try:
                                        ds_one.close()
                                    except Exception:
                                        pass
                                del dsets
                            if payloads is not None:
                                del payloads
                            if combined is not None:
                                try:
                                    combined.close()
                                except Exception:
                                    pass
                                del combined
                            gc.collect()

                    if not wrote_any:
                        if not is_appending and staging_store_path.exists():
                            shutil.rmtree(staging_store_path, ignore_errors=True)
                        if not is_appending or decode_errors:
                            err_detail = decode_errors[0] if decode_errors else "No granules within temporal bounds."
                            raise RuntimeError(
                                f"Failed to compile any IMERG granules for {y}: {err_detail}"
                            )
                        if store_path.exists():
                            result.zarr_stores.append(str(store_path))
                        continue

                    if not is_appending and staging_store_path.exists():
                        backup_path = None
                        try:
                            if store_path.exists():
                                backup_path = zarr_root / f".{y}.{uuid.uuid4().hex}.bak.zarr"
                                os.replace(store_path, backup_path)
                            os.replace(staging_store_path, store_path)
                        except BaseException:
                            if backup_path is not None and backup_path.exists() and not store_path.exists():
                                try:
                                    os.replace(backup_path, store_path)
                                except OSError:
                                    pass
                            raise
                        if backup_path is not None and backup_path.exists():
                            shutil.rmtree(backup_path, ignore_errors=True)
                        _cleanup_stale_year_zarr_temps(zarr_root, y, include_staging=False)

                    result.zarr_stores.append(str(store_path))
                    cache.save_bytes(zarr_key, str(store_path).encode("utf-8"), suffix=".txt")
                    logger.info("Created/updated yearly Zarr store: %s", store_path)

                except Exception as z_err:
                    if not is_appending and staging_store_path.exists():
                        if resume and batches_written_to_staging > 0:
                            logger.info(
                                "Preserving IMERG staging store %s for resume (%d batch(es) written).",
                                staging_store_path,
                                batches_written_to_staging,
                            )
                        else:
                            shutil.rmtree(staging_store_path, ignore_errors=True)
                    err_msg = f"{y}: {z_err}"
                    logger.error("Zarr compilation failure: %s", err_msg)
                    result.zarr_errors.append(err_msg)
                    cache.mark_failed(zarr_key, z_err)

        if not keep_cache:
            cache.cleanup(keep_on_failure=True)

        return result


__all__ = [
    "DEFAULT_DOWNLOAD_MAX_THREADS",
    "DEFAULT_MAX_CONCURRENT_YEARS",
    "DEFAULT_ZARR_CHUNKS",
    "IMERG_CANONICAL_TO_RAW",
    "IMERG_EPOCH",
    "IMERG_FINAL_RUN_NAME",
    "IMERG_LATE_RUN_NAME",
    "IMERG_RAW_TO_CANONICAL",
    "IMERG_RESUME_BBOX_TOLERANCE_DEG",
    "IMERG_SPEC",
    "IMERG_TRANSITION_DATE",
    "IMERG_VARIABLE_CANDIDATES",
    "IMERGExtractor",
    "IMERGResult",
    "WEEKLY_ZARR_CHUNKS",
    "allocate_imerg_year_budget",
    "canonicalize_imerg_variable",
    "compute_imerg_compile_batch_size",
    "harmonize_imerg_dataset",
    "imerg_canonical_to_raw",
    "open_imerg_zarr",
    "resolve_imerg_variables",
]
