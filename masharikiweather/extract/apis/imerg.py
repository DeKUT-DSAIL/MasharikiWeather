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
import json
import logging
import os
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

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

    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required to validate downloaded IMERG HDF5 granules. Install via 'pip install h5py'."
        ) from exc

    validated: List[str] = []
    for raw_item in downloaded_batch:
        p = Path(raw_item)
        if not p.is_file():
            raise RuntimeError(f"Downloaded IMERG granule path does not exist: {p}")
        if p.stat().st_size <= 0:
            p.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded IMERG granule is empty (0 bytes): {p}")
        if not h5py.is_hdf5(str(p)):
            p.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded IMERG file failed HDF5 header check (corrupt/HTML payload): {p}")
        validated.append(str(p))

    return validated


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
    zarr_stores: List[str] = field(default_factory=list)
    zarr_errors: List[str] = field(default_factory=list)
    harmonize: bool = False
    max_workers: int = 4
    requested_variables: Optional[List[str]] = None

    @property
    def ok(self) -> bool:
        """Return True if extraction succeeded without failed months or zarr compilation errors."""
        return not (self.failed_months or self.zarr_errors)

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

        def _read_one(p: str) -> xr.Dataset:
            return _read_hdf5_granule(
                p,
                bbox=self.bbox,
                variables=variables,
                harmonize=self.harmonize,
            )

        workers = max(1, int(self.max_workers))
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
        _, uniq_idx = np.unique(combined.time.values, return_index=True)
        if len(uniq_idx) < combined.sizes["time"]:
            combined = combined.isel(time=np.sort(uniq_idx))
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


def _read_hdf5_granule(
    path: Union[str, Path],
    bbox: Optional[SpatialBoundingBox] = None,
    variables: Optional[Sequence[str]] = None,
    harmonize: bool = False,
    *,
    step_seconds: float = 1800.0,
) -> xr.Dataset:
    """
    Read a single IMERG HDF5 granule with spatial subsetting, CF time decoding,
    fill/negative masking, WGS 84 CRS enforcement, and optional unit harmonization.

    Mathematical docstring:
    Output tensor shape: (T=1, Lat, Lon)
    where:
      Lat in [bbox.lat_min, bbox.lat_max] sorted ascending
      Lon in [bbox.lon_min, bbox.lon_max] wrapped to [-180, 180] and sorted ascending
      If harmonize=True and mapped to total_precipitation:
        P_mm = (step_seconds / 3600) * R_{mm/h}  (half-hourly: 0.5 * R_{mm/h})
      If harmonize=True and requested as precipitation_rate:
        R_{mm/h} retained in mm h-1.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required to read IMERG granules. Install via 'pip install h5py'.") from exc

    p_str = str(path)
    var_plans: List[Tuple[str, str, bool]] = []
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

        data_vars: Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]] = {}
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
            data_vars[out_var_name] = (dims, arr_f, clean_attrs)

            declared_unit = str(raw_attrs.get("units", "") or "").strip()
            if not declared_unit:
                if out_var_name in _DEFAULT_RATE_RAW_KEYS or raw_key in _DEFAULT_RATE_RAW_KEYS:
                    unit_overrides[out_var_name] = "mm h-1"
                elif out_var_name == "probability_liquid_precipitation" or raw_key == "probabilityLiquidPrecipitation":
                    unit_overrides[out_var_name] = "%"

    ds = xr.Dataset(
        data_vars,
        coords={
            "lat": ("lat", lat_sub),
            "lon": ("lon", lon_sub),
            "time": [np.datetime64(dt.to_pydatetime())],
        },
    )

    ds = enforce_wgs84_crs(
        ds,
        standardize_names=False,
        wrap_lon_to_180=True,
        sort_coords=True,
    )

    if harmonize:
        ds = convert_dataset_units(
            ds,
            unit_map=unit_overrides if unit_overrides else None,
            step_seconds=step_seconds,
        )

    return ds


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
    ) -> Union[IMERGResult, ExtractionEstimate]:
        """
        Execute end-to-end IMERG search, non-interactive download, and Zarr compilation.

        Transitions from Final Run (GPM_3IMERGHH) to Late Run (GPM_3IMERGHHL)
        for queries intersecting or following the November 1, 2025 boundary.

        Mathematical docstring:
        Raw IMERG Rate Variable: 'precipitationCal' / 'precipitation' (mm h-1).
        When harmonize=True and mapped to 'total_precipitation':
          P_mm = 0.5 * R_{mm/h} (half-hourly) or 24.0 * R_{mm/h} (daily).
        When harmonize=True and requested as 'precipitation_rate':
          R_{mm/h} is preserved in mm h-1.
        Output Zarr array shape: (T_time, Lat, Lon) in WGS 84 EPSG:4326.
        """
        box = bbox if bbox is not None else AFRICA_BBOX
        t_range = self.validate_temporal_range(start_date, end_date)
        if variables is not None:
            self.validate_variables(variables, strict=True)
        self.validate_temporal_bounds(t_range, strict=False)
        s_dt = t_range.start.to_pydatetime()
        e_dt = t_range.end.to_pydatetime()
        s_ts = pd.Timestamp(s_dt)
        e_ts = pd.Timestamp(e_dt)

        if dry_run:
            return self.estimate_extraction(
                start_date=start_date,
                end_date=end_date,
                bbox=box,
                variables=variables,
            )

        import earthaccess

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

        result = IMERGResult(
            start_date=s_dt,
            end_date=e_dt,
            bbox=box,
            dataset_name=self.dataset_name,
            raw_dir=raw_root,
            zarr_dir=zarr_root if convert_to_zarr else None,
            harmonize=harmonize,
            max_workers=self.max_workers,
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
                "save_zarr": bool(convert_to_zarr),
            },
            resume=resume,
            overwrite=overwrite,
        )
        rate_limiter = self.create_rate_limiter(requests_per_second=4.0, burst=4)

        expected_freq = self._expected_cadence()
        step_delta = pd.Timedelta(expected_freq)
        step_seconds = self._expected_step_seconds()

        monthly_windows = t_range.split_by_month()
        years_in_range = sorted({w_s.year for w_s, _ in monthly_windows})
        year_append_after: Dict[int, Optional[pd.Timestamp]] = {}
        year_coverage: Dict[int, Any] = {}
        year_skip_download: Set[int] = set()
        year_rebuild: Set[int] = set()

        if convert_to_zarr and resume and not overwrite:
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

        logger.info(
            "Searching IMERG granules for %s (%d monthly window(s))...",
            self.dataset_name,
            len(monthly_windows),
        )

        bbox_tuple = box.to_bbox_tuple()
        discovered_total = 0
        avail_mb = get_available_memory_mb()
        chunks = dict(zarr_chunks or DEFAULT_ZARR_CHUNKS)
        time_chunk = max(1, int(chunks.get("time", DEFAULT_ZARR_CHUNKS["time"])))
        if avail_mb is not None and avail_mb < 8000.0:
            download_batch_size = 24
            compile_batch_size = time_chunk
        else:
            download_batch_size = 48
            compile_batch_size = time_chunk * (2 if time_chunk <= 24 else 1)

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

                    logger.info(
                        "Found %d granules. Downloading to %s in batches of %d...",
                        len(granules),
                        month_dir,
                        download_batch_size,
                    )
                    downloaded_strs: List[str] = []
                    for batch_start in range(0, len(granules), download_batch_size):
                        granule_batch = granules[batch_start : batch_start + download_batch_size]

                        def _do_download_and_validate(b: Sequence[Any] = granule_batch) -> List[str]:
                            with earthaccess_timeout_scope(self.timeout):
                                raw_dl = earthaccess.download(b, str(month_dir))
                            return _validate_downloaded_granules(raw_dl, expected_count=len(b))

                        batch_strs = retry_with_backoff(
                            _do_download_and_validate,
                            max_retries=3,
                            base_delay=1.0,
                            rate_limiter=rate_limiter,
                        )
                        downloaded_strs.extend(batch_strs)
                        result.files.extend(batch_strs)
                        pbar.set_postfix(month=month_key, granules=len(downloaded_strs))
                        pbar.update(len(batch_strs))
                        gc.collect()

                    cache.save_bytes(month_key, json.dumps(downloaded_strs).encode("utf-8"), suffix=".json")

                except Exception as e:
                    logger.error("Download error for %d-%02d (%s): %s", win_start.year, win_start.month, active_dataset, e)
                    result.failed_months.append(f"{win_start.year}-{win_start.month:02d}")
                    cache.mark_failed(month_key, e)

        if convert_to_zarr:
            zarr_root.mkdir(parents=True, exist_ok=True)

            windows_by_year: Dict[int, List[pd.Timestamp]] = {}
            for win_start, _ in monthly_windows:
                windows_by_year.setdefault(win_start.year, []).append(win_start)

            for y, month_starts in sorted(windows_by_year.items()):
                store_path = zarr_root / f"{y}.zarr"
                zarr_key = f"zarr_{y}"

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
                h5_files_for_year: List[Tuple[str, str, str]] = []
                for g_ts, fp, run_type, ds_name in h5_candidates:
                    if g_ts not in seen_file_timestamps:
                        seen_file_timestamps.add(g_ts)
                        h5_files_for_year.append((fp, run_type, ds_name))

                if not h5_files_for_year:
                    if store_path.exists():
                        result.zarr_stores.append(str(store_path))
                    continue

                logger.info(
                    "%s %d HDF5 granules into yearly Zarr store: %s",
                    "Appending" if is_appending else "Compiling",
                    len(h5_files_for_year),
                    store_path,
                )

                tmp_store_path: Optional[Path] = None
                if not is_appending:
                    tmp_store_path = zarr_root / f".{y}.{uuid.uuid4().hex}.tmp.zarr"

                try:
                    wrote_any = False
                    decode_errors: List[str] = []
                    decode_lock = threading.Lock()
                    seen_written_times: Set[pd.Timestamp] = set()
                    if is_appending and y in year_coverage:
                        cov_ts = getattr(year_coverage[y], "timestamps", None)
                        if cov_ts is not None:
                            seen_written_times.update(pd.Timestamp(t) for t in cov_ts)

                    def _decode_item(item: Tuple[str, str, str]) -> Optional[xr.Dataset]:
                        h5_p, _, item_ds_name = item
                        ds_upper = item_ds_name.upper()
                        item_step_seconds = (
                            86400.0
                            if ("DAY" in ds_upper or ds_upper.endswith("DF") or ds_upper.endswith("DL") or ds_upper.endswith("DE"))
                            else 1800.0
                        )
                        try:
                            ds_one = _read_hdf5_granule(
                                h5_p,
                                bbox=box,
                                variables=variables,
                                harmonize=harmonize,
                                step_seconds=item_step_seconds,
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

                    target_write_path = store_path if is_appending else tmp_store_path
                    assert target_write_path is not None

                    num_batches = (len(h5_files_for_year) + compile_batch_size - 1) // compile_batch_size
                    for batch_idx, batch_start in enumerate(range(0, len(h5_files_for_year), compile_batch_size)):
                        batch_items = h5_files_for_year[batch_start : batch_start + compile_batch_size]
                        batch_run_type = batch_items[-1][1]

                        if self.max_workers > 1 and len(batch_items) > 1:
                            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(batch_items))) as pool:
                                raw_decoded = list(pool.map(_decode_item, batch_items))
                        else:
                            raw_decoded = [_decode_item(item) for item in batch_items]

                        dsets = [d for d in raw_decoded if d is not None]
                        if not dsets:
                            continue

                        combined = xr.concat(
                            dsets,
                            dim="time",
                            data_vars="minimal",
                            coords="minimal",
                            compat="override",
                        )
                        _, uniq_idx = np.unique(combined.time.values, return_index=True)
                        if len(uniq_idx) < combined.sizes["time"]:
                            combined = combined.isel(time=np.sort(uniq_idx))
                        combined = combined.sortby("time").sel(time=slice(yr_start, yr_end))
                        if combined.sizes.get("time", 0) > 0 and seen_written_times:
                            batch_times = [parse_utc_naive(t) for t in combined.time.values]
                            keep_idx = [i for i, bt in enumerate(batch_times) if bt not in seen_written_times]
                            if not keep_idx:
                                for ds_one in dsets:
                                    ds_one.close()
                                combined.close()
                                continue
                            if len(keep_idx) < len(batch_times):
                                combined = combined.isel(time=keep_idx)
                        if combined.sizes.get("time", 0) == 0:
                            for ds_one in dsets:
                                ds_one.close()
                            combined.close()
                            continue

                        batch_written_times = [parse_utc_naive(t) for t in combined.time.values]

                        combined.attrs["source_run"] = batch_run_type
                        combined.attrs["transition_boundary"] = IMERG_TRANSITION_DATE.strftime("%Y-%m-%d")

                        for var in combined.variables:
                            combined[var].encoding.clear()
                            combined[var].attrs.pop("_FillValue", None)
                            combined[var].attrs.pop("missing_value", None)

                        aligned_chunks = _align_chunks_to_dataset(chunks, combined)
                        if not is_appending and not wrote_any and num_batches == 1:
                            ds_chunked = combined.chunk(aligned_chunks) if aligned_chunks else combined
                            atomic_write_zarr(
                                ds_chunked,
                                store_path,
                                mode="w",
                                zarr_format=3,
                                consolidated=False,
                            )
                        else:
                            append_to_zarr(
                                combined,
                                target_write_path,
                                append_dim="time",
                                chunks=aligned_chunks,
                            )
                        wrote_any = True
                        seen_written_times.update(batch_written_times)

                        for ds_one in dsets:
                            ds_one.close()
                        combined.close()
                        del dsets, combined
                        gc.collect()

                    if not wrote_any:
                        if tmp_store_path is not None and tmp_store_path.exists():
                            shutil.rmtree(tmp_store_path, ignore_errors=True)
                        if not is_appending or decode_errors:
                            err_detail = decode_errors[0] if decode_errors else "No granules within temporal bounds."
                            raise RuntimeError(
                                f"Failed to compile any IMERG granules for {y}: {err_detail}"
                            )
                        if store_path.exists():
                            result.zarr_stores.append(str(store_path))
                        continue

                    if not is_appending and tmp_store_path is not None and tmp_store_path.exists():
                        backup_path: Optional[Path] = None
                        try:
                            if store_path.exists():
                                backup_path = zarr_root / f".{y}.{uuid.uuid4().hex}.bak.zarr"
                                os.replace(store_path, backup_path)
                            os.replace(tmp_store_path, store_path)
                        except BaseException:
                            if backup_path is not None and backup_path.exists() and not store_path.exists():
                                try:
                                    os.replace(backup_path, store_path)
                                except OSError:
                                    pass
                            raise
                        if backup_path is not None and backup_path.exists():
                            shutil.rmtree(backup_path, ignore_errors=True)

                    result.zarr_stores.append(str(store_path))
                    cache.save_bytes(zarr_key, str(store_path).encode("utf-8"), suffix=".txt")
                    logger.info("Created/updated yearly Zarr store: %s", store_path)

                except Exception as z_err:
                    if tmp_store_path is not None and tmp_store_path.exists():
                        shutil.rmtree(tmp_store_path, ignore_errors=True)
                    err_msg = f"{y}: {z_err}"
                    logger.error("Zarr compilation failure: %s", err_msg)
                    result.zarr_errors.append(err_msg)
                    cache.mark_failed(zarr_key, z_err)

        if not keep_cache:
            cache.cleanup(keep_on_failure=True)

        return result


__all__ = [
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
    "canonicalize_imerg_variable",
    "harmonize_imerg_dataset",
    "imerg_canonical_to_raw",
    "open_imerg_zarr",
    "resolve_imerg_variables",
]
