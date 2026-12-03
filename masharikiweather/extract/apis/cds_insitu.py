"""
Copernicus CDS In-Situ Surface Observations Extraction Engine.

Queries in-situ ground station meteorological observations from the Copernicus
Climate Data Store ('insitu-observations-surface-land').
Handles bounding box subsetting, exact per-year temporal request restricting,
ZIP archive unpacking, byte-string decoding, physical deduplication, unit
harmonization to canonical MasharikiWeather units, metadata catalog separation,
and atomic Parquet persistence.
"""

from __future__ import annotations

import calendar
import logging
import shutil
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from .base import (
    AFRICA_BBOX,
    BaseStationExtractor,
    SpatialBoundingBox,
    parse_date_bounds,
    parse_spatial_bbox,
    parse_utc_naive,
)
from .credentials import CredentialsManager
from .registry import SourceRegistry, register_source
from .resilience import (
    RateLimiter,
    atomic_write_file,
    atomic_write_parquet,
    compute_parameter_hash,
    retry_with_backoff,
    unpack_if_zip,
)
from .storage import MetadataCatalogWriter, PathResolver
from .units import (
    CANONICAL_UNITS,
    canonicalize_variable_name,
    convert_dataframe_units,
    convert_series_units,
    get_aggregation_method,
    resolve_variable_spec,
)

logger = logging.getLogger("MasharikiWeather.CDSInSitu")

DEFAULT_INSITU_VARIABLES: List[str] = [
    "accumulated_precipitation",
    "air_pressure",
    "air_pressure_at_sea_level",
    "air_temperature",
    "dew_point_temperature",
    "fresh_snow",
    "snow_depth",
    "snow_water_equivalent",
    "wind_from_direction",
    "wind_speed",
]

# Bidirectional cross-source variable mapping for Copernicus CDS In-Situ
CDS_INSITU_RAW_TO_CANONICAL: Dict[str, str] = {
    "air_temperature": "2m_temperature",
    "dew_point_temperature": "2m_dewpoint_temperature",
    "accumulated_precipitation": "total_precipitation",
    "wind_speed": "wind_speed",
    "wind_from_direction": "wind_direction",
    "air_pressure": "surface_pressure",
    "air_pressure_at_sea_level": "mean_sea_level_pressure",
    "relative_humidity": "relative_humidity",
    "fresh_snow": "snowfall",
    "snow_depth": "snow_depth",
    "snow_water_equivalent": "snow_water_equivalent",
}

CDS_INSITU_CANONICAL_TO_RAW: Dict[str, str] = {
    v: k for k, v in CDS_INSITU_RAW_TO_CANONICAL.items()
}
CDS_INSITU_CANONICAL_TO_RAW["wind_from_direction"] = "wind_from_direction"

# Native physical units emitted by Copernicus CDS 'insitu-observations-surface-land'
_DEFAULT_CDS_RAW_UNITS: Dict[str, str] = {
    "2m_temperature": "K",
    "air_temperature": "K",
    "2m_dewpoint_temperature": "K",
    "dew_point_temperature": "K",
    "total_precipitation": "m",
    "accumulated_precipitation": "m",
    "snowfall": "m",
    "fresh_snow": "m",
    "snow_depth": "m",
    "snow_water_equivalent": "kg m**-2",
    "surface_pressure": "Pa",
    "air_pressure": "Pa",
    "mean_sea_level_pressure": "Pa",
    "air_pressure_at_sea_level": "Pa",
    "relative_humidity": "%",
    "wind_speed": "m s**-1",
    "wind_direction": "degrees",
    "wind_from_direction": "degrees",
}

# Columns belonging to station metadata, temporal/index identifiers, or QC flags
_METADATA_AND_IDENTIFIER_COLS: Set[str] = {
    "time",
    "station_id",
    "primary_station_id",
    "station_code",
    "station",
    "sensor_id",
    "station_name",
    "name",
    "NAME",
    "latitude",
    "lat",
    "longitude",
    "lon",
    "elevation",
    "height_of_station_above_sea_level",
    "station_elevation",
    "elev",
    "altitude",
    "country",
    "network",
    "source",
    "units",
    "date_time",
    "report_timestamp",
    "observation_time",
    "timestamp",
    "datetime",
    "obs",
    "index",
    "level_0",
    "report_id",
    "observation_id",
    "source_id",
    "data_policy_licence",
}

_METADATA_AND_IDENTIFIER_COLS_LOWER: Set[str] = {
    c.lower() for c in _METADATA_AND_IDENTIFIER_COLS
}

_QC_EXACT_COLS: Set[str] = {
    "quality_flag",
    "report_quality",
    "qc_flag",
}


def _build_default_parameters_catalog() -> List[Dict[str, Any]]:
    """Build canonical parameter metadata entries for all supported CDS In-Situ variables."""
    ordered_canonical = [
        "2m_temperature",
        "2m_dewpoint_temperature",
        "total_precipitation",
        "surface_pressure",
        "mean_sea_level_pressure",
        "relative_humidity",
        "wind_speed",
        "wind_direction",
        "snowfall",
        "snow_depth",
        "snow_water_equivalent",
    ]
    rows: List[Dict[str, Any]] = []
    for cname in ordered_canonical:
        spec = CANONICAL_UNITS[cname]
        rows.append(
            {
                "parameter_id": spec.canonical_name,
                "parameter": spec.canonical_name,
                "canonical_name": spec.canonical_name,
                "standard_name": spec.cf_standard_name or spec.canonical_name,
                "units": spec.canonical_unit,
                "physical_type": spec.physical_type,
                "resampling_method": spec.aggregation,
                "description": spec.description,
                "source": "cds_insitu",
            }
        )
    return rows


DEFAULT_CDS_INSITU_PARAMETERS: List[Dict[str, Any]] = _build_default_parameters_catalog()


def canonicalize_cds_insitu_variable(var: str) -> str:
    """Map raw CDS in-situ variable identifier to canonical descriptive name."""
    cleaned = str(var).strip()
    if cleaned in CDS_INSITU_RAW_TO_CANONICAL:
        return CDS_INSITU_RAW_TO_CANONICAL[cleaned]
    lowered = cleaned.lower()
    if lowered in CDS_INSITU_RAW_TO_CANONICAL:
        return CDS_INSITU_RAW_TO_CANONICAL[lowered]
    return canonicalize_variable_name(cleaned)


def cds_insitu_canonical_to_raw(var: str) -> str:
    """Map canonical descriptive name or alias to raw CDS in-situ parameter string."""
    cleaned = str(var).strip()
    if cleaned in CDS_INSITU_CANONICAL_TO_RAW:
        return CDS_INSITU_CANONICAL_TO_RAW[cleaned]
    canon = canonicalize_variable_name(cleaned)
    return CDS_INSITU_CANONICAL_TO_RAW.get(canon, cleaned)


def _safe_decode_bytes(val: Any) -> Any:
    """Safely decode byte strings or object scalars to stripped UTF-8 strings."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        try:
            return val.decode("utf-8").strip()
        except Exception:
            return bytes(val).decode("utf-8", errors="replace").strip()
    if isinstance(val, str):
        return val.strip()
    return val


def _clean_optional_text(val: Any) -> Optional[str]:
    """Decode text and normalize empty or null-like markers to None."""
    decoded = _safe_decode_bytes(val)
    if decoded is None:
        return None
    try:
        if pd.isna(decoded):
            return None
    except (TypeError, ValueError):
        pass
    text = str(decoded).strip()
    if text.lower() in {"", "nan", "none", "null", "<na>", "nat"}:
        return None
    return text


def _to_utc_naive_series(series: pd.Series) -> pd.Series:
    """
    Parse mixed ISO8601 timezone-aware and naive timestamp values to tz-naive UTC.

    Mathematical docstring:
    Input shape: ``(N_rows,)`` timestamp-like Series.
    Output shape: ``(N_rows,)`` tz-naive UTC datetime Series (invalid values coerced to ``NaT``).
    """
    try:
        parsed = pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None)


def _is_qc_or_metadata_col(col_name: str) -> bool:
    """Return True if column is station metadata, identifier, index artifact, or QC flag."""
    low = col_name.lower()
    if low in _METADATA_AND_IDENTIFIER_COLS_LOWER:
        return True
    if low in _QC_EXACT_COLS:
        return True
    if low in CANONICAL_UNITS or low in CDS_INSITU_RAW_TO_CANONICAL:
        return False
    return (
        low.endswith("_quality_flag")
        or low.endswith("_qc")
        or low.endswith("_qc_flag")
        or low.startswith("quality_")
        or low.startswith("qc_")
    )


def _harmonize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Decode byte-strings and map legacy/provider identity & metadata aliases."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(_safe_decode_bytes)

    col_aliases = {
        "primary_station_id": "station_id",
        "station_code": "station_id",
        "station": "station_id",
        "date_time": "time",
        "report_timestamp": "time",
        "observation_time": "time",
        "timestamp": "time",
        "datetime": "time",
        "height_of_station_above_sea_level": "elevation",
        "station_elevation": "elevation",
        "elev": "elevation",
        "altitude": "elevation",
        "lat": "latitude",
        "lon": "longitude",
        "name": "station_name",
        "NAME": "station_name",
    }
    for old_c, new_c in col_aliases.items():
        if old_c in out.columns:
            if new_c not in out.columns:
                out[new_c] = out[old_c]
            else:
                out[new_c] = out[new_c].where(out[new_c].notna(), out[old_c])

    if "time" in out.columns:
        out["time"] = _to_utc_naive_series(out["time"])
        out = out.dropna(subset=["time"])

    for num_col in ("latitude", "longitude", "elevation"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce").astype("float64")

    return out


def _extract_station_metadata_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract normalized per-station metadata from a harmonized CDS In-Situ DataFrame.

    Unknown ``country`` values remain ``None`` (never defaulted to ``"KE"``) and
    unknown ``elevation`` / coordinates remain ``NaN`` (never defaulted to ``0.0``).

    Mathematical docstring:
    Input shape: ``(N_rows, C_raw)`` containing ``station_id`` and optional metadata columns.
    Output shape: ``(N_unique_stations, 8)`` with canonical installation schema columns.
    """
    if df.empty or "station_id" not in df.columns:
        return pd.DataFrame(
            columns=[
                "station_id",
                "station_name",
                "latitude",
                "longitude",
                "elevation",
                "country",
                "network",
                "source",
            ]
        )

    work = df.copy()
    work["station_id"] = work["station_id"].map(_clean_optional_text)
    work = work[work["station_id"].notna()].copy()
    if work.empty:
        return pd.DataFrame(
            columns=[
                "station_id",
                "station_name",
                "latitude",
                "longitude",
                "elevation",
                "country",
                "network",
                "source",
            ]
        )

    # Collapse per station keeping first non-null value for each metadata attribute
    grouped = work.groupby("station_id", sort=False, as_index=False)
    agg_cols: Dict[str, Any] = {}
    for col in ("station_name", "latitude", "longitude", "elevation", "country"):
        if col in work.columns:
            agg_cols[col] = "first"

    if agg_cols:
        meta = grouped.agg(agg_cols)
    else:
        meta = pd.DataFrame({"station_id": work["station_id"].drop_duplicates().tolist()})

    if "station_name" in meta.columns:
        meta["station_name"] = meta["station_name"].map(_clean_optional_text)
    else:
        meta["station_name"] = None

    for num_col in ("latitude", "longitude", "elevation"):
        if num_col in meta.columns:
            meta[num_col] = pd.to_numeric(meta[num_col], errors="coerce").astype("float64")
        else:
            meta[num_col] = np.nan

    if "country" in meta.columns:
        meta["country"] = meta["country"].map(_clean_optional_text)
    else:
        meta["country"] = None

    meta["network"] = "cds_insitu"
    meta["source"] = "cds_insitu"

    ordered_cols = [
        "station_id",
        "station_name",
        "latitude",
        "longitude",
        "elevation",
        "country",
        "network",
        "source",
    ]
    return meta[ordered_cols].drop_duplicates(subset=["station_id"]).reset_index(drop=True)


def _clip_dataframe_bbox(df: pd.DataFrame, bbox: Optional[SpatialBoundingBox]) -> pd.DataFrame:
    """Filter rows strictly to ``bbox.contains(lat, lon)`` when spatial coordinates exist."""
    if bbox is None or df.empty:
        return df
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return df
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    mask = (
        lat.notna()
        & lon.notna()
        & (lat >= bbox.lat_min)
        & (lat <= bbox.lat_max)
        & (lon >= bbox.lon_min)
        & (lon <= bbox.lon_max)
    )
    return df.loc[mask].copy()


def _circular_mean_deg(series: pd.Series) -> float:
    """Compute circular mean in ``[0, 360)`` degrees, ignoring NaNs."""
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    rad = np.deg2rad(vals % 360.0)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)


def _is_wind_direction_col(col: str) -> bool:
    """Return True when column represents angular wind direction."""
    low = str(col).strip().lower()
    return low in {"wd", "wind_dir", "wind_direction", "wind_from_direction", "wdir"}


def _deduplicate_observations_wide(df: pd.DataFrame, var_cols: Sequence[str]) -> pd.DataFrame:
    """
    Physically deduplicate wide-format observation rows on ``['time', 'station_id']``
    using conservative per-variable aggregation (``sum`` for precipitation/snowfall,
    circular mean for wind direction, ``mean``/``min``/``max`` for intensive state variables).

    Mathematical docstring:
    Input shape: ``(N_rows, len(idx_cols) + C_vars)``
    Output shape: ``(N_unique_idx, len(idx_cols) + C_vars)`` with unique ``idx_cols``.
    """
    if df.empty or not var_cols:
        return df

    idx_cols = [c for c in ("time", "station_id") if c in df.columns]
    if not idx_cols:
        return df

    if not df.duplicated(subset=idx_cols).any():
        return df.sort_values(idx_cols).reset_index(drop=True)

    agg_spec: Dict[str, Any] = {}
    for col in var_cols:
        method = get_aggregation_method(col, default="mean")
        if _is_wind_direction_col(col) or method == "circular_mean":
            agg_spec[col] = _circular_mean_deg
        elif method == "sum":
            agg_spec[col] = lambda s: s.sum(min_count=1)
        elif method in ("min", "max", "mean", "last"):
            agg_spec[col] = method
        else:
            agg_spec[col] = "mean"

    deduped = df.groupby(idx_cols, sort=True, dropna=False, as_index=False).agg(agg_spec)
    return deduped[idx_cols + sorted(var_cols)].sort_values(idx_cols).reset_index(drop=True)


def _convert_long_units(
    df: pd.DataFrame,
    unit_map: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """
    Convert long-format ``observation_value`` rows to canonical units via ``units.py``.

    Unit fallback precedence per row:
    ``row_unit -> unit_map.get(var_str) / unit_map.get(spec.canonical_name) /
    unit_map.get("observation_value") -> _DEFAULT_CDS_RAW_UNITS``.

    Mathematical docstring:
    Input shape: ``(N_long_obs, C_cols)`` with ``observed_variable`` and ``observation_value``.
    Output shape: ``(N_long_obs, C_cols)`` with ``observation_value`` converted to canonical units.
    """
    orig_index = df.index
    out = df.reset_index(drop=True).copy()
    has_units_col = "units" in out.columns
    if has_units_col:
        unit_series = out["units"].map(_clean_optional_text)
    else:
        unit_series = pd.Series([None] * len(out), index=out.index, dtype="object")

    for var_name in out["observed_variable"].dropna().unique():
        var_str = str(var_name)
        spec = resolve_variable_spec(var_str)
        if spec is None:
            continue

        var_mask = out["observed_variable"] == var_name
        mapped_unit: Optional[str] = None
        if unit_map:
            for key in (var_str, spec.canonical_name, "observation_value"):
                cand = _clean_optional_text(unit_map.get(key))
                if cand:
                    mapped_unit = cand
                    break

        default_unit = (
            mapped_unit
            or _DEFAULT_CDS_RAW_UNITS.get(spec.canonical_name)
            or _DEFAULT_CDS_RAW_UNITS.get(var_str)
        )
        effective_units = unit_series.where(unit_series.notna(), default_unit)

        for src_unit in effective_units[var_mask].dropna().unique():
            src_str = str(src_unit)
            sub_mask = var_mask & (effective_units == src_str)
            if not sub_mask.any():
                continue
            converted = convert_series_units(
                out.loc[sub_mask, "observation_value"],
                spec.canonical_name,
                source_unit=src_str,
            )
            out.loc[sub_mask, "observation_value"] = converted.to_numpy(dtype=np.float64)

    out.index = orig_index
    return out


def _pivot_long_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot long-format CDS in-situ records onto ``['time', 'station_id', ...vars]``
    using physical aggregation per variable for duplicate timestamps.

    Mathematical docstring:
    Input shape: ``(N_long_obs, C_raw)`` with ``observed_variable`` and ``observation_value``.
    Output shape: ``(N_station_times, len(idx_cols) + C_vars)`` with unique ``idx_cols``.
    """
    idx_cols = [c for c in ("time", "station_id") if c in df.columns]
    if not idx_cols:
        # Minimal fallback when temporal/station identifiers are absent
        work = df.copy()
        work["_row_id"] = np.arange(len(work))
        piv = work.pivot(index="_row_id", columns="observed_variable", values="observation_value")
        piv = piv.reset_index(drop=True)
        piv.columns.name = None
        return piv[sorted(piv.columns.tolist())]

    work = df.dropna(subset=["observed_variable"]).copy()
    if work.empty:
        return pd.DataFrame(columns=idx_cols)

    work["agg_method"] = work["observed_variable"].map(
        lambda v: "circular_mean" if _is_wind_direction_col(str(v)) else get_aggregation_method(str(v), default="mean")
    )
    aggregated_parts: List[pd.Series] = []
    group_cols = idx_cols + ["observed_variable"]

    for method, part in work.groupby("agg_method", sort=False):
        grp = part.groupby(group_cols, sort=False, dropna=False)["observation_value"]
        if method == "circular_mean":
            agg_s = grp.agg(_circular_mean_deg)
        elif method == "sum":
            agg_s = grp.sum(min_count=1)
        elif method == "min":
            agg_s = grp.min()
        elif method == "max":
            agg_s = grp.max()
        elif method == "last":
            agg_s = grp.last()
        else:
            agg_s = grp.mean()
        aggregated_parts.append(agg_s)

    combined = pd.concat(aggregated_parts)
    # Handle edge case where the same variable appeared across partitions (unlikely)
    if combined.index.duplicated().any():
        combined = combined.groupby(level=list(range(combined.index.nlevels))).mean()

    pivoted = combined.unstack("observed_variable").reset_index()
    pivoted.columns.name = None
    var_cols = sorted([c for c in pivoted.columns if c not in idx_cols])
    ordered = pivoted[idx_cols + var_cols].sort_values(idx_cols).reset_index(drop=True)
    return ordered


def _extract_series_attr_unit(raw_df: pd.DataFrame, col: str) -> Optional[str]:
    """Extract a column unit string from ``raw_df[col].attrs['units']`` (scalar or per-column mapping)."""
    if col not in raw_df.columns:
        return None
    raw_attr = raw_df[col].attrs.get("units")
    if isinstance(raw_attr, Mapping):
        canon = canonicalize_cds_insitu_variable(str(col))
        return _clean_optional_text(raw_attr.get(col) or raw_attr.get(canon))
    return _clean_optional_text(raw_attr)


def _parse_cds_insitu_with_metadata(
    raw_df: pd.DataFrame,
    *,
    harmonize: bool = True,
    filter_quality: bool = False,
    bbox: Optional[SpatialBoundingBox] = None,
    unit_map: Optional[Mapping[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse, clip, unit-harmonize, physically deduplicate, and separate CDS In-Situ
    observations from station metadata and quality-control columns.

    Mathematical docstring:
    Input table shape: ``(N_raw_obs, C_raw)`` along flat index dimension.
    Output tuple:
      - ``obs_df``: shape ``(N_obs_rows, 2 + C_vars)`` with columns
        ``['time', 'station_id', ...canonical_or_raw_vars]`` (metadata and QC excluded).
      - ``meta_df``: shape ``(N_stations, 8)`` with canonical installation metadata.
    """
    empty_meta = pd.DataFrame(
        columns=[
            "station_id",
            "station_name",
            "latitude",
            "longitude",
            "elevation",
            "country",
            "network",
            "source",
        ]
    )
    if raw_df.empty:
        return pd.DataFrame(), empty_meta

    df = _harmonize_raw_columns(raw_df)
    df = _clip_dataframe_bbox(df, bbox)
    if df.empty:
        return pd.DataFrame(), empty_meta

    meta_df = _extract_station_metadata_frame(df)

    # Branch 1: Long format (observed_variable + observation_value)
    if "observed_variable" in df.columns and "observation_value" in df.columns:
        long_unit_map: Dict[str, str] = {}
        if "observation_value" in raw_df.columns:
            obs_raw_attr = raw_df["observation_value"].attrs.get("units")
            if isinstance(obs_raw_attr, Mapping):
                for k, v in obs_raw_attr.items():
                    cleaned_v = _clean_optional_text(v)
                    if cleaned_v:
                        long_unit_map[str(k)] = cleaned_v
            else:
                obs_attr_u = _clean_optional_text(obs_raw_attr)
                if obs_attr_u:
                    long_unit_map["observation_value"] = obs_attr_u
        if unit_map:
            for k, v in unit_map.items():
                cleaned_v = _clean_optional_text(v)
                if cleaned_v:
                    long_unit_map[str(k)] = cleaned_v
        for k, v in list(long_unit_map.items()):
            if k != "observation_value":
                canon_k = canonicalize_cds_insitu_variable(k)
                if canon_k not in long_unit_map:
                    long_unit_map[canon_k] = v

        df["observed_variable"] = df["observed_variable"].map(_clean_optional_text)
        df["observation_value"] = pd.to_numeric(df["observation_value"], errors="coerce").astype("float64")

        if filter_quality and "quality_flag" in df.columns:
            qf_numeric = pd.to_numeric(df["quality_flag"], errors="coerce")
            bad_mask = qf_numeric.isin([1, 2, 3])
            df.loc[bad_mask, "observation_value"] = np.nan

        if harmonize:
            df["observed_variable"] = df["observed_variable"].map(
                lambda v: canonicalize_cds_insitu_variable(v) if v is not None else None
            )
            df = _convert_long_units(df, unit_map=long_unit_map or None)

        obs_df = _pivot_long_observations(df)
        return obs_df, meta_df

    # Branch 2: Wide format
    raw_var_cols = [c for c in df.columns if not _is_qc_or_metadata_col(str(c))]

    effective_unit_map: Dict[str, str] = {}
    for col in raw_var_cols:
        attr_u = _extract_series_attr_unit(raw_df, str(col))
        if attr_u:
            effective_unit_map[str(col)] = attr_u
    if unit_map:
        for k, v in unit_map.items():
            cleaned_v = _clean_optional_text(v)
            if cleaned_v:
                effective_unit_map[str(k)] = cleaned_v

    for col in raw_var_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    if filter_quality:
        if "quality_flag" in df.columns:
            qf_numeric = pd.to_numeric(df["quality_flag"], errors="coerce")
            bad_global = qf_numeric.isin([1, 2, 3])
            for col in raw_var_cols:
                df.loc[bad_global, col] = np.nan

        for col in raw_var_cols:
            for q_candidate in (f"{col}_quality_flag", f"{col}_qc"):
                if q_candidate in df.columns:
                    col_qf = pd.to_numeric(df[q_candidate], errors="coerce")
                    df.loc[col_qf.isin([1, 2, 3]), col] = np.nan

    idx_cols = [c for c in ("time", "station_id") if c in df.columns]
    obs_df = df[idx_cols + raw_var_cols].copy()

    if harmonize:
        rename_vars: Dict[str, str] = {}
        for col in raw_var_cols:
            canon = canonicalize_cds_insitu_variable(str(col))
            if canon != col:
                rename_vars[col] = canon
                if col in effective_unit_map and canon not in effective_unit_map:
                    effective_unit_map[canon] = effective_unit_map[col]
        if rename_vars:
            obs_df = obs_df.rename(columns=rename_vars)
        if obs_df.columns.duplicated().any():
            dedup_cols: Dict[str, Any] = {}
            for col_name in dict.fromkeys(obs_df.columns):
                col_slice = obs_df.loc[:, obs_df.columns == col_name]
                if col_slice.shape[1] == 1:
                    dedup_cols[col_name] = col_slice.iloc[:, 0]
                else:
                    acc = col_slice.iloc[:, 0]
                    for j in range(1, col_slice.shape[1]):
                        acc = acc.combine_first(col_slice.iloc[:, j])
                    dedup_cols[col_name] = acc
            obs_df = pd.DataFrame(dedup_cols, index=obs_df.index)

        final_var_cols = [c for c in obs_df.columns if c not in idx_cols]
        for col in final_var_cols:
            if col not in effective_unit_map:
                default_u = _DEFAULT_CDS_RAW_UNITS.get(col)
                if default_u is not None:
                    effective_unit_map[col] = default_u
        obs_df = convert_dataframe_units(obs_df, unit_map=effective_unit_map)
    else:
        final_var_cols = [c for c in obs_df.columns if c not in idx_cols]

    obs_df = _deduplicate_observations_wide(obs_df, final_var_cols)
    return obs_df, meta_df


def parse_cds_insitu_dataframe(
    raw_df: pd.DataFrame,
    harmonize: bool = True,
    filter_quality: bool = False,
) -> pd.DataFrame:
    """
    Parse, un-nest, unit-harmonize, and pivot a raw Copernicus CDS in-situ table
    into canonical observation columns without leaking station metadata or QC flags.

    Addresses CDS In-Situ structural complexities:
    1. Byte-string Decoding: Decodes binary literals (e.g. b'air_temperature').
    2. Nested Variable Un-nesting: Pivots 'observed_variable' and 'observation_value'
       onto wide-format meteorological columns with physical deduplication.
    3. Temporal Standardization: Normalizes timestamps to tz-naive UTC.
    4. Quality Flag Coercion: Coerces string/byte quality flags numerically prior to masking.
    5. Unit Harmonization: Converts K -> degC and m -> mm via ``units.py``.
    6. Metadata Separation: Excludes ``station_name``, ``latitude``, ``longitude``,
       ``elevation``, ``country``, ``network``, and QC columns from observation columns.

    Mathematical docstring:
    Input table shape: ``(N_raw_obs, C_raw)`` along flat index dimension.
    Output table shape: ``(N_pivoted_records, 2 + C_vars)``
    where columns contain ``['time', 'station_id', ...variables...]``.
    """
    obs_df, _ = _parse_cds_insitu_with_metadata(
        raw_df,
        harmonize=harmonize,
        filter_quality=filter_quality,
    )
    return obs_df


def _parse_cds_insitu_dataset(
    source: Union[str, Path, xr.Dataset],
    harmonize: bool = True,
    filter_quality: bool = False,
    bbox: Optional[SpatialBoundingBox] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse a Copernicus CDS in-situ NetCDF file or ``xarray.Dataset`` into separated
    observation and station metadata DataFrames.

    Mathematical docstring:
    Input: NetCDF dataset with coordinate/index dimension of length ``N_raw_obs``.
    Output: ``(obs_df, meta_df)`` with shapes ``(N_obs, 2 + C_vars)`` and
    ``(N_stations, 8)`` respectively.
    """
    unit_map: Dict[str, str] = {}
    if isinstance(source, xr.Dataset):
        for var_name, da in source.data_vars.items():
            raw_u = da.attrs.get("units")
            if raw_u:
                unit_map[str(var_name)] = str(raw_u)
        df_raw = source.to_dataframe().reset_index()
    else:
        with xr.open_dataset(source) as ds:
            for var_name, da in ds.data_vars.items():
                raw_u = da.attrs.get("units")
                if raw_u:
                    unit_map[str(var_name)] = str(raw_u)
            df_raw = ds.to_dataframe().reset_index()

    return _parse_cds_insitu_with_metadata(
        df_raw,
        harmonize=harmonize,
        filter_quality=filter_quality,
        bbox=bbox,
        unit_map=unit_map,
    )


def _collect_cds_insitu_supported_variables() -> Set[str]:
    """Build complete set of valid raw, canonical, and aliased CDS In-Situ variable names."""
    supported: Set[str] = set(DEFAULT_INSITU_VARIABLES)
    supported.update(CDS_INSITU_RAW_TO_CANONICAL.keys())
    supported.update(CDS_INSITU_RAW_TO_CANONICAL.values())
    spec = SourceRegistry.get("cds_insitu")
    for key, var_spec in spec.variables.items():
        supported.add(key)
        supported.add(var_spec.canonical_name)
        supported.update(var_spec.aliases)
    return supported


@register_source(SourceRegistry.get("cds_insitu"), overwrite=True)
class CDSInSituExtractor(BaseStationExtractor):
    """
    Automated extraction pipeline for Copernicus CDS in-situ surface land observations.
    """

    extractor_name: str = "cds_insitu"
    network_name: str = "cds_insitu"
    modality: Literal["station", "gridded", "point", "static"] = "station"
    supported_variables: Optional[Set[str]] = _collect_cds_insitu_supported_variables()

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        variables: Optional[Sequence[str]] = None,
        dataset_name: str = "insitu-observations-surface-land",
        time_aggregation: str = "daily",
        version: str = "3_0_0",
        cds_key: Optional[str] = None,
        cds_url: Optional[str] = None,
        rc_file: Optional[Union[str, Path]] = None,
        root_dir: Optional[Union[str, Path]] = None,
        max_retries: int = 3,
        requests_per_second: Optional[float] = None,
    ) -> None:
        """Initialize Copernicus CDS in-situ observation extractor and target storage paths."""
        self._path_resolver = PathResolver(root_dir=root_dir)
        if output_dir is not None and str(output_dir).strip():
            self.output_dir = Path(output_dir).expanduser()
        else:
            self.output_dir = self._path_resolver.obs_dir("cds_insitu")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_writer = MetadataCatalogWriter(path_resolver=self._path_resolver)

        self.variables = list(variables if variables is not None else DEFAULT_INSITU_VARIABLES)
        self.dataset_name = dataset_name
        self.time_aggregation = time_aggregation
        self.version = version
        self.cds_key = cds_key
        self.cds_url = cds_url
        self.rc_file = rc_file
        self.max_retries = max(0, int(max_retries))
        self._rate_limiter: Optional[RateLimiter] = (
            RateLimiter(requests_per_second=float(requests_per_second), burst=1)
            if requests_per_second is not None and requests_per_second > 0
            else None
        )
        self._client: Optional[Any] = None

    def get_stations(
        self,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Return discovered CDS In-Situ station metadata from local ``installation.parquet``.

        Mathematical docstring:
        Output shape: ``(N_stations, 8)`` with canonical installation metadata columns.
        """
        candidates = [
            self.output_dir / "metadata" / "installation.parquet",
            self._path_resolver.obs_installation_path("cds_insitu"),
        ]
        inst_path = next((p for p in candidates if p.is_file() and p.stat().st_size > 0), None)
        if inst_path is None:
            return MetadataCatalogWriter.normalize_installation_frame(None, source_key="cds_insitu")

        df = pd.read_parquet(inst_path)
        df = MetadataCatalogWriter.normalize_installation_frame(df, source_key="cds_insitu", network="cds_insitu")
        parsed_bbox = parse_spatial_bbox(bbox) if bbox is not None else None
        return _clip_dataframe_bbox(df, parsed_bbox).reset_index(drop=True)

    def _get_client(self, cds_key: Optional[str] = None, cds_url: Optional[str] = None) -> Any:
        """Lazily initialize cdsapi.Client with discovered credentials."""
        if self._client is None or cds_key or cds_url:
            try:
                import cdsapi
            except ImportError as exc:
                raise ImportError(
                    "cdsapi is required for CDS In-Situ extraction. Install via 'pip install cdsapi'."
                ) from exc
            creds = CredentialsManager.get_cds_credentials(
                key=cds_key or self.cds_key,
                url=cds_url or self.cds_url,
                rc_file=self.rc_file,
            )
            client_kwargs: Dict[str, Any] = {}
            if creds.get("url"):
                client_kwargs["url"] = creds["url"]
            if creds.get("key"):
                client_kwargs["key"] = creds["key"]
            client = cdsapi.Client(**client_kwargs)
            if not cds_key and not cds_url:
                self._client = client
            return client
        return self._client

    @staticmethod
    def _resolve_year_bounds(
        year: int,
        start_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
        end_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
    ) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """Resolve exact tz-naive UTC ``[y_start, y_end]`` bounds clipped to ``year``."""
        jan1 = pd.Timestamp(year, 1, 1, 0, 0, 0)
        dec31 = pd.Timestamp(year, 12, 31, 23, 59, 59, 999999)

        if start_date is not None and end_date is not None:
            s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        elif start_date is not None:
            s_dt = parse_utc_naive(start_date)
            e_dt = dec31
        elif end_date is not None:
            s_dt = jan1
            _, e_dt = parse_date_bounds(end_date, end_date, inclusive_date_only=True)
        else:
            return jan1, dec31

        y_start = max(s_dt, jan1)
        y_end = min(e_dt, dec31)
        if y_start > y_end:
            raise ValueError(
                f"Clipped bounds [{y_start}, {y_end}] are invalid for calendar year {year}."
            )
        return y_start, y_end

    def _build_request_payload(
        self,
        year: int,
        bbox: SpatialBoundingBox,
        variables: Sequence[str],
        data_format: str = "netcdf",
        start_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
        end_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
    ) -> Dict[str, Any]:
        """
        Construct CDS API request payload for in-situ observations restricted to
        the months and days intersecting ``[start_date, end_date]`` within ``year``.
        """
        y_start, y_end = self._resolve_year_bounds(year, start_date=start_date, end_date=end_date)
        months = [str(m).zfill(2) for m in range(y_start.month, y_end.month + 1)]

        needed_days: Set[int] = set()
        for m in range(y_start.month, y_end.month + 1):
            _, max_m_days = calendar.monthrange(year, m)
            d_lo = y_start.day if m == y_start.month else 1
            d_hi = y_end.day if m == y_end.month else max_m_days
            needed_days.update(range(d_lo, d_hi + 1))
        days = [str(d).zfill(2) for d in sorted(needed_days)]

        raw_vars = [cds_insitu_canonical_to_raw(v) for v in variables]
        return {
            "version": self.version,
            "time_aggregation": self.time_aggregation,
            "variable": raw_vars,
            "year": str(year),
            "month": months,
            "day": days,
            "data_format": data_format,
            "area": bbox.to_area_list(),
        }

    def _build_target_paths(
        self,
        year: int,
        bbox: SpatialBoundingBox,
        variables: Sequence[str],
        harmonize: bool,
        filter_quality: bool,
        y_start: pd.Timestamp,
        y_end: pd.Timestamp,
        output_format: str,
    ) -> Tuple[Path, Path]:
        """Construct deterministic parameter-hashed output Parquet and NetCDF paths."""
        agg_tag = str(self.time_aggregation or "daily").strip().lower()
        raw_vars_key = sorted({cds_insitu_canonical_to_raw(v) for v in variables})
        param_hash = compute_parameter_hash(
            {
                "dataset_name": self.dataset_name,
                "time_aggregation": agg_tag,
                "version": self.version,
                "bbox": bbox.to_dict(),
                "variables": raw_vars_key,
                "harmonize": bool(harmonize),
                "filter_quality": bool(filter_quality),
                "start_date": y_start.isoformat(),
                "end_date": y_end.isoformat(),
                "output_format": output_format,
            },
            length=12,
        )
        stem = f"insitu_surface_{agg_tag}_{year}_{param_hash}"
        return self.output_dir / f"{stem}.parquet", self.output_dir / f"{stem}.nc"

    @staticmethod
    def _clip_temporal_bounds(
        df: pd.DataFrame,
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
    ) -> pd.DataFrame:
        """Clip ``df['time']`` inclusively to ``[start_ts, end_ts]``."""
        if df.empty or "time" not in df.columns:
            return df
        times = _to_utc_naive_series(df["time"])
        mask = times.notna() & (times >= start_ts) & (times <= end_ts)
        clipped = df.loc[mask].copy()
        clipped["time"] = times.loc[mask].to_numpy()
        return clipped.reset_index(drop=True)

    @staticmethod
    def _ensure_nonempty_schema(
        obs_df: pd.DataFrame,
        variables: Sequence[str],
        harmonize: bool,
    ) -> pd.DataFrame:
        """Ensure empty clipped observation frames still preserve canonical column schema."""
        if not obs_df.empty and len(obs_df.columns) > 0:
            return obs_df
        var_cols = sorted(
            {
                canonicalize_cds_insitu_variable(v) if harmonize else cds_insitu_canonical_to_raw(v)
                for v in variables
            }
        )
        cols = ["time", "station_id"] + var_cols
        empty_df = pd.DataFrame({c: pd.Series(dtype="float64") for c in var_cols})
        empty_df.insert(0, "station_id", pd.Series(dtype="object"))
        empty_df.insert(0, "time", pd.Series(dtype="datetime64[ns]"))
        return empty_df[cols]

    def _parse_unpacked_files(
        self,
        unpacked_files: Sequence[Path],
        *,
        harmonize: bool,
        filter_quality: bool,
        bbox: SpatialBoundingBox,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Parse one or more unpacked NetCDF or CSV payloads and combine physically."""
        obs_parts: List[pd.DataFrame] = []
        meta_parts: List[pd.DataFrame] = []

        for fpath in unpacked_files:
            suffix = fpath.suffix.lower()
            if suffix in (".csv", ".tsv", ".txt"):
                sep = "\t" if suffix == ".tsv" else ","
                raw_csv = pd.read_csv(fpath, sep=sep)
                o_df, m_df = _parse_cds_insitu_with_metadata(
                    raw_csv,
                    harmonize=harmonize,
                    filter_quality=filter_quality,
                    bbox=bbox,
                )
            else:
                o_df, m_df = _parse_cds_insitu_dataset(
                    fpath,
                    harmonize=harmonize,
                    filter_quality=filter_quality,
                    bbox=bbox,
                )
            if not o_df.empty:
                obs_parts.append(o_df)
            if not m_df.empty:
                meta_parts.append(m_df)

        if obs_parts:
            obs_df = pd.concat(obs_parts, ignore_index=True, sort=False)
            idx_cols = [c for c in ("time", "station_id") if c in obs_df.columns]
            var_cols = [c for c in obs_df.columns if c not in idx_cols]
            obs_df = _deduplicate_observations_wide(obs_df, var_cols)
        else:
            obs_df = pd.DataFrame()

        if meta_parts:
            meta_df = pd.concat(meta_parts, ignore_index=True, sort=False)
            meta_df = MetadataCatalogWriter.normalize_installation_frame(
                meta_df, source_key="cds_insitu", network="cds_insitu"
            )
        else:
            meta_df = MetadataCatalogWriter.normalize_installation_frame(
                None, source_key="cds_insitu", network="cds_insitu"
            )

        return obs_df, meta_df

    def _extract_year(
        self,
        year: int,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Sequence[str]] = None,
        output_format: str = "parquet",
        harmonize: bool = True,
        filter_quality: bool = False,
        cds_key: Optional[str] = None,
        cds_url: Optional[str] = None,
        start_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
        end_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
        save_parquet: bool = True,
        overwrite: bool = False,
    ) -> Union[Path, pd.DataFrame]:
        """
        Download in-situ observations for a single year within clipped bounds,
        unpack ZIP archives, harmonize units, separate metadata, and write Parquet atomically.

        Mathematical docstring:
        Output table schema: ``(N_observations, 2 + C_variables)``
        where columns contain ``['time', 'station_id', ...variables...]``.
        """
        box = parse_spatial_bbox(bbox) if bbox is not None else AFRICA_BBOX
        assert box is not None
        vars_to_fetch = list(variables if variables is not None else self.variables)
        self.validate_variables(vars_to_fetch, strict=True)

        y_start, y_end = self._resolve_year_bounds(year, start_date=start_date, end_date=end_date)
        target_parquet, target_nc = self._build_target_paths(
            year=year,
            bbox=box,
            variables=vars_to_fetch,
            harmonize=harmonize,
            filter_quality=filter_quality,
            y_start=y_start,
            y_end=y_end,
            output_format=output_format,
        )

        if not overwrite:
            if output_format == "parquet" and target_parquet.is_file() and target_parquet.stat().st_size > 0:
                logger.info("File already exists locally: %s", target_parquet)
                if save_parquet:
                    return target_parquet
                cached_df = pd.read_parquet(target_parquet)
                return self._clip_temporal_bounds(cached_df, y_start, y_end)
            if output_format == "netcdf" and target_nc.is_file() and target_nc.stat().st_size > 0:
                logger.info("File already exists locally: %s", target_nc)
                return target_nc

        client = self._get_client(cds_key=cds_key, cds_url=cds_url)
        req = self._build_request_payload(
            year=year,
            bbox=box,
            variables=vars_to_fetch,
            data_format="netcdf",
            start_date=y_start,
            end_date=y_end,
        )

        staging_dir = self.output_dir / f".tmp_cds_insitu_{year}_{uuid.uuid4().hex}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_download = staging_dir / f"download_{year}.nc"

        try:
            logger.info("Requesting CDS in-situ data for year %d (%s to %s)...", year, y_start, y_end)
            retry_with_backoff(
                lambda: client.retrieve(self.dataset_name, req, str(staged_download)),
                max_retries=self.max_retries,
                rate_limiter=self._rate_limiter,
            )

            if not staged_download.is_file() or staged_download.stat().st_size <= 0:
                raise RuntimeError(
                    f"CDS In-Situ download for year {year} produced an empty or missing file."
                )

            unpacked_files = unpack_if_zip(staged_download, dest_dir=staging_dir)
            if not unpacked_files:
                raise RuntimeError(
                    f"CDS In-Situ download for year {year} produced an empty archive."
                )

            if output_format == "netcdf":
                nc_files = [
                    p for p in unpacked_files if p.suffix.lower() in (".nc", ".nc4", ".cdf")
                ]
                selected_nc = nc_files[0] if nc_files else unpacked_files[0]
                if len(nc_files) > 1:
                    datasets: List[xr.Dataset] = []
                    try:
                        for p in nc_files:
                            datasets.append(xr.open_dataset(p))
                        concat_dim: Optional[str] = None
                        for cand_dim in ("obs", "record", "index", "time"):
                            if all(cand_dim in ds.dims for ds in datasets):
                                concat_dim = cand_dim
                                break
                        if concat_dim is None and datasets[0].dims:
                            first_dim = str(next(iter(datasets[0].dims)))
                            if all(first_dim in ds.dims for ds in datasets):
                                concat_dim = first_dim
                        merged = (
                            xr.concat(datasets, dim=concat_dim)
                            if concat_dim is not None
                            else xr.merge(datasets, compat="override")
                        )
                        atomic_write_file(lambda tmp_p: merged.to_netcdf(tmp_p), target_nc)
                    finally:
                        for ds in datasets:
                            ds.close()
                else:
                    atomic_write_file(
                        lambda tmp_p: shutil.copyfile(selected_nc, tmp_p),
                        target_nc,
                    )
                return target_nc

            if output_format != "parquet":
                raise ValueError(f"Unsupported output_format: {output_format!r}")

            obs_df, meta_df = self._parse_unpacked_files(
                unpacked_files,
                harmonize=harmonize,
                filter_quality=filter_quality,
                bbox=box,
            )
            obs_df = self._clip_temporal_bounds(obs_df, y_start, y_end)

            if not meta_df.empty:
                if not obs_df.empty and "station_id" in obs_df.columns:
                    active_ids = set(obs_df["station_id"].dropna().astype(str))
                else:
                    active_ids = set()
                meta_df = meta_df[meta_df["station_id"].isin(active_ids)].reset_index(drop=True)

            obs_df = self._ensure_nonempty_schema(obs_df, vars_to_fetch, harmonize=harmonize)

            self.generate_metadata_catalogs(stations_df=meta_df)

            if save_parquet:
                logger.info("Writing CDS in-situ observations atomically to Parquet: %s", target_parquet)
                atomic_write_parquet(obs_df, target_parquet, index=False)
                return target_parquet
            return obs_df

        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def extract(
        self,
        years: Optional[Union[int, Sequence[int]]] = None,
        start_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
        end_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Sequence[str]] = None,
        output_format: str = "parquet",
        harmonize: bool = True,
        filter_quality: bool = False,
        cds_key: Optional[str] = None,
        cds_url: Optional[str] = None,
        save_parquet: bool = True,
        overwrite: bool = False,
        force: bool = False,
    ) -> Union[List[Path], pd.DataFrame]:
        """
        Execute sequential extraction across specified years or date bounds.

        Mathematical docstring:
        Output:
          - ``save_parquet=True``: List of ``N_years`` Parquet (or NetCDF) ``Path`` objects.
          - ``save_parquet=False``: Combined DataFrame of shape ``(N_obs, 2 + C_vars)``
            with tz-naive UTC ``time`` clipped strictly to ``[start_date, end_date]``.
        """
        if variables is not None:
            self.validate_variables(variables, strict=True)

        effective_overwrite = bool(overwrite or force)

        if start_date is not None and end_date is not None:
            s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
            if years is not None:
                year_list = [years] if isinstance(years, int) else list(years)
                if not year_list:
                    raise ValueError("'years' must not be empty.")
            else:
                year_list = list(range(s_dt.year, e_dt.year + 1))
        elif years is not None:
            year_list = [years] if isinstance(years, int) else list(years)
            if not year_list:
                raise ValueError("'years' must not be empty.")
            years_start = pd.Timestamp(min(year_list), 1, 1, 0, 0, 0)
            years_end = pd.Timestamp(max(year_list), 12, 31, 23, 59, 59, 999999)
            if start_date is not None:
                bound_start = parse_utc_naive(start_date)
                s_dt = max(bound_start, years_start)
                e_dt = years_end
            elif end_date is not None:
                _, bound_end = parse_date_bounds(end_date, end_date, inclusive_date_only=True)
                s_dt = years_start
                e_dt = min(bound_end, years_end)
            else:
                s_dt = years_start
                e_dt = years_end
        elif start_date is not None:
            s_dt, e_dt = parse_date_bounds(start_date, start_date, inclusive_date_only=True)
            year_list = [s_dt.year]
        else:
            raise ValueError("Must provide either 'years' or 'start_date' and 'end_date'.")

        path_results: List[Path] = []
        df_results: List[pd.DataFrame] = []

        for y in year_list:
            y_start = max(s_dt, pd.Timestamp(y, 1, 1, 0, 0, 0))
            y_end = min(e_dt, pd.Timestamp(y, 12, 31, 23, 59, 59, 999999))
            if y_start > y_end:
                continue

            res = self._extract_year(
                year=y,
                bbox=bbox,
                variables=variables,
                output_format=output_format,
                harmonize=harmonize,
                filter_quality=filter_quality,
                cds_key=cds_key,
                cds_url=cds_url,
                start_date=y_start,
                end_date=y_end,
                save_parquet=save_parquet,
                overwrite=effective_overwrite,
            )
            if isinstance(res, Path):
                path_results.append(res)
            else:
                df_results.append(res)

        if save_parquet or output_format == "netcdf":
            return path_results

        if not df_results:
            vars_to_use = list(variables if variables is not None else self.variables)
            return self._ensure_nonempty_schema(pd.DataFrame(), vars_to_use, harmonize=harmonize)

        combined = pd.concat(df_results, ignore_index=True, sort=False)
        combined = self._clip_temporal_bounds(combined, s_dt, e_dt)
        idx_cols = [c for c in ("time", "station_id") if c in combined.columns]
        if idx_cols and not combined.empty:
            combined = combined.sort_values(idx_cols).reset_index(drop=True)
        return combined

    def generate_metadata_catalogs(
        self,
        stations_df: Optional[pd.DataFrame] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Path]:
        """
        Generate standardized metadata catalogs for CDS In-Situ observations via
        ``MetadataCatalogWriter``:
        - installation.parquet: Station inventory (station_id, station_name, latitude,
          longitude, elevation, country, network, source)
        - parameters.parquet: Meteorological parameters registry

        Mathematical docstring:
        Output catalogs:
          installation: ``(N_stations, C_metadata)`` -> ``{meta_dir}/installation.parquet``
          parameters: ``(N_parameters, C_param_info)`` -> ``{meta_dir}/parameters.parquet``
        """
        meta_dir = Path(output_dir).expanduser() if output_dir is not None else (self.output_dir / "metadata")

        clean_stations: Optional[pd.DataFrame] = None
        if stations_df is not None and not stations_df.empty:
            work = _harmonize_raw_columns(stations_df)
            if "station_id" in work.columns:
                clean_stations = _extract_station_metadata_frame(work)
                # Preserve extra metadata columns such as start_date / end_date / sensor_count
                extra_cols = [
                    c for c in ("start_date", "end_date", "sensor_count") if c in work.columns
                ]
                if extra_cols and not clean_stations.empty:
                    extras = work.groupby("station_id", sort=False, as_index=False)[extra_cols].first()
                    clean_stations = clean_stations.merge(extras, on="station_id", how="left")
            else:
                clean_stations = work

        install_path, param_path = self.metadata_writer.write_catalogs(
            "cds_insitu",
            stations_df=clean_stations,
            parameters_df=DEFAULT_CDS_INSITU_PARAMETERS,
            network="cds_insitu",
            merge=True,
            output_dir=meta_dir,
        )

        logger.info(
            "Generated CDS In-Situ metadata catalogs at %s: %s, %s",
            meta_dir,
            install_path.name,
            param_path.name,
        )
        return install_path, param_path
