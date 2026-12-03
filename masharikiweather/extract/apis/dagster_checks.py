"""
Blocking Dagster Asset Checks for Meteorological Data Quality Gates.

Dynamically constructs blocking ``@dg.asset_check(..., blocking=True)`` gates
with ``dg.AssetCheckSeverity.ERROR`` for every registered MasharikiWeather
source:

1. ``check_schema_and_utc_naive``: Validates tz-naive UTC timestamps/coordinates,
   canonical station columns or gridded spatial dimensions, and WGS 84 (EPSG:4326)
   CRS compliance for gridded datasets.
2. ``check_temporal_boundary_integrity``: Validates that all observation rows or
   gridded time steps reside strictly inside the half-open partition interval
   ``[partition_start, partition_end)``.
3. ``check_physical_unit_bounds_and_sentinels``: Enforces canonical physical
   validity bounds (via ``units.check_physical_bounds``) and zero unmasked
   sentinel leaks (``-9999.9``, ``-9999``, ``-999.9`` via ``units.check_sentinel_values``).
4. ``check_deduplication_and_non_empty``: Enforces non-empty partition payloads
   and zero duplicate ``(time, station_id[, sensor_id])`` keys or duplicate
   gridded ``time`` coordinates.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import dagster as dg
from dagster import AssetCheckExecutionContext
import numpy as np
import pandas as pd
import xarray as xr

from .base import (
    find_spatial_dimensions,
    parse_utc_naive,
    validate_crs_compliance,
)
from .registry import SourceSpec
from .storage import (
    LEGACY_STATION_COLUMN_ALIASES,
    PathResolver,
    _normalize_dataset_tier,
    canonicalize_source_key,
    resolve_data_root,
)
from .units import check_physical_bounds, check_sentinel_values

logger = logging.getLogger("MasharikiWeather.DagsterChecks")

_LEGACY_STATION_ALIAS_SET = frozenset(
    alias for aliases in LEGACY_STATION_COLUMN_ALIASES.values() for alias in aliases
)

_NON_METEOROLOGICAL_COLUMNS = frozenset(
    {
        "time",
        "station_id",
        "sensor_id",
        "station_name",
        "latitude",
        "longitude",
        "elevation",
        "country",
        "network",
        "source",
        "status",
        "crs",
        "spatial_ref",
        "grid_mapping",
    }
)


# =====================================================================
# 1. Pure Standalone Validation Primitives
# =====================================================================


def _extract_dataframe_timestamps(df: pd.DataFrame) -> Tuple[Optional[pd.Index], bool, Optional[str]]:
    """
    Extract timestamp values from a DataFrame and report timezone awareness.

    Returns
    -------
    Tuple[Optional[pd.Index], bool, Optional[str]]
        ``(timestamps_index, is_tz_aware, error_message)``
    """
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index, df.index.tz is not None, None
    if "time" in df.columns:
        col = df["time"]
        if isinstance(col.dtype, pd.DatetimeTZDtype):
            return pd.DatetimeIndex(col), True, None
        if pd.api.types.is_datetime64_any_dtype(col.dtype):
            return pd.DatetimeIndex(col), False, None
        return None, False, f"Column 'time' has non-datetime dtype '{col.dtype}'."
    return None, False, "Tabular dataset lacks both a DatetimeIndex and a 'time' column."


def _extract_dataset_timestamps(ds: xr.Dataset) -> Tuple[Optional[pd.Index], bool, Optional[str]]:
    """
    Extract ``time`` coordinate values from an xarray Dataset and report tz-awareness.

    Returns
    -------
    Tuple[Optional[pd.Index], bool, Optional[str]]
        ``(timestamps_index, is_tz_aware, error_message)``
    """
    if "time" not in ds.coords:
        return None, False, None
    raw = ds.coords["time"].values
    if raw.size == 0:
        return pd.DatetimeIndex([]), False, None
    if np.issubdtype(raw.dtype, np.datetime64):
        return pd.DatetimeIndex(raw), False, None
    # Object array of datetime/Timestamp values may carry tzinfo
    first_non_null = next((v for v in raw.ravel() if v is not None and not pd.isna(v)), None)
    if first_non_null is not None and getattr(first_non_null, "tzinfo", None) is not None:
        return pd.Index(raw), True, None
    try:
        parsed = pd.DatetimeIndex(raw)
        return parsed, parsed.tz is not None, None
    except Exception as exc:
        return None, False, f"Coordinate 'time' could not be parsed as datetime64: {exc}"


def validate_schema_and_utc_naive(
    data: Union[pd.DataFrame, xr.Dataset],
    spec: SourceSpec,
) -> Tuple[bool, Dict[str, Any], str]:
    """
    Validate canonical schema, tz-naive UTC temporal representation, and WGS 84 CRS.

    Mathematical docstring:
    - Tabular input: ``(N_rows, C_cols)`` DataFrame. Verifies tz-naive UTC timestamps
      and either 2-level MultiIndex ``(station_id, parameter)`` or canonical
      ``station_id`` column without legacy aliases.
    - Gridded input: ``(time: T, [level: L], lat: Y, lon: X)`` Dataset. Verifies
      tz-naive UTC ``time`` coordinate, recognized spatial dims, and WGS 84 bounds/CRS.

    Parameters
    ----------
    data : Union[pd.DataFrame, xr.Dataset]
        Materialized partition payload.
    spec : SourceSpec
        Declarative source metadata specification.

    Returns
    -------
    Tuple[bool, Dict[str, Any], str]
        ``(passed, metadata, description)``.
    """
    issues: List[str] = []
    meta: Dict[str, Any] = {"source": spec.name, "modality": spec.modality}

    if isinstance(data, pd.DataFrame):
        ts_idx, is_tz_aware, ts_err = _extract_dataframe_timestamps(data)
        if ts_err:
            issues.append(ts_err)
        if is_tz_aware:
            issues.append("Timestamps are timezone-aware; canonical contract requires tz-naive UTC.")

        if isinstance(data.columns, pd.MultiIndex):
            meta["column_layout"] = "multiindex"
            if data.columns.nlevels != 2:
                issues.append(f"Expected 2-level MultiIndex columns, got {data.columns.nlevels}.")
        else:
            meta["column_layout"] = "flat"
            cols = [str(c) for c in data.columns]
            legacy_present = sorted(c for c in cols if c in _LEGACY_STATION_ALIAS_SET)
            if legacy_present:
                issues.append(
                    f"Legacy station column alias(es) present: {legacy_present}. "
                    "Expected canonical 'station_id', 'latitude', 'longitude', 'elevation'."
                )
            if spec.modality == "station" and "station_id" not in cols:
                issues.append("Station table is missing canonical 'station_id' column.")

        meta["num_rows"] = int(len(data))
        meta["num_columns"] = int(data.shape[1])
        meta["issues"] = issues
        passed = len(issues) == 0
        desc = (
            "Schema and tz-naive UTC checks passed."
            if passed
            else f"Schema/UTC validation failed: {'; '.join(issues)}"
        )
        return passed, meta, desc

    if isinstance(data, xr.Dataset):
        _, is_tz_aware, ts_err = _extract_dataset_timestamps(data)
        if ts_err:
            issues.append(ts_err)
        if is_tz_aware:
            issues.append("Gridded 'time' coordinate is timezone-aware; expected tz-naive UTC.")

        lat_dim, lon_dim = find_spatial_dimensions(data)
        meta["spatial_dims"] = [lat_dim, lon_dim]
        if lat_dim is None or lon_dim is None:
            issues.append("Missing recognized gridded spatial dimensions (lat/latitude and lon/longitude).")
        else:
            crs_res = validate_crs_compliance(data, strict=False)
            meta["crs_compliant"] = bool(crs_res.is_compliant)
            meta["has_grid_mapping"] = bool(crs_res.has_grid_mapping)
            if crs_res.lat_bounds is not None:
                meta["lat_bounds"] = list(crs_res.lat_bounds)
            if crs_res.lon_bounds is not None:
                meta["lon_bounds"] = list(crs_res.lon_bounds)
            if not crs_res.is_compliant:
                issues.extend(crs_res.issues)

        meta["dimensions"] = {str(k): int(v) for k, v in data.sizes.items()}
        meta["issues"] = issues
        passed = len(issues) == 0
        desc = (
            "Gridded schema, tz-naive UTC, and WGS 84 CRS checks passed."
            if passed
            else f"Gridded schema/CRS validation failed: {'; '.join(issues)}"
        )
        return passed, meta, desc

    return (
        False,
        {"source": spec.name, "type": type(data).__name__},
        f"Unsupported payload type {type(data).__name__}; expected DataFrame or xr.Dataset.",
    )


def validate_temporal_boundary_integrity(
    data: Union[pd.DataFrame, xr.Dataset],
    partition_start: Any,
    partition_end: Any,
) -> Tuple[bool, Dict[str, Any], str]:
    """
    Validate that all timestamps lie strictly inside ``[partition_start, partition_end)``.

    Mathematical docstring:
    For every timestamp :math:`t` in payload:
    :math:`t_{\\text{start}} \\le t < t_{\\text{end}}` where both bounds are
    normalized to tz-naive UTC.

    Parameters
    ----------
    data : Union[pd.DataFrame, xr.Dataset]
        Materialized partition payload.
    partition_start : Any
        Inclusive lower temporal boundary (UTC).
    partition_end : Any
        Exclusive upper temporal boundary (UTC).

    Returns
    -------
    Tuple[bool, Dict[str, Any], str]
        ``(passed, metadata, description)``.
    """
    p_start = parse_utc_naive(partition_start)
    p_end = parse_utc_naive(partition_end)

    meta: Dict[str, Any] = {
        "partition_start_utc": p_start.isoformat(),
        "partition_end_exclusive_utc": p_end.isoformat(),
    }

    if isinstance(data, pd.DataFrame):
        ts_idx, is_tz_aware, ts_err = _extract_dataframe_timestamps(data)
    elif isinstance(data, xr.Dataset):
        ts_idx, is_tz_aware, ts_err = _extract_dataset_timestamps(data)
    else:
        return False, meta, f"Unsupported payload type {type(data).__name__}."

    if ts_err:
        return False, meta, ts_err
    if ts_idx is None or len(ts_idx) == 0:
        meta["out_of_bounds_count"] = 0
        return True, meta, "No timestamps present to check against partition bounds."

    if is_tz_aware:
        ts_utc = pd.DatetimeIndex(pd.to_datetime(ts_idx, utc=True)).tz_convert("UTC").tz_localize(None)
    else:
        ts_utc = pd.DatetimeIndex(ts_idx)

    valid_ts = ts_utc[~ts_utc.isna()]
    if len(valid_ts) == 0:
        meta["out_of_bounds_count"] = 0
        return True, meta, "No non-null timestamps present."

    below = int((valid_ts < p_start).sum())
    at_or_above = int((valid_ts >= p_end).sum())
    oob_total = below + at_or_above

    meta["min_timestamp_utc"] = valid_ts.min().isoformat()
    meta["max_timestamp_utc"] = valid_ts.max().isoformat()
    meta["below_start_count"] = below
    meta["at_or_above_end_count"] = at_or_above
    meta["out_of_bounds_count"] = oob_total

    passed = oob_total == 0
    desc = (
        f"All {len(valid_ts)} timestamps lie within [{p_start.isoformat()}, {p_end.isoformat()})."
        if passed
        else (
            f"Detected {oob_total} timestamp(s) outside half-open partition window "
            f"[{p_start.isoformat()}, {p_end.isoformat()}): "
            f"below_start={below}, at_or_above_end={at_or_above}."
        )
    )
    return passed, meta, desc


def validate_physical_unit_bounds_and_sentinels(
    data: Union[pd.DataFrame, xr.Dataset],
    spec: SourceSpec,
) -> Tuple[bool, Dict[str, Any], str]:
    """
    Validate canonical physical bounds and absence of sentinel values across all
    meteorological variables in ``data``.

    Mathematical docstring:
    For each variable :math:`v` with finite values :math:`x_i`:
      - :math:`x_i \\notin \\{-9999.9, -9999.0, -999.9\\}` (within float32 tolerance ``1e-3``)
      - :math:`v_{\\min} \\le x_i \\le v_{\\max}` per ``units.CANONICAL_UNITS``.

    Parameters
    ----------
    data : Union[pd.DataFrame, xr.Dataset]
        Materialized partition payload.
    spec : SourceSpec
        Declarative source metadata specification.

    Returns
    -------
    Tuple[bool, Dict[str, Any], str]
        ``(passed, metadata, description)``.
    """
    violations_by_var: Dict[str, int] = {}
    sentinels_by_var: Dict[str, int] = {}
    checked_vars: List[str] = []

    if isinstance(data, pd.DataFrame):
        for col in data.columns:
            var_name = str(col[-1]) if isinstance(col, tuple) else str(col)
            var_low = var_name.lower()
            if var_low in _NON_METEOROLOGICAL_COLUMNS or var_low.endswith("_quality_flag"):
                continue
            series = data[col]
            if not (
                pd.api.types.is_numeric_dtype(series.dtype)
                or pd.api.types.is_bool_dtype(series.dtype)
            ):
                continue
            if pd.api.types.is_bool_dtype(series.dtype):
                continue
            checked_vars.append(var_name)
            _, sent_cnt = check_sentinel_values(series)
            _, viol_cnt = check_physical_bounds(series, var_name, include_sentinels=True)
            if sent_cnt > 0:
                sentinels_by_var[var_name] = sentinels_by_var.get(var_name, 0) + sent_cnt
            if viol_cnt > 0:
                violations_by_var[var_name] = violations_by_var.get(var_name, 0) + viol_cnt
    elif isinstance(data, xr.Dataset):
        for var_name, da in data.data_vars.items():
            var_str = str(var_name)
            var_low = var_str.lower()
            if var_low in _NON_METEOROLOGICAL_COLUMNS or var_low.endswith("_quality_flag"):
                continue
            if not np.issubdtype(da.dtype, np.number):
                continue
            checked_vars.append(var_str)
            _, sent_cnt = check_sentinel_values(da)
            _, viol_cnt = check_physical_bounds(da, var_str, include_sentinels=True)
            if sent_cnt > 0:
                sentinels_by_var[var_str] = sent_cnt
            if viol_cnt > 0:
                violations_by_var[var_str] = viol_cnt
    else:
        return False, {"source": spec.name}, f"Unsupported payload type {type(data).__name__}."

    total_violations = int(sum(violations_by_var.values()))
    total_sentinels = int(sum(sentinels_by_var.values()))
    passed = total_violations == 0 and total_sentinels == 0
    meta: Dict[str, Any] = {
        "source": spec.name,
        "checked_variables": sorted(set(checked_vars)),
        "total_bound_violations": total_violations,
        "total_sentinel_leaks": total_sentinels,
        "violations_by_variable": violations_by_var,
        "sentinels_by_variable": sentinels_by_var,
    }
    desc = (
        f"Physical bounds and sentinel checks passed across {len(set(checked_vars))} variable(s)."
        if passed
        else (
            f"Physical bounds/sentinel failure: {total_violations} bound violation(s) "
            f"({violations_by_var}), {total_sentinels} sentinel leak(s) ({sentinels_by_var})."
        )
    )
    return passed, meta, desc


def validate_deduplication_and_non_empty(
    data: Union[pd.DataFrame, xr.Dataset],
    spec: SourceSpec,
) -> Tuple[bool, Dict[str, Any], str]:
    """
    Validate that the partition payload is non-empty and free of duplicate keys.

    Mathematical docstring:
    - Tabular input: ``N_rows > 0`` and zero duplicate ``(time, station_id[, sensor_id])``
      rows (or zero duplicate timestamps for MultiIndex tables).
    - Gridded input: ``|data_vars| > 0``, all dimension sizes ``> 0``, and zero
      duplicate ``time`` coordinate entries.

    Parameters
    ----------
    data : Union[pd.DataFrame, xr.Dataset]
        Materialized partition payload.
    spec : SourceSpec
        Declarative source metadata specification.

    Returns
    -------
    Tuple[bool, Dict[str, Any], str]
        ``(passed, metadata, description)``.
    """
    meta: Dict[str, Any] = {"source": spec.name}

    if isinstance(data, pd.DataFrame):
        n_rows = int(len(data))
        meta["num_rows"] = n_rows
        if n_rows == 0 or data.shape[1] == 0:
            meta["duplicate_count"] = 0
            return False, meta, f"Station partition for '{spec.name}' is empty (shape={data.shape})."

        if isinstance(data.columns, pd.MultiIndex):
            dup_count = int(data.index.duplicated().sum())
            key_cols: List[str] = [str(data.index.name or "time")]
        else:
            work = data
            if isinstance(work.index, pd.DatetimeIndex) and "time" not in work.columns:
                work = work.reset_index()
                if work.columns[0] != "time":
                    work = work.rename(columns={work.columns[0]: "time"})
            key_cols = [c for c in ("time", "station_id", "sensor_id") if c in work.columns]
            if key_cols:
                dup_count = int(work.duplicated(subset=key_cols).sum())
            else:
                dup_count = int(work.index.duplicated().sum())

        meta["key_columns"] = key_cols
        meta["duplicate_count"] = dup_count
        passed = dup_count == 0
        desc = (
            f"Non-empty table ({n_rows} rows) with zero duplicate {key_cols} entries."
            if passed
            else f"Detected {dup_count} duplicate key row(s) on {key_cols} in '{spec.name}'."
        )
        return passed, meta, desc

    if isinstance(data, xr.Dataset):
        n_vars = len(data.data_vars)
        sizes = {str(k): int(v) for k, v in data.sizes.items()}
        meta["num_variables"] = n_vars
        meta["dimensions"] = sizes
        if n_vars == 0 or any(sz == 0 for sz in sizes.values()):
            meta["duplicate_time_count"] = 0
            return False, meta, f"Gridded partition for '{spec.name}' is empty (vars={n_vars}, sizes={sizes})."

        dup_time = 0
        if "time" in data.coords:
            dup_time = int(pd.Index(data.coords["time"].values).duplicated().sum())
        meta["duplicate_time_count"] = dup_time
        passed = dup_time == 0
        desc = (
            f"Non-empty gridded dataset ({n_vars} var(s), dims={sizes}) with unique time coordinates."
            if passed
            else f"Detected {dup_time} duplicate 'time' coordinate(s) in '{spec.name}'."
        )
        return passed, meta, desc

    return False, meta, f"Unsupported payload type {type(data).__name__}."


# =====================================================================
# 2. Blocking Asset Check Factory
# =====================================================================


def _resolve_asset_key(asset: Union[dg.AssetKey, dg.AssetsDefinition, Sequence[str], str]) -> dg.AssetKey:
    """Resolve an asset definition or key specification into a ``dg.AssetKey``."""
    if isinstance(asset, dg.AssetKey):
        return asset
    if isinstance(asset, dg.AssetsDefinition):
        return asset.key
    if isinstance(asset, str):
        return dg.AssetKey([asset])
    return dg.AssetKey(list(asset))


def _resolve_check_root_dir(
    context: AssetCheckExecutionContext,
    io_key: str,
    explicit_root: Optional[Union[str, Path]],
) -> Path:
    """Resolve storage root directory from check resources, explicit override, or env/cwd."""
    resources = getattr(context, "resources", None)
    if resources is not None:
        io_res = getattr(resources, io_key, None)
        io_root = getattr(io_res, "root_dir", None) if io_res is not None else None
        if io_root is not None:
            return resolve_data_root(io_root)
    return resolve_data_root(explicit_root)


def _resolve_check_dataset_tier(
    context: AssetCheckExecutionContext,
    source_key: str,
    asset_key: dg.AssetKey,
    explicit_tier: Optional[str] = None,
) -> Optional[str]:
    """Resolve optional dataset tier for a check from explicit override or Dagster run_config."""
    if explicit_tier is not None:
        return _normalize_dataset_tier(explicit_tier)
    if canonicalize_source_key(source_key) != "tahmo":
        return None
    try:
        run_obj = getattr(context, "run", None)
        run_cfg = getattr(run_obj, "run_config", None) if run_obj is not None else None
        ops_cfg = run_cfg.get("ops", {}) if isinstance(run_cfg, dict) else {}
        if isinstance(ops_cfg, dict):
            op_candidates = ("__".join(asset_key.path), asset_key.path[-1], source_key)
            for op_name in op_candidates:
                op_entry = ops_cfg.get(op_name)
                if isinstance(op_entry, dict):
                    ds_val = (op_entry.get("config") or {}).get("dataset")
                    if isinstance(ds_val, str) and ds_val.strip():
                        return _normalize_dataset_tier(ds_val)
    except Exception:
        pass
    return None


def _load_partition_payload_for_check(
    context: AssetCheckExecutionContext,
    spec: SourceSpec,
    asset_key: dg.AssetKey,
    io_key: str,
    explicit_root: Optional[Union[str, Path]],
    dataset_tier: Optional[str] = None,
) -> Tuple[Optional[Union[pd.DataFrame, xr.Dataset]], Path]:
    """Load the persisted partition artifact from disk for data-quality verification."""
    root_dir = _resolve_check_root_dir(context, io_key=io_key, explicit_root=explicit_root)
    resolver = PathResolver(root_dir)
    source_key = asset_key.path[-1]
    partition_key = str(context.partition_key) if getattr(context, "has_partition_key", False) else "all"

    if spec.storage_format == "zarr" or spec.modality == "gridded":
        target = resolver.gridded_partition_path(source_key, partition_key)
        if not target.exists():
            return None, target
        with xr.open_zarr(str(target), chunks={}, consolidated=False) as ds:
            return ds.load(), target

    resolved_tier = _resolve_check_dataset_tier(
        context, source_key, asset_key, explicit_tier=dataset_tier
    )
    if canonicalize_source_key(source_key) == "tahmo":
        tier_order = (
            [resolved_tier] if resolved_tier is not None else ["controlled", "raw"]
        )
        candidates = [
            resolver.obs_partition_path(source_key, partition_key, dataset_tier=t)
            for t in tier_order
        ] + [resolver.obs_partition_path(source_key, partition_key)]
        for cand in candidates:
            if cand.is_file():
                return pd.read_parquet(cand), cand
        return None, candidates[0]

    target = resolver.obs_partition_path(source_key, partition_key)
    if not target.is_file():
        return None, target
    return pd.read_parquet(target), target


def build_source_asset_checks(
    asset: Union[dg.AssetKey, dg.AssetsDefinition],
    spec: SourceSpec,
    *,
    partitions_def: Optional[dg.PartitionsDefinition] = None,
    root_dir: Optional[Union[str, Path]] = None,
    dataset_tier: Optional[str] = None,
) -> List[dg.AssetChecksDefinition]:
    """
    Generate the 4 standard blocking ``@dg.asset_check`` quality gates for a
    registered MasharikiWeather source.

    All generated checks execute with ``blocking=True`` and
    ``severity=dg.AssetCheckSeverity.ERROR`` so any schema, temporal boundary,
    physical bound/sentinel, or deduplication failure automatically halts
    downstream assets.

    Parameters
    ----------
    asset : Union[dg.AssetKey, dg.AssetsDefinition]
        Target asset definition or ``AssetKey`` to attach checks to.
    spec : SourceSpec
        Declarative source metadata specification.
    partitions_def : Optional[dg.PartitionsDefinition], default None
        Optional partition definition matching the target asset. Inferred from
        ``asset.partitions_def`` when ``asset`` is an ``AssetsDefinition``.
    root_dir : Optional[Union[str, Path]], default None
        Optional fallback storage root directory if not provided by the bound
        Dagster IO manager resource.

    Returns
    -------
    List[dg.AssetChecksDefinition]
        Four blocking ``AssetChecksDefinition`` objects.
    """
    asset_key = _resolve_asset_key(asset)
    effective_partitions = (
        partitions_def
        if partitions_def is not None
        else (asset.partitions_def if isinstance(asset, dg.AssetsDefinition) else None)
    )
    io_key = "zarr_io" if (spec.storage_format == "zarr" or spec.modality == "gridded") else "parquet_io"
    check_kwargs: Dict[str, Any] = {
        "asset": asset_key,
        "blocking": True,
        "required_resource_keys": {io_key},
    }
    if effective_partitions is not None:
        check_kwargs["partitions_def"] = effective_partitions

    @dg.asset_check(
        name="check_schema_and_utc_naive",
        description=f"Verify canonical schema, tz-naive UTC timestamps, and WGS 84 CRS for '{spec.name}'.",
        **check_kwargs,
    )
    def check_schema_and_utc_naive(context: AssetCheckExecutionContext) -> dg.AssetCheckResult:
        payload, path = _load_partition_payload_for_check(
            context, spec, asset_key, io_key, root_dir, dataset_tier=dataset_tier
        )
        if payload is None:
            return dg.AssetCheckResult(
                passed=False,
                severity=dg.AssetCheckSeverity.ERROR,
                metadata={"expected_path": str(path)},
                description=f"Persisted partition artifact missing at {path}.",
            )
        passed, meta, desc = validate_schema_and_utc_naive(payload, spec)
        meta["path"] = str(path)
        return dg.AssetCheckResult(
            passed=passed,
            severity=dg.AssetCheckSeverity.ERROR,
            metadata=meta,
            description=desc,
        )

    @dg.asset_check(
        name="check_temporal_boundary_integrity",
        description=f"Verify all timestamps lie strictly within [partition_start, partition_end) for '{spec.name}'.",
        **check_kwargs,
    )
    def check_temporal_boundary_integrity(context: AssetCheckExecutionContext) -> dg.AssetCheckResult:
        payload, path = _load_partition_payload_for_check(
            context, spec, asset_key, io_key, root_dir, dataset_tier=dataset_tier
        )
        if payload is None:
            return dg.AssetCheckResult(
                passed=False,
                severity=dg.AssetCheckSeverity.ERROR,
                metadata={"expected_path": str(path)},
                description=f"Persisted partition artifact missing at {path}.",
            )
        if not getattr(context, "has_partition_key", False):
            return dg.AssetCheckResult(
                passed=True,
                severity=dg.AssetCheckSeverity.ERROR,
                metadata={"path": str(path), "partitioned": False},
                description="Unpartitioned asset; temporal partition boundary check skipped.",
            )
        tw = context.partition_time_window
        passed, meta, desc = validate_temporal_boundary_integrity(payload, tw.start, tw.end)
        meta["path"] = str(path)
        return dg.AssetCheckResult(
            passed=passed,
            severity=dg.AssetCheckSeverity.ERROR,
            metadata=meta,
            description=desc,
        )

    @dg.asset_check(
        name="check_physical_unit_bounds_and_sentinels",
        description=f"Verify physical unit validity bounds and zero sentinel leaks for '{spec.name}'.",
        **check_kwargs,
    )
    def check_physical_unit_bounds_and_sentinels(context: AssetCheckExecutionContext) -> dg.AssetCheckResult:
        payload, path = _load_partition_payload_for_check(
            context, spec, asset_key, io_key, root_dir, dataset_tier=dataset_tier
        )
        if payload is None:
            return dg.AssetCheckResult(
                passed=False,
                severity=dg.AssetCheckSeverity.ERROR,
                metadata={"expected_path": str(path)},
                description=f"Persisted partition artifact missing at {path}.",
            )
        passed, meta, desc = validate_physical_unit_bounds_and_sentinels(payload, spec)
        meta["path"] = str(path)
        return dg.AssetCheckResult(
            passed=passed,
            severity=dg.AssetCheckSeverity.ERROR,
            metadata=meta,
            description=desc,
        )

    @dg.asset_check(
        name="check_deduplication_and_non_empty",
        description=f"Verify non-empty partition payload and zero duplicate keys for '{spec.name}'.",
        **check_kwargs,
    )
    def check_deduplication_and_non_empty(context: AssetCheckExecutionContext) -> dg.AssetCheckResult:
        payload, path = _load_partition_payload_for_check(
            context, spec, asset_key, io_key, root_dir, dataset_tier=dataset_tier
        )
        if payload is None:
            return dg.AssetCheckResult(
                passed=False,
                severity=dg.AssetCheckSeverity.ERROR,
                metadata={"expected_path": str(path)},
                description=f"Persisted partition artifact missing at {path}.",
            )
        passed, meta, desc = validate_deduplication_and_non_empty(payload, spec)
        meta["path"] = str(path)
        return dg.AssetCheckResult(
            passed=passed,
            severity=dg.AssetCheckSeverity.ERROR,
            metadata=meta,
            description=desc,
        )

    return [
        check_schema_and_utc_naive,
        check_temporal_boundary_integrity,
        check_physical_unit_bounds_and_sentinels,
        check_deduplication_and_non_empty,
    ]


__all__: List[str] = [
    "build_source_asset_checks",
    "validate_deduplication_and_non_empty",
    "validate_physical_unit_bounds_and_sentinels",
    "validate_schema_and_utc_naive",
    "validate_temporal_boundary_integrity",
]
