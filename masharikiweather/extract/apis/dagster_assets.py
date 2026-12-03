"""
Registry-Driven Dagster Software-Defined Assets for Weather and Satellite Ingestion.

Implements the parameterized Dagster asset factory backed by
``SourceRegistry``, ``PathResolver``, and ``MetadataCatalogWriter``:

- Stable public ``AssetKey`` constants (``ASSET_KEY_TAHMO``, ``ASSET_KEY_GHCN``,
  ``ASSET_KEY_CDS_INSITU``, ``ASSET_KEY_ERA5``, ``ASSET_KEY_IMERG``) and
  ``get_source_asset_key`` for zero-friction ``dg.Definitions.merge(...)``.
- Parameterized ``build_source_asset(...)`` supporting any built-in or
  third-party plugin source registered via ``@register_source`` or entry points.
- Standardized half-open partition windows ``[start, end)`` converted to
  tz-naive UTC inclusive bounds ``[start, end - 1us]`` with zero overlap.
- Strict exception propagation to ``STANDARD_RETRY_POLICY`` (never silently
  swallowing extraction failures into fabricated data; synthetic placeholders
  require ``MW_ALLOW_SYNTHETIC_FALLBACK=1`` and only apply to ``CredentialsError``).
"""

import inspect
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import dagster as dg
from dagster import AssetExecutionContext
import numpy as np
import pandas as pd
import xarray as xr

from .base import (
    AFRICA_BBOX,
    SpatialBoundingBox,
    enforce_wgs84_crs,
    parse_spatial_bbox,
    parse_utc_naive,
    synthetic_fallback_allowed,
)
from .credentials import CredentialsError
from .registry import SourceRegistry, SourceSpec
from .resilience import SOURCE_MAX_WORKERS_CAPS, _open_zarr_v3_first, clamp_max_workers
from .storage import (
    MetadataCatalogWriter,
    PathResolver,
    canonicalize_station_columns,
    resolve_data_root,
)

logger = logging.getLogger("MasharikiWeather.DagsterAssets")

_UNSET: Any = object()

# =====================================================================
# 1. Stable Public AssetKey Constants, Retry Policies & Config Schema
# =====================================================================

ASSET_KEY_TAHMO: dg.AssetKey = dg.AssetKey(["obs", "tahmo"])
ASSET_KEY_GHCN: dg.AssetKey = dg.AssetKey(["obs", "ghcn"])
ASSET_KEY_CDS_INSITU: dg.AssetKey = dg.AssetKey(["obs", "cds_insitu"])
ASSET_KEY_ERA5: dg.AssetKey = dg.AssetKey(["gridded", "era5"])
ASSET_KEY_IMERG: dg.AssetKey = dg.AssetKey(["gridded", "imerg"])

STANDARD_RETRY_POLICY: dg.RetryPolicy = dg.RetryPolicy(
    max_retries=3,
    delay=5,
    backoff=dg.Backoff.EXPONENTIAL,
    jitter=dg.Jitter.PLUS_MINUS,
)

IMERG_TRANSITION_DATE: pd.Timestamp = pd.Timestamp("2025-10-01", tz="UTC")

EXTRACTION_CONFIG_SCHEMA: Dict[str, Any] = {
    "max_workers": dg.Field(dg.Noneable(int), default_value=None, is_required=False),
    "resume": dg.Field(bool, default_value=True, is_required=False),
    "keep_cache": dg.Field(bool, default_value=False, is_required=False),
    "show_progress": dg.Field(bool, default_value=False, is_required=False),
    "start_date": dg.Field(dg.Noneable(str), default_value=None, is_required=False),
    "end_date": dg.Field(dg.Noneable(str), default_value=None, is_required=False),
    "dataset": dg.Field(dg.Noneable(str), default_value=None, is_required=False),
    "include_quality_flags": dg.Field(bool, default_value=False, is_required=False),
}

# Default monthly partition definitions for primary operational sources
tahmo_partitions: dg.PartitionsDefinition = dg.MonthlyPartitionsDefinition(start_date="2014-01-01")
ghcn_partitions: dg.PartitionsDefinition = dg.MonthlyPartitionsDefinition(start_date="2010-01-01")
cds_insitu_partitions: dg.PartitionsDefinition = dg.MonthlyPartitionsDefinition(start_date="2010-01-01")
era5_partitions: dg.PartitionsDefinition = dg.MonthlyPartitionsDefinition(start_date="2018-01-01")
imerg_partitions: dg.PartitionsDefinition = dg.MonthlyPartitionsDefinition(start_date="2000-06-01")

_DEFAULT_PARTITIONS_BY_SOURCE: Dict[str, dg.PartitionsDefinition] = {
    "tahmo": tahmo_partitions,
    "ghcn": ghcn_partitions,
    "cds_insitu": cds_insitu_partitions,
    "era5": era5_partitions,
    "imerg": imerg_partitions,
}

_BUILTIN_UNCAPPED_WORKER_SOURCES = frozenset({"era5", "imerg"})


def get_source_asset_key(
    source: str,
    asset_key_prefix: Optional[Sequence[str]] = None,
) -> dg.AssetKey:
    """
    Resolve the stable canonical ``dg.AssetKey`` for any registered source.

    Parameters
    ----------
    source : str
        Canonical source name or registered alias (e.g. ``"tahmo"``, ``"ghcnd"``,
        ``"era5"``, or a third-party plugin name).
    asset_key_prefix : Optional[Sequence[str]], default None
        Optional leading key segments prepended ahead of the source's canonical
        ``AssetKey`` (for multi-tenant or namespaced Dagster deployments).

    Returns
    -------
    dg.AssetKey
        Canonical Dagster ``AssetKey`` (e.g., ``AssetKey(["obs", "tahmo"])``).
    """
    spec = SourceRegistry.get(source)
    base_parts = list(spec.resolved_asset_key)
    if asset_key_prefix:
        prefix_parts = [str(p).strip() for p in asset_key_prefix if str(p).strip()]
        return dg.AssetKey(prefix_parts + base_parts)
    return dg.AssetKey(base_parts)


def build_default_partitions_def(spec: SourceSpec) -> Optional[dg.PartitionsDefinition]:
    """
    Construct the default Dagster ``PartitionsDefinition`` for ``spec``.

    Primary built-in sources use their operational monthly definitions; other
    built-in and third-party sources derive partitions from
    ``spec.default_partition_cadence`` and ``spec.partition_start_date``.
    """
    if spec.name in _DEFAULT_PARTITIONS_BY_SOURCE:
        return _DEFAULT_PARTITIONS_BY_SOURCE[spec.name]

    cadence = spec.default_partition_cadence
    start_str = spec.partition_start_date
    if cadence == "unpartitioned":
        return None
    if cadence == "hourly":
        return dg.HourlyPartitionsDefinition(start_date=f"{start_str}-00:00")
    if cadence == "daily":
        return dg.DailyPartitionsDefinition(start_date=start_str)
    if cadence == "yearly":
        start_dt = datetime.fromisoformat(start_str).replace(tzinfo=timezone.utc)
        return dg.TimeWindowPartitionsDefinition(
            cron_schedule="0 0 1 1 *",
            start=start_dt,
            fmt="%Y",
        )
    return dg.MonthlyPartitionsDefinition(start_date=start_str)


# =====================================================================
# 2. Execution Helpers (Config, Workers, Time Bounds, Normalization)
# =====================================================================


def _read_extraction_config(
    context: AssetExecutionContext,
) -> Dict[str, Any]:
    """Extract runtime resilience, worker, and optional unpartitioned date settings from op_config."""
    op_exec_ctx = getattr(context, "op_execution_context", None)
    cfg = (
        getattr(op_exec_ctx, "op_config", None)
        if op_exec_ctx is not None
        else getattr(context, "op_config", None)
    ) or {}
    return {
        "max_workers": cfg.get("max_workers"),
        "resume": bool(cfg.get("resume", True)),
        "keep_cache": bool(cfg.get("keep_cache", False)),
        "show_progress": bool(cfg.get("show_progress", False)),
        "start_date": cfg.get("start_date"),
        "end_date": cfg.get("end_date"),
        "dataset": cfg.get("dataset"),
        "include_quality_flags": bool(cfg.get("include_quality_flags", False)),
    }


def _resolve_effective_workers(spec: SourceSpec, requested_workers: Optional[int]) -> int:
    """
    Clamp requested worker count consistently with ``resilience.SOURCE_MAX_WORKERS_CAPS``
    (TAHMO <= 16, GHCN <= 24, IMERG/ERA5 uncapped) while honoring ``spec.max_workers_cap``
    for custom plugins.
    """
    if spec.name in SOURCE_MAX_WORKERS_CAPS:
        return clamp_max_workers(requested_workers, default=4, source=spec.name)
    if spec.name in _BUILTIN_UNCAPPED_WORKER_SOURCES:
        return clamp_max_workers(requested_workers, default=4, max_cap=None, source=spec.name)
    return clamp_max_workers(
        requested_workers,
        default=4,
        max_cap=spec.max_workers_cap,
        source=spec.name,
    )


def _resolve_partition_bounds(
    context: AssetExecutionContext,
    spec: SourceSpec,
    cfg: Mapping[str, Any],
) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """
    Standardize a Dagster partition window into tz-naive UTC bounds.

    Mathematical docstring:
    Half-open partition window :math:`[t_{\\text{start}}, t_{\\text{end}})` is
    mapped to inclusive extraction interval
    :math:`[t_{\\text{start}}, t_{\\text{end}} - 1\\,\\mu\\text{s}]` so adjacent
    partitions never overlap and all timestamps remain tz-naive UTC.

    Returns
    -------
    Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]
        ``(start_utc_naive, end_inclusive_utc_naive, end_exclusive_utc_naive)``.
    """
    if getattr(context, "has_partition_key", False):
        tw = context.partition_time_window
        start_dt = parse_utc_naive(tw.start)
        end_exclusive = parse_utc_naive(tw.end)
        end_inclusive = end_exclusive - pd.Timedelta(microseconds=1)
        return start_dt, end_inclusive, end_exclusive

    raw_start = cfg.get("start_date") or spec.partition_start_date
    raw_end = cfg.get("end_date") or pd.Timestamp.now("UTC")
    start_dt = parse_utc_naive(raw_start)
    end_inclusive = parse_utc_naive(raw_end)
    end_exclusive = end_inclusive + pd.Timedelta(microseconds=1)
    return start_dt, end_inclusive, end_exclusive


def _resolve_context_root_dir(
    context: AssetExecutionContext,
    io_manager_key: str,
) -> Path:
    """Resolve storage root directory from Dagster resources or ``resolve_data_root``."""
    resources = getattr(context, "resources", None)
    if resources is not None:
        storage_res = getattr(resources, "storage", None)
        if storage_res is not None and hasattr(storage_res, "resolved_root_dir"):
            return Path(storage_res.resolved_root_dir())
        io_res = getattr(resources, io_manager_key, None)
        io_root = getattr(io_res, "root_dir", None) if io_res is not None else None
        if io_root is not None:
            return resolve_data_root(io_root)
    return resolve_data_root(None)


def _filter_supported_kwargs(callable_obj: Any, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter ``candidate_kwargs`` to parameters accepted by ``callable_obj``."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return dict(candidate_kwargs)

    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


def _build_parameters_catalog_rows(spec: SourceSpec) -> List[Dict[str, Any]]:
    """Build canonical parameter catalog rows from ``spec.variables``."""
    rows: List[Dict[str, Any]] = []
    for var_spec in spec.variables.values():
        rows.append(
            {
                "parameter_id": var_spec.canonical_name,
                "parameter": var_spec.canonical_name,
                "standard_name": var_spec.cf_standard_name or var_spec.canonical_name,
                "units": var_spec.canonical_unit,
                "physical_type": var_spec.physical_type,
                "resampling_method": var_spec.aggregation,
                "description": var_spec.description,
                "source": spec.name,
            }
        )
    return rows


def _normalize_tabular_output(
    result: Any,
    spec: SourceSpec,
    start_dt: pd.Timestamp,
    end_exclusive: pd.Timestamp,
) -> Union[pd.DataFrame, Path]:
    """
    Normalize tabular station/point extraction outputs into a canonical tz-naive
    UTC DataFrame (or validated Parquet ``Path``) strictly clipped to
    ``[start_dt, end_exclusive)``.

    Mathematical docstring:
    Input: ``pd.DataFrame``, ``Dict[station_id, pd.DataFrame | Path]``, ``Path``,
           or ``List[Path]``.
    Output: Canonical ``(N_rows, C_cols)`` DataFrame with canonical ``station_id``
            and tz-naive UTC ``time`` in ``[start_dt, end_exclusive)``, or ``Path``.
    """
    if isinstance(result, (str, Path)):
        return Path(result)

    if isinstance(result, list):
        paths = [Path(p) for p in result if isinstance(p, (str, Path)) and Path(p).is_file()]
        if len(paths) == 1:
            return paths[0]
        frames = [pd.read_parquet(p) for p in paths]
        df = pd.concat(frames, axis=0, ignore_index=True) if frames else pd.DataFrame(columns=["time", "station_id"])
    elif isinstance(result, dict):
        frames = []
        for st_code, val in result.items():
            if isinstance(val, pd.DataFrame) and not val.empty:
                part = val.copy()
                if isinstance(part.index, pd.DatetimeIndex):
                    idx_name = part.index.name or "time"
                    part = part.reset_index()
                    if idx_name != "time":
                        part = part.rename(columns={idx_name: "time"})
                part = canonicalize_station_columns(part, warn_legacy=False)
                if "station_id" not in part.columns:
                    part["station_id"] = str(st_code)
                frames.append(part)
            elif isinstance(val, (str, Path)) and Path(val).is_file():
                part = pd.read_parquet(Path(val))
                part = canonicalize_station_columns(part, warn_legacy=False)
                if "station_id" not in part.columns:
                    part["station_id"] = str(st_code)
                frames.append(part)
        if frames:
            df = pd.concat(frames, axis=0, ignore_index=True)
        else:
            df = pd.DataFrame(columns=["time", "station_id"])
    elif isinstance(result, pd.DataFrame):
        df = result.copy()
    else:
        raise TypeError(
            f"Station/point extractor for '{spec.name}' returned unsupported type {type(result).__name__}."
        )

    if df.empty:
        if not isinstance(df.columns, pd.MultiIndex):
            df = canonicalize_station_columns(df, warn_legacy=False)
            if "time" not in df.columns and not isinstance(df.index, pd.DatetimeIndex):
                df["time"] = pd.Series(dtype="datetime64[ns]")
            if spec.modality == "station" and "station_id" not in df.columns:
                df["station_id"] = pd.Series(dtype="object")
        return df

    if isinstance(df.columns, pd.MultiIndex):
        if isinstance(df.index, pd.DatetimeIndex):
            idx = df.index.tz_convert("UTC").tz_localize(None) if df.index.tz is not None else df.index
            df.index = idx
            df.index.name = "time"
            df = df.loc[(df.index >= start_dt) & (df.index < end_exclusive)].sort_index()
        return df

    df = canonicalize_station_columns(df, warn_legacy=False)
    if isinstance(df.index, pd.DatetimeIndex) and "time" not in df.columns:
        idx_name = df.index.name or "time"
        df = df.reset_index()
        if idx_name != "time":
            df = df.rename(columns={idx_name: "time"})

    if "time" in df.columns:
        if isinstance(df["time"].dtype, pd.DatetimeTZDtype):
            df["time"] = df["time"].dt.tz_convert("UTC").dt.tz_localize(None)
        elif not pd.api.types.is_datetime64_any_dtype(df["time"].dtype):
            try:
                parsed = pd.to_datetime(df["time"], utc=True, format="mixed")
            except TypeError:
                parsed = pd.to_datetime(df["time"], utc=True)
            df["time"] = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.loc[(df["time"] >= start_dt) & (df["time"] < end_exclusive)].copy()
        sort_cols = ["time", "station_id"] if "station_id" in df.columns else ["time"]
        df = df.sort_values(sort_cols).reset_index(drop=True)

    return df


def _normalize_gridded_output(
    result: Any,
    spec: SourceSpec,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    end_exclusive: pd.Timestamp,
) -> Union[xr.Dataset, Path]:
    """
    Normalize gridded extraction outputs to a WGS 84 CF-compliant ``xr.Dataset``
    (or Zarr ``Path``) with tz-naive UTC ``time`` strictly within ``[start_dt, end_exclusive)``.

    Mathematical docstring:
    Output tensor shape: ``(time: T, [level: L], lat: Y, lon: X)`` with
    :math:`t \\in [t_{\\text{start}}, t_{\\text{end}})` and EPSG:4326 grid mapping.
    """
    if isinstance(result, (str, Path)):
        return Path(result)
    elif isinstance(result, xr.Dataset):
        ds = result.copy(deep=False)
    elif not isinstance(result, (str, Path)) and hasattr(result, "open") and callable(result.open):
        ds = result.open()
    elif isinstance(result, list):
        paths = [Path(p) for p in result if isinstance(p, (str, Path)) and Path(p).exists()]
        if len(paths) == 1:
            return paths[0]
        if not paths:
            raise ValueError(f"Gridded extractor for '{spec.name}' returned no persisted Zarr paths.")
        datasets: List[xr.Dataset] = []
        try:
            for p in paths:
                datasets.append(_open_zarr_v3_first(p, chunks={}))
            ds = xr.concat(datasets, dim="time", coords="minimal", compat="override")
            prev_close = getattr(ds, "_close", None)

            def _close_concat_sources() -> None:
                try:
                    if callable(prev_close):
                        prev_close()
                finally:
                    for src_ds in datasets:
                        try:
                            src_ds.close()
                        except Exception:
                            pass

            if hasattr(ds, "set_close"):
                ds.set_close(_close_concat_sources)
        except Exception:
            for src_ds in datasets:
                try:
                    src_ds.close()
                except Exception:
                    pass
            raise
    else:
        raise TypeError(
            f"Gridded extractor for '{spec.name}' returned unsupported type {type(result).__name__}."
        )

    if "time" in ds.coords:
        raw_time = ds.coords["time"].values
        if not np.issubdtype(raw_time.dtype, np.datetime64):
            parsed = pd.to_datetime(raw_time, utc=True)
            naive = parsed.tz_convert("UTC").tz_localize(None)
            ds = ds.assign_coords(time=naive.to_numpy(dtype="datetime64[ns]"))
        if ds.sizes.get("time", 0) > 0:
            ds = ds.sortby("time")
            time_idx = pd.DatetimeIndex(ds.coords["time"].values)
            keep_mask = (time_idx >= start_dt) & (time_idx < end_exclusive)
            ds = ds.isel(time=keep_mask)

    ds = enforce_wgs84_crs(ds, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)
    return ds


def _build_synthetic_placeholder(
    spec: SourceSpec,
    bbox: SpatialBoundingBox,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
) -> Union[pd.DataFrame, xr.Dataset]:
    """
    Construct a minimal physically valid tz-naive UTC placeholder ONLY when
    ``MW_ALLOW_SYNTHETIC_FALLBACK=1`` is explicitly enabled in test/demo environments.
    """
    if spec.modality == "gridded" or spec.storage_format == "zarr":
        freq = "30min" if spec.native_resolution == "30min" else "1h"
        times = pd.date_range(start_dt, end_dt, freq=freq)
        if len(times) == 0:
            times = pd.DatetimeIndex([start_dt])
        lats = np.linspace(bbox.lat_min, bbox.lat_max, 4, dtype=np.float32)
        lons = np.linspace(bbox.lon_min, bbox.lon_max, 4, dtype=np.float32)
        shape = (len(times), len(lats), len(lons))
        var_name = (
            "total_precipitation"
            if spec.name == "imerg"
            else (next(iter(spec.variables.keys()), "2m_temperature"))
        )
        fill_val = 0.0 if "precip" in var_name else 20.0
        ds = xr.Dataset(
            data_vars={
                var_name: (["time", "lat", "lon"], np.full(shape, fill_val, dtype=np.float32)),
            },
            coords={"time": times.to_numpy(dtype="datetime64[ns]"), "lat": lats, "lon": lons},
        )
        return enforce_wgs84_crs(ds, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

    return pd.DataFrame(
        {
            "time": pd.DatetimeIndex([start_dt]),
            "station_id": [f"{spec.name.upper()}_SYNTH01"],
            "2m_temperature": [22.0],
            "total_precipitation": [0.0],
        }
    )


# =====================================================================
# 3. Parameterized Registry-Driven Asset Factory
# =====================================================================


def build_source_asset(
    source: Union[str, SourceSpec],
    *,
    partitions_def: Any = _UNSET,
    bbox: Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str] = AFRICA_BBOX,
    variables: Optional[Sequence[str]] = None,
    automation_condition: Optional[dg.AutomationCondition] = None,
    asset_key_prefix: Optional[Sequence[str]] = None,
    backfill_max_partitions_per_run: int = 1,
    retry_policy: Optional[dg.RetryPolicy] = STANDARD_RETRY_POLICY,
    group_name: Optional[str] = None,
    dataset: Optional[str] = None,
) -> dg.AssetsDefinition:
    """
    Build a parameterized Dagster software-defined extraction asset from ``SourceRegistry``.

    Works seamlessly for all built-in MasharikiWeather sources and any third-party
    plugin registered via ``@register_source`` or ``masharikiweather.sources``
    entry points with zero modifications to core Dagster modules.

    Mathematical docstring:
    - Partition temporal window: half-open :math:`[t_{\\text{start}}, t_{\\text{end}})`
      converted to inclusive tz-naive UTC :math:`[t_{\\text{start}}, t_{\\text{end}} - 1\\,\\mu\\text{s}]`.
    - Station/point output: ``(N_rows, C_cols)`` Parquet with canonical ``station_id``.
    - Gridded output: ``(time: T, [level: L], lat: Y, lon: X)`` Zarr v3 in WGS 84.

    Parameters
    ----------
    source : Union[str, SourceSpec]
        Canonical source name, registered alias, or ``SourceSpec`` instance.
    partitions_def : Optional[dg.PartitionsDefinition], optional
        Override partition definition. Omit to derive default from ``SourceSpec``;
        pass ``None`` explicitly to construct an unpartitioned asset.
    bbox : Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str], default AFRICA_BBOX
        Target spatial bounding box for extraction.
    variables : Optional[Sequence[str]], default None
        Optional subset of canonical or provider variable identifiers to extract.
    automation_condition : Optional[dg.AutomationCondition], default None
        Optional declarative automation condition (e.g. ``INGESTION_CRON_CONDITION``).
    asset_key_prefix : Optional[Sequence[str]], default None
        Optional prefix prepended to the asset's canonical ``AssetKey``.
    backfill_max_partitions_per_run : int, default 1
        Maximum partitions processed per backfill run via ``BackfillPolicy.multi_run``.
    retry_policy : Optional[dg.RetryPolicy], default STANDARD_RETRY_POLICY
        Dagster retry policy executed when extraction raises transient errors.
    group_name : Optional[str], default None
        Optional Dagster asset group name.

    Returns
    -------
    dg.AssetsDefinition
        Configured Dagster ``AssetsDefinition``.
    """
    spec: SourceSpec = source if isinstance(source, SourceSpec) else SourceRegistry.get(source)
    parsed_bbox = parse_spatial_bbox(bbox) or AFRICA_BBOX
    effective_partitions = (
        build_default_partitions_def(spec) if partitions_def is _UNSET else partitions_def
    )
    asset_key = get_source_asset_key(spec.name, asset_key_prefix=asset_key_prefix)
    io_manager_key = (
        "zarr_io" if (spec.storage_format == "zarr" or spec.modality == "gridded") else "parquet_io"
    )
    effective_vars = tuple(variables) if variables is not None else None

    asset_decorator_kwargs: Dict[str, Any] = {
        "key": asset_key,
        "partitions_def": effective_partitions,
        "retry_policy": retry_policy,
        "op_tags": {
            "dagster/concurrency_key": spec.concurrency_key,
            "max_concurrency": str(spec.max_concurrency),
        },
        "config_schema": EXTRACTION_CONFIG_SCHEMA,
        "io_manager_key": io_manager_key,
        "group_name": group_name or f"mashariki_{spec.modality}",
        "description": spec.description or f"MasharikiWeather extraction asset for '{spec.name}'.",
    }
    if effective_partitions is not None:
        asset_decorator_kwargs["backfill_policy"] = dg.BackfillPolicy.multi_run(
            max_partitions_per_run=max(1, int(backfill_max_partitions_per_run))
        )
    if automation_condition is not None:
        asset_decorator_kwargs["automation_condition"] = automation_condition

    @dg.asset(**asset_decorator_kwargs)
    def _source_asset(
        context: AssetExecutionContext,
    ) -> Any:
        cfg = _read_extraction_config(context)
        start_dt, end_dt, end_exclusive = _resolve_partition_bounds(context, spec, cfg)
        effective_workers = _resolve_effective_workers(spec, cfg["max_workers"])
        root_dir = _resolve_context_root_dir(context, io_manager_key=io_manager_key)
        resolver = PathResolver(root_dir)
        catalog_writer = MetadataCatalogWriter(path_resolver=resolver)

        effective_dataset: Optional[str] = None
        if spec.name == "tahmo":
            raw_tier = cfg.get("dataset") if cfg.get("dataset") is not None else dataset
            effective_dataset = str(raw_tier or "controlled").strip().lower()
            if effective_dataset not in ("controlled", "raw"):
                raise ValueError(
                    f"TAHMO dataset tier must be 'controlled' or 'raw', received: {raw_tier!r}"
                )
            out_dir = resolver.obs_dir(spec.name, dataset_tier=effective_dataset)
        else:
            out_dir = (
                resolver.gridded_dir(spec.name)
                if (spec.storage_format == "zarr" or spec.modality == "gridded")
                else resolver.obs_dir(spec.name)
            )
        out_dir.mkdir(parents=True, exist_ok=True)

        pk_label = context.partition_key if getattr(context, "has_partition_key", False) else "all"
        context.log.info(
            f"Extracting source '{spec.name}' partition '{pk_label}': "
            f"[{start_dt.isoformat()}, {end_exclusive.isoformat()}) "
            f"(max_workers={effective_workers}, output_dir={out_dir})"
        )

        # Build extractor constructor arguments matched against the class __init__ signature
        extractor_cls = SourceRegistry.resolve_extractor_class(spec.name)
        init_candidates: Dict[str, Any] = {
            "output_dir": out_dir,
            "root_dir": root_dir,
            "max_workers": effective_workers,
        }
        if spec.name == "tahmo" and effective_dataset is not None:
            init_candidates["dataset"] = effective_dataset
            init_candidates["include_quality_flags"] = cfg["include_quality_flags"]

        if spec.name == "imerg":
            transition_naive = parse_utc_naive(IMERG_TRANSITION_DATE)
            if start_dt >= transition_naive:
                init_candidates["dataset_name"] = "GPM_3IMERGHHL"
                context.log.warning(
                    f"Partition '{pk_label}' is on or after {IMERG_TRANSITION_DATE.strftime('%Y-%m-%d')} transition boundary; "
                    "switching from IMERG Final Run (GPM_3IMERGHH) to Late Run (GPM_3IMERGHHL)."
                )
            else:
                init_candidates["dataset_name"] = "GPM_3IMERGHH"

        init_kwargs = _filter_supported_kwargs(extractor_cls.__init__, init_candidates)

        try:
            extractor = extractor_cls(**init_kwargs)

            # Persist canonical station metadata catalogs via MetadataCatalogWriter when available
            if spec.modality == "station":
                if hasattr(extractor, "get_stations") and callable(extractor.get_stations):
                    try:
                        stations_df = extractor.get_stations(bbox=parsed_bbox)
                    except NotImplementedError:
                        stations_df = None
                    if isinstance(stations_df, pd.DataFrame) and not stations_df.empty:
                        catalog_writer.write_installation(
                            spec.name,
                            stations_df,
                            network=spec.name,
                            merge=True,
                        )
                param_rows = _build_parameters_catalog_rows(spec)
                if param_rows:
                    catalog_writer.write_parameters(spec.name, param_rows, merge=True)

            extract_candidates: Dict[str, Any] = {
                "start_date": start_dt,
                "end_date": end_dt,
                "bbox": parsed_bbox,
                "variables": list(effective_vars) if effective_vars is not None else None,
                "max_workers": effective_workers,
                "resume": cfg["resume"],
                "keep_cache": cfg["keep_cache"],
                "show_progress": cfg["show_progress"],
                "harmonize": True,
                "save_parquet": False,
                "save_zarr": False,
                "convert_to_zarr": False,
                "generate_metadata": True,
            }
            if spec.name == "tahmo":
                extract_candidates["include_quality_flags"] = cfg["include_quality_flags"]
            if extract_candidates["variables"] is None:
                extract_candidates.pop("variables")

            extract_kwargs = _filter_supported_kwargs(extractor.extract, extract_candidates)
            raw_result = extractor.extract(**extract_kwargs)

        except CredentialsError as cred_err:
            if synthetic_fallback_allowed():
                context.log.warning(
                    f"Credentials unavailable for '{spec.name}' ({cred_err}) and "
                    "MW_ALLOW_SYNTHETIC_FALLBACK is enabled; returning synthetic placeholder."
                )
                return _build_synthetic_placeholder(spec, parsed_bbox, start_dt, end_dt)
            raise

        if spec.storage_format == "zarr" or spec.modality == "gridded":
            return _normalize_gridded_output(raw_result, spec, start_dt, end_dt, end_exclusive)
        normalized = _normalize_tabular_output(raw_result, spec, start_dt, end_exclusive)
        if spec.name == "tahmo" and effective_dataset is not None and isinstance(normalized, pd.DataFrame):
            normalized.attrs["mw_dataset"] = effective_dataset
            normalized.attrs["mw_include_quality_flags"] = bool(cfg["include_quality_flags"])
        return normalized

    return _source_asset


# =====================================================================
# 4. Default Software-Defined Assets (Backward-Compatible Exports)
# =====================================================================

tahmo_station_observations: dg.AssetsDefinition = build_source_asset(
    "tahmo",
    partitions_def=tahmo_partitions,
)
ghcn_station_observations: dg.AssetsDefinition = build_source_asset(
    "ghcn",
    partitions_def=ghcn_partitions,
)
cds_insitu_observations: dg.AssetsDefinition = build_source_asset(
    "cds_insitu",
    partitions_def=cds_insitu_partitions,
)
era5_gridded_reanalysis: dg.AssetsDefinition = build_source_asset(
    "era5",
    partitions_def=era5_partitions,
)
imerg_satellite_precipitation: dg.AssetsDefinition = build_source_asset(
    "imerg",
    partitions_def=imerg_partitions,
)


__all__: List[str] = [
    "ASSET_KEY_CDS_INSITU",
    "ASSET_KEY_ERA5",
    "ASSET_KEY_GHCN",
    "ASSET_KEY_IMERG",
    "ASSET_KEY_TAHMO",
    "EXTRACTION_CONFIG_SCHEMA",
    "IMERG_TRANSITION_DATE",
    "STANDARD_RETRY_POLICY",
    "build_default_partitions_def",
    "build_source_asset",
    "cds_insitu_observations",
    "cds_insitu_partitions",
    "era5_gridded_reanalysis",
    "era5_partitions",
    "get_source_asset_key",
    "ghcn_partitions",
    "ghcn_station_observations",
    "imerg_partitions",
    "imerg_satellite_precipitation",
    "tahmo_partitions",
    "tahmo_station_observations",
]
