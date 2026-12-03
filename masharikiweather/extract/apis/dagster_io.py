"""
Dagster Storage Resources and Bidirectional Atomic IO Managers.

Provides production-grade, framework-agnostic Dagster storage primitives:
1. ``MasharikiStorageConfig`` & ``MasharikiStorageResource``: Configurable
   storage resources backed by ``PathResolver`` and ``MetadataCatalogWriter``.
2. ``ParquetStationIOManager``: Atomic Apache Parquet persistence for tabular
   station observations under ``{root}/obs/{canonical_source}/{partition}.parquet``,
   with zero-payload metadata inspection via ``pyarrow.parquet.read_metadata`` and
   bidirectional single-/multi-partition loading returning tz-naive UTC 2-level
   MultiIndex ``(station_id, parameter)`` DataFrames.
3. ``ZarrGriddedIOManager``: Atomic Zarr v3 (``consolidated=False``) persistence
   for gridded atmospheric/satellite datasets under
   ``{root}/gridded/{canonical_source}/{partition}.zarr``, with lazy
   ``xr.open_zarr(..., chunks={})`` single- and multi-partition loading.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import dagster as dg
import numpy as np
import pandas as pd
import xarray as xr

from .resilience import atomic_write_file, atomic_write_parquet, atomic_write_zarr
from .storage import (
    MetadataCatalogWriter,
    PathResolver,
    _normalize_dataset_tier,
    canonicalize_source_key,
    canonicalize_station_columns,
    resolve_data_root,
)
from .units import get_aggregation_method

logger = logging.getLogger("MasharikiWeather.DagsterIO")

_NON_VALUE_STATION_COLUMNS = frozenset(
    {
        "time",
        "station_id",
        "station_name",
        "latitude",
        "longitude",
        "elevation",
        "country",
        "network",
        "source",
        "status",
    }
)


# =====================================================================
# 1. Storage Configuration & Dagster Resource
# =====================================================================


@dataclass(frozen=True)
class MasharikiStorageConfig:
    """
    Immutable storage configuration for MasharikiWeather Dagster pipelines.

    Attributes
    ----------
    root_dir : Optional[str], default None
        Explicit data root directory. When ``None``, resolved via
        ``resolve_data_root`` (``MASHARIKI_DATA_DIR`` -> ``./mashariki-data``).
    parquet_compression : str, default "snappy"
        PyArrow Parquet compression codec.
    zarr_format : int, default 3
        Zarr specification version for gridded writes.
    zarr_consolidated : bool, default False
        Whether to write consolidated Zarr metadata (``False`` recommended for Zarr v3).
    pivot_to_multiindex : bool, default True
        When ``True``, ``ParquetStationIOManager.load_input`` returns canonical
        tz-naive UTC 2-level MultiIndex ``(station_id, parameter)`` DataFrames
        when tabular inputs contain ``time`` and ``station_id``.
    """

    root_dir: Optional[str] = None
    parquet_compression: str = "snappy"
    zarr_format: int = 3
    zarr_consolidated: bool = False
    pivot_to_multiindex: bool = True

    def resolve_root(self) -> Path:
        """Resolve the configured root directory to a filesystem ``Path``."""
        return resolve_data_root(self.root_dir)

    def get_resolver(self) -> PathResolver:
        """Construct a ``PathResolver`` bound to this configuration."""
        return PathResolver(self.root_dir)


class MasharikiStorageResource(dg.ConfigurableResource):
    """
    Dagster ``ConfigurableResource`` exposing ``PathResolver`` and
    ``MetadataCatalogWriter`` to assets, checks, and downstream consumers.
    """

    root_dir: Optional[str] = None
    parquet_compression: str = "snappy"
    zarr_format: int = 3
    zarr_consolidated: bool = False
    pivot_to_multiindex: bool = True

    def get_resolver(self) -> PathResolver:
        """Return a ``PathResolver`` rooted at ``self.root_dir``."""
        return PathResolver(self.root_dir)

    def get_catalog_writer(self) -> MetadataCatalogWriter:
        """Return a ``MetadataCatalogWriter`` sharing this resource's resolver."""
        return MetadataCatalogWriter(path_resolver=self.get_resolver())

    def resolved_root_dir(self) -> Path:
        """Return the resolved filesystem root directory ``Path``."""
        return self.get_resolver().root_dir

    @classmethod
    def from_config(
        cls,
        config: Optional[MasharikiStorageConfig] = None,
    ) -> MasharikiStorageResource:
        """Instantiate a ``MasharikiStorageResource`` from ``MasharikiStorageConfig``."""
        if config is None:
            return cls()
        return cls(
            root_dir=config.root_dir,
            parquet_compression=config.parquet_compression,
            zarr_format=config.zarr_format,
            zarr_consolidated=config.zarr_consolidated,
            pivot_to_multiindex=config.pivot_to_multiindex,
        )


# =====================================================================
# 2. Internal Normalization & Path Helpers
# =====================================================================


def _resolve_source_key_from_context(
    context: Union[dg.OutputContext, dg.InputContext],
) -> str:
    """Resolve canonical source key from the tail segment of ``context.asset_key``."""
    raw_tail = context.asset_key.path[-1]
    return canonicalize_source_key(raw_tail)


def _resolve_dataset_tier(
    context: Union[dg.OutputContext, dg.InputContext],
    source_key: str,
    obj: Any = None,
) -> Optional[str]:
    """
    Resolve an optional dataset tier (e.g. ``'controlled'`` or ``'raw'``) from
    payload attrs, Dagster op config, or asset definition metadata.
    """
    if isinstance(obj, pd.DataFrame):
        attr_tier = obj.attrs.get("mw_dataset")
        if isinstance(attr_tier, str) and attr_tier.strip():
            return _normalize_dataset_tier(attr_tier)

    candidates: List[Any] = []
    for ctx in (context, getattr(context, "upstream_output", None)):
        if ctx is None:
            continue
        try:
            op_exec = getattr(ctx, "op_execution_context", None)
            op_cfg = getattr(op_exec, "op_config", None) if op_exec is not None else None
            if isinstance(op_cfg, dict):
                candidates.append(op_cfg.get("dataset"))
        except Exception:
            pass
        try:
            direct_cfg = getattr(ctx, "op_config", None)
            if isinstance(direct_cfg, dict):
                candidates.append(direct_cfg.get("dataset"))
        except Exception:
            pass
        try:
            def_meta = getattr(ctx, "definition_metadata", None)
            if isinstance(def_meta, dict):
                candidates.append(def_meta.get("dataset"))
        except Exception:
            pass

    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            return _normalize_dataset_tier(cand)

    if source_key == "tahmo":
        return "controlled"
    return None


def _update_tiered_parquet_manifest(
    dest_path: Path,
    *,
    source_key: str,
    dataset_tier: str,
    partition_key: str,
    include_quality_flags: bool = False,
) -> None:
    """Atomically record a Dagster-written partition artifact in ``{dest_path.parent}/manifest.json``."""
    manifest_path = dest_path.parent / "manifest.json"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    existing: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    artifacts: Dict[str, Any] = {}
    if isinstance(existing.get("artifacts"), dict):
        artifacts.update(existing["artifacts"])

    qc_applied = dataset_tier == "controlled"
    artifacts[str(partition_key)] = {
        "filename": dest_path.name,
        "format": "parquet",
        "dataset": dataset_tier,
        "quality_control_applied": qc_applied,
        "include_quality_flags": bool(include_quality_flags),
        "updated_at": now_iso,
    }
    doc: Dict[str, Any] = {
        "schema_version": 1,
        "source": source_key,
        "dataset": dataset_tier,
        "quality_control_applied": qc_applied,
        "include_quality_flags": bool(include_quality_flags),
        "updated_at": now_iso,
        "artifacts": artifacts,
    }
    atomic_write_file(json.dumps(doc, indent=2, sort_keys=True), manifest_path)


def _get_output_partition_key(context: dg.OutputContext) -> str:
    """Return the partition key for an output write, or ``'all'`` when unpartitioned."""
    if getattr(context, "has_partition_key", False):
        return str(context.partition_key)
    if getattr(context, "has_asset_partitions", False):
        keys = list(context.asset_partition_keys)
        if keys:
            return str(keys[0])
    return "all"


def _get_input_partition_keys(context: dg.InputContext) -> List[str]:
    """
    Return all upstream partition keys requested by ``context``.

    Supports unpartitioned reads (``['all']``), single-partition reads, and
    multi-partition reads generated by ``TimeWindowPartitionMapping``.
    """
    if getattr(context, "has_asset_partitions", False):
        try:
            keys = [str(k) for k in context.asset_partition_keys]
            if keys:
                return keys
        except Exception:
            pass
    if getattr(context, "has_partition_key", False):
        return [str(context.partition_key)]
    return ["all"]


def _to_utc_naive_series(series: pd.Series) -> pd.Series:
    """Convert a datetime-like pandas Series to tz-naive UTC without mutating input."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC").dt.tz_localize(None)
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return series.copy()
    try:
        parsed = pd.to_datetime(series, utc=True, format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, utc=True)
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None)


def _to_utc_naive_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Convert a pandas ``DatetimeIndex`` to tz-naive UTC."""
    if index.tz is not None:
        return index.tz_convert("UTC").tz_localize(None)
    return index


def _normalize_station_df_for_write(df: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
    """
    Produce an immutable, canonicalized, tz-naive UTC copy of a station DataFrame
    prior to Parquet serialization.

    Mathematical docstring:
    Input shape: ``(N_rows, C_cols)`` tabular DataFrame (flat or 2-level MultiIndex).
    Output: ``(clean_df, preserve_index)`` of shape ``(N_rows, C_out)`` with
    canonical station identity columns (``station_id``, ``latitude``, ``longitude``,
    ``elevation``) and tz-naive UTC timestamps.
    """
    out = df.copy()

    if isinstance(out.index, pd.DatetimeIndex):
        idx_name = out.index.name or "time"
        out.index = _to_utc_naive_index(out.index)
        out.index.name = idx_name

    if not isinstance(out.columns, pd.MultiIndex):
        out = canonicalize_station_columns(out, warn_legacy=False)
        if "time" in out.columns:
            out["time"] = _to_utc_naive_series(out["time"])

    preserve_index = (
        isinstance(out.index, pd.DatetimeIndex)
        or isinstance(out.columns, pd.MultiIndex)
        or out.index.name is not None
    )
    return out, preserve_index


def _circular_mean_deg(series: pd.Series) -> float:
    """Compute circular mean in ``[0, 360)`` degrees, ignoring NaNs."""
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    rad = np.deg2rad(vals % 360.0)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)


def _is_wind_direction_var(col: str) -> bool:
    """Return True when column represents angular wind direction."""
    low = str(col).strip().lower()
    return low in {"wd", "wind_dir", "wind_direction", "wind_from_direction", "wdir"}


def _pivot_flat_station_frame_to_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a flat long/semi-wide station DataFrame into a canonical tz-naive UTC
    2-level MultiIndex ``(station_id, parameter)`` DataFrame.

    Mathematical docstring:
    Input shape: ``(N_rows, 2 + C_vars)`` with ``time``, ``station_id``, and variable columns.
    Output shape: ``(T_timestamps, N_stations * C_vars)`` indexed by ascending
    tz-naive UTC ``DatetimeIndex(name='time')`` with columns
    ``MultiIndex(names=['station_id', 'parameter'])``.
    """
    work = df.copy()
    if "time" not in work.columns and isinstance(work.index, pd.DatetimeIndex):
        idx_name = work.index.name or "time"
        work = work.reset_index()
        if idx_name != "time":
            work = work.rename(columns={idx_name: "time"})

    if "time" in work.columns:
        work["time"] = _to_utc_naive_series(work["time"])
        work = work.dropna(subset=["time"])

    if work.empty or "time" not in work.columns or "station_id" not in work.columns:
        return pd.DataFrame(
            index=pd.DatetimeIndex([], name="time"),
            columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
        )

    work["station_id"] = work["station_id"].astype(str)
    candidate_vars = [
        c for c in work.columns
        if c not in _NON_VALUE_STATION_COLUMNS and str(c) != "sensor_id"
    ]
    if not candidate_vars:
        return pd.DataFrame(
            index=pd.DatetimeIndex(sorted(work["time"].unique()), name="time"),
            columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
        )

    # Deduplicate (time, station_id) using physically conservative aggregation
    if work.duplicated(subset=["time", "station_id"]).any():
        agg_map: Dict[str, Any] = {}
        for col in candidate_vars:
            col_str = str(col)
            method = get_aggregation_method(col_str, default="mean")
            if _is_wind_direction_var(col_str) or method == "circular_mean":
                agg_map[col] = _circular_mean_deg
            elif method == "sum":
                agg_map[col] = lambda s: s.sum(min_count=1)
            elif method in ("min", "max", "mean", "last"):
                agg_map[col] = method
            else:
                agg_map[col] = "mean"
        work = work.groupby(["time", "station_id"], sort=True, as_index=False).agg(agg_map)

    pivoted = work.pivot(index="time", columns="station_id", values=candidate_vars)
    if isinstance(pivoted.columns, pd.MultiIndex):
        # Swap levels from (parameter, station_id) -> (station_id, parameter)
        pivoted.columns = pivoted.columns.swaplevel(0, 1)
        pivoted.columns.names = ["station_id", "parameter"]
        pivoted = pivoted.sort_index(axis=1)
    pivoted.index = _to_utc_naive_index(pd.DatetimeIndex(pivoted.index))
    pivoted.index.name = "time"
    return pivoted.sort_index()


def _atomic_copy_zarr_dir(src_path: Path, dest_path: Path) -> Path:
    """Atomically copy an existing Zarr directory into ``dest_path`` with rollback."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.parent / f"{dest_path.name}.{uuid.uuid4().hex}.tmp.zarr"
    backup_path: Optional[Path] = None
    try:
        shutil.copytree(src_path, tmp_path)
        if dest_path.exists():
            backup_path = dest_path.parent / f"{dest_path.name}.{uuid.uuid4().hex}.bak.zarr"
            os.replace(dest_path, backup_path)
        try:
            os.replace(tmp_path, dest_path)
        except BaseException:
            if backup_path is not None and backup_path.exists() and not dest_path.exists():
                try:
                    os.replace(backup_path, dest_path)
                except OSError:
                    pass
            raise
        if backup_path is not None and backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)
    except BaseException:
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)
        raise
    return dest_path


def _read_parquet_metadata_zero_copy(path: Path) -> Tuple[int, List[str]]:
    """Read Parquet row count and column names via PyArrow metadata without loading rows."""
    import pyarrow.parquet as pq

    pq_meta = pq.read_metadata(path)
    row_count = int(pq_meta.num_rows)
    col_names = [str(pq_meta.schema.column(i).name) for i in range(pq_meta.num_columns)]
    return row_count, col_names


def _ensure_dataset_utc_naive_time(ds: xr.Dataset) -> xr.Dataset:
    """Return a shallow copy of ``ds`` whose ``time`` coordinate is tz-naive UTC."""
    if "time" not in ds.coords:
        return ds
    time_vals = ds.coords["time"].values
    if np.issubdtype(time_vals.dtype, np.datetime64):
        return ds
    parsed = pd.to_datetime(time_vals, utc=True)
    naive = parsed.tz_convert("UTC").tz_localize(None)
    return ds.assign_coords(time=naive.to_numpy(dtype="datetime64[ns]"))


# =====================================================================
# 3. ParquetStationIOManager
# =====================================================================


class ParquetStationIOManager(dg.ConfigurableIOManager):
    """
    Bidirectional atomic Dagster IO Manager for station observation Parquet partitions.

    Mathematical docstring:
    Write input schema: ``(N_rows, C_cols)`` DataFrame or path to existing Parquet.
    On-disk canonical layout: ``{root}/obs/{canonical_source}/{partition}.parquet``.
    Read output schema (default ``pivot_to_multiindex=True``):
      - When stored table contains ``station_id`` and ``time``:
        ``(T_timestamps, N_stations * C_vars)`` with ascending tz-naive UTC
        ``DatetimeIndex(name='time')`` and 2-level ``MultiIndex(['station_id', 'parameter'])``.
      - When stored table is already a 2-level MultiIndex or custom frame without
        ``station_id``: ``(T_rows, C_cols)`` with tz-naive UTC timestamps.
    """

    root_dir: Optional[str] = None
    compression: str = "snappy"
    pivot_to_multiindex: bool = True

    def _get_resolver(self) -> PathResolver:
        return PathResolver(self.root_dir)

    def _get_path(
        self,
        context: Union[dg.OutputContext, dg.InputContext],
        partition_key: Optional[str] = None,
        dataset_tier: Optional[str] = None,
    ) -> Path:
        """
        Resolve canonical Parquet file path for an asset partition via ``PathResolver``.

        Parameters
        ----------
        context : Union[dg.OutputContext, dg.InputContext]
            Dagster execution context.
        partition_key : Optional[str], default None
            Explicit partition key override; derived from ``context`` when ``None``.
        dataset_tier : Optional[str], default None
            Optional dataset tier (e.g. ``'controlled'`` or ``'raw'``).

        Returns
        -------
        Path
            Canonical Parquet file path ``{root}/obs/{canonical_source}[/{tier}]/{partition}.parquet``.
        """
        resolver = self._get_resolver()
        source_key = _resolve_source_key_from_context(context)
        if partition_key is None:
            if isinstance(context, dg.OutputContext):
                partition_key = _get_output_partition_key(context)
            else:
                partition_key = _get_input_partition_keys(context)[0]
        return resolver.obs_partition_path(source_key, partition_key, dataset_tier=dataset_tier)

    def _resolve_existing_partition_path(
        self,
        source_key: str,
        partition_key: str,
        dataset_tier: Optional[str] = None,
    ) -> Optional[Path]:
        """Locate an existing Parquet partition in tiered, canonical, or legacy observation directories."""
        resolver = self._get_resolver()
        canonical_path = resolver.obs_partition_path(
            source_key, partition_key, dataset_tier=dataset_tier
        )
        if canonical_path.is_file():
            return canonical_path

        for obs_dir in resolver.find_obs_dirs(
            source_key, dataset_tier=dataset_tier, warn_legacy=True
        ):
            candidate = obs_dir / f"{partition_key}.parquet"
            if candidate.is_file():
                return candidate
        return None

    def handle_output(
        self,
        context: dg.OutputContext,
        obj: Union[pd.DataFrame, Path, str],
    ) -> None:
        """
        Atomically persist tabular station observations to Apache Parquet.

        Uses ``atomic_write_parquet`` (or PyArrow schema metadata stamping when a
        dataset tier applies) for DataFrames and ``atomic_write_file`` +
        ``pyarrow.parquet.read_metadata`` for path inputs so row payloads are never
        loaded into RAM purely for metadata extraction.
        """
        source_key = _resolve_source_key_from_context(context)
        tier = _resolve_dataset_tier(context, source_key, obj=obj)
        partition_key = _get_output_partition_key(context)
        dest_path = self._get_path(context, partition_key=partition_key, dataset_tier=tier)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        include_qf = bool(obj.attrs.get("mw_include_quality_flags", False)) if isinstance(obj, pd.DataFrame) else False

        if isinstance(obj, pd.DataFrame):
            clean_df, preserve_index = _normalize_station_df_for_write(obj)
            if tier is not None:
                import pyarrow as pa
                import pyarrow.parquet as pq

                tbl = pa.Table.from_pandas(clean_df, preserve_index=preserve_index)
                existing_meta = tbl.schema.metadata or {}
                merged_meta = {
                    **existing_meta,
                    b"mw_dataset": tier.encode("utf-8"),
                    b"mw_include_quality_flags": str(include_qf).encode("utf-8"),
                }
                tbl = tbl.replace_schema_metadata(merged_meta)
                atomic_write_file(
                    lambda tmp: pq.write_table(tbl, tmp, compression=self.compression),
                    dest_path,
                )
            else:
                atomic_write_parquet(
                    clean_df,
                    dest_path,
                    engine="pyarrow",
                    compression=self.compression,
                    index=preserve_index,
                )
            row_count = int(len(clean_df))
            col_names = [str(c) for c in clean_df.columns]
        elif isinstance(obj, (str, Path)):
            src_path = Path(obj)
            if not src_path.exists():
                raise FileNotFoundError(f"Source station Parquet file does not exist: {src_path}")
            if src_path.resolve() != dest_path.resolve():
                atomic_write_file(lambda tmp: shutil.copy2(src_path, tmp), dest_path)
            row_count, col_names = _read_parquet_metadata_zero_copy(dest_path)
        else:
            raise TypeError(
                f"ParquetStationIOManager expected pd.DataFrame or Path/str, received {type(obj).__name__}"
            )

        if source_key == "tahmo" and tier is not None:
            _update_tiered_parquet_manifest(
                dest_path,
                source_key=source_key,
                dataset_tier=tier,
                partition_key=partition_key,
                include_quality_flags=include_qf,
            )

        file_size_bytes = dest_path.stat().st_size if dest_path.exists() else 0
        file_size_mb = round(file_size_bytes / (1024 * 1024), 3)

        out_meta: Dict[str, Any] = {
            "path": str(dest_path),
            "row_count": row_count,
            "columns": col_names[:25],
            "num_columns": len(col_names),
            "size_bytes": file_size_bytes,
            "size_mb": file_size_mb,
        }
        if tier is not None:
            out_meta["dataset"] = tier
        context.add_output_metadata(out_meta)
        logger.info(
            "Persisted station asset '%s' partition '%s' to %s (%d rows, %.3f MB)",
            context.asset_key.to_user_string(),
            partition_key,
            dest_path,
            row_count,
            file_size_mb,
        )

    def load_input(self, context: dg.InputContext) -> pd.DataFrame:
        """
        Load one or more station Parquet partitions into a tz-naive UTC DataFrame.

        Supports multi-partition ``TimeWindowPartitionMapping`` rolling lookbacks.
        Returns a canonical 2-level MultiIndex ``(station_id, parameter)`` DataFrame
        when ``pivot_to_multiindex`` is enabled and input frames contain ``station_id``.
        """
        source_key = _resolve_source_key_from_context(context)
        tier = _resolve_dataset_tier(context, source_key)
        partition_keys = _get_input_partition_keys(context)

        existing_paths: List[Path] = []
        missing_keys: List[str] = []
        for pk in partition_keys:
            found = self._resolve_existing_partition_path(source_key, pk, dataset_tier=tier)
            if found is not None:
                existing_paths.append(found)
            else:
                missing_keys.append(pk)

        if not existing_paths:
            expected = self._get_path(context, partition_key=partition_keys[0], dataset_tier=tier)
            raise FileNotFoundError(
                f"Parquet station file does not exist for asset '{context.asset_key.to_user_string()}' "
                f"partition(s) {partition_keys}: expected at {expected}"
            )
        if len(partition_keys) == 1 and missing_keys:
            expected = self._get_path(context, partition_key=missing_keys[0], dataset_tier=tier)
            raise FileNotFoundError(
                f"Parquet station file does not exist at expected location: {expected}"
            )

        frames: List[pd.DataFrame] = []
        for path in existing_paths:
            df = pd.read_parquet(path)
            if isinstance(df.index, pd.DatetimeIndex):
                idx_name = df.index.name or "time"
                df.index = _to_utc_naive_index(df.index)
                df.index.name = idx_name
            if not isinstance(df.columns, pd.MultiIndex):
                df = canonicalize_station_columns(df, warn_legacy=False)
                if "time" in df.columns:
                    df["time"] = _to_utc_naive_series(df["time"])
            frames.append(df)

        if len(frames) == 1:
            combined = frames[0]
        else:
            all_datetime_index = all(isinstance(f.index, pd.DatetimeIndex) for f in frames)
            combined = pd.concat(frames, axis=0, ignore_index=not all_datetime_index)

        # Check per-input metadata override for flat vs MultiIndex output
        meta = getattr(context, "definition_metadata", None) or {}
        want_multiindex = bool(meta.get("pivot_to_multiindex", self.pivot_to_multiindex))
        if str(meta.get("format", "")).lower() == "flat":
            want_multiindex = False

        if isinstance(combined.columns, pd.MultiIndex):
            if isinstance(combined.index, pd.DatetimeIndex):
                combined.index = _to_utc_naive_index(combined.index)
                combined.index.name = "time"
                combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            if combined.columns.nlevels == 2:
                combined.columns.names = ["station_id", "parameter"]
            return combined

        has_station = "station_id" in combined.columns
        has_time = "time" in combined.columns or isinstance(combined.index, pd.DatetimeIndex)
        if want_multiindex and has_station and has_time:
            return _pivot_flat_station_frame_to_multiindex(combined)

        if "time" in combined.columns:
            combined["time"] = _to_utc_naive_series(combined["time"])
            sort_cols = ["time", "station_id"] if has_station else ["time"]
            combined = combined.sort_values(sort_cols).reset_index(drop=True)
        elif isinstance(combined.index, pd.DatetimeIndex):
            combined.index = _to_utc_naive_index(combined.index)
            combined = combined.sort_index()
        return combined


# =====================================================================
# 4. ZarrGriddedIOManager
# =====================================================================


class ZarrGriddedIOManager(dg.ConfigurableIOManager):
    """
    Bidirectional atomic Dagster IO Manager for gridded xarray Zarr partitions.

    Mathematical docstring:
    Input dataset dimensions: ``(time: T, [level: L], lat: Y, lon: X)``.
    On-disk canonical layout: ``{root}/gridded/{canonical_source}/{partition}.zarr``.
    Read output: Lazily chunked ``xr.Dataset`` opened via ``xr.open_zarr(..., chunks={})``
    and concatenated along ascending ``time`` for multi-partition ``TimeWindowPartitionMapping``.
    """

    root_dir: Optional[str] = None
    zarr_format: int = 3
    consolidated: bool = False

    def _get_resolver(self) -> PathResolver:
        return PathResolver(self.root_dir)

    def _get_path(
        self,
        context: Union[dg.OutputContext, dg.InputContext],
        partition_key: Optional[str] = None,
    ) -> Path:
        """
        Resolve canonical Zarr store path for a gridded asset partition via ``PathResolver``.
        """
        resolver = self._get_resolver()
        source_key = _resolve_source_key_from_context(context)
        if partition_key is None:
            if isinstance(context, dg.OutputContext):
                partition_key = _get_output_partition_key(context)
            else:
                partition_key = _get_input_partition_keys(context)[0]
        return resolver.gridded_partition_path(source_key, partition_key)

    def _resolve_existing_partition_path(
        self,
        source_key: str,
        partition_key: str,
    ) -> Optional[Path]:
        """Locate an existing Zarr store in canonical or legacy gridded directories."""
        resolver = self._get_resolver()
        canonical_path = resolver.gridded_partition_path(source_key, partition_key)
        if canonical_path.exists():
            return canonical_path

        for gridded_dir in resolver.find_gridded_dirs(source_key, warn_legacy=True):
            candidate = gridded_dir / f"{partition_key}.zarr"
            if candidate.exists():
                return candidate
        return None

    def handle_output(
        self,
        context: dg.OutputContext,
        obj: Union[xr.Dataset, Path, str],
    ) -> None:
        """
        Atomically persist a gridded ``xr.Dataset`` (or existing Zarr store path)
        using ``atomic_write_zarr`` with ``zarr_format=3`` and ``consolidated=False``.
        """
        partition_key = _get_output_partition_key(context)
        dest_path = self._get_path(context, partition_key=partition_key)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        dims: Dict[str, int] = {}
        vars_list: List[str] = []

        if isinstance(obj, xr.Dataset):
            ds_clean = _ensure_dataset_utc_naive_time(obj.copy(deep=False))
            for var_name in list(ds_clean.variables):
                ds_clean[var_name] = ds_clean[var_name].copy(deep=False)
                ds_clean[var_name].encoding.clear()

            atomic_write_zarr(
                ds_clean,
                dest_path,
                mode="w",
                zarr_format=self.zarr_format,
                consolidated=self.consolidated,
            )
            dims = {str(d): int(s) for d, s in ds_clean.sizes.items()}
            vars_list = [str(k) for k in ds_clean.data_vars.keys()]
        elif isinstance(obj, (str, Path)):
            src_path = Path(obj)
            if not src_path.exists():
                raise FileNotFoundError(f"Source Zarr store does not exist: {src_path}")
            if src_path.resolve() != dest_path.resolve():
                _atomic_copy_zarr_dir(src_path, dest_path)
            with xr.open_zarr(str(dest_path), chunks={}, consolidated=False) as ds:
                dims = {str(d): int(s) for d, s in ds.sizes.items()}
                vars_list = [str(k) for k in ds.data_vars.keys()]
        else:
            raise TypeError(
                f"ZarrGriddedIOManager expected xr.Dataset or Path/str, received {type(obj).__name__}"
            )

        context.add_output_metadata(
            {
                "path": str(dest_path),
                "dimensions": dims,
                "variables": vars_list[:30],
                "num_variables": len(vars_list),
            }
        )
        logger.info(
            "Persisted gridded asset '%s' partition '%s' to %s (%s)",
            context.asset_key.to_user_string(),
            partition_key,
            dest_path,
            dims,
        )

    def load_input(self, context: dg.InputContext) -> xr.Dataset:
        """
        Lazily load one or more gridded Zarr partitions via ``xr.open_zarr(..., chunks={})``.

        Concatenates along ``time`` in ascending order when multiple partitions are
        requested via ``TimeWindowPartitionMapping``.
        """
        source_key = _resolve_source_key_from_context(context)
        partition_keys = _get_input_partition_keys(context)

        existing_paths: List[Path] = []
        missing_keys: List[str] = []
        for pk in partition_keys:
            found = self._resolve_existing_partition_path(source_key, pk)
            if found is not None:
                existing_paths.append(found)
            else:
                missing_keys.append(pk)

        if not existing_paths:
            expected = self._get_path(context, partition_key=partition_keys[0])
            raise FileNotFoundError(
                f"Zarr store does not exist for asset '{context.asset_key.to_user_string()}' "
                f"partition(s) {partition_keys}: expected at {expected}"
            )
        if len(partition_keys) == 1 and missing_keys:
            expected = self._get_path(context, partition_key=missing_keys[0])
            raise FileNotFoundError(
                f"Zarr store does not exist at expected location: {expected}"
            )

        datasets = [
            _ensure_dataset_utc_naive_time(xr.open_zarr(str(p), chunks={}, consolidated=False))
            for p in existing_paths
        ]
        if len(datasets) == 1:
            return datasets[0]

        combined = xr.concat(
            datasets,
            dim="time",
            data_vars="minimal",
            coords="minimal",
            compat="override",
        )
        if "time" in combined.coords:
            combined = combined.sortby("time")

        prev_close = getattr(combined, "_close", None)

        def _close_partitions() -> None:
            try:
                if callable(prev_close):
                    prev_close()
            finally:
                for ds_part in datasets:
                    try:
                        ds_part.close()
                    except Exception:
                        pass

        if hasattr(combined, "set_close"):
            combined.set_close(_close_partitions)
        return combined


__all__: List[str] = [
    "MasharikiStorageConfig",
    "MasharikiStorageResource",
    "ParquetStationIOManager",
    "ZarrGriddedIOManager",
]
