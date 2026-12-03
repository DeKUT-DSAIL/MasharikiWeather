"""
Composable Operational Dagster Control Plane and Programmatic Materialization Runner.

Exposes the unified MasharikiWeather Dagster factory:
1. ``build_mashariki_definitions(...) -> dg.Definitions``: Parameterized factory
   constructing partitioned extraction assets, ``BackfillPolicy.multi_run()``,
   blocking ``@asset_check`` gates, ``AutomationCondition`` bindings, trailing
   late-telemetry refresh sensors, optional schedules/freshness checks, and
   atomic ``PathResolver``-backed IO managers for any source in ``SourceRegistry``.
2. ``defs``: Default production ``dg.Definitions`` bundle for the 5 primary
   operational sources (``tahmo``, ``ghcn``, ``cds_insitu``, ``era5``, ``imerg``).
3. ``materialize_extraction``: Programmatic execution helper supporting explicit
   assets or source-based execution with ``PathResolver`` storage metrics.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import dagster as dg

from .base import AFRICA_BBOX, SpatialBoundingBox
from .dagster_assets import (
    ASSET_KEY_CDS_INSITU,
    ASSET_KEY_ERA5,
    ASSET_KEY_GHCN,
    ASSET_KEY_IMERG,
    ASSET_KEY_TAHMO,
    EXTRACTION_CONFIG_SCHEMA,
    IMERG_TRANSITION_DATE,
    STANDARD_RETRY_POLICY,
    build_default_partitions_def,
    build_source_asset,
    cds_insitu_observations,
    cds_insitu_partitions,
    era5_gridded_reanalysis,
    era5_partitions,
    get_source_asset_key,
    ghcn_partitions,
    ghcn_station_observations,
    imerg_partitions,
    imerg_satellite_precipitation,
    tahmo_partitions,
    tahmo_station_observations,
)
from .dagster_automation import (
    DOWNSTREAM_SAFE_EAGER_CONDITION,
    INGESTION_CRON_CONDITION,
    build_last_update_freshness_checks,
    build_source_schedule,
    build_trailing_refresh_sensor,
)
from .dagster_checks import build_source_asset_checks
from .dagster_io import (
    MasharikiStorageConfig,
    MasharikiStorageResource,
    ParquetStationIOManager,
    ZarrGriddedIOManager,
)
from .registry import SourceRegistry, normalize_source_name
from .storage import PathResolver, resolve_data_root

logger = logging.getLogger("MasharikiWeather.DagsterPipeline")

DEFAULT_PRIMARY_SOURCES: Tuple[str, ...] = (
    "tahmo",
    "ghcn",
    "cds_insitu",
    "era5",
    "imerg",
)

SOURCE_ASSET_MAP: Dict[str, dg.AssetsDefinition] = {
    "tahmo": tahmo_station_observations,
    "ghcn": ghcn_station_observations,
    "ghcnd": ghcn_station_observations,
    "ghcn_daily": ghcn_station_observations,
    "ghcn_hourly": ghcn_station_observations,
    "era5": era5_gridded_reanalysis,
    "imerg": imerg_satellite_precipitation,
    "cds_insitu": cds_insitu_observations,
    "cds": cds_insitu_observations,
}


def _lookup_source_override(
    mapping: Optional[Mapping[str, Any]],
    raw_name: str,
    canonical_name: str,
) -> Any:
    """Resolve a per-source override dictionary by canonical name or raw alias."""
    if not mapping:
        return None
    if canonical_name in mapping:
        return mapping[canonical_name]
    if raw_name in mapping:
        return mapping[raw_name]
    for k, v in mapping.items():
        try:
            if normalize_source_name(k) == canonical_name:
                return v
        except ValueError:
            continue
    return None


def build_mashariki_definitions(
    *,
    sources: Optional[Sequence[str]] = None,
    partitions_def: Optional[
        Union[dg.PartitionsDefinition, Dict[str, dg.PartitionsDefinition]]
    ] = None,
    bbox: Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str] = AFRICA_BBOX,
    variables: Optional[Dict[str, Sequence[str]]] = None,
    automation_condition: Optional[
        Union[dg.AutomationCondition, Dict[str, dg.AutomationCondition]]
    ] = None,
    storage: Optional[MasharikiStorageConfig] = None,
    enable_checks: bool = True,
    enable_schedules: bool = False,
    enable_freshness: bool = False,
    asset_key_prefix: Optional[Sequence[str]] = None,
    backfill_max_partitions_per_run: int = 1,
) -> dg.Definitions:
    """
    Construct a composable, operational Dagster ``dg.Definitions`` bundle from ``SourceRegistry``.

    Designed for direct composition into downstream quality-control, fusion, or
    forecasting repositories via ``dg.Definitions.merge(mw_defs, downstream_defs)``.

    Parameters
    ----------
    sources : Optional[Sequence[str]], default None
        Canonical source names or aliases to include (built-in or third-party
        plugins). Defaults to ``("tahmo", "ghcn", "cds_insitu", "era5", "imerg")``.
    partitions_def : Optional[Union[dg.PartitionsDefinition, Dict[str, dg.PartitionsDefinition]]], default None
        Global partition definition or per-source mapping overriding default
        ``SourceSpec`` partition cadences.
    bbox : Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str], default AFRICA_BBOX
        Target spatial bounding box for all generated extraction assets.
    variables : Optional[Dict[str, Sequence[str]]], default None
        Optional per-source variable subset overrides.
    automation_condition : Optional[Union[dg.AutomationCondition, Dict[str, dg.AutomationCondition]]], default None
        Optional global or per-source declarative ``AutomationCondition``
        (e.g., ``INGESTION_CRON_CONDITION("0 2 * * *")``).
    storage : Optional[MasharikiStorageConfig], default None
        Storage configuration for ``MasharikiStorageResource`` and IO managers.
    enable_checks : bool, default True
        Attach the 4 blocking ``@dg.asset_check`` data-quality gates to each asset.
    enable_schedules : bool, default False
        Register operational schedules for each generated asset.
    enable_freshness : bool, default False
        Register last-update freshness checks for each generated asset.
    asset_key_prefix : Optional[Sequence[str]], default None
        Optional prefix prepended to every generated ``AssetKey``.
    backfill_max_partitions_per_run : int, default 1
        Maximum partitions executed per backfill run via ``BackfillPolicy.multi_run``.

    Returns
    -------
    dg.Definitions
        Complete, self-contained Dagster definitions bundle ready for deployment
        or composition via ``dg.Definitions.merge``.
    """
    storage_cfg = storage if storage is not None else MasharikiStorageConfig()
    resolved_root = storage_cfg.resolve_root()
    requested_sources = list(sources) if sources is not None else list(DEFAULT_PRIMARY_SOURCES)

    generated_assets: List[dg.AssetsDefinition] = []
    all_checks: List[dg.AssetChecksDefinition] = []
    schedules: List[dg.ScheduleDefinition] = []
    sensors: List[dg.SensorDefinition] = []
    seen_canonical: set[str] = set()

    for raw_src in requested_sources:
        spec = SourceRegistry.get(raw_src)
        if spec.name in seen_canonical:
            continue
        seen_canonical.add(spec.name)

        # Resolve per-source partition definition
        if isinstance(partitions_def, dict):
            src_partitions = _lookup_source_override(partitions_def, raw_src, spec.name)
            if src_partitions is None and spec.name not in partitions_def and raw_src not in partitions_def:
                src_partitions = build_default_partitions_def(spec)
        elif partitions_def is not None:
            src_partitions = partitions_def
        else:
            src_partitions = build_default_partitions_def(spec)

        # Resolve per-source variable subset
        src_vars = _lookup_source_override(variables, raw_src, spec.name)

        # Resolve per-source automation condition
        if isinstance(automation_condition, dict):
            src_auto = _lookup_source_override(automation_condition, raw_src, spec.name)
        else:
            src_auto = automation_condition

        asset_def = build_source_asset(
            spec,
            partitions_def=src_partitions,
            bbox=bbox,
            variables=src_vars,
            automation_condition=src_auto,
            asset_key_prefix=asset_key_prefix,
            backfill_max_partitions_per_run=backfill_max_partitions_per_run,
        )
        generated_assets.append(asset_def)

        if enable_checks:
            all_checks.extend(
                build_source_asset_checks(
                    asset_def,
                    spec,
                    partitions_def=asset_def.partitions_def,
                    root_dir=resolved_root,
                )
            )

        if spec.supports_late_telemetry:
            sensors.append(
                build_trailing_refresh_sensor(
                    asset_def,
                    spec,
                    partitions_def=asset_def.partitions_def,
                )
            )

        if enable_schedules:
            sched = build_source_schedule(asset_def, spec)
            if sched is not None:
                schedules.append(sched)

    if enable_freshness and generated_assets:
        all_checks.extend(
            build_last_update_freshness_checks(
                generated_assets,
                lower_bound_delta=timedelta(hours=48),
            )
        )

    resources: Dict[str, Any] = {
        "storage": MasharikiStorageResource.from_config(storage_cfg),
        "parquet_io": ParquetStationIOManager(
            root_dir=storage_cfg.root_dir,
            compression=storage_cfg.parquet_compression,
            pivot_to_multiindex=storage_cfg.pivot_to_multiindex,
        ),
        "zarr_io": ZarrGriddedIOManager(
            root_dir=storage_cfg.root_dir,
            zarr_format=storage_cfg.zarr_format,
            consolidated=storage_cfg.zarr_consolidated,
        ),
    }

    return dg.Definitions(
        assets=generated_assets,
        asset_checks=all_checks,
        schedules=schedules,
        sensors=sensors,
        resources=resources,
    )


# Default operational definitions bundle
defs: dg.Definitions = build_mashariki_definitions()


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into ``MM:SS`` string."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def get_partition_storage_size(
    root_dir: Union[str, Path],
    asset_name: str,
    partition_key: str,
    *,
    dataset_tier: Optional[str] = None,
) -> int:
    """
    Locate persisted partition artifact via ``PathResolver`` and return size in bytes.
    """
    resolver = PathResolver(root_dir)

    if dataset_tier is not None:
        tiered_p = resolver.obs_partition_path(asset_name, partition_key, dataset_tier=dataset_tier)
        if tiered_p.is_file():
            return tiered_p.stat().st_size

    parquet_p = resolver.obs_partition_path(asset_name, partition_key)
    if parquet_p.is_file():
        return parquet_p.stat().st_size

    for obs_dir in resolver.find_obs_dirs(asset_name, dataset_tier=dataset_tier, warn_legacy=False):
        cand = obs_dir / f"{partition_key}.parquet"
        if cand.is_file():
            return cand.stat().st_size

    zarr_p = resolver.gridded_partition_path(asset_name, partition_key)
    if zarr_p.exists():
        total = 0
        for p in zarr_p.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
        return total

    return 0


def _safe_single_asset_key(asset_item: Any) -> Optional[dg.AssetKey]:
    """Safely return the single ``dg.AssetKey`` for an asset definition, or ``None`` for checks/multi-assets."""
    keys = getattr(asset_item, "keys", None)
    if keys is not None:
        key_list = list(keys)
        return key_list[0] if len(key_list) == 1 else None
    try:
        return getattr(asset_item, "key", None)
    except Exception:
        return None


def materialize_extraction(
    assets: Optional[Sequence[Any]] = None,
    partition_keys: Optional[Sequence[str]] = None,
    root_dir: Optional[Union[str, Path]] = None,
    resources: Optional[Dict[str, Any]] = None,
    run_config: Optional[Dict[str, Any]] = None,
    show_progress: bool = True,
    *,
    sources: Optional[Sequence[str]] = None,
    years: Optional[Sequence[int]] = None,
    max_workers: Optional[int] = None,
    resume: bool = True,
    keep_cache: bool = False,
    dataset: Optional[str] = None,
    include_quality_flags: bool = False,
) -> List[dg.ExecuteInProcessResult]:
    """
    Programmatically materialize software-defined extraction assets with progress reporting.

    Supports both explicit Dagster ``assets`` / ``partition_keys`` and dynamic
    registry-backed invocation via ``sources`` / ``years``.
    """
    resolved_assets: List[Any] = list(assets) if assets is not None else []
    if not resolved_assets and sources is not None:
        for src in sources:
            raw_key = str(src).lower().strip()
            asset_obj = SOURCE_ASSET_MAP.get(raw_key)
            if asset_obj is None:
                spec = SourceRegistry.get(src)
                asset_obj = SOURCE_ASSET_MAP.get(spec.name) or build_source_asset(spec)
            if asset_obj not in resolved_assets:
                resolved_assets.append(asset_obj)
    if not resolved_assets:
        raise ValueError("materialize_extraction requires either 'assets' or valid 'sources'.")

    resolved_partitions: Optional[List[str]] = (
        list(partition_keys) if partition_keys is not None else None
    )
    if resolved_partitions is None and years:
        resolved_partitions = [
            f"{int(y):04d}-{m:02d}-01" for y in sorted(set(years)) for m in range(1, 13)
        ]

    root_path = resolve_data_root(root_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    resolver = PathResolver(root_path)

    effective_resources = dict(resources) if resources is not None else {
        "storage": MasharikiStorageResource(root_dir=str(root_path)),
        "parquet_io": ParquetStationIOManager(root_dir=str(root_path)),
        "zarr_io": ZarrGriddedIOManager(root_dir=str(root_path)),
    }

    effective_run_config: Optional[Dict[str, Any]] = (
        dict(run_config) if run_config is not None else None
    )
    if max_workers is not None or not resume or keep_cache or dataset is not None or include_quality_flags:
        effective_run_config = effective_run_config or {}
        ops_cfg = dict(effective_run_config.get("ops", {}))
        for asset_item in resolved_assets:
            key = _safe_single_asset_key(asset_item)
            if key is None:
                continue
            op_obj = getattr(asset_item, "op", None)
            op_name = getattr(op_obj, "name", None)
            if not op_name:
                op_name = "__".join(key.path)
            if op_name:
                existing_op = dict(ops_cfg.get(op_name, {}))
                existing_cfg = dict(existing_op.get("config", {}))
                if max_workers is not None and "max_workers" not in existing_cfg:
                    existing_cfg["max_workers"] = int(max_workers)
                existing_cfg.setdefault("resume", resume)
                existing_cfg.setdefault("keep_cache", keep_cache)
                existing_cfg.setdefault("show_progress", False)
                is_tahmo_asset = (key is not None and key.path[-1] == "tahmo") or (
                    "tahmo" in str(op_name).lower()
                )
                if is_tahmo_asset:
                    if dataset is not None and "dataset" not in existing_cfg:
                        existing_cfg["dataset"] = str(dataset).strip().lower()
                    if include_quality_flags and "include_quality_flags" not in existing_cfg:
                        existing_cfg["include_quality_flags"] = True
                existing_op["config"] = existing_cfg
                ops_cfg[op_name] = existing_op
        effective_run_config["ops"] = ops_cfg

    # Group assets by identical partitions_def so mixed-cadence sources materialize cleanly.
    partition_groups: List[Tuple[Any, List[Any]]] = []
    for asset_item in resolved_assets:
        p_def = getattr(asset_item, "partitions_def", None)
        placed = False
        for grp_def, grp_assets in partition_groups:
            if grp_def == p_def:
                grp_assets.append(asset_item)
                placed = True
                break
        if not placed:
            partition_groups.append((p_def, [asset_item]))

    results: List[dg.ExecuteInProcessResult] = []

    for grp_def, grp_assets in partition_groups:
        grp_names: List[str] = []
        for a in grp_assets:
            k = _safe_single_asset_key(a)
            grp_names.append(k.path[-1] if k is not None else "asset")
        grp_label = ", ".join(grp_names)

        if grp_def is not None and resolved_partitions is not None and len(resolved_partitions) > 0:
            try:
                from tqdm import tqdm

                iterator: Any = tqdm(
                    resolved_partitions,
                    desc=f"Materializing {grp_label}",
                    disable=not show_progress,
                )
            except ImportError:
                iterator = resolved_partitions

            for pk in iterator:
                t0 = time.time()
                res = dg.materialize(
                    grp_assets,
                    partition_key=pk,
                    resources=effective_resources,
                    run_config=effective_run_config,
                )
                elapsed = max(time.time() - t0, 0.001)
                results.append(res)

                resolved_tier = str(dataset).strip().lower() if dataset is not None else None
                size_bytes = sum(
                    get_partition_storage_size(
                        root_path,
                        a_name,
                        pk,
                        dataset_tier=resolved_tier if a_name == "tahmo" else None,
                    )
                    for a_name in grp_names
                )
                size_mb = size_bytes / (1024 * 1024)
                speed_mb_s = size_mb / elapsed

                has_pq = any(
                    resolver.obs_partition_path(
                        a_name,
                        pk,
                        dataset_tier=(resolved_tier or "controlled") if a_name == "tahmo" else None,
                    ).exists()
                    or resolver.obs_partition_path(a_name, pk).exists()
                    for a_name in grp_names
                )
                ext = "parquet" if has_pq else "zarr"
                progress_msg = (
                    f"{pk}.{ext}: {size_mb:.1f}MB [{format_duration(elapsed)}, {speed_mb_s:.2f}MB/s]"
                )

                if hasattr(iterator, "set_postfix_str"):
                    iterator.set_postfix_str(progress_msg)
                else:
                    logger.info(progress_msg)
        else:
            t0 = time.time()
            res = dg.materialize(
                grp_assets,
                resources=effective_resources,
                run_config=effective_run_config,
            )
            elapsed = max(time.time() - t0, 0.001)
            results.append(res)
            logger.info(
                "Materialized asset(s) '%s' in %s",
                grp_label,
                format_duration(elapsed),
            )

    return results


__all__: List[str] = [
    # Pipeline definitions and materialization
    "defs",
    "build_mashariki_definitions",
    "materialize_extraction",
    "format_duration",
    "get_partition_storage_size",
    "EXTRACTION_CONFIG_SCHEMA",
    "STANDARD_RETRY_POLICY",
    "IMERG_TRANSITION_DATE",
    "SOURCE_ASSET_MAP",
    # Storage Resources & IO Managers
    "MasharikiStorageConfig",
    "MasharikiStorageResource",
    "ParquetStationIOManager",
    "ZarrGriddedIOManager",
    # Stable Public Asset Keys & Asset Factory
    "ASSET_KEY_TAHMO",
    "ASSET_KEY_GHCN",
    "ASSET_KEY_CDS_INSITU",
    "ASSET_KEY_ERA5",
    "ASSET_KEY_IMERG",
    "get_source_asset_key",
    "build_source_asset",
    # Default Software-Defined Assets
    "tahmo_station_observations",
    "ghcn_station_observations",
    "era5_gridded_reanalysis",
    "imerg_satellite_precipitation",
    "cds_insitu_observations",
    # Partitions
    "tahmo_partitions",
    "ghcn_partitions",
    "era5_partitions",
    "imerg_partitions",
    "cds_insitu_partitions",
    # Blocking Checks & Automation
    "build_source_asset_checks",
    "INGESTION_CRON_CONDITION",
    "DOWNSTREAM_SAFE_EAGER_CONDITION",
    "build_trailing_refresh_sensor",
    "build_last_update_freshness_checks",
]
