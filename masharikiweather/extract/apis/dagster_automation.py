"""
Declarative Automation Conditions, Trailing-Window Telemetry Sensors, and Freshness Checks.

Provides operational Dagster automation primitives for MasharikiWeather (`MW-60`):
1. ``INGESTION_CRON_CONDITION(cron_expr)``: Cron-driven declarative automation
   condition for upstream weather/satellite extraction assets.
2. ``DOWNSTREAM_SAFE_EAGER_CONDITION``: Eager automation condition gated strictly
   on all upstream blocking ``@asset_check`` gates passing.
3. ``build_trailing_refresh_sensor``: Sensor emitting ``RunRequest``s across
   trailing partition windows (e.g., TAHMO late telemetry / ``raw`` -> ``controlled``
   revisions) without masking extraction exceptions.
4. ``build_last_update_freshness_checks``: Operational freshness checks with
   source-aware lag tolerances.
"""

import logging
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, List, Optional, Sequence, Union

import dagster as dg
from dagster import SensorEvaluationContext

from .registry import SourceSpec

logger = logging.getLogger("MasharikiWeather.DagsterAutomation")


def INGESTION_CRON_CONDITION(
    cron_expr: str,
    *,
    cron_timezone: str = "UTC",
) -> dg.AutomationCondition:
    """
    Construct a cron-triggered ``AutomationCondition`` for upstream ingestion assets.

    Parameters
    ----------
    cron_expr : str
        Standard 5-field cron schedule expression (e.g., ``"0 2 * * *"``).
    cron_timezone : str, default "UTC"
        IANA timezone identifier governing cron evaluation.

    Returns
    -------
    dg.AutomationCondition
        Declarative Dagster cron automation condition.
    """
    cleaned = str(cron_expr).strip()
    if not cleaned:
        raise ValueError("cron_expr must be a non-empty cron schedule string.")
    return dg.AutomationCondition.on_cron(cleaned, cron_timezone=cron_timezone)


DOWNSTREAM_SAFE_EAGER_CONDITION: dg.AutomationCondition = (
    dg.AutomationCondition.eager()
    & dg.AutomationCondition.all_deps_blocking_checks_passed()
)


def _resolve_target_asset_key(
    asset: Union[dg.AssetKey, dg.AssetsDefinition, Sequence[str], str],
) -> dg.AssetKey:
    """Resolve an asset definition or key representation to ``dg.AssetKey``."""
    if isinstance(asset, dg.AssetKey):
        return asset
    if isinstance(asset, dg.AssetsDefinition):
        return asset.key
    if isinstance(asset, str):
        return dg.AssetKey([asset])
    return dg.AssetKey(list(asset))


def _resolve_trailing_partition_keys(
    partitions_def: dg.PartitionsDefinition,
    *,
    now_utc: datetime,
    trailing_days: int,
) -> List[str]:
    """
    Compute partition keys overlapping the trailing lookback interval
    ``[now_utc - timedelta(days=trailing_days), now_utc]``.

    Mathematical docstring:
    Input interval: :math:`[t_{\\text{now}} - \\Delta_{\\text{lag}}, t_{\\text{now}}]`.
    Output: Sorted list of partition keys :math:`p` whose half-open window
    :math:`[p_{\\text{start}}, p_{\\text{end}})` intersects the lookback interval.
    """
    if not isinstance(partitions_def, dg.TimeWindowPartitionsDefinition):
        return []

    all_keys = list(partitions_def.get_partition_keys(current_time=now_utc))
    if not all_keys:
        return []

    cutoff_start = now_utc - timedelta(days=max(1, int(trailing_days)))
    selected: List[str] = []
    # Scan backwards from most recent completed partition until windows precede cutoff
    for key in reversed(all_keys):
        tw = partitions_def.time_window_for_partition_key(key)
        tw_end = tw.end if tw.end.tzinfo is not None else tw.end.replace(tzinfo=timezone.utc)
        if tw_end > cutoff_start:
            selected.append(key)
        else:
            break
    selected.reverse()
    return selected


def build_trailing_refresh_sensor(
    asset: Union[dg.AssetKey, dg.AssetsDefinition],
    spec: SourceSpec,
    *,
    partitions_def: Optional[dg.PartitionsDefinition] = None,
    trailing_days: Optional[int] = None,
    minimum_interval_seconds: int = 3600,
    name: Optional[str] = None,
    default_status: dg.DefaultSensorStatus = dg.DefaultSensorStatus.STOPPED,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> dg.SensorDefinition:
    """
    Build a trailing-window refresh sensor to re-materialize recent partitions
    for sources subject to late telemetry or delayed quality-control revisions
    (such as TAHMO ``raw`` -> ``controlled`` transitions).

    Parameters
    ----------
    asset : Union[dg.AssetKey, dg.AssetsDefinition]
        Target extraction asset or its ``AssetKey``.
    spec : SourceSpec
        Declarative source metadata specification.
    partitions_def : Optional[dg.PartitionsDefinition], default None
        Optional partition definition for the asset; inferred from ``asset`` when
        an ``AssetsDefinition`` is passed.
    trailing_days : Optional[int], default None
        Lookback window in days. Defaults to ``spec.telemetry_lag_days`` if positive,
        otherwise ``7``.
    minimum_interval_seconds : int, default 3600
        Minimum sensor evaluation cadence in seconds.
    name : Optional[str], default None
        Explicit sensor name; defaults to ``f"{spec.name}_trailing_refresh_sensor"``.
    default_status : dg.DefaultSensorStatus, default STOPPED
        Initial operational sensor status.
    now_fn : Optional[Callable[[], datetime]], default None
        Optional clock injection callable (returning UTC ``datetime``) for
        deterministic testing.

    Returns
    -------
    dg.SensorDefinition
        Configured Dagster sensor emitting ``dg.RunRequest`` items for trailing partitions.
    """
    target_key = _resolve_target_asset_key(asset)
    effective_partitions = (
        partitions_def
        if partitions_def is not None
        else (asset.partitions_def if isinstance(asset, dg.AssetsDefinition) else None)
    )
    lookback_days = (
        int(trailing_days)
        if trailing_days is not None
        else (int(spec.telemetry_lag_days) if spec.telemetry_lag_days > 0 else 7)
    )
    if lookback_days < 1:
        raise ValueError(f"trailing_days must be >= 1, got {lookback_days}.")

    sensor_name = name or f"{spec.name}_trailing_refresh_sensor"
    clock = now_fn or (lambda: datetime.now(timezone.utc))

    @dg.sensor(
        name=sensor_name,
        asset_selection=dg.AssetSelection.assets(target_key),
        minimum_interval_seconds=int(minimum_interval_seconds),
        default_status=default_status,
        description=(
            f"Trailing {lookback_days}-day refresh sensor for '{spec.name}' "
            "late telemetry and quality-control revisions."
        ),
    )
    def _trailing_refresh_sensor(context: SensorEvaluationContext) -> dg.SensorResult:
        now_utc = clock()
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        else:
            now_utc = now_utc.astimezone(timezone.utc)

        date_stamp = now_utc.strftime("%Y%m%d")
        run_requests: List[dg.RunRequest] = []

        if effective_partitions is not None:
            trailing_keys = _resolve_trailing_partition_keys(
                effective_partitions,
                now_utc=now_utc,
                trailing_days=lookback_days,
            )
            for pk in trailing_keys:
                run_requests.append(
                    dg.RunRequest(
                        run_key=f"{sensor_name}:{pk}:{date_stamp}",
                        partition_key=pk,
                        tags={
                            "mashariki/source": spec.name,
                            "mashariki/refresh_reason": "late_telemetry",
                            "mashariki/trailing_days": str(lookback_days),
                        },
                    )
                )
        else:
            run_requests.append(
                dg.RunRequest(
                    run_key=f"{sensor_name}:all:{date_stamp}",
                    tags={
                        "mashariki/source": spec.name,
                        "mashariki/refresh_reason": "late_telemetry",
                        "mashariki/trailing_days": str(lookback_days),
                    },
                )
            )

        return dg.SensorResult(
            run_requests=run_requests,
            cursor=now_utc.isoformat(),
        )

    return _trailing_refresh_sensor


def build_last_update_freshness_checks(
    assets: Sequence[Union[dg.AssetKey, dg.AssetsDefinition]],
    *,
    lower_bound_delta: timedelta = timedelta(hours=48),
    deadline_cron: Optional[str] = None,
    timezone_name: str = "UTC",
    severity: dg.AssetCheckSeverity = dg.AssetCheckSeverity.WARN,
    blocking: bool = False,
) -> List[dg.AssetChecksDefinition]:
    """
    Construct Dagster last-update freshness checks for extraction assets.

    Wraps ``dg.build_last_update_freshness_checks`` cleanly for operational
    observability across variable-latency meteorological feeds.

    Parameters
    ----------
    assets : Sequence[Union[dg.AssetKey, dg.AssetsDefinition]]
        Assets to monitor for freshness.
    lower_bound_delta : timedelta, default timedelta(hours=48)
        Maximum tolerated staleness duration since the last materialization.
    deadline_cron : Optional[str], default None
        Optional cron schedule defining evaluation deadlines.
    timezone_name : str, default "UTC"
        IANA timezone name for cron deadlines.
    severity : dg.AssetCheckSeverity, default WARN
        Severity emitted when freshness falls behind ``lower_bound_delta``.
    blocking : bool, default False
        Whether freshness check failure blocks downstream execution.

    Returns
    -------
    List[dg.AssetChecksDefinition]
        Freshness check definitions ready to merge into ``dg.Definitions``.
    """
    if not assets:
        return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks = dg.build_last_update_freshness_checks(
            assets=list(assets),
            lower_bound_delta=lower_bound_delta,
            deadline_cron=deadline_cron,
            timezone=timezone_name,
            severity=severity,
            blocking=blocking,
        )
    return list(checks)


def build_source_schedule(
    asset: dg.AssetsDefinition,
    spec: SourceSpec,
    *,
    cron_schedule: Optional[str] = None,
    default_status: dg.DefaultScheduleStatus = dg.DefaultScheduleStatus.STOPPED,
) -> Optional[dg.ScheduleDefinition]:
    """
    Build an optional operational schedule for a single extraction asset.

    Uses ``dg.build_schedule_from_partitioned_job`` when the asset is partitioned
    with a ``TimeWindowPartitionsDefinition``, or a standard cron schedule when
    unpartitioned.
    """
    job_name = f"{spec.name}_extraction_job"
    asset_job = dg.define_asset_job(
        name=job_name,
        selection=dg.AssetSelection.assets(asset.key),
    )
    if isinstance(asset.partitions_def, dg.TimeWindowPartitionsDefinition):
        return dg.build_schedule_from_partitioned_job(
            job=asset_job,
            name=f"{spec.name}_schedule",
            default_status=default_status,
        )

    expr = cron_schedule or "0 2 * * *"
    return dg.ScheduleDefinition(
        name=f"{spec.name}_schedule",
        job=asset_job,
        cron_schedule=expr,
        default_status=default_status,
    )


__all__: List[str] = [
    "DOWNSTREAM_SAFE_EAGER_CONDITION",
    "INGESTION_CRON_CONDITION",
    "build_last_update_freshness_checks",
    "build_source_schedule",
    "build_trailing_refresh_sensor",
]
