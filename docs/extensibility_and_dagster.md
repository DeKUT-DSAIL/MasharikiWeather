# Step 5: Adding a New Extractor and Dagster Composition

MasharikiWeather separates source metadata, extraction logic, local storage, and operational orchestration through a declarative plugin registry (`SourceRegistry`) and a composable Dagster factory (`build_mashariki_definitions`). Researchers and engineers can integrate new weather networks, gridded satellite archives, or downstream machine learning pipelines without modifying core package files.

> **Sequential Workflow Position:**
> 1. **Step 1: Credentials & Environment Setup** ([credentials.md](credentials.md))
> 2. **Step 2: Data Extraction Pipelines** ([extraction.md](extraction.md))
> 3. **Step 3: Dataset Ingestion & Data Interface** ([dataset_user_guide.md](dataset_user_guide.md))
> 4. **Step 4: System Architecture & Physical Standards** ([architecture.md](architecture.md))
> 5. **Step 5: Adding a New Extractor and Dagster Composition** (This guide)

---

## Part 1: Authoring and Registering a Custom Extractor

All built-in and third-party sources share a single metadata contract (`SourceSpec`) registered in `SourceRegistry`. Once registered, a custom extractor is automatically usable through `extract_gridded()`, `extract_stations()`, `SourceRegistry.create_extractor()`, `MasharikiWeatherDataset`, and Dagster asset factories.

### 1.1 Implementing a Gridded Extractor Plugin

Subclass `BaseGriddedExtractor` from `masharikiweather.extract.apis.base`, declare a `SourceSpec` with source-scoped `VariableSpec` definitions using canonical physical units (`degC`, `mm`, `Pa`), and attach `@register_source`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import xarray as xr

from masharikiweather.extract.apis.base import (
    BaseGriddedExtractor,
    SpatialBoundingBox,
)
from masharikiweather.extract.apis.registry import (
    SourceSpec,
    register_source,
)
from masharikiweather.extract.apis.units import VariableSpec

CHIRPS_SPEC = SourceSpec(
    name="chirps",
    modality="gridded",
    extractor_cls="my_weather_plugin.chirps:CHIRPSExtractor",
    aliases=("chirps_v2", "chirps_daily"),
    native_resolution="1D",
    default_partition_cadence="monthly",
    partition_start_date="1981-01-01",
    credential_service=None,
    concurrency_key="chirps_http",
    max_concurrency=4,
    storage_format="zarr",
    description="CHIRPS quasi-global daily rainfall estimates (0.05 deg).",
    variables={
        "total_precipitation": VariableSpec(
            canonical_name="total_precipitation",
            canonical_unit="mm",
            aggregation="sum",
            physical_min=0.0,
            physical_max=1000.0,
            aliases=("precip", "precipitation", "rainfall"),
            description="Daily accumulated rainfall depth.",
            cf_standard_name="precipitation_amount",
            physical_type="PRECIPITATION",
        ),
    },
)


@register_source(CHIRPS_SPEC)
class CHIRPSExtractor(BaseGriddedExtractor):
    """Third-party gridded extractor for CHIRPS daily precipitation."""

    extractor_name: str = "chirps"

    def __init__(self, output_dir: Optional[Union[str, Path]] = None, **kwargs: Any) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else Path("./mashariki_data/gridded/chirps")

    def extract(
        self,
        start_date: Union[str, pd.Timestamp],
        end_date: Union[str, pd.Timestamp],
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        variables: Optional[Sequence[str]] = None,
        save_zarr: bool = True,
        **kwargs: Any,
    ) -> Union[xr.Dataset, Path]:
        """Extract a WGS 84 gridded precipitation slice over [start_date, end_date]."""
        start_dt, end_dt = self.parse_date_bounds(start_date, end_date)
        parsed_bbox = self.parse_bbox(bbox)

        times = pd.date_range(start_dt, end_dt, freq="D")
        lats = np.linspace(parsed_bbox.lat_min, parsed_bbox.lat_max, 11) if parsed_bbox else np.linspace(-5.0, 5.0, 11)
        lons = np.linspace(parsed_bbox.lon_min, parsed_bbox.lon_max, 10) if parsed_bbox else np.linspace(33.0, 42.0, 10)

        ds = xr.Dataset(
            data_vars={
                "total_precipitation": (
                    ("time", "latitude", "longitude"),
                    np.zeros((len(times), len(lats), len(lons)), dtype=np.float32),
                    {"units": "mm", "standard_name": "precipitation_amount"},
                )
            },
            coords={"time": times, "latitude": lats, "longitude": lons},
        )
        ds = self.enforce_crs(ds)
        if parsed_bbox is not None:
            ds = self.slice_bbox(ds, parsed_bbox)

        if save_zarr:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            zarr_path = self.output_dir / f"{start_dt.strftime('%Y-%m')}.zarr"
            ds.to_zarr(zarr_path, mode="w")
            return zarr_path
        return ds
```

### 1.2 Implementing a Station Extractor Plugin

For in-situ station networks, subclass `BaseStationExtractor` and implement `get_stations()` and `extract()` returning tz-naive UTC DataFrames with canonical `station_id` and physical units (`degC`, `mm`, `Pa`):

```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import pandas as pd

from masharikiweather.extract.apis.base import (
    BaseStationExtractor,
    SpatialBoundingBox,
)
from masharikiweather.extract.apis.registry import (
    SourceSpec,
    register_source,
)
from masharikiweather.extract.apis.units import VariableSpec

LOCAL_GAUGE_SPEC = SourceSpec(
    name="local_gauge",
    modality="station",
    extractor_cls="my_weather_plugin.local_gauge:LocalGaugeExtractor",
    aliases=("local_network",),
    native_resolution="1h",
    default_partition_cadence="monthly",
    partition_start_date="2020-01-01",
    storage_format="parquet",
    supports_late_telemetry=True,
    telemetry_lag_days=7,
    description="Regional rain and temperature gauge network.",
    variables={
        "2m_temperature": VariableSpec(
            canonical_name="2m_temperature",
            canonical_unit="degC",
            aggregation="mean",
            physical_min=-40.0,
            physical_max=60.0,
            aliases=("temp", "temperature"),
            cf_standard_name="air_temperature",
            physical_type="PHYSICAL",
        ),
        "total_precipitation": VariableSpec(
            canonical_name="total_precipitation",
            canonical_unit="mm",
            aggregation="sum",
            physical_min=0.0,
            physical_max=500.0,
            aliases=("rain", "precip"),
            cf_standard_name="precipitation_amount",
            physical_type="PRECIPITATION",
        ),
    },
)


@register_source(LOCAL_GAUGE_SPEC)
class LocalGaugeExtractor(BaseStationExtractor):
    """Third-party station extractor for regional gauge observations."""

    extractor_name: str = "local_gauge"
    network_name: str = "local_gauge"

    def __init__(self, output_dir: Optional[Union[str, Path]] = None, **kwargs: Any) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else Path("./mashariki_data/obs/local_gauge")

    def get_stations(
        self,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Return station inventory filtered to an optional SpatialBoundingBox."""
        stations = pd.DataFrame(
            [
                {"station_id": "LG001", "station_name": "Nyeri Ridge", "latitude": -0.42, "longitude": 36.95, "elevation": 1759.0},
                {"station_id": "LG002", "station_name": "Kisumu Basin", "latitude": -0.09, "longitude": 34.76, "elevation": 1131.0},
            ]
        )
        parsed = self.parse_bbox(bbox)
        if parsed is not None:
            mask = (
                (stations["latitude"] >= parsed.lat_min)
                & (stations["latitude"] <= parsed.lat_max)
                & (stations["longitude"] >= parsed.lon_min)
                & (stations["longitude"] <= parsed.lon_max)
            )
            stations = stations.loc[mask].reset_index(drop=True)
        return stations

    def extract(
        self,
        start_date: Union[str, pd.Timestamp],
        end_date: Union[str, pd.Timestamp],
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        stations: Optional[Sequence[str]] = None,
        variables: Optional[Sequence[str]] = None,
        save_parquet: bool = True,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Path]:
        """Extract station time series in canonical tz-naive UTC tabular format."""
        start_dt, end_dt = self.parse_date_bounds(start_date, end_date)
        times = pd.date_range(start_dt, end_dt, freq="h")
        station_list = list(stations) if stations else self.get_stations(bbox=bbox)["station_id"].tolist()

        rows = [
            {"time": ts, "station_id": sid, "2m_temperature": 21.0, "total_precipitation": 0.0}
            for sid in station_list
            for ts in times
        ]
        df = self.normalize_time_index(pd.DataFrame(rows), time_col="time")

        if save_parquet:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.output_dir / f"{start_dt.year}.parquet"
            df.to_parquet(out_path, index=False)
            return out_path
        return df
```

### 1.3 Automatic Discovery via `pyproject.toml` Entry Points

To make an external plugin package discoverable automatically without explicit user imports, declare an entry point under the `masharikiweather.sources` group in the plugin package's `pyproject.toml`:

```toml
[project.entry-points."masharikiweather.sources"]
chirps = "my_weather_plugin.chirps:CHIRPSExtractor"
local_gauge = "my_weather_plugin.local_gauge:LocalGaugeExtractor"
```

When `SourceRegistry` initializes (or when `SourceRegistry.discover_entry_point_plugins()` is invoked), MasharikiWeather inspects installed `importlib.metadata` entry points in the `"masharikiweather.sources"` group. Each entry point may resolve to:

* A `SourceSpec` instance (registered directly).
* A class decorated with `@register_source` (which binds `cls.source_spec` and registers itself).
* A zero-argument callable returning a `SourceSpec`, a sequence of `SourceSpec` objects, or `None` after invoking `SourceRegistry.register(...)`.

### 1.4 Using Custom Sources with Core Functions (Zero Core Edits)

Once registered via `@register_source` or entry points, custom sources work directly with all canonical extraction and dataset interfaces:

```python
from masharikiweather import MasharikiWeatherDataset, extract_gridded, extract_stations
from masharikiweather.extract.apis.base import SpatialBoundingBox
from masharikiweather.extract.apis.registry import SourceRegistry

ea_bbox = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)

# 1. Inspect or instantiate directly via SourceRegistry
print("Registered gridded sources:", SourceRegistry.list_sources(modality="gridded"))
chirps_extractor = SourceRegistry.create_extractor("chirps", output_dir="./mashariki_data/gridded/chirps")

# 2. Extract through canonical top-level entrypoints
extract_gridded(
    source="chirps",
    start_date="2023-01-01",
    end_date="2023-01-31",
    bbox=ea_bbox,
    variables=["total_precipitation"],
    output_dir="./mashariki_data/gridded/chirps",
    save_zarr=True,
)

extract_stations(
    source="local_gauge",
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=ea_bbox,
    output_dir="./mashariki_data/obs/local_gauge",
    save_parquet=True,
)

# 3. Query custom station observations through MasharikiWeatherDataset
dataset = MasharikiWeatherDataset(
    root="./mashariki_data",
    years=[2023],
    source_obs=["local_gauge"],
    freq="h",
)
obs_df, mask_df = dataset.get_source_observations(
    source="local_gauge",
    parameters=["2m_temperature", "total_precipitation"],
    return_mask=True,  # mask_df: True=valid, False=missing
)
```

---

## Part 2: Operational Dagster Composition

Dagster is an optional dependency isolated from bare `import masharikiweather` imports. Install the orchestration extra before using Dagster definitions, checks, or sensors:

```bash
pip install "masharikiweather[orchestration]"
```

### 2.1 Building Parameterized Definitions with `build_mashariki_definitions`

`build_mashariki_definitions(...)` builds a self-contained `dg.Definitions` bundle for any subset of built-in or third-party registered sources, attaching `BackfillPolicy.multi_run()`, `STANDARD_RETRY_POLICY`, atomic `PathResolver`-backed IO managers (`ParquetStationIOManager`, `ZarrGriddedIOManager`), `MasharikiStorageResource`, blocking `@dg.asset_check` gates, optional schedules, freshness checks, and trailing late-telemetry refresh sensors.

```python
import dagster as dg

from masharikiweather.extract.apis.base import SpatialBoundingBox
from masharikiweather.extract.apis.dagster_pipeline import (
    INGESTION_CRON_CONDITION,
    MasharikiStorageConfig,
    build_mashariki_definitions,
)

ea_bbox = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)
daily_partitions = dg.DailyPartitionsDefinition(start_date="2023-01-01")

mw_defs = build_mashariki_definitions(
    sources=["tahmo", "era5", "imerg"],
    partitions_def=daily_partitions,
    bbox=ea_bbox,
    variables={
        "tahmo": ["2m_temperature", "total_precipitation", "surface_pressure"],
        "era5": ["2m_temperature", "total_precipitation", "surface_pressure"],
    },
    automation_condition=INGESTION_CRON_CONDITION("0 2 * * *"),
    storage=MasharikiStorageConfig(
        root_dir="./mashariki_data",
        parquet_compression="snappy",
        zarr_format=3,
    ),
    enable_checks=True,
    enable_schedules=False,
    enable_freshness=False,
    backfill_max_partitions_per_run=1,
)
```

### 2.2 Stable Asset Keys and Downstream Repository Composition

MasharikiWeather exports stable public `AssetKey` constants for the primary operational sources and `get_source_asset_key()` for any built-in or third-party plugin source:

| Source Key | Public Constant | Canonical `AssetKey` |
|---|---|---|
| `tahmo` | `ASSET_KEY_TAHMO` | `AssetKey(["obs", "tahmo"])` |
| `ghcn` | `ASSET_KEY_GHCN` | `AssetKey(["obs", "ghcn"])` |
| `cds_insitu` | `ASSET_KEY_CDS_INSITU` | `AssetKey(["obs", "cds_insitu"])` |
| `era5` | `ASSET_KEY_ERA5` | `AssetKey(["gridded", "era5"])` |
| `imerg` | `ASSET_KEY_IMERG` | `AssetKey(["gridded", "imerg"])` |
| Any plugin | `get_source_asset_key(name)` | `AssetKey([modality, name])` (or `spec.dagster_asset_key`) |

Downstream quality-control, feature-engineering, or forecasting repositories compose MasharikiWeather assets cleanly via `dg.Definitions.merge(mw_defs, downstream_defs)`. Rolling lookback windows over partitioned ingestion assets are declared with `dg.TimeWindowPartitionMapping(start_offset=-7, end_offset=0)`:

```python
import dagster as dg

from masharikiweather.extract.apis.dagster_pipeline import (
    ASSET_KEY_ERA5,
    ASSET_KEY_TAHMO,
    DOWNSTREAM_SAFE_EAGER_CONDITION,
    MasharikiStorageConfig,
    build_mashariki_definitions,
    get_source_asset_key,
)

daily_partitions = dg.DailyPartitionsDefinition(start_date="2023-01-01")

mw_defs = build_mashariki_definitions(
    sources=["tahmo", "era5"],
    partitions_def=daily_partitions,
    storage=MasharikiStorageConfig(root_dir="./mashariki_data"),
    enable_checks=True,
)

rolling_7d_mapping = dg.TimeWindowPartitionMapping(start_offset=-7, end_offset=0)


@dg.asset(
    key=dg.AssetKey(["features", "station_era5_rolling_7d"]),
    partitions_def=daily_partitions,
    deps=[
        dg.AssetDep(ASSET_KEY_TAHMO, partition_mapping=rolling_7d_mapping),
        dg.AssetDep(ASSET_KEY_ERA5, partition_mapping=rolling_7d_mapping),
    ],
    automation_condition=DOWNSTREAM_SAFE_EAGER_CONDITION,
    description="Compute 7-day rolling station and ERA5 feature windows after blocking QC checks pass.",
)
def station_era5_rolling_7d(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    window = context.partition_time_window
    return dg.MaterializeResult(
        metadata={
            "partition_key": context.partition_key,
            "window_start_utc": window.start.isoformat(),
            "window_end_utc": window.end.isoformat(),
        }
    )


downstream_defs = dg.Definitions(assets=[station_era5_rolling_7d])
defs = dg.Definitions.merge(mw_defs, downstream_defs)
```

For multi-tenant or namespaced deployments, pass `asset_key_prefix=["east_africa"]` to `build_mashariki_definitions(...)` and resolve matching downstream keys via `get_source_asset_key("tahmo", asset_key_prefix=["east_africa"])`.

### 2.3 Blocking Asset Quality Gates

When `enable_checks=True` (the default), `build_source_asset_checks(...)` attaches four blocking `@dg.asset_check(..., blocking=True)` checks with `dg.AssetCheckSeverity.ERROR` to every extraction asset:

1. **`check_schema_and_utc_naive`**: Verifies tz-naive UTC timestamps or time coordinates, canonical station columns (`station_id`, `latitude`, `longitude`, `elevation`) or 2-level `(station_id, parameter)` MultiIndex columns, and WGS 84 (EPSG:4326) CRS compliance for gridded Zarr stores.
2. **`check_temporal_boundary_integrity`**: Confirms every timestamp strictly satisfies $t_{\text{start}} \le t < t_{\text{end}}$ inside the half-open partition interval $[t_{\text{start}}, t_{\text{end}})$.
3. **`check_physical_unit_bounds_and_sentinels`**: Enforces physical validity bounds defined in `masharikiweather.extract.apis.units` and verifies zero unmasked missing-value sentinels (`-9999.9`, `-9999`, `-999.9`).
4. **`check_deduplication_and_non_empty`**: Confirms non-empty partition payloads and zero duplicate `(time, station_id[, sensor_id])` keys or duplicate gridded `time` coordinates.

Because all four checks declare `blocking=True`, downstream assets configured with `DOWNSTREAM_SAFE_EAGER_CONDITION` will not materialize on corrupted or schema-violating partitions.

### 2.4 Declarative Automation Presets and Trailing Refresh Sensors

MasharikiWeather provides operational automation helpers in `masharikiweather.extract.apis.dagster_automation` (re-exported through `dagster_pipeline`):

* **`INGESTION_CRON_CONDITION(cron_expr, cron_timezone="UTC")`**: Wraps `dg.AutomationCondition.on_cron(...)` for scheduled upstream ingestion runs.
* **`DOWNSTREAM_SAFE_EAGER_CONDITION`**: Defined as `dg.AutomationCondition.eager() & dg.AutomationCondition.all_deps_blocking_checks_passed()`, ensuring downstream feature or forecasting assets run eagerly only after all upstream blocking asset checks pass.
* **`build_trailing_refresh_sensor(...)`**: Automatically registered by `build_mashariki_definitions(...)` for any source whose `SourceSpec` sets `supports_late_telemetry=True` (such as `tahmo` for delayed telemetry and `raw` to `controlled` quality-control revisions). The sensor emits idempotent `dg.RunRequest` instances across the trailing `telemetry_lag_days` lookback window.
* **`build_last_update_freshness_checks(...)`**: Enabled via `enable_freshness=True` to monitor staleness across variable-latency meteorological feeds.

### 2.5 Programmatic Partition Materialization

For batch HPC scripts or local execution outside a Dagster daemon, `materialize_extraction(...)` executes partitioned assets directly in-process:

```python
from masharikiweather.extract.apis.dagster_pipeline import materialize_extraction

results = materialize_extraction(
    sources=["tahmo", "era5"],
    partition_keys=["2023-01-01", "2023-02-01"],
    root_dir="./mashariki_data",
    max_workers=4,
    resume=True,
)
```
