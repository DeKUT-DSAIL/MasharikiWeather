"""
Unit and Integration Tests for the Composable Operational Dagster Control Plane.

Verifies:
1. Bare import isolation, clean exports, absence of stray root symlink, and API pruning.
2. ParquetStationIOManager & ZarrGriddedIOManager atomic writes, zero-copy PyArrow
   metadata reads, canonical column/path layout, and bidirectional multi-partition
   TimeWindowPartitionMapping loading.
3. Registry-driven asset definitions, partition definitions, BackfillPolicy.multi_run,
   retry policies, concurrency op_tags, worker caps, and IMERG transition boundary.
4. Strict exception propagation without silent synthetic fallback and half-open
   [start, end) tz-naive UTC partition bounds.
5. End-to-end Dagster materialization round-trip into PathResolver & MasharikiWeatherDataset.
6. Composable Definitions.merge, blocking @asset_check quality gates, AutomationCondition presets,
   trailing-window late-telemetry sensors, schedules/freshness, and third-party plugins.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import dagster as dg
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    BaseGriddedExtractor,
    SpatialBoundingBox,
    enforce_wgs84_crs,
)
from masharikiweather.extract.apis.credentials import CredentialsError
from masharikiweather.extract.apis.dagster_assets import (
    ASSET_KEY_CDS_INSITU,
    ASSET_KEY_ERA5,
    ASSET_KEY_GHCN,
    ASSET_KEY_IMERG,
    ASSET_KEY_TAHMO,
    IMERG_TRANSITION_DATE,
    STANDARD_RETRY_POLICY,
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
from masharikiweather.extract.apis.dagster_automation import (
    DOWNSTREAM_SAFE_EAGER_CONDITION,
    INGESTION_CRON_CONDITION,
    build_last_update_freshness_checks,
    build_trailing_refresh_sensor,
)
from masharikiweather.extract.apis.dagster_checks import (
    build_source_asset_checks,
    validate_deduplication_and_non_empty,
    validate_physical_unit_bounds_and_sentinels,
    validate_schema_and_utc_naive,
    validate_temporal_boundary_integrity,
)
from masharikiweather.extract.apis.dagster_io import (
    MasharikiStorageConfig,
    MasharikiStorageResource,
    ParquetStationIOManager,
    ZarrGriddedIOManager,
)
from masharikiweather.extract.apis.dagster_pipeline import (
    build_mashariki_definitions,
    defs,
    format_duration,
    get_partition_storage_size,
    materialize_extraction,
)
from masharikiweather.extract.apis.registry import (
    SourceRegistry,
    SourceSpec,
    register_source,
)
from masharikiweather.extract.apis.storage import PathResolver
from masharikiweather.extract.apis.units import CANONICAL_UNITS


def test_imports_cleanliness_and_api_pruning() -> None:
    """Verify clean Dagster exports, absence of root extract symlink, and duplicate-helper pruning."""
    import masharikiweather.extract as mw_extract
    from masharikiweather.extract.apis import dagster_assets, dagster_pipeline

    repo_root = Path(__file__).resolve().parent.parent
    root_extract = repo_root / "extract"
    assert not root_extract.is_symlink(), "Stray POSIX root 'extract' symlink should not exist."
    assert not root_extract.exists(), "Stray root 'extract' entry should not exist."

    assert mw_extract is not None
    assert issubclass(ParquetStationIOManager, dg.ConfigurableIOManager)
    assert issubclass(ZarrGriddedIOManager, dg.ConfigurableIOManager)
    assert issubclass(MasharikiStorageResource, dg.ConfigurableResource)
    assert callable(materialize_extraction)
    assert callable(build_mashariki_definitions)

    # Duplicated helpers removed from Dagster modules
    assert not hasattr(dagster_assets, "decode_cds_insitu_dataframe")
    assert not hasattr(dagster_assets, "write_station_metadata_parquets")
    assert not hasattr(dagster_pipeline, "decode_cds_insitu_dataframe")
    assert not hasattr(dagster_pipeline, "write_station_metadata_parquets")

    # Stable public AssetKey constants
    assert ASSET_KEY_TAHMO == dg.AssetKey(["obs", "tahmo"])
    assert ASSET_KEY_GHCN == dg.AssetKey(["obs", "ghcn"])
    assert ASSET_KEY_CDS_INSITU == dg.AssetKey(["obs", "cds_insitu"])
    assert ASSET_KEY_ERA5 == dg.AssetKey(["gridded", "era5"])
    assert ASSET_KEY_IMERG == dg.AssetKey(["gridded", "imerg"])
    assert get_source_asset_key("ghcnd") == ASSET_KEY_GHCN
    assert get_source_asset_key("tahmo", asset_key_prefix=["prod"]) == dg.AssetKey(
        ["prod", "obs", "tahmo"]
    )


def test_parquet_station_io_manager(tmp_path: Path) -> None:
    """Test ParquetStationIOManager atomic write, column canonicalization, and MultiIndex load_input."""
    io_mgr = ParquetStationIOManager(root_dir=str(tmp_path))

    df = pd.DataFrame(
        {
            "time": pd.date_range("2023-01-01", periods=10, freq="1h", tz="UTC"),
            "station_code": ["TA0001"] * 10,
            "2m_temperature": np.linspace(20.0, 30.0, 10),
            "relative_humidity": np.linspace(50.0, 80.0, 10),
        }
    )

    @dg.asset(io_manager_key="parquet_io")
    def sample_station_asset() -> pd.DataFrame:
        return df

    captured: Dict[str, pd.DataFrame] = {}

    @dg.asset(
        ins={"upstream": dg.AssetIn(key=dg.AssetKey(["sample_station_asset"]))},
    )
    def downstream_consumer(upstream: pd.DataFrame) -> int:
        captured["df"] = upstream
        return len(upstream)

    res = dg.materialize(
        [sample_station_asset, downstream_consumer],
        resources={"parquet_io": io_mgr},
    )
    assert res.success

    expected_path = tmp_path / "obs" / "sample_station_asset" / "all.parquet"
    assert expected_path.exists()

    # On disk: canonical station_id and tz-naive UTC
    raw_disk = pd.read_parquet(expected_path)
    assert len(raw_disk) == 10
    assert "station_id" in raw_disk.columns
    assert "station_code" not in raw_disk.columns
    assert not isinstance(raw_disk["time"].dtype, pd.DatetimeTZDtype)

    # Downstream load_input: tz-naive UTC 2-level MultiIndex (station_id, parameter)
    loaded_mi = captured["df"]
    assert isinstance(loaded_mi.index, pd.DatetimeIndex)
    assert loaded_mi.index.tz is None
    assert loaded_mi.index.name == "time"
    assert isinstance(loaded_mi.columns, pd.MultiIndex)
    assert list(loaded_mi.columns.names) == ["station_id", "parameter"]
    assert ("TA0001", "2m_temperature") in loaded_mi.columns
    assert len(loaded_mi) == 10


def test_parquet_io_manager_uses_pyarrow_read_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ParquetStationIOManager inspects Path outputs via pyarrow.parquet.read_metadata."""
    src_file = tmp_path / "staged_input.parquet"
    pd.DataFrame(
        {
            "time": pd.date_range("2023-01-01", periods=5, freq="1h"),
            "station_id": ["ST01"] * 5,
            "2m_temperature": [21.0, 22.0, 23.0, 24.0, 25.0],
        }
    ).to_parquet(src_file, index=False)

    read_meta_calls: List[Path] = []
    orig_read_metadata = pq.read_metadata

    def _spy_read_metadata(path: Any, *args: Any, **kwargs: Any) -> Any:
        read_meta_calls.append(Path(path))
        return orig_read_metadata(path, *args, **kwargs)

    def _forbid_read_parquet(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("pd.read_parquet must not be called during handle_output for Path inputs")

    monkeypatch.setattr(pq, "read_metadata", _spy_read_metadata)
    monkeypatch.setattr(pd, "read_parquet", _forbid_read_parquet)

    @dg.asset(key=dg.AssetKey(["obs", "path_passthrough"]), io_manager_key="parquet_io")
    def path_passthrough_asset() -> Path:
        return src_file

    io_mgr = ParquetStationIOManager(root_dir=str(tmp_path / "store"))
    res = dg.materialize([path_passthrough_asset], resources={"parquet_io": io_mgr})
    assert res.success
    assert len(read_meta_calls) == 1
    assert (tmp_path / "store" / "obs" / "path_passthrough" / "all.parquet").is_file()


def test_zarr_gridded_io_manager(tmp_path: Path) -> None:
    """Test ZarrGriddedIOManager atomic Zarr v3 write and lazy chunks={} load_input."""
    io_mgr = ZarrGriddedIOManager(root_dir=str(tmp_path))

    times = pd.date_range("2023-01-01", periods=5, freq="6h")
    lats = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    lons = np.array([35.0, 36.0, 37.0], dtype=np.float32)
    data = np.ones((len(times), len(lats), len(lons)), dtype=np.float32)

    ds = enforce_wgs84_crs(
        xr.Dataset(
            data_vars={"total_precipitation": (["time", "lat", "lon"], data)},
            coords={"time": times, "lat": lats, "lon": lons},
        ),
        standardize_names=False,
    )

    @dg.asset(io_manager_key="zarr_io")
    def sample_gridded_asset() -> xr.Dataset:
        return ds

    loaded_sizes: Dict[str, int] = {}

    @dg.asset(ins={"grid": dg.AssetIn(key=dg.AssetKey(["sample_gridded_asset"]))})
    def downstream_grid_consumer(grid: xr.Dataset) -> int:
        loaded_sizes.update({str(k): int(v) for k, v in grid.sizes.items()})
        return int(grid.sizes["time"])

    res = dg.materialize(
        [sample_gridded_asset, downstream_grid_consumer],
        resources={"zarr_io": io_mgr},
    )
    assert res.success

    expected_path = tmp_path / "gridded" / "sample_gridded_asset" / "all.zarr"
    assert expected_path.exists()
    assert loaded_sizes == {"time": 5, "lat": 3, "lon": 3}

    with xr.open_zarr(str(expected_path), chunks={}, consolidated=False) as loaded_ds:
        assert "total_precipitation" in loaded_ds.data_vars
        assert loaded_ds.sizes["time"] == 5


def test_atomic_io_managers_preserve_existing_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed atomic writes leave pre-existing Parquet/Zarr partitions untouched."""
    parquet_io = ParquetStationIOManager(root_dir=str(tmp_path))
    target_parquet = tmp_path / "obs" / "atomic_test" / "all.parquet"
    target_parquet.parent.mkdir(parents=True, exist_ok=True)
    orig_df = pd.DataFrame(
        {
            "time": [pd.Timestamp("2023-01-01")],
            "station_id": ["KEEP_ME"],
            "2m_temperature": [24.5],
        }
    )
    orig_df.to_parquet(target_parquet, index=False)

    def _boom_parquet(*args: Any, **kwargs: Any) -> None:
        raise OSError("simulated disk write error")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _boom_parquet)

    ctx = dg.build_output_context(asset_key=dg.AssetKey(["obs", "atomic_test"]))
    with pytest.raises(OSError, match="simulated disk write error"):
        parquet_io.handle_output(ctx, orig_df)

    preserved = pd.read_parquet(target_parquet)
    assert preserved["station_id"].iloc[0] == "KEEP_ME"
    assert preserved["2m_temperature"].iloc[0] == pytest.approx(24.5)


def test_asset_partition_definitions() -> None:
    """Verify default partition definitions on primary operational assets."""
    assert tahmo_partitions.get_partition_keys()[0] == "2014-01-01"
    assert ghcn_partitions.get_partition_keys()[0] == "2010-01-01"
    assert era5_partitions.get_partition_keys()[0] == "2018-01-01"
    assert imerg_partitions.get_partition_keys()[0] == "2000-06-01"
    assert cds_insitu_partitions.get_partition_keys()[0] == "2010-01-01"


def test_asset_metadata_retry_backfill_and_op_tags() -> None:
    """Verify retry policies, BackfillPolicy.multi_run, and SourceRegistry-driven op_tags."""
    checks = [
        ("tahmo", tahmo_station_observations, ASSET_KEY_TAHMO),
        ("ghcn", ghcn_station_observations, ASSET_KEY_GHCN),
        ("cds_insitu", cds_insitu_observations, ASSET_KEY_CDS_INSITU),
        ("era5", era5_gridded_reanalysis, ASSET_KEY_ERA5),
        ("imerg", imerg_satellite_precipitation, ASSET_KEY_IMERG),
    ]
    for src_name, asset_def, expected_key in checks:
        spec = SourceRegistry.get(src_name)
        assert asset_def.key == expected_key
        assert asset_def.op.retry_policy is not None
        assert asset_def.op.retry_policy.max_retries == STANDARD_RETRY_POLICY.max_retries
        assert asset_def.op.tags["dagster/concurrency_key"] == spec.concurrency_key
        assert asset_def.op.tags["max_concurrency"] == str(spec.max_concurrency)
        assert asset_def.backfill_policy is not None
        assert asset_def.backfill_policy.max_partitions_per_run == 1


def test_imerg_transition_date_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify IMERG switches from Final Run (GPM_3IMERGHH) to Late Run (GPM_3IMERGHHL) on 2025-10-01 UTC."""
    from masharikiweather.extract.apis.imerg import IMERG_TRANSITION_DATE as IMERG_CORE_TRANSITION_DATE
    assert IMERG_TRANSITION_DATE == pd.Timestamp("2025-10-01", tz="UTC")
    assert IMERG_TRANSITION_DATE.tz_localize(None) == pd.Timestamp(IMERG_CORE_TRANSITION_DATE)
    seen_datasets: List[str] = []

    class _StubIMERG:
        def __init__(self, output_dir: Any, dataset_name: str = "GPM_3IMERGHH", max_workers: int = 4, **kwargs: Any) -> None:
            seen_datasets.append(dataset_name)

        def extract(self, start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any) -> xr.Dataset:
            return enforce_wgs84_crs(
                xr.Dataset(
                    data_vars={"total_precipitation": (["time", "lat", "lon"], np.zeros((1, 2, 2), dtype=np.float32))},
                    coords={
                        "time": [np.datetime64(start_date.to_datetime64())],
                        "lat": np.array([-1.0, 0.0], dtype=np.float32),
                        "lon": np.array([36.0, 37.0], dtype=np.float32),
                    },
                ),
                standardize_names=False,
            )

    monkeypatch.setattr(SourceRegistry, "resolve_extractor_class", classmethod(lambda cls, name: _StubIMERG))

    res = materialize_extraction(
        sources=["imerg"],
        partition_keys=["2025-09-01", "2025-10-01"],
        root_dir=tmp_path,
        show_progress=False,
    )
    assert all(r.success for r in res)
    assert seen_datasets == ["GPM_3IMERGHH", "GPM_3IMERGHHL"]


def test_dagster_assets_propagate_errors_without_synthetic_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Dagster assets re-raise extraction failures, trigger retry policy, and gate placeholders on MW_ALLOW_SYNTHETIC_FALLBACK."""
    monkeypatch.delenv("MW_ALLOW_SYNTHETIC_FALLBACK", raising=False)
    attempts = {"count": 0}

    class _FailingRuntimeExtractor:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_stations(self, bbox: Any = None) -> pd.DataFrame:
            attempts["count"] += 1
            raise RuntimeError("upstream HTTP 503 failure")

        def extract(self, **kwargs: Any) -> Any:
            attempts["count"] += 1
            raise RuntimeError("upstream HTTP 503 failure")

    class _MissingCredsExtractor:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def extract(self, **kwargs: Any) -> Any:
            raise CredentialsError("era5", "missing credentials")

    fast_retry_tahmo = build_source_asset(
        "tahmo",
        partitions_def=tahmo_partitions,
        retry_policy=dg.RetryPolicy(max_retries=1, delay=0),
    )
    no_retry_era5 = build_source_asset(
        "era5",
        partitions_def=era5_partitions,
        retry_policy=None,
    )
    resources = {
        "parquet_io": ParquetStationIOManager(root_dir=str(tmp_path)),
        "zarr_io": ZarrGriddedIOManager(root_dir=str(tmp_path)),
    }

    # 1. RuntimeError propagates and triggers Dagster retry policy (initial + 1 retry = 2 calls)
    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _FailingRuntimeExtractor),
    )
    res_fail = dg.materialize(
        [fast_retry_tahmo],
        partition_key="2023-01-01",
        resources=resources,
        raise_on_error=False,
    )
    assert not res_fail.success
    assert attempts["count"] == 2
    assert not (tmp_path / "obs" / "tahmo" / "2023-01-01.parquet").exists()

    # 2. CredentialsError also propagates directly by default (no silent fake data)
    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _MissingCredsExtractor),
    )
    with pytest.raises(CredentialsError, match="missing credentials"):
        dg.materialize(
            [no_retry_era5],
            partition_key="2023-01-01",
            resources=resources,
        )
    assert not (tmp_path / "gridded" / "era5" / "2023-01-01.zarr").exists()

    # 3. Explicit MW_ALLOW_SYNTHETIC_FALLBACK=1 allows placeholder ONLY for CredentialsError
    monkeypatch.setenv("MW_ALLOW_SYNTHETIC_FALLBACK", "1")
    res_synth = dg.materialize(
        [no_retry_era5],
        partition_key="2023-01-01",
        resources=resources,
    )
    assert res_synth.success
    assert (tmp_path / "gridded" / "era5" / "2023-01-01.zarr").exists()

    # Even with MW_ALLOW_SYNTHETIC_FALLBACK=1, unexpected RuntimeError still propagates!
    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _FailingRuntimeExtractor),
    )
    with pytest.raises(RuntimeError, match="upstream HTTP 503 failure"):
        dg.materialize(
            [no_retry_era5],
            partition_key="2023-02-01",
            resources=resources,
        )


def test_half_open_partition_boundaries_and_tz_naive_utc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify adjacent partitions receive non-overlapping [start, end - 1us] tz-naive UTC bounds."""
    recorded_bounds: List[tuple[pd.Timestamp, pd.Timestamp]] = []

    class _BoundaryExtractor:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def extract(self, start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any) -> pd.DataFrame:
            recorded_bounds.append((start_date, end_date))
            # Emit one valid in-window EAT (+03:00) timestamp and one out-of-window timestamp at exact next midnight
            next_midnight = end_date + pd.Timedelta(microseconds=1)
            return pd.DataFrame(
                {
                    "time": [
                        pd.Timestamp(start_date, tz="UTC").tz_convert("Africa/Nairobi"),
                        next_midnight,
                    ],
                    "station_code": ["GH001", "GH001"],
                    "2m_temperature": [23.5, 25.0],
                }
            )

    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _BoundaryExtractor),
    )

    res = materialize_extraction(
        sources=["ghcn"],
        partition_keys=["2023-01-01", "2023-02-01"],
        root_dir=tmp_path,
        show_progress=False,
    )
    assert all(r.success for r in res)

    assert len(recorded_bounds) == 2
    s1, e1 = recorded_bounds[0]
    s2, e2 = recorded_bounds[1]
    assert s1.tzinfo is None and e1.tzinfo is None
    assert s2.tzinfo is None and e2.tzinfo is None
    assert s1 == pd.Timestamp("2023-01-01 00:00:00")
    assert e1 == pd.Timestamp("2023-01-31 23:59:59.999999")
    assert s2 == pd.Timestamp("2023-02-01 00:00:00")
    assert e1 < s2

    # Next-midnight boundary row was clipped strictly outside [2023-01-01, 2023-02-01)
    jan_df = pd.read_parquet(tmp_path / "obs" / "ghcn" / "2023-01-01.parquet")
    assert len(jan_df) == 1
    assert jan_df["time"].iloc[0] == pd.Timestamp("2023-01-01 00:00:00")
    assert not isinstance(jan_df["time"].dtype, pd.DatetimeTZDtype)


def test_dagster_worker_caps_and_materialize_by_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Dagster assets enforce 16 (TAHMO), 24 (GHCN), uncapped (IMERG) and source-based materialize_extraction."""
    recorded: Dict[str, int] = {}

    class _StubTAHMO:
        def __init__(self, output_dir: Any, max_workers: int = 4, **kwargs: Any) -> None:
            recorded["tahmo"] = max_workers

        def get_stations(self, bbox: Any = None) -> pd.DataFrame:
            return pd.DataFrame(
                columns=["station_id", "station_name", "latitude", "longitude", "elevation", "country"]
            )

        def extract(self, start_date: pd.Timestamp, **kwargs: Any) -> pd.DataFrame:
            return pd.DataFrame(
                {"time": [start_date], "station_id": ["TA001"], "2m_temperature": [22.0]}
            )

    class _StubGHCN:
        def __init__(self, output_dir: Any, max_workers: int = 4, **kwargs: Any) -> None:
            recorded["ghcn"] = max_workers

        def extract(self, start_date: pd.Timestamp, **kwargs: Any) -> pd.DataFrame:
            return pd.DataFrame(
                {"time": [start_date], "station_id": ["GH01"], "total_precipitation": [0.0]}
            )

    class _StubIMERG:
        def __init__(self, output_dir: Any, dataset_name: str = "GPM_3IMERGHH", max_workers: int = 4, **kwargs: Any) -> None:
            recorded["imerg"] = max_workers

        def extract(self, start_date: pd.Timestamp, **kwargs: Any) -> xr.Dataset:
            return enforce_wgs84_crs(
                xr.Dataset(
                    data_vars={"total_precipitation": (["time", "lat", "lon"], np.zeros((1, 2, 2), dtype=np.float32))},
                    coords={
                        "time": [np.datetime64(start_date.to_datetime64())],
                        "lat": np.array([-1.0, 0.0], dtype=np.float32),
                        "lon": np.array([36.0, 37.0], dtype=np.float32),
                    },
                ),
                standardize_names=False,
            )

    stub_map = {"tahmo": _StubTAHMO, "ghcn": _StubGHCN, "imerg": _StubIMERG}
    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: stub_map[SourceRegistry.get(name).name]),
    )

    with pytest.warns(UserWarning, match="exceeds maximum allowed"):
        res_tahmo = materialize_extraction(
            sources=["tahmo"],
            partition_keys=["2023-01-01"],
            root_dir=tmp_path,
            max_workers=64,
            show_progress=False,
        )
    assert res_tahmo[0].success
    assert recorded["tahmo"] == 16

    with pytest.warns(UserWarning, match="exceeds maximum allowed"):
        res_ghcn = materialize_extraction(
            sources=["ghcn"],
            partition_keys=["2023-01-01"],
            root_dir=tmp_path,
            max_workers=64,
            show_progress=False,
        )
    assert res_ghcn[0].success
    assert recorded["ghcn"] == 24

    res_imerg = materialize_extraction(
        sources=["imerg"],
        partition_keys=["2023-01-01"],
        root_dir=tmp_path,
        max_workers=32,
        show_progress=False,
    )
    assert res_imerg[0].success
    assert recorded["imerg"] == 32


def test_dagster_materialize_roundtrips_into_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Dagster canonical disk layout & metadata catalogs load cleanly in MasharikiWeatherDataset."""
    from masharikiweather.dataset import MasharikiWeatherDataset

    class _RoundtripTAHMO:
        def __init__(self, output_dir: Any, max_workers: int = 4, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)

        def get_stations(self, bbox: Any = None) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "station_code": "TA00101",
                        "name": "DeKUT Nyeri",
                        "lat": -0.398,
                        "lon": 36.961,
                        "elevation": 1765.0,
                        "country": "KE",
                    },
                    {
                        "station_code": "TA00102",
                        "name": "Kisumu Lake",
                        "lat": -0.092,
                        "lon": 34.758,
                        "elevation": 1140.0,
                        "country": "KE",
                    },
                ]
            )

        def extract(self, start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any) -> Dict[str, pd.DataFrame]:
            times = pd.date_range(start_date, periods=4, freq="1h")
            return {
                "TA00101": pd.DataFrame(
                    {
                        "2m_temperature": [20.1, 21.3, 22.0, 21.8],
                        "total_precipitation": [0.0, 1.2, 0.0, 0.4],
                    },
                    index=pd.DatetimeIndex(times, name="time"),
                ),
                "TA00102": pd.DataFrame(
                    {
                        "2m_temperature": [24.0, 24.5, 25.1, 24.9],
                        "total_precipitation": [0.0, 0.0, 2.5, 0.0],
                    },
                    index=pd.DatetimeIndex(times, name="time"),
                ),
            }

    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _RoundtripTAHMO),
    )

    res = materialize_extraction(
        sources=["tahmo"],
        partition_keys=["2023-01-01"],
        root_dir=tmp_path,
        show_progress=False,
    )
    assert res[0].success

    resolver = PathResolver(tmp_path)
    obs_parquet = resolver.obs_partition_path("tahmo", "2023-01-01", dataset_tier="controlled")
    inst_parquet = resolver.obs_installation_path("tahmo")
    params_parquet = resolver.obs_parameters_path("tahmo")

    assert obs_parquet.is_file()
    assert (obs_parquet.parent / "manifest.json").is_file()
    assert inst_parquet.is_file()
    assert params_parquet.is_file()

    inst_df = pd.read_parquet(inst_parquet)
    assert {"station_id", "latitude", "longitude", "elevation"}.issubset(inst_df.columns)
    assert set(inst_df["station_id"]) == {"TA00101", "TA00102"}

    # Round-trip directly into MasharikiWeatherDataset offline consumer (no HF network calls)
    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
    ds = MasharikiWeatherDataset(
        root_dir=str(tmp_path),
        source_obs=["tahmo"],
        years=[2023],
        use_hf=False,
    )
    assert set(ds.stations_table.index) == {"TA00101", "TA00102"}
    assert ds.stations_table.loc["TA00101", "elevation"] == pytest.approx(1765.0)
    assert not ds.observations.empty
    assert ("TA00101", "2m_temperature") in ds.observations.columns
    assert ds.observations.loc[pd.Timestamp("2023-01-01 01:00:00"), ("TA00101", "total_precipitation")] == pytest.approx(1.2)


def test_definitions_merge_and_blocking_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Dagster factory composition and quality gates:
    - build_mashariki_definitions composes cleanly via dg.Definitions.merge
    - TimeWindowPartitionMapping(start_offset=-7, end_offset=0) delivers rolling MultiIndex DataFrames
    - Blocking @asset_check(..., blocking=True) halts downstream materialization on bad data
    - AutomationCondition presets, schedules, freshness checks, and trailing refresh sensors work
    """
    daily_parts = dg.DailyPartitionsDefinition(start_date="2024-01-01")
    storage_cfg = MasharikiStorageConfig(root_dir=str(tmp_path))

    mw_defs = build_mashariki_definitions(
        sources=["tahmo"],
        partitions_def=daily_parts,
        storage=storage_cfg,
        automation_condition=INGESTION_CRON_CONDITION("0 2 * * *"),
        enable_checks=True,
        enable_schedules=True,
        enable_freshness=True,
        backfill_max_partitions_per_run=7,
    )

    assert len(list(mw_defs.schedules or [])) == 1
    assert len(list(mw_defs.sensors or [])) == 1
    # 4 blocking quality checks + 1 freshness check
    assert len(list(mw_defs.asset_checks or [])) == 5

    rolling_captured: Dict[str, pd.DataFrame] = {}

    @dg.asset(
        key=dg.AssetKey(["downstream", "rolling_qc"]),
        partitions_def=daily_parts,
        automation_condition=DOWNSTREAM_SAFE_EAGER_CONDITION,
        ins={
            "tahmo_window": dg.AssetIn(
                key=ASSET_KEY_TAHMO,
                partition_mapping=dg.TimeWindowPartitionMapping(
                    start_offset=-7,
                    end_offset=0,
                    allow_nonexistent_upstream_partitions=True,
                ),
            )
        },
    )
    def downstream_rolling_qc(tahmo_window: pd.DataFrame) -> int:
        rolling_captured["window"] = tahmo_window
        return int(len(tahmo_window))

    merged_qc_job = dg.define_asset_job(
        name="merged_rolling_qc_job",
        selection=dg.AssetSelection.assets(
            ASSET_KEY_TAHMO,
            dg.AssetKey(["downstream", "rolling_qc"]),
        ),
    )
    downstream_defs = dg.Definitions(assets=[downstream_rolling_qc], jobs=[merged_qc_job])
    merged = dg.Definitions.merge(mw_defs, downstream_defs)
    merged_keys = set(merged.resolve_all_asset_keys())
    assert ASSET_KEY_TAHMO in merged_keys
    assert dg.AssetKey(["downstream", "rolling_qc"]) in merged_keys

    # Extract built asset & its 4 blocking checks for direct metadata verification
    tahmo_asset = next(a for a in mw_defs.assets if a.key == ASSET_KEY_TAHMO)
    assert tahmo_asset.backfill_policy.max_partitions_per_run == 7
    blocking_checks = [
        c for c in mw_defs.asset_checks
        if any(spec.blocking for spec in c.check_specs)
    ]
    assert len(blocking_checks) == 4

    mode = {"bad": False}

    class _ConfigurableTAHMO:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_stations(self, bbox: Any = None) -> pd.DataFrame:
            return pd.DataFrame(
                [{"station_id": "TA001", "station_name": "Nyeri", "latitude": -0.4, "longitude": 36.9, "elevation": 1760.0}]
            )

        def extract(self, start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any) -> pd.DataFrame:
            temp_val = -9999.9 if mode["bad"] else 21.5
            return pd.DataFrame(
                {
                    "time": [start_date, start_date + pd.Timedelta(hours=1)],
                    "station_id": ["TA001", "TA001"],
                    "2m_temperature": [temp_val, 22.0],
                    "total_precipitation": [0.0, 0.5],
                }
            )

    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _ConfigurableTAHMO),
    )

    merged_job = merged.resolve_job_def("merged_rolling_qc_job")

    # 1. Execute merged Definitions job across 3 valid days -> upstream + 4 blocking checks + freshness + downstream run cleanly
    for expected_rows, day in ((2, "2024-01-08"), (4, "2024-01-09"), (6, "2024-01-10")):
        res_ok = merged_job.execute_in_process(partition_key=day)
        assert res_ok.success
        evals = res_ok.get_asset_check_evaluations()
        assert len(evals) == 5
        assert len([ev for ev in evals if ev.blocking]) == 4
        assert all(ev.passed for ev in evals)
        win_df = rolling_captured["window"]
        assert isinstance(win_df.columns, pd.MultiIndex)
        assert list(win_df.columns.names) == ["station_id", "parameter"]
        assert win_df.index.tz is None
        assert len(win_df) == expected_rows

    # 2. Inject sentinel leak (-9999.9) on day 2024-01-11 -> blocking check MUST halt downstream!
    mode["bad"] = True
    rolling_captured.clear()
    res_blocked = merged_job.execute_in_process(
        partition_key="2024-01-11",
        raise_on_error=False,
    )
    assert not res_blocked.success
    eval_map = {ev.check_name: ev.passed for ev in res_blocked.get_asset_check_evaluations()}
    assert eval_map["check_physical_unit_bounds_and_sentinels"] is False
    # Downstream asset was blocked and never executed
    mat_keys = [ev.asset_key for ev in res_blocked.get_asset_materialization_events()]
    assert dg.AssetKey(["downstream", "rolling_qc"]) not in mat_keys
    assert "window" not in rolling_captured

    # 3. Verify trailing-window late-telemetry sensor emits RunRequests over lookback days
    sensor = build_trailing_refresh_sensor(
        tahmo_asset,
        SourceRegistry.get("tahmo"),
        partitions_def=daily_parts,
        trailing_days=3,
        now_fn=lambda: datetime(2024, 1, 15, 6, 0, tzinfo=timezone.utc),
    )
    sensor_ctx = dg.build_sensor_context()
    sensor_result = sensor(sensor_ctx)
    assert isinstance(sensor_result, dg.SensorResult)
    req_partitions = [r.partition_key for r in sensor_result.run_requests]
    assert req_partitions == ["2024-01-12", "2024-01-13", "2024-01-14"]


def test_definitions_merge_gridded_rolling_window_and_oob_timestamp_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify gridded and temporal-boundary E2E composition:
    1. ZarrGriddedIOManager.load_input handles TimeWindowPartitionMapping(start_offset=-7, end_offset=0)
       returning lazily chunked multi-partition Datasets sorted ascending in tz-naive UTC time.
    2. Out-of-window timestamps on both gridded Zarr and station Parquet partitions fail
       blocking check_temporal_boundary_integrity and HALT downstream asset materialization.
    """
    from masharikiweather.extract.apis.resilience import atomic_write_zarr

    daily_parts = dg.DailyPartitionsDefinition(start_date="2024-01-01")
    storage_cfg = MasharikiStorageConfig(root_dir=str(tmp_path))

    mw_defs = build_mashariki_definitions(
        sources=["era5", "tahmo"],
        partitions_def=daily_parts,
        storage=storage_cfg,
        enable_checks=True,
    )

    gridded_captured: Dict[str, Any] = {"runs": 0}
    station_captured: Dict[str, Any] = {"runs": 0}

    @dg.asset(
        key=dg.AssetKey(["downstream", "era5_rolling_fusion"]),
        partitions_def=daily_parts,
        ins={
            "era5_window": dg.AssetIn(
                key=ASSET_KEY_ERA5,
                partition_mapping=dg.TimeWindowPartitionMapping(
                    start_offset=-7,
                    end_offset=0,
                    allow_nonexistent_upstream_partitions=True,
                ),
            )
        },
    )
    def downstream_era5_rolling_fusion(era5_window: xr.Dataset) -> int:
        gridded_captured["runs"] += 1
        gridded_captured["times"] = [pd.Timestamp(t) for t in era5_window["time"].values]
        gridded_captured["chunks"] = era5_window["2m_temperature"].chunks
        gridded_captured["values"] = era5_window["2m_temperature"].values.copy()
        era5_window.close()
        return len(gridded_captured["times"])

    @dg.asset(
        key=dg.AssetKey(["downstream", "tahmo_oob_consumer"]),
        partitions_def=daily_parts,
        ins={"tahmo_obs": dg.AssetIn(key=ASSET_KEY_TAHMO)},
    )
    def downstream_tahmo_oob_consumer(tahmo_obs: pd.DataFrame) -> int:
        station_captured["runs"] += 1
        return int(len(tahmo_obs))

    gridded_job = dg.define_asset_job(
        name="merged_gridded_rolling_job",
        selection=dg.AssetSelection.assets(
            ASSET_KEY_ERA5,
            dg.AssetKey(["downstream", "era5_rolling_fusion"]),
        ),
    )
    station_job = dg.define_asset_job(
        name="merged_station_oob_job",
        selection=dg.AssetSelection.assets(
            ASSET_KEY_TAHMO,
            dg.AssetKey(["downstream", "tahmo_oob_consumer"]),
        ),
    )

    downstream_defs = dg.Definitions(
        assets=[downstream_era5_rolling_fusion, downstream_tahmo_oob_consumer],
        jobs=[gridded_job, station_job],
    )
    merged = dg.Definitions.merge(mw_defs, downstream_defs)

    mode = {"oob": False}

    class _ConfigurableERA5:
        def __init__(self, output_dir: Any = None, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir) if output_dir else tmp_path

        def extract(self, start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any) -> Any:
            if mode["oob"]:
                # Stage a Zarr store containing an out-of-window timestamp at exact exclusive end
                bad_times = pd.DatetimeIndex([start_date, end_date + pd.Timedelta(microseconds=1)])
                bad_ds = enforce_wgs84_crs(
                    xr.Dataset(
                        data_vars={
                            "2m_temperature": (
                                ["time", "lat", "lon"],
                                np.full((2, 2, 2), 24.0, dtype=np.float32),
                                {"units": "degC"},
                            )
                        },
                        coords={
                            "time": bad_times,
                            "lat": np.array([-1.0, 0.0], dtype=np.float32),
                            "lon": np.array([36.0, 37.0], dtype=np.float32),
                        },
                    ),
                    standardize_names=False,
                )
                staged_zarr = tmp_path / "staged_oob_era5.zarr"
                atomic_write_zarr(bad_ds, staged_zarr, zarr_format=3, consolidated=False)
                return str(staged_zarr)

            times = pd.DatetimeIndex([start_date, start_date + pd.Timedelta(hours=6)])
            return enforce_wgs84_crs(
                xr.Dataset(
                    data_vars={
                        "2m_temperature": (
                            ["time", "lat", "lon"],
                            np.full((2, 2, 2), 20.0 + float(start_date.day), dtype=np.float32),
                            {"units": "degC"},
                        )
                    },
                    coords={
                        "time": times,
                        "lat": np.array([-1.0, 0.0], dtype=np.float32),
                        "lon": np.array([36.0, 37.0], dtype=np.float32),
                    },
                ),
                standardize_names=False,
            )

    class _OobTAHMO:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_stations(self, bbox: Any = None) -> pd.DataFrame:
            return pd.DataFrame(
                [{"station_id": "TA001", "station_name": "Nyeri", "latitude": -0.4, "longitude": 36.9, "elevation": 1760.0}]
            )

        def extract(self, start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any) -> Path:
            # Stage a Parquet file with an out-of-window timestamp at exact exclusive end
            staged_pq = tmp_path / "staged_oob_tahmo.parquet"
            pd.DataFrame(
                {
                    "time": [start_date, end_date + pd.Timedelta(microseconds=1)],
                    "station_id": ["TA001", "TA001"],
                    "2m_temperature": [21.0, 22.0],
                }
            ).to_parquet(staged_pq, index=False)
            return staged_pq

    extractor_map = {"era5": _ConfigurableERA5, "tahmo": _OobTAHMO}
    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: extractor_map[SourceRegistry.get(name).name]),
    )

    resolved_grid_job = merged.resolve_job_def("merged_gridded_rolling_job")
    for expected_len, day in ((2, "2024-01-08"), (4, "2024-01-09"), (6, "2024-01-10")):
        res = resolved_grid_job.execute_in_process(partition_key=day)
        assert res.success
        assert all(ev.passed for ev in res.get_asset_check_evaluations())
        assert len(gridded_captured["times"]) == expected_len
        assert gridded_captured["times"] == sorted(gridded_captured["times"])
        assert gridded_captured["chunks"] is not None

    # Out-of-window timestamp on ERA5 Zarr must fail blocking temporal check and HALT downstream
    mode["oob"] = True
    runs_before = gridded_captured["runs"]
    res_grid_blocked = resolved_grid_job.execute_in_process(
        partition_key="2024-01-11",
        raise_on_error=False,
    )
    assert not res_grid_blocked.success
    grid_evals = {ev.check_name: ev.passed for ev in res_grid_blocked.get_asset_check_evaluations()}
    assert grid_evals["check_temporal_boundary_integrity"] is False
    grid_mat_keys = [ev.asset_key for ev in res_grid_blocked.get_asset_materialization_events()]
    assert dg.AssetKey(["downstream", "era5_rolling_fusion"]) not in grid_mat_keys
    assert gridded_captured["runs"] == runs_before

    # Out-of-window timestamp on TAHMO Parquet must fail blocking temporal check and HALT downstream
    resolved_station_job = merged.resolve_job_def("merged_station_oob_job")
    res_st_blocked = resolved_station_job.execute_in_process(
        partition_key="2024-01-11",
        raise_on_error=False,
    )
    assert not res_st_blocked.success
    st_evals = {ev.check_name: ev.passed for ev in res_st_blocked.get_asset_check_evaluations()}
    assert st_evals["check_temporal_boundary_integrity"] is False
    st_mat_keys = [ev.asset_key for ev in res_st_blocked.get_asset_materialization_events()]
    assert dg.AssetKey(["downstream", "tahmo_oob_consumer"]) not in st_mat_keys
    assert station_captured["runs"] == 0


def test_standalone_check_validators_catch_all_defect_classes() -> None:
    """Verify each standalone validator in dagster_checks flags invalid inputs cleanly."""
    tahmo_spec = SourceRegistry.get("tahmo")
    era5_spec = SourceRegistry.get("era5")

    # 1. Tz-aware & legacy alias failure
    bad_schema_df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=2, freq="1h", tz="UTC"),
            "station_code": ["TA01", "TA01"],
            "2m_temperature": [20.0, 21.0],
        }
    )
    passed, meta, _ = validate_schema_and_utc_naive(bad_schema_df, tahmo_spec)
    assert not passed
    assert len(meta["issues"]) >= 2

    # 2. Temporal boundary violation (timestamp at exact exclusive end)
    oob_df = pd.DataFrame(
        {
            "time": [pd.Timestamp("2024-01-01 00:00:00"), pd.Timestamp("2024-01-02 00:00:00")],
            "station_id": ["TA01", "TA01"],
            "2m_temperature": [20.0, 21.0],
        }
    )
    passed, meta, _ = validate_temporal_boundary_integrity(
        oob_df,
        pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2024-01-02 00:00:00", tz="UTC"),
    )
    assert not passed
    assert meta["at_or_above_end_count"] == 1

    # 3. Physical bounds & sentinel failure
    bad_phys_df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=2, freq="1h"),
            "station_id": ["TA01", "TA01"],
            "2m_temperature": [295.0, 22.0],  # Unconverted Kelvin!
            "total_precipitation": [-5.0, -9999.9],
        }
    )
    passed, meta, _ = validate_physical_unit_bounds_and_sentinels(bad_phys_df, tahmo_spec)
    assert not passed
    assert meta["total_bound_violations"] >= 3
    assert meta["total_sentinel_leaks"] == 1

    # 4. Duplicate key & empty dataset failure
    dup_df = pd.DataFrame(
        {
            "time": [pd.Timestamp("2024-01-01 00:00:00")] * 2,
            "station_id": ["TA01", "TA01"],
            "2m_temperature": [20.0, 21.0],
        }
    )
    passed, meta, _ = validate_deduplication_and_non_empty(dup_df, tahmo_spec)
    assert not passed
    assert meta["duplicate_count"] == 1

    empty_ds = xr.Dataset()
    passed, _, _ = validate_deduplication_and_non_empty(empty_ds, era5_spec)
    assert not passed


def test_third_party_plugin_works_in_build_mashariki_definitions(tmp_path: Path) -> None:
    """Verify third-party @register_source plugin works in build_mashariki_definitions with zero core edits."""
    plugin_name = "test_chirps_plugin"
    plugin_spec = SourceSpec(
        name=plugin_name,
        modality="gridded",
        extractor_cls="placeholder:Placeholder",
        variables={"total_precipitation": CANONICAL_UNITS["total_precipitation"]},
        native_resolution="1D",
        default_partition_cadence="monthly",
        partition_start_date="2024-01-01",
        concurrency_key="test_chirps_http",
        max_concurrency=3,
        storage_format="zarr",
    )

    try:
        @register_source(plugin_spec, overwrite=True)
        class _DummyCHIRPSExtractor(BaseGriddedExtractor):
            extractor_name = plugin_name

            def __init__(self, output_dir: Optional[Path] = None, **kwargs: Any) -> None:
                self.output_dir = output_dir

            def extract(
                self,
                start_date: pd.Timestamp,
                end_date: pd.Timestamp,
                bbox: Optional[SpatialBoundingBox] = None,
                **kwargs: Any,
            ) -> xr.Dataset:
                times = pd.date_range(start_date, periods=3, freq="1D")
                lats = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
                lons = np.array([35.0, 36.0, 37.0], dtype=np.float32)
                return xr.Dataset(
                    data_vars={
                        "total_precipitation": (
                            ["time", "lat", "lon"],
                            np.full((len(times), len(lats), len(lons)), 3.2, dtype=np.float32),
                        )
                    },
                    coords={"time": times, "lat": lats, "lon": lons},
                )

        storage_cfg = MasharikiStorageConfig(root_dir=str(tmp_path))
        plugin_defs = build_mashariki_definitions(
            sources=[plugin_name],
            storage=storage_cfg,
            enable_checks=True,
        )
        expected_key = dg.AssetKey(["gridded", plugin_name])
        assert expected_key in set(plugin_defs.resolve_all_asset_keys())

        plugin_asset = list(plugin_defs.assets)[0]
        plugin_checks = list(plugin_defs.asset_checks)
        assert plugin_asset.op.tags["dagster/concurrency_key"] == "test_chirps_http"
        assert plugin_asset.op.tags["max_concurrency"] == "3"

        res = dg.materialize(
            [plugin_asset, *plugin_checks],
            partition_key="2024-01-01",
            resources={
                "storage": MasharikiStorageResource.from_config(storage_cfg),
                "zarr_io": ZarrGriddedIOManager(root_dir=str(tmp_path)),
            },
        )
        assert res.success
        assert all(ev.passed for ev in res.get_asset_check_evaluations())
        assert (tmp_path / "gridded" / plugin_name / "2024-01-01.zarr").exists()
    finally:
        SourceRegistry.unregister(plugin_name)


_mock_monthly_partitions = dg.MonthlyPartitionsDefinition(start_date="2023-01-01")


@dg.asset(partitions_def=_mock_monthly_partitions, io_manager_key="parquet_io")
def mock_partitioned_asset(context: dg.AssetExecutionContext) -> pd.DataFrame:
    pk = context.partition_key
    return pd.DataFrame(
        {
            "time": [pd.to_datetime(pk)],
            "station_id": ["TEST01"],
            "2m_temperature": [24.0],
        }
    )


def test_materialize_extraction_partitioned(tmp_path: Path) -> None:
    """Test materialize_extraction with explicit partitioned assets."""
    io_mgr = ParquetStationIOManager(root_dir=str(tmp_path))
    results = materialize_extraction(
        assets=[mock_partitioned_asset],
        partition_keys=["2023-01-01", "2023-02-01"],
        root_dir=tmp_path,
        resources={"parquet_io": io_mgr},
        show_progress=False,
    )

    assert len(results) == 2
    assert all(r.success for r in results)

    assert (tmp_path / "obs" / "mock_partitioned_asset" / "2023-01-01.parquet").exists()
    assert (tmp_path / "obs" / "mock_partitioned_asset" / "2023-02-01.parquet").exists()


def test_format_duration_and_storage_size(tmp_path: Path) -> None:
    """Verify duration formatting and PathResolver-backed partition storage size retrieval."""
    assert format_duration(65) == "01:05"
    assert format_duration(14) == "00:14"

    obs_dir = tmp_path / "obs" / "test_asset"
    obs_dir.mkdir(parents=True, exist_ok=True)
    p_file = obs_dir / "2023-01-01.parquet"
    p_file.write_bytes(b"x" * 1024)

    sz = get_partition_storage_size(tmp_path, "test_asset", "2023-01-01")
    assert sz == 1024


def test_dagster_tahmo_raw_and_controlled_coexistence_with_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Dagster materialize_extraction supports TAHMO dataset='raw' and
    include_quality_flags=True independently of 'controlled', passes blocking
    asset checks, writes Parquet schema metadata and manifest.json, and round-trips
    into MasharikiWeatherDataset(..., tahmo_dataset=...).
    """
    import json
    import pyarrow.parquet as pq
    from masharikiweather.dataset import MasharikiWeatherDataset
    from masharikiweather.extract.apis.registry import SourceRegistry

    captured_calls: List[Dict[str, Any]] = []

    class _TieredStubTAHMO:
        def __init__(
            self,
            output_dir: Path,
            dataset: str = "controlled",
            include_quality_flags: bool = False,
            **kwargs: Any,
        ) -> None:
            self.output_dir = Path(output_dir)
            self.dataset = dataset
            self.include_quality_flags = include_quality_flags
            captured_calls.append(
                {
                    "output_dir": self.output_dir,
                    "dataset": self.dataset,
                    "include_quality_flags": self.include_quality_flags,
                }
            )

        def get_stations(self, bbox: Any = None) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "station_id": "TA00101",
                        "station_name": "Nyeri Test",
                        "latitude": -0.42,
                        "longitude": 36.95,
                        "elevation": 1765.0,
                        "country": "KE",
                        "network": "tahmo",
                        "source": "tahmo",
                    }
                ]
            )

        def extract(
            self,
            start_date: pd.Timestamp,
            end_date: pd.Timestamp,
            include_quality_flags: Optional[bool] = None,
            **kwargs: Any,
        ) -> Dict[str, pd.DataFrame]:
            times = pd.date_range(start_date, periods=3, freq="1h", tz="UTC")
            if self.dataset == "raw":
                payload: Dict[str, Any] = {
                    "2m_temperature": [20.0, 42.0, 22.0],
                    "total_precipitation": [0.0, 1.5, 0.0],
                }
            else:
                payload = {
                    "2m_temperature": [20.0, np.nan, 22.0],
                    "total_precipitation": [0.0, 1.5, 0.0],
                }
            use_qf = (
                self.include_quality_flags
                if include_quality_flags is None
                else bool(include_quality_flags)
            )
            if use_qf:
                payload["2m_temperature_quality_flag"] = [1.0, 0.0, 1.0]
            return {"TA00101": pd.DataFrame(payload, index=pd.DatetimeIndex(times, name="time"))}

    monkeypatch.setattr(
        SourceRegistry,
        "resolve_extractor_class",
        classmethod(lambda cls, name: _TieredStubTAHMO),
    )

    storage_cfg = MasharikiStorageConfig(root_dir=str(tmp_path))
    mw_defs = build_mashariki_definitions(
        sources=["tahmo"],
        partitions_def=tahmo_partitions,
        storage=storage_cfg,
        enable_checks=True,
    )
    tahmo_asset = next(a for a in mw_defs.assets if a.key == ASSET_KEY_TAHMO)
    tahmo_checks = [
        c for c in mw_defs.asset_checks
        if any(spec.asset_key == ASSET_KEY_TAHMO for spec in c.check_specs)
    ]

    # 1. Materialize raw tier with quality flags + blocking asset checks
    res_raw = materialize_extraction(
        assets=[tahmo_asset, *tahmo_checks],
        partition_keys=["2023-02-01"],
        root_dir=tmp_path,
        dataset="raw",
        include_quality_flags=True,
        show_progress=False,
    )
    assert res_raw[0].success
    assert all(ev.passed for ev in res_raw[0].get_asset_check_evaluations())

    # 2. Materialize controlled tier into isolated sibling directory
    res_ctrl = materialize_extraction(
        assets=[tahmo_asset, *tahmo_checks],
        partition_keys=["2023-02-01"],
        root_dir=tmp_path,
        dataset="controlled",
        show_progress=False,
    )
    assert res_ctrl[0].success
    assert all(ev.passed for ev in res_ctrl[0].get_asset_check_evaluations())

    resolver = PathResolver(tmp_path)
    raw_pq = resolver.obs_partition_path("tahmo", "2023-02-01", dataset_tier="raw")
    ctrl_pq = resolver.obs_partition_path("tahmo", "2023-02-01", dataset_tier="controlled")
    assert raw_pq.is_file()
    assert ctrl_pq.is_file()
    assert pq.read_schema(raw_pq).metadata[b"mw_dataset"] == b"raw"
    assert pq.read_schema(raw_pq).metadata[b"mw_include_quality_flags"] == b"True"
    assert pq.read_schema(ctrl_pq).metadata[b"mw_dataset"] == b"controlled"

    raw_manifest = json.loads((raw_pq.parent / "manifest.json").read_text(encoding="utf-8"))
    assert raw_manifest["dataset"] == "raw"
    assert raw_manifest["quality_control_applied"] is False
    assert raw_manifest["include_quality_flags"] is True
    assert raw_manifest["artifacts"]["2023-02-01"]["filename"] == "2023-02-01.parquet"

    assert captured_calls[0]["dataset"] == "raw"
    assert captured_calls[0]["include_quality_flags"] is True
    assert captured_calls[1]["dataset"] == "controlled"

    # 3. Round-trip into MasharikiWeatherDataset by tier
    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
    ds_raw = MasharikiWeatherDataset(
        root_dir=str(tmp_path),
        source_obs=["tahmo"],
        years=[2023],
        tahmo_dataset="raw",
        use_hf=False,
    )
    ds_ctrl = MasharikiWeatherDataset(
        root_dir=str(tmp_path),
        source_obs=["tahmo"],
        years=[2023],
        tahmo_dataset="controlled",
        use_hf=False,
    )
    assert ("TA00101", "2m_temperature_quality_flag") not in ds_raw.observations.columns
    assert ds_raw.observations.loc[pd.Timestamp("2023-02-01 01:00:00"), ("TA00101", "2m_temperature")] == pytest.approx(42.0)
    assert np.isnan(ds_ctrl.observations.loc[pd.Timestamp("2023-02-01 01:00:00"), ("TA00101", "2m_temperature")])
    ds_raw.close()
    ds_ctrl.close()
