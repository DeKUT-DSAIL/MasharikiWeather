"""
Unit and end-to-end tests for the declarative SourceRegistry plugin architecture (`MW-60`).

Verifies:
1. Third-party gridded (`BaseGriddedExtractor`) and station (`BaseStationExtractor`)
   plugins registered via `@register_source` work seamlessly across `SourceRegistry`,
   `extract_gridded` / `extract_stations`, `PathResolver`, `MasharikiWeatherDataset`,
   and `build_mashariki_definitions` (including blocking `@asset_check` gates) with
   zero edits to core modules.
2. `SourceRegistry.discover_entry_point_plugins()` discovers mocked
   `importlib.metadata.entry_points` plugins in group `"masharikiweather.sources"`
   lazily while isolating malformed/failing entry points.
3. `SourceRegistry.list_sources()` and `SourceRegistry.get("era5")` preserve bare
   import isolation (`MW-24`) without importing optional dependencies.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import dagster as dg
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.dataset import (
    MasharikiWeatherDataset,
    extract_gridded,
    extract_stations,
)
from masharikiweather.extract.apis.base import (
    BaseGriddedExtractor,
    BaseStationExtractor,
    SpatialBoundingBox,
    enforce_wgs84_crs,
)
from masharikiweather.extract.apis.dagster_io import (
    MasharikiStorageConfig,
    MasharikiStorageResource,
    ParquetStationIOManager,
    ZarrGriddedIOManager,
)
from masharikiweather.extract.apis.dagster_assets import get_source_asset_key
from masharikiweather.extract.apis.dagster_pipeline import build_mashariki_definitions
from masharikiweather.extract.apis.registry import (
    SourceRegistry,
    SourceSpec,
    normalize_source_name,
    register_source,
)
from masharikiweather.extract.apis.resilience import atomic_write_parquet, atomic_write_zarr
from masharikiweather.extract.apis.storage import MetadataCatalogWriter, PathResolver
from masharikiweather.extract.apis.units import CANONICAL_UNITS


def _restore_registry_state(
    plugin_names: Sequence[str],
    saved_ep_groups: Optional[set[str]] = None,
) -> None:
    """Cleanly unregister test plugins and restore entry-point discovery state."""
    for name in plugin_names:
        SourceRegistry.unregister(name)
    if saved_ep_groups is not None:
        with SourceRegistry._lock:
            SourceRegistry._loaded_entry_point_groups = set(saved_ep_groups)


def test_third_party_plugin_works_in_dataset_and_dagster_without_core_edits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify third-party gridded and station plugins work end-to-end across
    SourceRegistry, extract_gridded/extract_stations, PathResolver,
    MasharikiWeatherDataset, and build_mashariki_definitions with zero core edits.
    """
    gridded_name = "chirps"
    station_name = "kmd_aws_plugin"

    assert not SourceRegistry.has(gridded_name)
    assert not SourceRegistry.has(station_name)

    gridded_spec = SourceSpec(
        name=gridded_name,
        modality="gridded",
        extractor_cls="placeholder:Placeholder",
        variables={"total_precipitation": CANONICAL_UNITS["total_precipitation"]},
        aliases=("chirps-v2", "chirps_plugin"),
        native_resolution="1D",
        default_partition_cadence="monthly",
        partition_start_date="2024-01-01",
        concurrency_key="chirps_plugin_http",
        max_concurrency=3,
        storage_format="zarr",
        description="Synthetic third-party CHIRPS gridded precipitation plugin.",
    )

    station_spec = SourceSpec(
        name=station_name,
        modality="station",
        extractor_cls="placeholder:Placeholder",
        variables={
            "2m_temperature": CANONICAL_UNITS["2m_temperature"],
            "total_precipitation": CANONICAL_UNITS["total_precipitation"],
        },
        aliases=("kmd-aws", "kmd_plugin"),
        native_resolution="1D",
        default_partition_cadence="monthly",
        partition_start_date="2024-01-01",
        concurrency_key="kmd_aws_http",
        max_concurrency=2,
        storage_format="parquet",
        description="Synthetic third-party KMD AWS ground station plugin.",
    )

    try:
        @register_source(gridded_spec, overwrite=True)
        class _DummyThirdPartyGriddedExtractor(BaseGriddedExtractor):
            extractor_name = gridded_name

            def __init__(
                self,
                output_dir: Optional[Union[str, Path]] = None,
                **kwargs: Any,
            ) -> None:
                self.output_dir = Path(output_dir) if output_dir is not None else Path(".")

            def extract(
                self,
                start_date: Any,
                end_date: Any,
                bbox: Optional[SpatialBoundingBox] = None,
                variables: Optional[Sequence[str]] = None,
                save_zarr: bool = False,
                **kwargs: Any,
            ) -> Union[xr.Dataset, Path]:
                s_ts = pd.Timestamp(start_date).tz_localize(None)
                e_ts = pd.Timestamp(end_date).tz_localize(None)
                day_end = min(e_ts.normalize(), s_ts.normalize() + pd.Timedelta(days=2))
                times = pd.date_range(s_ts.normalize(), day_end, freq="1D")
                lats = np.array([-1.5, -0.5, 0.5], dtype=np.float32)
                lons = np.array([36.0, 37.0, 38.0], dtype=np.float32)
                precip = np.full((len(times), len(lats), len(lons)), 7.5, dtype=np.float32)
                ds_grid = enforce_wgs84_crs(
                    xr.Dataset(
                        data_vars={
                            "total_precipitation": (
                                ["time", "lat", "lon"],
                                precip,
                                {"units": "mm"},
                            )
                        },
                        coords={"time": times, "lat": lats, "lon": lons},
                    ),
                    standardize_names=False,
                )
                if save_zarr:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    out_zarr = self.output_dir / f"{s_ts.year}.zarr"
                    atomic_write_zarr(ds_grid, out_zarr, zarr_format=3, consolidated=False)
                    return out_zarr
                return ds_grid

        @register_source(station_spec, overwrite=True)
        class _DummyThirdPartyStationExtractor(BaseStationExtractor):
            extractor_name = station_name

            def __init__(
                self,
                output_dir: Optional[Union[str, Path]] = None,
                **kwargs: Any,
            ) -> None:
                self.output_dir = Path(output_dir) if output_dir is not None else Path(".")

            def get_stations(
                self,
                bbox: Optional[SpatialBoundingBox] = None,
            ) -> pd.DataFrame:
                return pd.DataFrame(
                    [
                        {
                            "station_id": "KMD_NYERI",
                            "station_name": "KMD Nyeri AWS",
                            "latitude": -0.5,
                            "longitude": 37.0,
                            "elevation": 1765.0,
                            "country": "KE",
                            "network": station_name,
                        },
                        {
                            "station_id": "KMD_NAIROBI",
                            "station_name": "KMD Nairobi AWS",
                            "latitude": -1.25,
                            "longitude": 36.8,
                            "elevation": 1680.0,
                            "country": "KE",
                            "network": station_name,
                        },
                    ]
                )

            def extract(
                self,
                start_date: Any,
                end_date: Any,
                bbox: Optional[SpatialBoundingBox] = None,
                variables: Optional[Sequence[str]] = None,
                save_parquet: bool = False,
                **kwargs: Any,
            ) -> Union[pd.DataFrame, Dict[str, Path]]:
                s_ts = pd.Timestamp(start_date).tz_localize(None)
                e_ts = pd.Timestamp(end_date).tz_localize(None)
                day_end = min(e_ts.normalize(), s_ts.normalize() + pd.Timedelta(days=2))
                times = pd.date_range(s_ts.normalize(), day_end, freq="1D")
                rows: List[Dict[str, Any]] = []
                for ts in times:
                    rows.append(
                        {
                            "time": ts,
                            "station_id": "KMD_NYERI",
                            "2m_temperature": 21.2,
                            "total_precipitation": 3.4,
                        }
                    )
                    rows.append(
                        {
                            "time": ts,
                            "station_id": "KMD_NAIROBI",
                            "2m_temperature": 23.6,
                            "total_precipitation": 1.1,
                        }
                    )
                obs_df = pd.DataFrame(rows)
                if save_parquet:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    out_pq = self.output_dir / f"{s_ts.year}.parquet"
                    atomic_write_parquet(obs_df, out_pq, index=False)
                    return {str(s_ts.year): out_pq}
                return obs_df

        # 1. Verify SourceRegistry lookup, alias normalization, listing, and variable resolution
        assert issubclass(_DummyThirdPartyGriddedExtractor, BaseGriddedExtractor)
        assert issubclass(_DummyThirdPartyStationExtractor, BaseStationExtractor)
        assert normalize_source_name("chirps-v2") == gridded_name
        assert normalize_source_name("kmd-aws") == station_name
        assert SourceRegistry.get(gridded_name).modality == "gridded"
        assert SourceRegistry.get("chirps-v2").name == gridded_name
        assert SourceRegistry.get(station_name).modality == "station"
        assert SourceRegistry.get("kmd-aws").name == station_name
        assert gridded_name in SourceRegistry.list_sources()
        assert gridded_name in SourceRegistry.list_sources(modality="gridded")
        assert station_name in SourceRegistry.list_sources()
        assert station_name in SourceRegistry.list_sources(modality="station")
        assert SourceRegistry.resolve_extractor_class("chirps-v2") is _DummyThirdPartyGriddedExtractor
        assert SourceRegistry.resolve_extractor_class("kmd-aws") is _DummyThirdPartyStationExtractor
        assert SourceRegistry.resolve_variable(gridded_name, "total_precipitation").canonical_unit == "mm"
        assert SourceRegistry.resolve_variable(station_name, "2m_temperature").canonical_unit == "degC"

        # 2. Verify top-level extract_gridded / extract_stations dispatch to plugins via PathResolver
        data_root = tmp_path / "dataset_root"
        resolver = PathResolver(data_root)

        gridded_out = extract_gridded(
            source="chirps-v2",
            start_date="2024-01-01",
            end_date="2024-01-03",
            output_dir=resolver.gridded_dir(gridded_name),
            save_zarr=True,
            show_progress=False,
        )
        assert isinstance(gridded_out, Path)
        assert gridded_out == resolver.gridded_partition_path(gridded_name, "2024")
        assert gridded_out.exists()

        station_out = extract_stations(
            source="kmd-aws",
            start_date="2024-01-01",
            end_date="2024-01-03",
            output_dir=resolver.obs_dir(station_name),
            save_parquet=True,
            show_progress=False,
        )
        assert isinstance(station_out, dict)
        assert station_out["2024"] == resolver.obs_partition_path(station_name, "2024")
        assert station_out["2024"].is_file()

        # Persist canonical station metadata catalogs via MetadataCatalogWriter
        catalog_writer = MetadataCatalogWriter(path_resolver=resolver)
        catalog_writer.write_installation(
            station_name,
            _DummyThirdPartyStationExtractor().get_stations(),
        )
        catalog_writer.write_parameters(
            station_name,
            [
                {
                    "parameter_id": "2m_temperature",
                    "parameter": "2m_temperature",
                    "standard_name": "air_temperature",
                    "units": "degC",
                    "physical_type": "PHYSICAL",
                    "resampling_method": "mean",
                    "source": station_name,
                },
                {
                    "parameter_id": "total_precipitation",
                    "parameter": "total_precipitation",
                    "standard_name": "precipitation_amount",
                    "units": "mm",
                    "physical_type": "PRECIPITATION",
                    "resampling_method": "sum",
                    "source": station_name,
                },
            ],
        )

        # 3. Verify MasharikiWeatherDataset loads BOTH plugin Parquet & Zarr via canonical PathResolver
        monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
        with MasharikiWeatherDataset(
            root_dir=data_root,
            source_obs=[station_name],
            years=[2024],
            use_hf=False,
        ) as ds:
            assert set(ds.stations_table.index) == {"KMD_NYERI", "KMD_NAIROBI"}
            assert ds.stations_table.loc["KMD_NYERI", "elevation"] == pytest.approx(1765.0)
            assert not ds.observations.empty
            assert ("KMD_NYERI", "2m_temperature") in ds.observations.columns
            assert ds.observations.loc[
                pd.Timestamp("2024-01-01"),
                ("KMD_NYERI", "2m_temperature"),
            ] == pytest.approx(21.2)

            gridded_dfs, gridded_masks = ds.get_gridded_for_stations(
                groups=[gridded_name],
                stations=["KMD_NYERI", "KMD_NAIROBI"],
                variables=["total_precipitation"],
                interpolation="bilinear",
            )
            assert gridded_name in gridded_dfs
            grid_df = gridded_dfs[gridded_name]
            assert ("KMD_NYERI", "total_precipitation") in grid_df.columns
            assert ("KMD_NAIROBI", "total_precipitation") in grid_df.columns
            np.testing.assert_allclose(
                grid_df[("KMD_NYERI", "total_precipitation")].values,
                7.5,
                atol=1e-5,
            )
            assert bool(gridded_masks[gridded_name][("KMD_NYERI", "total_precipitation")].all())

        # 4. Verify build_mashariki_definitions materializes BOTH plugin assets + passes blocking checks
        dagster_root = tmp_path / "dagster_root"
        storage_cfg = MasharikiStorageConfig(root_dir=str(dagster_root))
        plugin_defs = build_mashariki_definitions(
            sources=[gridded_name, station_name],
            storage=storage_cfg,
            enable_checks=True,
        )

        all_keys = set(plugin_defs.resolve_all_asset_keys())
        gridded_key = get_source_asset_key(gridded_name)
        station_key = get_source_asset_key(station_name)
        assert gridded_key == dg.AssetKey(["gridded", gridded_name])
        assert station_key == dg.AssetKey(["station", station_name])
        assert gridded_key in all_keys
        assert station_key in all_keys

        assets_by_key = {a.key: a for a in plugin_defs.assets}
        assert assets_by_key[gridded_key].op.tags["dagster/concurrency_key"] == "chirps_plugin_http"
        assert assets_by_key[gridded_key].op.tags["max_concurrency"] == "3"
        assert assets_by_key[station_key].op.tags["dagster/concurrency_key"] == "kmd_aws_http"
        assert assets_by_key[station_key].op.tags["max_concurrency"] == "2"

        blocking_checks = [
            chk for chk in plugin_defs.asset_checks
            if any(spec.blocking for spec in chk.check_specs)
        ]
        assert len(blocking_checks) == 8  # 4 blocking checks per plugin asset

        res_dg = dg.materialize(
            [assets_by_key[gridded_key], assets_by_key[station_key], *blocking_checks],
            partition_key="2024-01-01",
            resources={
                "storage": MasharikiStorageResource.from_config(storage_cfg),
                "parquet_io": ParquetStationIOManager(root_dir=str(dagster_root)),
                "zarr_io": ZarrGriddedIOManager(root_dir=str(dagster_root)),
            },
        )
        assert res_dg.success
        evals = res_dg.get_asset_check_evaluations()
        assert len(evals) == 8
        assert all(ev.passed for ev in evals)

        dg_resolver = PathResolver(dagster_root)
        assert dg_resolver.gridded_partition_path(gridded_name, "2024-01-01").exists()
        assert dg_resolver.obs_partition_path(station_name, "2024-01-01").is_file()
        assert dg_resolver.obs_installation_path(station_name).is_file()
        assert dg_resolver.obs_parameters_path(station_name).is_file()

        # Verify Dagster-materialized plugin station partition also loads directly in MasharikiWeatherDataset
        with MasharikiWeatherDataset(
            root_dir=dagster_root,
            source_obs=[station_name],
            years=[2024],
            use_hf=False,
        ) as ds_from_dg:
            assert set(ds_from_dg.stations_table.index) == {"KMD_NYERI", "KMD_NAIROBI"}
            assert ("KMD_NAIROBI", "2m_temperature") in ds_from_dg.observations.columns
            assert ds_from_dg.observations.loc[
                pd.Timestamp("2024-01-01"),
                ("KMD_NAIROBI", "2m_temperature"),
            ] == pytest.approx(23.6)
    finally:
        _restore_registry_state([gridded_name, station_name])


def test_novel_third_party_gridded_plugin_zarr_and_dagster(tmp_path: Path) -> None:
    """Verify an arbitrary brand-new gridded source name works in extract_gridded, PathResolver, and Dagster."""
    novel_name = "acme_radar_v1"
    novel_spec = SourceSpec(
        name=novel_name,
        modality="gridded",
        extractor_cls="placeholder:Placeholder",
        variables={"total_precipitation": CANONICAL_UNITS["total_precipitation"]},
        native_resolution="1h",
        default_partition_cadence="monthly",
        partition_start_date="2024-01-01",
        concurrency_key="acme_radar_http",
        max_concurrency=2,
        storage_format="zarr",
    )

    try:
        @register_source(novel_spec, overwrite=True)
        class _AcmeRadarExtractor(BaseGriddedExtractor):
            extractor_name = novel_name

            def __init__(self, output_dir: Optional[Union[str, Path]] = None, **kwargs: Any) -> None:
                self.output_dir = Path(output_dir) if output_dir is not None else Path(".")

            def extract(
                self,
                start_date: Any,
                end_date: Any,
                bbox: Optional[SpatialBoundingBox] = None,
                save_zarr: bool = False,
                **kwargs: Any,
            ) -> Union[xr.Dataset, Path]:
                s_ts = pd.Timestamp(start_date).tz_localize(None)
                times = pd.date_range(s_ts.normalize(), periods=3, freq="1h")
                ds_grid = enforce_wgs84_crs(
                    xr.Dataset(
                        data_vars={
                            "total_precipitation": (
                                ["time", "lat", "lon"],
                                np.full((3, 2, 2), 4.2, dtype=np.float32),
                                {"units": "mm"},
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
                if save_zarr:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    out_path = self.output_dir / f"{s_ts.year}.zarr"
                    atomic_write_zarr(ds_grid, out_path, zarr_format=3, consolidated=False)
                    return out_path
                return ds_grid

        resolver = PathResolver(tmp_path)
        zarr_path = extract_gridded(
            source=novel_name,
            start_date="2024-02-01",
            end_date="2024-02-01",
            output_dir=resolver.gridded_dir(novel_name),
            save_zarr=True,
            show_progress=False,
        )
        assert zarr_path == resolver.gridded_partition_path(novel_name, "2024")
        assert zarr_path.exists()

        with MasharikiWeatherDataset(root_dir=tmp_path, source_obs=[], years=[2024], use_hf=False) as ds:
            opened = ds._open_gridded_zarr(novel_name, 2024, lazy=True)
            assert opened is not None
            assert "total_precipitation" in opened.data_vars
            np.testing.assert_allclose(opened["total_precipitation"].values, 4.2, atol=1e-5)
            opened.close()

        storage_cfg = MasharikiStorageConfig(root_dir=str(tmp_path / "dg"))
        novel_defs = build_mashariki_definitions(
            sources=[novel_name],
            storage=storage_cfg,
            enable_checks=True,
        )
        asset_def = list(novel_defs.assets)[0]
        checks = list(novel_defs.asset_checks)
        res = dg.materialize(
            [asset_def, *checks],
            partition_key="2024-02-01",
            resources={
                "storage": MasharikiStorageResource.from_config(storage_cfg),
                "zarr_io": ZarrGriddedIOManager(root_dir=str(tmp_path / "dg")),
            },
        )
        assert res.success
        assert all(ev.passed for ev in res.get_asset_check_evaluations())
    finally:
        _restore_registry_state([novel_name])


def test_discover_entry_point_plugins_lazy_and_resilient(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Verify SourceRegistry.discover_entry_point_plugins() loads mocked
    importlib.metadata.entry_points plugins in group 'masharikiweather.sources'
    lazily while logging and skipping failing third-party entry points.
    """
    ep_names = ["ep_direct_plugin", "ep_hook_plugin", "ep_batch_a", "ep_batch_b"]
    saved_groups = set(SourceRegistry._loaded_entry_point_groups)

    direct_spec = SourceSpec(
        name="ep_direct_plugin",
        modality="gridded",
        extractor_cls="nonexistent_lazy_mod:NeverImportedYet",
        variables={"total_precipitation": CANONICAL_UNITS["total_precipitation"]},
        storage_format="zarr",
    )
    hook_spec = SourceSpec(
        name="ep_hook_plugin",
        modality="station",
        extractor_cls="nonexistent_lazy_mod:StationLazyClass",
        variables={"2m_temperature": CANONICAL_UNITS["2m_temperature"]},
        storage_format="parquet",
    )
    batch_spec_a = SourceSpec(
        name="ep_batch_a",
        modality="point",
        extractor_cls="nonexistent_lazy_mod:PointA",
        variables={"2m_temperature": CANONICAL_UNITS["2m_temperature"]},
        storage_format="parquet",
    )
    batch_spec_b = SourceSpec(
        name="ep_batch_b",
        modality="point",
        extractor_cls="nonexistent_lazy_mod:PointB",
        variables={"wind_speed": CANONICAL_UNITS["wind_speed"]},
        storage_format="parquet",
    )

    class _MockEntryPoint:
        def __init__(self, name: str, loader: Any) -> None:
            self.name = name
            self._loader = loader

        def load(self) -> Any:
            return self._loader()

    def _broken_loader() -> Any:
        raise ImportError("simulated broken third-party plugin")

    fake_entries = [
        _MockEntryPoint("direct_spec_ep", lambda: direct_spec),
        _MockEntryPoint("callable_hook_ep", lambda: (lambda: hook_spec)),
        _MockEntryPoint("batch_hook_ep", lambda: (lambda: [batch_spec_a, batch_spec_b])),
        _MockEntryPoint("broken_ep", _broken_loader),
    ]

    def _fake_entry_points(*, group: Optional[str] = None) -> List[_MockEntryPoint]:
        if group == "masharikiweather.sources":
            return fake_entries
        return []

    try:
        monkeypatch.setattr("importlib.metadata.entry_points", _fake_entry_points)
        with SourceRegistry._lock:
            SourceRegistry._loaded_entry_point_groups.discard("masharikiweather.sources")

        with caplog.at_level("ERROR", logger="MasharikiWeather.Extract.Registry"):
            loaded_count = SourceRegistry.discover_entry_point_plugins("masharikiweather.sources")

        assert loaded_count == 4
        assert SourceRegistry.has("ep_direct_plugin")
        assert SourceRegistry.has("ep_hook_plugin")
        assert SourceRegistry.has("ep_batch_a")
        assert SourceRegistry.has("ep_batch_b")
        # Lazy string extractor_cls must NOT have triggered import of nonexistent_lazy_mod
        assert SourceRegistry.get("ep_direct_plugin").extractor_cls == "nonexistent_lazy_mod:NeverImportedYet"
        assert "nonexistent_lazy_mod" not in sys.modules
        assert any("broken_ep" in rec.message for rec in caplog.records)
    finally:
        _restore_registry_state(ep_names, saved_ep_groups=saved_groups)


def test_registry_list_and_get_do_not_import_optional_dependencies() -> None:
    """
    Verify in an isolated subprocess that SourceRegistry.list_sources() and
    SourceRegistry.get('era5') do NOT import optional dependencies (`MW-24`).
    """
    probe_code = """
import json
import sys
from masharikiweather.extract.apis.registry import SourceRegistry

all_sources = SourceRegistry.list_sources()
gridded_sources = SourceRegistry.list_sources(modality="gridded")
station_sources = SourceRegistry.list_sources(modality="station")
era5_spec = SourceRegistry.get("era5")

optional_deps = [
    "dagster",
    "cdsapi",
    "earthaccess",
    "h5py",
    "scipy",
    "requests",
    "cfgrib",
    "eccodes",
    "torch",
    "torch_geometric",
]
imported_optional = [mod for mod in optional_deps if mod in sys.modules]
print(json.dumps({
    "all_count": len(all_sources),
    "era5_in_gridded": "era5" in gridded_sources,
    "tahmo_in_station": "tahmo" in station_sources,
    "era5_extractor_cls": era5_spec.extractor_cls,
    "imported_optional": imported_optional,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["all_count"] >= 13
    assert payload["era5_in_gridded"] is True
    assert payload["tahmo_in_station"] is True
    assert payload["era5_extractor_cls"] == "masharikiweather.extract.apis.era5:ERA5Extractor"
    assert payload["imported_optional"] == [], (
        f"Optional dependencies were eagerly imported: {payload['imported_optional']}"
    )
