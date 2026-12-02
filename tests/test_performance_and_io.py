"""
Performance, Lazy IO, EELR Pressure-Level Slicing, and Handle-Closure Tests (`MW-38`).

Verifies:
1. Zarr stores open lazily with `chunks={}` (dask-backed lazy arrays) in both
   `MasharikiWeatherDataset._open_gridded_zarr` and `ZarrGriddedIOManager.load_input`.
2. `ParquetStationIOManager.handle_output` inspects `Path` outputs via zero-copy
   `pyarrow.parquet.read_metadata` without full `pd.read_parquet` / `pq.read_table` reloads.
3. `MasharikiWeatherDataset.get_gridded_for_stations` with EELR thermodynamic lapse-rate
   correction slices only `[850, 700]` pressure levels before `.load()`, never loading
   all 37 ERA5 pressure levels.
4. Zipped Zarr, multi-file NetCDF4, and `MasharikiWeatherDataset` context-manager handles
   close cleanly without file-descriptor or mapper leaks.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import dagster as dg
import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xarray as xr

from masharikiweather.dataset import MasharikiWeatherDataset
from masharikiweather.extract.apis.dagster_io import (
    ParquetStationIOManager,
    ZarrGriddedIOManager,
)
from masharikiweather.extract.apis.era5 import open_era5_netcdf
from masharikiweather.extract.apis.resilience import atomic_write_zarr

ERA5_37_PRESSURE_LEVELS: List[int] = [
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250,
    300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850,
    875, 900, 925, 950, 975, 1000,
]


def _build_37_level_era5_zarr(zarr_path: Path) -> Path:
    """
    Write a chunked Zarr v3 ERA5 dataset with all 37 standard pressure levels.

    Sets level 850 hPa (T=290.0 K, z=1500*g) and level 700 hPa (T=278.0 K, z=3000*g)
    so the exact empirical environmental lapse rate is EELR = 12.0 / 1500.0 = 0.008 K/m.
    """
    g = 9.80665
    times = pd.date_range("2023-01-01 00:00:00", periods=4, freq="1h")
    lats = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    lons = np.array([35.0, 36.0, 37.0], dtype=np.float32)
    levels = np.array(ERA5_37_PRESSURE_LEVELS, dtype=np.int32)

    n_t, n_l, n_y, n_x = len(times), len(levels), len(lats), len(lons)
    t3d = np.full((n_t, n_l, n_y, n_x), np.nan, dtype=np.float32)
    z3d = np.full((n_t, n_l, n_y, n_x), np.nan, dtype=np.float32)

    idx_850 = ERA5_37_PRESSURE_LEVELS.index(850)
    idx_700 = ERA5_37_PRESSURE_LEVELS.index(700)
    t3d[:, idx_850, :, :] = 290.0
    t3d[:, idx_700, :, :] = 278.0
    z3d[:, idx_850, :, :] = float(1500.0 * g)
    z3d[:, idx_700, :, :] = float(3000.0 * g)

    ds = xr.Dataset(
        data_vars={
            "2m_temperature": (
                ["time", "latitude", "longitude"],
                np.full((n_t, n_y, n_x), 22.0, dtype=np.float32),
                {"units": "degC"},
            ),
            "geopotential_at_surface": (
                ["time", "latitude", "longitude"],
                np.full((n_t, n_y, n_x), float(1000.0 * g), dtype=np.float32),
                {"units": "m**2 s**-2"},
            ),
            "temperature": (
                ["time", "level", "latitude", "longitude"],
                t3d,
                {"units": "K"},
            ),
            "geopotential": (
                ["time", "level", "latitude", "longitude"],
                z3d,
                {"units": "m**2 s**-2"},
            ),
        },
        coords={
            "time": times,
            "level": levels,
            "latitude": lats,
            "longitude": lons,
        },
    ).chunk({"time": 2, "level": 1, "latitude": 3, "longitude": 3})

    atomic_write_zarr(ds, zarr_path, zarr_format=3, consolidated=False)
    return zarr_path


def test_lazy_zarr_open_parquet_metadata_and_eelr_level_slicing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify MW-38 end-to-end IO & memory efficiency contracts:
    1. Zarr opens lazily with `chunks={}` (dask-backed arrays) in Dataset and ZarrGriddedIOManager.
    2. ParquetStationIOManager.handle_output inspects Path outputs via pyarrow.parquet.read_metadata
       without full pd.read_parquet or pq.read_table reload.
    3. MasharikiWeatherDataset.get_gridded_for_stations with EELR lapse-rate correction slices
       ONLY pressure levels [850, 700] before .load(), never loading all 37 pressure levels.
    4. Zipped Zarr and multi-file NetCDF4 handles close cleanly without leaks.
    """
    # ------------------------------------------------------------------
    # 1. Lazy Zarr opening with chunks={} (Dataset + ZarrGriddedIOManager)
    # ------------------------------------------------------------------
    data_root = tmp_path / "mw_root"
    era5_zarr = _build_37_level_era5_zarr(data_root / "gridded" / "era5" / "2023.zarr")

    open_zarr_chunks_seen: List[Any] = []
    orig_open_zarr = xr.open_zarr

    def _spy_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
        open_zarr_chunks_seen.append(kwargs.get("chunks"))
        return orig_open_zarr(*args, **kwargs)

    ds_obj = MasharikiWeatherDataset(
        root_dir=data_root,
        source_obs=[],
        years=[2023],
        rechunk=False,
        use_hf=False,
    )
    ds_obj.stations_table = pd.DataFrame(
        {
            "latitude": [0.0],
            "longitude": [36.0],
            "elevation": [2000.0],
            "network": ["tahmo"],
        },
        index=pd.Index(["ST_HIGH"], name="station_id"),
    )

    try:
        with patch("masharikiweather.dataset.xr.open_zarr", side_effect=_spy_open_zarr):
            lazy_ds = ds_obj._open_gridded_zarr("era5", 2023, lazy=True)
            assert lazy_ds is not None
            assert {} in open_zarr_chunks_seen
            assert lazy_ds["temperature"].chunks is not None
            assert lazy_ds["2m_temperature"].chunks is not None
            try:
                import dask.array as da

                assert isinstance(lazy_ds["temperature"].data, da.Array)
            except ImportError:
                pass
            lazy_ds.close()

        # Verify ZarrGriddedIOManager.load_input also opens lazily with chunks={}
        io_root = tmp_path / "zarr_io_root"
        zarr_io = ZarrGriddedIOManager(root_dir=str(io_root))
        out_ctx = dg.build_output_context(
            asset_key=dg.AssetKey(["gridded", "era5"]),
            partition_key="2023",
        )
        zarr_io.handle_output(out_ctx, era5_zarr)

        io_chunks_seen: List[Any] = []

        def _spy_io_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
            io_chunks_seen.append(kwargs.get("chunks"))
            return orig_open_zarr(*args, **kwargs)

        in_ctx = dg.build_input_context(
            asset_key=dg.AssetKey(["gridded", "era5"]),
            partition_key="2023",
        )
        with patch("masharikiweather.extract.apis.dagster_io.xr.open_zarr", side_effect=_spy_io_open_zarr):
            loaded_io_ds = zarr_io.load_input(in_ctx)
            assert io_chunks_seen == [{}]
            assert loaded_io_ds["temperature"].chunks is not None
            loaded_io_ds.close()

        # ------------------------------------------------------------------
        # 2. ParquetStationIOManager.handle_output uses pq.read_metadata only
        # ------------------------------------------------------------------
        staged_pq = tmp_path / "staged_obs.parquet"
        pd.DataFrame(
            {
                "time": pd.date_range("2023-01-01", periods=6, freq="1h"),
                "station_id": ["ST_HIGH"] * 6,
                "2m_temperature": [20.0, 21.0, 22.0, 23.0, 22.5, 21.5],
                "total_precipitation": [0.0, 0.5, 0.0, 1.2, 0.0, 0.0],
            }
        ).to_parquet(staged_pq, index=False)

        pq_meta_calls: List[Path] = []
        orig_read_metadata = pq.read_metadata

        def _spy_read_metadata(path: Any, *args: Any, **kwargs: Any) -> Any:
            pq_meta_calls.append(Path(path))
            return orig_read_metadata(path, *args, **kwargs)

        def _forbid_full_parquet_load(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Full Parquet table reload must not run during handle_output for Path inputs.")

        pq_store = tmp_path / "pq_io_root"
        pq_io = ParquetStationIOManager(root_dir=str(pq_store))

        @dg.asset(key=dg.AssetKey(["obs", "perf_station"]), io_manager_key="parquet_io")
        def perf_path_asset() -> Path:
            return staged_pq

        with monkeypatch.context() as mp:
            mp.setattr(pq, "read_metadata", _spy_read_metadata)
            mp.setattr(pd, "read_parquet", _forbid_full_parquet_load)
            mp.setattr(pq, "read_table", _forbid_full_parquet_load)
            res_pq = dg.materialize([perf_path_asset], resources={"parquet_io": pq_io})

        assert res_pq.success
        assert len(pq_meta_calls) == 1
        mat_ev = res_pq.get_asset_materialization_events()[0].materialization
        assert mat_ev.metadata["row_count"].value == 6
        assert mat_ev.metadata["num_columns"].value == 4
        assert mat_ev.metadata["size_bytes"].value > 0

        # ------------------------------------------------------------------
        # 3. EELR lapse-rate correction slices ONLY [850, 700] of 37 levels
        # ------------------------------------------------------------------
        loaded_level_sets: List[List[int]] = []
        orig_ds_load = xr.Dataset.load

        def _spy_ds_load(self_ds: xr.Dataset, **kwargs: Any) -> xr.Dataset:
            if "level" in self_ds.dims or "level" in self_ds.coords:
                lvl_vals = [int(v) for v in np.asarray(self_ds["level"].values).tolist()]
                loaded_level_sets.append(lvl_vals)
            return orig_ds_load(self_ds, **kwargs)

        with patch.object(xr.Dataset, "load", _spy_ds_load):
            gridded_dfs, mask_dfs = ds_obj.get_gridded_for_stations(
                groups=["era5"],
                stations=["ST_HIGH"],
                variables=["2m_temperature"],
            )

        assert len(loaded_level_sets) == 1
        assert loaded_level_sets[0] == [850, 700], (
            f"EELR must slice only [850, 700] before .load(), observed: {loaded_level_sets[0]}"
        )
        # Raw grid T2m = 295.15 K (22.0 degC) at z=1000 m; station z=2000 m (+1000 m);
        # Dynamic EELR = 0.008 K/m -> corrected T2m = 22.0 - 8.0 = 14.0 degC (not 15.5 degC from default 0.0065)
        t2m_vals = gridded_dfs["era5"][("ST_HIGH", "2m_temperature")].values
        np.testing.assert_allclose(t2m_vals, 14.0, atol=1e-4)
        assert bool(mask_dfs["era5"][("ST_HIGH", "2m_temperature")].all())

        # ------------------------------------------------------------------
        # 4. Zipped Zarr and NetCDF4 file handles close cleanly without leaks
        # ------------------------------------------------------------------
        small_zarr = tmp_path / "small_store.zarr"
        xr.Dataset(
            data_vars={
                "2m_temperature": (
                    ["time", "lat", "lon"],
                    np.full((2, 2, 2), 296.15, dtype=np.float32),
                    {"units": "K"},
                )
            },
            coords={
                "time": pd.date_range("2023-01-01", periods=2, freq="1h"),
                "lat": [-1.0, 0.0],
                "lon": [36.0, 37.0],
            },
        ).to_zarr(small_zarr, consolidated=False, zarr_format=3)

        zip_path = tmp_path / "small_store.zarr.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for item in small_zarr.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=str(item.relative_to(small_zarr)))

        zarr_close_events = 0
        mapper_fs_close_events = 0
        orig_get_mapper = fsspec.get_mapper

        def _tracked_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
            opened = orig_open_zarr(*args, **kwargs)
            prev_c = getattr(opened, "_close", None)

            def _count_zarr_close() -> None:
                nonlocal zarr_close_events
                zarr_close_events += 1
                if callable(prev_c):
                    prev_c()

            opened.set_close(_count_zarr_close)
            return opened

        def _tracked_get_mapper(*args: Any, **kwargs: Any) -> Any:
            mapper = orig_get_mapper(*args, **kwargs)
            fs_obj = getattr(mapper, "fs", None)
            if fs_obj is not None and hasattr(fs_obj, "close"):
                orig_fs_close = fs_obj.close

                def _count_fs_close() -> Any:
                    nonlocal mapper_fs_close_events
                    mapper_fs_close_events += 1
                    return orig_fs_close()

                fs_obj.close = _count_fs_close
            return mapper

        # 4a. Lazy zipped Zarr closes underlying zarr + fsspec zip fs on .close()
        with patch("masharikiweather.dataset.xr.open_zarr", side_effect=_tracked_open_zarr), \
             patch("masharikiweather.dataset.fsspec.get_mapper", side_effect=_tracked_get_mapper):
            zipped_lazy = ds_obj._open_zipped_zarr(str(zip_path), lazy=True)
            assert zipped_lazy is not None
            assert zarr_close_events == 0
            zipped_lazy.close()
        assert zarr_close_events == 1
        assert mapper_fs_close_events >= 1

        # 4b. Eager zipped Zarr (lazy=False) auto-closes handle before returning in-memory Dataset
        zarr_close_events = 0
        mapper_fs_close_events = 0
        with patch("masharikiweather.dataset.xr.open_zarr", side_effect=_tracked_open_zarr), \
             patch("masharikiweather.dataset.fsspec.get_mapper", side_effect=_tracked_get_mapper):
            zipped_eager = ds_obj._open_zipped_zarr(str(zip_path), lazy=False)
            assert zipped_eager is not None
            assert zarr_close_events == 1
            assert mapper_fs_close_events >= 1

        # 4c. Multi-file NetCDF4 open_era5_netcdf closes every opened NetCDF4 handle on .close()
        nc_files: List[Path] = []
        for idx_nc, day_str in enumerate(("2023-02-01", "2023-02-02")):
            nc_p = tmp_path / f"era5_part_{idx_nc}.nc"
            xr.Dataset(
                data_vars={
                    "t2m": (
                        ["valid_time", "latitude", "longitude"],
                        np.full((2, 2, 2), 294.15 + idx_nc, dtype=np.float32),
                        {"units": "K"},
                    )
                },
                coords={
                    "valid_time": pd.date_range(day_str, periods=2, freq="1h"),
                    "latitude": [1.0, 0.0],
                    "longitude": [36.0, 37.0],
                },
            ).to_netcdf(nc_p)
            nc_files.append(nc_p)

        nc_close_events = 0
        orig_open_lazy = __import__(
            "masharikiweather.extract.apis.era5",
            fromlist=["_open_dataset_lazy"],
        )._open_dataset_lazy

        def _tracked_open_nc(p_str: str, engine: Any = None, **kw: Any) -> xr.Dataset:
            raw_nc = orig_open_lazy(p_str, engine=engine, **kw)
            prev_c = getattr(raw_nc, "_close", None)
            assert callable(prev_c)

            def _count_nc_close() -> None:
                nonlocal nc_close_events
                nc_close_events += 1
                prev_c()

            raw_nc.set_close(_count_nc_close)
            return raw_nc

        with patch("masharikiweather.extract.apis.era5._open_dataset_lazy", side_effect=_tracked_open_nc):
            combined_nc = open_era5_netcdf(nc_files, harmonize=True)
            assert combined_nc.sizes["time"] == 4
            assert nc_close_events == 0
            combined_nc.close()
        assert nc_close_events == 2
    finally:
        ds_obj.close()


def test_dataset_context_manager_closes_cached_obs_and_topo_handles(tmp_path: Path) -> None:
    """Verify MasharikiWeatherDataset.__exit__ closes cached _obs_zarr and _topo_ds handles cleanly."""
    topo_dir = tmp_path / "topography"
    topo_dir.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        data_vars={"dem": (["lat", "lon"], np.full((2, 2), 1600.0, dtype=np.float32))},
        coords={"lat": [-1.0, 0.0], "lon": [36.0, 37.0]},
    ).to_zarr(topo_dir / "africa_topography.zarr", consolidated=False, zarr_format=3)

    closed_handles: List[str] = []

    with MasharikiWeatherDataset(root_dir=tmp_path, source_obs=[], years=[2023], use_hf=False) as ds:
        topo = ds.load_topography()
        assert topo is not None
        prev_topo_close = getattr(topo, "_close", None)

        def _track_topo_close() -> None:
            closed_handles.append("topo")
            if callable(prev_topo_close):
                prev_topo_close()

        topo.set_close(_track_topo_close)

        dummy_obs_ds = xr.Dataset(data_vars={"x": (["time"], [1.0])}, coords={"time": [0]})
        dummy_obs_ds.set_close(lambda: closed_handles.append("obs"))
        ds._obs_zarr["tahmo"] = dummy_obs_ds

    assert "topo" in closed_handles
    assert "obs" in closed_handles
