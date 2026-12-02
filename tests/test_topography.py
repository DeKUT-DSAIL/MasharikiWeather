import os
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.dataset import MasharikiWeatherDataset
from masharikiweather.extract.apis.base import SpatialBoundingBox


@pytest.fixture
def synthetic_topography_zarr(tmp_path: Path) -> Path:
    """
    Create a synthetic regular-grid Zarr dataset modeling the 17 African
    topography variables at high spatial resolution.

    Mathematical docstring:
        Grid dimensions: lat=10, lon=10 covering equatorial East Africa [-1.0, 1.0] lat, [35.0, 37.0] lon.
        Data variables: dem, Slope, Aspect, LandCover, DistanceToWater, TPI_2000M, STD_2000M, etc.
    """
    lats = np.linspace(1.0, -1.0, 10)
    lons = np.linspace(35.0, 37.0, 10)

    rng = np.random.default_rng(42)

    data_vars = {
        "dem": (["lat", "lon"], (1500.0 + 300.0 * np.outer(np.sin(lats), np.cos(lons))).astype(np.float32)),
        "Slope": (["lat", "lon"], np.abs(5.0 * np.outer(np.cos(lats), np.sin(lons))).astype(np.float32)),
        "Aspect": (["lat", "lon"], (180.0 + 170.0 * np.outer(np.sin(lats), np.sin(lons))).astype(np.float32)),
        "LandCover": (["lat", "lon"], rng.choice([10, 20, 30, 40, 50], size=(10, 10)).astype(np.float32)),
        "DistanceToWater": (["lat", "lon"], np.full((10, 10), 12500.0, dtype=np.float32)),
        "ASPECT_2000M_SIGRATIO1": (["lat", "lon"], (120.0 + 50.0 * np.outer(np.cos(lats), np.cos(lons))).astype(np.float32)),
        "ASPECT_10000M_SIGRATIO1": (["lat", "lon"], (130.0 + 40.0 * np.outer(np.cos(lats), np.cos(lons))).astype(np.float32)),
        "SLOPE_2000M_SIGRATIO1": (["lat", "lon"], np.full((10, 10), 2.5, dtype=np.float32)),
        "SLOPE_10000M_SIGRATIO1": (["lat", "lon"], np.full((10, 10), 1.8, dtype=np.float32)),
        "SN_DERIVATIVE_2000M_SIGRATIO1": (["lat", "lon"], np.full((10, 10), -0.015, dtype=np.float32)),
        "SN_DERIVATIVE_10000M_SIGRATIO1": (["lat", "lon"], np.full((10, 10), -0.010, dtype=np.float32)),
        "WE_DERIVATIVE_2000M_SIGRATIO1": (["lat", "lon"], np.full((10, 10), 0.020, dtype=np.float32)),
        "WE_DERIVATIVE_10000M_SIGRATIO1": (["lat", "lon"], np.full((10, 10), 0.012, dtype=np.float32)),
        "STD_2000M": (["lat", "lon"], np.full((10, 10), 45.0, dtype=np.float32)),
        "STD_10000M": (["lat", "lon"], np.full((10, 10), 110.0, dtype=np.float32)),
        "TPI_2000M": (["lat", "lon"], np.full((10, 10), 12.0, dtype=np.float32)),
        "TPI_10000M": (["lat", "lon"], np.full((10, 10), -25.0, dtype=np.float32)),
    }

    ds = xr.Dataset(data_vars=data_vars, coords={"lat": lats, "lon": lons})
    topo_dir = tmp_path / "topography"
    topo_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = topo_dir / "africa_topography.zarr"
    ds.to_zarr(zarr_path, consolidated=False, zarr_format=3)
    return zarr_path


@pytest.fixture
def mock_dataset_with_stations(tmp_path: Path) -> MasharikiWeatherDataset:
    """Construct a minimal dataset instance with stations inventory."""
    obs_dir = tmp_path / "obs" / "tahmo"
    meta_dir = tmp_path / "metadata"
    obs_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    idx = pd.date_range("2023-01-01", periods=10, freq="h", tz="UTC")
    cols = pd.MultiIndex.from_tuples([
        ("TA00001", "2m_temperature"),
        ("TA00001", "total_precipitation"),
        ("TA00002", "2m_temperature"),
        ("TA00002", "total_precipitation"),
    ])
    df = pd.DataFrame(np.ones((10, 4), dtype=np.float32), index=idx, columns=cols)
    flat_df = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
    flat_df.to_parquet(obs_dir / "2023.parquet")

    inst_df = pd.DataFrame(
        {
            "latitude": [-0.42, 0.05],
            "longitude": [36.05, 35.80],
            "network": ["tahmo", "tahmo"],
            "station_name": ["Nyeri Station", "Rift Valley Station"],
        },
        index=pd.Index(["TA00001", "TA00002"], name="station_id"),
    )
    inst_df.to_parquet(meta_dir / "installation.parquet")

    param_df = pd.DataFrame(
        {"standard_name": ["air_temperature", "precipitation_amount"], "units": ["degC", "mm"]},
        index=pd.Index(["2m_temperature", "total_precipitation"], name="parameter"),
    )
    param_df.to_parquet(meta_dir / "parameters.parquet")

    return MasharikiWeatherDataset(
        root=tmp_path,
        years=[2023],
        source_obs="tahmo",
        use_hf=False,
    )


class TestTopographyOOPInterface:
    """Verification of topography attributes and accessors."""

    def test_available_topography_property(self, mock_dataset_with_stations: MasharikiWeatherDataset) -> None:
        """Verify available_topography contains all 17 multi-scale terrain descriptor variables."""
        ds = mock_dataset_with_stations
        avail = ds.available_topography

        assert isinstance(avail, set)
        expected_channels = {
            "dem",
            "Slope",
            "Aspect",
            "LandCover",
            "DistanceToWater",
            "ASPECT_2000M_SIGRATIO1",
            "ASPECT_10000M_SIGRATIO1",
            "SLOPE_2000M_SIGRATIO1",
            "SLOPE_10000M_SIGRATIO1",
            "SN_DERIVATIVE_2000M_SIGRATIO1",
            "SN_DERIVATIVE_10000M_SIGRATIO1",
            "WE_DERIVATIVE_2000M_SIGRATIO1",
            "WE_DERIVATIVE_10000M_SIGRATIO1",
            "STD_2000M",
            "STD_10000M",
            "TPI_2000M",
            "TPI_10000M",
        }
        for ch in expected_channels:
            assert ch in avail, f"Expected channel {ch} missing from available_topography."

    def test_load_local_topography_zarr(
        self,
        mock_dataset_with_stations: MasharikiWeatherDataset,
        synthetic_topography_zarr: Path,
    ) -> None:
        """Verify loading local Zarr topography applies cyclical aspect encoding and preserves fields."""
        ds = mock_dataset_with_stations
        topo_ds = ds.load_topography()

        assert topo_ds is not None
        assert isinstance(topo_ds, xr.Dataset)
        assert "dem" in topo_ds.data_vars
        assert "Slope" in topo_ds.data_vars
        assert "TPI_2000M" in topo_ds.data_vars
        assert "spatial_ref" not in topo_ds.data_vars

        # Cyclical encoding verification
        assert "Aspect" in topo_ds.data_vars
        assert "Aspect_sin" in topo_ds.data_vars
        assert "Aspect_cos" in topo_ds.data_vars
        assert "ASPECT_2000M_SIGRATIO1_sin" in topo_ds.data_vars
        assert "ASPECT_2000M_SIGRATIO1_cos" in topo_ds.data_vars

        # Mathematical sanity: sin^2 + cos^2 == 1
        sin_val = topo_ds["Aspect_sin"].values
        cos_val = topo_ds["Aspect_cos"].values
        np.testing.assert_allclose(sin_val**2 + cos_val**2, 1.0, rtol=1e-5)

    def test_interpolate_topography_onto_stations(
        self,
        mock_dataset_with_stations: MasharikiWeatherDataset,
        synthetic_topography_zarr: Path,
    ) -> None:
        """Verify interpolation populates station metadata table with terrain descriptors."""
        ds = mock_dataset_with_stations
        ds.load_topography(merge_stations=True)

        st_df = ds.stations_table
        assert isinstance(st_df, pd.DataFrame)
        assert "TA00001" in st_df.index
        assert "TA00002" in st_df.index

        # Verify key topography columns exist in station table
        assert "dem" in st_df.columns
        assert "Slope" in st_df.columns
        assert "Aspect" in st_df.columns
        assert "Aspect_sin" in st_df.columns
        assert "Aspect_cos" in st_df.columns
        assert "LandCover" in st_df.columns
        assert "TPI_2000M" in st_df.columns
        assert "DistanceToWater" in st_df.columns
        assert "topo_valid" in st_df.columns
        assert bool(st_df["topo_valid"].all())

        # Verify elevation and dem are synchronized
        assert "elevation" in st_df.columns
        np.testing.assert_allclose(st_df["elevation"].values, st_df["dem"].values, rtol=1e-5)

        # Installation property mirrors stations_table
        inst_df = ds.installation
        assert "dem" in inst_df.columns
        assert "TPI_2000M" in inst_df.columns

    def test_get_topography_data_uses_canonical_bbox_order(
        self,
        mock_dataset_with_stations: MasharikiWeatherDataset,
        synthetic_topography_zarr: Path,
    ) -> None:
        """Verify get_topography_data uses [lat_min, lon_min, lat_max, lon_max], SpatialBoundingBox, and warns on 4-tuples."""
        ds = mock_dataset_with_stations

        # Query specific variable subset
        sub_ds = ds.get_topography_data(variables=["dem", "Slope"])
        assert isinstance(sub_ds, xr.Dataset)
        assert "dem" in sub_ds.data_vars
        assert "Slope" in sub_ds.data_vars
        assert "DistanceToWater" not in sub_ds.data_vars

        # Explicit SpatialBoundingBox query
        bbox_obj = SpatialBoundingBox(lat_min=-0.5, lat_max=0.5, lon_min=35.5, lon_max=36.5)
        crop_obj = ds.get_topography_data(variables=["dem"], bbox=bbox_obj)
        assert crop_obj["latitude"].values.min() >= -0.5
        assert crop_obj["latitude"].values.max() <= 0.5
        assert crop_obj["longitude"].values.min() >= 35.5
        assert crop_obj["longitude"].values.max() <= 36.5
        assert crop_obj.sizes["latitude"] > 0
        assert crop_obj.sizes["longitude"] > 0

        # Canonical list [lat_min, lon_min, lat_max, lon_max]
        crop_list = ds.get_topography_data(variables=["dem"], bbox=[-0.5, 35.5, 0.5, 36.5])
        np.testing.assert_allclose(crop_list["dem"].values, crop_obj["dem"].values)

        # Ambiguous positional 4-tuple emits DeprecationWarning
        with pytest.warns(DeprecationWarning, match="SpatialBoundingBox"):
            crop_tuple = ds.get_topography_data(variables=["dem"], bbox=(-0.5, 35.5, 0.5, 36.5))
        np.testing.assert_allclose(crop_tuple["dem"].values, crop_obj["dem"].values)

    def test_extended_topo_vars_constructor_filtering(
        self,
        tmp_path: Path,
        synthetic_topography_zarr: Path,
    ) -> None:
        """Verify constructor parameter extended_topo_vars controls variable selection."""
        # Case 1: Specific list of variables
        ds_subset = MasharikiWeatherDataset(
            root=tmp_path,
            years=[2023],
            source_obs="tahmo",
            use_hf=False,
            extended_topo_vars=["dem", "TPI_2000M"],
        )
        ds_subset.load_topography()
        assert "dem" in ds_subset.topography.data_vars
        assert "TPI_2000M" in ds_subset.topography.data_vars
        assert "DistanceToWater" not in ds_subset.topography.data_vars

        # Case 2: 'all' preserves all channels
        ds_all = MasharikiWeatherDataset(
            root=tmp_path,
            years=[2023],
            source_obs="tahmo",
            use_hf=False,
            extended_topo_vars="all",
        )
        ds_all.load_topography()
        assert "DistanceToWater" in ds_all.topography.data_vars
        assert "SLOPE_10000M_SIGRATIO1" in ds_all.topography.data_vars


class TestTopographyRemediationContracts:
    """Verification of topography CRS, priority, unit, sentinel, NaN elevation, and rechunk fallback rules."""

    def test_load_topography_respects_custom_filename_priority(
        self,
        mock_dataset_with_stations: MasharikiWeatherDataset,
        synthetic_topography_zarr: Path,
        tmp_path: Path,
    ) -> None:
        """Custom filename NetCDF must take precedence over default africa_topography.zarr."""
        ds = mock_dataset_with_stations
        topo_dir = Path(ds.root_dir) / "topography"
        custom_ds = xr.Dataset(
            data_vars={
                "dem": (["lat", "lon"], np.full((4, 4), 2550.0, dtype=np.float32)),
            },
            coords={"lat": np.linspace(-1.0, 1.0, 4), "lon": np.linspace(35.0, 37.0, 4)},
        )
        custom_ds.to_netcdf(topo_dir / "custom_region.nc")

        loaded = ds.load_topography(filename="custom_region")
        assert loaded is not None
        np.testing.assert_allclose(loaded["dem"].values, 2550.0)

        # Remote HF Zarr path must also parameterize filename before falling back
        remote_root = tmp_path / "remote_only_root"
        ds_remote = MasharikiWeatherDataset(root=remote_root, years=[2023], source_obs="tahmo", use_hf=False)
        ds_remote.use_hf = True
        mock_fs = MagicMock()
        seen_paths: List[str] = []

        def _fake_exists(p: str) -> bool:
            seen_paths.append(p)
            return p.endswith("/custom_remote.zarr")

        remote_zarr = xr.Dataset(
            data_vars={"dem": (["lat", "lon"], np.full((2, 2), 1888.0, dtype=np.float32))},
            coords={"lat": [-1.0, 1.0], "lon": [35.0, 37.0]},
        )
        remote_dir = tmp_path / "remote_mock_zarr"
        remote_zarr.to_zarr(remote_dir, consolidated=False, zarr_format=3)

        mock_fs.exists.side_effect = _fake_exists
        mock_fs.get_mapper.return_value = str(remote_dir)
        ds_remote.fs = mock_fs

        loaded_remote = ds_remote.load_topography(filename="custom_remote")
        assert loaded_remote is not None
        assert any(p.endswith("data/topography/custom_remote.zarr") for p in seen_paths)
        np.testing.assert_allclose(loaded_remote["dem"].values, 1888.0)

    def test_load_topography_hf_atomic_write_and_error_propagation(
        self,
        tmp_path: Path,
    ) -> None:
        """Remote HF NetCDF downloads must stage atomically and propagate download failures cleanly."""
        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", use_hf=False)
        ds.use_hf = True
        topo_dir = tmp_path / "topography"
        topo_dir.mkdir(parents=True, exist_ok=True)

        # 1. Successful atomic download via mocked fs.get
        src_nc = xr.Dataset(
            data_vars={"dem": (["lat", "lon"], np.full((3, 3), 1720.0, dtype=np.float32))},
            coords={"lat": [-1.0, 0.0, 1.0], "lon": [35.0, 36.0, 37.0]},
        )
        staged_source = tmp_path / "upstream.nc"
        src_nc.to_netcdf(staged_source)

        mock_fs = MagicMock()
        mock_fs.exists.side_effect = lambda p: p.endswith("hf_custom.nc")

        def _fake_get(uri: str, dest: str) -> None:
            # Verify destination is a sibling .tmp inside topography/, never /tmp
            dest_path = Path(dest)
            assert dest_path.parent == topo_dir
            assert ".tmp" in dest_path.name
            dest_path.write_bytes(staged_source.read_bytes())

        mock_fs.get.side_effect = _fake_get
        ds.fs = mock_fs

        loaded = ds.load_topography(filename="hf_custom")
        assert loaded is not None
        assert (topo_dir / "hf_custom.nc").exists()
        assert not list(topo_dir.glob("*.tmp*"))
        np.testing.assert_allclose(loaded["dem"].values, 1720.0)

        # 2. Failed download must preserve existing target, leave no .tmp files, and propagate error
        existing_target = topo_dir / "hf_broken.nc"
        existing_bytes = b"PRESERVED_EXISTING_CONTENT"
        existing_target.write_bytes(existing_bytes)

        mock_fs_fail = MagicMock()
        mock_fs_fail.exists.side_effect = lambda p: p.endswith("hf_broken.nc")

        def _failing_get(uri: str, dest: str) -> None:
            Path(dest).write_bytes(b"corrupt")
            raise ConnectionError("Simulated HF network failure")

        mock_fs_fail.get.side_effect = _failing_get
        ds.fs = mock_fs_fail

        with pytest.raises(ConnectionError, match="Simulated HF network failure"):
            ds.load_topography(filename="hf_broken")

        assert existing_target.read_bytes() == existing_bytes
        assert not list(topo_dir.glob("*.tmp*"))

    def test_crs_yx_0_360_normalization_and_empty_stations_skip(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify (y, x)/[0, 360)/band/spatial_ref normalization and skipping empty stations_table."""
        topo_dir = tmp_path / "topography"
        topo_dir.mkdir(parents=True, exist_ok=True)

        # Descending y, [0, 360) x crossing prime meridian, length-1 band, spatial_ref coord
        y_vals = np.array([10.0, 5.0, 0.0, -5.0], dtype=np.float64)
        x_vals = np.array([350.0, 355.0, 0.0, 5.0, 10.0], dtype=np.float64)
        dem_vals = np.arange(20, dtype=np.float32).reshape(1, 4, 5) * 100.0

        ds_raw = xr.Dataset(
            data_vars={"dem": (["band", "y", "x"], dem_vals)},
            coords={
                "band": [1],
                "y": y_vals,
                "x": x_vals,
                "spatial_ref": 0,
            },
        )
        ds_raw.to_zarr(topo_dir / "africa_topography.zarr", consolidated=False, zarr_format=3)

        # Empty dataset: interpolate_topography must NOT invoke load_topography
        ds_empty = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", use_hf=False)
        with patch.object(ds_empty, "load_topography") as mock_load:
            ds_empty.interpolate_topography()
            mock_load.assert_not_called()

        # Populate West Africa station at (-5.0 lon, 5.0 lat) and verify normalization + dropped coords
        loaded = ds_empty.load_topography()
        assert loaded is not None
        assert list(loaded["dem"].dims) == ["latitude", "longitude"]
        assert bool(np.all(np.diff(loaded["latitude"].values) > 0))
        assert bool(np.all(np.diff(loaded["longitude"].values) > 0))
        np.testing.assert_allclose(loaded["longitude"].values, [-10.0, -5.0, 0.0, 5.0, 10.0])
        assert "band" not in loaded.dims and "band" not in loaded.coords

        ds_empty.stations_table = pd.DataFrame(
            {"latitude": [5.0], "longitude": [-5.0], "network": ["tahmo"]},
            index=pd.Index(["WA00001"], name="station_id"),
        )
        ds_empty.interpolate_topography()
        for forbidden_col in ("y", "x", "band", "spatial_ref"):
            assert forbidden_col not in ds_empty.stations_table.columns
        assert bool(ds_empty.stations_table.loc["WA00001", "topo_valid"])
        # Expected value at y=5.0 (row idx 1), x=355.0 (col idx 1): (1*5 + 1)*100 = 600.0
        np.testing.assert_allclose(ds_empty.stations_table.loc["WA00001", "dem"], 600.0, rtol=1e-5)

    def test_aspect_units_sentinels_categorical_aliases_and_static_type(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify aspect radian units, -1/-9999 sentinel masking, categorical nearest aliases, case-insensitive sin/cos, STATIC typing, and timeless get_gridded_for_stations."""
        topo_dir = tmp_path / "topography"
        topo_dir.mkdir(parents=True, exist_ok=True)

        lats = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        lons = np.array([35.0, 36.0, 37.0], dtype=np.float64)

        aspect_rad = np.full((3, 3), np.pi / 2.0, dtype=np.float32)
        aspect_rad[0, 0] = -1.0
        aspect_rad[0, 1] = -9999.0

        land_cover = np.array(
            [[10, 50, 10], [50, 20, 50], [10, 50, 30]],
            dtype=np.float32,
        )
        soil_type = np.array(
            [[3, 7, 3], [7, 4, 7], [3, 7, 5]],
            dtype=np.float32,
        )

        ds_topo = xr.Dataset(
            data_vars={
                "dem": (["lat", "lon"], np.full((3, 3), 1500.0, dtype=np.float32)),
                "Aspect": (["lat", "lon"], aspect_rad, {"units": "radians"}),
                "land_cover": (["lat", "lon"], land_cover),
                "soil_type": (["lat", "lon"], soil_type),
                "TPI_2000M": (["lat", "lon"], np.full((3, 3), 12.0, dtype=np.float32)),
                "DistanceToWater": (["lat", "lon"], np.full((3, 3), 5000.0, dtype=np.float32)),
            },
            coords={"lat": lats, "lon": lons},
        )
        ds_topo.to_zarr(topo_dir / "africa_topography.zarr", consolidated=False, zarr_format=3)

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", use_hf=False)
        loaded = ds.load_topography()
        assert loaded is not None

        # Sentinels (-1, -9999) masked to NaN
        assert np.isnan(loaded["Aspect"].values[0, 0])
        assert np.isnan(loaded["Aspect_sin"].values[0, 0])
        assert np.isnan(loaded["Aspect_cos"].values[0, 0])
        assert np.isnan(loaded["Aspect"].values[0, 1])

        # Radians NOT double-converted: sin(pi/2) == 1.0, cos(pi/2) == 0.0
        np.testing.assert_allclose(loaded["Aspect_sin"].values[1, 1], 1.0, atol=1e-5)
        np.testing.assert_allclose(loaded["Aspect_cos"].values[1, 1], 0.0, atol=1e-5)

        # Case-insensitive _sin/_cos matching
        sub_aspect = ds.get_topography_data(variables=["aspect"])
        assert set(sub_aspect.data_vars) == {"Aspect", "Aspect_sin", "Aspect_cos"}

        # Nearest neighbor categorical aliases preserve exact discrete codes (no fractional interpolation)
        ds.stations_table = pd.DataFrame(
            {"latitude": [-0.3], "longitude": [35.3], "network": ["tahmo"]},
            index=pd.Index(["TA00001"], name="station_id"),
        )
        ds.interpolate_topography()
        lc_val = float(ds.stations_table.loc["TA00001", "land_cover"])
        st_val = float(ds.stations_table.loc["TA00001", "soil_type"])
        assert lc_val in {10.0, 20.0, 30.0, 50.0}
        assert st_val in {3.0, 4.0, 5.0, 7.0}

        # Static variable classification (including TPI_2000M, DistanceToWater, LandCover, elevation)
        var_types = MasharikiWeatherDataset.infer_variable_types([
            "dem",
            "Slope",
            "Aspect_sin",
            "Aspect_cos",
            "TPI_2000M",
            "TPI_10000M",
            "STD_2000M",
            "DistanceToWater",
            "LandCover",
            "land_cover",
            "soil_type",
            "elevation",
            "SN_DERIVATIVE_2000M_SIGRATIO1",
            "WE_DERIVATIVE_2000M_SIGRATIO1",
            "total_precipitation",
            "2m_temperature",
        ])
        for static_var in (
            "dem", "Slope", "Aspect_sin", "Aspect_cos", "TPI_2000M", "TPI_10000M",
            "STD_2000M", "DistanceToWater", "LandCover", "land_cover", "soil_type",
            "elevation", "SN_DERIVATIVE_2000M_SIGRATIO1", "WE_DERIVATIVE_2000M_SIGRATIO1",
        ):
            assert var_types[static_var] == "STATIC", f"{static_var} classified as {var_types[static_var]}"
        assert var_types["total_precipitation"] == "PRECIPITATION"
        assert var_types["2m_temperature"] == "PHYSICAL"

        # Timeless group in get_gridded_for_stations
        gridded_dfs, mask_dfs = ds.get_gridded_for_stations(
            groups=["topography"],
            stations=["TA00001"],
            variables=["dem", "TPI_2000M", "land_cover"],
        )
        assert "topography" in gridded_dfs
        topo_df = gridded_dfs["topography"]
        assert ("TA00001", "dem") in topo_df.columns
        assert ("TA00001", "TPI_2000M") in topo_df.columns
        assert ("TA00001", "land_cover") in topo_df.columns
        np.testing.assert_allclose(topo_df[("TA00001", "TPI_2000M")].values, [12.0])
        assert bool(mask_dfs["topography"][("TA00001", "dem")].iloc[0]) is True

    def test_missing_elevation_stays_nan_and_skips_lapse_correction(
        self,
        tmp_path: Path,
    ) -> None:
        """Missing station elevations must remain NaN, coalesce dem/DEM/elevation, and skip lapse/barometric corrections per-station."""
        # 1. Dataset with no topography file: station with NaN elevation must remain NaN
        meta_dir = tmp_path / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28, -0.10],
                "longitude": [36.82, 34.75],
                "elevation": [1680.0, np.nan],
                "DEM": [np.nan, np.nan],
                "dem": [1680.0, np.nan],
                "network": ["tahmo", "tahmo"],
            },
            index=pd.Index(["TA00001", "TA00002"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", use_hf=False)
        assert np.isnan(ds.stations_table.loc["TA00002", "elevation"])
        assert ds.stations_table.loc["TA00001", "elevation"] == 1680.0

        # 2. Ocean / out-of-bounds topography interpolation sets topo_valid=False and keeps NaN
        topo_ds = xr.Dataset(
            data_vars={
                "dem": (
                    ["lat", "lon"],
                    np.array([[1500.0, 1500.0], [1500.0, np.nan]], dtype=np.float32),
                ),
            },
            coords={"lat": [-2.0, 0.0], "lon": [36.0, 37.0]},
        )
        ds._topo_ds = topo_ds
        ds.stations_table = pd.DataFrame(
            {
                "latitude": [-2.0, -25.0],
                "longitude": [36.0, 10.0],
                "elevation": [np.nan, np.nan],
                "network": ["tahmo", "tahmo"],
            },
            index=pd.Index(["ON_LAND", "OOB_ST"], name="station_id"),
        )
        ds.interpolate_topography()
        assert bool(ds.stations_table.loc["ON_LAND", "topo_valid"]) is True
        assert bool(ds.stations_table.loc["OOB_ST", "topo_valid"]) is False
        assert np.isnan(ds.stations_table.loc["OOB_ST", "elevation"])

        # 3. Per-station lapse & barometric correction skipped where station elevation is NaN
        ds.stations_table = pd.DataFrame(
            {
                "latitude": [0.0, 0.0],
                "longitude": [36.0, 36.0],
                "DEM": [2000.0, np.nan],
                "dem": [np.nan, np.nan],
                "elevation": [np.nan, np.nan],
            },
            index=pd.Index(["ST_HIGH", "ST_NAN"], name="station_id"),
        )
        era5_mock = xr.Dataset(
            data_vars={
                "2m_temperature": (["time", "latitude", "longitude"], np.full((1, 2, 2), 295.0, dtype=np.float32)),
                "surface_pressure": (["time", "latitude", "longitude"], np.full((1, 2, 2), 90000.0, dtype=np.float32)),
                "geopotential_at_surface": (["time", "latitude", "longitude"], np.full((1, 2, 2), 9.80665 * 1000.0, dtype=np.float32)),
            },
            coords={
                "time": pd.date_range("2023-01-01", periods=1, freq="h"),
                "latitude": [-1.0, 1.0],
                "longitude": [35.0, 37.0],
            },
        )
        with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=era5_mock):
            res_dfs, _ = ds.get_gridded_for_stations(
                groups=["era5"],
                stations=["ST_HIGH", "ST_NAN"],
                variables=["2m_temperature", "surface_pressure"],
            )

        df_era5 = res_dfs["era5"]
        # ST_NAN has NaN elevation -> must retain uncorrected raw interpolated grid values (295.0 K, 90000.0 Pa)
        np.testing.assert_allclose(df_era5[("ST_NAN", "2m_temperature")].values, [295.0], rtol=1e-5)
        np.testing.assert_allclose(df_era5[("ST_NAN", "surface_pressure")].values, [90000.0], rtol=1e-5)
        # ST_HIGH is 1000 m above grid (2000 m vs 1000 m) -> lapse correction lowers temperature (295 - 6.5 = 288.5 K)
        np.testing.assert_allclose(df_era5[("ST_HIGH", "2m_temperature")].values, [288.5], rtol=1e-4)

    def test_open_gridded_zarr_non_recursive_fallback(self, tmp_path: Path) -> None:
        """Verify _open_gridded_zarr retries once on success and falls back without recursing on rechunk failure."""
        raw_zarr_dir = tmp_path / "gridded" / "era5" / "2023.zarr"
        raw_zarr_dir.parent.mkdir(parents=True, exist_ok=True)
        sample_ds = xr.Dataset(
            data_vars={"2m_temperature": (["time", "lat", "lon"], np.ones((2, 2, 2), dtype=np.float32))},
            coords={
                "time": pd.date_range("2023-01-01", periods=2, freq="h"),
                "lat": [-1.0, 0.0],
                "lon": [36.0, 37.0],
            },
        )
        sample_ds.to_zarr(raw_zarr_dir, consolidated=False, zarr_format=3)

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", rechunk=True, use_hf=False)

        # Case 1: rechunk_dataset raises RuntimeError -> called once, falls back to raw store
        with patch("masharikiweather.dataset.rechunk_dataset", side_effect=RuntimeError("boom")) as mock_rechunk:
            opened = ds._open_gridded_zarr("era5", 2023, lazy=True)
            assert mock_rechunk.call_count == 1
            assert opened is not None
            assert "2m_temperature" in opened.data_vars
            opened.close()

        # Case 2: rechunk_dataset returns False -> called once, falls back to raw store
        with patch("masharikiweather.dataset.rechunk_dataset", return_value=False) as mock_rechunk:
            opened = ds._open_gridded_zarr("era5", 2023, lazy=True)
            assert mock_rechunk.call_count == 1
            assert opened is not None
            opened.close()

        # Case 3: rechunk_dataset returns True (without creating optimized_path) -> retries once with _allow_rechunk=False, no infinite loop
        with patch("masharikiweather.dataset.rechunk_dataset", return_value=True) as mock_rechunk:
            opened = ds._open_gridded_zarr("era5", 2023, lazy=True)
            assert mock_rechunk.call_count == 1
            assert opened is not None
            opened.close()

    def test_open_gridded_and_zipped_zarr_wgs84_and_handle_closure(self, tmp_path: Path) -> None:
        """Verify _open_gridded_zarr and _open_zipped_zarr wrap [0, 360) -> [-180, 180], normalize (y, x), try v3 first, and close handles."""
        import zipfile

        # 1. _open_gridded_zarr with [0, 360) longitudes and descending latitudes
        raw_zarr_dir = tmp_path / "gridded" / "era5" / "2023.zarr"
        raw_zarr_dir.parent.mkdir(parents=True, exist_ok=True)
        ds_360 = xr.Dataset(
            data_vars={"2m_temperature": (["time", "lat", "lon"], np.ones((2, 2, 3), dtype=np.float32) * 20.0)},
            coords={
                "time": pd.date_range("2023-01-01", periods=2, freq="h"),
                "lat": [5.0, -5.0],
                "lon": [350.0, 0.0, 10.0],
            },
        )
        ds_360.to_zarr(raw_zarr_dir, consolidated=False, zarr_format=3)

        ds_obj = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", rechunk=False, use_hf=False)
        gridded_closed = 0
        orig_open_zarr = xr.open_zarr

        def _tracked_open_zarr(*args: Any, **kwargs: Any) -> xr.Dataset:
            ds_raw = orig_open_zarr(*args, **kwargs)
            prev_c = getattr(ds_raw, "_close", None)

            def _count_c() -> None:
                nonlocal gridded_closed
                gridded_closed += 1
                if callable(prev_c):
                    prev_c()

            ds_raw.set_close(_count_c)
            return ds_raw

        with patch("masharikiweather.dataset.xr.open_zarr", side_effect=_tracked_open_zarr):
            opened = ds_obj._open_gridded_zarr("era5", 2023, lazy=True)
            assert opened is not None
            assert callable(getattr(opened, "_close", None))
            np.testing.assert_allclose(opened["lat"].values, [-5.0, 5.0])
            np.testing.assert_allclose(opened["lon"].values, [-10.0, 0.0, 10.0])
            assert "spatial_ref" not in opened.data_vars
            opened.close()
        assert gridded_closed == 1

        # 2. _open_zipped_zarr with local zip archive normalizes [0, 360) and closes mapper cleanly
        zip_path = tmp_path / "gridded" / "era5" / "2023.zarr.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for item in raw_zarr_dir.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=str(item.relative_to(raw_zarr_dir)))

        gridded_closed = 0
        with patch("masharikiweather.dataset.xr.open_zarr", side_effect=_tracked_open_zarr):
            zipped_ds = ds_obj._open_zipped_zarr(str(zip_path), lazy=True)
            assert zipped_ds is not None
            assert callable(getattr(zipped_ds, "_close", None))
            np.testing.assert_allclose(zipped_ds["lat"].values, [-5.0, 5.0])
            np.testing.assert_allclose(zipped_ds["lon"].values, [-10.0, 0.0, 10.0])
            zipped_ds.close()
        assert gridded_closed == 1

    def test_load_topography_use_hf_zarr_streaming_and_netcdf_atomic_fallback(
        self,
        tmp_path: Path,
    ) -> None:
        """
        Verify MW-56 offline unit contract for load_topography(use_hf=True):
        1. Mocked HF Zarr streaming opens lazily with chunks={} and applies cyclical aspect encoding.
        2. When HF Zarr is unavailable, falls back to HF NetCDF via atomic sibling .tmp download.
        """
        # 1. Mocked HF Zarr streaming via MasharikiWeatherDataset(..., use_hf=True)
        zarr_src = tmp_path / "mock_hf_zarr_store"
        xr.Dataset(
            data_vars={
                "dem": (["lat", "lon"], np.full((3, 3), 1825.0, dtype=np.float32)),
                "Aspect": (["lat", "lon"], np.full((3, 3), 90.0, dtype=np.float32)),
            },
            coords={"lat": [-1.0, 0.0, 1.0], "lon": [35.0, 36.0, 37.0]},
        ).to_zarr(zarr_src, consolidated=False, zarr_format=3)

        mock_hf_zarr_fs = MagicMock()
        mock_hf_zarr_fs.exists.side_effect = lambda p: p.endswith("data/topography/africa_topography.zarr")
        mock_hf_zarr_fs.get_mapper.return_value = str(zarr_src)

        zarr_root = tmp_path / "hf_zarr_root"
        (zarr_root / "metadata").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"latitude": [-0.4], "longitude": [36.9], "network": ["tahmo"]},
            index=pd.Index(["TA00001"], name="station_id"),
        ).to_parquet(zarr_root / "metadata" / "installation.parquet")

        with patch("masharikiweather.dataset.fsspec.filesystem", return_value=mock_hf_zarr_fs):
            with MasharikiWeatherDataset(
                root=zarr_root,
                years=[2023],
                source_obs=["tahmo"],
                use_hf=True,
            ) as ds_zarr:
                topo_zarr = ds_zarr.load_topography()
                assert topo_zarr is not None
                assert topo_zarr["dem"].chunks is not None
                np.testing.assert_allclose(topo_zarr["dem"].values, 1825.0)
                assert "Aspect_sin" in topo_zarr.data_vars
                assert "Aspect_cos" in topo_zarr.data_vars
                np.testing.assert_allclose(topo_zarr["Aspect_sin"].values, 1.0, atol=1e-5)
                np.testing.assert_allclose(topo_zarr["Aspect_cos"].values, 0.0, atol=1e-5)

        # 2. HF Zarr absent -> atomic fallback to HF NetCDF staged in root/topography/
        nc_src = tmp_path / "mock_hf_topo.nc"
        xr.Dataset(
            data_vars={
                "dem": (["lat", "lon"], np.full((3, 3), 1940.0, dtype=np.float32)),
                "Slope": (["lat", "lon"], np.full((3, 3), 4.5, dtype=np.float32)),
            },
            coords={"lat": [-1.0, 0.0, 1.0], "lon": [35.0, 36.0, 37.0]},
        ).to_netcdf(nc_src)

        nc_root = tmp_path / "hf_nc_root"
        (nc_root / "metadata").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"latitude": [-0.4], "longitude": [36.9], "network": ["tahmo"]},
            index=pd.Index(["TA00001"], name="station_id"),
        ).to_parquet(nc_root / "metadata" / "installation.parquet")
        topo_dir = nc_root / "topography"
        staged_targets: List[Path] = []

        mock_hf_nc_fs = MagicMock()
        mock_hf_nc_fs.exists.side_effect = lambda p: p.endswith("data/topography/africa_topography.nc")

        def _fake_hf_get(uri: str, dest: str) -> None:
            dest_p = Path(dest)
            staged_targets.append(dest_p)
            assert dest_p.parent == topo_dir
            assert ".tmp" in dest_p.name
            dest_p.write_bytes(nc_src.read_bytes())

        mock_hf_nc_fs.get.side_effect = _fake_hf_get

        with patch("masharikiweather.dataset.fsspec.filesystem", return_value=mock_hf_nc_fs):
            with MasharikiWeatherDataset(
                root=nc_root,
                years=[2023],
                source_obs=["tahmo"],
                use_hf=True,
            ) as ds_nc:
                topo_nc = ds_nc.load_topography()
                assert topo_nc is not None
                assert len(staged_targets) == 1
                assert (topo_dir / "africa_topography.nc").is_file()
                assert not list(topo_dir.glob("*.tmp*"))
                np.testing.assert_allclose(topo_nc["dem"].values, 1940.0)
                np.testing.assert_allclose(topo_nc["Slope"].values, 4.5)

    def test_open_zipped_zarr_uses_windows_safe_as_uri(self, tmp_path: Path) -> None:
        """
        Verify MW-55: _open_zipped_zarr builds cross-platform RFC 8089 URIs using
        Path.resolve().as_uri() (safe for spaces and Windows drive letters).
        """
        import zipfile
        from pathlib import PureWindowsPath
        import fsspec

        zip_dir = tmp_path / "gridded" / "era5"
        raw_zarr = zip_dir / "2023.zarr"
        raw_zarr.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            data_vars={"2m_temperature": (["time", "lat", "lon"], np.full((2, 2, 2), 21.0, dtype=np.float32))},
            coords={
                "time": pd.date_range("2023-01-01", periods=2, freq="1h"),
                "lat": [-1.0, 0.0],
                "lon": [36.0, 37.0],
            },
        ).to_zarr(raw_zarr, consolidated=False, zarr_format=3)

        zip_path = zip_dir / "2023.zarr.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for item in raw_zarr.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=str(item.relative_to(raw_zarr)))

        seen_uris: List[str] = []
        orig_get_mapper = fsspec.get_mapper

        def _spy_get_mapper(url: str, *args: Any, **kwargs: Any) -> Any:
            seen_uris.append(url)
            return orig_get_mapper(url, *args, **kwargs)

        ds_obj = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=[], use_hf=False)
        with patch("masharikiweather.dataset.fsspec.get_mapper", side_effect=_spy_get_mapper):
            opened = ds_obj._open_zipped_zarr(str(zip_path), lazy=True)
            assert opened is not None
            opened.close()

        expected_uri = f"zip://::{zip_path.resolve().as_uri()}"
        assert seen_uris == [expected_uri]
        assert seen_uris[0].startswith("zip://::file:///")
        assert "\\" not in seen_uris[0]

        # Confirm PureWindowsPath.as_uri() produces RFC 8089 Windows-safe zip URI format
        win_path = PureWindowsPath("C:/DSAIL/data/2023.zarr.zip")
        win_uri = f"zip://::{win_path.as_uri()}"
        assert win_uri == "zip://::file:///C:/DSAIL/data/2023.zarr.zip"


class TestRemoteHuggingFaceTopographyStreaming:
    """Verification of remote Hugging Face streaming for africa_topography.zarr."""

    @pytest.mark.integration
    def test_remote_huggingface_zarr_connection(self) -> None:
        """Verify lazy opening and chunk sampling of africa_topography.zarr from Hugging Face."""
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not token:
            pytest.skip("HF_TOKEN not set; skipping live remote streaming test.")

        try:
            import fsspec
            fs = fsspec.filesystem("hf", token=token)
            hf_path = "datasets/DeKUT-DSAIL/weather-data/data/topography/africa_topography.zarr"
            mapper = fs.get_mapper(hf_path)
            ds = xr.open_zarr(mapper, consolidated=False)
        except Exception as e:
            pytest.skip(f"Remote Hugging Face connection failed or unauthenticated: {e}")

        # Check coordinates and continental scope
        assert "lat" in ds.coords
        assert "lon" in ds.coords
        assert ds["lat"].values.min() <= -34.0  # South Africa
        assert ds["lat"].values.max() >= 35.0   # North Africa
        assert ds["lon"].values.min() <= -17.0  # West Africa (Dakar)
        assert ds["lon"].values.max() >= 50.0   # East Africa (Somalia)

        # Check multi-scale channels exist
        assert "dem" in ds.data_vars
        assert "Slope" in ds.data_vars
        assert "Aspect" in ds.data_vars
        assert "TPI_2000M" in ds.data_vars
        assert "ASPECT_2000M_SIGRATIO1" in ds.data_vars

        # Sample a specific station location in Kenya (Nairobi: lat -1.286, lon 36.817)
        pt_lat = xr.DataArray([-1.286389], dims="station")
        pt_lon = xr.DataArray([36.817223], dims="station")
        sampled = ds[["dem", "Slope"]].interp(lat=pt_lat, lon=pt_lon, method="linear").compute()
        elevation = float(sampled["dem"].values[0])

        # Physical sanity: Nairobi elevation must be between 1600m and 1800m
        assert 1600.0 <= elevation <= 1800.0, f"Unphysical Nairobi elevation: {elevation} m"
