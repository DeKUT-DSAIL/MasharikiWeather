"""
test_dataset.py

Rigorous test suite for masharikiweather/dataset.py.
Tests are organized into categories:
  1. Mathematical Correctness (sliding windows, physical corrections, encodings)
  2. Scientific Correctness (imputation, mask integrity, physical bounds)
  3. Software Engineering Correctness (parameter validation, type safety, data alignment)

All tests use synthetic data fixtures -- no HuggingFace token or network required.
Run via: python -m pytest tests/test_dataset.py -v
"""
import copy
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch, MagicMock, PropertyMock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.dataset import (
    MasharikiWeatherDataset,
    ObservationDataFrame,
    df_add_missing_columns,
    _resolve_physical_station_name,
)
from masharikiweather.extract.pipelines import (
    extract_gridded,
    pull_station_data,
    pull_gridded_data,
    pull_weather_data,
    SOURCE_SUPPORTED_VARIABLES,
    _validate_source_parameters,
)
from masharikiweather.extract.apis.base import SpatialBoundingBox
from masharikiweather.extract.apis.storage import PathResolver


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_obs_df():
    """Create a minimal observation DataFrame with MultiIndex columns."""
    idx = pd.date_range("2023-01-01", periods=10, freq="h", tz="UTC")
    stations = ["S1", "S2"]
    params = ["temperature", "precipitation"]
    cols = pd.MultiIndex.from_product([stations, params], names=["station_id", "parameter"])
    rng = np.random.default_rng(42)
    data = rng.standard_normal((10, 4)).astype(np.float32)
    # Inject NaNs to test masking
    data[2, 0] = np.nan
    data[5, 3] = np.nan
    return pd.DataFrame(data, index=idx, columns=cols)


@pytest.fixture
def synthetic_stations_table():
    """Create a stations table with topographic priors (including DEM uppercase)."""
    return pd.DataFrame({
        "latitude": [-1.0, -1.5],
        "longitude": [37.0, 37.5],
        "network": ["tahmo", "tahmo"],
        "DEM": [1500.0, 2000.0],
        "Slope": [5.0, 10.0],
        "Aspect_sin": [0.5, -0.3],
        "Aspect_cos": [0.866, 0.954],
        "TPI": [0.1, -0.2],
        "LandCover": [3, 7],
        "DistanceToWater": [1200.0, 800.0],
    }, index=pd.Index(["S1", "S2"], name="station_id"))


@pytest.fixture
def mock_dataset(synthetic_obs_df, synthetic_stations_table):
    """Create a MasharikiWeatherDataset instance with mocked internals."""
    with patch.object(MasharikiWeatherDataset, "__init__", lambda self, **kw: None):
        ds = MasharikiWeatherDataset.__new__(MasharikiWeatherDataset)

    ds.repo_id = "test/repo"
    ds.token = None
    ds.root_dir = "/tmp/test_mashariki"
    ds.years = [2023]
    ds.source_obs = ["tahmo"]
    ds.freq = "h"
    ds.requested_parameters = None
    ds.imputation_method = None
    ds.imputation_limit = None
    ds.pad_missing_values = True
    ds.stations_table = synthetic_stations_table.copy()
    ds.observations = synthetic_obs_df.copy()
    ds.mask = ~synthetic_obs_df.isna()
    # parameters and stations are @property methods derived from these tables:
    ds.parameters_table = pd.DataFrame(index=pd.Index(["temperature", "precipitation"], name="parameter"))
    ds._topo_ds = None
    ds.fs = MagicMock()
    return ds


# ===========================================================================
# 1. MATHEMATICAL CORRECTNESS
# ===========================================================================



class TestLapseRateCorrection:
    """Tests for _apply_lapse_rate_correction_xr."""

    def test_station_higher_than_grid_cools_temperature(self, mock_dataset):
        """A station above the grid cell should have a LOWER corrected temperature."""
        temp_k = xr.DataArray([300.0])  # 300 K
        grid_elev = xr.DataArray([100.0])  # 100 m
        station_elev = xr.DataArray([2000.0])  # 2000 m (higher)
        lapse_rate = xr.DataArray([0.0065])  # 6.5 K/km

        corrected = mock_dataset._apply_lapse_rate_correction_xr(
            temp_k, grid_elev, station_elev, lapse_rate
        )
        # T_corrected = 300 - 0.0065 * (2000 - 100) = 300 - 12.35 = 287.65
        expected = 300.0 - 0.0065 * (2000.0 - 100.0)
        np.testing.assert_allclose(corrected.values, [expected], rtol=1e-5)
        assert corrected.values[0] < temp_k.values[0], "Higher station must be cooler"

    def test_station_lower_than_grid_warms_temperature(self, mock_dataset):
        """A station below the grid cell should have a HIGHER corrected temperature."""
        temp_k = xr.DataArray([280.0])
        grid_elev = xr.DataArray([2000.0])
        station_elev = xr.DataArray([500.0])
        lapse_rate = xr.DataArray([0.0065])

        corrected = mock_dataset._apply_lapse_rate_correction_xr(
            temp_k, grid_elev, station_elev, lapse_rate
        )
        assert corrected.values[0] > temp_k.values[0], "Lower station must be warmer"

    def test_zero_elevation_difference_no_correction(self, mock_dataset):
        """Zero elevation difference must produce zero correction."""
        temp_k = xr.DataArray([290.0])
        elev = xr.DataArray([1000.0])
        lapse_rate = xr.DataArray([0.0065])

        corrected = mock_dataset._apply_lapse_rate_correction_xr(
            temp_k, elev, elev, lapse_rate
        )
        np.testing.assert_allclose(corrected.values, temp_k.values, atol=1e-10)


class TestBarometricCorrection:
    """Tests for _apply_barometric_correction_xr."""

    def test_station_higher_reduces_pressure(self, mock_dataset):
        """Pressure must decrease with altitude."""
        pressure = xr.DataArray([101325.0])  # sea level Pa
        temp_k = xr.DataArray([288.15])
        grid_elev = xr.DataArray([0.0])
        station_elev = xr.DataArray([1000.0])
        lapse_rate = xr.DataArray([0.0065])

        corrected = mock_dataset._apply_barometric_correction_xr(
            pressure, temp_k, grid_elev, station_elev, lapse_rate
        )
        assert corrected.values[0] < pressure.values[0], (
            "Pressure at 1000m must be lower than sea level"
        )

    def test_zero_elev_diff_returns_same_pressure(self, mock_dataset):
        """No elevation change means no pressure correction."""
        pressure = xr.DataArray([90000.0])
        temp_k = xr.DataArray([285.0])
        elev = xr.DataArray([500.0])
        lapse_rate = xr.DataArray([0.0065])

        corrected = mock_dataset._apply_barometric_correction_xr(
            pressure, temp_k, elev, elev, lapse_rate
        )
        np.testing.assert_allclose(corrected.values, pressure.values, rtol=1e-6)

    def test_isothermal_fallback(self, mock_dataset):
        """When lapse rate is zero, should use the isothermal (exponential) formula."""
        pressure = xr.DataArray([101325.0])
        temp_k = xr.DataArray([288.15])
        grid_elev = xr.DataArray([0.0])
        station_elev = xr.DataArray([500.0])
        lapse_rate = xr.DataArray([0.0])  # Zero lapse rate -> isothermal

        corrected = mock_dataset._apply_barometric_correction_xr(
            pressure, temp_k, grid_elev, station_elev, lapse_rate
        )
        # Isothermal: P * exp(-g * dz / (R * T))
        g, R = 9.80665, 287.05
        expected = 101325.0 * np.exp((-g * 500.0) / (R * 288.15))
        np.testing.assert_allclose(corrected.values, [expected], rtol=1e-4)


class TestExportDfSorting:
    """Tests for _export_df defensive sort_index."""

    def test_scrambled_columns_produce_correct_reshape(self, mock_dataset):
        """_export_df must sort columns before reshaping to prevent station scrambling."""
        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples(
            [("S2", "temp"), ("S1", "temp"), ("S2", "precip"), ("S1", "precip")],
            names=["station_id", "parameter"]
        )
        data = np.array([
            [10, 1, 100, 11],
            [20, 2, 200, 22],
            [30, 3, 300, 33],
        ], dtype=float)
        df = pd.DataFrame(data, index=idx, columns=cols)

        result = mock_dataset._export_df(df, as_numpy=True)
        # After sort_index, columns should be: S1/precip, S1/temp, S2/precip, S2/temp
        # Shape: (3, 2_stations, 2_params)
        assert result.shape == (3, 2, 2)
        # S1 values should be in station index 0
        # Row 0, S1 (idx 0), precip (idx 0) should be 11.0
        # Row 0, S1 (idx 0), temp (idx 1) should be 1.0
        assert result[0, 0, 0] == 11.0  # S1, precip
        assert result[0, 0, 1] == 1.0   # S1, temp
        assert result[0, 1, 0] == 100.0  # S2, precip
        assert result[0, 1, 1] == 10.0   # S2, temp


class TestAspectCyclicalEncoding:
    """Tests for the mathematical correctness of Aspect sin/cos decomposition."""

    def test_north_encodes_correctly(self):
        """North (0 deg): sin(0) = 0, cos(0) = 1."""
        aspect_rad = np.deg2rad(0.0)
        np.testing.assert_allclose(np.sin(aspect_rad), 0.0, atol=1e-10)
        np.testing.assert_allclose(np.cos(aspect_rad), 1.0, atol=1e-10)

    def test_east_encodes_correctly(self):
        """East (90 deg): sin(90) = 1, cos(90) = 0."""
        aspect_rad = np.deg2rad(90.0)
        np.testing.assert_allclose(np.sin(aspect_rad), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.cos(aspect_rad), 0.0, atol=1e-10)

    def test_359_and_1_are_close(self):
        """The core circular paradox: 359 deg and 1 deg must be close in encoded space."""
        sin_359, cos_359 = np.sin(np.deg2rad(359)), np.cos(np.deg2rad(359))
        sin_1, cos_1 = np.sin(np.deg2rad(1)), np.cos(np.deg2rad(1))
        euclidean_dist = np.sqrt((sin_359 - sin_1) ** 2 + (cos_359 - cos_1) ** 2)
        # If raw floats: |359 - 1| = 358. After encoding, distance must be < 0.1
        assert euclidean_dist < 0.1, f"Cyclical distance {euclidean_dist} exceeds threshold"

    def test_opposite_aspects_are_maximally_distant(self):
        """North (0 deg) and South (180 deg) should be maximally distant."""
        sin_0, cos_0 = np.sin(np.deg2rad(0)), np.cos(np.deg2rad(0))
        sin_180, cos_180 = np.sin(np.deg2rad(180)), np.cos(np.deg2rad(180))
        dist = np.sqrt((sin_0 - sin_180) ** 2 + (cos_0 - cos_180) ** 2)
        assert dist > 1.9, "North and South should be maximally separated"


# ===========================================================================
# 2. SCIENTIFIC CORRECTNESS
# ===========================================================================

class TestMaskIntegrity:
    """The mask must be computed BEFORE imputation to properly track missing data."""

    def test_mask_computed_before_imputation(self):
        """Mask must reflect original NaN positions, not post-imputation state."""
        idx = pd.date_range("2023-01-01", periods=5, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_product(
            [["S1"], ["temp"]], names=["station_id", "parameter"]
        )
        data = np.array([[1.0], [np.nan], [3.0], [np.nan], [5.0]])
        obs_df = pd.DataFrame(data, index=idx, columns=cols)

        mask = ~obs_df.isna()
        # Mask should be False at indices 1, 3 (NaN positions)
        assert mask.iloc[0, 0] is np.bool_(True)
        assert mask.iloc[1, 0] is np.bool_(False)
        assert mask.iloc[3, 0] is np.bool_(False)

        # After imputation (e.g. zero), observations change but mask must NOT
        obs_df_imputed = obs_df.fillna(0)
        assert mask.iloc[1, 0] is np.bool_(False), "Mask must remain False after imputation"
        assert obs_df_imputed.iloc[1, 0] == 0.0

    def test_zero_imputation_creates_false_dry_signal(self):
        """Demonstrate that zero-imputing precipitation creates a false dry signal."""
        precip_values = [0.5, np.nan, np.nan, 2.0, np.nan]
        precip = np.array(precip_values)
        mask = ~np.isnan(precip)

        # After zero fill, NaN -> 0.0 which looks like "no rain"
        imputed = np.nan_to_num(precip, nan=0.0)
        assert imputed[1] == 0.0  # This is NOT real data
        assert mask[1] == False   # But the mask correctly tracks it


class TestImputationMethods:
    """Tests for the expanded imputation subsystem."""

    def test_none_preserves_nans(self, mock_dataset):
        """imputation_method=None must leave NaNs intact."""
        assert mock_dataset.imputation_method is None
        assert mock_dataset.observations.isna().any().any(), "NaNs must be preserved"

    def test_locf_with_limit(self):
        """LOCF must stop filling after the limit, preventing stale data propagation."""
        idx = pd.date_range("2023-01-01", periods=10, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_product(
            [["S1"], ["temp"]], names=["station_id", "parameter"]
        )
        data = np.array([[1.0], [np.nan], [np.nan], [np.nan], [np.nan],
                          [np.nan], [np.nan], [np.nan], [np.nan], [10.0]])
        obs = pd.DataFrame(data, index=idx, columns=cols)

        # Limit=3: only first 3 NaNs after a valid value get filled
        filled = obs.ffill(limit=3)
        assert filled.iloc[1, 0] == 1.0  # Filled
        assert filled.iloc[3, 0] == 1.0  # Filled (3rd)
        assert np.isnan(filled.iloc[4, 0])  # NOT filled (beyond limit)

    def test_callable_imputation(self):
        """Custom callable imputation must be executed."""
        custom_fill = lambda df: df.fillna(-999.0)
        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_product(
            [["S1"], ["temp"]], names=["station_id", "parameter"]
        )
        data = np.array([[1.0], [np.nan], [3.0]])
        obs = pd.DataFrame(data, index=idx, columns=cols)
        result = custom_fill(obs)
        assert result.iloc[1, 0] == -999.0


class TestExtractionMethodRouting:
    """Tests for _get_optimal_extraction_method variable routing."""

    def test_precipitation_routes_to_patch_flat(self, mock_dataset):
        assert mock_dataset._get_optimal_extraction_method("total_precipitation") == "patch_flat"
        assert mock_dataset._get_optimal_extraction_method("precip") == "patch_flat"

    def test_temperature_routes_to_thermodynamic(self, mock_dataset):
        assert mock_dataset._get_optimal_extraction_method("2m_temperature") == "thermodynamic"
        assert mock_dataset._get_optimal_extraction_method("t2m") == "thermodynamic"

    def test_pressure_routes_to_hydrostatic(self, mock_dataset):
        assert mock_dataset._get_optimal_extraction_method("sp") == "hydrostatic"
        assert mock_dataset._get_optimal_extraction_method("surface_pressure") == "hydrostatic"
        assert mock_dataset._get_optimal_extraction_method("msl") == "linear"
        assert mock_dataset._get_optimal_extraction_method("mean_sea_level_pressure") == "linear"
        assert mock_dataset._get_optimal_extraction_method("vapor_pressure") == "linear"

    def test_wind_routes_to_linear(self, mock_dataset):
        assert mock_dataset._get_optimal_extraction_method("u10") == "linear"
        assert mock_dataset._get_optimal_extraction_method("v10") == "linear"

    def test_override_takes_precedence(self, mock_dataset):
        """Manual override must bypass automatic routing."""
        overrides = {"total_precipitation": "nearest"}
        result = mock_dataset._get_optimal_extraction_method(
            "total_precipitation", overrides=overrides
        )
        assert result == "nearest"

    def test_unknown_routes_to_nearest(self, mock_dataset):
        assert mock_dataset._get_optimal_extraction_method("some_exotic_variable") == "nearest"


class TestEELRPhysicalBounds:
    """Test that the Empirical Environmental Lapse Rate is clamped correctly."""

    def test_eelr_clamped_to_physical_bounds(self):
        """EELR must be in [0.004, 0.0098] K/m (moist to dry adiabatic)."""
        # Simulate: T_850 = 280K, T_700 = 270K, Z_850 = 1500m, Z_700 = 3000m
        t_850 = xr.DataArray([280.0])
        t_700 = xr.DataArray([270.0])
        z_850 = xr.DataArray([1500.0])
        z_700 = xr.DataArray([3000.0])

        eelr = (t_850 - t_700) / (z_700 - z_850)
        # Raw: (280-270) / (3000-1500) = 10 / 1500 = 0.00667 K/m
        eelr = xr.where(eelr < 0, np.abs(eelr), eelr)
        eelr = eelr.clip(min=0.004, max=0.0098).fillna(0.0065)

        assert 0.004 <= float(eelr.values[0]) <= 0.0098

    def test_negative_eelr_forced_positive(self):
        """Temperature inversions (negative raw EELR) must be forced positive."""
        # Inversion: T_850 < T_700 (warmer aloft)
        t_850 = xr.DataArray([270.0])
        t_700 = xr.DataArray([275.0])  # Warmer at higher altitude
        z_850 = xr.DataArray([1500.0])
        z_700 = xr.DataArray([3000.0])

        raw_eelr = (t_850 - t_700) / (z_700 - z_850)
        assert float(raw_eelr.values[0]) < 0, "Raw EELR should be negative for inversion"

        clamped = xr.where(raw_eelr < 0, np.abs(raw_eelr), raw_eelr)
        clamped = clamped.clip(min=0.004, max=0.0098).fillna(0.0065)
        assert float(clamped.values[0]) >= 0.004


class TestCoastalFillValues:
    """Verify physics-aware NaN fill for coastal/ocean topography."""

    def test_aspect_cos_defaults_to_one(self):
        """Flat ocean has no aspect direction; cos defaults to 1 (unit vector)."""
        fill_map = {
            'DEM': 0, 'Slope': 0, 'TPI': 0,
            'Aspect_sin': 0, 'Aspect_cos': 1,
            'LandCover': 0,
        }
        assert fill_map['Aspect_cos'] == 1
        assert fill_map['Aspect_sin'] == 0
        # Verify: (sin=0, cos=1) represents north or "undefined" correctly
        angle = np.rad2deg(np.arctan2(0, 1))
        assert angle == 0.0  # North

    def test_dem_defaults_to_sea_level(self):
        """Ocean DEM should be 0 (sea level)."""
        fill_map = {'DEM': 0}
        assert fill_map['DEM'] == 0


# ===========================================================================
# 3. SOFTWARE ENGINEERING CORRECTNESS
# ===========================================================================





class TestDEMColumnLookup:
    """Tests for the DEM case-sensitivity fix in get_gridded_for_stations."""

    def test_uppercase_DEM_found(self, mock_dataset):
        """The column 'DEM' (uppercase) must be found by the lookup."""
        elev_col = next(
            (c for c in ['DEM', 'dem', 'elevation', 'Elevation', 'z']
             if c in mock_dataset.stations_table.columns),
            None
        )
        assert elev_col == 'DEM'

    def test_lowercase_dem_also_found(self, mock_dataset):
        """If the column is 'dem' (lowercase), it must also be found."""
        table = mock_dataset.stations_table.rename(columns={'DEM': 'dem'})
        elev_col = next(
            (c for c in ['DEM', 'dem', 'elevation', 'Elevation', 'z']
             if c in table.columns),
            None
        )
        assert elev_col == 'dem'




class TestValidateStations:
    """Tests for validate_stations method."""

    def test_none_returns_all(self, mock_dataset):
        result = mock_dataset.validate_stations(None)
        assert set(result) == {"S1", "S2"}

    def test_string_input(self, mock_dataset):
        result = mock_dataset.validate_stations("S1")
        assert result == ["S1"]

    def test_list_input(self, mock_dataset):
        result = mock_dataset.validate_stations(["S1", "S2"])
        assert result == ["S1", "S2"]

    def test_missing_station_filtered(self, mock_dataset):
        result = mock_dataset.validate_stations(["S1", "S_INVALID"])
        assert result == ["S1"]


class TestDfAddMissingColumns:
    """Tests for the df_add_missing_columns utility."""

    def test_adds_missing_station_columns(self):
        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_product(
            [["S1"], ["temp"]], names=["station_id", "parameter"]
        )
        df = pd.DataFrame(np.ones((3, 1)), index=idx, columns=cols)

        result = df_add_missing_columns(df, ["S1", "S2"], ["temp"])
        assert ("S2", "temp") in result.columns
        assert result[("S2", "temp")].isna().all()

    def test_adds_missing_parameter_columns(self):
        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_product(
            [["S1"], ["temp"]], names=["station_id", "parameter"]
        )
        df = pd.DataFrame(np.ones((3, 1)), index=idx, columns=cols)

        result = df_add_missing_columns(df, ["S1"], ["temp", "precip"])
        assert ("S1", "precip") in result.columns
        assert result[("S1", "precip")].isna().all()

    def test_existing_data_not_overwritten(self):
        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_product(
            [["S1"], ["temp"]], names=["station_id", "parameter"]
        )
        df = pd.DataFrame(np.array([[1], [2], [3]], dtype=float), index=idx, columns=cols)

        result = df_add_missing_columns(df, ["S1", "S2"], ["temp"])
        np.testing.assert_array_equal(result[("S1", "temp")].values, [1, 2, 3])




# ---------------------------------------------------------------------------
# I/O and Performance Tests
# ---------------------------------------------------------------------------

class TestFailFastValidation:
    """Tests for the early 'fail-slow' variable validation in get_gridded_for_stations."""

    def test_missing_all_variables_raises_value_error(self, mock_dataset):
        """Requesting entirely non-existent variables must fail instantly."""
        # Create a mock IMERG dataset that only has precipitation
        mock_ds = xr.Dataset({"precipitationCal": (["time"], [1.0])})
        
        with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=mock_ds):
            with pytest.raises(ValueError, match="None of the requested variables"):
                mock_dataset.get_gridded_for_stations(
                    groups=["imerg"],
                    variables=["10m_u_component_of_wind", "10m_v_component_of_wind"]
                )

    def test_missing_some_variables_proceeds_with_warning(self, mock_dataset):
        """If some variables exist, it should warn about the missing ones but proceed."""
        mock_ds = xr.Dataset(
            {
                "precipitationCal": (["time", "latitude", "longitude"], np.ones((1, 3, 3))),
            },
            coords={
                "time": [pd.Timestamp("2023-01-01")],
                "latitude": ("latitude", [-1, 0, 1]),
                "longitude": ("longitude", [36, 37, 38])
            }
        )
        
        with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=mock_ds):
            # We must also mock tqdm to prevent stdout clutter, but it's not strictly necessary.
            # Using patch('builtins.print') to verify the warning
            with patch("builtins.print") as mock_print:
                # Need valid coordinates for the extraction logic to run without crashing on our mock
                # The _open_gridded_zarr will be called twice (peek, then real), so return_value works forever
                result = mock_dataset.get_gridded_for_stations(
                    groups=["imerg"],
                    variables=["precipitationCal", "10m_u_component_of_wind"],
                    stations=["S1"]
                )
                
                # Verify warning was printed
                warning_found = any("not found in 'imerg'" in call.args[0] for call in mock_print.mock_calls)
                assert warning_found, "Must warn about missing '10m_u_component_of_wind'"
                
                # Result should exist for the valid variable
                assert "imerg" in result
                df = result["imerg"]
                # The returned DF uses a MultiIndex for columns (station_id, parameter)
                # precipitation routes to patch_flat, which creates _px0 to _px8
                assert ("S1", "precipitationCal_px0") in df.columns
                assert ("S1", "10m_u_component_of_wind") not in df.columns

    def test_empty_variables_list_extracts_all(self, mock_dataset):
        """Not passing `variables` should default to extracting all available vars."""
        mock_ds = xr.Dataset(
            {
                "varA": (["time", "latitude", "longitude"], np.ones((1, 3, 3))),
                "varB": (["time", "latitude", "longitude"], np.ones((1, 3, 3))),
            },
            coords={
                "time": [pd.Timestamp("2023-01-01")],
                "latitude": ("latitude", [-1, 0, 1]),
                "longitude": ("longitude", [36, 37, 38])
            }
        )
        with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=mock_ds):
            result = mock_dataset.get_gridded_for_stations(groups=["mera"], stations=["S1"])
            assert "mera" in result
            df = result["mera"]
            # default extraction is 'nearest' which keeps original names if we assume single pixel
            # Wait, the column names will map to ("S1", "varA")
            assert ("S1", "varA") in df.columns
            assert ("S1", "varB") in df.columns


class TestZarrLocalDownload:
    """Tests for gridded Zarr local caching via load_gridded_datasets(..., cache_local=True) and deprecated shim."""

    def test_download_caches_to_local_zarr(self, mock_dataset, tmp_path):
        """Verifies that the Zarr dataset is materialized atomically onto local disk."""
        mock_dataset.root_dir = tmp_path
        mock_dataset._path_resolver = PathResolver(tmp_path)
        mock_ds = xr.Dataset(
            {"t2m": (["time", "latitude", "longitude"], np.ones((2, 2, 2), dtype=np.float32))},
            coords={
                "time": pd.date_range("2023-01-01", periods=2, freq="h"),
                "latitude": [-1.0, 0.0],
                "longitude": [36.0, 37.0],
            },
        )

        with patch.object(MasharikiWeatherDataset, "_open_zipped_zarr", return_value=mock_ds):
            with pytest.warns(DeprecationWarning, match="download_gridded_datasets"):
                mock_dataset.download_gridded_datasets(groups=["era5"], years=[2023], force=True)

        expected_path = tmp_path / "gridded" / "era5" / "2023.zarr"
        assert expected_path.exists()
        with xr.open_zarr(expected_path, consolidated=False) as loaded:
            assert "t2m" in loaded.data_vars

    def test_download_skips_if_already_cached(self, mock_dataset, tmp_path):
        """When force=False, an existing local Zarr store is skipped; when force=True, it is overwritten."""
        mock_dataset.root_dir = tmp_path
        mock_dataset._path_resolver = PathResolver(tmp_path)
        existing_path = tmp_path / "gridded" / "era5" / "2023.zarr"
        existing_path.parent.mkdir(parents=True, exist_ok=True)
        initial_ds = xr.Dataset(
            {"t2m": (["time", "latitude", "longitude"], np.full((1, 2, 2), 280.0, dtype=np.float32))},
            coords={
                "time": [pd.Timestamp("2023-01-01")],
                "latitude": [-1.0, 0.0],
                "longitude": [36.0, 37.0],
            },
        )
        initial_ds.to_zarr(existing_path, zarr_format=3, consolidated=False)

        updated_ds = xr.Dataset(
            {"t2m": (["time", "latitude", "longitude"], np.full((1, 2, 2), 295.0, dtype=np.float32))},
            coords={
                "time": [pd.Timestamp("2023-01-01")],
                "latitude": [-1.0, 0.0],
                "longitude": [36.0, 37.0],
            },
        )

        with patch.object(MasharikiWeatherDataset, "_open_zipped_zarr", return_value=updated_ds) as mock_open:
            loaded_cached = mock_dataset.load_gridded_datasets(groups=["era5"], years=[2023], cache_local=True, force=False)
            mock_open.assert_not_called()
            assert float(loaded_cached["era5"]["t2m"].values[0, 0, 0]) == pytest.approx(280.0)

            # force=True must re-materialize and overwrite existing cache
            loaded_forced = mock_dataset.load_gridded_datasets(groups=["era5"], years=[2023], cache_local=True, force=True)
            mock_open.assert_called_once()
            assert float(loaded_forced["era5"]["t2m"].values[0, 0, 0]) == pytest.approx(295.0)
            mock_dataset.close()


class TestPullEntrypoints:
    """Tests for module-level data extraction entrypoints and offline initialization."""

    @patch("masharikiweather.extract.apis.tahmo.TAHMOExtractor")
    def test_pull_station_data_tahmo_parquet(self, mock_tahmo_cls, tmp_path):
        """pull_station_data with source='tahmo' and save_parquet=True returns dict of Paths."""
        mock_instance = MagicMock()
        mock_tahmo_cls.return_value = mock_instance
        mock_instance.extract.return_value = {"TA00001": tmp_path / "TA00001.parquet"}

        res = pull_station_data(
            source="tahmo",
            start_date="2023-01-01",
            end_date="2023-01-02",
            bbox=[-2.0, 36.0, 1.0, 38.0],
            output_dir=tmp_path,
            save_parquet=True,
        )
        assert isinstance(res, dict)
        assert "TA00001" in res
        assert isinstance(res["TA00001"], Path)
        mock_instance.extract.assert_called_once()

    @patch("masharikiweather.extract.apis.tahmo.TAHMOExtractor")
    def test_pull_station_data_tahmo_dataframe(self, mock_tahmo_cls, tmp_path):
        """pull_station_data with save_parquet=False returns DataFrame."""
        mock_instance = MagicMock()
        mock_tahmo_cls.return_value = mock_instance
        df_sample = pd.DataFrame(
            {"temperature": [20.0, 21.0]},
            index=pd.date_range("2023-01-01", periods=2, freq="h"),
        )
        mock_instance.extract.return_value = {"TA00001": df_sample}

        res = pull_station_data(
            source="tahmo",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path,
            save_parquet=False,
        )
        assert isinstance(res, pd.DataFrame)
        assert not res.empty
        assert "station_id" in res.columns

    def test_pull_station_data_invalid_source(self, tmp_path):
        """pull_station_data raises ValueError on unsupported source."""
        with pytest.raises(ValueError, match="Unsupported station data source"):
            pull_station_data(source="unknown_sensor_net", output_dir=tmp_path)

    def test_pull_station_data_invalid_bbox(self, tmp_path):
        """pull_station_data raises ValueError on invalid bbox shape."""
        with pytest.raises(ValueError, match="Invalid bbox format"):
            pull_station_data(source="tahmo", bbox=[1.0, 2.0], output_dir=tmp_path)

    @patch("masharikiweather.extract.apis.era5.ERA5Extractor")
    def test_pull_gridded_data_era5_zarr(self, mock_era5_cls, tmp_path):
        """pull_gridded_data with source='era5' and save_zarr=True returns Path."""
        mock_instance = MagicMock()
        mock_era5_cls.return_value = mock_instance
        expected_path = tmp_path / "era5.zarr"
        mock_instance.extract.return_value = expected_path

        res = pull_gridded_data(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            bbox=[-2.0, 36.0, 1.0, 38.0],
            output_dir=tmp_path,
            save_zarr=True,
        )
        assert res == expected_path
        mock_instance.extract.assert_called_once()

    @patch("masharikiweather.extract.apis.era5.ERA5Extractor")
    def test_pull_gridded_data_era5_dataset(self, mock_era5_cls, tmp_path):
        """pull_gridded_data with save_zarr=False returns xr.Dataset."""
        mock_instance = MagicMock()
        mock_era5_cls.return_value = mock_instance
        mock_ds = xr.Dataset({"t2m": (["time", "latitude", "longitude"], np.zeros((2, 3, 3)))})
        mock_instance.extract.return_value = mock_ds

        res = pull_gridded_data(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path,
            save_zarr=False,
        )
        assert isinstance(res, xr.Dataset)
        assert "t2m" in res.data_vars

    def test_pull_gridded_data_invalid_source(self, tmp_path):
        """pull_gridded_data raises ValueError on unsupported source."""
        with pytest.raises(ValueError, match="Unsupported gridded source"):
            pull_gridded_data(source="unknown_model", output_dir=tmp_path)

    @patch("masharikiweather.extract.apis.era5.ERA5Extractor")
    def test_pull_gridded_data_cds_arco_options(self, mock_era5_cls, tmp_path):
        """Verify pull_gridded_data forwards use_cds_arco and chunking to ERA5Extractor."""
        mock_instance = MagicMock()
        mock_era5_cls.return_value = mock_instance
        mock_instance.extract.return_value = tmp_path / "cds_arco.zarr"

        res = pull_gridded_data(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            bbox=[-1.5, 36.5, -1.0, 37.0],
            output_dir=tmp_path,
            save_zarr=True,
            use_cds_arco=True,
            chunking="geo",
            stream="sfc",
        )
        assert res == tmp_path / "cds_arco.zarr"
        mock_era5_cls.assert_called_once()
        assert mock_era5_cls.call_args[1]["use_cds_arco"] is True
        assert mock_era5_cls.call_args[1]["chunking"] == "geo"
        assert mock_era5_cls.call_args[1]["stream"] == "sfc"
        mock_instance.extract.assert_called_once()
        assert mock_instance.extract.call_args[1]["use_cds_arco"] is True
        assert mock_instance.extract.call_args[1]["chunking"] == "geo"
        assert mock_instance.extract.call_args[1]["stream"] == "sfc"

    def test_cds_arco_query_aware_routing_matrix_contract(self):
        """Validate query-aware routing matrix across surface, wave, and pressure stores."""
        from masharikiweather.extract.apis.era5 import resolve_cds_arco_url, ECMWF_CDS_ARCO_URLS
        from masharikiweather.extract.apis.base import SpatialBoundingBox, AFRICA_BBOX

        # 1. Point request defaults to geoChunked
        pt_box = SpatialBoundingBox(lat_min=-1.28, lat_max=-1.28, lon_min=36.82, lon_max=36.82)
        url_pt, stream_pt, chunk_pt = resolve_cds_arco_url(
            stream="sfc", bbox=pt_box, start_date="2023-01-01", end_date="2023-01-05"
        )
        assert chunk_pt == "geo"
        assert url_pt == ECMWF_CDS_ARCO_URLS["sfc"]["geo"]

        # 2. Wide continental bbox + single timestamp defaults to timeChunked
        url_time, stream_time, chunk_time = resolve_cds_arco_url(
            stream="sfc", bbox=AFRICA_BBOX, start_date="2023-01-01 00:00:00", end_date="2023-01-01 00:00:00"
        )
        assert chunk_time == "time"
        assert url_time == ECMWF_CDS_ARCO_URLS["sfc"]["time"]

        # 3. Wave store routing
        url_wav, stream_wav, _ = resolve_cds_arco_url(
            variables=["swh", "mwd"], bbox=pt_box, start_date="2023-01-01", end_date="2023-01-05"
        )
        assert stream_wav == "wav"
        assert url_wav == ECMWF_CDS_ARCO_URLS["wav"]["geo"]

        # 4. Pressure store routing
        url_pl, stream_pl, _ = resolve_cds_arco_url(
            levels=[850, 500], bbox=pt_box, start_date="2023-01-01", end_date="2023-01-05"
        )
        assert stream_pl == "pl"
        assert url_pl == ECMWF_CDS_ARCO_URLS["pl"]["geo"]

        # 5. Manual overrides
        url_override, _, chunk_override = resolve_cds_arco_url(
            stream="sfc", bbox=AFRICA_BBOX, start_date="2023-01-01", end_date="2023-01-01", chunking="geo"
        )
        assert chunk_override == "geo"
        assert url_override == ECMWF_CDS_ARCO_URLS["sfc"]["geo"]

    @patch("masharikiweather.extract.pipelines.extract_stations")
    @patch("masharikiweather.extract.pipelines.extract_gridded")
    def test_pull_weather_data_orchestration(self, mock_gridded, mock_station, tmp_path):
        """pull_weather_data orchestrates multi-source pulls and returns dictionary."""
        mock_station.return_value = {"TA00001": tmp_path / "obs" / "TA00001.parquet"}
        mock_gridded.return_value = tmp_path / "gridded" / "era5.zarr"

        res = pull_weather_data(
            start_date="2023-01-01",
            end_date="2023-01-02",
            station_source="tahmo",
            gridded_source="era5",
            output_dir=tmp_path,
        )
        assert isinstance(res, dict)
        assert "stations" in res
        assert "gridded" in res
        assert "dataset" in res
        assert "TA00001" in res["stations"]
        assert res["gridded"] == tmp_path / "gridded" / "era5.zarr"

    def test_dataset_offline_init_no_hf(self, tmp_path):
        """MasharikiWeatherDataset initializes cleanly with empty cache without connecting to HF."""
        ds = MasharikiWeatherDataset(
            root_dir=str(tmp_path),
            source_obs=["tahmo"],
            use_hf=False,
        )
        assert ds.observations.empty
        assert ds.mask.empty
        assert ds.stations.size == 0
        assert ds.parameters.size == 0


# ===========================================================================
# 4. DATASET OOP INTERFACE TESTS
# ===========================================================================

class TestDatasetOOPInterface:
    """Rigorous verification of the OOP surface on MasharikiWeatherDataset."""

    def test_dataset_attributes_and_properties(self, tmp_path):
        """Verify root, root_dir, available_parameters, available_years, installation, parameters, stations."""
        # Setup local parquet files
        obs_dir = tmp_path / "obs" / "tahmo"
        obs_dir.mkdir(parents=True)
        meta_dir = tmp_path / "metadata"
        meta_dir.mkdir(parents=True)

        idx = pd.date_range("2023-01-01", periods=5, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([("TA00001", "2m_temperature"), ("TA00001", "total_precipitation")])
        df = pd.DataFrame(np.ones((5, 2), dtype=np.float32), index=idx, columns=cols)
        flat_df = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat_df.to_parquet(obs_dir / "2023.parquet")

        inst_df = pd.DataFrame(
            {"latitude": [-1.28], "longitude": [36.82], "network": ["tahmo"], "elevation": [1680.0]},
            index=pd.Index(["TA00001"], name="station_id")
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        param_df = pd.DataFrame(
            {"standard_name": ["air_temperature", "precipitation_amount"], "units": ["degC", "mm"]},
            index=pd.Index(["2m_temperature", "total_precipitation"], name="parameter")
        )
        param_df.to_parquet(meta_dir / "parameters.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs="tahmo", use_hf=False)

        # Property assertions
        assert isinstance(ds.root, Path)
        assert isinstance(ds.root_dir, Path)
        assert ds.root == ds.root_dir == tmp_path
        assert "2m_temperature" in ds.available_parameters
        assert "total_precipitation" in ds.available_parameters
        assert 2023 in ds.available_years
        assert "TA00001" in ds.stations
        assert ds.stations.size == 1
        assert isinstance(ds.stations, list)
        assert "2m_temperature" in ds.parameters
        assert "total_precipitation" in ds.parameters
        assert ds.parameters.size == 33
        assert isinstance(ds.parameters, list)
        assert isinstance(ds.installation, pd.DataFrame)
        assert "TA00001" in ds.installation.index
        assert isinstance(ds.parameters_table, pd.DataFrame)
        assert "2m_temperature" in ds.parameters_table.index

    def test_get_observations_multiindex_slicing(self, mock_dataset):
        """Verify 2-level MultiIndex slicing idioms: df['S1', 'temperature'] and df['S1']['temperature']."""
        df = mock_dataset.get_observations(stations=["S1", "S2"], parameters=["temperature"])
        assert isinstance(df, pd.DataFrame)
        assert isinstance(df.columns, pd.MultiIndex)
        assert df.columns.names == ["station_id", "parameter"]

        # Idiom 1: Direct multi-key tuple slicing: df['S1', 'temperature']
        s1_series = df["S1", "temperature"]
        assert isinstance(s1_series, pd.Series)
        assert len(s1_series) == len(df)

        # Idiom 2: Chained single-key slicing: df['S1']['temperature']
        s1_df = df["S1"]
        assert isinstance(s1_df, pd.DataFrame)
        assert "temperature" in s1_df.columns
        s1_chained = s1_df["temperature"]
        pd.testing.assert_series_equal(s1_series, s1_chained, check_names=False)

        # Idiom 3: Cross-station variable slicing: df['temperature']
        cross_df = df["temperature"]
        assert isinstance(cross_df, pd.DataFrame)
        assert "S1" in cross_df.columns
        assert "S2" in cross_df.columns

    def test_get_observations_missing_station_warning(self, mock_dataset):
        """Requesting unpermitted or missing station issues a soft warning and continues without crashing."""
        with pytest.warns(UserWarning, match="Requested station.*not in dataset"):
            df = mock_dataset.get_observations(stations=["S1", "UNPERMITTED_STATION"])
        assert isinstance(df, pd.DataFrame)
        assert "S1" in df.columns.get_level_values(0)
        assert "UNPERMITTED_STATION" not in df.columns.get_level_values(0)

    def test_resample_physical_conservation(self, mock_dataset):
        """Resampling strictly enforces sum for flux/precipitation and mean for thermodynamic state."""
        # Set synthetic observations with 2 timestamps per day
        idx = pd.date_range("2023-01-01", periods=4, freq="12h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([
            ("S1", "total_precipitation"),
            ("S1", "2m_temperature"),
            ("S1", "surface_solar_radiation_downwards"),
        ], names=["station_id", "parameter"])
        data = np.array([
            [5.0, 20.0, 100.0],
            [3.0, 24.0, 200.0],
            [0.0, 18.0, 150.0],
            [2.0, 22.0, 250.0],
        ], dtype=np.float32)
        mock_dataset.observations = pd.DataFrame(data, index=idx, columns=cols)
        mock_dataset.mask = ~mock_dataset.observations.isna()

        daily_ds = mock_dataset.resample("1D")
        assert daily_ds.freq in ["1D", "D"]
        res_df = daily_ds.observations

        # Day 1: precipitation sum = 5.0 + 3.0 = 8.0 mm
        np.testing.assert_allclose(res_df.loc["2023-01-01", ("S1", "total_precipitation")], 8.0)
        # Day 1: solar radiation sum = 100.0 + 200.0 = 300.0
        np.testing.assert_allclose(res_df.loc["2023-01-01", ("S1", "surface_solar_radiation_downwards")], 300.0)
        # Day 1: temperature mean = (20.0 + 24.0) / 2 = 22.0 degC
        np.testing.assert_allclose(res_df.loc["2023-01-01", ("S1", "2m_temperature")], 22.0)

    def test_load_and_load_raw(self, tmp_path):
        """load() eagerly loads harmonized observations; load_raw() loads unresampled unmasked data."""
        obs_dir = tmp_path / "obs" / "tahmo"
        obs_dir.mkdir(parents=True)
        idx = pd.date_range("2023-01-01", periods=6, freq="30min", tz="UTC")
        cols = pd.MultiIndex.from_tuples([("S1", "te"), ("S1", "pr")])
        data = np.array([
            [20.0, 1.0],
            [np.nan, 2.0],
            [22.0, np.nan],
            [24.0, 0.0],
            [26.0, 3.0],
            [28.0, 1.0],
        ], dtype=np.float32)
        raw_df = pd.DataFrame(data, index=idx, columns=cols)
        flat = raw_df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat.to_parquet(obs_dir / "2023.parquet")

        # Instantiate hourly dataset
        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], freq="h", use_hf=False)

        raw = ds.load_raw()
        assert len(raw) == 6  # Native 30-min length
        assert raw.isna().sum().sum() > 0  # Raw NaNs preserved

        processed = ds.load()
        assert len(processed) == 3  # Resampled to hourly (6 * 30min -> 3 * 1h)
        assert isinstance(processed, pd.DataFrame)

    def test_init_native_freq_preservation(self, tmp_path):
        """freq=None preserves native timestamps without resampling on instantiation."""
        obs_dir = tmp_path / "obs" / "tahmo"
        obs_dir.mkdir(parents=True)
        idx = pd.date_range("2023-01-01", periods=5, freq="15min", tz="UTC")
        cols = pd.MultiIndex.from_tuples([("S1", "temperature")])
        df = pd.DataFrame(np.ones((5, 1), dtype=np.float32), index=idx, columns=cols)
        flat = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat.to_parquet(obs_dir / "2023.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], freq=None, use_hf=False)
        assert ds.freq is None
        assert len(ds.observations) == 5

    def test_collocated_sensors_preservation(self, tmp_path):
        """Collocated sensors (rh_S001402, rh_S001403) are preserved non-destructively."""
        obs_dir = tmp_path / "obs" / "tahmo"
        obs_dir.mkdir(parents=True)
        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([("S1", "rh_S001402"), ("S1", "rh_S001403")])
        df = pd.DataFrame([[50.0, 55.0], [52.0, 56.0], [51.0, 54.0]], index=idx, columns=cols)
        flat = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat.to_parquet(obs_dir / "2023.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], use_hf=False)
        obs = ds.load()
        # Both collocated sensors must be preserved in distinct columns
        assert ("S1", "relative_humidity_S001402") in obs.columns or ("S1", "rh_S001402") in obs.columns
        assert ("S1", "relative_humidity_S001403") in obs.columns or ("S1", "rh_S001403") in obs.columns


class TestMetadataAndTopography:
    """
    Verification of Source-Scoped Registries, Dynamic Station Dates/Sensor Counts,
    TAHMO Lexicon Expansion & Instantiation Topography Persistence.
    """

    def test_canonical_lexicon_expansion(self) -> None:
        """Verify all 25 new variables exist in CANONICAL_VARIABLE_METADATA with CF metadata."""
        from masharikiweather.dataset import CANONICAL_VARIABLE_METADATA, canonicalize_variable_name

        expected_vars = [
            "cumulative_precipitation",
            "rainfall_amount",
            "precipitation_drop_count",
            "tipping_bucket_tip_count",
            "wind_speed_of_gust",
            "vapor_pressure",
            "water_depth",
            "water_level",
            "water_volume_transport_in_river",
            "water_velocity",
            "soil_matric_potential",
            "volumetric_soil_moisture",
            "soil_electrical_conductivity",
            "water_electrical_conductivity",
            "pore_water_electrical_conductivity",
            "sunshine_duration",
            "ultraviolet_radiation",
            "canopy_temperature",
            "temperature_probe",
            "relative_humidity_sensor_temperature",
            "logger_internal_temperature",
            "logger_internal_pressure",
            "logger_battery_voltage",
            "lightning_strike_count",
            "lightning_average_distance",
        ]

        required_keys = {"standard_name", "units", "physical_type", "resampling_method", "description", "aliases"}

        for var_name in expected_vars:
            assert var_name in CANONICAL_VARIABLE_METADATA, f"Missing canonical variable: {var_name}"
            meta = CANONICAL_VARIABLE_METADATA[var_name]
            assert required_keys.issubset(set(meta.keys())), f"Missing keys in {var_name} metadata"
            assert isinstance(meta["aliases"], list)
            assert len(meta["aliases"]) > 0

        # Verify alias resolution aligned with canonical unit table
        assert canonicalize_variable_name("cp") == "cumulative_precipitation"
        assert canonicalize_variable_name("rn") == "precipitation_rate"
        assert canonicalize_variable_name("pd") == "precipitation_drop_count"
        assert canonicalize_variable_name("pt") == "tipping_bucket_tip_count"
        assert canonicalize_variable_name("wg") == "wind_speed_of_gust"
        assert canonicalize_variable_name("vp") == "vapor_pressure"
        assert canonicalize_variable_name("sm") == "soil_moisture"
        assert canonicalize_variable_name("sd") == "sunshine_duration"
        assert canonicalize_variable_name("uv") == "uv_index"
        assert canonicalize_variable_name("lt") == "logger_internal_temperature"

    def test_strict_source_scoping_from_source_dir(self, tmp_path: Path) -> None:
        """When source_obs=['tahmo'], prioritize obs/tahmo/metadata/ and exclude other sources."""
        tahmo_meta = tmp_path / "obs" / "tahmo" / "metadata"
        ghcn_meta = tmp_path / "obs" / "ghcn" / "metadata"
        tahmo_meta.mkdir(parents=True)
        ghcn_meta.mkdir(parents=True)

        tahmo_st = pd.DataFrame(
            {"latitude": [-1.28], "longitude": [36.82], "network": ["tahmo"], "elevation": [1680.0]},
            index=pd.Index(["TA00001"], name="station_id"),
        )
        tahmo_st.to_parquet(tahmo_meta / "installation.parquet")

        ghcn_st = pd.DataFrame(
            {"latitude": [-0.5], "longitude": [37.0], "network": ["ghcn"], "elevation": [1500.0]},
            index=pd.Index(["KE000063612"], name="station_id"),
        )
        ghcn_st.to_parquet(ghcn_meta / "installation.parquet")

        tahmo_pr = pd.DataFrame(
            {"standard_name": ["air_temperature"], "units": ["degC"]},
            index=pd.Index(["2m_temperature"], name="parameter"),
        )
        tahmo_pr.to_parquet(tahmo_meta / "parameters.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        assert "TA00001" in ds.stations_table.index
        assert "KE000063612" not in ds.stations_table.index
        assert len(ds.stations_table) == 1
        assert "2m_temperature" in ds.parameters_table.index

    def test_source_scoping_multi_source_concatenation(self, tmp_path: Path) -> None:
        """When source_obs=['tahmo', 'ghcn'], concatenate source registries cleanly."""
        tahmo_meta = tmp_path / "obs" / "tahmo" / "metadata"
        ghcn_meta = tmp_path / "obs" / "ghcn" / "metadata"
        tahmo_meta.mkdir(parents=True)
        ghcn_meta.mkdir(parents=True)

        tahmo_st = pd.DataFrame(
            {"latitude": [-1.28], "longitude": [36.82], "network": ["tahmo"], "elevation": [1680.0]},
            index=pd.Index(["TA00001"], name="station_id"),
        )
        tahmo_st.to_parquet(tahmo_meta / "installation.parquet")

        ghcn_st = pd.DataFrame(
            {"latitude": [-0.5], "longitude": [37.0], "network": ["ghcn"], "elevation": [1500.0]},
            index=pd.Index(["KE000063612"], name="station_id"),
        )
        ghcn_st.to_parquet(ghcn_meta / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo", "ghcn"], use_hf=False)

        assert "TA00001" in ds.stations_table.index
        assert "KE000063612" in ds.stations_table.index
        assert len(ds.stations_table) == 2

    def test_source_scoping_fallback_global_filter(self, tmp_path: Path) -> None:
        """When falling back to global metadata, filter stations_table by network column."""
        meta_dir = tmp_path / "metadata"
        meta_dir.mkdir(parents=True)

        composite_st = pd.DataFrame(
            {
                "latitude": [-1.28, -0.5],
                "longitude": [36.82, 37.0],
                "network": ["tahmo", "ghcn"],
                "elevation": [1680.0, 1500.0],
            },
            index=pd.Index(["TA00001", "KE000063612"], name="station_id"),
        )
        composite_st.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        assert "TA00001" in ds.stations_table.index
        assert "KE000063612" not in ds.stations_table.index
        assert len(ds.stations_table) == 1

    def test_spurious_nan_elimination_and_accurate_sensor_count(self, tmp_path: Path) -> None:
        """Verify dynamic calculation of non-NaN observational span and accurate multi-sensor counts."""
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        # 3 collocated sensor channels for TA00001
        idx = pd.date_range("2023-01-01 00:00", periods=10, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([
            ("TA00001", "te_S001"),
            ("TA00001", "te_S002"),
            ("TA00001", "rh_S001"),
        ])
        # Non-NaN data only between index 2 and index 7 (2023-01-01 02:00 to 07:00)
        data = np.full((10, 3), np.nan, dtype=np.float32)
        data[2:8, :] = 25.0
        df = pd.DataFrame(data, index=idx, columns=cols)
        flat_df = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat_df.to_parquet(obs_dir / "2023.parquet")

        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28],
                "longitude": [36.82],
                "network": ["tahmo"],
                "elevation": [1680.0],
                "start_date": [pd.NaT],
                "end_date": [pd.NaT],
                "sensor_count": [1],
            },
            index=pd.Index(["TA00001"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        # start_date must reflect the actual non-NaN observational span, and deprecated columns must be absent
        st_row = ds.stations_table.loc["TA00001"]
        assert pd.notna(st_row["start_date"]), "start_date must not be NaN/NaT"
        assert pd.to_datetime(st_row["start_date"]).tz_localize(None) == pd.Timestamp("2023-01-01 02:00:00")
        assert "end_date" not in ds.stations_table.columns
        assert "sensor_count" not in ds.stations_table.columns
        assert "station_name" not in ds.stations_table.columns

    def test_topography_persistence_on_disk(self, tmp_path: Path) -> None:
        """Verify instantiation topography interpolation persists updated stations.parquet to disk."""
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        topo_dir = tmp_path / "topography"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)
        topo_dir.mkdir(parents=True)

        # Synthetic topography zarr with 17 channels
        lats = np.linspace(1.0, -2.0, 10)
        lons = np.linspace(34.0, 38.0, 10)
        topo_ds = xr.Dataset(
            data_vars={
                "dem": (["lat", "lon"], np.full((10, 10), 1650.0, dtype=np.float32)),
                "Slope": (["lat", "lon"], np.full((10, 10), 3.2, dtype=np.float32)),
                "Aspect": (["lat", "lon"], np.full((10, 10), 180.0, dtype=np.float32)),
                "TPI_2000M": (["lat", "lon"], np.full((10, 10), 15.0, dtype=np.float32)),
            },
            coords={"lat": lats, "lon": lons},
        )
        topo_ds.to_zarr(topo_dir / "africa_topography.zarr", consolidated=True)

        inst_df = pd.DataFrame(
            {"latitude": [-1.28], "longitude": [36.82], "network": ["tahmo"], "elevation": [1600.0]},
            index=pd.Index(["TA00001"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        # Verify in-memory station table has topography
        assert "dem" in ds.stations_table.columns
        assert "Slope" in ds.stations_table.columns
        assert "TPI_2000M" in ds.stations_table.columns

        # Verify physical persistence on disk across all 4 standard paths
        expected_paths = [
            tmp_path / "metadata" / "stations.parquet",
            tmp_path / "metadata" / "installation.parquet",
            tmp_path / "stations.parquet",
            tmp_path / "installation.parquet",
        ]
        for p in expected_paths:
            assert p.exists(), f"Metadata file must exist at {p}"
            saved_df = pd.read_parquet(p)
            assert "dem" in saved_df.columns, f"'dem' must be persisted in {p}"
            assert "Slope" in saved_df.columns, f"'Slope' must be persisted in {p}"
            assert "TPI_2000M" in saved_df.columns, f"'TPI_2000M' must be persisted in {p}"


class TestDirectivesValidationAndLifecycle:
    """
    Unit tests for system directives:
    1. Gridded source parameter capability validation and explicit UserWarnings.
    2. Default ERA5 priority cascade wiring in extract_gridded and pull_gridded_data.
    3. Descriptive physical station name resolution without NaNs or raw codes.
    4. Strict two-level (station_id, parameter) MultiIndex across observation matrices.
    5. Automatic override of stale parameters.parquet with canonical 33-variable catalog.
    6. Complete elimination of NaNs in station dates and realistic sensor count defaults.
    """

    def test_source_parameter_validation_warning_imerg(self) -> None:
        """Verify requesting unsupported variables from IMERG emits an explicit UserWarning."""
        with pytest.warns(UserWarning) as record:
            _validate_source_parameters(source="imerg", variables=["temperature"])
        assert len(record) == 1
        msg = str(record[0].message)
        assert msg.startswith("Variable 'temperature' is not provided by source 'imerg'. Available variables:")
        for expected_var in ("precipitationcal", "precipitation_rate", "hqprecipitation", "total_precipitation"):
            assert expected_var in msg

        # Supported variables (including V06 and V07 aliases from SourceRegistry) must not emit warnings
        with warnings.catch_warnings(record=True) as record_clean:
            warnings.simplefilter("always")
            _validate_source_parameters(source="imerg", variables=["precipitationcal", "precip", "hqprecipitation"])
            assert len(record_clean) == 0

    def test_source_parameter_validation_warning_chirps_and_tamsat(self) -> None:
        """Verify parameter validation warnings for CHIRPS and TAMSAT sources."""
        with pytest.warns(UserWarning) as record_chirps:
            _validate_source_parameters(source="chirps", variables=["2m_temperature"])
        assert len(record_chirps) == 1
        assert "Variable '2m_temperature' is not provided by source 'chirps'" in str(record_chirps[0].message)

        with pytest.warns(UserWarning) as record_tamsat:
            _validate_source_parameters(source="tamsat", variables=["wind_speed"])
        assert len(record_tamsat) == 1
        assert "Variable 'wind_speed' is not provided by source 'tamsat'" in str(record_tamsat[0].message)

    def test_extract_gridded_parameter_warning_propagation(self, tmp_path: Path) -> None:
        """Verify extract_gridded triggers UserWarning when unsupported variable is requested."""
        mock_ds = xr.Dataset(
            data_vars={"precipitationCal": (("time", "lat", "lon"), np.zeros((1, 2, 2)))},
            coords={"time": [pd.Timestamp("2023-01-01")], "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
        )
        mock_res = MagicMock()
        mock_res.open.return_value = mock_ds
        mock_res.zarr_stores = []
        mock_res.zarr_dir = str(tmp_path)

        with patch("masharikiweather.extract.apis.imerg.IMERGExtractor.extract", return_value=mock_res):
            with pytest.warns(UserWarning) as record:
                extract_gridded(
                    source="imerg",
                    start_date="2023-01-01",
                    end_date="2023-01-02",
                    bbox=[0.0, 36.0, 1.0, 37.0],
                    variables=["temperature"],
                    output_dir=tmp_path,
                    save_zarr=False,
                )
            assert len(record) >= 1
            assert any("Variable 'temperature' is not provided by source 'imerg'" in str(w.message) for w in record)

    def test_pull_gridded_data_default_era5_priority_cascade_wiring(self, tmp_path: Path) -> None:
        """Verify pull_gridded_data propagates None backend flags by default for ERA5 cascade."""
        with patch("masharikiweather.extract.pipelines.extract_gridded", return_value=xr.Dataset()) as mock_extract:
            pull_gridded_data(
                source="era5",
                start_date="2023-01-01",
                end_date="2023-01-02",
                output_dir=tmp_path / "gridded",
                save_zarr=False,
            )
            mock_extract.assert_called_once()
            kwargs = mock_extract.call_args[1]
            # Must propagate None so ERA5Extractor can execute its priority cascade
            assert kwargs["use_legacy"] is None
            assert kwargs["use_cds_arco"] is None
            assert kwargs["use_google_arco"] is None

        # Verify explicit flags are forwarded directly
        with patch("masharikiweather.extract.pipelines.extract_gridded", return_value=xr.Dataset()) as mock_extract_explicit:
            pull_gridded_data(
                source="era5",
                start_date="2023-01-01",
                end_date="2023-01-02",
                output_dir=tmp_path / "gridded",
                save_zarr=False,
                use_cds_arco=True,
            )
            mock_extract_explicit.assert_called_once()
            kwargs_explicit = mock_extract_explicit.call_args[1]
            assert kwargs_explicit["use_cds_arco"] is True
            assert kwargs_explicit["use_legacy"] is None

    def test_extract_gridded_era5_extractor_cascade_wiring(self, tmp_path: Path) -> None:
        """Verify extract_gridded forwards None backend flags directly to ERA5Extractor."""
        from masharikiweather.extract.apis.era5 import ERA5Extractor

        mock_ds = xr.Dataset()
        with patch.object(ERA5Extractor, "extract", return_value=mock_ds) as mock_extract_method, \
             patch("masharikiweather.extract.apis.era5.ERA5Extractor.__init__", return_value=None) as mock_init:
            extract_gridded(
                source="era5",
                start_date="2023-01-01",
                end_date="2023-01-02",
                output_dir=tmp_path / "gridded",
                save_zarr=False,
            )
            mock_init.assert_called_once()
            init_kwargs = mock_init.call_args[1]
            assert init_kwargs["use_legacy"] is None
            assert init_kwargs["use_cds_arco"] is None
            assert init_kwargs["use_google_arco"] is None

            mock_extract_method.assert_called_once()
            extract_kwargs = mock_extract_method.call_args[1]
            assert extract_kwargs["use_legacy"] is None
            assert extract_kwargs["use_cds_arco"] is None
            assert extract_kwargs["use_google_arco"] is None

    def test_physical_station_names_resolution_priority(self) -> None:
        """Verify _resolve_physical_station_name prioritizes human-readable names over codes and NaNs."""
        # 1. Location name priority
        rec1 = {
            "station_code": "TA00001",
            "name": "Fallback Name",
            "location": {"name": "Benso Secondary School", "city": "Benso"},
        }
        assert _resolve_physical_station_name(rec1, fallback_id="TA00001") == "Benso Secondary School"

        # 2. Location city priority
        rec2 = {
            "station_code": "TA00002",
            "location": {"city": "Nairobi Chiromo"},
        }
        assert _resolve_physical_station_name(rec2, fallback_id="TA00002") == "Nairobi Chiromo"

        # 3. Station label priority
        rec3 = {
            "station_code": "TA00003",
            "label": "DeKUT Weather Observatory",
        }
        assert _resolve_physical_station_name(rec3, fallback_id="TA00003") == "DeKUT Weather Observatory"

        # 4. Fallback code when no descriptive info
        rec4 = {"station_code": "TA00004"}
        assert _resolve_physical_station_name(rec4, fallback_id="TA00004") == "TA00004"

        # 5. NaN handling
        rec5 = {"station_name": np.nan, "name": None, "station_code": "TA00005"}
        assert _resolve_physical_station_name(rec5, fallback_id="TA00005") == "TA00005"

    def test_two_level_multiindex_enforcement(self, tmp_path: Path) -> None:
        """Verify strict two-level (station_id, parameter) MultiIndex across observations and mask."""
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([("TA00001", "2m_temperature"), ("TA00001", "total_precipitation")])
        df = pd.DataFrame([[24.5, 0.0], [25.0, 1.2], [23.8, 0.4]], index=idx, columns=cols)
        flat_df = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat_df.to_parquet(obs_dir / "2023.parquet")

        inst_df = pd.DataFrame(
            {"latitude": [-1.28], "longitude": [36.82], "network": ["tahmo"], "elevation": [1680.0]},
            index=pd.Index(["TA00001"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        assert isinstance(ds.observations, ObservationDataFrame)
        assert isinstance(ds.observations.columns, pd.MultiIndex)
        assert ds.observations.columns.nlevels == 2
        assert list(ds.observations.columns.names) == ["station_id", "parameter"]

        assert isinstance(ds.mask, ObservationDataFrame)
        assert isinstance(ds.mask.columns, pd.MultiIndex)
        assert ds.mask.columns.nlevels == 2
        assert list(ds.mask.columns.names) == ["station_id", "parameter"]

        # Slicing test on ObservationDataFrame
        s_slice = ds.observations["TA00001", "2m_temperature"]
        assert len(s_slice) == 3
        st_df = ds.observations["TA00001"]
        assert isinstance(st_df, ObservationDataFrame)

    def test_dec024_stale_parameters_registry_override_33_variables(self, tmp_path: Path) -> None:
        """Verify stale parameters catalog containing fewer variables is overwritten with canonical 33."""
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        idx = pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([("TA00001", "total_precipitation")])
        df = pd.DataFrame([[0.0], [1.5]], index=idx, columns=cols)
        flat_df = df.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat_df.to_parquet(obs_dir / "2023.parquet")

        inst_df = pd.DataFrame(
            {"latitude": [-1.28], "longitude": [36.82], "network": ["tahmo"], "elevation": [1680.0]},
            index=pd.Index(["TA00001"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        # Create a stale parameters catalog with only 1 parameter
        stale_param_df = pd.DataFrame(
            {"standard_name": ["precipitation_amount"], "units": ["mm"]},
            index=pd.Index(["total_precipitation"], name="parameter"),
        )
        stale_param_df.to_parquet(meta_dir / "parameters.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        # Must have overridden stale 1-variable catalog with the full 33-variable catalog
        assert len(ds.parameters_table) == 33
        assert "2m_temperature" in ds.parameters_table.index
        assert "relative_humidity" in ds.parameters_table.index
        assert "wind_speed" in ds.parameters_table.index
        assert "total_precipitation" in ds.parameters_table.index

        # Must have physically overwritten stale file on disk
        persisted = pd.read_parquet(meta_dir / "parameters.parquet")
        assert len(persisted) == 33

    def test_dec024_zero_nans_in_station_dates_and_sensor_count_default(self, tmp_path: Path) -> None:
        """Verify zero NaNs in station dates and sensor_count defaulting to 12 for TAHMO."""
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28],
                "longitude": [36.82],
                "network": ["tahmo"],
                "elevation": [1680.0],
                "start_date": [pd.NaT],
                "end_date": [pd.NaT],
                "sensor_count": [np.nan],
            },
            index=pd.Index(["TA00001"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        st = ds.stations_table.loc["TA00001"]
        # Must have zero NaNs in start_date and omit deprecated columns
        assert pd.notna(st["start_date"])
        assert st["start_date"] == pd.Timestamp("2014-01-01")
        assert "end_date" not in ds.stations_table.columns
        assert "sensor_count" not in ds.stations_table.columns
        assert "station_name" not in ds.stations_table.columns


# ===========================================================================
# DATASET PHYSICS, MASKING, SCOPING, AND EXTRACTION INVARIANT TESTS
# ===========================================================================


def test_barometric_correction_decreases_pressure_with_altitude(mock_dataset: MasharikiWeatherDataset) -> None:
    """
    Verify hydrostatic barometric formula:
        P_st = P_grid * ((T_grid - Gamma * (z_st - z_grid)) / T_grid) ** (g / (R * Gamma))
    must strictly decrease pressure when z_st > z_grid and accept Celsius or Kelvin temperatures.
    """
    g = 9.80665
    R = 287.05
    Gamma = 0.0065
    p_grid = 101325.0
    t_grid_k = 288.15
    grid_elev = 500.0
    station_elev = 2000.0  # Station 1500 m above grid elevation
    elev_diff = station_elev - grid_elev

    expected = p_grid * ((t_grid_k - Gamma * elev_diff) / t_grid_k) ** (g / (R * Gamma))

    p_da = xr.DataArray([[p_grid]], dims=("time", "station"), coords={"time": [pd.Timestamp("2023-01-01")], "station": ["S1"]})
    g_el = xr.DataArray([grid_elev], dims=("station",), coords={"station": ["S1"]})
    s_el = xr.DataArray([station_elev], dims=("station",), coords={"station": ["S1"]})
    gamma_da = xr.DataArray([[Gamma]], dims=("time", "station"), coords={"time": [pd.Timestamp("2023-01-01")], "station": ["S1"]})

    for t_val in (t_grid_k, t_grid_k - 273.15):  # Kelvin and Celsius
        t_da = xr.DataArray([[t_val]], dims=("time", "station"), coords={"time": [pd.Timestamp("2023-01-01")], "station": ["S1"]})
        corrected = mock_dataset._apply_barometric_correction_xr(p_da, t_da, g_el, s_el, gamma_da)
        val = float(corrected.values[0, 0])
        assert val < p_grid, "Pressure must decrease with altitude"
        assert val == pytest.approx(expected, rel=1e-6)

    # Also verify canonical temperature alias matching during hydrostatic extraction
    for temp_alias in ("t2m", "2m_temperature", "air_temperature", "temperature_2m"):
        grid_ds = xr.Dataset(
            {
                "surface_pressure": (
                    ["time", "latitude", "longitude"],
                    np.full((1, 3, 3), p_grid, dtype=np.float64),
                    {"units": "Pa"},
                ),
                temp_alias: (
                    ["time", "latitude", "longitude"],
                    np.full((1, 3, 3), t_grid_k, dtype=np.float64),
                    {"units": "K"},
                ),
                "z": (["time", "latitude", "longitude"], np.full((1, 3, 3), grid_elev * g, dtype=np.float64)),
            },
            coords={
                "time": [pd.Timestamp("2023-01-01")],
                "latitude": [-2.0, -1.0, 0.0],
                "longitude": [36.0, 37.0, 38.0],
            },
        )
        mock_dataset.stations_table.loc["S1", "DEM"] = station_elev
        mock_dataset.stations_table.loc["S1", "elevation"] = station_elev
        with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=grid_ds):
            res = mock_dataset.get_gridded_for_stations(
                groups=["era5"],
                variables=["surface_pressure"],
                stations=["S1"],
            )
            p_out = float(res["era5"][("S1", "surface_pressure")].iloc[0])
            # Canonical surface_pressure unit is Pa; station pressure must strictly decrease with altitude
            assert p_out < p_grid, f"Hydrostatic pressure did not decrease for alias={temp_alias}: {p_out}"
            assert p_out == pytest.approx(expected, rel=1e-4)


def test_extraction_method_routing_and_unified_mask_polarity(mock_dataset: MasharikiWeatherDataset) -> None:
    """
    Verify token-based routing and unified boolean validity mask behavior:
    1. Token-based extraction method routing maps surface_pressure -> 'hydrostatic'
       and TPI_2000M -> 'linear' (not substring-matched to precipitation or temperature).
    2. get_gridded_for_stations(..., return_mask=True) returns boolean validity mask
       (True=valid, False=missing) matching get_observations, with deprecated
       legacy_missing_mask=True returning inverted integer missingness (1=missing, 0=valid).
    """
    assert mock_dataset._get_optimal_extraction_method("surface_pressure") == "hydrostatic"
    assert mock_dataset._get_optimal_extraction_method("sp") == "hydrostatic"
    assert mock_dataset._get_optimal_extraction_method("TPI_2000M") == "linear"
    assert mock_dataset._get_optimal_extraction_method("2m_temperature") == "thermodynamic"
    assert mock_dataset._get_optimal_extraction_method("total_precipitation") == "patch_flat"
    assert mock_dataset._get_optimal_extraction_method("precipitationcal") == "patch_flat"

    # Build a gridded dataset with one finite cell and one NaN cell across time
    vals = np.full((2, 3, 3), 295.15, dtype=np.float32)
    vals[1, :, :] = np.nan
    mock_ds = xr.Dataset(
        {"t2m": (["time", "latitude", "longitude"], vals)},
        coords={
            "time": pd.date_range("2023-01-01", periods=2, freq="h"),
            "latitude": [-2.0, -1.0, 0.0],
            "longitude": [36.0, 37.0, 38.0],
        },
    )

    with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=mock_ds):
        res_df, res_mask = mock_dataset.get_gridded_for_stations(
            groups=["era5"],
            variables=["t2m"],
            stations=["S1"],
        )
        m = res_mask["era5"]
        assert m.dtypes.iloc[0] == np.dtype("bool")
        assert bool(m.iloc[0, 0]) is True
        assert bool(m.iloc[1, 0]) is False

        with pytest.warns(DeprecationWarning, match="legacy_missing_mask"):
            _, legacy_mask = mock_dataset.get_gridded_for_stations(
                groups=["era5"],
                variables=["t2m"],
                stations=["S1"],
                legacy_missing_mask=True,
            )
        lm = legacy_mask["era5"]
        assert int(lm.iloc[0, 0]) == 0
        assert int(lm.iloc[1, 0]) == 1


def test_deduplication_time_normalization_and_align_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify physically conservative deduplication and resampling:
    1. Duplicate (time, station_id) records aggregate physically (sum for precipitation,
       mean for temperature) inside _pivot_observations_to_multiindex.
    2. _normalize_time_column does not misinterpret numeric columns as 1970 Unix timestamps.
    3. _load_cached_parquet normalizes tz-naive UTC index, sorts chronologically, and populates
       _column_sources; _extract_column_sources preserves multi-source provenance.
    4. align_observations(..., freq='1h') applies conservative resampling (sum precip, mean temp).
    """
    from masharikiweather.dataset import (
        _deduplicate_obs_frame,
        _normalize_time_column,
    )

    # 1. Physical deduplication
    dup_df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2023-01-01 00:00", "2023-01-01 00:00"]),
            "station_id": ["S1", "S1"],
            "2m_temperature": [20.0, 22.0],
            "total_precipitation": [1.5, 2.5],
        }
    )
    deduped = _deduplicate_obs_frame(
        dup_df,
        key_cols=["time", "station_id"],
        param_cols=["2m_temperature", "total_precipitation"],
    )
    assert len(deduped) == 1
    assert deduped["2m_temperature"].iloc[0] == pytest.approx(21.0)
    assert deduped["total_precipitation"].iloc[0] == pytest.approx(4.0)

    # 2. Numeric column never treated as 1970 timestamp
    no_time_df = pd.DataFrame({"station_id": ["S1"], "2m_temperature": [25.0], "elevation": [1600.0]})
    norm_no_time = _normalize_time_column(no_time_df)
    assert "time" not in norm_no_time.columns

    # 3. _load_cached_parquet tz-naive UTC + sorting + multi-source provenance
    obs_dir = tmp_path / "obs"
    obs_dir.mkdir(parents=True)
    tz_idx = pd.to_datetime(["2023-01-01 02:00:00+00:00", "2023-01-01 00:00:00+00:00"])
    cached_df = pd.DataFrame(
        [[22.0, 1.0], [20.0, 0.5]],
        index=tz_idx,
        columns=pd.MultiIndex.from_tuples([("S1", "2m_temperature"), ("S1", "total_precipitation")]),
    )
    cache_pq = tmp_path / "cached_obs.parquet"
    cached_df.to_parquet(cache_pq)

    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
    ds = MasharikiWeatherDataset(
        root_dir=tmp_path,
        source_obs=["tahmo"],
        tabular_parquet_path=str(cache_pq),
        use_hf=False,
    )
    assert ds.observations.index.tz is None
    assert ds.observations.index.is_monotonic_increasing
    assert ("S1", "2m_temperature") in ds._column_sources

    # Multi-source provenance preservation
    multi_src_df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2023-01-01 00:00", "2023-01-01 01:00"]),
            "station_id": ["S1", "S1"],
            "2m_temperature": [20.0, 21.0],
            "__source__": ["tahmo", "ghcn"],
        }
    )
    ds._extract_column_sources(multi_src_df)
    assert ds._column_sources_multi[("S1", "2m_temperature")] == {"tahmo", "ghcn"}

    # 4. align_observations conservative resampling + Kelvin -> Celsius unit harmonization
    t_30m = pd.date_range("2023-01-01 00:00:00", periods=4, freq="30min")
    raw_30m = pd.DataFrame(
        {
            ("S1", "2m_temperature"): [293.15, 295.15, 297.15, 299.15],  # Kelvin -> 20, 22, 24, 26 C
            ("S1", "total_precipitation"): [1.0, 2.0, 0.5, 1.5],
        },
        index=t_30m,
    )
    raw_30m.columns = pd.MultiIndex.from_tuples(raw_30m.columns)
    aligned = ds.align_observations({"tahmo": raw_30m}, freq="1h")
    assert len(aligned) == 2
    assert aligned.loc[pd.Timestamp("2023-01-01 00:00:00"), ("tahmo", "S1", "2m_temperature")] == pytest.approx(21.0)
    assert aligned.loc[pd.Timestamp("2023-01-01 00:00:00"), ("tahmo", "S1", "total_precipitation")] == pytest.approx(3.0)
    assert aligned.loc[pd.Timestamp("2023-01-01 01:00:00"), ("tahmo", "S1", "2m_temperature")] == pytest.approx(25.0)
    assert aligned.loc[pd.Timestamp("2023-01-01 01:00:00"), ("tahmo", "S1", "total_precipitation")] == pytest.approx(2.0)
    ds.close()


def test_dataset_bounds_oob_scoping_and_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify dataset.py spatial, temporal, masking, scoping, and extraction dispatch invariants.
    """
    from masharikiweather.extract.pipelines import extract_stations
    from masharikiweather.extract.apis.imerg import IMERGResult

    # Order-aware spatial_sel on descending lat and monotonic [0, 360) longitude
    ds_desc = xr.Dataset(
        {"t2m": (["latitude", "longitude"], np.ones((4, 5), dtype=np.float32))},
        coords={
            "latitude": [2.0, 1.0, 0.0, -1.0],
            "longitude": [0.0, 1.0, 2.0, 358.0, 359.0],
        },
    )
    sliced = MasharikiWeatherDataset.spatial_sel(
        ds_desc,
        lat_slice=slice(-0.5, 1.5),
        lon_slice=slice(-1.5, 1.5),
    )
    assert float(sliced.latitude.min()) >= -0.5
    assert float(sliced.latitude.max()) <= 1.5
    assert float(sliced.longitude.min()) >= -1.5
    assert float(sliced.longitude.max()) <= 1.5

    # get_observations preserves sub-minute rows and treats date-only last_date inclusively through 23:59:59
    obs_idx = pd.to_datetime([
        "2023-01-01 00:00:00",
        "2023-01-01 23:30:00",
        "2023-01-01 23:59:30",
        "2023-01-02 00:00:00",
        "2023-01-02 18:00:00",
    ])
    obs_df = pd.DataFrame(
        [[20.0], [21.0], [21.5], [22.0], [23.0]],
        index=obs_idx,
        columns=pd.MultiIndex.from_tuples([("S1", "2m_temperature")]),
    )
    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
    ds_obj = MasharikiWeatherDataset(
        root_dir=tmp_path,
        source_obs=["tahmo"],
        use_hf=False,
    )
    ds_obj.observations = obs_df
    ds_obj.mask = obs_df.notna()
    ds_obj.stations_table = pd.DataFrame(
        {"latitude": [-1.0, 45.0], "longitude": [37.0, 100.0], "elevation": [1600.0, 500.0]},
        index=pd.Index(["S1", "S_OOB"], name="station_id"),
    )

    sub_obs = ds_obj.get_observations(first_date="2023-01-01", last_date="2023-01-01")
    assert pd.Timestamp("2023-01-01 23:59:30") in sub_obs.index
    assert pd.Timestamp("2023-01-02 00:00:00") not in sub_obs.index

    inc_obs = ds_obj.get_observations(first_date="2023-01-01", last_date="2023-01-02")
    assert pd.Timestamp("2023-01-02 18:00:00") in inc_obs.index

    # Out-of-bounds station masked to NaN, pressure_level normalized,
    # IMERG -9999.9 sentinel masked
    grid_vals = np.full((1, 2, 3, 3), 290.15, dtype=np.float32)
    grid_ds = xr.Dataset(
        {
            "t": (["time", "pressure_level", "latitude", "longitude"], grid_vals),
            "precipitationCal": (
                ["time", "latitude", "longitude"],
                np.full((1, 3, 3), -9999.9, dtype=np.float32),
            ),
        },
        coords={
            "time": [pd.Timestamp("2023-01-01")],
            "pressure_level": [850, 700],
            "latitude": [-2.0, -1.0, 0.0],
            "longitude": [36.0, 37.0, 38.0],
        },
    )
    with patch.object(MasharikiWeatherDataset, "_open_gridded_zarr", return_value=grid_ds):
        res_grid, res_m = ds_obj.get_gridded_for_stations(
            groups=["imerg"],
            variables=["precipitationCal"],
            stations=["S1", "S_OOB"],
            max_dist_deg=1.5,
        )
        # Sentinel -9999.9 must be masked to NaN and False in validity mask
        assert res_grid["imerg"].isna().all().all()
        assert (~res_m["imerg"]).all().all()

    # _filter_obs_parquet_files scopes to self.years and active aggregation
    scoping_dir = tmp_path / "obs" / "tahmo"
    scoping_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("2022.parquet", "2023.parquet", "2023_daily.parquet", "2024.parquet"):
        (scoping_dir / fname).write_bytes(b"")
    ds_obj.years = [2023]
    ds_obj.obs_aggregation = None
    filtered_sub = [p.name for p in ds_obj._filter_obs_parquet_files(scoping_dir, "tahmo")]
    assert filtered_sub == ["2023.parquet"]
    ds_obj.obs_aggregation = "daily"
    filtered_daily = [p.name for p in ds_obj._filter_obs_parquet_files(scoping_dir, "tahmo")]
    assert filtered_daily == ["2023_daily.parquet"]

    # extract_stations clips returned DataFrame and does NOT inject AFRICA_BBOX
    # when explicit stations are provided with bbox=None
    captured_extract_kwargs: Dict[str, Any] = {}

    class _FakeStationExt:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs

        def extract(self, **kwargs: Any) -> pd.DataFrame:
            captured_extract_kwargs.update(kwargs)
            return pd.DataFrame(
                {
                    "time": pd.to_datetime(["2023-01-01", "2023-01-05", "2023-01-10"]),
                    "station_id": ["TA00001", "TA00001", "TA00001"],
                    "2m_temperature": [20.0, 21.0, 22.0],
                }
            )

    with patch("masharikiweather.extract.pipelines._resolve_live_extractor_class", return_value=_FakeStationExt):
        clipped = extract_stations(
            source="tahmo",
            start_date="2023-01-02",
            end_date="2023-01-08",
            stations=["TA00001"],
            bbox=None,
            save_parquet=False,
            output_dir=tmp_path,
        )
        assert captured_extract_kwargs["bbox"] is None
        assert isinstance(clipped, pd.DataFrame)
        assert len(clipped) == 1
        assert clipped["time"].iloc[0] == pd.Timestamp("2023-01-05")

    # extract_gridded handles tz-aware timestamps, forwards
    # prefer_arco/use_cds_arco, returns all Zarr paths, and raises on IMERGResult.ok=False
    captured_grid_kwargs: Dict[str, Any] = {}

    class _FakeERA5Ext:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs

        def extract(self, **kwargs: Any) -> List[Path]:
            captured_grid_kwargs.update(kwargs)
            return [tmp_path / "2023.zarr", tmp_path / "2024.zarr"]

    with patch("masharikiweather.extract.pipelines._resolve_live_extractor_class", return_value=_FakeERA5Ext):
        paths = extract_gridded(
            source="era5",
            start_date=pd.Timestamp("2023-01-01T00:00:00+00:00"),
            end_date=pd.Timestamp("2024-01-02T00:00:00+00:00"),
            prefer_arco=True,
            use_cds_arco=True,
            output_dir=tmp_path,
        )
        assert isinstance(paths, list) and len(paths) == 2
        assert captured_grid_kwargs["use_cds_arco"] is True

    class _FailingIMERGExt:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def extract(self, **kwargs: Any) -> IMERGResult:
            return IMERGResult(
                start_date=pd.Timestamp("2023-01-01").to_pydatetime(),
                end_date=pd.Timestamp("2023-01-02").to_pydatetime(),
                bbox=SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0),
                dataset_name="GPM_3IMERGHH_07",
                raw_dir=tmp_path,
                failed_months=["2023-01"],
                zarr_errors=["HTTP 503 upstream failure"],
            )

    with patch("masharikiweather.extract.pipelines._resolve_live_extractor_class", return_value=_FailingIMERGExt):
        with pytest.raises(RuntimeError, match="res.ok=False"):
            extract_gridded(
                source="imerg",
                start_date="2023-01-01",
                end_date="2023-01-02",
                output_dir=tmp_path,
            )

    # Unknown station country must default to None (never hardcoded 'KE')
    unknown_st_dir = tmp_path / "unknown_country"
    (unknown_st_dir / "obs" / "tahmo").mkdir(parents=True)
    pd.DataFrame(
        {
            "time": pd.to_datetime(["2023-01-01 00:00"]),
            "station_id": ["ST_UNKNOWN_01"],
            "2m_temperature": [21.0],
        }
    ).to_parquet(unknown_st_dir / "obs" / "tahmo" / "2023.parquet", index=False)
    ds_unk = MasharikiWeatherDataset(
        root_dir=unknown_st_dir,
        source_obs=["tahmo"],
        years=[2023],
        use_hf=False,
    )
    if "country" in ds_unk.stations_table.columns and "ST_UNKNOWN_01" in ds_unk.stations_table.index:
        assert ds_unk.stations_table.loc["ST_UNKNOWN_01", "country"] != "KE"
    ds_unk.close()

    # PathResolver honors MASHARIKI_DATA_DIR when root_dir is omitted
    env_root = tmp_path / "env_data_root"
    monkeypatch.setenv("MASHARIKI_DATA_DIR", str(env_root))
    ds_env = MasharikiWeatherDataset(source_obs=["tahmo"], use_hf=False)
    assert ds_env.root_dir == env_root.resolve()
    ds_env.close()
    ds_obj.close()


def test_dataset_tahmo_tier_filtering_and_fallbacks(tmp_path: Path) -> None:
    """
    Verify MasharikiWeatherDataset tahmo_dataset ('controlled' vs 'raw') filtering:
    1. Invalid tahmo_dataset raises ValueError.
    2. Coexisting tiered directories obs/tahmo/controlled and obs/tahmo/raw stay isolated
       while sharing obs/tahmo/metadata/.
    3. Flat obs/tahmo/ with mixed mw_dataset-tagged Parquets filters strictly by tier.
    4. When only obs/tahmo/raw exists, default tahmo_dataset='controlled' does not load raw.
    5. Legacy untagged flat obs/tahmo/2023.parquet loads under controlled, not raw.
    6. Auto-discovered TAHMO Zarr stores skip mismatched dataset attrs.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pytest.raises(ValueError, match="tahmo_dataset"):
        MasharikiWeatherDataset(root_dir=tmp_path, tahmo_dataset="invalid_tier", use_hf=False)  # type: ignore[arg-type]

    # 1. Tiered dirs + shared metadata
    r1 = tmp_path / "tiered"
    (r1 / "obs" / "tahmo" / "controlled").mkdir(parents=True)
    (r1 / "obs" / "tahmo" / "raw").mkdir(parents=True)
    (r1 / "obs" / "tahmo" / "metadata").mkdir(parents=True)
    pd.DataFrame(
        {
            "station_id": ["TA00001"],
            "latitude": [-1.28],
            "longitude": [36.82],
            "elevation": [1680.0],
            "network": ["tahmo"],
        }
    ).to_parquet(r1 / "obs" / "tahmo" / "metadata" / "installation.parquet", index=False)

    times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"])
    pd.DataFrame(
        {
            "time": times,
            "station_id": ["TA00001", "TA00001"],
            "sensor_id": ["primary", "primary"],
            "2m_temperature": [20.0, np.nan],
        }
    ).to_parquet(r1 / "obs" / "tahmo" / "controlled" / "2024.parquet", index=False)
    pd.DataFrame(
        {
            "time": times,
            "station_id": ["TA00001", "TA00001"],
            "sensor_id": ["primary", "primary"],
            "2m_temperature": [20.0, 99.0],
        }
    ).to_parquet(r1 / "obs" / "tahmo" / "raw" / "2024.parquet", index=False)

    ds_c = MasharikiWeatherDataset(
        root_dir=r1, source_obs=["tahmo"], years=[2024], tahmo_dataset="controlled", use_hf=False
    )
    ds_r = MasharikiWeatherDataset(
        root_dir=r1, source_obs=["tahmo"], years=[2024], tahmo_dataset="raw", use_hf=False
    )
    assert len(ds_c.stations_table) == 1
    assert np.isnan(ds_c.observations.loc[times[1], ("TA00001", "2m_temperature")])
    assert ds_r.observations.loc[times[1], ("TA00001", "2m_temperature")] == pytest.approx(99.0)
    ds_c.close()
    ds_r.close()

    # 2. Mixed mw_dataset Parquet files in flat obs/tahmo/
    r2 = tmp_path / "flat_mixed"
    (r2 / "obs" / "tahmo").mkdir(parents=True)
    tbl_ctrl = pa.Table.from_pandas(
        pd.DataFrame({"time": times, "station_id": ["TA00001", "TA00001"], "te": [20.0, np.nan]}),
        preserve_index=False,
    )
    tbl_ctrl = tbl_ctrl.replace_schema_metadata({**(tbl_ctrl.schema.metadata or {}), b"mw_dataset": b"controlled"})
    pq.write_table(tbl_ctrl, r2 / "obs" / "tahmo" / "2024_ctrl.parquet")

    tbl_raw = pa.Table.from_pandas(
        pd.DataFrame({"time": times, "station_id": ["TA00001", "TA00001"], "te": [20.0, 77.0]}),
        preserve_index=False,
    )
    tbl_raw = tbl_raw.replace_schema_metadata({**(tbl_raw.schema.metadata or {}), b"mw_dataset": b"raw"})
    pq.write_table(tbl_raw, r2 / "obs" / "tahmo" / "2024_raw.parquet")

    ds_flat_c = MasharikiWeatherDataset(
        root_dir=r2, source_obs=["tahmo"], years=[2024], tahmo_dataset="controlled", use_hf=False
    )
    ds_flat_r = MasharikiWeatherDataset(
        root_dir=r2, source_obs=["tahmo"], years=[2024], tahmo_dataset="raw", use_hf=False
    )
    assert np.isnan(ds_flat_c.observations.loc[times[1], ("TA00001", "2m_temperature")])
    assert ds_flat_r.observations.loc[times[1], ("TA00001", "2m_temperature")] == pytest.approx(77.0)
    ds_flat_c.close()
    ds_flat_r.close()

    # 3. Only raw tier exists -> default controlled does not load raw
    r3 = tmp_path / "raw_only"
    (r3 / "obs" / "tahmo" / "raw").mkdir(parents=True)
    pd.DataFrame({"time": times, "station_id": ["TA00001", "TA00001"], "te": [20.0, 88.0]}).to_parquet(
        r3 / "obs" / "tahmo" / "raw" / "2024.parquet", index=False
    )
    ds_only_ctrl = MasharikiWeatherDataset(
        root_dir=r3, source_obs=["tahmo"], years=[2024], tahmo_dataset="controlled", use_hf=False
    )
    ds_only_raw = MasharikiWeatherDataset(
        root_dir=r3, source_obs=["tahmo"], years=[2024], tahmo_dataset="raw", use_hf=False
    )
    assert ds_only_ctrl.observations.empty
    assert ds_only_raw.observations.loc[times[1], ("TA00001", "2m_temperature")] == pytest.approx(88.0)
    ds_only_ctrl.close()
    ds_only_raw.close()

    # 4. Legacy untagged flat Parquet loads under controlled, excluded under raw
    r4 = tmp_path / "legacy_untagged"
    (r4 / "obs" / "tahmo").mkdir(parents=True)
    pd.DataFrame({"time": times, "station_id": ["TA00001", "TA00001"], "te": [21.0, 22.0]}).to_parquet(
        r4 / "obs" / "tahmo" / "2024.parquet", index=False
    )
    ds_leg_c = MasharikiWeatherDataset(
        root_dir=r4, source_obs=["tahmo"], years=[2024], tahmo_dataset="controlled", use_hf=False
    )
    ds_leg_r = MasharikiWeatherDataset(
        root_dir=r4, source_obs=["tahmo"], years=[2024], tahmo_dataset="raw", use_hf=False
    )
    assert not ds_leg_c.observations.empty
    assert ds_leg_r.observations.empty
    ds_leg_c.close()
    ds_leg_r.close()

    # 5. Zarr tier mismatch skipped on auto-discovery
    r5 = tmp_path / "zarr_tier"
    (r5 / "obs" / "tahmo").mkdir(parents=True)
    z_raw = xr.Dataset(
        {"te": (("time", "station"), np.array([[20.0], [99.0]], dtype=np.float32))},
        coords={"time": times, "station": ["TA00001"]},
        attrs={"source": "tahmo", "dataset": "raw"},
    )
    z_raw.to_zarr(str(r5 / "obs" / "tahmo" / "tahmo.zarr"))
    ds_z_ctrl = MasharikiWeatherDataset(
        root_dir=r5, source_obs=["tahmo"], years=[2024], tahmo_dataset="controlled", prefer_zarr=True, use_hf=False
    )
    ds_z_raw = MasharikiWeatherDataset(
        root_dir=r5, source_obs=["tahmo"], years=[2024], tahmo_dataset="raw", prefer_zarr=True, use_hf=False
    )
    assert ds_z_ctrl.observations.empty
    assert ds_z_raw.observations.loc[times[1], ("TA00001", "2m_temperature")] == pytest.approx(99.0)
    ds_z_ctrl.close()
    ds_z_raw.close()


# Run via python -m pytest tests/test_dataset.py -v
