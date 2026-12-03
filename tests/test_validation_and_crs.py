"""
Unit and Integration Tests for CRS Compliance and Centralized Safe Validation.

Tests:
1. WGS 84 (EPSG:4326) CRS enforcement, CF grid_mapping conventions, and lazy dask preservation.
2. Centralized variable validation with fuzzy matching and cross-source extractor suggestions.
3. Station identifier validation, cross-network mismatch diagnostics (KEMU on TAHMO, TA00185 on GHCN).
4. High-throughput vectorized temporal coverage validation across station catalogs.
5. BaseExtractor subclass validation method integration.
"""

from __future__ import annotations

import difflib
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    DEFAULT_CACHE_DIR,
    GLOBAL_EXTRACTOR_VARIABLE_REGISTRY,
    REGIONAL_CENTROIDS,
    BaseExtractor,
    BaseGriddedExtractor,
    BasePointAPIWrapper,
    BaseStationExtractor,
    CRSComplianceError,
    CRSValidationResult,
    ExtractionRequest,
    ExtractionResult,
    ExtractionValidationError,
    SpatialBoundingBox,
    SpatialCoverageError,
    StationNotFoundError,
    StationValidationResult,
    TemporalCoverageError,
    TemporalRange,
    TemporalValidationResult,
    VariableNotAvailableError,
    VariableValidationResult,
    detect_station_network_heuristic,
    enforce_wgs84_crs,
    find_spatial_dimensions,
    normalize_locations,
    parse_date_bounds,
    parse_spatial_bbox,
    parse_utc_naive,
    resolve_cache_dir,
    slice_bbox_lon_aware,
    suggest_extractor_for_variable,
    validate_crs_compliance,
    validate_gridded_dataset,
    validate_station_identifiers,
    validate_temporal_coverage,
    validate_variables,
)
from masharikiweather.extract.apis.era5 import ERA5Extractor
from masharikiweather.extract.apis.ghcnd import GHCNExtractor
from masharikiweather.extract.apis.imerg import IMERGExtractor
from masharikiweather.extract.apis.tahmo import TAHMOExtractor


# =====================================================================
# 1. CRS Compliance & Grid Mapping Tests
# =====================================================================

class TestCRSCompliance:
    """Test suite for WGS 84 (EPSG:4326) CF-1.8+ grid_mapping conventions."""

    def test_find_spatial_dimensions(self):
        """Test identification of varying latitude and longitude coordinate names."""
        ds1 = xr.Dataset(coords={"latitude": [0.0, 1.0], "longitude": [36.0, 37.0]})
        lat, lon = find_spatial_dimensions(ds1)
        assert lat == "latitude"
        assert lon == "longitude"

        ds2 = xr.Dataset(coords={"lat": [-1.0, 0.0], "lon": [34.0, 35.0]})
        lat2, lon2 = find_spatial_dimensions(ds2)
        assert lat2 == "lat"
        assert lon2 == "lon"

        ds3 = xr.Dataset(coords={"y": [10.0, 20.0], "x": [30.0, 40.0]})
        lat3, lon3 = find_spatial_dimensions(ds3)
        assert lat3 == "y"
        assert lon3 == "x"

    def test_enforce_wgs84_crs_standardization(self):
        """Test standardizing coordinate names, CF attributes, and grid_mapping variable."""
        lats = np.array([-2.0, -1.0, 0.0, 1.0])
        lons = np.array([35.0, 36.0, 37.0, 38.0])
        data = np.random.randn(4, 4)

        ds_raw = xr.Dataset(
            data_vars={"total_precipitation": (("lat", "lon"), data)},
            coords={"lat": lats, "lon": lons},
        )

        ds_cf = enforce_wgs84_crs(ds_raw, standardize_names=True)

        # Coordinate dimension standardization
        assert "latitude" in ds_cf.dims
        assert "longitude" in ds_cf.dims
        assert "lat" not in ds_cf.dims
        assert "lon" not in ds_cf.dims

        # CF coordinate attributes
        assert ds_cf["latitude"].attrs["standard_name"] == "latitude"
        assert ds_cf["latitude"].attrs["units"] == "degrees_north"
        assert ds_cf["latitude"].attrs["axis"] == "Y"

        assert ds_cf["longitude"].attrs["standard_name"] == "longitude"
        assert ds_cf["longitude"].attrs["units"] == "degrees_east"
        assert ds_cf["longitude"].attrs["axis"] == "X"

        # CF grid_mapping container variable
        assert "spatial_ref" in ds_cf
        gm_attrs = ds_cf["spatial_ref"].attrs
        assert gm_attrs["grid_mapping_name"] == "latitude_longitude"
        assert gm_attrs["epsg_code"] == "EPSG:4326"
        assert gm_attrs["semi_major_axis"] == 6378137.0
        assert "spatial_ref" in gm_attrs or "crs_wkt" in gm_attrs

        # Data variable attribute mapping
        assert ds_cf["total_precipitation"].attrs["grid_mapping"] == "spatial_ref"

    def test_enforce_wgs84_crs_custom_grid_mapping_name_preserves_epsg_code(self, tmp_path: Path) -> None:
        """Verify custom grid_mapping_name, epsg_code, and Zarr round-trip survive rioxarray.write_crs."""
        ds_raw = xr.Dataset(
            data_vars={"2m_temperature": (("lat", "lon"), np.zeros((2, 2), dtype=np.float32))},
            coords={"lat": np.array([-1.0, 0.0]), "lon": np.array([36.0, 37.0])},
        )
        ds_cf = enforce_wgs84_crs(ds_raw, grid_mapping_name="crs")
        assert "crs" in ds_cf.variables
        assert "spatial_ref" not in ds_cf.variables
        assert ds_cf["crs"].attrs["epsg_code"] == "EPSG:4326"
        assert ds_cf["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
        assert ds_cf["2m_temperature"].attrs["grid_mapping"] == "crs"
        assert "grid_mapping" not in ds_cf["2m_temperature"].encoding

        out_zarr = tmp_path / "crs_roundtrip.zarr"
        ds_cf.to_zarr(out_zarr, mode="w", zarr_format=3, consolidated=False)
        with xr.open_zarr(out_zarr, consolidated=False) as reopened:
            assert "crs" in reopened.variables
            assert reopened["crs"].attrs["epsg_code"] == "EPSG:4326"

    def test_enforce_wgs84_crs_longitude_wrapping(self):
        """Test wrapping longitudes from [0, 360) to [-180, 180] and maintaining monotonicity."""
        # Unwrapped longitudes crossing prime meridian
        raw_lons = np.array([350.0, 355.0, 0.0, 5.0, 10.0])
        raw_lats = np.array([-1.0, 0.0, 1.0])
        temp_data = np.arange(15).reshape(3, 5)

        ds = xr.Dataset(
            data_vars={"2m_temperature": (("latitude", "longitude"), temp_data)},
            coords={"latitude": raw_lats, "longitude": raw_lons},
        )

        ds_wrapped = enforce_wgs84_crs(ds, wrap_lon_to_180=True)

        expected_lons = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
        np.testing.assert_allclose(ds_wrapped["longitude"].values, expected_lons)
        assert bool(np.all(np.diff(ds_wrapped["longitude"].values) > 0))

    def test_enforce_wgs84_crs_preserves_dask_laziness(self):
        """Test that CRS enforcement preserves lazy Dask arrays without computing them."""
        import dask.array as da

        lats = np.linspace(-4.0, 4.0, 10)
        lons = np.linspace(34.0, 42.0, 10)
        dask_data = da.zeros((10, 10), chunks=(5, 5))

        ds = xr.Dataset(
            data_vars={"wind_speed": (("lat", "lon"), dask_data)},
            coords={"lat": lats, "lon": lons},
        )

        assert isinstance(ds["wind_speed"].data, da.Array)
        ds_cf = enforce_wgs84_crs(ds, standardize_names=True)
        assert isinstance(ds_cf["wind_speed"].data, da.Array)

    def test_validate_crs_compliance_success_and_failure(self):
        """Test CRS compliance validator on valid and non-compliant datasets."""
        # 1. Compliant dataset
        lats = np.linspace(-4.0, 4.0, 5)
        lons = np.linspace(34.0, 42.0, 5)
        ds_valid = xr.Dataset(
            data_vars={"total_precipitation": (("latitude", "longitude"), np.zeros((5, 5)))},
            coords={"latitude": lats, "longitude": lons},
        )
        ds_valid = enforce_wgs84_crs(ds_valid)
        res_valid = validate_crs_compliance(ds_valid, strict=True)
        assert res_valid.is_compliant
        assert res_valid.epsg_code == 4326
        assert res_valid.has_grid_mapping

        # 2. Non-compliant: Out-of-bounds latitude
        ds_bad_lat = xr.Dataset(
            coords={"latitude": [-95.0, 0.0], "longitude": [35.0, 36.0]}
        )
        res_bad_lat = validate_crs_compliance(ds_bad_lat, strict=False)
        assert not res_bad_lat.is_compliant
        assert any("Latitude bounds" in issue for issue in res_bad_lat.issues)

        with pytest.raises(CRSComplianceError):
            validate_crs_compliance(ds_bad_lat, strict=True)


# =====================================================================
# 2. Centralized Variable Validation Tests
# =====================================================================

class TestVariableValidation:
    """Test suite for variable availability checks, fuzzy matching, and cross-source suggestions."""

    def test_variable_validation_success(self):
        """Test validation when all requested variables are available in extractor."""
        res = validate_variables(
            requested_variables=["total_precipitation", "uncalibrated_precipitation"],
            extractor_name="imerg",
            strict=True,
        )
        assert res.is_valid
        assert res.valid_variables == ["total_precipitation", "uncalibrated_precipitation"]
        assert len(res.invalid_variables) == 0

    def test_variable_validation_fuzzy_matching(self):
        """Test fuzzy matching suggestion when a typo is passed."""
        res = validate_variables(
            requested_variables=["preciptation"],
            extractor_name="imerg",
            strict=False,
        )
        assert not res.is_valid
        assert "preciptation" in res.invalid_variables
        assert "preciptation" in res.suggestions
        assert any("precipitation" in s for s in res.suggestions["preciptation"])

    def test_cross_extractor_suggestions_temperature_from_imerg(self):
        """
        Verify that requesting '2m_temperature' from IMERG produces a diagnostic
        identifying that IMERG is precipitation-only and suggests ERA5, TAHMO, GHCN, CDS-InSitu.
        """
        with pytest.raises(VariableNotAvailableError) as exc_info:
            validate_variables(
                requested_variables=["2m_temperature"],
                extractor_name="imerg",
                strict=True,
            )

        err_msg = str(exc_info.value)
        assert "2m_temperature" in err_msg
        assert "imerg" in err_msg.lower()
        # Ensure cross-source recommendations are listed
        assert "era5" in err_msg.lower()
        assert "tahmo" in err_msg.lower()

    def test_variable_validation_non_strict_warning(self):
        """Test that strict=False emits a UserWarning rather than raising an exception."""
        with pytest.warns(UserWarning, match="Variable 'humidity' is not provided"):
            res = validate_variables(
                requested_variables=["total_precipitation", "humidity"],
                extractor_name="imerg",
                strict=False,
            )
            assert not res.is_valid
            assert res.valid_variables == ["total_precipitation"]
            assert res.invalid_variables == ["humidity"]


# =====================================================================
# 3. Station Identifier & Network Diagnostic Tests
# =====================================================================

class TestStationValidation:
    """Test suite for station ID format detection and cross-network mismatch diagnostics."""

    def test_detect_station_network_heuristic(self):
        """Test regex pattern detection for TAHMO, GHCN, CDS, and ICAO/KMD."""
        assert detect_station_network_heuristic("TA00185") == "tahmo"
        assert detect_station_network_heuristic("TA00001") == "tahmo"
        assert detect_station_network_heuristic("KE000063740") == "ghcn"
        assert detect_station_network_heuristic("USW00094728") == "ghcn"
        assert detect_station_network_heuristic("63740") == "cds_insitu"
        assert detect_station_network_heuristic("0-20000-0-63740") == "cds_insitu"
        assert detect_station_network_heuristic("KEMU") == "icao_kmd"
        assert detect_station_network_heuristic("HKMO") == "icao_kmd"

    def test_station_cross_network_mismatch_kemu_on_tahmo(self):
        """
        Verify that requesting KEMU on TAHMO catches that KEMU is an ICAO/KMD airport code
        and suggests GHCNExtractor or CDSInSituExtractor.
        """
        with pytest.raises(StationNotFoundError) as exc_info:
            validate_station_identifiers(
                stations=["KEMU"],
                extractor_network="tahmo",
                strict=True,
            )

        err_msg = str(exc_info.value)
        assert "KEMU" in err_msg
        assert "TAHMO" in err_msg
        assert "Kenya Meteorological Department" in err_msg or "ICAO" in err_msg
        assert "GHCNExtractor" in err_msg or "CDSInSituExtractor" in err_msg

    def test_station_cross_network_mismatch_tahmo_on_ghcn(self):
        """
        Verify that requesting TA00185 on GHCN catches that TA corresponds to TAHMO
        and suggests TAHMOExtractor.
        """
        with pytest.raises(StationNotFoundError) as exc_info:
            validate_station_identifiers(
                stations=["TA00185"],
                extractor_network="ghcnd",
                strict=True,
            )

        err_msg = str(exc_info.value)
        assert "TA00185" in err_msg
        assert "TAHMOExtractor" in err_msg

    def test_vectorized_station_catalog_membership(self):
        """Test validation against a provided catalog DataFrame."""
        catalog = pd.DataFrame({
            "station_id": ["TA00001", "TA00002", "TA00003"],
            "station_name": ["Station A", "Station B", "Station C"],
        })

        # Valid query
        res = validate_station_identifiers(
            stations=["TA00001", "TA00002"],
            valid_catalog=catalog,
            extractor_network="tahmo",
            strict=True,
        )
        assert res.is_valid
        assert res.valid_stations == ["TA00001", "TA00002"]

        # Missing station with typo suggestion
        with pytest.raises(StationNotFoundError) as exc_info:
            validate_station_identifiers(
                stations=["TA00001", "TA00004"],
                valid_catalog=catalog,
                extractor_network="tahmo",
                strict=True,
            )
        assert "TA00004" in str(exc_info.value)


# =====================================================================
# 4. Vectorized Temporal Coverage Tests
# =====================================================================

class TestTemporalCoverageValidation:
    """Test suite for high-throughput vectorized temporal coverage validation."""

    def test_vectorized_temporal_coverage_fractions(self):
        """Test vectorized computation of active, pre-commission, and post-decommission stations."""
        catalog = pd.DataFrame([
            {"station_id": "TA00001", "start_date": "2016-01-01", "end_date": "2020-12-31"},
            {"station_id": "TA00002", "start_date": "2018-01-01", "end_date": "2024-01-01"},
            {"station_id": "TA00003", "start_date": "2010-01-01", "end_date": "2014-12-31"},  # Decommissioned
            {"station_id": "TA00004", "start_date": "2022-01-01", "end_date": "2025-01-01"},  # Pre-commissioned
        ])

        query_range = TemporalRange.from_dates("2015-01-01", "2019-12-31")

        res = validate_temporal_coverage(
            temporal_range=query_range,
            station_catalog=catalog,
            strict=False,
        )

        assert "TA00001" in res.active_stations
        assert "TA00002" in res.active_stations
        assert "TA00003" in res.post_decommission_stations
        assert "TA00004" in res.pre_commission_stations

        # Coverage fractions: TA00001 was active 2016 to 2019 (4 of 5 years = 0.8)
        assert pytest.approx(res.coverage_fractions["TA00001"], rel=1e-2) == 0.8
        # TA00003 and TA00004 had zero coverage
        assert res.coverage_fractions["TA00003"] == 0.0
        assert res.coverage_fractions["TA00004"] == 0.0

    def test_extractor_operational_bounds_check(self):
        """Test bounds check against API earliest/latest operational limits."""
        bounds = (pd.Timestamp("2000-01-01"), pd.Timestamp("2025-01-01"))
        # Range earlier than API existed
        out_of_bounds_range = TemporalRange.from_dates("1990-01-01", "1995-01-01")

        with pytest.raises(TemporalCoverageError):
            validate_temporal_coverage(
                temporal_range=out_of_bounds_range,
                extractor_bounds=bounds,
                strict=True,
            )


# =====================================================================
# 5. BaseExtractor Integration Tests
# =====================================================================

class TestBaseExtractorIntegration:
    """Test extractor instance method integration across IMERG, TAHMO, GHCN, and ERA5."""

    def test_imerg_extractor_rejects_temperature(self, tmp_path: Path):
        """Test that IMERGExtractor.extract rejects temperature with cross-source suggestion."""
        extractor = IMERGExtractor(output_dir=tmp_path)
        with pytest.raises(VariableNotAvailableError) as exc_info:
            extractor.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                variables=["2m_temperature"],
            )
        assert "2m_temperature" in str(exc_info.value)
        assert "imerg" in str(exc_info.value).lower()

    def test_tahmo_extractor_rejects_kemu(self, tmp_path: Path):
        """Test that TAHMOExtractor.extract rejects KEMU with ICAO diagnostic."""
        extractor = TAHMOExtractor(output_dir=tmp_path, api_key="dummy", api_secret="dummy")
        with pytest.raises(StationNotFoundError) as exc_info:
            extractor.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                stations=["KEMU"],
            )
        assert "KEMU" in str(exc_info.value)
        assert "TAHMO" in str(exc_info.value)

    def test_ghcn_extractor_rejects_tahmo_station(self, tmp_path: Path):
        """Test that GHCNExtractor.extract rejects TA00185 with TAHMO diagnostic."""
        extractor = GHCNExtractor(output_dir=tmp_path)
        with pytest.raises(StationNotFoundError) as exc_info:
            extractor.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                stations=["TA00185"],
            )
        assert "TA00185" in str(exc_info.value)
        assert "TAHMOExtractor" in str(exc_info.value)

    def test_base_extractor_enforce_and_validate_crs(self, tmp_path: Path):
        """Test enforce_crs and validate_crs methods on BaseExtractor instance."""
        extractor = ERA5Extractor(output_dir=tmp_path)
        ds = xr.Dataset(
            data_vars={"2m_temperature": (("lat", "lon"), np.zeros((3, 3)))},
            coords={"lat": [-1.0, 0.0, 1.0], "lon": [35.0, 36.0, 37.0]},
        )
        ds_cf = extractor.enforce_crs(ds)
        res = extractor.validate_crs(ds_cf, strict=True)
        assert res.is_compliant
        assert res.has_grid_mapping


# =====================================================================
# 6. Core Contract, CRS, Lon-Wrap, Temporal & Wrapper Tests
# =====================================================================


def test_wgs84_crs_yx_coords_and_oob_station_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verify spatial, CRS, and cache contracts:
    1. enforce_wgs84_crs handles (y, x) dims, descending latitudes, and [0, 360) -> [-180, 180]
       longitude wrapping with ascending coordinate sorting and WGS84 CF metadata.
    2. slice_bbox_lon_aware slices West Africa negative longitudes across [0, 360) prime
       meridian without dropping [-20, 0) and sorts both axes ascending.
    3. validate_gridded_dataset checks spatial coverage against bbox and rejects disjoint grids.
    4. parse_spatial_bbox enforces [lat_min, lon_min, lat_max, lon_max] and emits
       DeprecationWarning on positional 4-tuples recommending SpatialBoundingBox.
    5. resolve_cache_dir honors explicit -> MASHARIKI_CACHE_DIR -> ~/.cache/masharikiweather.
    """
    # 1. (y, x) dims with descending y and [0, 360) x
    y_desc = np.array([15.0, 10.0, 5.0, 0.0])
    x_360 = np.array([345.0, 355.0, 0.0, 10.0, 20.0])
    grid_vals = np.arange(len(y_desc) * len(x_360), dtype=float).reshape(len(y_desc), len(x_360))
    ds_yx = xr.Dataset(
        data_vars={"dem": (("y", "x"), grid_vals)},
        coords={"y": y_desc, "x": x_360},
    )

    ds_norm = enforce_wgs84_crs(ds_yx, standardize_names=True, wrap_lon_to_180=True)
    assert list(ds_norm["dem"].dims) == ["latitude", "longitude"]
    np.testing.assert_allclose(ds_norm["latitude"].values, [0.0, 5.0, 10.0, 15.0])
    np.testing.assert_allclose(ds_norm["longitude"].values, [-15.0, -5.0, 0.0, 10.0, 20.0])
    assert bool(np.all(np.diff(ds_norm["latitude"].values) > 0))
    assert bool(np.all(np.diff(ds_norm["longitude"].values) > 0))
    # Verify data stayed aligned with coordinate permutation (y=0.0 was index 3, x=345->-15 was index 0)
    assert ds_norm["dem"].sel(latitude=0.0, longitude=-15.0).item() == grid_vals[3, 0]
    assert ds_norm["dem"].sel(latitude=15.0, longitude=20.0).item() == grid_vals[0, 4]
    crs_res = validate_crs_compliance(ds_norm, strict=True)
    assert crs_res.is_compliant
    assert crs_res.epsg_code == 4326

    # 2. slice_bbox_lon_aware on [0, 360) dataset with descending latitude (Google ARCO style)
    lats_arco = np.linspace(40.0, -40.0, 81)  # 1 deg descending
    lons_arco = np.arange(0.0, 360.0, 1.0)    # 1 deg [0, 360)
    arco_data = (lats_arco[:, None] * 1000.0) + lons_arco[None, :]
    ds_arco = xr.Dataset(
        data_vars={"2m_temperature": (("latitude", "longitude"), arco_data)},
        coords={"latitude": lats_arco, "longitude": lons_arco},
    )

    west_africa_bbox = SpatialBoundingBox(lat_min=4.0, lat_max=18.0, lon_min=-18.0, lon_max=16.0)
    ds_wa = slice_bbox_lon_aware(ds_arco, west_africa_bbox)
    assert bool(np.all(np.diff(ds_wa["latitude"].values) > 0))
    assert bool(np.all(np.diff(ds_wa["longitude"].values) > 0))
    assert float(ds_wa["latitude"].min()) == pytest.approx(4.0)
    assert float(ds_wa["latitude"].max()) == pytest.approx(18.0)
    assert float(ds_wa["longitude"].min()) == pytest.approx(-18.0)
    assert float(ds_wa["longitude"].max()) == pytest.approx(16.0)
    # Verify -18.0 came from original 342.0 and +16.0 came from original 16.0
    assert ds_wa["2m_temperature"].sel(latitude=10.0, longitude=-18.0).item() == pytest.approx(10.0 * 1000.0 + 342.0)
    assert ds_wa["2m_temperature"].sel(latitude=10.0, longitude=16.0).item() == pytest.approx(10.0 * 1000.0 + 16.0)

    # Purely western hemisphere [0, 360) slice
    west_only_bbox = SpatialBoundingBox(lat_min=5.0, lat_max=15.0, lon_min=-17.0, lon_max=-5.0)
    ds_wo = slice_bbox_lon_aware(ds_arco, west_only_bbox)
    assert float(ds_wo["longitude"].min()) == pytest.approx(-17.0)
    assert float(ds_wo["longitude"].max()) == pytest.approx(-5.0)

    # 3. validate_gridded_dataset checks bbox coverage (in-bounds passes, OOB raises SpatialCoverageError)
    res_in = validate_gridded_dataset(ds_wa, bbox=west_africa_bbox, strict=True)
    assert res_in.is_compliant
    oob_bbox = SpatialBoundingBox(lat_min=-35.0, lat_max=-25.0, lon_min=20.0, lon_max=30.0)
    with pytest.raises(SpatialCoverageError, match="completely outside"):
        validate_gridded_dataset(ds_wa, bbox=oob_bbox, strict=True)

    # 4. parse_spatial_bbox canonical [lat_min, lon_min, lat_max, lon_max] + 4-tuple DeprecationWarning
    with pytest.warns(DeprecationWarning, match="SpatialBoundingBox"):
        parsed_tuple = parse_spatial_bbox((-5.0, 33.0, 5.0, 42.0))
    assert parsed_tuple == SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)
    parsed_list = parse_spatial_bbox([-5.0, 33.0, 5.0, 42.0])
    assert parsed_list == parsed_tuple

    # 5. resolve_cache_dir precedence: explicit -> MASHARIKI_CACHE_DIR -> ~/.cache/masharikiweather
    env_cache = tmp_path / "env_cache"
    explicit_cache = tmp_path / "explicit_cache"
    monkeypatch.setenv("MASHARIKI_CACHE_DIR", str(env_cache))
    assert resolve_cache_dir(explicit_cache) == explicit_cache
    assert resolve_cache_dir(None) == env_cache
    monkeypatch.delenv("MASHARIKI_CACHE_DIR", raising=False)
    assert resolve_cache_dir(None) == Path.home() / ".cache" / "masharikiweather"
    assert isinstance(DEFAULT_CACHE_DIR, Path)


def test_unified_variable_registry_across_all_sources() -> None:
    """Verify GLOBAL_EXTRACTOR_VARIABLE_REGISTRY includes all 33 TAHMO vars and CDS SWE."""
    tahmo_entry = GLOBAL_EXTRACTOR_VARIABLE_REGISTRY["tahmo"]
    assert len(tahmo_entry["canonical_variables"]) >= 33
    assert tahmo_entry["aliases"]["sm"] == "soil_moisture"
    assert tahmo_entry["aliases"]["volumetric_soil_moisture"] == "soil_moisture"
    assert tahmo_entry["aliases"]["sr"] == "surface_downwelling_shortwave_flux"
    assert "uv_index" in tahmo_entry["canonical_variables"]

    cds_entry = GLOBAL_EXTRACTOR_VARIABLE_REGISTRY["cds_insitu"]
    assert "snow_water_equivalent" in cds_entry["canonical_variables"]

    imerg_entry = GLOBAL_EXTRACTOR_VARIABLE_REGISTRY["imerg"]
    assert imerg_entry["aliases"]["precipitation"] == "total_precipitation"
    assert imerg_entry["aliases"]["precipitationcal"] == "total_precipitation"

    # validate_variables integrates seamlessly with SourceRegistry for all sources & aliases
    ghcn_res = validate_variables(["2m_temperature", "mdpr", "wt03"], extractor_name="ghcn", strict=True)
    assert ghcn_res.is_valid
    om_res = validate_variables(["temperature_2m"], extractor_name="open_meteo", strict=True)
    assert om_res.is_valid


class TestTemporalPrimitivesAndPointWrapper:
    """Test parse_utc_naive, parse_date_bounds, BasePointAPIWrapper, and plugin contracts."""

    def test_parse_utc_naive_converts_non_utc_offsets(self) -> None:
        # +03:00 (EAT) -> UTC naive must shift -3 hours, never drop offset blindly
        ts_eat = parse_utc_naive("2024-06-15T12:00:00+03:00")
        assert ts_eat.tzinfo is None
        assert ts_eat == pd.Timestamp("2024-06-15 09:00:00")

        dt_offset = datetime(2024, 6, 15, 7, 30, tzinfo=timezone(timedelta(hours=-5)))
        ts_est = parse_utc_naive(dt_offset)
        assert ts_est.tzinfo is None
        assert ts_est == pd.Timestamp("2024-06-15 12:30:00")

        ts_date = parse_utc_naive(date(2024, 1, 15))
        assert ts_date == pd.Timestamp("2024-01-15 00:00:00")

    def test_parse_date_bounds_inclusive_and_hourly(self) -> None:
        # Date-only string expands end to 23:59:59.999999
        s, e = parse_date_bounds("2024-01-15", "2024-01-15")
        assert s == pd.Timestamp("2024-01-15 00:00:00")
        assert e == pd.Timestamp("2024-01-15 23:59:59.999999")

        # Date-only datetime.date with hourly_end=True expands to 23:00:00
        s_h, e_h = parse_date_bounds(date(2024, 1, 15), date(2024, 1, 15), hourly_end=True)
        assert s_h == pd.Timestamp("2024-01-15 00:00:00")
        assert e_h == pd.Timestamp("2024-01-15 23:00:00")

        # Explicit timestamp preserves exact precision
        s_ts, e_ts = parse_date_bounds("2024-01-15T06:00:00Z", "2024-01-15T12:30:00+03:00")
        assert s_ts == pd.Timestamp("2024-01-15 06:00:00")
        assert e_ts == pd.Timestamp("2024-01-15 09:30:00")

        # Inverted range raises ValueError
        with pytest.raises(ValueError, match="cannot exceed"):
            parse_date_bounds("2024-01-16", "2024-01-15")

        # TemporalRange.from_dates delegates cleanly
        tr = TemporalRange.from_dates("2024-01-15", "2024-01-15")
        assert tr.start == pd.Timestamp("2024-01-15 00:00:00")
        assert tr.end == pd.Timestamp("2024-01-15 23:59:59.999999")

    def test_base_point_api_wrapper_cache_atomic_and_tz_naive(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MASHARIKI_CACHE_DIR", str(tmp_path / "pt_cache"))

        class DummyPointWrapper(BasePointAPIWrapper):
            extractor_name = "dummy_point"

            def extract(self, *args, **kwargs) -> pd.DataFrame:
                return pd.DataFrame({"val": [1.0]})

        wrapper = DummyPointWrapper()
        assert wrapper.cache_dir == tmp_path / "pt_cache"
        assert wrapper._normalize_variables("ghi") == ["ghi"]
        assert wrapper._normalize_variables(["ghi", "dni"]) == ["ghi", "dni"]

        # Cache keys must distinguish location_name, variables, and components
        p1 = wrapper._get_cache_path("test", {"start": "2024-01-01"}, location_name="nairobi", variables="ghi")
        p2 = wrapper._get_cache_path("test", {"start": "2024-01-01"}, location_name="kampala", variables="ghi")
        p3 = wrapper._get_cache_path("test", {"start": "2024-01-01"}, location_name="nairobi", variables="dni")
        p4 = wrapper._get_cache_path(
            "test", {"start": "2024-01-01"}, location_name="nairobi", variables="ghi", components=["direct"]
        )
        assert len({p1, p2, p3, p4}) == 4

        # Output reshaping emits tz-naive UTC indices
        records = [
            {"time": "2024-01-01T03:00:00+03:00", "location": "nairobi", "lat": -1.29, "lon": 36.82, "variable": "ghi", "value": 500.0},
            {"time": "2024-01-01T04:00:00+03:00", "location": "nairobi", "lat": -1.29, "lon": 36.82, "variable": "ghi", "value": 600.0},
        ]
        wide = wrapper._reshape_output(records, format="wide")
        assert isinstance(wide.index, pd.DatetimeIndex)
        assert wide.index.tz is None
        assert wide.index[0] == pd.Timestamp("2024-01-01 00:00:00")

        long_df = wrapper._reshape_output(records, format="long")
        assert getattr(long_df["time"].dt, "tz", None) is None

        # Atomic Parquet write & read roundtrip
        written = wrapper._write_cache_parquet(wide, p1)
        assert written.exists()
        assert wrapper._is_cache_valid(written)
        loaded = wrapper._read_cache_parquet(written)
        assert loaded.index.tz is None
        assert list(loaded.index) == list(wide.index)

        # Deprecated .query() delegates to .extract()
        with pytest.warns(DeprecationWarning, match="deprecated"):
            out = wrapper.query()
        assert len(out) == 1

    def test_typed_contracts_and_normalize_locations(self) -> None:
        assert "kenya" in REGIONAL_CENTROIDS
        locs = normalize_locations("eastern_africa")
        assert len(locs) == 1
        assert locs[0]["name"] == "east_africa"

        req = ExtractionRequest(
            source="era5",
            start_date="2024-01-01",  # type: ignore[arg-type]
            end_date="2024-01-02",    # type: ignore[arg-type]
            bbox=SpatialBoundingBox(-5.0, 5.0, 33.0, 42.0),
            variables="2m_temperature",  # type: ignore[arg-type]
        )
        assert req.start_date == pd.Timestamp("2024-01-01 00:00:00")
        assert req.end_date == pd.Timestamp("2024-01-02 23:59:59.999999")
        assert req.variables == ("2m_temperature",)

        res = ExtractionResult(source="era5", modality="gridded", paths=[Path("a.zarr")])
        assert res.primary_path == Path("a.zarr")
        assert issubclass(BaseStationExtractor, BaseExtractor)
        assert issubclass(BaseGriddedExtractor, BaseExtractor)


# =====================================================================
# 7. Declarative Source Plugin Registry & SourceSpec Tests
# =====================================================================


class TestSourceRegistryAndSpecs:
    """Test suite for SourceRegistry, SourceSpec, @register_source, and normalize_source_name."""

    def test_builtin_sources_catalog_and_modality_filtering(self) -> None:
        from masharikiweather.extract.apis.registry import SourceRegistry, SourceSpec

        all_sources = SourceRegistry.list_sources()
        expected_13 = {
            "tahmo",
            "cds_insitu",
            "ghcn",
            "era5",
            "imerg",
            "cams",
            "merra2",
            "open_meteo",
            "nasa_power",
            "pvgis",
            "sarah3",
            "landsaf",
            "tropomi",
        }
        assert expected_13.issubset(set(all_sources))
        assert len(all_sources) >= 13

        station_sources = set(SourceRegistry.list_sources(modality="station"))
        gridded_sources = set(SourceRegistry.list_sources(modality="gridded"))
        point_sources = set(SourceRegistry.list_sources(modality="point"))
        assert {"tahmo", "cds_insitu", "ghcn"}.issubset(station_sources)
        assert {"era5", "imerg"}.issubset(gridded_sources)
        assert {
            "cams",
            "merra2",
            "open_meteo",
            "nasa_power",
            "pvgis",
            "sarah3",
            "landsaf",
            "tropomi",
        }.issubset(point_sources)

        # Every built-in spec is a frozen SourceSpec with lazy string extractor_cls or bound class
        for src in expected_13:
            spec = SourceRegistry.get(src)
            assert isinstance(spec, SourceSpec)
            assert spec.name == src
            assert (isinstance(spec.extractor_cls, str) and ":" in spec.extractor_cls) or isinstance(
                spec.extractor_cls, type
            )
            assert len(spec.variables) > 0
            assert SourceRegistry.has(src)

        # Unknown source raises KeyError with helpful suggestions
        assert not SourceRegistry.has("nonexistent_weather_source_xyz")
        with pytest.raises(KeyError, match="Unknown MasharikiWeather source"):
            SourceRegistry.get("nonexistent_weather_source_xyz")

        # Invalid modality filter raises ValueError
        with pytest.raises(ValueError, match="Invalid modality"):
            SourceRegistry.list_sources(modality="orbital")

    def test_lazy_import_isolation_in_clean_subprocess(self) -> None:
        import subprocess
        import sys

        code = (
            "import sys; "
            "from masharikiweather.extract.apis.registry import SourceRegistry, normalize_source_name; "
            "sources = SourceRegistry.list_sources(); "
            "assert len(sources) >= 13; "
            "era5_spec = SourceRegistry.get('era5'); "
            "assert era5_spec.modality == 'gridded'; "
            "assert normalize_source_name('GHCN-Daily') == 'ghcn'; "
            "forbidden = ('dagster', 'cdsapi', 'earthaccess', 'h5py', 'scipy', 'requests', "
            "'masharikiweather.extract.apis.era5', 'masharikiweather.extract.apis.imerg', "
            "'masharikiweather.extract.apis.tahmo', 'masharikiweather.extract.apis.ghcnd'); "
            "leaked = [m for m in forbidden if m in sys.modules]; "
            "assert not leaked, f'Leaked heavy modules: {leaked}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lazy import check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"

    def test_normalize_source_name_aliases_and_edge_cases(self) -> None:
        from masharikiweather.extract.apis.registry import normalize_source_name

        cases = {
            "GHCN": "ghcn",
            "ghcnd": "ghcn",
            "ghcn-d": "ghcn",
            "ghcn_daily": "ghcn",
            "GHCN-Hourly": "ghcn",
            "ghcn daily": "ghcn",
            "cds": "cds_insitu",
            "cds-insitu": "cds_insitu",
            "cds_insitu": "cds_insitu",
            "insitu": "cds_insitu",
            "CDS In-Situ": "cds_insitu",
            "era5": "era5",
            "era5-land": "era5",
            "era5_arco": "era5",
            "ERA5 ARCO": "era5",
            "imerg": "imerg",
            "gpm": "imerg",
            "gpm_imerg": "imerg",
            "GPM-IMERG": "imerg",
            "TAHMO": "tahmo",
            "cams": "cams",
            "merra2": "merra2",
            "merra-2": "merra2",
            "open_meteo": "open_meteo",
            "open-meteo": "open_meteo",
            "nasa_power": "nasa_power",
            "nasa-power": "nasa_power",
            "PVGIS": "pvgis",
            "sarah3": "sarah3",
            "sarah-3": "sarah3",
            "landsaf": "landsaf",
            "land-saf": "landsaf",
            "TROPOMI": "tropomi",
        }
        for raw, expected in cases.items():
            resolved = normalize_source_name(raw)
            assert resolved == expected, f"{raw!r} -> {resolved!r}, expected {expected!r}"
            # Idempotence
            assert normalize_source_name(resolved) == expected

        with pytest.raises(ValueError):
            normalize_source_name("   ")
        with pytest.raises(ValueError):
            normalize_source_name("../etc/passwd")

    def test_register_source_decorator_create_and_unregister_teardown(self) -> None:
        from masharikiweather.extract.apis.registry import (
            SourceRegistry,
            SourceSpec,
            VariableSpec,
            normalize_source_name,
            register_source,
        )

        dummy_spec = SourceSpec(
            name="chirps_dummy_test",
            modality="gridded",
            extractor_cls="",
            variables={
                "total_precipitation": VariableSpec(
                    canonical_name="total_precipitation",
                    canonical_unit="mm",
                    aggregation="sum",
                    physical_min=0.0,
                    physical_max=2000.0,
                    aliases=("precip", "chirps_precip"),
                )
            },
            aliases=("chirps-dummy-v2",),
            native_resolution="1D",
            default_partition_cadence="monthly",
            partition_start_date="1981-01-01",
            credential_service=None,
            concurrency_key="chirps_test_http",
            max_concurrency=2,
            storage_format="zarr",
            description="Synthetic dummy plugin for registry tests.",
        )

        try:
            @register_source(dummy_spec)
            class DummyCHIRPSExtractor:
                def __init__(self, output_dir: str = ".") -> None:
                    self.output_dir = output_dir

            assert SourceRegistry.has("chirps_dummy_test")
            assert SourceRegistry.has("chirps-dummy-v2")
            assert normalize_source_name("CHIRPS-DUMMY-V2") == "chirps_dummy_test"

            loaded_spec = SourceRegistry.get("chirps-dummy-v2")
            assert loaded_spec.name == "chirps_dummy_test"
            assert loaded_spec.extractor_cls is DummyCHIRPSExtractor
            assert getattr(DummyCHIRPSExtractor, "source_spec") == loaded_spec

            # Dynamic class resolution and instantiation
            assert SourceRegistry.resolve_extractor_class("chirps-dummy-v2") is DummyCHIRPSExtractor
            inst = SourceRegistry.create_extractor("chirps_dummy_test", output_dir="/tmp/dummy")
            assert isinstance(inst, DummyCHIRPSExtractor)
            assert inst.output_dir == "/tmp/dummy"

            # Variable resolution on custom plugin
            var_spec = SourceRegistry.resolve_variable("chirps_dummy_test", "chirps_precip")
            assert var_spec.canonical_name == "total_precipitation"
            assert var_spec.aggregation == "sum"

            # Duplicate registration without overwrite=True raises ValueError
            with pytest.raises(ValueError, match="already registered"):
                SourceRegistry.register(loaded_spec, overwrite=False)
        finally:
            SourceRegistry.unregister("chirps_dummy_test")

        # Verify clean teardown (and idempotent second unregister)
        assert not SourceRegistry.has("chirps_dummy_test")
        assert not SourceRegistry.has("chirps-dummy-v2")
        SourceRegistry.unregister("chirps_dummy_test")
        with pytest.raises(KeyError):
            SourceRegistry.get("chirps_dummy_test")

    def test_entry_point_plugin_discovery_handles_valid_and_malformed_plugins(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import importlib.metadata
        import logging

        from masharikiweather.extract.apis.registry import (
            SourceRegistry,
            SourceSpec,
            VariableSpec,
        )

        class MockEntryPoint:
            def __init__(self, name: str, loader) -> None:
                self.name = name
                self._loader = loader

            def load(self):
                return self._loader()

        class DummyPluginA:
            pass

        class DummyPluginB:
            pass

        spec_a = SourceSpec(
            name="ep_plugin_alpha",
            modality="point",
            extractor_cls=DummyPluginA,
            variables={
                "2m_temperature": VariableSpec(
                    canonical_name="2m_temperature",
                    canonical_unit="degC",
                    aggregation="mean",
                    aliases=("t2m",),
                )
            },
            aliases=("ep-alpha",),
        )
        spec_b = SourceSpec(
            name="ep_plugin_beta",
            modality="station",
            extractor_cls=DummyPluginB,
            variables={
                "total_precipitation": VariableSpec(
                    canonical_name="total_precipitation",
                    canonical_unit="mm",
                    aggregation="sum",
                    aliases=("rain",),
                )
            },
        )

        def register_hook():
            return spec_b

        def broken_loader():
            raise ImportError("Simulated missing third-party dependency")

        mock_eps = [
            MockEntryPoint("alpha", lambda: spec_a),
            MockEntryPoint("broken_plugin", broken_loader),
            MockEntryPoint("bad_type_plugin", lambda: 12345),
            MockEntryPoint("beta", lambda: register_hook),
        ]

        monkeypatch.setattr(
            importlib.metadata,
            "entry_points",
            lambda **kwargs: mock_eps if kwargs.get("group") == "masharikiweather.test_plugins" else [],
        )

        try:
            with caplog.at_level(logging.ERROR, logger="MasharikiWeather.Extract.Registry"):
                count = SourceRegistry.discover_entry_point_plugins(
                    group="masharikiweather.test_plugins"
                )

            assert count == 2
            assert SourceRegistry.has("ep_plugin_alpha")
            assert SourceRegistry.has("ep-alpha")
            assert SourceRegistry.has("ep_plugin_beta")
            assert SourceRegistry.resolve_extractor_class("ep-alpha") is DummyPluginA
            assert SourceRegistry.resolve_extractor_class("ep_plugin_beta") is DummyPluginB
            assert any("broken_plugin" in rec.message for rec in caplog.records)
            assert any("bad_type_plugin" in rec.message for rec in caplog.records)
        finally:
            SourceRegistry.unregister("ep_plugin_alpha")
            SourceRegistry.unregister("ep_plugin_beta")
            SourceRegistry._loaded_entry_point_groups.discard("masharikiweather.test_plugins")

    def test_source_spec_variables_completeness_and_resolution(self) -> None:
        from masharikiweather.extract.apis.registry import SourceRegistry

        # 1. TAHMO: all 33 TAHMO short codes, sm -> soil_moisture, uv_index safe, sensor suffix safe
        tahmo_spec = SourceRegistry.get("tahmo")
        assert len(tahmo_spec.variables) >= 33
        tahmo_33_codes = (
            "ap", "cp", "dw", "ec", "ew", "ht", "lb", "ld", "le", "lp", "lt",
            "mp", "pd", "pr", "pt", "pw", "rh", "rn", "sd", "sm", "sr", "tc",
            "td", "te", "tp", "uv", "vp", "wd", "wg", "wl", "wq", "ws", "wv",
        )
        for code in tahmo_33_codes:
            resolved = SourceRegistry.resolve_variable("tahmo", code)
            assert resolved.canonical_name in tahmo_spec.variables

        assert SourceRegistry.resolve_variable("tahmo", "sm").canonical_name == "soil_moisture"
        assert (
            SourceRegistry.resolve_variable("tahmo", "volumetric_soil_moisture").canonical_name
            == "soil_moisture"
        )
        assert SourceRegistry.resolve_variable("tahmo", "uv_index").canonical_name == "uv_index"
        assert SourceRegistry.resolve_variable("tahmo", "te_s1").canonical_name == "2m_temperature"
        assert SourceRegistry.resolve_variable("tahmo", "te_sensor_1").canonical_name == "2m_temperature"
        assert SourceRegistry.resolve_variable("tahmo", "te_SENSOR_1").canonical_name == "2m_temperature"
        assert SourceRegistry.resolve_variable("tahmo", "tp").canonical_name == "temperature_probe"
        sr_spec = SourceRegistry.resolve_variable("tahmo", "sr")
        assert sr_spec.canonical_name == "surface_downwelling_shortwave_flux"
        assert sr_spec.canonical_unit == "W m**-2"
        assert sr_spec.aggregation == "mean"

        # 2. CDS In-Situ: includes snow_water_equivalent
        cds_spec = SourceRegistry.get("cds-insitu")
        assert "snow_water_equivalent" in cds_spec.variables
        assert SourceRegistry.resolve_variable("cds", "swe").canonical_name == "snow_water_equivalent"
        assert SourceRegistry.resolve_variable("insitu", "air_temperature").canonical_name == "2m_temperature"

        # 3. GHCN: unified daily + hourly lexicons
        assert SourceRegistry.resolve_variable("ghcnd", "TMAX").canonical_name == "2m_temperature_max"
        assert SourceRegistry.resolve_variable("ghcn-d", "PRCP").canonical_name == "total_precipitation"
        assert SourceRegistry.resolve_variable("ghcn", "MDPR").canonical_name == "multiday_precipitation"
        assert SourceRegistry.resolve_variable("ghcn", "DAPR").canonical_name == "multiday_precipitation_days"
        assert SourceRegistry.resolve_variable("ghcn", "dtr").canonical_name == "diurnal_temperature_range"
        assert SourceRegistry.resolve_variable("ghcn", "wt03").canonical_name == "thunderstorm_indicator"
        assert SourceRegistry.resolve_variable("ghcn", "wt08").canonical_name == "dust_haze_indicator"
        assert (
            SourceRegistry.resolve_variable("ghcn-hourly", "dew_point_temperature").canonical_name
            == "2m_dewpoint_temperature"
        )
        assert (
            SourceRegistry.resolve_variable("ghcn-hourly", "u10m").canonical_name
            == "10m_u_component_of_wind"
        )

        # 4. ERA5: single-level + pressure-level + wave aliases
        assert SourceRegistry.resolve_variable("era5", "2t").canonical_name == "2m_temperature"
        assert SourceRegistry.resolve_variable("era5-land", "tp").canonical_name == "total_precipitation"
        assert SourceRegistry.resolve_variable("era5_arco", "q").canonical_name == "specific_humidity"
        assert (
            SourceRegistry.resolve_variable("era5", "t").canonical_name
            == "pressure_level_temperature"
        )
        assert (
            SourceRegistry.resolve_variable("era5", "swh").canonical_name
            == "significant_height_of_combined_wind_waves_and_swell"
        )
        assert SourceRegistry.resolve_extractor_class("era5") is ERA5Extractor

        # 5. IMERG: V06 (precipitationCal) + V07 (precipitation) + precipitation_rate
        assert (
            SourceRegistry.resolve_variable("imerg", "precipitation").canonical_name
            == "total_precipitation"
        )
        assert (
            SourceRegistry.resolve_variable("gpm_imerg", "precipitationCal").canonical_name
            == "total_precipitation"
        )
        assert (
            SourceRegistry.resolve_variable("imerg", "imerg_rate").canonical_name
            == "precipitation_rate"
        )
        assert (
            SourceRegistry.resolve_variable("imerg", "HQprecipitation").canonical_name
            == "high_quality_precipitation"
        )
        with pytest.raises(VariableNotAvailableError) as exc_info:
            SourceRegistry.resolve_variable("imerg", "2m_temperature")
        assert "era5" in str(exc_info.value).lower()
        assert "tahmo" in str(exc_info.value).lower()

        # 6. Point reanalysis & satellite sources (all 8)
        assert SourceRegistry.resolve_variable("cams", "no2").canonical_name == "nitrogen_dioxide"
        assert SourceRegistry.resolve_variable("merra-2", "TOTEXTTAU").canonical_name == "aod_total"
        assert (
            SourceRegistry.resolve_variable("open-meteo", "temperature_2m").canonical_name
            == "2m_temperature"
        )
        assert (
            SourceRegistry.resolve_variable("nasa-power", "ALLSKY_SFC_SW_DWN").canonical_name
            == "surface_downwelling_shortwave_flux"
        )
        assert (
            SourceRegistry.resolve_variable("pvgis", "G(i)").canonical_name
            == "surface_downwelling_shortwave_flux"
        )
        assert (
            SourceRegistry.resolve_variable("sarah-3", "sis").canonical_name
            == "surface_downwelling_shortwave_flux"
        )
        assert (
            SourceRegistry.resolve_variable("land-saf", "dssf_tot").canonical_name
            == "surface_downwelling_shortwave_flux"
        )
        assert SourceRegistry.resolve_variable("tropomi", "ch4").canonical_name == "methane"


# =====================================================================
# 8. PathResolver, Storage Contract & MetadataCatalogWriter Tests
# =====================================================================


class TestStorageContractAndPathResolver:
    """Test suite for resolve_data_root, PathResolver, canonicalize_station_columns, and MetadataCatalogWriter."""

    def test_resolve_data_root_and_path_resolver_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from masharikiweather.extract.apis.storage import PathResolver, resolve_data_root

        cwd_dir = tmp_path / "workdir"
        cwd_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        monkeypatch.delenv("MASHARIKI_DATA_DIR", raising=False)

        # 3. Default falls back to Path.cwd() / "mashariki-data"
        assert resolve_data_root(None) == cwd_dir / "mashariki-data"
        assert PathResolver().root_dir == cwd_dir / "mashariki-data"
        assert PathResolver("").root_dir == cwd_dir / "mashariki-data"

        # 2. MASHARIKI_DATA_DIR overrides cwd default
        env_root = tmp_path / "env_data"
        monkeypatch.setenv("MASHARIKI_DATA_DIR", str(env_root))
        assert resolve_data_root(None) == env_root
        assert PathResolver().root_dir == env_root

        # 1. Explicit root_dir overrides MASHARIKI_DATA_DIR
        explicit_root = tmp_path / "explicit_data"
        resolver = PathResolver(explicit_root)
        assert resolver.root_dir == explicit_root
        assert resolver.root == explicit_root

        # Canonical write layout paths
        assert resolver.obs_dir("ghcnd") == explicit_root / "obs" / "ghcn"
        assert resolver.obs_partition_path("tahmo", "2023.parquet") == explicit_root / "obs" / "tahmo" / "2023.parquet"
        assert resolver.obs_installation_path("cds-insitu") == explicit_root / "obs" / "cds_insitu" / "metadata" / "installation.parquet"
        assert resolver.obs_parameters_path("tahmo") == explicit_root / "obs" / "tahmo" / "metadata" / "parameters.parquet"
        assert resolver.gridded_dir("era5_arco") == explicit_root / "gridded" / "era5"
        assert resolver.gridded_partition_path("imerg", "2023-01") == explicit_root / "gridded" / "imerg" / "2023-01.zarr"

    def test_legacy_path_discovery_and_station_column_canonicalization(self, tmp_path: Path) -> None:
        from masharikiweather.extract.apis.storage import (
            PathResolver,
            canonicalize_station_columns,
        )

        resolver = PathResolver(tmp_path)
        legacy_obs = tmp_path / "obs" / "tahmo_station_observations"
        legacy_obs.mkdir(parents=True)
        legacy_grid = tmp_path / "gridded" / "era5_gridded_reanalysis"
        legacy_grid.mkdir(parents=True)
        legacy_inst = legacy_obs / "metadata" / "installation.parquet"
        legacy_inst.parent.mkdir(parents=True)
        pd.DataFrame({"station_code": ["TA00001"], "lat": [-1.2], "lon": [36.8]}).to_parquet(legacy_inst)

        with pytest.warns(DeprecationWarning, match="legacy"):
            obs_dirs = resolver.find_obs_dirs("tahmo")
        assert obs_dirs == [legacy_obs]

        with pytest.warns(DeprecationWarning, match="legacy"):
            grid_dirs = resolver.find_gridded_dirs("era5")
        assert grid_dirs == [legacy_grid]

        with pytest.warns(DeprecationWarning, match="legacy"):
            inst_p, params_p = resolver.find_metadata_files("tahmo")
        assert inst_p == legacy_inst
        assert params_p is None

        # Canonical directory takes priority without deprecation warning
        canonical_obs = resolver.obs_dir("tahmo")
        canonical_obs.mkdir(parents=True)
        assert resolver.find_obs_dirs("tahmo")[0] == canonical_obs

        # Legacy station column aliases coalesce and emit DeprecationWarning
        raw_df = pd.DataFrame(
            {
                "station_code": ["TA00001", None],
                "primary_station_id": [None, "TA00002"],
                "lat": [-1.28, -0.50],
                "lon": [36.82, 37.10],
                "elevationmsl": [1795.0, np.nan],
            }
        )
        with pytest.warns(DeprecationWarning, match="Legacy station column"):
            canon_df = canonicalize_station_columns(raw_df)
        assert list(canon_df["station_id"]) == ["TA00001", "TA00002"]
        assert list(canon_df["latitude"]) == [-1.28, -0.50]
        assert list(canon_df["longitude"]) == [36.82, 37.10]
        assert canon_df["elevation"].iloc[0] == 1795.0
        assert np.isnan(canon_df["elevation"].iloc[1])

    def test_metadata_catalog_writer_upsert_and_missing_preservation(self, tmp_path: Path) -> None:
        from masharikiweather.extract.apis.storage import MetadataCatalogWriter

        writer = MetadataCatalogWriter(root_dir=tmp_path)
        inst_1 = pd.DataFrame(
            [
                {"station_code": "TA00001", "name": "Nairobi", "lat": -1.28, "lon": 36.82},
                {"station_code": "TA00002", "name": "Nyeri", "lat": -0.42, "lon": 36.95},
            ]
        )
        inst_path = writer.write_installation("tahmo", inst_1)
        assert inst_path == tmp_path / "obs" / "tahmo" / "metadata" / "installation.parquet"

        # Upsert adds TA00003 and updates TA00001 elevation while keeping TA00002 intact and missing elev as NaN
        inst_2 = pd.DataFrame(
            [
                {"station_id": "TA00001", "elevation": 1795.0},
                {"station_id": "TA00003", "station_name": "Kisumu", "latitude": -0.09, "longitude": 34.76},
            ]
        )
        writer.write_installation("tahmo", inst_2, merge=True)
        merged_inst = pd.read_parquet(inst_path)
        assert set(merged_inst["station_id"]) == {"TA00001", "TA00002", "TA00003"}
        row_1 = merged_inst.loc[merged_inst["station_id"] == "TA00001"].iloc[0]
        row_2 = merged_inst.loc[merged_inst["station_id"] == "TA00002"].iloc[0]
        assert row_1["station_name"] == "Nairobi"
        assert row_1["elevation"] == 1795.0
        assert np.isnan(row_2["elevation"])
        assert row_2["country"] is None or pd.isna(row_2["country"])

        # Parameters upsert
        params_path = writer.write_parameters(
            "tahmo",
            [{"parameter_id": "2m_temperature", "units": "degC", "resampling_method": "mean"}],
        )
        writer.write_parameters(
            "tahmo",
            [{"parameter_id": "total_precipitation", "units": "mm", "resampling_method": "sum"}],
            merge=True,
        )
        merged_params = pd.read_parquet(params_path)
        assert set(merged_params["parameter_id"]) == {"2m_temperature", "total_precipitation"}

    def test_base_extractor_build_request_expands_date_only_end(self) -> None:
        class _DummyStation(BaseStationExtractor):
            extractor_name = "tahmo"

            def extract(self, *args, **kwargs):
                return {}

        ext = _DummyStation()
        req = ext.build_request("2024-01-01", "2024-01-15", variables="2m_temperature")
        assert req.start_date == pd.Timestamp("2024-01-01 00:00:00")
        assert req.end_date == pd.Timestamp("2024-01-15 23:59:59.999999")
        assert req.variables == ("2m_temperature",)

    def test_validate_temporal_coverage_handles_mixed_timezone_offsets(self) -> None:
        catalog = pd.DataFrame(
            {
                "station_id": ["TA00001", "TA00002", "TA00003"],
                "start_date": [
                    "2020-01-01T03:00:00+03:00",
                    "2020-01-01T00:00:00Z",
                    "2020-01-01",
                ],
                "end_date": [
                    "2025-12-31T23:00:00+03:00",
                    "2025-12-31T20:00:00Z",
                    "2025-12-31",
                ],
            }
        )
        tr = TemporalRange.from_dates("2023-01-01", "2023-01-10")
        res = validate_temporal_coverage(
            temporal_range=tr,
            station_catalog=catalog,
            requested_stations=["TA00001", "TA00002", "TA00003"],
            strict=True,
        )
        assert res.is_valid
        assert set(res.active_stations) == {"TA00001", "TA00002", "TA00003"}

