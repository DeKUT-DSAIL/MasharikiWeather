"""
Unit tests for Copernicus CDS In-Situ observation extraction and harmonization.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import masharikiweather.extract.apis.cds_insitu as cds_mod
from masharikiweather.extract.apis.base import BaseStationExtractor, SpatialBoundingBox
from masharikiweather.extract.apis.cds_insitu import (
    CDSInSituExtractor,
    DEFAULT_CDS_INSITU_PARAMETERS,
    DEFAULT_INSITU_VARIABLES,
    parse_cds_insitu_dataframe,
)
from masharikiweather.extract.apis.registry import SourceRegistry


def _make_long_cds_dataset(rows: Dict[str, List[Any]]) -> xr.Dataset:
    """Build a synthetic long-format NetCDF-compatible xarray Dataset."""
    n_obs = len(rows["observation_value"])
    data_vars: Dict[str, Any] = {}
    for col, vals in rows.items():
        arr = np.asarray(vals)
        if arr.dtype.kind == "U":
            arr = arr.astype("S")
        data_vars[col] = (("obs",), arr)
    return xr.Dataset(data_vars=data_vars, coords={"obs": np.arange(n_obs)})


def test_cds_insitu_api_trimming_and_registry_registration(tmp_path: Path) -> None:
    """Verify BaseStationExtractor inheritance, SourceRegistry binding, and private method demotion."""
    assert issubclass(CDSInSituExtractor, BaseStationExtractor)
    assert not hasattr(CDSInSituExtractor, "extract_year")
    assert hasattr(CDSInSituExtractor, "_extract_year")
    assert not hasattr(cds_mod, "parse_cds_insitu_dataset")
    assert hasattr(cds_mod, "_parse_cds_insitu_dataset")

    spec = SourceRegistry.get("cds_insitu")
    assert spec.modality == "station"
    assert SourceRegistry.resolve_extractor_class("cds_insitu") is CDSInSituExtractor

    ext = CDSInSituExtractor(output_dir=tmp_path)
    assert ext.output_dir == tmp_path


def test_cds_insitu_clips_temporal_and_spatial_bounds(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify per-year request payload restriction, inclusive temporal clipping, and bbox clipping."""
    bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=34.0, lon_max=38.0)
    ext = CDSInSituExtractor(output_dir=tmp_path, variables=["air_temperature"])

    payload = ext._build_request_payload(
        year=2023,
        bbox=bbox,
        variables=["air_temperature"],
        start_date="2023-03-10",
        end_date="2023-03-12",
    )
    assert payload["year"] == "2023"
    assert payload["month"] == ["03"]
    assert payload["day"] == ["10", "11", "12"]

    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"ST_IN", b"ST_IN", b"ST_IN", b"ST_OUT"],
            "station_name": [b"Nairobi", b"Nairobi", b"Nairobi", b"Kampala"],
            "latitude": [-1.28, -1.28, -1.28, 0.35],
            "longitude": [36.82, 36.82, 36.82, 32.58],
            "height_of_station_above_sea_level": [1680.0, 1680.0, 1680.0, 1190.0],
            "date_time": [
                b"2023-03-09 23:00:00",
                b"2023-03-11 23:00:00",
                b"2023-03-13 00:00:00",
                b"2023-03-11 12:00:00",
            ],
            "observed_variable": [b"air_temperature"] * 4,
            "observation_value": [290.15, 295.15, 298.15, 300.15],
            "units": [b"K"] * 4,
        }
    )

    class _FakeClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            ds_raw.to_netcdf(target)

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _FakeClient())

    # 1. save_parquet=False must clip both temporal and spatial bounds in memory
    df_mem = ext.extract(
        start_date="2023-03-10",
        end_date="2023-03-11",
        bbox=bbox,
        variables=["air_temperature"],
        save_parquet=False,
    )
    assert isinstance(df_mem, pd.DataFrame)
    assert len(df_mem) == 1
    assert df_mem["station_id"].iloc[0] == "ST_IN"
    assert df_mem["time"].iloc[0] == pd.Timestamp("2023-03-11 23:00:00")
    assert df_mem["2m_temperature"].iloc[0] == pytest.approx(22.0)

    # 2. save_parquet=True must clip before writing Parquet
    paths = ext.extract(
        start_date="2023-03-10",
        end_date="2023-03-11",
        bbox=bbox,
        variables=["air_temperature"],
        save_parquet=True,
    )
    assert len(paths) == 1
    df_disk = pd.read_parquet(paths[0])
    assert len(df_disk) == 1
    assert df_disk["station_id"].iloc[0] == "ST_IN"
    assert df_disk["time"].iloc[0] == pd.Timestamp("2023-03-11 23:00:00")


def test_cds_insitu_extractor_separates_metadata_from_obs_parquet(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify metadata and QC columns are separated via MetadataCatalogWriter and excluded from observation Parquet."""
    obs_dir = tmp_path / "obs" / "cds_insitu"
    ext = CDSInSituExtractor(
        output_dir=obs_dir,
        root_dir=tmp_path,
        variables=["air_temperature", "accumulated_precipitation"],
    )

    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"63740", b"63740"],
            "station_name": [b"Nairobi JKIA", b"Nairobi JKIA"],
            "latitude": [-1.32, -1.32],
            "longitude": [36.92, 36.92],
            "height_of_station_above_sea_level": [1624.0, 1624.0],
            "date_time": [b"2023-05-01 06:00:00", b"2023-05-01 06:00:00"],
            "observed_variable": [b"air_temperature", b"accumulated_precipitation"],
            "observation_value": [293.15, 0.012],
            "units": [b"K", b"m"],
            "quality_flag": [b"0", b"0"],
        }
    )

    class _FakeClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            ds_raw.to_netcdf(target)

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _FakeClient())
    paths = ext.extract(start_date="2023-05-01", end_date="2023-05-01")
    assert len(paths) == 1

    obs_parquet = pd.read_parquet(paths[0])
    assert list(obs_parquet.columns) == ["time", "station_id", "2m_temperature", "total_precipitation"]
    for forbidden in ("station_name", "latitude", "longitude", "elevation", "country", "network", "quality_flag"):
        assert forbidden not in obs_parquet.columns

    assert obs_parquet["2m_temperature"].iloc[0] == pytest.approx(20.0)
    assert obs_parquet["total_precipitation"].iloc[0] == pytest.approx(12.0)

    inst_df = pd.read_parquet(obs_dir / "metadata" / "installation.parquet")
    assert inst_df["station_id"].iloc[0] == "63740"
    assert inst_df["station_name"].iloc[0] == "Nairobi JKIA"
    assert inst_df["latitude"].iloc[0] == pytest.approx(-1.32)
    assert inst_df["longitude"].iloc[0] == pytest.approx(36.92)
    assert inst_df["elevation"].iloc[0] == pytest.approx(1624.0)
    assert pd.isna(inst_df["country"].iloc[0])

    param_df = pd.read_parquet(obs_dir / "metadata" / "parameters.parquet")
    param_names = set(param_df["parameter"])
    for forbidden in ("station_name", "latitude", "longitude", "elevation", "country", "network", "quality_flag"):
        assert forbidden not in param_names
    assert {"2m_temperature", "total_precipitation"}.issubset(param_names)
    assert param_df.loc[param_df["parameter"] == "2m_temperature", "units"].iloc[0] == "degC"
    assert param_df.loc[param_df["parameter"] == "total_precipitation", "units"].iloc[0] == "mm"

    stations = ext.get_stations()
    assert list(stations["station_id"]) == ["63740"]
    assert stations.loc[0, "station_name"] == "Nairobi JKIA"
    assert stations.loc[0, "latitude"] == pytest.approx(-1.32)
    assert stations.loc[0, "longitude"] == pytest.approx(36.92)
    assert stations.loc[0, "elevation"] == pytest.approx(1624.0)
    assert pd.isna(stations.loc[0, "country"])


def test_string_quality_flag_and_snow_water_equivalent(tmp_path: Path) -> None:
    """Verify numeric coercion of string/byte quality_flag and full snow_water_equivalent support."""
    assert "snow_water_equivalent" in DEFAULT_INSITU_VARIABLES
    assert any(p["parameter"] == "snow_water_equivalent" for p in DEFAULT_CDS_INSITU_PARAMETERS)
    assert SourceRegistry.resolve_variable("cds_insitu", "snow_water_equivalent").canonical_name == "snow_water_equivalent"

    ext = CDSInSituExtractor(output_dir=tmp_path)
    val_res = ext.validate_variables(["snow_water_equivalent", "swe"], strict=True)
    assert val_res.is_valid

    raw_df = pd.DataFrame(
        {
            "primary_station_id": [b"ST1", b"ST1", b"ST1", b"ST1"],
            "date_time": [
                "2023-01-01 00:00:00",
                "2023-01-01 00:00:00",
                "2023-01-02 00:00:00",
                "2023-01-02 00:00:00",
            ],
            "observed_variable": [
                b"air_temperature",
                b"snow_water_equivalent",
                b"air_temperature",
                b"snow_water_equivalent",
            ],
            "observation_value": [280.15, 14.5, 285.15, 18.0],
            "units": [b"K", b"kg m-2", b"K", b"kg m-2"],
            "quality_flag": [b"1", "0", "2", "3"],
        }
    )

    parsed = parse_cds_insitu_dataframe(raw_df, harmonize=True, filter_quality=True)
    day1 = parsed[parsed["time"] == pd.Timestamp("2023-01-01 00:00:00")].iloc[0]
    day2 = parsed[parsed["time"] == pd.Timestamp("2023-01-02 00:00:00")].iloc[0]

    assert pd.isna(day1["2m_temperature"])
    assert day1["snow_water_equivalent"] == pytest.approx(14.5)
    assert pd.isna(day2["2m_temperature"])
    assert pd.isna(day2["snow_water_equivalent"])


def test_cds_insitu_zip_unpack_retry_and_error_propagation(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify ZIP archive unpacking, retry_with_backoff on transient failures, and parse error propagation."""
    ext = CDSInSituExtractor(output_dir=tmp_path, variables=["air_temperature"], max_retries=2)

    ds_inner = _make_long_cds_dataset(
        {
            "primary_station_id": [b"ST1"],
            "latitude": [-1.2],
            "longitude": [36.8],
            "date_time": [b"2023-04-01 12:00:00"],
            "observed_variable": [b"air_temperature"],
            "observation_value": [294.15],
            "units": [b"K"],
        }
    )

    attempts = {"count": 0}

    class _FlakyZipClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ConnectionError("transient CDS API error")
            nc_src = tmp_path / "source_inner.nc"
            ds_inner.to_netcdf(nc_src)
            with zipfile.ZipFile(target, "w") as zf:
                zf.write(nc_src, arcname="data_0.nc")
            nc_src.unlink()

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _FlakyZipClient())
    with patch("masharikiweather.extract.apis.resilience.time.sleep", return_value=None):
        paths = ext.extract(start_date="2023-04-01", end_date="2023-04-01")

    assert attempts["count"] == 2
    assert len(paths) == 1
    assert paths[0].suffix == ".parquet"
    df = pd.read_parquet(paths[0])
    assert df["2m_temperature"].iloc[0] == pytest.approx(21.0)
    # Staging directory inside output_dir must be cleaned up
    assert not any(p.name.startswith(".tmp_cds_insitu_") for p in tmp_path.iterdir())

    # Corrupt NetCDF must raise instead of returning a raw .nc file
    class _CorruptClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            Path(target).write_bytes(b"not a valid netcdf or zip payload")

    ext_bad = CDSInSituExtractor(output_dir=tmp_path / "bad_run", variables=["air_temperature"], max_retries=0)
    monkeypatch.setattr(ext_bad, "_get_client", lambda **kw: _CorruptClient())
    with pytest.raises(Exception):
        ext_bad.extract(start_date="2023-04-02", end_date="2023-04-02", output_format="parquet")
    assert not list((tmp_path / "bad_run").glob("*.nc"))


def test_cds_insitu_tz_naive_utc_and_physical_deduplication() -> None:
    """Verify non-UTC offset conversion to tz-naive UTC and physical duplicate aggregation."""
    raw_df = pd.DataFrame(
        {
            "primary_station_id": ["ST1", "ST1", "ST1", "ST1"],
            "date_time": [
                "2023-06-01T03:00:00+03:00",
                "2023-06-01T00:00:00Z",
                "2023-06-01T03:00:00+03:00",
                "2023-06-01T00:00:00Z",
            ],
            "observed_variable": [
                "air_temperature",
                "air_temperature",
                "accumulated_precipitation",
                "accumulated_precipitation",
            ],
            "observation_value": [293.15, 295.15, 0.004, 0.006],
            "units": ["K", "K", "m", "m"],
        }
    )

    parsed = parse_cds_insitu_dataframe(raw_df, harmonize=True)
    assert len(parsed) == 1
    assert parsed["time"].dt.tz is None
    assert parsed["time"].iloc[0] == pd.Timestamp("2023-06-01 00:00:00")
    assert parsed["2m_temperature"].iloc[0] == pytest.approx(21.0)
    assert parsed["total_precipitation"].iloc[0] == pytest.approx(10.0)


def test_cds_insitu_unit_conversions_and_unknown_metadata_defaults(tmp_path: Path) -> None:
    """Verify unit conversions without double-converting explicit units and None/NaN metadata defaults."""
    raw_df = pd.DataFrame(
        {
            "primary_station_id": ["ST_A", "ST_A", "ST_A", "ST_B", "ST_B"],
            "date_time": [
                "2023-07-01 00:00:00",
                "2023-07-01 00:00:00",
                "2023-07-01 00:00:00",
                "2023-07-01 00:00:00",
                "2023-07-01 00:00:00",
            ],
            "observed_variable": [
                "air_temperature",
                "accumulated_precipitation",
                "air_pressure",
                "air_temperature",
                "fresh_snow",
            ],
            "observation_value": [298.15, 0.015, 1013.25, 25.0, 0.02],
            "units": ["K", "m", "hPa", "degC", "m"],
        }
    )

    parsed = parse_cds_insitu_dataframe(raw_df, harmonize=True)
    row_a = parsed[parsed["station_id"] == "ST_A"].iloc[0]
    row_b = parsed[parsed["station_id"] == "ST_B"].iloc[0]

    assert row_a["2m_temperature"] == pytest.approx(25.0)
    assert row_a["total_precipitation"] == pytest.approx(15.0)
    assert row_a["surface_pressure"] == pytest.approx(101325.0)
    assert row_b["2m_temperature"] == pytest.approx(25.0)
    assert row_b["snowfall"] == pytest.approx(20.0)

    ext = CDSInSituExtractor(output_dir=tmp_path)
    meta_input = pd.DataFrame(
        [
            {"station_id": "ST_NO_META", "latitude": -1.0, "longitude": 36.0},
        ]
    )
    inst_path, param_path = ext.generate_metadata_catalogs(stations_df=meta_input)
    inst_df = pd.read_parquet(inst_path)
    param_df = pd.read_parquet(param_path)

    assert pd.isna(inst_df["country"].iloc[0])
    assert pd.isna(inst_df["elevation"].iloc[0])
    assert inst_df["network"].iloc[0] == "cds_insitu"
    assert "snow_water_equivalent" in set(param_df["parameter"])
    temp_unit = param_df.loc[param_df["parameter"] == "2m_temperature", "units"].iloc[0]
    precip_unit = param_df.loc[param_df["parameter"] == "total_precipitation", "units"].iloc[0]
    assert temp_unit == "degC"
    assert precip_unit == "mm"


def test_cds_insitu_parameter_hashed_filenames_prevent_collisions(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify distinct bbox, variables, and time_aggregation produce distinct hashed Parquet filenames."""
    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"ST1"],
            "latitude": [-1.2],
            "longitude": [36.8],
            "date_time": [b"2023-08-01 00:00:00"],
            "observed_variable": [b"air_temperature"],
            "observation_value": [295.15],
            "units": [b"K"],
        }
    )

    class _FakeClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            ds_raw.to_netcdf(target)

    ext_daily = CDSInSituExtractor(output_dir=tmp_path, time_aggregation="daily")
    ext_sub = CDSInSituExtractor(output_dir=tmp_path, time_aggregation="sub_daily")
    monkeypatch.setattr(ext_daily, "_get_client", lambda **kw: _FakeClient())
    monkeypatch.setattr(ext_sub, "_get_client", lambda **kw: _FakeClient())

    bbox_a = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)
    bbox_b = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=39.0)

    p_a = ext_daily.extract(start_date="2023-08-01", end_date="2023-08-02", bbox=bbox_a, variables=["air_temperature"])[0]
    p_b = ext_daily.extract(start_date="2023-08-01", end_date="2023-08-02", bbox=bbox_b, variables=["air_temperature"])[0]
    p_sub = ext_sub.extract(start_date="2023-08-01", end_date="2023-08-02", bbox=bbox_a, variables=["air_temperature"])[0]

    assert p_a != p_b
    assert p_a != p_sub
    assert p_a.name.startswith("insitu_surface_daily_2023_")
    assert p_sub.name.startswith("insitu_surface_sub_daily_2023_")
    assert p_a.suffix == ".parquet"


def test_cds_insitu_force_overwrite_and_get_stations(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify force=True refreshes existing cached Parquet and get_stations clips to bbox."""
    state = {"temp_k": 293.15}

    class _UpdatingClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            ds_raw = _make_long_cds_dataset(
                {
                    "primary_station_id": [b"ST_KE", b"ST_UG"],
                    "station_name": [b"Nairobi", b"Kampala"],
                    "latitude": [-1.28, 0.35],
                    "longitude": [36.82, 32.58],
                    "height_of_station_above_sea_level": [1680.0, 1190.0],
                    "date_time": [b"2023-09-01 00:00:00", b"2023-09-01 00:00:00"],
                    "observed_variable": [b"air_temperature", b"air_temperature"],
                    "observation_value": [state["temp_k"], state["temp_k"] + 2.0],
                    "units": [b"K", b"K"],
                }
            )
            ds_raw.to_netcdf(target)

    ext = CDSInSituExtractor(output_dir=tmp_path, variables=["air_temperature"])
    monkeypatch.setattr(ext, "_get_client", lambda **kw: _UpdatingClient())

    p1 = ext.extract(start_date="2023-09-01", end_date="2023-09-01")[0]
    assert pd.read_parquet(p1)["2m_temperature"].iloc[0] == pytest.approx(20.0)

    # Cached hit when force=False returns old values without calling API
    state["temp_k"] = 300.15
    p2 = ext.extract(start_date="2023-09-01", end_date="2023-09-01")[0]
    assert p2 == p1
    assert pd.read_parquet(p2)["2m_temperature"].iloc[0] == pytest.approx(20.0)

    # force=True refreshes cached Parquet atomically
    p3 = ext.extract(start_date="2023-09-01", end_date="2023-09-01", force=True)[0]
    assert p3 == p1
    assert pd.read_parquet(p3)["2m_temperature"].iloc[0] == pytest.approx(27.0)

    kenya_only = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.8, lon_max=41.9)
    stations_ke = ext.get_stations(bbox=kenya_only)
    assert list(stations_ke["station_id"]) == ["ST_KE"]


def test_cds_insitu_mixed_iso8601_and_naive_timestamps() -> None:
    """Verify mixed ISO8601 (+03:00) and naive timestamps parse cleanly to tz-naive UTC on pandas 3.0."""
    raw_df = pd.DataFrame(
        {
            "primary_station_id": ["ST1", "ST1"],
            "date_time": [
                "2023-06-01T03:00:00+03:00",
                "2023-06-01 06:00:00",
            ],
            "observed_variable": ["air_temperature", "air_temperature"],
            "observation_value": [293.15, 298.15],
            "units": ["K", "K"],
        }
    )

    parsed = parse_cds_insitu_dataframe(raw_df, harmonize=True)
    assert len(parsed) == 2
    assert parsed["time"].dt.tz is None
    assert list(parsed["time"]) == [
        pd.Timestamp("2023-06-01 00:00:00"),
        pd.Timestamp("2023-06-01 06:00:00"),
    ]
    assert list(parsed["2m_temperature"]) == pytest.approx([20.0, 25.0])


def test_cds_insitu_duplicate_index_long_unit_conversion() -> None:
    """Verify long-format unit conversion succeeds without IndexError on duplicate DataFrame indices."""
    raw_df = pd.DataFrame(
        {
            "primary_station_id": ["ST1", "ST1", "ST2"],
            "date_time": [
                "2023-06-01 00:00:00",
                "2023-06-01 00:00:00",
                "2023-06-01 00:00:00",
            ],
            "observed_variable": [
                "air_temperature",
                "accumulated_precipitation",
                "air_temperature",
            ],
            "observation_value": [295.15, 0.008, 25.0],
            "units": ["K", "m", "degC"],
        },
        index=[0, 0, 1],
    )

    parsed = parse_cds_insitu_dataframe(raw_df, harmonize=True)
    row_st1 = parsed[parsed["station_id"] == "ST1"].iloc[0]
    row_st2 = parsed[parsed["station_id"] == "ST2"].iloc[0]

    assert row_st1["2m_temperature"] == pytest.approx(22.0)
    assert row_st1["total_precipitation"] == pytest.approx(8.0)
    assert row_st2["2m_temperature"] == pytest.approx(25.0)


def test_cds_insitu_wide_series_attrs_units_prevents_double_conversion() -> None:
    """Verify wide-format Series.attrs['units'] is preserved to avoid double conversion."""
    raw_temp = pd.DataFrame(
        {
            "primary_station_id": ["ST1", "ST2"],
            "date_time": ["2023-07-01 00:00:00", "2023-07-01 00:00:00"],
            "air_temperature": [21.5, 24.0],
        }
    )
    raw_temp.attrs["units"] = "degC"
    assert raw_temp["air_temperature"].attrs.get("units") == "degC"

    parsed_temp = parse_cds_insitu_dataframe(raw_temp, harmonize=True)
    assert parsed_temp.loc[parsed_temp["station_id"] == "ST1", "2m_temperature"].iloc[0] == pytest.approx(21.5)
    assert parsed_temp.loc[parsed_temp["station_id"] == "ST2", "2m_temperature"].iloc[0] == pytest.approx(24.0)

    raw_multi = pd.DataFrame(
        {
            "primary_station_id": ["ST1", "ST2"],
            "date_time": ["2023-07-01 00:00:00", "2023-07-01 00:00:00"],
            "air_temperature": [21.5, 24.0],
            "accumulated_precipitation": [12.5, 0.0],
        }
    )
    raw_multi.attrs["units"] = {"air_temperature": "degC", "accumulated_precipitation": "mm"}

    parsed_multi = parse_cds_insitu_dataframe(raw_multi, harmonize=True)
    row_st1 = parsed_multi[parsed_multi["station_id"] == "ST1"].iloc[0]
    row_st2 = parsed_multi[parsed_multi["station_id"] == "ST2"].iloc[0]
    assert row_st1["2m_temperature"] == pytest.approx(21.5)
    assert row_st1["total_precipitation"] == pytest.approx(12.5)
    assert row_st2["2m_temperature"] == pytest.approx(24.0)
    assert row_st2["total_precipitation"] == pytest.approx(0.0)

    # Explicit unit_map must still override attrs['units']
    overridden, _ = cds_mod._parse_cds_insitu_with_metadata(
        raw_temp,
        harmonize=True,
        unit_map={"air_temperature": "K"},
    )
    assert overridden.loc[overridden["station_id"] == "ST1", "2m_temperature"].iloc[0] == pytest.approx(21.5 - 273.15)


def test_cds_insitu_long_netcdf_observation_value_attrs_units(tmp_path: Path) -> None:
    """Verify long-format NetCDF observation_value.attrs['units'] is respected when units column is absent."""
    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"ST1", b"ST2"],
            "latitude": [-1.28, -0.50],
            "longitude": [36.82, 37.10],
            "date_time": [b"2023-08-01 00:00:00", b"2023-08-01 00:00:00"],
            "observed_variable": [b"air_temperature", b"air_temperature"],
            "observation_value": [23.5, 19.0],
        }
    )
    ds_raw["observation_value"].attrs["units"] = "degC"

    nc_path = tmp_path / "long_degc.nc"
    ds_raw.to_netcdf(nc_path)

    obs_df, meta_df = cds_mod._parse_cds_insitu_dataset(nc_path, harmonize=True)
    row_st1 = obs_df[obs_df["station_id"] == "ST1"].iloc[0]
    row_st2 = obs_df[obs_df["station_id"] == "ST2"].iloc[0]

    assert row_st1["2m_temperature"] == pytest.approx(23.5)
    assert row_st2["2m_temperature"] == pytest.approx(19.0)
    assert set(meta_df["station_id"]) == {"ST1", "ST2"}


def test_cds_insitu_uppercase_metadata_columns_excluded_in_wide_format() -> None:
    """Verify uppercase metadata columns (LATITUDE, STATION_NAME, COUNTRY) are excluded from wide observations."""
    raw_df = pd.DataFrame(
        {
            "station_id": ["ST1"],
            "time": ["2023-09-01 00:00:00"],
            "LATITUDE": [-1.28],
            "LONGITUDE": [36.82],
            "STATION_NAME": ["Nairobi"],
            "COUNTRY": ["KE"],
            "air_temperature": [295.15],
        }
    )

    parsed = parse_cds_insitu_dataframe(raw_df, harmonize=True)
    assert list(parsed.columns) == ["time", "station_id", "2m_temperature"]
    for forbidden in ("LATITUDE", "LONGITUDE", "STATION_NAME", "COUNTRY"):
        assert forbidden not in parsed.columns
    assert parsed["2m_temperature"].iloc[0] == pytest.approx(22.0)


def test_cds_insitu_empty_zip_archive_raises_runtime_error(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify an empty ZIP archive returned by CDS raises RuntimeError."""
    ext = CDSInSituExtractor(output_dir=tmp_path, variables=["air_temperature"], max_retries=0)

    class _EmptyZipClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            with zipfile.ZipFile(target, "w"):
                pass

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _EmptyZipClient())
    with pytest.raises(RuntimeError, match="empty archive"):
        ext.extract(start_date="2023-04-01", end_date="2023-04-01")


def test_cds_insitu_empty_after_temporal_clipping_excludes_out_of_window_stations(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify stations whose rows are all clipped out temporally are excluded from installation.parquet."""
    obs_dir = tmp_path / "obs" / "cds_insitu"
    ext = CDSInSituExtractor(output_dir=obs_dir, root_dir=tmp_path, variables=["air_temperature"])

    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"ST_OUT_OF_WINDOW"],
            "station_name": [b"Out Of Window Station"],
            "latitude": [-1.28],
            "longitude": [36.82],
            "height_of_station_above_sea_level": [1650.0],
            "date_time": [b"2023-03-01 00:00:00"],
            "observed_variable": [b"air_temperature"],
            "observation_value": [294.15],
            "units": [b"K"],
        }
    )

    class _FakeClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            ds_raw.to_netcdf(target)

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _FakeClient())
    paths = ext.extract(start_date="2023-03-10", end_date="2023-03-12")
    assert len(paths) == 1

    obs_df = pd.read_parquet(paths[0])
    assert obs_df.empty
    assert list(obs_df.columns) == ["time", "station_id", "2m_temperature"]

    inst_df = pd.read_parquet(obs_dir / "metadata" / "installation.parquet")
    assert inst_df.empty
    assert ext.get_stations().empty


def test_cds_insitu_years_intersected_with_single_sided_date_bound(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify years combined with a single-sided start_date or end_date intersects the temporal bounds."""
    ext = CDSInSituExtractor(output_dir=tmp_path, variables=["air_temperature"])

    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"ST1", b"ST1"],
            "latitude": [-1.28, -1.28],
            "longitude": [36.82, 36.82],
            "date_time": [b"2023-02-01 00:00:00", b"2023-08-01 00:00:00"],
            "observed_variable": [b"air_temperature", b"air_temperature"],
            "observation_value": [293.15, 298.15],
            "units": [b"K", b"K"],
        }
    )

    class _FakeClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            ds_raw.to_netcdf(target)

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _FakeClient())

    df_from_start = ext.extract(years=[2023], start_date="2023-06-01", save_parquet=False)
    assert len(df_from_start) == 1
    assert df_from_start["time"].iloc[0] == pd.Timestamp("2023-08-01 00:00:00")

    df_to_end = ext.extract(years=[2023], end_date="2023-03-01", save_parquet=False)
    assert len(df_to_end) == 1
    assert df_to_end["time"].iloc[0] == pd.Timestamp("2023-02-01 00:00:00")


def test_cds_insitu_to_dataset_excludes_metadata_from_params(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """
    Verify MW-10 round-trip: CDS In-Situ Parquet tables containing station
    metadata and QC columns do not leak latitude/longitude/elevation/station_name
    or quality_flag columns into MasharikiWeatherDataset.observations parameters,
    while populating station coordinates in stations_table.
    """
    from masharikiweather.dataset import MasharikiWeatherDataset

    obs_dir = tmp_path / "obs" / "cds_insitu"
    obs_dir.mkdir(parents=True, exist_ok=True)

    # Write a Parquet containing both physical measurements and metadata/QC columns
    cds_obs = pd.DataFrame(
        {
            "time": pd.to_datetime(["2023-03-10 00:00:00", "2023-03-10 01:00:00"]),
            "station_id": ["CDS_001", "CDS_001"],
            "station_name": ["Nairobi Dagoretti", "Nairobi Dagoretti"],
            "latitude": [-1.30, -1.30],
            "longitude": [36.75, 36.75],
            "elevation": [1798.0, 1798.0],
            "quality_flag": [0, 0],
            "report_id": ["R1", "R2"],
            "2m_temperature": [21.5, 22.0],
            "relative_humidity": [70.0, 68.0],
        }
    )
    cds_obs.to_parquet(obs_dir / "2023.parquet", index=False)

    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
    ds = MasharikiWeatherDataset(
        root_dir=tmp_path,
        source_obs=["cds_insitu"],
        years=[2023],
        use_hf=False,
    )

    assert not ds.observations.empty
    observed_params = set(ds.observations.columns.get_level_values(1).unique())
    forbidden_meta = {
        "station_name",
        "latitude",
        "longitude",
        "elevation",
        "quality_flag",
        "report_id",
        "lat",
        "lon",
    }
    assert observed_params.isdisjoint(forbidden_meta), f"Leaked metadata into params: {observed_params & forbidden_meta}"
    assert "2m_temperature" in observed_params
    assert "relative_humidity" in observed_params
    assert "CDS_001" in ds.stations_table.index
    assert ds.stations_table.loc["CDS_001", "latitude"] == pytest.approx(-1.30)
    assert ds.stations_table.loc["CDS_001", "longitude"] == pytest.approx(36.75)
    assert ds.stations_table.loc["CDS_001", "elevation"] == pytest.approx(1798.0)
    ds.close()


def test_cds_insitu_real_zip_netcdf_end_to_end_into_dataset(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """
    Verify full real-format E2E round-trip: ZIP-wrapped NetCDF4 -> CDSInSituExtractor ->
    canonical Parquet + metadata catalogs -> MasharikiWeatherDataset (`MW-56`).
    """
    from masharikiweather.dataset import MasharikiWeatherDataset

    obs_dir = tmp_path / "obs" / "cds_insitu"
    ext = CDSInSituExtractor(
        output_dir=obs_dir,
        root_dir=tmp_path,
        variables=["air_temperature", "accumulated_precipitation"],
    )

    ds_raw = _make_long_cds_dataset(
        {
            "primary_station_id": [b"63740", b"63740", b"63740", b"63740"],
            "station_name": [b"Nairobi JKIA"] * 4,
            "latitude": [-1.32] * 4,
            "longitude": [36.92] * 4,
            "height_of_station_above_sea_level": [1624.0] * 4,
            "date_time": [
                b"2023-06-10 00:00:00",
                b"2023-06-10 00:00:00",
                b"2023-06-10 06:00:00",
                b"2023-06-10 06:00:00",
            ],
            "observed_variable": [
                b"air_temperature",
                b"accumulated_precipitation",
                b"air_temperature",
                b"accumulated_precipitation",
            ],
            "observation_value": [294.15, 0.004, 299.15, 0.011],
            "units": [b"K", b"m", b"K", b"m"],
            "quality_flag": [b"0", b"0", b"0", b"0"],
        }
    )

    class _RealZipNetCDFClient:
        def retrieve(self, dataset: str, req: Dict[str, Any], target: str) -> None:
            nc_tmp = tmp_path / "staged_cds_real.nc"
            ds_raw.to_netcdf(nc_tmp)
            with zipfile.ZipFile(target, "w") as zf:
                zf.write(nc_tmp, arcname="insitu_2023_06.nc")
            nc_tmp.unlink()

    monkeypatch.setattr(ext, "_get_client", lambda **kw: _RealZipNetCDFClient())
    written = ext.extract(start_date="2023-06-10", end_date="2023-06-10")
    assert len(written) == 1
    assert written[0].is_file()

    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)
    with MasharikiWeatherDataset(
        root_dir=tmp_path,
        source_obs=["cds_insitu"],
        years=[2023],
        use_hf=False,
    ) as ds:
        assert "63740" in ds.stations_table.index
        assert ds.stations_table.loc["63740", "latitude"] == pytest.approx(-1.32)
        assert ds.stations_table.loc["63740", "longitude"] == pytest.approx(36.92)
        assert ds.stations_table.loc["63740", "elevation"] == pytest.approx(1624.0)
        assert ds.observations.loc[pd.Timestamp("2023-06-10 00:00:00"), ("63740", "2m_temperature")] == pytest.approx(21.0)
        assert ds.observations.loc[pd.Timestamp("2023-06-10 06:00:00"), ("63740", "2m_temperature")] == pytest.approx(26.0)
        assert ds.observations.loc[pd.Timestamp("2023-06-10 06:00:00"), ("63740", "total_precipitation")] == pytest.approx(11.0)
        observed_params = set(ds.observations.columns.get_level_values(1).unique())
        assert {"2m_temperature", "total_precipitation"}.issubset(observed_params)
        forbidden_meta = {
            "station_name",
            "latitude",
            "longitude",
            "elevation",
            "quality_flag",
            "country",
            "network",
        }
        assert observed_params.isdisjoint(forbidden_meta)
        non_null_params = {
            param
            for (_, param) in ds.observations.columns
            if ds.observations[("63740", param)].notna().any()
        }
        assert non_null_params == {"2m_temperature", "total_precipitation"}

