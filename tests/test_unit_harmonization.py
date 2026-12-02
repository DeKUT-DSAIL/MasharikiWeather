"""
Unit tests for cross-strand physical unit harmonization, temporal conservation,
and physical bounds / sentinel validation gates (MW-02, MW-32).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.units import (
    CANONICAL_UNITS,
    PHYSICAL_BOUNDS,
    VariableSpec,
    canonicalize_variable_name,
    check_physical_bounds,
    check_sentinel_values,
    convert_dataframe_units,
    convert_dataset_units,
    convert_series_units,
    get_aggregation_method,
    get_unit_conversion,
    mask_sentinel_values,
    normalize_unit_string,
    resolve_variable_spec,
)


def test_cross_strand_canonical_units_and_resampling_conservation() -> None:
    """
    End-to-end verification of MW-02 cross-strand physical unit harmonization:
    - K -> degC (ERA5 / CDS In-Situ temperature & dewpoint)
    - m -> mm (ERA5 / CDS In-Situ total precipitation)
    - hPa / kPa -> Pa (TAHMO / NASA POWER surface pressure)
    - IMERG half-hourly mm/hr -> mm/30min (* 0.5) conservation on hourly sum
    - TAHMO W m-2 mean flux vs integrated J m**-2 accumulation conservation
    - xarray Dataset .attrs['units'] updates without mutating input
    - Physical bounds & sentinel violation detection
    """
    # 1. ERA5 / CDS In-Situ Kelvin -> degC
    temp_k = pd.Series([273.15, 298.15, 303.15], name="2m_temperature")
    temp_c = convert_series_units(temp_k, "2m_temperature", source_unit="K")
    np.testing.assert_allclose(temp_c.to_numpy(), [0.0, 25.0, 30.0], atol=1e-9)
    assert temp_c.attrs["units"] == "degC"

    dew_k = pd.Series([280.15, 290.15], name="2m_dewpoint_temperature")
    dew_c = convert_series_units(dew_k, "2m_dewpoint_temperature", source_unit="kelvin")
    np.testing.assert_allclose(dew_c.to_numpy(), [7.0, 17.0], atol=1e-9)
    assert dew_c.attrs["units"] == "degC"

    # 2. ERA5 / CDS In-Situ m -> mm
    precip_m = pd.Series([0.0, 0.0025, 0.015], name="total_precipitation")
    precip_mm = convert_series_units(precip_m, "total_precipitation", source_unit="meters")
    np.testing.assert_allclose(precip_mm.to_numpy(), [0.0, 2.5, 15.0], atol=1e-9)
    assert precip_mm.attrs["units"] == "mm"

    # 3. TAHMO hPa -> Pa and NASA POWER kPa -> Pa
    pres_hpa = pd.Series([830.0, 1013.25], name="surface_pressure")
    pres_pa = convert_series_units(pres_hpa, "surface_pressure", source_unit="hPa")
    np.testing.assert_allclose(pres_pa.to_numpy(), [83000.0, 101325.0], atol=1e-6)
    assert pres_pa.attrs["units"] == "Pa"

    pres_kpa = pd.Series([83.0, 101.325], name="surface_pressure")
    pres_pa_from_kpa = convert_series_units(pres_kpa, "surface_pressure", source_unit="kPa")
    np.testing.assert_allclose(pres_pa_from_kpa.to_numpy(), [83000.0, 101325.0], atol=1e-6)

    # 4. IMERG half-hourly mm/hr -> mm/30min (* 0.5) conservation on hourly sum
    times_30m = pd.date_range("2024-04-01 00:00", periods=4, freq="30min")
    imerg_rate = pd.Series([4.0, 6.0, 10.0, 2.0], index=times_30m, name="total_precipitation")
    imerg_mm_30m = convert_series_units(
        imerg_rate,
        "total_precipitation",
        source_unit="mm/hr",
        step_seconds=1800.0,
    )
    np.testing.assert_allclose(imerg_mm_30m.to_numpy(), [2.0, 3.0, 5.0, 1.0], atol=1e-9)
    assert get_aggregation_method("total_precipitation") == "sum"
    assert get_aggregation_method("precipitation_rate") == "mean"

    # Hourly sum of 30-min mm accumulations must equal hourly mean rate (mm/hr * 1 hr)
    hourly_sum_mm = imerg_mm_30m.resample("1h").agg(get_aggregation_method("total_precipitation"))
    hourly_mean_rate = imerg_rate.resample("1h").agg(get_aggregation_method("precipitation_rate"))
    np.testing.assert_allclose(hourly_sum_mm.to_numpy(), [5.0, 6.0], atol=1e-9)
    np.testing.assert_allclose(hourly_sum_mm.to_numpy(), hourly_mean_rate.to_numpy(), atol=1e-9)

    # 5. TAHMO 5-min W m-2 mean flux vs integrated J m**-2 accumulation conservation
    times_5m = pd.date_range("2024-04-01 09:00", periods=12, freq="5min")
    tahmo_flux = pd.Series(
        np.full(12, 500.0),
        index=times_5m,
        name="surface_downwelling_shortwave_flux",
    )
    # Keeping as intensive flux in W m**-2 with mean aggregation
    flux_kept = convert_series_units(
        tahmo_flux,
        "surface_downwelling_shortwave_flux",
        source_unit="W m-2",
    )
    assert flux_kept.attrs["units"] == "W m**-2"
    assert get_aggregation_method("surface_downwelling_shortwave_flux") == "mean"
    hourly_mean_flux = flux_kept.resample("1h").agg(
        get_aggregation_method("surface_downwelling_shortwave_flux")
    )
    np.testing.assert_allclose(hourly_mean_flux.to_numpy(), [500.0], atol=1e-9)

    # Integrating 5-min W m-2 to 5-min J m**-2 (* 300s) and summing over 1 hour -> 500 * 3600 J m**-2
    energy_5m = convert_series_units(
        tahmo_flux,
        "surface_solar_radiation_downwards",
        source_unit="W m-2",
        step_seconds=300.0,
    )
    assert energy_5m.attrs["units"] == "J m**-2"
    assert get_aggregation_method("surface_solar_radiation_downwards") == "sum"
    np.testing.assert_allclose(energy_5m.to_numpy(), np.full(12, 150000.0), atol=1e-9)
    hourly_energy_sum = energy_5m.resample("1h").agg(
        get_aggregation_method("surface_solar_radiation_downwards")
    )
    np.testing.assert_allclose(hourly_energy_sum.to_numpy(), [500.0 * 3600.0], atol=1e-6)

    # 6. xarray Dataset conversion & .attrs["units"] update
    ds = xr.Dataset(
        {
            "2m_temperature": (
                ("time", "lat", "lon"),
                np.array([[[298.15, 300.15]]]),
                {"units": "K", "long_name": "2 metre temperature"},
            ),
            "total_precipitation": (
                ("time", "lat", "lon"),
                np.array([[[0.005, 0.010]]]),
                {"units": "m", "long_name": "Total precipitation"},
            ),
            "surface_pressure": (
                ("time", "lat", "lon"),
                np.array([[[850.0, 1013.25]]]),
                {"units": "hPa", "long_name": "Surface pressure"},
            ),
            "surface_solar_radiation_downwards": (
                ("time", "lat", "lon"),
                np.array([[[400.0, 600.0]]]),
                {"units": "W m-2", "long_name": "Downward shortwave"},
            ),
        },
        coords={
            "time": pd.date_range("2024-04-01", periods=1, freq="1h"),
            "lat": [0.0],
            "lon": [36.0, 36.25],
        },
    )
    ds_conv = convert_dataset_units(ds, step_seconds=3600.0)

    # Original dataset must remain untouched
    assert ds["2m_temperature"].attrs["units"] == "K"
    assert float(ds["2m_temperature"].values[0, 0, 0]) == pytest.approx(298.15)

    # Converted dataset has canonical values, updated units, and preserved metadata
    np.testing.assert_allclose(ds_conv["2m_temperature"].values, [[[25.0, 27.0]]], atol=1e-9)
    assert ds_conv["2m_temperature"].attrs["units"] == "degC"
    assert ds_conv["2m_temperature"].attrs["long_name"] == "2 metre temperature"

    np.testing.assert_allclose(ds_conv["total_precipitation"].values, [[[5.0, 10.0]]], atol=1e-9)
    assert ds_conv["total_precipitation"].attrs["units"] == "mm"

    np.testing.assert_allclose(ds_conv["surface_pressure"].values, [[[85000.0, 101325.0]]], atol=1e-6)
    assert ds_conv["surface_pressure"].attrs["units"] == "Pa"

    np.testing.assert_allclose(
        ds_conv["surface_solar_radiation_downwards"].values,
        [[[400.0 * 3600.0, 600.0 * 3600.0]]],
        atol=1e-6,
    )
    assert ds_conv["surface_solar_radiation_downwards"].attrs["units"] == "J m**-2"

    # 7. Physical bounds & sentinel gate checks
    assert check_physical_bounds(ds_conv["2m_temperature"], "2m_temperature") == (True, 0)
    assert check_physical_bounds(ds["2m_temperature"], "2m_temperature") == (False, 2)  # Unconverted K
    assert check_physical_bounds(ds_conv["surface_pressure"], "surface_pressure") == (True, 0)
    assert check_physical_bounds(ds["surface_pressure"], "surface_pressure") == (False, 2)  # Unconverted hPa
    assert check_physical_bounds([0.0, 12.0, -9999.9, np.nan], "total_precipitation") == (False, 1)


def test_canonical_units_registry_completeness_and_physical_bounds() -> None:
    """Verify all required canonical variables, units, aggregations, and bounds."""
    expected = {
        "2m_temperature": ("degC", "mean", -60.0, 65.0),
        "2m_dewpoint_temperature": ("degC", "mean", -80.0, 45.0),
        "total_precipitation": ("mm", "sum", 0.0, 2000.0),
        "precipitation_rate": ("mm h-1", "mean", 0.0, 500.0),
        "surface_pressure": ("Pa", "mean", 40000.0, 110000.0),
        "mean_sea_level_pressure": ("Pa", "mean", 85000.0, 110000.0),
        "surface_solar_radiation_downwards": ("J m**-2", "sum", 0.0, 5e7),
        "surface_downwelling_shortwave_flux": ("W m**-2", "mean", 0.0, 1500.0),
        "relative_humidity": ("%", "mean", 0.0, 105.0),
        "10m_u_component_of_wind": ("m s**-1", "mean", -150.0, 150.0),
        "10m_v_component_of_wind": ("m s**-1", "mean", -150.0, 150.0),
        "wind_speed": ("m s**-1", "mean", 0.0, 150.0),
        "wind_direction": ("degrees", "mean", 0.0, 360.0),
        "2m_temperature_max": ("degC", "max", -60.0, 65.0),
        "2m_temperature_min": ("degC", "min", -70.0, 60.0),
        "soil_moisture": ("m**3 m**-3", "mean", 0.0, 1.0),
        "soil_temperature": ("degC", "mean", -50.0, 80.0),
        "snow_depth": ("m", "mean", 0.0, 25.0),
        "snow_water_equivalent": ("kg m**-2", "mean", 0.0, 5000.0),
        "evaporation": ("mm", "sum", -500.0, 500.0),
        "uv_index": ("1", "mean", 0.0, 25.0),
        "atmospheric_pressure": ("Pa", "mean", 40000.0, 110000.0),
        "elevation": ("m", "static", -500.0, 9000.0),
    }

    for var_name, (unit, agg, pmin, pmax) in expected.items():
        assert var_name in CANONICAL_UNITS, f"Missing canonical spec for {var_name}"
        spec = CANONICAL_UNITS[var_name]
        assert isinstance(spec, VariableSpec)
        assert spec.canonical_name == var_name
        assert spec.canonical_unit == unit
        assert spec.aggregation == agg
        assert spec.physical_min == pmin
        assert spec.physical_max == pmax
        assert PHYSICAL_BOUNDS[var_name] == (pmin, pmax)


def test_relative_humidity_fraction_and_percent_conversion() -> None:
    """Verify [0, 1] fraction -> % (* 100.0) and identity for %."""
    rh_frac = pd.Series([0.0, 0.55, 1.0], name="relative_humidity")
    for src in ("1", "fraction", "dimensionless", "ratio"):
        converted = convert_series_units(rh_frac, "relative_humidity", source_unit=src)
        np.testing.assert_allclose(converted.to_numpy(), [0.0, 55.0, 100.0], atol=1e-9)
        assert converted.attrs["units"] == "%"

    rh_pct = pd.Series([20.0, 80.0], name="relative_humidity")
    same = convert_series_units(rh_pct, "relative_humidity", source_unit="%")
    np.testing.assert_allclose(same.to_numpy(), [20.0, 80.0], atol=1e-9)
    assert same.attrs["units"] == "%"


def test_alias_and_sensor_suffix_resolution_and_aggregation() -> None:
    """Verify alias resolution, sensor-qualified names, and uv_index safety (MW-32)."""
    assert canonicalize_variable_name("t2m") == "2m_temperature"
    assert canonicalize_variable_name("air_temperature") == "2m_temperature"
    assert canonicalize_variable_name("tp") == "total_precipitation"
    assert canonicalize_variable_name("precipitationCal") == "total_precipitation"
    assert canonicalize_variable_name("ap") == "surface_pressure"
    assert canonicalize_variable_name("wind_from_direction") == "wind_direction"
    assert canonicalize_variable_name("sm") == "soil_moisture"
    assert canonicalize_variable_name("volumetric_soil_moisture") == "soil_moisture"
    assert canonicalize_variable_name("uv_index") == "uv_index"

    # Sensor-qualified TAHMO names resolve without breaking uv_index
    assert canonicalize_variable_name("surface_pressure_S001402") == "surface_pressure"
    assert canonicalize_variable_name("rh_S001402") == "relative_humidity"
    assert canonicalize_variable_name("total_precipitation_123") == "total_precipitation"

    assert get_aggregation_method("tp") == "sum"
    assert get_aggregation_method("ssrd") == "sum"
    assert get_aggregation_method("sr") == "mean"
    assert get_aggregation_method("surface_pressure_S001402") == "mean"
    assert get_aggregation_method("tmax") == "max"
    assert get_aggregation_method("tmin") == "min"
    assert get_aggregation_method("dem") == "static"
    assert get_aggregation_method("completely_unknown_var") == "mean"
    assert resolve_variable_spec("completely_unknown_var") is None


def test_dataframe_conversion_flat_multiindex_and_inplace() -> None:
    """Verify convert_dataframe_units on flat and 2-level MultiIndex DataFrames."""
    times = pd.date_range("2024-01-01", periods=3, freq="1h")
    flat_df = pd.DataFrame(
        {
            "station_id": ["TA00001", "TA00001", "TA00001"],
            "2m_temperature": [293, 298, 303],  # integer dtype tests pandas 3.0 safety
            "surface_pressure": [840.0, 845.0, 850.0],
            "total_precipitation": [0.0, 0.001, 0.002],
            "custom_tag": ["a", "b", "c"],
        },
        index=times,
    )
    unit_map = {
        "2m_temperature": "K",
        "surface_pressure": "mbar",
        "total_precipitation": "m",
    }

    converted = convert_dataframe_units(flat_df, unit_map=unit_map, inplace=False)
    # Original unchanged
    assert flat_df["2m_temperature"].iloc[0] == 293
    assert flat_df["surface_pressure"].iloc[0] == 840.0

    np.testing.assert_allclose(converted["2m_temperature"].to_numpy(), [19.85, 24.85, 29.85], atol=1e-6)
    np.testing.assert_allclose(converted["surface_pressure"].to_numpy(), [84000.0, 84500.0, 85000.0], atol=1e-6)
    np.testing.assert_allclose(converted["total_precipitation"].to_numpy(), [0.0, 1.0, 2.0], atol=1e-9)
    assert list(converted["station_id"]) == ["TA00001", "TA00001", "TA00001"]
    assert list(converted["custom_tag"]) == ["a", "b", "c"]

    # MultiIndex (station_id, parameter) with inplace=True
    cols = pd.MultiIndex.from_tuples(
        [
            ("TA00001", "2m_temperature"),
            ("TA00001", "surface_pressure_S001"),
            ("TA00002", "relative_humidity"),
        ],
        names=["station_id", "parameter"],
    )
    mi_df = pd.DataFrame(
        [[300.15, 850.0, 0.65], [301.15, 851.0, 0.70]],
        index=times[:2],
        columns=cols,
    )
    res = convert_dataframe_units(
        mi_df,
        unit_map={
            "2m_temperature": "K",
            "surface_pressure": "hPa",
            "relative_humidity": "fraction",
        },
        inplace=True,
    )
    assert res is mi_df
    np.testing.assert_allclose(mi_df[("TA00001", "2m_temperature")].to_numpy(), [27.0, 28.0], atol=1e-9)
    np.testing.assert_allclose(
        mi_df[("TA00001", "surface_pressure_S001")].to_numpy(),
        [85000.0, 85100.0],
        atol=1e-6,
    )
    np.testing.assert_allclose(mi_df[("TA00002", "relative_humidity")].to_numpy(), [65.0, 70.0], atol=1e-9)


def test_dataset_conversion_with_aliases_and_unit_map_override() -> None:
    """Verify convert_dataset_units handles short aliases, integer arrays, and unit_map overrides."""
    ds = xr.Dataset(
        {
            "t2m": (("time",), np.array([290, 300], dtype=np.int32), {"units": "K"}),
            "tp": (("time",), np.array([2.0, 4.0], dtype=np.float32), {"units": "mm/h"}),
            "rh": (("time",), np.array([0.4, 0.8], dtype=np.float64), {}),
            "unknown_aux": (("time",), np.array([1.0, 2.0]), {"units": "foo"}),
        },
        coords={"time": pd.date_range("2024-06-01", periods=2, freq="30min")},
    )
    converted = convert_dataset_units(
        ds,
        unit_map={"rh": "1"},
        step_seconds=1800.0,
    )
    np.testing.assert_allclose(converted["t2m"].values, [16.85, 26.85], atol=1e-5)
    assert converted["t2m"].attrs["units"] == "degC"

    np.testing.assert_allclose(converted["tp"].values, [1.0, 2.0], atol=1e-6)
    assert converted["tp"].attrs["units"] == "mm"

    np.testing.assert_allclose(converted["rh"].values, [40.0, 80.0], atol=1e-9)
    assert converted["rh"].attrs["units"] == "%"

    # Unregistered variable stays untouched
    np.testing.assert_allclose(converted["unknown_aux"].values, [1.0, 2.0])
    assert converted["unknown_aux"].attrs["units"] == "foo"


def test_rate_to_accumulation_requires_positive_step_seconds_and_rejects_incompatible() -> None:
    """Verify strict validation on step_seconds and physically incompatible conversions."""
    s = pd.Series([5.0, 10.0])

    with pytest.raises(ValueError, match="step_seconds"):
        convert_series_units(s, "total_precipitation", source_unit="mm/hr")

    with pytest.raises(ValueError, match="step_seconds"):
        convert_series_units(s, "total_precipitation", source_unit="mm h-1", step_seconds=0.0)

    with pytest.raises(ValueError, match="step_seconds"):
        convert_series_units(s, "surface_solar_radiation_downwards", source_unit="W m-2", step_seconds=-60.0)

    with pytest.raises(ValueError, match="Unsupported unit conversion"):
        get_unit_conversion("K", "Pa")


def test_sentinel_detection_masking_and_physical_bounds_edge_cases() -> None:
    """Verify sentinel detection/masking (-9999.9, -9999, -999.9) and NaN/inf handling."""
    arr = np.array([10.0, -9999.9, -9999.0, -999.9, np.nan, 25.0], dtype=np.float32)

    passed_sent, sent_count = check_sentinel_values(arr)
    assert passed_sent is False
    assert sent_count == 3

    passed_bounds, viol_count = check_physical_bounds(arr, "2m_temperature")
    assert passed_bounds is False
    assert viol_count == 3

    # Sentinels are also flagged for wide-bound variables like surface_sensible_heat_flux
    assert check_physical_bounds([-9999.9, 1000.0], "surface_sensible_heat_flux") == (False, 1)

    # Masking sentinels across ndarray, Series, and DataArray
    masked_arr = mask_sentinel_values(arr)
    assert int(np.isnan(masked_arr).sum()) == 4
    assert check_physical_bounds(masked_arr, "2m_temperature") == (True, 0)

    series = pd.Series([12.0, -9999.9, 18.0], name="2m_temperature")
    series.attrs["units"] = "degC"
    masked_series = mask_sentinel_values(series)
    assert isinstance(masked_series, pd.Series)
    assert masked_series.attrs["units"] == "degC"
    assert np.isnan(masked_series.iloc[1])
    assert check_physical_bounds(masked_series, "2m_temperature") == (True, 0)

    da = xr.DataArray(
        np.array([0.0, -9999.9, 5.2], dtype=np.float32),
        dims=("time",),
        attrs={"units": "mm", "source": "imerg"},
    )
    masked_da = mask_sentinel_values(da)
    assert isinstance(masked_da, xr.DataArray)
    assert masked_da.attrs == {"units": "mm", "source": "imerg"}
    assert np.isnan(masked_da.values[1])
    assert check_physical_bounds(masked_da, "total_precipitation") == (True, 0)

    # All-NaN and empty arrays pass cleanly; infinities fail by default
    assert check_physical_bounds([np.nan, np.nan], "2m_temperature") == (True, 0)
    assert check_physical_bounds([], "2m_temperature") == (True, 0)
    assert check_physical_bounds([20.0, np.inf, -np.inf], "2m_temperature") == (False, 2)


def test_additional_physical_conversions_and_unit_normalization() -> None:
    """Verify wind, angle, specific humidity, radiation inverse, and unit string normalization."""
    assert normalize_unit_string("  W m-2 ") == "W m**-2"
    assert normalize_unit_string("mm/hr") == "mm h-1"
    assert normalize_unit_string("mbar") == "hPa"
    assert normalize_unit_string("degrees_celsius") == "degC"
    assert normalize_unit_string("kelvin") == "K"

    # J m**-2 -> W m**-2 inverse integration
    ssrd = pd.Series([360000.0, 1800000.0])
    flux = convert_series_units(
        ssrd,
        "surface_downwelling_shortwave_flux",
        source_unit="J m**-2",
        step_seconds=3600.0,
    )
    np.testing.assert_allclose(flux.to_numpy(), [100.0, 500.0], atol=1e-9)
    assert flux.attrs["units"] == "W m**-2"

    # km/h -> m s**-1
    ws_kph = pd.Series([36.0, 72.0])
    ws_ms = convert_series_units(ws_kph, "wind_speed", source_unit="km/h")
    np.testing.assert_allclose(ws_ms.to_numpy(), [10.0, 20.0], atol=1e-9)

    # rad -> degrees
    wd_rad = pd.Series([0.0, math.pi / 2.0, math.pi])
    wd_deg = convert_series_units(wd_rad, "wind_direction", source_unit="rad")
    np.testing.assert_allclose(wd_deg.to_numpy(), [0.0, 90.0, 180.0], atol=1e-9)

    # g/kg -> kg kg**-1
    q_gkg = pd.Series([10.0, 15.0])
    q_kgkg = convert_series_units(q_gkg, "specific_humidity", source_unit="g/kg")
    np.testing.assert_allclose(q_kgkg.to_numpy(), [0.01, 0.015], atol=1e-9)

    # degF -> degC
    tf = pd.Series([32.0, 68.0, 212.0])
    tc = convert_series_units(tf, "2m_temperature", source_unit="degF")
    np.testing.assert_allclose(tc.to_numpy(), [0.0, 20.0, 100.0], atol=1e-9)

    # Sensor-qualified suffix stripping including underscore-separated sensor_N without corrupting uv_index
    assert canonicalize_variable_name("te_sensor_1") == "2m_temperature"
    assert canonicalize_variable_name("te_SENSOR_1") == "2m_temperature"
    assert canonicalize_variable_name("te_sensor1") == "2m_temperature"
    assert canonicalize_variable_name("surface_pressure_S001402") == "surface_pressure"
    assert canonicalize_variable_name("uv_index") == "uv_index"
