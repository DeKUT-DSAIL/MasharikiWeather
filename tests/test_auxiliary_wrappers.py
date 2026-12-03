"""
QA test suite for auxiliary point-API reanalysis and satellite wrappers.

Covers shared error/retry resilience, HTTP handling, and plugin registration across all 8 canonical point wrappers:
- Reanalysis: CAMS, MERRA2, OpenMeteo
- Satellite: NASAPower, PVGIS, SARAH3, LANDSAF, TROPOMI

All network and Earthdata interactions are deterministically mocked offline.
"""

from __future__ import annotations

import ast
import inspect
import json
import sys
import types
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    BasePointAPIWrapper,
    normalize_locations,
    parse_date_bounds,
    parse_utc_naive,
    synthetic_fallback_allowed,
)
from masharikiweather.extract.apis.reanalysis import (
    CAMS,
    MERRA2,
    OpenMeteo,
)
from masharikiweather.extract.apis.reanalysis import cams as cams_mod
from masharikiweather.extract.apis.reanalysis import common as reanalysis_common
from masharikiweather.extract.apis.reanalysis import merra2 as merra2_mod
from masharikiweather.extract.apis.reanalysis import open_meteo as open_meteo_mod
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.resilience import atomic_write_parquet, http_get_bytes
from masharikiweather.extract.apis.satellite import (
    LANDSAF,
    PVGIS,
    SARAH3,
    TROPOMI,
    NASAPower,
    SatelliteExtractor,
)
from masharikiweather.extract.apis.satellite import common as satellite_common
from masharikiweather.extract.apis.satellite import landsaf as landsaf_mod
from masharikiweather.extract.apis.satellite import nasa_power as nasa_power_mod
from masharikiweather.extract.apis.satellite import pvgis as pvgis_mod
from masharikiweather.extract.apis.satellite import sarah3 as sarah3_mod
from masharikiweather.extract.apis.satellite import tropomi as tropomi_mod

CANONICAL_POINT_WRAPPERS: Tuple[Tuple[str, Type[BasePointAPIWrapper]], ...] = (
    ("cams", CAMS),
    ("merra2", MERRA2),
    ("open_meteo", OpenMeteo),
    ("nasa_power", NASAPower),
    ("pvgis", PVGIS),
    ("sarah3", SARAH3),
    ("landsaf", LANDSAF),
    ("tropomi", TROPOMI),
)


def _encode_json(payload: Dict[str, Any]) -> bytes:
    """Serialize a mock HTTP response dictionary into UTF-8 JSON bytes."""
    return json.dumps(payload).encode("utf-8")


def _make_cams_mock(
    recorded_calls: Optional[List[Tuple[str, Optional[Dict[str, Any]]]]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for CAMS Open-Meteo Air Quality HTTP requests."""

    def _mock_get(
        url: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> bytes:
        if recorded_calls is not None:
            recorded_calls.append((url, dict(params) if params else None))
        hourly_csv = (params or {}).get("hourly", "pm2_5")
        hourly_vars = [v.strip() for v in str(hourly_csv).split(",") if v.strip()]
        hourly: Dict[str, Any] = {
            "time": ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00+00:00"],
        }
        for idx, var in enumerate(hourly_vars):
            hourly[var] = [10.0 + idx, 12.5 + idx]
        return _encode_json({"hourly": hourly})

    return _mock_get


def _make_open_meteo_mock(
    recorded_calls: Optional[List[Tuple[str, Optional[Dict[str, Any]]]]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for Open-Meteo archive and forecast HTTP requests."""

    def _mock_get(
        url: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> bytes:
        if recorded_calls is not None:
            recorded_calls.append((url, dict(params) if params else None))
        p = params or {}
        hourly_csv = str(p.get("hourly", "temperature_2m"))
        hourly_vars = [v.strip() for v in hourly_csv.split(",") if v.strip()]
        start_s = str(p.get("start_date", "2024-01-01"))
        end_s = str(p.get("end_date", start_s))
        times = [f"{start_s}T00:00:00Z", f"{end_s}T12:00:00+00:00"]
        if start_s == end_s:
            times = [f"{start_s}T00:00:00Z", f"{start_s}T01:00:00+00:00"]
        hourly: Dict[str, Any] = {"time": times}
        base_offset = 100.0 if "archive-api" in url else 200.0
        for idx, var in enumerate(hourly_vars):
            hourly[var] = [base_offset + idx + 0.5, base_offset + idx + 1.5]
        return _encode_json({"hourly": hourly})

    return _mock_get


def _make_merra2_http_mock(
    recorded_calls: Optional[List[Tuple[str, Optional[Dict[str, Any]]]]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for MERRA-2 NASA POWER and Open-Meteo AQ HTTP calls."""

    def _mock_get(
        url: str,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> bytes:
        if recorded_calls is not None:
            recorded_calls.append((url, dict(params) if params else None))
        p = params or {}
        if "power.larc.nasa.gov" in url:
            codes = [c.strip() for c in str(p.get("parameters", "T2M")).split(",") if c.strip()]
            start_day = str(p.get("start", "20200101"))[:8]
            param_block: Dict[str, Dict[str, float]] = {}
            for idx, code in enumerate(codes):
                param_block[code] = {
                    f"{start_day}00": 20.0 + idx,
                    f"{start_day}01": 21.0 + idx,
                }
            return _encode_json({"properties": {"parameter": param_block}})

        start_s = str(p.get("start_date", "2020-01-01"))
        return _encode_json(
            {
                "hourly": {
                    "time": [f"{start_s}T00:00:00Z", f"{start_s}T01:00:00+00:00"],
                    "aerosol_optical_depth": [0.18, 0.22],
                    "dust": [12.0, 15.0],
                }
            }
        )

    return _mock_get


def _make_nasa_power_mock(
    recorded_urls: Optional[List[str]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for NASA POWER point query URLs."""

    def _mock_get(url: str, **kwargs: Any) -> bytes:
        if recorded_urls is not None:
            recorded_urls.append(url)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        params_raw = qs.get("parameters", ["ALLSKY_SFC_SW_DWN"])[0]
        codes = [c.strip() for c in params_raw.split(",") if c.strip()]
        start_day = qs.get("start", ["20240101"])[0][:8]
        is_daily = "/temporal/daily/" in url
        param_block: Dict[str, Dict[str, float]] = {}
        for idx, code in enumerate(codes):
            if is_daily:
                param_block[code] = {start_day: 15.0 + idx}
            else:
                param_block[code] = {
                    f"{start_day}00": 15.0 + idx,
                    f"{start_day}01": 16.5 + idx,
                }
        return _encode_json({"properties": {"parameter": param_block}})

    return _mock_get


def _make_pvgis_mock(
    recorded_urls: Optional[List[str]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for PVGIS seriescalc JSON responses."""

    def _mock_get(url: str, **kwargs: Any) -> bytes:
        if recorded_urls is not None:
            recorded_urls.append(url)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        yr = qs.get("startyear", ["2020"])[0]
        components_flag = qs.get("components", ["1"])[0]
        beam_val = 480.0 if components_flag == "1" else 0.0
        diff_val = 120.0 if components_flag == "1" else 0.0
        payload = {
            "inputs": {"location": {"elevation": 1680}},
            "outputs": {
                "hourly": [
                    {
                        "time": f"{yr}0101:0810",
                        "G(i)": 620.0,
                        "Gb(i)": beam_val,
                        "Gd(i)": diff_val,
                        "Gr(i)": 20.0,
                        "H_sun": 42.0,
                        "T2m": 22.5,
                        "WS10m": 3.1,
                        "Int": 0,
                        "P": 490.0,
                    },
                    {
                        "time": f"{yr}0101:0910",
                        "G(i)": 710.0,
                        "Gb(i)": beam_val,
                        "Gd(i)": diff_val,
                        "Gr(i)": 25.0,
                        "H_sun": 55.0,
                        "T2m": 24.0,
                        "WS10m": 3.6,
                        "Int": 0,
                        "P": 560.0,
                    },
                ]
            },
        }
        return _encode_json(payload)

    return _mock_get


def _make_sarah3_mock(
    recorded_urls: Optional[List[str]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for SARAH-3 satellite archive JSON responses."""

    def _mock_get(url: str, **kwargs: Any) -> bytes:
        if recorded_urls is not None:
            recorded_urls.append(url)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        hourly_csv = qs.get("hourly", ["shortwave_radiation"])[0]
        hourly_vars = [v.strip() for v in hourly_csv.split(",") if v.strip()]
        start_s = qs.get("start_date", ["2020-01-01"])[0]
        hourly: Dict[str, Any] = {
            "time": [f"{start_s}T08:00:00Z", f"{start_s}T09:00:00+00:00"],
        }
        defaults = {
            "shortwave_radiation": [420.0, 610.0],
            "direct_radiation": [300.0, 460.0],
            "diffuse_radiation": [120.0, 150.0],
            "direct_normal_irradiance": [470.0, 690.0],
            "terrestrial_radiation": [850.0, 1020.0],
        }
        for var in hourly_vars:
            hourly[var] = defaults.get(var, [50.0, 60.0])
        return _encode_json({"hourly": hourly})

    return _mock_get


def _make_landsaf_mock(
    recorded_urls: Optional[List[str]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for LANDSAF Open-Meteo background calibration calls."""

    def _mock_get(url: str, **kwargs: Any) -> bytes:
        if recorded_urls is not None:
            recorded_urls.append(url)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start_s = qs.get("start_date", ["2020-01-01"])[0]
        return _encode_json(
            {
                "hourly": {
                    "time": [f"{start_s}T08:00:00Z", f"{start_s}T09:00:00+00:00"],
                    "shortwave_radiation": [450.0, 640.0],
                    "direct_radiation": [330.0, 490.0],
                    "diffuse_radiation": [120.0, 150.0],
                    "temperature_2m": [21.5, 23.0],
                    "cloud_cover": [25.0, 30.0],
                }
            }
        )

    return _mock_get


def _make_tropomi_mock(
    recorded_urls: Optional[List[str]] = None,
) -> Callable[..., bytes]:
    """Build a deterministic mock for TROPOMI Open-Meteo AQ proxy calls."""

    def _mock_get(url: str, **kwargs: Any) -> bytes:
        if recorded_urls is not None:
            recorded_urls.append(url)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start_s = qs.get("start_date", ["2024-01-01"])[0]
        return _encode_json(
            {
                "hourly": {
                    "time": [f"{start_s}T11:00:00Z", f"{start_s}T12:00:00+00:00"],
                    "pm10": [20.0, 21.0],
                    "pm2_5": [10.0, 11.0],
                    "carbon_monoxide": [140.0, 145.0],
                    "nitrogen_dioxide": [1.2, 1.3],
                    "sulphur_dioxide": [0.3, 0.4],
                    "ozone": [38.0, 40.0],
                    "aerosol_optical_depth": [0.15, 0.17],
                    "dust": [6.0, 7.0],
                }
            }
        )

    return _mock_get


def _assert_tz_naive_dataframe(df: pd.DataFrame, layout: str) -> None:
    """Assert that a wide or long DataFrame uses strictly tz-naive UTC timestamps."""
    assert not df.empty, f"Expected non-empty DataFrame for layout={layout}"
    if layout == "wide":
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index.tz is None
        assert df.index.name == "time"
    else:
        assert "time" in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df["time"])
        assert getattr(df["time"].dt, "tz", None) is None


def _clear_earthdata_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove NASA Earthdata credential variables from the process environment."""
    for env_key in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"):
        monkeypatch.delenv(env_key, raising=False)


def test_auxiliary_wrappers_tz_naive_cache_keys_and_no_unrequested_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify BasePointAPIWrapper inheritance, SourceRegistry registration, tz-naive UTC
    outputs across all 8 wrappers, cache key isolation, and strict gating of synthetic
    fallback paths behind MW_ALLOW_SYNTHETIC_FALLBACK.
    """
    _clear_earthdata_env(monkeypatch)
    monkeypatch.delenv("MW_ALLOW_SYNTHETIC_FALLBACK", raising=False)
    assert synthetic_fallback_allowed() is False

    # 1. Verify inheritance and SourceRegistry registration with modality == "point"
    for source_key, wrapper_cls in CANONICAL_POINT_WRAPPERS:
        assert issubclass(wrapper_cls, BasePointAPIWrapper)
        spec = SourceRegistry.get(source_key)
        assert spec.modality == "point"
        assert SourceRegistry.resolve_extractor_class(source_key) is wrapper_cls

    # Patch HTTP transport across all 8 modules
    monkeypatch.setattr(cams_mod, "http_get_bytes", _make_cams_mock())
    monkeypatch.setattr(merra2_mod, "http_get_bytes", _make_merra2_http_mock())
    monkeypatch.setattr(open_meteo_mod, "http_get_bytes", _make_open_meteo_mock())
    monkeypatch.setattr(nasa_power_mod, "http_get_bytes", _make_nasa_power_mock())
    pvgis_urls: List[str] = []
    monkeypatch.setattr(pvgis_mod, "http_get_bytes", _make_pvgis_mock(pvgis_urls))
    monkeypatch.setattr(sarah3_mod, "http_get_bytes", _make_sarah3_mock())
    monkeypatch.setattr(landsaf_mod, "http_get_bytes", _make_landsaf_mock())
    monkeypatch.setattr(tropomi_mod, "http_get_bytes", _make_tropomi_mock())

    # 2. Verify tz-naive UTC outputs for the 6 non-synthetic-gated wrappers (wide & long)
    live_cases: List[Tuple[BasePointAPIWrapper, Dict[str, Any]]] = [
        (
            CAMS(cache_dir=tmp_path / "cams", rate_limit_delay=0.0),
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2024-01-01",
                "end_date": "2024-01-01",
                "variables": ["pm2_5"],
            },
        ),
        (
            MERRA2(cache_dir=tmp_path / "merra2", rate_limit_delay=0.0),
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "variables": ["t2m"],
            },
        ),
        (
            OpenMeteo(cache_dir=tmp_path / "open_meteo", rate_limit_delay=0.0),
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "variables": ["temperature_2m"],
            },
        ),
        (
            NASAPower(cache_dir=tmp_path / "nasa_power", rate_limit_delay=0.0),
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2024-01-01",
                "end_date": "2024-01-01",
                "variables": ["ghi"],
            },
        ),
        (
            PVGIS(cache_dir=tmp_path / "pvgis", rate_limit_delay=0.0),
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "variables": ["ghi"],
            },
        ),
        (
            SARAH3(cache_dir=tmp_path / "sarah3", rate_limit_delay=0.0),
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "variables": ["ghi"],
            },
        ),
    ]

    for wrapper, kwargs in live_cases:
        wide_df = wrapper.extract(format="wide", **kwargs)
        assert isinstance(wide_df, pd.DataFrame)
        _assert_tz_naive_dataframe(wide_df, "wide")

        long_df = wrapper.extract(format="long", **kwargs)
        assert isinstance(long_df, pd.DataFrame)
        _assert_tz_naive_dataframe(long_df, "long")

    # 3. Verify cache key isolation (location_name, variables, and PVGIS components)
    om_client = OpenMeteo(cache_dir=tmp_path / "cache_isolation", rate_limit_delay=0.0)
    base_params = {"lat": -1.286, "lon": 36.817, "start": "2020-01-01", "end": "2020-01-01"}

    path_loc_a = om_client._get_cache_path("om", base_params, location_name="nairobi", variables=["t2m"])
    path_loc_b = om_client._get_cache_path("om", base_params, location_name="nyeri", variables=["t2m"])
    assert path_loc_a != path_loc_b

    path_var_a = om_client._get_cache_path("om", base_params, location_name="nairobi", variables=["t2m"])
    path_var_b = om_client._get_cache_path("om", base_params, location_name="nairobi", variables=["ghi"])
    assert path_var_a != path_var_b

    # End-to-end location_name cache isolation at identical coordinates
    loc_cache_dir = tmp_path / "loc_cache_e2e"
    power_client = NASAPower(cache_dir=loc_cache_dir, rate_limit_delay=0.0)
    df_site_a = power_client.extract(
        locations={"name": "site_alpha", "lat": -1.286, "lon": 36.817},
        variables=["ghi"],
        start_date="2024-01-01",
        end_date="2024-01-01",
        format="long",
    )
    df_site_b = power_client.extract(
        locations={"name": "site_beta", "lat": -1.286, "lon": 36.817},
        variables=["ghi"],
        start_date="2024-01-01",
        end_date="2024-01-01",
        format="long",
    )
    assert isinstance(df_site_a, pd.DataFrame) and isinstance(df_site_b, pd.DataFrame)
    assert set(df_site_a["location"].unique()) == {"site_alpha"}
    assert set(df_site_b["location"].unique()) == {"site_beta"}
    assert len(list(loc_cache_dir.glob("power_*.parquet"))) == 2

    # PVGIS components cache key isolation (both unit-level and end-to-end)
    pvgis_cache_dir = tmp_path / "pvgis_comp_cache"
    pvgis_client = PVGIS(cache_dir=pvgis_cache_dir, rate_limit_delay=0.0)
    p_comp_true = pvgis_client._get_cache_path(
        "pvgis_series",
        base_params,
        location_name="nairobi",
        variables=["ghi"],
        components="True",
    )
    p_comp_false = pvgis_client._get_cache_path(
        "pvgis_series",
        base_params,
        location_name="nairobi",
        variables=["ghi"],
        components="False",
    )
    assert p_comp_true != p_comp_false

    pvgis_urls.clear()
    df_comp_t = pvgis_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2020-01-01",
        end_date="2020-01-01",
        variables=["direct"],
        components=True,
    )
    df_comp_f = pvgis_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2020-01-01",
        end_date="2020-01-01",
        variables=["direct"],
        components=False,
    )
    assert isinstance(df_comp_t, pd.DataFrame) and isinstance(df_comp_f, pd.DataFrame)
    assert len(pvgis_urls) == 2
    assert len(list(pvgis_cache_dir.glob("pvgis_series_*.parquet"))) == 2
    assert float(df_comp_t["direct"].iloc[0]) == pytest.approx(480.0)
    assert float(df_comp_f["direct"].iloc[0]) == pytest.approx(0.0)

    # 4. Verify LANDSAF, TROPOMI, and MERRA2 refuse silent synthetic fallback by default
    landsaf_client = LANDSAF(cache_dir=tmp_path / "landsaf", rate_limit_delay=0.0)
    tropomi_client = TROPOMI(cache_dir=tmp_path / "tropomi", rate_limit_delay=0.0)
    merra2_no_auth = MERRA2(cache_dir=tmp_path / "merra2_synth", rate_limit_delay=0.0)

    with pytest.raises(RuntimeError, match="MW_ALLOW_SYNTHETIC_FALLBACK"):
        landsaf_client.extract(
            lat=-1.286,
            lon=36.817,
            start_date="2020-01-01",
            end_date="2020-01-01",
            variables=["dssf_tot"],
        )

    with pytest.raises(RuntimeError, match="MW_ALLOW_SYNTHETIC_FALLBACK"):
        tropomi_client.extract(
            lat=-1.286,
            lon=36.817,
            start_date="2024-01-01",
            end_date="2024-01-01",
            variables=["nitrogen_dioxide"],
        )

    with pytest.raises(RuntimeError, match="MW_ALLOW_SYNTHETIC_FALLBACK"):
        merra2_no_auth.extract(
            lat=-1.286,
            lon=36.817,
            start_date="2020-01-01",
            end_date="2020-01-01",
            variables=["aod_total"],
        )

    with pytest.raises(RuntimeError, match="MW_ALLOW_SYNTHETIC_FALLBACK"):
        merra2_no_auth.extract(
            lat=-1.286,
            lon=36.817,
            start_date="2020-01-01",
            end_date="2020-01-01",
            variables=["cldtot"],
        )

    # 5. Explicitly opt in via MW_ALLOW_SYNTHETIC_FALLBACK=1 and verify tz-naive outputs
    monkeypatch.setenv("MW_ALLOW_SYNTHETIC_FALLBACK", "1")
    assert synthetic_fallback_allowed() is True

    for synth_wrapper, synth_kwargs in (
        (
            landsaf_client,
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "variables": ["dssf_tot"],
            },
        ),
        (
            tropomi_client,
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2024-01-01",
                "end_date": "2024-01-01",
                "variables": ["nitrogen_dioxide"],
            },
        ),
        (
            merra2_no_auth,
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "variables": ["aod_total"],
            },
        ),
    ):
        wide_df = synth_wrapper.extract(format="wide", **synth_kwargs)
        assert isinstance(wide_df, pd.DataFrame)
        _assert_tz_naive_dataframe(wide_df, "wide")

        long_df = synth_wrapper.extract(format="long", **synth_kwargs)
        assert isinstance(long_df, pd.DataFrame)
        _assert_tz_naive_dataframe(long_df, "long")


def test_string_variable_not_char_iterated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify passing a bare string variable to _normalize_variables and .extract(...)
    across all 8 point wrappers yields a 1-element list and never iterates characters.
    """
    _clear_earthdata_env(monkeypatch)
    monkeypatch.setenv("MW_ALLOW_SYNTHETIC_FALLBACK", "1")

    cams_calls: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    merra_calls: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    om_calls: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    power_urls: List[str] = []
    pvgis_urls: List[str] = []
    sarah_urls: List[str] = []

    monkeypatch.setattr(cams_mod, "http_get_bytes", _make_cams_mock(cams_calls))
    monkeypatch.setattr(merra2_mod, "http_get_bytes", _make_merra2_http_mock(merra_calls))
    monkeypatch.setattr(open_meteo_mod, "http_get_bytes", _make_open_meteo_mock(om_calls))
    monkeypatch.setattr(nasa_power_mod, "http_get_bytes", _make_nasa_power_mock(power_urls))
    monkeypatch.setattr(pvgis_mod, "http_get_bytes", _make_pvgis_mock(pvgis_urls))
    monkeypatch.setattr(sarah3_mod, "http_get_bytes", _make_sarah3_mock(sarah_urls))
    monkeypatch.setattr(landsaf_mod, "http_get_bytes", _make_landsaf_mock())
    monkeypatch.setattr(tropomi_mod, "http_get_bytes", _make_tropomi_mock())

    cases: List[Tuple[Type[BasePointAPIWrapper], str, str, Dict[str, Any]]] = [
        (
            CAMS,
            "pm2_5",
            "pm2_5",
            {"lat": -1.286, "lon": 36.817, "start_date": "2024-01-01", "end_date": "2024-01-01"},
        ),
        (
            MERRA2,
            "t2m",
            "t2m",
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01"},
        ),
        (
            OpenMeteo,
            "temperature_2m",
            "temperature_2m",
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01"},
        ),
        (
            NASAPower,
            "ghi",
            "ghi",
            {"lat": -1.286, "lon": 36.817, "start_date": "2024-01-01", "end_date": "2024-01-01"},
        ),
        (
            PVGIS,
            "ghi",
            "ghi",
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01"},
        ),
        (
            SARAH3,
            "ghi",
            "ghi",
            {
                "lat": -1.286,
                "lon": 36.817,
                "start_date": "2020-01-01",
                "end_date": "2020-01-01",
                "compute_derived_metrics": False,
            },
        ),
        (
            LANDSAF,
            "dssf_tot",
            "dssf_tot",
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01"},
        ),
        (
            TROPOMI,
            "nitrogen_dioxide",
            "nitrogen_dioxide",
            {"lat": -1.286, "lon": 36.817, "start_date": "2024-01-01", "end_date": "2024-01-01"},
        ),
    ]

    for wrapper_cls, var_token, expected_col, kwargs in cases:
        assert wrapper_cls._normalize_variables(var_token) == [var_token]
        assert wrapper_cls._normalize_variables(f"  {var_token}  ") == [var_token]

        instance = wrapper_cls(cache_dir=tmp_path / wrapper_cls.__name__, rate_limit_delay=0.0)
        df = instance.extract(variables=var_token, format="wide", **kwargs)
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        cols = [str(c) for c in df.columns]
        assert expected_col in cols, f"{wrapper_cls.__name__} missing {expected_col!r} in {cols}"
        assert all(len(c) > 1 for c in cols), (
            f"{wrapper_cls.__name__} iterated characters of string variable {var_token!r}: {cols}"
        )

    # Confirm upstream HTTP query parameters never received character-split tokens
    assert cams_calls and cams_calls[0][1] is not None
    assert cams_calls[0][1]["hourly"] == "pm2_5"
    assert om_calls and om_calls[0][1] is not None
    assert om_calls[0][1]["hourly"] == "temperature_2m"
    assert merra_calls and merra_calls[0][1] is not None
    assert merra_calls[0][1]["parameters"] == "T2M"
    assert power_urls and "ALLSKY_SFC_SW_DWN" in power_urls[0]
    assert "G,H,I" not in power_urls[0]
    assert sarah_urls and "shortwave_radiation" in sarah_urls[0]


def test_open_meteo_archive_vs_forecast_routing_uses_start_dt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify OpenMeteo routes historical ranges to ARCHIVE_URL based on start_dt and
    cleanly splits/merges ranges spanning the archive/forecast cutoff without dropping
    early timestamps.
    """
    client = OpenMeteo(cache_dir=tmp_path / "om_routing", rate_limit_delay=0.0)
    ref_now = pd.Timestamp("2025-06-01 12:00:00")
    cutoff = ref_now.normalize() - pd.Timedelta(days=client.ARCHIVE_CUTOFF_DAYS)

    # Pure historical (end < cutoff) -> archive only
    seg_archive = client._resolve_endpoint_segments("2024-01-01", "2024-01-10", now_utc=ref_now)
    assert seg_archive == [(client.ARCHIVE_URL, "2024-01-01", "2024-01-10")]

    # Pure recent (start >= cutoff) -> forecast only
    recent_start = (cutoff + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    recent_end = (ref_now.normalize() + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    seg_forecast = client._resolve_endpoint_segments(recent_start, recent_end, now_utc=ref_now)
    assert seg_forecast == [(client.FORECAST_URL, recent_start, recent_end)]

    # Boundary-spanning (start < cutoff <= end) -> archive + forecast split cleanly
    span_start = (cutoff - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    span_end = (cutoff + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    expected_archive_end = (cutoff - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    seg_split = client._resolve_endpoint_segments(span_start, span_end, now_utc=ref_now)
    assert seg_split == [
        (client.ARCHIVE_URL, span_start, expected_archive_end),
        (client.FORECAST_URL, cutoff.strftime("%Y-%m-%d"), span_end),
    ]

    # End-to-end mocked extraction across spanning boundary relative to actual UTC now
    recorded: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    monkeypatch.setattr(open_meteo_mod, "http_get_bytes", _make_open_meteo_mock(recorded))

    today_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    live_cutoff = today_utc - pd.Timedelta(days=client.ARCHIVE_CUTOFF_DAYS)
    live_span_start = (live_cutoff - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    live_span_end = (live_cutoff + pd.Timedelta(days=5)).strftime("%Y-%m-%d")

    df_merged = client.extract(
        lat=-1.286,
        lon=36.817,
        start_date=live_span_start,
        end_date=live_span_end,
        variables=["temperature_2m"],
        format="wide",
    )
    assert isinstance(df_merged, pd.DataFrame)
    _assert_tz_naive_dataframe(df_merged, "wide")

    called_endpoints = [call[0] for call in recorded]
    assert called_endpoints == [client.ARCHIVE_URL, client.FORECAST_URL]
    assert recorded[0][1] is not None and recorded[0][1]["start_date"] == live_span_start
    assert recorded[1][1] is not None and recorded[1][1]["end_date"] == live_span_end

    # Early archive timestamp and late forecast timestamp are both preserved in sorted order
    assert pd.Timestamp(f"{live_span_start} 00:00:00") in df_merged.index
    assert pd.Timestamp(f"{live_span_end} 12:00:00") in df_merged.index
    assert df_merged.index.is_monotonic_increasing
    assert float(df_merged.loc[pd.Timestamp(f"{live_span_start} 00:00:00"), "temperature_2m"]) == pytest.approx(100.5)
    assert float(df_merged.loc[pd.Timestamp(f"{live_span_end} 12:00:00"), "temperature_2m"]) == pytest.approx(201.5)


def test_pvgis_variables_and_satellite_extractor_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify PVGIS.extract(..., variables=...) strictly filters requested variables and
    SatelliteExtractor(source='pvgis') emits DeprecationWarning and forwards variables.
    """
    monkeypatch.setattr(pvgis_mod, "http_get_bytes", _make_pvgis_mock())

    pvgis_client = PVGIS(cache_dir=tmp_path / "pvgis_vars", rate_limit_delay=0.0)
    df_subset = pvgis_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2020-01-01",
        end_date="2020-01-01",
        variables=["ghi", "t2m"],
        format="wide",
    )
    assert isinstance(df_subset, pd.DataFrame)
    _assert_tz_naive_dataframe(df_subset, "wide")
    assert set(df_subset.columns) == {"ghi", "t2m"}

    df_single = pvgis_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2020-01-01",
        end_date="2020-01-01",
        variables="ghi",
        format="wide",
    )
    assert isinstance(df_single, pd.DataFrame)
    assert list(df_single.columns) == ["ghi"]

    with pytest.warns(DeprecationWarning, match="0.4.0"):
        sat_shim = SatelliteExtractor(output_dir=tmp_path / "sat_shim", source="pvgis")

    df_forwarded = sat_shim.extract(
        start_date="2020-01-01",
        end_date="2020-01-01",
        locations=[{"name": "nairobi", "lat": -1.286, "lon": 36.817}],
        variables=["ghi", "ws10m"],
        save_parquet=False,
    )
    assert isinstance(df_forwarded, pd.DataFrame)
    _assert_tz_naive_dataframe(df_forwarded, "wide")
    assert set(df_forwarded.columns) == {"ghi", "ws10m"}

    df_forwarded_str = sat_shim.extract(
        start_date="2020-01-01",
        end_date="2020-01-01",
        locations=[{"name": "nairobi", "lat": -1.286, "lon": 36.817}],
        variables="t2m",
        save_parquet=False,
    )
    assert isinstance(df_forwarded_str, pd.DataFrame)
    assert list(df_forwarded_str.columns) == ["t2m"]


def test_merra2_dynamic_collection_and_mfdataset_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify MERRA2 selects distinct GES DISC collections for aerosol, radiation,
    meteorology, and flux variables, and closes xr.open_mfdataset via context manager.
    """
    grouped = MERRA2._group_vars_by_collection(["aod_total", "swgdn", "t2m", "prectot"])
    assert grouped == {
        "M2T1NXAER": ["aod_total"],
        "M2T1NXRAD": ["swgdn"],
        "M2T1NXSLV": ["t2m"],
        "M2T1NXFLX": ["prectot"],
    }

    searched_collections: List[str] = []
    closed_handles: List[str] = []
    cm_events: List[Tuple[str, str]] = []

    class _FakeFileHandle:
        def __init__(self, collection: str) -> None:
            self.collection = collection
            self.closed = False

        def close(self) -> None:
            self.closed = True
            closed_handles.append(self.collection)

    class _TrackedDatasetCM:
        def __init__(self, collection: str, ds: xr.Dataset) -> None:
            self.collection = collection
            self.ds = ds
            self.entered = False
            self.exited = False

        def __enter__(self) -> xr.Dataset:
            self.entered = True
            cm_events.append(("enter", self.collection))
            return self.ds

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            self.exited = True
            cm_events.append(("exit", self.collection))
            self.ds.close()
            return False

    fake_earthaccess = types.ModuleType("earthaccess")

    def _fake_login(strategy: str = "environment", persist: bool = False) -> Any:
        return types.SimpleNamespace(authenticated=True)

    def _fake_search_data(
        short_name: str,
        temporal: Tuple[str, str],
        bounding_box: Tuple[float, float, float, float],
    ) -> List[str]:
        searched_collections.append(short_name)
        return [f"granule://{short_name}"]

    def _fake_open(granules: Sequence[str]) -> List[_FakeFileHandle]:
        return [_FakeFileHandle(str(g).split("://", 1)[1]) for g in granules]

    fake_earthaccess.login = _fake_login  # type: ignore[attr-defined]
    fake_earthaccess.search_data = _fake_search_data  # type: ignore[attr-defined]
    fake_earthaccess.open = _fake_open  # type: ignore[attr-defined]

    times = pd.date_range("2020-01-01 00:00:00", periods=2, freq="1h")
    collection_datasets: Dict[str, xr.Dataset] = {
        "M2T1NXAER": xr.Dataset(
            {"TOTEXTTAU": (("time", "lat", "lon"), np.array([[[0.21]], [[0.24]]], dtype=np.float32))},
            coords={"time": times, "lat": [-1.25], "lon": [36.875]},
        ),
        "M2T1NXRAD": xr.Dataset(
            {"SWGDN": (("time", "lat", "lon"), np.array([[[150.0]], [[320.0]]], dtype=np.float32))},
            coords={"time": times, "lat": [-1.25], "lon": [36.875]},
        ),
        "M2T1NXSLV": xr.Dataset(
            {"T2M": (("time", "lat", "lon"), np.array([[[294.5]], [[295.5]]], dtype=np.float32))},
            coords={"time": times, "lat": [-1.25], "lon": [36.875]},
        ),
    }

    tracked_cms: List[_TrackedDatasetCM] = []

    def _fake_open_mfdataset(files: Sequence[_FakeFileHandle], combine: str = "by_coords") -> _TrackedDatasetCM:
        assert combine == "by_coords"
        coll = files[0].collection
        cm = _TrackedDatasetCM(coll, collection_datasets[coll])
        tracked_cms.append(cm)
        return cm

    monkeypatch.setitem(sys.modules, "earthaccess", fake_earthaccess)
    monkeypatch.setattr(xr, "open_mfdataset", _fake_open_mfdataset)

    client = MERRA2(
        username="test_user",
        password="test_password",
        cache_dir=tmp_path / "merra2_ed",
        rate_limit_delay=0.0,
    )
    df = client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2020-01-01",
        end_date="2020-01-01",
        variables=["aod_total", "swgdn", "t2m"],
        format="wide",
    )
    assert isinstance(df, pd.DataFrame)
    _assert_tz_naive_dataframe(df, "wide")
    assert set(df.columns) == {"aod_total", "swgdn", "t2m"}
    assert set(searched_collections) == {"M2T1NXAER", "M2T1NXRAD", "M2T1NXSLV"}
    assert len(tracked_cms) == 3
    assert all(cm.entered and cm.exited for cm in tracked_cms)
    assert set(closed_handles) == {"M2T1NXAER", "M2T1NXRAD", "M2T1NXSLV"}
    assert cm_events.count(("enter", "M2T1NXAER")) == 1
    assert cm_events.count(("exit", "M2T1NXAER")) == 1


def test_auxiliary_wrappers_threadpool_exception_propagation_and_atomic_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify multi-location ThreadPoolExecutor propagates worker exceptions instead of
    swallowing them, and save_parquet=True writes atomically with zero leftover .tmp files.
    """
    _clear_earthdata_env(monkeypatch)
    monkeypatch.setenv("MW_ALLOW_SYNTHETIC_FALLBACK", "1")

    two_locations = [
        {"name": "nairobi", "lat": -1.286, "lon": 36.817},
        {"name": "failing_site", "lat": 0.514, "lon": 35.270},
    ]

    # Part A: Single-worker failure propagation across all 8 wrappers
    def _fail_on_second_site(
        wrapper: BasePointAPIWrapper,
        method_name: str,
        ok_record: Dict[str, Any],
    ) -> Callable[..., List[Dict[str, Any]]]:
        def _stub(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            lat_val = float(kwargs.get("lat", args[0] if args else 0.0))
            if lat_val > 0.0:
                raise ConnectionError(f"Simulated upstream 503 for {wrapper.extractor_name}")
            return [dict(ok_record)]

        return _stub

    propagation_cases: List[Tuple[BasePointAPIWrapper, str, Dict[str, Any], Dict[str, Any]]] = [
        (
            CAMS(cache_dir=tmp_path / "tp_cams", rate_limit_delay=0.0, max_workers=2),
            "fetch_point",
            {
                "time": pd.Timestamp("2024-01-01 00:00:00"),
                "location": "nairobi",
                "lat": -1.286,
                "lon": 36.817,
                "variable": "pm2_5",
                "value": 12.0,
            },
            {"start_date": "2024-01-01", "end_date": "2024-01-01", "variables": ["pm2_5"]},
        ),
        (
            MERRA2(cache_dir=tmp_path / "tp_merra2", rate_limit_delay=0.0, max_workers=2),
            "_fetch_point",
            {
                "time": pd.Timestamp("2020-01-01 00:00:00"),
                "lat": -1.286,
                "lon": 36.817,
                "variable": "t2m",
                "value": 21.0,
                "unit": "degC",
            },
            {"start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["t2m"]},
        ),
        (
            OpenMeteo(cache_dir=tmp_path / "tp_om", rate_limit_delay=0.0, max_workers=2),
            "fetch_point",
            {
                "time": pd.Timestamp("2020-01-01 00:00:00"),
                "location": "nairobi",
                "lat": -1.286,
                "lon": 36.817,
                "variable": "temperature_2m",
                "value": 20.0,
            },
            {"start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["temperature_2m"]},
        ),
        (
            NASAPower(cache_dir=tmp_path / "tp_power", rate_limit_delay=0.0, max_workers=2),
            "fetch_point",
            {
                "time": pd.Timestamp("2024-01-01 00:00:00"),
                "location": "nairobi",
                "lat": -1.286,
                "lon": 36.817,
                "variable": "ghi",
                "value": 500.0,
            },
            {"start_date": "2024-01-01", "end_date": "2024-01-01", "variables": ["ghi"]},
        ),
        (
            PVGIS(cache_dir=tmp_path / "tp_pvgis", rate_limit_delay=0.0, max_workers=2),
            "fetch_point",
            {
                "time": pd.Timestamp("2020-01-01 08:10:00"),
                "location": "nairobi",
                "lat": -1.286,
                "lon": 36.817,
                "variable": "ghi",
                "value": 600.0,
            },
            {"start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["ghi"]},
        ),
        (
            SARAH3(cache_dir=tmp_path / "tp_sarah3", rate_limit_delay=0.0, max_workers=2),
            "fetch_point",
            {
                "time": pd.Timestamp("2020-01-01 08:00:00"),
                "location": "nairobi",
                "lat": -1.286,
                "lon": 36.817,
                "variable": "ghi",
                "value": 450.0,
            },
            {"start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["ghi"]},
        ),
        (
            LANDSAF(cache_dir=tmp_path / "tp_landsaf", rate_limit_delay=0.0, max_workers=2),
            "_fetch_point",
            {
                "time": pd.Timestamp("2020-01-01 08:00:00"),
                "lat": -1.286,
                "lon": 36.817,
                "variable": "dssf_tot",
                "value": 450.0,
                "unit": "W m**-2",
            },
            {"start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["dssf_tot"]},
        ),
        (
            TROPOMI(cache_dir=tmp_path / "tp_tropomi", rate_limit_delay=0.0, max_workers=2),
            "_fetch_overpass_point",
            {
                "time": pd.Timestamp("2024-01-01 11:00:00"),
                "lat": -1.286,
                "lon": 36.817,
                "variable": "nitrogen_dioxide",
                "value": 25.0,
                "unit": "umol m**-2",
                "qa_value": 0.9,
            },
            {"start_date": "2024-01-01", "end_date": "2024-01-01", "variables": ["nitrogen_dioxide"]},
        ),
    ]

    for wrapper, method_name, ok_rec, extract_kwargs in propagation_cases:
        monkeypatch.setattr(wrapper, method_name, _fail_on_second_site(wrapper, method_name, ok_rec))
        with pytest.raises(ConnectionError, match="Simulated upstream 503"):
            wrapper.extract(locations=two_locations, **extract_kwargs)

    # Multi-worker failure aggregation in OpenMeteo raises RuntimeError summarizing both
    om_multi_fail = OpenMeteo(cache_dir=tmp_path / "tp_om_multi", rate_limit_delay=0.0, max_workers=2)

    def _always_fail(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        raise ConnectionError("upstream down")

    monkeypatch.setattr(om_multi_fail, "fetch_point", _always_fail)
    with pytest.raises(RuntimeError, match="2/2 locations"):
        om_multi_fail.extract(
            locations=two_locations,
            start_date="2020-01-01",
            end_date="2020-01-01",
            variables=["temperature_2m"],
        )

    # Part B: Atomic Parquet persistence leaves zero .tmp files
    monkeypatch.setattr(cams_mod, "http_get_bytes", _make_cams_mock())
    monkeypatch.setattr(merra2_mod, "http_get_bytes", _make_merra2_http_mock())
    monkeypatch.setattr(open_meteo_mod, "http_get_bytes", _make_open_meteo_mock())
    monkeypatch.setattr(nasa_power_mod, "http_get_bytes", _make_nasa_power_mock())
    monkeypatch.setattr(pvgis_mod, "http_get_bytes", _make_pvgis_mock())
    monkeypatch.setattr(sarah3_mod, "http_get_bytes", _make_sarah3_mock())

    parquet_cases: List[Tuple[BasePointAPIWrapper, Dict[str, Any]]] = [
        (
            CAMS(cache_dir=tmp_path / "pq_cache_cams", rate_limit_delay=0.0),
            {"lat": -1.286, "lon": 36.817, "start_date": "2024-01-01", "end_date": "2024-01-01", "variables": ["pm2_5"]},
        ),
        (
            MERRA2(cache_dir=tmp_path / "pq_cache_merra2", rate_limit_delay=0.0),
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["t2m"]},
        ),
        (
            OpenMeteo(cache_dir=tmp_path / "pq_cache_om", rate_limit_delay=0.0),
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["temperature_2m"]},
        ),
        (
            NASAPower(cache_dir=tmp_path / "pq_cache_power", rate_limit_delay=0.0),
            {"lat": -1.286, "lon": 36.817, "start_date": "2024-01-01", "end_date": "2024-01-01", "variables": ["ghi"]},
        ),
        (
            PVGIS(cache_dir=tmp_path / "pq_cache_pvgis", rate_limit_delay=0.0),
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["ghi"]},
        ),
        (
            SARAH3(cache_dir=tmp_path / "pq_cache_sarah3", rate_limit_delay=0.0),
            {"lat": -1.286, "lon": 36.817, "start_date": "2020-01-01", "end_date": "2020-01-01", "variables": ["ghi"]},
        ),
    ]

    for wrapper, kwargs in parquet_cases:
        out_dir = tmp_path / f"pq_out_{wrapper.extractor_name}"
        saved = wrapper.extract(save_parquet=True, output_dir=out_dir, **kwargs)
        assert isinstance(saved, Path)
        assert saved.exists() and saved.stat().st_size > 0
        loaded = pd.read_parquet(saved)
        assert not loaded.empty
        assert list(out_dir.rglob("*.tmp")) == []
        assert list(wrapper.cache_dir.rglob("*.tmp")) == []

    # Verify failed _write_cache_parquet cleans up sibling .tmp file
    cleanup_dir = tmp_path / "cleanup_cache"
    cleanup_client = OpenMeteo(cache_dir=cleanup_dir, rate_limit_delay=0.0)
    bad_df = pd.DataFrame({"a": [1, 2]})

    def _boom_to_parquet(self: pd.DataFrame, path: Any, *args: Any, **kwargs: Any) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _boom_to_parquet)
    target_path = cleanup_dir / "broken.parquet"
    with pytest.raises(OSError, match="Simulated disk failure"):
        cleanup_client._write_cache_parquet(bad_df, target_path)
    assert not target_path.exists()
    assert list(cleanup_dir.rglob("*.tmp")) == []


def test_no_duplicated_safe_request_in_common_modules() -> None:
    """
    Verify neither reanalysis.common nor satellite.common defines _safe_request,
    _parse_date, _normalize_locations, or _BaseDatasetWrapper, and both re-export
    canonical primitives from base.py and resilience.py without duplication.
    """
    forbidden_symbols = (
        "_safe_request",
        "_parse_date",
        "_normalize_locations",
        "_BaseDatasetWrapper",
    )

    for common_mod in (reanalysis_common, satellite_common):
        for symbol in forbidden_symbols:
            assert not hasattr(common_mod, symbol), (
                f"Forbidden duplicated symbol {symbol!r} found on {common_mod.__name__}"
            )

        tree = ast.parse(inspect.getsource(common_mod))
        local_defs = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for symbol in forbidden_symbols:
            assert symbol not in local_defs, (
                f"Forbidden local definition {symbol!r} found in {common_mod.__name__}"
            )

        # Confirm re-exported canonical objects share exact identity with base/resilience
        assert common_mod.BasePointAPIWrapper is BasePointAPIWrapper
        assert common_mod.http_get_bytes is http_get_bytes
        assert common_mod.atomic_write_parquet is atomic_write_parquet
        assert common_mod.normalize_locations is normalize_locations
        assert common_mod.parse_date_bounds is parse_date_bounds
        assert common_mod.parse_utc_naive is parse_utc_naive


def _collect_nasa_power_query_params(urls: Sequence[str]) -> List[List[str]]:
    """Extract per-request NASA POWER parameter code lists from recorded query URLs."""
    batches: List[List[str]] = []
    for url in urls:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        raw = qs.get("parameters", [""])[0]
        batches.append([code.strip() for code in raw.split(",") if code.strip()])
    return batches


def test_nasa_power_hourly_all_excludes_daily_only_parameters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify NASAPower excludes DAILY_ONLY_PARAMETERS (T2M_MAX, T2M_MIN, T2M_RANGE)
    when expanding variables='all' for hourly resolution/frequency, while retaining
    them for daily resolution/frequency, and verify get_latest_available_dates matches.
    """
    expected_daily_only = frozenset({"T2M_MAX", "T2M_MIN", "T2M_RANGE"})
    assert nasa_power_mod.DAILY_ONLY_PARAMETERS == expected_daily_only
    full_catalog = set(nasa_power_mod.NASA_POWER_CATALOG.keys())
    expected_hourly_all = full_catalog - expected_daily_only

    recorded_urls: List[str] = []
    monkeypatch.setattr(nasa_power_mod, "http_get_bytes", _make_nasa_power_mock(recorded_urls))

    # 1. resolution='hourly' with variables='all' omits daily-only parameters
    hourly_client = NASAPower(cache_dir=tmp_path / "np_hourly_res", rate_limit_delay=0.0)
    df_hourly = hourly_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2024-01-01",
        end_date="2024-01-01",
        variables="all",
        resolution="hourly",
        format="wide",
    )
    assert isinstance(df_hourly, pd.DataFrame)
    _assert_tz_naive_dataframe(df_hourly, "wide")
    assert recorded_urls
    assert all("/temporal/hourly/point" in u for u in recorded_urls)
    hourly_batches = _collect_nasa_power_query_params(recorded_urls)
    assert all(len(b) <= nasa_power_mod.MAX_PARAMS_PER_QUERY["hourly"] for b in hourly_batches)
    hourly_sent = {code for batch in hourly_batches for code in batch}
    assert expected_daily_only.isdisjoint(hourly_sent)
    assert hourly_sent == expected_hourly_all

    # 2. frequency='hourly' alias with variables='all' omits daily-only parameters
    recorded_urls.clear()
    freq_hourly_client = NASAPower(cache_dir=tmp_path / "np_hourly_freq", rate_limit_delay=0.0)
    df_freq_hourly = freq_hourly_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2024-01-01",
        end_date="2024-01-01",
        variables="all",
        frequency="hourly",
        format="wide",
    )
    assert isinstance(df_freq_hourly, pd.DataFrame)
    _assert_tz_naive_dataframe(df_freq_hourly, "wide")
    assert recorded_urls
    assert all("/temporal/hourly/point" in u for u in recorded_urls)
    freq_hourly_sent = {
        code for batch in _collect_nasa_power_query_params(recorded_urls) for code in batch
    }
    assert expected_daily_only.isdisjoint(freq_hourly_sent)
    assert freq_hourly_sent == expected_hourly_all

    # 3. resolution='daily' with variables='all' includes T2M_MAX, T2M_MIN, T2M_RANGE
    recorded_urls.clear()
    daily_client = NASAPower(cache_dir=tmp_path / "np_daily_res", rate_limit_delay=0.0)
    df_daily = daily_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2024-01-01",
        end_date="2024-01-01",
        variables="all",
        resolution="daily",
        format="wide",
    )
    assert isinstance(df_daily, pd.DataFrame)
    _assert_tz_naive_dataframe(df_daily, "wide")
    assert recorded_urls
    assert all("/temporal/daily/point" in u for u in recorded_urls)
    daily_batches = _collect_nasa_power_query_params(recorded_urls)
    assert all(len(b) <= nasa_power_mod.MAX_PARAMS_PER_QUERY["daily"] for b in daily_batches)
    daily_sent = {code for batch in daily_batches for code in batch}
    assert expected_daily_only.issubset(daily_sent)
    assert daily_sent == full_catalog

    # 4. frequency='daily' alias routes to daily endpoint and includes daily-only parameters
    recorded_urls.clear()
    freq_daily_client = NASAPower(cache_dir=tmp_path / "np_daily_freq", rate_limit_delay=0.0)
    df_freq_daily = freq_daily_client.extract(
        lat=-1.286,
        lon=36.817,
        start_date="2024-01-01",
        end_date="2024-01-01",
        variables="all",
        frequency="daily",
        format="wide",
    )
    assert isinstance(df_freq_daily, pd.DataFrame)
    _assert_tz_naive_dataframe(df_freq_daily, "wide")
    assert recorded_urls
    assert all("/temporal/daily/point" in u for u in recorded_urls)
    freq_daily_sent = {
        code for batch in _collect_nasa_power_query_params(recorded_urls) for code in batch
    }
    assert expected_daily_only.issubset(freq_daily_sent)
    assert freq_daily_sent == full_catalog

    # 5. get_latest_available_dates respects DAILY_ONLY_PARAMETERS for hourly vs daily
    recorded_urls.clear()
    probe_hourly = nasa_power_mod.get_latest_available_dates(
        variables="all",
        resolution="hourly",
    )
    assert not probe_hourly.empty
    assert all("/temporal/hourly/point" in u for u in recorded_urls)
    probe_hourly_sent = {
        code for batch in _collect_nasa_power_query_params(recorded_urls) for code in batch
    }
    assert expected_daily_only.isdisjoint(probe_hourly_sent)
    assert probe_hourly_sent == expected_hourly_all

    recorded_urls.clear()
    probe_daily = nasa_power_mod.get_latest_available_dates(
        variables="all",
        resolution="daily",
    )
    assert not probe_daily.empty
    assert all("/temporal/daily/point" in u for u in recorded_urls)
    probe_daily_sent = {
        code for batch in _collect_nasa_power_query_params(recorded_urls) for code in batch
    }
    assert expected_daily_only.issubset(probe_daily_sent)
    assert probe_daily_sent == full_catalog
