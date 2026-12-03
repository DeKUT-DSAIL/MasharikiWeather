"""
Comprehensive Test Suite for Credentials Management, Temporal Boundary Edge Cases,
and ECMWF ERA5 GRIB Ingestion in MasharikiWeather.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    AFRICA_BBOX,
    SpatialBoundingBox,
    TemporalRange,
)
from masharikiweather.extract.apis.credentials import (
    DEFAULT_CDS_URL,
    CredentialsError,
    CredentialsManager,
    _parse_env_file,
    get_cds_api_key,
    get_credentials,
    get_hf_token,
    parse_date,
    parse_date_range,
)
from masharikiweather.extract.apis.era5 import (
    ERA5_ACCUMULATED_VARIABLES,
    ERA5_INSTANTANEOUS_VARIABLES,
    generate_n_days_dict,
    open_era5_grib,
)


def _clear_credential_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate environment variables, home directory, and working directory for credential tests."""
    for var in (
        "TAHMO_API_KEY",
        "TAHMO_KEY",
        "TAHMO_API_SECRET",
        "TAHMO_SECRET",
        "TAHMO_ENV_FILE",
        "CDSAPI_KEY",
        "CDS_API_KEY",
        "CDS_KEY",
        "CDSAPI_URL",
        "CDS_API_URL",
        "CDS_URL",
        "CDSAPI_RC",
        "CDS_ENV_FILE",
        "EARTHDATA_USERNAME",
        "EARTHDATA_USER",
        "EARTHDATA_PASSWORD",
        "EARTHDATA_PASS",
        "EARTHDATA_TOKEN",
        "EDL_TOKEN",
        "EARTHDATA_ENV_FILE",
        "NETRC",
        "USERPROFILE",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
        "HF_HOME",
        "HF_ENV_FILE",
    ):
        monkeypatch.delenv(var, raising=False)

    fake_home = tmp_path / "home"
    fake_cwd = tmp_path / "cwd"
    fake_home.mkdir(parents=True, exist_ok=True)
    fake_cwd.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.chdir(fake_cwd)


class TestCredentialsFlexibility:
    """Tests ensuring no hardcoded paths are required and credentials accept direct arguments."""

    def test_tahmo_direct_arguments(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        creds = CredentialsManager.get_tahmo_credentials(
            api_key="direct_tahmo_key",
            api_secret="direct_tahmo_secret",
        )
        assert creds["api_key"] == "direct_tahmo_key"
        assert creds["api_secret"] == "direct_tahmo_secret"

    def test_tahmo_env_variables(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        monkeypatch.setenv("TAHMO_API_KEY", "env_tahmo_key")
        monkeypatch.setenv("TAHMO_API_SECRET", "env_tahmo_secret")
        creds = CredentialsManager.get_tahmo_credentials()
        assert creds["api_key"] == "env_tahmo_key"
        assert creds["api_secret"] == "env_tahmo_secret"

    def test_tahmo_missing_env_file_does_not_crash_when_args_provided(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        creds = CredentialsManager.get_tahmo_credentials(
            api_key="valid_key",
            api_secret="valid_secret",
            env_file="/non_existent_path/fake.env",
        )
        assert creds["api_key"] == "valid_key"
        assert creds["api_secret"] == "valid_secret"

    def test_cds_direct_arguments(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        creds = CredentialsManager.get_cds_credentials(
            cds_key="my_cds_key_123",
            cds_url="https://cds-test.copernicus.eu/api",
        )
        assert creds["key"] == "my_cds_key_123"
        assert creds["url"] == "https://cds-test.copernicus.eu/api"

    def test_cds_automatic_discovery_when_no_args_provided(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        # Missing everywhere raises CredentialsError
        with pytest.raises(CredentialsError):
            CredentialsManager.get_cds_credentials()

        # Automatically discovers ~/.cdsapirc when present
        rc_path = Path.home() / ".cdsapirc"
        rc_path.write_text(
            "url: https://cds.climate.copernicus.eu/api\nkey: auto-rc-key-999\n",
            encoding="utf-8",
        )
        creds = CredentialsManager.get_cds_credentials()
        assert creds["key"] == "auto-rc-key-999"
        assert creds["url"] == DEFAULT_CDS_URL

    def test_cds_env_variables(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        monkeypatch.setenv("CDSAPI_KEY", "cds_env_key_456")
        monkeypatch.setenv("CDSAPI_URL", "https://cds.climate.copernicus.eu/api")
        creds = CredentialsManager.get_cds_credentials()
        assert creds["key"] == "cds_env_key_456"
        assert creds["url"] == "https://cds.climate.copernicus.eu/api"

    def test_earthdata_direct_arguments(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        creds = CredentialsManager.get_earthdata_credentials(
            username="nasa_user_01",
            password="nasa_password_01",
        )
        assert creds["username"] == "nasa_user_01"
        assert creds["password"] == "nasa_password_01"

    def test_earthdata_token_argument(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _clear_credential_env(monkeypatch, tmp_path)
        creds = CredentialsManager.get_earthdata_credentials(token="bearer_token_xyz")
        assert creds["token"] == "bearer_token_xyz"

    def test_get_credentials_unified_dispatcher(self) -> None:
        tahmo = get_credentials("tahmo", api_key="k1", api_secret="s1")
        assert tahmo["api_key"] == "k1"

        cds = get_credentials("era5", key="k2", url="u2")
        assert cds["key"] == "k2"

        ed = get_credentials("imerg", username="u3", password="p3")
        assert ed["username"] == "u3"

        hf = get_credentials("hf", token="hf_direct_tok")
        assert hf["token"] == "hf_direct_tok"


class TestTemporalBoundaryManagement:
    """Tests verifying month-crossing, year-crossing, and leap year management."""

    def test_month_crossing_chunks(self) -> None:
        chunks = generate_n_days_dict("2024-01-28", "2024-02-04", n_days=5)
        assert 2024 in chunks
        year_chunks = chunks[2024]
        assert ("28_01", "31_01") in year_chunks
        assert year_chunks[("28_01", "31_01")] == ["28", "29", "30", "31"]
        assert ("01_02", "04_02") in year_chunks
        assert year_chunks[("01_02", "04_02")] == ["01", "02", "03", "04"]

    def test_year_crossing_chunks(self) -> None:
        chunks = generate_n_days_dict("2023-12-28", "2024-01-04", n_days=5)
        assert 2023 in chunks
        assert 2024 in chunks
        assert ("28_12", "31_12") in chunks[2023]
        assert chunks[2023][("28_12", "31_12")] == ["28", "29", "30", "31"]
        assert ("01_01", "04_01") in chunks[2024]
        assert chunks[2024][("01_01", "04_01")] == ["01", "02", "03", "04"]

    def test_leap_year_february_29(self) -> None:
        chunks = generate_n_days_dict("2024-02-26", "2024-03-02", n_days=5)
        assert 2024 in chunks
        year_chunks = chunks[2024]
        assert ("26_02", "29_02") in year_chunks
        assert "29" in year_chunks[("26_02", "29_02")]
        assert year_chunks[("26_02", "29_02")] == ["26", "27", "28", "29"]
        assert ("01_03", "02_03") in year_chunks
        assert year_chunks[("01_03", "02_03")] == ["01", "02"]

    def test_non_leap_year_february_28(self) -> None:
        chunks = generate_n_days_dict("2023-02-26", "2023-03-02", n_days=5)
        assert 2023 in chunks
        year_chunks = chunks[2023]
        assert ("26_02", "28_02") in year_chunks
        assert "29" not in year_chunks[("26_02", "28_02")]
        assert year_chunks[("26_02", "28_02")] == ["26", "27", "28"]
        assert ("01_03", "02_03") in year_chunks

    def test_temporal_range_split_by_month_leap_year(self) -> None:
        t_range = TemporalRange.from_dates("2024-02-15", "2024-03-15")
        windows = t_range.split_by_month()
        assert len(windows) == 2
        feb_start, feb_end = windows[0]
        mar_start, mar_end = windows[1]
        assert feb_end.day == 29
        assert feb_end.month == 2
        assert mar_start.day == 1
        assert mar_start.month == 3

    def test_parse_date_range_support_dates_and_timestamps(self) -> None:
        s1, e1 = parse_date_range("2024-01-01", "2024-01-10")
        assert isinstance(s1, pd.Timestamp)
        assert isinstance(e1, pd.Timestamp)
        assert e1 == pd.Timestamp("2024-01-10 23:59:59.999999")

        s2, e2 = parse_date_range(date(2024, 2, 28), date(2024, 3, 1))
        assert s2.day == 28 and s2.month == 2
        assert e2.day == 1 and e2.month == 3
        assert e2 == pd.Timestamp("2024-03-01 23:59:59.999999")


class TestGRIBHandlingAndVariables:
    """Tests verifying instantaneous vs. accumulated ERA5 variable differentiation."""

    def test_variable_sets_categorization(self) -> None:
        assert "2m_temperature" in ERA5_INSTANTANEOUS_VARIABLES
        assert "10m_u_component_of_wind" in ERA5_INSTANTANEOUS_VARIABLES
        assert "surface_pressure" in ERA5_INSTANTANEOUS_VARIABLES
        assert "total_cloud_cover" in ERA5_INSTANTANEOUS_VARIABLES

        assert "total_precipitation" in ERA5_ACCUMULATED_VARIABLES
        assert "convective_precipitation" in ERA5_ACCUMULATED_VARIABLES
        assert "surface_solar_radiation_downwards" in ERA5_ACCUMULATED_VARIABLES
        assert "surface_sensible_heat_flux" in ERA5_ACCUMULATED_VARIABLES

        assert len(ERA5_INSTANTANEOUS_VARIABLES.intersection(ERA5_ACCUMULATED_VARIABLES)) == 0

    def test_open_era5_grib_merging_instant_and_accum(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if importlib.util.find_spec("cfgrib") is None:
            monkeypatch.setitem(sys.modules, "cfgrib", types.ModuleType("cfgrib"))
        if importlib.util.find_spec("eccodes") is None:
            monkeypatch.setitem(sys.modules, "eccodes", types.ModuleType("eccodes"))

        times = pd.date_range("2024-02-28 00:00", periods=4, freq="1h", name="time")
        lats = np.array([0.0, 1.0], dtype=np.float32)
        lons = np.array([36.0, 37.0], dtype=np.float32)

        ds_inst = xr.Dataset(
            data_vars={"t2m": (("time", "lat", "lon"), np.random.randn(4, 2, 2).astype(np.float32))},
            coords={"time": times, "lat": lats, "lon": lons},
            attrs={"GRIB_stepType": "instant"},
        )
        ds_accum = xr.Dataset(
            data_vars={"tp": (("time", "lat", "lon"), np.random.rand(4, 2, 2).astype(np.float32))},
            coords={"time": times, "lat": lats, "lon": lons},
            attrs={"GRIB_stepType": "accum"},
        )

        dummy_file = tmp_path / "test_dummy.grib"
        dummy_file.touch()

        def mock_open_dataset(p, *args, **kwargs):
            backend_kw = kwargs.get("backend_kwargs", {})
            filter_keys = backend_kw.get("filter_by_keys", {})
            stype = filter_keys.get("stepType")
            if stype == "instant":
                return ds_inst
            elif stype == "accum":
                return ds_accum
            return ds_inst

        with patch("xarray.open_dataset", side_effect=mock_open_dataset):
            merged = open_era5_grib(dummy_file)
            assert "t2m" in merged.data_vars
            assert "tp" in merged.data_vars
            assert "lat" in merged.coords
            assert "lon" in merged.coords
            assert "time" in merged.coords
            assert len(merged.time) == 4


class TestArbitraryVariableRequests:
    """Tests ensuring users can request arbitrary variables supported by providers."""

    def test_era5_cds_arbitrary_variables_routing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from masharikiweather.extract.apis.era5 import ERA5Extractor

        monkeypatch.setenv("CDSAPI_KEY", "test_cds_routing_key")
        extractor = ERA5Extractor(output_dir=tmp_path)
        executed_requests = []

        def mock_execute(client, dataset_name, payload, target):
            executed_requests.append((dataset_name, payload))

        with patch.object(extractor, "_execute_cds_request", side_effect=mock_execute), patch(
            "cdsapi.Client"
        ):
            extractor._extract_cds_legacy_slice(
                bbox=SpatialBoundingBox(lat_min=-1.0, lon_min=36.0, lat_max=1.0, lon_max=38.0),
                start_date="2023-01-01",
                end_date="2023-01-01",
                variables=["custom_single_var_xyz", "geopotential", "another_unknown_provider_var"],
                data_levels="both",
            )

        assert len(executed_requests) == 1
        single_req = next(r[1] for r in executed_requests if r[0] == "reanalysis-era5-single-levels")
        assert "custom_single_var_xyz" in single_req["variable"]
        assert "another_unknown_provider_var" in single_req["variable"]
        assert "geopotential" in single_req["variable"]

        executed_requests.clear()
        with patch.object(extractor, "_execute_cds_request", side_effect=mock_execute), patch(
            "cdsapi.Client"
        ):
            extractor._extract_cds_legacy_slice(
                bbox=SpatialBoundingBox(lat_min=-1.0, lon_min=36.0, lat_max=1.0, lon_max=38.0),
                start_date="2023-01-01",
                end_date="2023-01-01",
                variables=["custom_single_var_xyz", "geopotential", "another_unknown_provider_var"],
                levels=[850, 500],
                data_levels="both",
            )

        assert len(executed_requests) == 2
        single_req = next(r[1] for r in executed_requests if r[0] == "reanalysis-era5-single-levels")
        pressure_req = next(r[1] for r in executed_requests if r[0] == "reanalysis-era5-pressure-levels")
        assert "custom_single_var_xyz" in single_req["variable"]
        assert "another_unknown_provider_var" in single_req["variable"]
        assert "geopotential" in pressure_req["variable"]

    def test_open_meteo_arbitrary_variable_passthrough(self, tmp_path: Path) -> None:
        from masharikiweather.extract.apis.reanalysis import OpenMeteo
        from masharikiweather.extract.apis.reanalysis import open_meteo as open_meteo_mod

        payload = b'{"hourly": {"time": ["2023-01-01T00:00"], "any_custom_provider_var": [42.0]}}'
        client = OpenMeteo(cache_dir=str(tmp_path))
        with patch.object(open_meteo_mod, "http_get_bytes", return_value=payload, create=True), patch(
            "urllib.request.urlopen"
        ) as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.read.return_value = payload
            mock_urlopen.return_value.__enter__.return_value = mock_resp

            records = client.fetch_point(
                lat=0.0,
                lon=37.0,
                start_date="2023-01-01",
                end_date="2023-01-01",
                variables=["any_custom_provider_var"],
            )
            assert len(records) > 0
            assert records[0]["variable"] == "any_custom_provider_var"
            assert records[0]["value"] == 42.0


# ==============================================================================
# Date Bounds, Timezone Normalization, and Credential Discovery Tests
# ==============================================================================


def test_inclusive_date_only_end_bounds_and_train_split() -> None:
    """Verify inclusive date-only end bounds, single-day queries, and leak-free train split."""
    # Date-only string expands end_date to 23:59:59.999999
    s_str, e_str = parse_date_range("2024-01-01", "2024-01-15")
    assert s_str == pd.Timestamp("2024-01-01 00:00:00")
    assert e_str == pd.Timestamp("2024-01-15 23:59:59.999999")

    # Single-day date(2024, 1, 15) == date(2024, 1, 15) is valid and covers full day
    s_single, e_single = parse_date_range(date(2024, 1, 15), date(2024, 1, 15))
    assert s_single == pd.Timestamp("2024-01-15 00:00:00")
    assert e_single == pd.Timestamp("2024-01-15 23:59:59.999999")

    # Hourly end expansion option for hourly gridded datasets
    s_hr, e_hr = parse_date_range("2024-01-01", "2024-01-15", hourly_end=True)
    assert s_hr == pd.Timestamp("2024-01-01 00:00:00")
    assert e_hr == pd.Timestamp("2024-01-15 23:00:00")

    # Explicit timestamp preserves exact time precision without end-of-day expansion
    s_ts, e_ts = parse_date_range("2024-01-01 06:00:00", "2024-01-15 12:30:00")
    assert s_ts == pd.Timestamp("2024-01-01 06:00:00")
    assert e_ts == pd.Timestamp("2024-01-15 12:30:00")

    # Reversed range raises ValueError
    with pytest.raises(ValueError):
        parse_date_range("2024-01-16", "2024-01-15")

    # Train/test split boundary: late-day sub-minute rows stay in train; test_start excluded
    idx = pd.DatetimeIndex(
        [
            "2024-01-15 23:58:00",
            "2024-01-15 23:59:30",
            "2024-01-15 23:59:59.500000",
            "2024-01-16 00:00:00",
        ]
    )
    train_mask = (idx >= s_str) & (idx <= e_str)
    assert train_mask.tolist() == [True, True, True, False]
    assert pd.Timestamp("2024-01-16 00:00:00") > e_str


def test_non_utc_offset_converts_to_utc_naive() -> None:
    """Verify non-UTC timezone offsets convert to UTC before dropping tzinfo."""
    # East Africa Time (+03:00) midnight converts to previous day 21:00 UTC-naive
    ts_eat = parse_date("2024-01-01T00:00:00+03:00")
    assert ts_eat == pd.Timestamp("2023-12-31 21:00:00")
    assert ts_eat.tzinfo is None

    # Negative UTC offset (-05:00) converts forward to UTC-naive
    ts_est = parse_date("2024-01-01T12:00:00-05:00")
    assert ts_est == pd.Timestamp("2024-01-01 17:00:00")
    assert ts_est.tzinfo is None

    # Named IANA timezone pandas Timestamp converts to UTC-naive
    ts_nairobi = parse_date(pd.Timestamp("2024-06-15 03:30:00", tz="Africa/Nairobi"))
    assert ts_nairobi == pd.Timestamp("2024-06-15 00:30:00")
    assert ts_nairobi.tzinfo is None

    # UTC-aware timestamp converts cleanly without shift
    ts_utc = parse_date("2024-03-01T06:00:00Z")
    assert ts_utc == pd.Timestamp("2024-03-01 06:00:00")
    assert ts_utc.tzinfo is None

    # parse_date_range preserves UTC conversion for offset-aware bounds
    s_off, e_off = parse_date_range("2024-01-01T03:00:00+03:00", "2024-01-01T09:00:00+03:00")
    assert s_off == pd.Timestamp("2024-01-01 00:00:00")
    assert e_off == pd.Timestamp("2024-01-01 06:00:00")
    assert s_off.tzinfo is None and e_off.tzinfo is None


def test_cds_earthdata_hf_credential_precedence_and_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify credential aliases, file discovery, local-before-Colab, and inspect_status."""
    _clear_credential_env(monkeypatch, tmp_path)

    # 1. Missing credentials -> inspect_status reports available=False for every service
    empty_status = CredentialsManager.inspect_status()
    assert empty_status["TAHMO DataHub"]["available"] is False
    assert empty_status["Copernicus CDS"]["available"] is False
    assert empty_status["NASA Earthdata"]["available"] is False
    assert empty_status["HuggingFace Hub"]["available"] is False

    # 2. CDS aliases: CDSAPI_KEY, CDS_API_KEY, CDS_KEY and URL aliases
    for key_var, url_var in (
        ("CDSAPI_KEY", "CDSAPI_URL"),
        ("CDS_API_KEY", "CDS_API_URL"),
        ("CDS_KEY", "CDS_URL"),
    ):
        _clear_credential_env(monkeypatch, tmp_path)
        monkeypatch.setenv(key_var, f"val_{key_var}")
        creds_default_url = CredentialsManager.get_cds_credentials()
        assert creds_default_url == {"url": DEFAULT_CDS_URL, "key": f"val_{key_var}"}
        assert get_cds_api_key() == f"val_{key_var}"

        monkeypatch.setenv(url_var, f"https://{url_var.lower()}.example.org/api")
        creds_custom_url = CredentialsManager.get_cds_credentials()
        assert creds_custom_url["url"] == f"https://{url_var.lower()}.example.org/api"

    # 3. CDS env_file forwarding through get_credentials("cds", env_file=...) and CDSAPI_RC
    _clear_credential_env(monkeypatch, tmp_path)
    cds_env = tmp_path / "cds_custom.env"
    cds_env.write_text("CDS_KEY=env_file_cds_key\nCDS_URL=https://env.cds.test/api\n", encoding="utf-8")
    via_unified = get_credentials("cds", env_file=cds_env)
    assert via_unified == {"url": "https://env.cds.test/api", "key": "env_file_cds_key"}
    assert CredentialsManager.inspect_status(env_file=cds_env)["Copernicus CDS"]["available"] is True

    rc_custom = tmp_path / "custom_cdsapirc"
    rc_custom.write_text("url: https://rc.cds.test/api\nkey: rc_env_key\n", encoding="utf-8")
    monkeypatch.setenv("CDSAPI_RC", str(rc_custom))
    assert CredentialsManager.get_cds_credentials() == {
        "url": "https://rc.cds.test/api",
        "key": "rc_env_key",
    }

    # 4. Earthdata $NETRC, ~/.netrc, and %USERPROFILE%\_netrc support
    _clear_credential_env(monkeypatch, tmp_path)
    custom_netrc = tmp_path / "my_custom_netrc"
    custom_netrc.write_text(
        "machine urs.earthdata.nasa.gov login netrc_env_user password netrc_env_pass\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NETRC", str(custom_netrc))
    ed_netrc = CredentialsManager.get_earthdata_credentials()
    assert ed_netrc == {"username": "netrc_env_user", "password": "netrc_env_pass"}

    # Windows %USERPROFILE%\_netrc discovery when $NETRC and ~/.netrc are absent
    _clear_credential_env(monkeypatch, tmp_path)
    win_profile = tmp_path / "win_profile"
    win_profile.mkdir()
    (win_profile / "_netrc").write_text(
        "machine urs.earthdata.nasa.gov login win_user password win_pass\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("USERPROFILE", str(win_profile))
    ed_win = CredentialsManager.get_earthdata_credentials()
    assert ed_win == {"username": "win_user", "password": "win_pass"}

    # 5. Local files are probed strictly BEFORE Colab userdata; Colab errors log warnings
    class _NotebookAccessError(Exception):
        pass

    class _SecretNotFoundError(Exception):
        pass

    mock_userdata = MagicMock()
    mock_userdata.get.side_effect = _NotebookAccessError("Colab secret access denied")
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = mock_userdata
    fake_google.colab = fake_colab

    with patch.dict(sys.modules, {"google": fake_google, "google.colab": fake_colab}):
        # Local %USERPROFILE%\_netrc succeeds without ever touching Colab userdata
        ed_local = CredentialsManager.get_earthdata_credentials()
        assert ed_local["username"] == "win_user"
        assert mock_userdata.get.call_count == 0

        # When local files are absent, Colab userdata is probed and NotebookAccessError logs a warning
        _clear_credential_env(monkeypatch, tmp_path)
        with caplog.at_level(logging.WARNING, logger="MasharikiWeather.Extract.Credentials"):
            with pytest.raises(CredentialsError):
                CredentialsManager.get_cds_credentials()
        assert mock_userdata.get.call_count > 0
        assert any("NotebookAccessError" in rec.message for rec in caplog.records)

        # SecretNotFoundError also logs a warning
        caplog.clear()
        mock_userdata.get.side_effect = _SecretNotFoundError("Secret not configured")
        with caplog.at_level(logging.WARNING, logger="MasharikiWeather.Extract.Credentials"):
            assert get_hf_token() is None
        assert any("SecretNotFoundError" in rec.message for rec in caplog.records)

        # When Colab userdata returns a token and local sources are absent, get_hf_token finds it
        mock_userdata.get.side_effect = lambda k: "hf_colab_tok" if k == "HF_TOKEN" else None
        assert get_hf_token() == "hf_colab_tok"

    # 6. HuggingFace token precedence: env > .env > HF_HOME/token > ~/.cache/huggingface/token
    _clear_credential_env(monkeypatch, tmp_path)
    default_hf_tok = Path.home() / ".cache" / "huggingface" / "token"
    default_hf_tok.parent.mkdir(parents=True, exist_ok=True)
    default_hf_tok.write_text("hf_default_cache_tok\n", encoding="utf-8")
    assert get_hf_token() == "hf_default_cache_tok"
    assert CredentialsManager.inspect_status()["HuggingFace Hub"]["available"] is True

    hf_home = tmp_path / "custom_hf_home"
    hf_home.mkdir()
    (hf_home / "token").write_text("hf_home_tok\n", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert get_hf_token() == "hf_home_tok"

    hf_env = tmp_path / "hf.env"
    hf_env.write_text("HUGGINGFACE_HUB_TOKEN=hf_dotenv_tok\n", encoding="utf-8")
    assert get_hf_token(env_file=hf_env) == "hf_dotenv_tok"

    monkeypatch.setenv("HF_TOKEN", "hf_env_var_tok")
    assert get_hf_token(env_file=hf_env) == "hf_env_var_tok"


def test_env_file_precedence_paired_secrets_and_no_ke_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify dotenv parsing, explicit env_file precedence, paired secrets, and no hardcoded paths."""
    _clear_credential_env(monkeypatch, tmp_path)

    # 1. dotenv_values parsing handles export prefix, quotes, and inline # comments
    env_file = tmp_path / "parsed.env"
    env_file.write_text(
        (
            "# Full-line comment\n"
            'export TAHMO_API_KEY="key_with_quotes" # inline comment\n'
            "TAHMO_API_SECRET=plain_secret # trailing comment\n"
            'QUOTED_HASH="keep#hash"\n'
            "SINGLE_QUOTED='single_val'\n"
        ),
        encoding="utf-8",
    )
    parsed = _parse_env_file(env_file)
    assert parsed["TAHMO_API_KEY"] == "key_with_quotes"
    assert parsed["TAHMO_API_SECRET"] == "plain_secret"
    assert parsed["QUOTED_HASH"] == "keep#hash"
    assert parsed["SINGLE_QUOTED"] == "single_val"

    # 2. Explicit env_file strictly takes precedence AHEAD of TAHMO_ENV_FILE
    explicit_env = tmp_path / "explicit.env"
    explicit_env.write_text("TAHMO_API_KEY=explicit_k\nTAHMO_API_SECRET=explicit_s\n", encoding="utf-8")
    env_var_file = tmp_path / "from_env_var.env"
    env_var_file.write_text("TAHMO_API_KEY=envvar_k\nTAHMO_API_SECRET=envvar_s\n", encoding="utf-8")
    monkeypatch.setenv("TAHMO_ENV_FILE", str(env_var_file))

    creds_explicit = CredentialsManager.get_tahmo_credentials(env_file=explicit_env)
    assert creds_explicit == {"api_key": "explicit_k", "api_secret": "explicit_s"}

    # Without explicit env_file, TAHMO_ENV_FILE is used
    creds_envvar = CredentialsManager.get_tahmo_credentials()
    assert creds_envvar == {"api_key": "envvar_k", "api_secret": "envvar_s"}

    # 3. Paired secrets: never mix key from one source with secret from another
    _clear_credential_env(monkeypatch, tmp_path)
    file_only_key = tmp_path / "only_key.env"
    file_only_key.write_text("TAHMO_API_KEY=file_a_key\n", encoding="utf-8")
    file_only_secret = tmp_path / "only_secret.env"
    file_only_secret.write_text("TAHMO_API_SECRET=file_b_secret\n", encoding="utf-8")

    # Key in explicit env_file + secret in TAHMO_ENV_FILE must NOT be mixed
    monkeypatch.setenv("TAHMO_ENV_FILE", str(file_only_secret))
    with pytest.raises(CredentialsError):
        CredentialsManager.get_tahmo_credentials(env_file=file_only_key)

    # Key in os.environ + secret in .env must NOT be mixed
    _clear_credential_env(monkeypatch, tmp_path)
    monkeypatch.setenv("TAHMO_API_KEY", "env_half_key")
    with pytest.raises(CredentialsError):
        CredentialsManager.get_tahmo_credentials(env_file=file_only_secret)

    # Partial direct argument must NOT mix with .env secret
    _clear_credential_env(monkeypatch, tmp_path)
    with pytest.raises(CredentialsError):
        CredentialsManager.get_tahmo_credentials(api_key="direct_only_key", env_file=file_only_secret)

    # Same-source complete pair in fallback file succeeds even when env only has half
    monkeypatch.setenv("TAHMO_API_KEY", "orphan_env_key")
    creds_paired = CredentialsManager.get_tahmo_credentials(env_file=explicit_env)
    assert creds_paired == {"api_key": "explicit_k", "api_secret": "explicit_s"}

    # 4. No hardcoded sibling-repo paths in candidate .env paths
    candidates = CredentialsManager._get_candidate_env_paths(env_file=explicit_env)
    assert all("ai4weather" not in str(p).lower() for p in candidates)

    # 5. Unknown station country defaults to None (never "KE") in MetadataCatalogWriter
    from masharikiweather.extract.apis.storage import MetadataCatalogWriter

    inst_df = pd.DataFrame(
        [{"station_id": "ST001", "latitude": 1.0, "longitude": 36.0}]
    )
    out_dir = tmp_path / "meta_out"
    writer = MetadataCatalogWriter(root_dir=out_dir)
    inst_path = writer.write_installation(
        source_key="test_source",
        stations_df=inst_df,
    )
    loaded_inst = pd.read_parquet(inst_path)
    assert "country" in loaded_inst.columns
    country_val = loaded_inst["country"].iloc[0]
    assert country_val is None or pd.isna(country_val)
    assert country_val != "KE"
