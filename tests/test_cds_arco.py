"""
Tests for Copernicus CDS ARCO (Analysis-Ready Cloud-Optimized) ERA5 Zarr backend.

Validates:
1. Query-Aware Routing Matrix mapping exact surface, wave, and pressure level URLs.
2. Spatial-area vs temporal-span chunking inference (geoChunked vs timeChunked).
3. Manual chunking override via chunking="geo" or chunking="time".
4. Obstore HTTPStore + ObjectStore connection with Bearer authorization and timeout.
5. Variable validation (rejecting all-missing variables instead of full-store download).
6. Mixed-resolution wave + surface/pressure rejection and explicit regrid_wave=True.
7. Extra dimension (number, expver) transposition and retry backoff resilience.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.pipelines import extract_gridded, pull_gridded_data
from masharikiweather.extract.apis.base import (
    AFRICA_BBOX,
    SpatialBoundingBox,
    VariableNotAvailableError,
)
from masharikiweather.extract.apis.credentials import get_cds_api_key
from masharikiweather.extract.apis.era5 import (
    DEFAULT_CDS_ARCO_PL_GEO_URL,
    DEFAULT_CDS_ARCO_PL_TIME_URL,
    DEFAULT_CDS_ARCO_SFC_GEO_URL,
    DEFAULT_CDS_ARCO_SFC_TIME_URL,
    DEFAULT_CDS_ARCO_WAV_GEO_URL,
    DEFAULT_CDS_ARCO_WAV_TIME_URL,
    ECMWF_CDS_ARCO_URLS,
    ERA5Extractor,
    resolve_cds_arco_url,
)


# ==============================================================================
# 1. Exact CADL URL Matrix Verification
# ==============================================================================


def test_ecmwf_cds_arco_urls_exact_matrix() -> None:
    """Verify exact CADL ARCO URLs for surface, wave, and pressure level stores."""
    assert ECMWF_CDS_ARCO_URLS["sfc"]["geo"] == (
        "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr"
    )
    assert ECMWF_CDS_ARCO_URLS["sfc"]["time"] == (
        "https://arco.datastores.ecmwf.int/cadl-arco-time-002/arco/reanalysis_era5_single_levels/sfc/timeChunked.zarr"
    )

    assert ECMWF_CDS_ARCO_URLS["wav"]["geo"] == (
        "https://arco.datastores.ecmwf.int/cadl-arco-geo-003/arco/reanalysis_era5_single_levels/wav/geoChunked.zarr"
    )
    assert ECMWF_CDS_ARCO_URLS["wav"]["time"] == (
        "https://arco.datastores.ecmwf.int/cadl-arco-time-003/arco/reanalysis_era5_single_levels/wav/timeChunked.zarr"
    )

    assert ECMWF_CDS_ARCO_URLS["pl"]["geo"] == (
        "https://arco.datastores.ecmwf.int/cadl-arco-geo-048/arco/reanalysis_era5_pressure_levels/pl/geoChunked.zarr"
    )
    assert ECMWF_CDS_ARCO_URLS["pl"]["time"] == (
        "https://arco.datastores.ecmwf.int/cadl-arco-time-048/arco/reanalysis_era5_pressure_levels/pl/timeChunked.zarr"
    )


# ==============================================================================
# 2. Query-Aware Routing Matrix: Streams & Chunking Toggles
# ==============================================================================


def test_routing_matrix_stream_inference() -> None:
    """Verify variables and levels infer the correct stream (sfc, wav, pl)."""
    point_bbox = SpatialBoundingBox(lat_min=-1.28, lat_max=-1.28, lon_min=36.82, lon_max=36.82)

    url, stream, _ = resolve_cds_arco_url(
        variables=["2m_temperature", "total_precipitation"],
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream == "sfc"
    assert url == DEFAULT_CDS_ARCO_SFC_GEO_URL

    # Geopotential without levels routes to sfc (surface geopotential invariant)
    _, stream_z_sfc, _ = resolve_cds_arco_url(
        variables=["geopotential"],
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream_z_sfc == "sfc"

    # Geopotential with explicit pressure levels routes to pl
    _, stream_z_pl, _ = resolve_cds_arco_url(
        variables=["geopotential"],
        levels=[850, 500],
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream_z_pl == "pl"

    url_wav, stream_wav, _ = resolve_cds_arco_url(
        variables=["significant_height_of_combined_wind_waves_and_swell"],
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream_wav == "wav"
    assert url_wav == DEFAULT_CDS_ARCO_WAV_GEO_URL

    url_swh, stream_swh, _ = resolve_cds_arco_url(
        variables=["swh", "mwd"],
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream_swh == "wav"
    assert url_swh == DEFAULT_CDS_ARCO_WAV_GEO_URL

    url_pl, stream_pl, _ = resolve_cds_arco_url(
        variables=["temperature", "specific_humidity"],
        levels=[850, 500],
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream_pl == "pl"
    assert url_pl == DEFAULT_CDS_ARCO_PL_GEO_URL

    url_exp, stream_exp, _ = resolve_cds_arco_url(
        stream="wav",
        bbox=point_bbox,
        start_date="2023-01-01",
        end_date="2023-01-05",
    )
    assert stream_exp == "wav"
    assert url_exp == DEFAULT_CDS_ARCO_WAV_GEO_URL


def test_infer_chunking_routes_continental_requests_to_time_chunked() -> None:
    """
    Verify wide spatial domains (area_deg2 > 100.0) over <= 366 days route to
    'time' (timeChunked.zarr), while localized point/small-bbox queries route to 'geo'.
    """
    point_bbox = SpatialBoundingBox(lat_min=-1.28, lat_max=-1.28, lon_min=36.82, lon_max=36.82)
    small_bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=-1.0, lon_min=36.5, lon_max=37.0)
    wide_bbox = AFRICA_BBOX

    # Localized point and small bbox -> geoChunked even over multi-year spans
    url_pt, _, chunk_pt = resolve_cds_arco_url(
        stream="sfc",
        bbox=point_bbox,
        start_date="2020-01-01",
        end_date="2023-12-31",
    )
    assert chunk_pt == "geo"
    assert url_pt == DEFAULT_CDS_ARCO_SFC_GEO_URL

    url_sm, _, chunk_sm = resolve_cds_arco_url(
        stream="sfc",
        bbox=small_bbox,
        start_date="2023-01-01",
        end_date="2023-01-07",
    )
    assert chunk_sm == "geo"
    assert url_sm == DEFAULT_CDS_ARCO_SFC_GEO_URL

    # Single time stamp over wide spatial extent -> timeChunked
    url_time, _, chunk_time = resolve_cds_arco_url(
        stream="sfc",
        bbox=wide_bbox,
        start_date="2023-01-01 12:00:00",
        end_date="2023-01-01 12:00:00",
    )
    assert chunk_time == "time"
    assert url_time == DEFAULT_CDS_ARCO_SFC_TIME_URL

    # Multi-day / 1-month / 1-year continental request -> timeChunked
    url_cont_month, _, chunk_cont_month = resolve_cds_arco_url(
        stream="sfc",
        bbox=wide_bbox,
        start_date="2023-01-01",
        end_date="2023-01-31",
    )
    assert chunk_cont_month == "time"
    assert url_cont_month == DEFAULT_CDS_ARCO_SFC_TIME_URL

    url_wav_time, _, chunk_wav_time = resolve_cds_arco_url(
        stream="wav",
        bbox=wide_bbox,
        start_date="2023-01-01",
        end_date="2023-01-10",
    )
    assert chunk_wav_time == "time"
    assert url_wav_time == DEFAULT_CDS_ARCO_WAV_TIME_URL

    url_pl_time, _, chunk_pl_time = resolve_cds_arco_url(
        stream="pl",
        bbox=wide_bbox,
        start_date="2023-01-01",
        end_date="2023-03-01",
    )
    assert chunk_pl_time == "time"
    assert url_pl_time == DEFAULT_CDS_ARCO_PL_TIME_URL


def test_routing_matrix_manual_chunking_override() -> None:
    """Verify chunking='geo' or chunking='time' strictly overrides heuristics."""
    wide_bbox = AFRICA_BBOX
    point_bbox = SpatialBoundingBox(lat_min=-1.28, lat_max=-1.28, lon_min=36.82, lon_max=36.82)

    url_geo_forced, _, chunk_geo = resolve_cds_arco_url(
        stream="sfc",
        bbox=wide_bbox,
        start_date="2023-01-01 00:00:00",
        end_date="2023-01-01 00:00:00",
        chunking="geo",
    )
    assert chunk_geo == "geo"
    assert url_geo_forced == DEFAULT_CDS_ARCO_SFC_GEO_URL

    url_time_forced, _, chunk_time = resolve_cds_arco_url(
        stream="sfc",
        bbox=point_bbox,
        start_date="2023-01-01 00:00:00",
        end_date="2023-01-10 00:00:00",
        chunking="time",
    )
    assert chunk_time == "time"
    assert url_time_forced == DEFAULT_CDS_ARCO_SFC_TIME_URL


# ==============================================================================
# 3. Obstore HTTPStore, Variable Validation, & Mixed-Resolution Merge Tests
# ==============================================================================


def _ensure_obstore_mockable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight stub modules when obstore is absent so mock.patch works."""
    if importlib.util.find_spec("obstore") is None:
        fake_obstore = types.ModuleType("obstore")
        fake_store = types.ModuleType("obstore.store")
        fake_store.HTTPStore = object  # type: ignore[attr-defined]
        fake_obstore.store = fake_store  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "obstore", fake_obstore)
        monkeypatch.setitem(sys.modules, "obstore.store", fake_store)


def test_extract_cds_arco_slice_obstore_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CDS ARCO backend passes Authorization Bearer header, timeout, and chunks={}."""
    _ensure_obstore_mockable(monkeypatch)
    monkeypatch.setenv("CDSAPI_KEY", "cds-test-secret-bearer-key")

    mock_ds = xr.Dataset(
        data_vars={
            "t2m": (("time", "latitude", "longitude"), np.ones((2, 3, 3), dtype=np.float32) * 295.0),
        },
        coords={
            "time": pd.date_range("2023-01-01 00:00:00", periods=2, freq="1h"),
            "latitude": [-1.5, -1.25, -1.0],
            "longitude": [36.5, 36.75, 37.0],
        },
    )

    with patch("obstore.store.HTTPStore") as mock_http, \
         patch("zarr.storage.ObjectStore") as mock_obj, \
         patch("xarray.open_zarr", return_value=mock_ds) as mock_open:

        extractor = ERA5Extractor(use_cds_arco=True)
        box = SpatialBoundingBox(lat_min=-1.5, lat_max=-1.0, lon_min=36.5, lon_max=37.0)

        res = extractor.extract(
            bbox=box,
            start_date="2023-01-01 00:00:00",
            end_date="2023-01-01 01:00:00",
            variables=["2m_temperature"],
            save_zarr=False,
            use_cds_arco=True,
            chunking="geo",
        )

        mock_http.assert_called_once()
        target_url = mock_http.call_args[0][0]
        assert target_url == DEFAULT_CDS_ARCO_SFC_GEO_URL
        client_opts = mock_http.call_args[1]["client_options"]
        assert client_opts["default_headers"]["Authorization"] == "Bearer cds-test-secret-bearer-key"
        assert "timeout" in client_opts
        mock_obj.assert_called_once()
        assert mock_open.call_args[1]["chunks"] == {}

        assert isinstance(res, xr.Dataset)
        assert "lat" in res.coords
        assert "lon" in res.coords
        assert "time" in res.dims
        assert "2m_temperature" in res.data_vars
        # 295.0 K -> 21.85 degC
        np.testing.assert_allclose(res["2m_temperature"].values, 295.0 - 273.15, atol=1e-4)
        assert res["2m_temperature"].attrs["units"] == "degC"


def test_cds_arco_unknown_variable_raises_instead_of_full_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify _extract_single_cds_arco_store raises VariableNotAvailableError / ValueError
    when zero requested variables match ds.data_vars (instead of downloading all vars),
    and warns when variables are only partially missing.
    """
    _ensure_obstore_mockable(monkeypatch)
    monkeypatch.setenv("CDSAPI_KEY", "cds-test-secret-key")
    mock_ds = xr.Dataset(
        data_vars={
            "t2m": (("time", "latitude", "longitude"), np.ones((2, 2, 2), dtype=np.float32) * 295.0),
            "tp": (("time", "latitude", "longitude"), np.zeros((2, 2, 2), dtype=np.float32)),
        },
        coords={
            "time": pd.date_range("2023-01-01", periods=2, freq="1h"),
            "latitude": [0.0, 0.25],
            "longitude": [36.0, 36.25],
        },
    )

    with patch("obstore.store.HTTPStore"), \
         patch("zarr.storage.ObjectStore"), \
         patch("xarray.open_zarr", return_value=mock_ds):
        extractor = ERA5Extractor(output_dir=tmp_path, use_cds_arco=True)
        box = SpatialBoundingBox(lat_min=0.0, lat_max=0.25, lon_min=36.0, lon_max=36.25)

        # 1. None matched -> raises VariableNotAvailableError (subclass of ValueError)
        with pytest.raises(VariableNotAvailableError):
            extractor._extract_single_cds_arco_store(
                target_url=DEFAULT_CDS_ARCO_SFC_GEO_URL,
                bbox=box,
                start_date="2023-01-01",
                end_date="2023-01-01",
                variables=["relative_humidity"],
            )

        # 2. Partially missing -> warns and extracts matched subset only
        with pytest.warns(UserWarning, match="missing"):
            partial = extractor._extract_single_cds_arco_store(
                target_url=DEFAULT_CDS_ARCO_SFC_GEO_URL,
                bbox=box,
                start_date="2023-01-01",
                end_date="2023-01-01",
                variables=["2m_temperature", "relative_humidity"],
            )
        data_vars_only = [v for v in partial.data_vars if v != "spatial_ref"]
        assert data_vars_only == ["2m_temperature"]
        assert "total_precipitation" not in partial.data_vars
        assert "spatial_ref" in partial


def test_mixed_wave_surface_merge_and_extra_dims_transpose(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify:
    1. Mixed-resolution wav (0.5 deg) + sfc (0.25 deg) merges are rejected unless regrid_wave=True.
    2. Extra dimensions (number, expver) in ARCO datasets transpose cleanly without KeyError/ValueError.
    """
    _ensure_obstore_mockable(monkeypatch)
    monkeypatch.setenv("CDSAPI_KEY", "cds-test-secret-key")
    times = pd.date_range("2023-01-01 00:00:00", periods=2, freq="1h")

    sfc_ds = xr.Dataset(
        data_vars={
            "t2m": (("time", "latitude", "longitude"), np.ones((2, 3, 3), dtype=np.float32) * 298.15),
        },
        coords={
            "time": times,
            "latitude": [0.5, 0.25, 0.0],
            "longitude": [36.0, 36.25, 36.5],
        },
    )
    wav_ds = xr.Dataset(
        data_vars={
            "swh": (("time", "latitude", "longitude"), np.ones((2, 2, 2), dtype=np.float32) * 1.5),
        },
        coords={
            "time": times,
            "latitude": [0.5, 0.0],
            "longitude": [36.0, 36.5],
        },
    )

    def _fake_open_zarr(store_obj: object, **kwargs: object) -> xr.Dataset:
        # Alternate based on most recent HTTPStore URL call
        last_url = mock_http.call_args[0][0]
        if "/wav/" in last_url:
            return wav_ds
        return sfc_ds

    box = SpatialBoundingBox(lat_min=0.0, lat_max=0.5, lon_min=36.0, lon_max=36.5)

    with patch("obstore.store.HTTPStore") as mock_http, \
         patch("zarr.storage.ObjectStore"), \
         patch("xarray.open_zarr", side_effect=_fake_open_zarr):
        extractor = ERA5Extractor(output_dir=tmp_path, use_cds_arco=True)

        # Default regrid_wave=False rejects mixed-resolution merge
        with pytest.raises(ValueError, match="regrid_wave=True"):
            extractor.extract(
                start_date="2023-01-01",
                end_date="2023-01-01",
                bbox=box,
                variables=["2m_temperature", "swh"],
                save_zarr=False,
                use_cds_arco=True,
            )

        # Explicit regrid_wave=True interpolates wav onto 0.25 deg sfc grid with no NaNs
        merged = extractor.extract(
            start_date="2023-01-01",
            end_date="2023-01-01",
            bbox=box,
            variables=["2m_temperature", "swh"],
            save_zarr=False,
            use_cds_arco=True,
            regrid_wave=True,
        )
        assert isinstance(merged, xr.Dataset)
        assert "2m_temperature" in merged.data_vars
        assert "significant_height_of_combined_wind_waves_and_swell" in merged.data_vars
        assert merged.sizes["lat"] == 3
        assert merged.sizes["lon"] == 3
        assert not np.isnan(merged["significant_height_of_combined_wind_waves_and_swell"].values).any()

    # Verify extra dims ('number', 'expver') transpose cleanly in Google ARCO slice
    google_ds = xr.Dataset(
        data_vars={
            "2m_temperature": (
                ("number", "expver", "time", "latitude", "longitude"),
                np.ones((2, 2, 2, 2, 2), dtype=np.float32) * 295.15,
            ),
        },
        coords={
            "number": [0, 1],
            "expver": [1, 5],
            "time": times,
            "latitude": [0.25, 0.0],
            "longitude": [36.0, 36.25],
        },
    )
    extractor_g = ERA5Extractor(output_dir=tmp_path, use_google_arco=True)
    with patch.object(extractor_g, "_get_arco_dataset", return_value=google_ds):
        out_g = extractor_g._extract_google_arco_slice(
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=0.25, lon_min=36.0, lon_max=36.25),
            start_date="2023-01-01",
            end_date="2023-01-01",
            variables=["2m_temperature"],
        )
    assert list(out_g["2m_temperature"].dims) == ["time", "lat", "lon", "number"]
    assert "expver" not in out_g.dims


def test_cds_arco_retries_transient_remote_open_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify CDS ARCO remote store reads retry transient errors via retry_with_backoff."""
    _ensure_obstore_mockable(monkeypatch)
    monkeypatch.setenv("CDSAPI_KEY", "cds-test-secret-key")
    mock_ds = xr.Dataset(
        data_vars={"t2m": (("time", "latitude", "longitude"), np.ones((2, 2, 2), dtype=np.float32) * 295.0)},
        coords={
            "time": pd.date_range("2023-01-01", periods=2, freq="1h"),
            "latitude": [0.0, 0.25],
            "longitude": [36.0, 36.25],
        },
    )
    calls = {"n": 0}

    def _flaky_open(*args: object, **kwargs: object) -> xr.Dataset:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("transient 504 gateway timeout")
        return mock_ds

    with patch("obstore.store.HTTPStore"), \
         patch("zarr.storage.ObjectStore"), \
         patch("xarray.open_zarr", side_effect=_flaky_open), \
         patch("masharikiweather.extract.apis.resilience.time.sleep"):
        extractor = ERA5Extractor(output_dir=tmp_path, use_cds_arco=True, max_retries=2)
        res = extractor.extract(
            start_date="2023-01-01",
            end_date="2023-01-01",
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=0.25, lon_min=36.0, lon_max=36.25),
            variables=["2m_temperature"],
            save_zarr=False,
            use_cds_arco=True,
        )
    assert calls["n"] == 2
    assert "2m_temperature" in res.data_vars


# ==============================================================================
# 4. Live ECMWF ARCO Endpoint Connection Test
# ==============================================================================


@pytest.mark.integration
def test_live_ecmwf_cds_arco_obstore_connection() -> None:
    """
    Validates live obstore connection to ECMWF CADL ARCO Zarr store.
    Authenticates with CDSAPI_KEY and retrieves a real data slice.
    """
    try:
        key = get_cds_api_key()
    except Exception:
        pytest.skip("No CDS credentials found in environment or ~/.cdsapirc. Skipping live network test.")

    if not key:
        pytest.skip("CDSAPI_KEY is empty. Skipping live network test.")

    extractor = ERA5Extractor(use_cds_arco=True)
    box = SpatialBoundingBox(lat_min=-1.5, lat_max=-1.0, lon_min=36.5, lon_max=37.25)

    ds = extractor.extract(
        bbox=box,
        start_date="2023-01-01 00:00:00",
        end_date="2023-01-01 01:00:00",
        variables=["2m_temperature"],
        save_zarr=False,
        use_cds_arco=True,
        chunking="geo",
    )

    assert isinstance(ds, xr.Dataset)
    assert "2m_temperature" in ds.data_vars
    assert "lat" in ds.coords
    assert "lon" in ds.coords
    assert "time" in ds.dims

    vals = ds["2m_temperature"].compute().values
    assert vals.size > 0
    assert not np.isnan(vals).all()
    # Physical sanity check: harmonized 2m_temperature across Kenya in degC
    assert -10.0 < float(np.nanmean(vals)) < 55.0


# ==============================================================================
# 5. Dataset Interface Propagation Tests
# ==============================================================================


def test_extract_gridded_cds_arco_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify extract_gridded routes use_cds_arco=True and passes chunking parameter."""
    monkeypatch.setenv("CDSAPI_KEY", "cds-test-dummy-key")

    mock_slice = xr.Dataset(
        data_vars={"2m_temperature": (("time", "lat", "lon"), np.ones((2, 2, 2), dtype=np.float32) * 18.0)},
        coords={"time": pd.date_range("2023-01-01", periods=2, freq="1h"), "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )

    with patch.object(ERA5Extractor, "_extract_cds_arco_slice", return_value=mock_slice) as mock_arco:
        res = extract_gridded(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            bbox=[0.0, 36.0, 1.0, 37.0],
            variables=["2m_temperature"],
            output_dir=tmp_path / "era5_arco",
            save_zarr=False,
            use_cds_arco=True,
            chunking="time",
        )
        mock_arco.assert_called_once()
        call_kwargs = mock_arco.call_args[1]
        assert call_kwargs["chunking"] == "time"
        assert isinstance(res, xr.Dataset)


def test_pull_gridded_data_cds_arco_forwarding(tmp_path: Path) -> None:
    """Verify pull_gridded_data forwards use_cds_arco and chunking to extract_gridded."""
    with patch("masharikiweather.extract.pipelines.extract_gridded", return_value=xr.Dataset()) as mock_extract:
        pull_gridded_data(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path / "gridded",
            save_zarr=False,
            use_cds_arco=True,
            chunking="geo",
            stream="wav",
        )
        mock_extract.assert_called_once()
        kwargs = mock_extract.call_args[1]
        assert kwargs["use_cds_arco"] is True
        assert kwargs["chunking"] == "geo"
        assert kwargs["stream"] == "wav"


def test_extract_cds_arco_slice_missing_obstore_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify informative ImportError is raised when obstore is not installed."""
    monkeypatch.setenv("CDSAPI_KEY", "cds-test-dummy-key")
    monkeypatch.setitem(sys.modules, "obstore", None)
    monkeypatch.setitem(sys.modules, "obstore.store", None)

    extractor = ERA5Extractor(use_cds_arco=True)
    box = SpatialBoundingBox(lat_min=-1.0, lat_max=1.0, lon_min=36.0, lon_max=38.0)
    with pytest.raises(ImportError, match="obstore is required for CDS ARCO Zarr loading"):
        extractor.extract(
            bbox=box,
            start_date="2023-01-01",
            end_date="2023-01-02",
            variables=["2m_temperature"],
            save_zarr=False,
            use_cds_arco=True,
        )
