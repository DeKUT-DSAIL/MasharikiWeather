"""
Unit tests for the NASA GPM IMERG extraction and Zarr compilation module.

Covers CF time epoch decoding (V06 vs V07), HDF5 sentinel/negative masking and
attribute preservation, half-hourly rate-to-accumulation unit harmonization,
sub-month granule pre-filtering and temporal clipping, WGS 84 coordinate/CRS
normalization, tightened resume bbox tolerance, sub-daily Zarr resume, download
validation and explicit timeouts, unified V06/V07 strict variable resolution,
atomic Zarr compilation, and plugin registry integration.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pickle
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    AFRICA_BBOX,
    EAST_AFRICA_BBOX,
    KENYA_BBOX,
    BaseGriddedExtractor,
    SpatialBoundingBox,
    VariableNotAvailableError,
    validate_crs_compliance,
)
from masharikiweather.extract import extract_gridded
from masharikiweather.extract.apis.imerg import (
    DEFAULT_DOWNLOAD_MAX_THREADS,
    DEFAULT_MAX_CONCURRENT_YEARS,
    DEFAULT_ZARR_CHUNKS,
    IMERG_RESUME_BBOX_TOLERANCE_DEG,
    WEEKLY_ZARR_CHUNKS,
    IMERGExtractor,
    IMERGResult,
    _earthaccess_timeout_scope,
    _extract_imerg_year_subprocess,
    _parse_imerg_granule_timestamp,
    _read_hdf5_granule,
    allocate_imerg_year_budget,
    compute_imerg_compile_batch_size,
    harmonize_imerg_dataset,
    open_imerg_zarr,
    resolve_imerg_variables,
)
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.resilience import (
    ExtractionCache,
    atomic_write_zarr,
    earthaccess_timeout_scope,
    inspect_zarr_coverage,
)


def _write_synthetic_imerg_hdf5(
    path: Path,
    *,
    time_value: float,
    time_units: Optional[str] = "seconds since 1980-01-06 00:00:00Z",
    time_calendar: Optional[str] = None,
    lat: Optional[np.ndarray] = None,
    lon: Optional[np.ndarray] = None,
    var_name: str = "precipitation",
    data: Optional[np.ndarray] = None,
    var_attrs: Optional[Dict[str, Any]] = None,
    extra_vars: Optional[Dict[str, Tuple[np.ndarray, Dict[str, Any]]]] = None,
    lon_first: bool = True,
) -> Path:
    """Create a realistic synthetic IMERG HDF5 granule file on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lat_arr = np.asarray(lat if lat is not None else np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64))
    lon_arr = np.asarray(lon if lon is not None else np.array([35.5, 36.5, 37.5], dtype=np.float64))

    if data is None:
        shape = (1, len(lon_arr), len(lat_arr)) if lon_first else (1, len(lat_arr), len(lon_arr))
        payload = np.full(shape, 4.0, dtype=np.float32)
    else:
        payload = np.asarray(data, dtype=np.float32)

    with h5py.File(str(path), "w") as f:
        grid = f.create_group("Grid")
        ds_lat = grid.create_dataset("lat", data=lat_arr)
        ds_lat.attrs["units"] = "degrees_north"
        ds_lon = grid.create_dataset("lon", data=lon_arr)
        ds_lon.attrs["units"] = "degrees_east"

        ds_time = grid.create_dataset("time", data=np.array([time_value], dtype=np.float64))
        if time_units is not None:
            ds_time.attrs["units"] = time_units
        if time_calendar is not None:
            ds_time.attrs["calendar"] = time_calendar

        ds_var = grid.create_dataset(var_name, data=payload)
        default_attrs: Dict[str, Any] = {
            "units": "mm/hr",
            "_FillValue": np.float32(-9999.9),
            "long_name": "Merged satellite-gauge precipitation estimate",
        }
        if var_attrs:
            default_attrs.update(var_attrs)
        for k, v in default_attrs.items():
            if v is not None:
                ds_var.attrs[k] = v

        if extra_vars:
            for e_name, (e_data, e_attrs) in extra_vars.items():
                ds_extra = grid.create_dataset(e_name, data=e_data)
                for k, v in e_attrs.items():
                    ds_extra.attrs[k] = v

    return path


def test_imerg_plugin_registration_and_base_class(tmp_path: Path) -> None:
    """Verify IMERGExtractor subclasses BaseGriddedExtractor and registers via SourceRegistry."""
    assert issubclass(IMERGExtractor, BaseGriddedExtractor)
    spec = SourceRegistry.get("imerg")
    assert spec.name == "imerg"
    assert spec.modality == "gridded"
    assert SourceRegistry.resolve_extractor_class("imerg") is IMERGExtractor

    ext = IMERGExtractor(output_dir=tmp_path / "imerg_out")
    assert ext.modality == "gridded"
    assert hasattr(ext, "slice_bbox")
    assert hasattr(ext, "validate_dataset")


def test_imerg_hdf5_v06_and_v07_cf_time_epochs(tmp_path: Path) -> None:
    """Verify CF units and calendar decoding for V06 (1970), V07 (1980), and absent-units fallback."""
    target_dt = pd.Timestamp("2023-03-15 12:30:00")

    # 1. V06 epoch: seconds since 1970-01-01
    v06_seconds = (target_dt - pd.Timestamp("1970-01-01 00:00:00")).total_seconds()
    p_v06 = _write_synthetic_imerg_hdf5(
        tmp_path / "v06.HDF5",
        time_value=v06_seconds,
        time_units="seconds since 1970-01-01 00:00:00Z",
        var_name="precipitationCal",
    )
    ds_v06 = _read_hdf5_granule(p_v06)
    assert pd.Timestamp(ds_v06.time.values[0]) == target_dt
    ds_v06.close()

    # 2. V07 epoch: seconds since 1980-01-06
    v07_seconds = (target_dt - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
    p_v07 = _write_synthetic_imerg_hdf5(
        tmp_path / "v07.HDF5",
        time_value=v07_seconds,
        time_units="seconds since 1980-01-06 00:00:00.0 UTC",
        time_calendar="standard",
        var_name="precipitation",
    )
    ds_v07 = _read_hdf5_granule(p_v07)
    assert pd.Timestamp(ds_v07.time.values[0]) == target_dt
    ds_v07.close()

    # 3. Minutes unit with non-epoch origin
    p_mins = _write_synthetic_imerg_hdf5(
        tmp_path / "mins.HDF5",
        time_value=750.0,
        time_units="minutes since 2023-03-15 00:00:00",
        var_name="precipitation",
    )
    ds_mins = _read_hdf5_granule(p_mins)
    assert pd.Timestamp(ds_mins.time.values[0]) == target_dt
    ds_mins.close()

    # 4. Fallback to 1980-01-06 only when units attribute is absent
    p_fallback = _write_synthetic_imerg_hdf5(
        tmp_path / "fallback.HDF5",
        time_value=v07_seconds,
        time_units=None,
        var_name="precipitation",
    )
    ds_fallback = _read_hdf5_granule(p_fallback)
    assert pd.Timestamp(ds_fallback.time.values[0]) == target_dt
    ds_fallback.close()


def test_imerg_hdf5_masks_fill_value_and_preserves_attrs(tmp_path: Path) -> None:
    """Verify _FillValue, custom missing_value, and negative rates become NaN while preserving attrs."""
    arr = np.array(
        [[[4.0, -9999.9, -8888.0, -0.25], [8.0, 0.0, -9999.0, 2.5], [1.0, 2.0, 3.0, 4.0]]],
        dtype=np.float32,
    )
    p = _write_synthetic_imerg_hdf5(
        tmp_path / "masked.HDF5",
        time_value=0.0,
        lat=np.array([-1.0, 0.0, 1.0], dtype=np.float64),
        lon=np.array([35.0, 36.0, 37.0, 38.0], dtype=np.float64),
        var_name="precipitationCal",
        data=arr,
        lon_first=False,
        var_attrs={
            "units": "mm/hr",
            "_FillValue": np.float32(-9999.9),
            "CodeMissingValue": "-8888.0",
            "long_name": "Calibrated precipitation rate",
            "custom_tag": "imerg_v06_test",
        },
    )

    ds = _read_hdf5_granule(p)
    vals = ds["precipitationCal"].values[0]
    assert np.isnan(vals[0, 1])  # -9999.9
    assert np.isnan(vals[0, 2])  # -8888.0
    assert np.isnan(vals[0, 3])  # negative unphysical rate
    assert np.isnan(vals[1, 2])  # -9999.0
    assert vals[0, 0] == pytest.approx(4.0)
    assert vals[1, 0] == pytest.approx(8.0)
    assert vals[1, 1] == pytest.approx(0.0)
    assert ds["precipitationCal"].attrs["units"] == "mm/hr"
    assert ds["precipitationCal"].attrs["long_name"] == "Calibrated precipitation rate"
    assert ds["precipitationCal"].attrs["custom_tag"] == "imerg_v06_test"
    ds.close()


def test_imerg_unit_harmonization_depth_vs_rate(tmp_path: Path) -> None:
    """Verify mm/hr -> mm/30min (* 0.5) for total_precipitation and retention of precipitation_rate."""
    raw_arr = np.full((1, 3, 4), 6.0, dtype=np.float32)
    p = _write_synthetic_imerg_hdf5(
        tmp_path / "units.HDF5",
        time_value=0.0,
        var_name="precipitation",
        data=raw_arr,
        var_attrs={"units": "mm/hr", "_FillValue": np.float32(-9999.9)},
    )

    # 1. Alias mapped to total_precipitation converts 6.0 mm/hr -> 3.0 mm
    ds_depth = _read_hdf5_granule(p, variables=["total_precipitation"], harmonize=True)
    assert "total_precipitation" in ds_depth.data_vars
    assert ds_depth["total_precipitation"].attrs["units"] == "mm"
    np.testing.assert_allclose(ds_depth["total_precipitation"].values, 3.0, atol=1e-6)
    ds_depth.close()

    # 2. Retaining distinct precipitation_rate preserves 6.0 mm h-1
    ds_rate = _read_hdf5_granule(p, variables=["precipitation_rate"], harmonize=True)
    assert "precipitation_rate" in ds_rate.data_vars
    assert ds_rate["precipitation_rate"].attrs["units"] == "mm h-1"
    np.testing.assert_allclose(ds_rate["precipitation_rate"].values, 6.0, atol=1e-6)
    ds_rate.close()

    # 3. Requesting both in one call yields 3.0 mm and 6.0 mm h-1 side by side
    ds_both = _read_hdf5_granule(
        p,
        variables=["total_precipitation", "precipitation_rate"],
        harmonize=True,
    )
    assert ds_both["total_precipitation"].attrs["units"] == "mm"
    assert ds_both["precipitation_rate"].attrs["units"] == "mm h-1"
    np.testing.assert_allclose(ds_both["total_precipitation"].values, 3.0, atol=1e-6)
    np.testing.assert_allclose(ds_both["precipitation_rate"].values, 6.0, atol=1e-6)
    ds_both.close()

    # 4. harmonize_imerg_dataset converts raw precipitationCal -> total_precipitation (* 0.5)
    ds_raw = _read_hdf5_granule(p, harmonize=False)
    ds_harm = harmonize_imerg_dataset(ds_raw, to_canonical=True)
    assert "total_precipitation" in ds_harm.data_vars
    assert ds_harm["total_precipitation"].attrs["units"] == "mm"
    np.testing.assert_allclose(ds_harm["total_precipitation"].values, 3.0, atol=1e-6)
    ds_raw.close()
    ds_harm.close()


def test_imerg_submonth_clipping_in_open_and_zarr(tmp_path: Path) -> None:
    """Verify sub-month HDF5 glob pre-filtering and time clipping in IMERGResult.open and Zarr."""
    bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)
    raw_dir = tmp_path / "raw" / "GPM_3IMERGHH" / "2023" / "01"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create 5 granules across January 2023: Jan 05, Jan 10 (00:00 & 23:30), Jan 11 (12:00), Jan 20
    granule_specs = [
        ("3B-HHR.MS.MRG.3IMERG.20230105-S000000-E002959.0000.V07B.HDF5", pd.Timestamp("2023-01-05 00:00:00")),
        ("3B-HHR.MS.MRG.3IMERG.20230110-S000000-E002959.0000.V07B.HDF5", pd.Timestamp("2023-01-10 00:00:00")),
        ("3B-HHR.MS.MRG.3IMERG.20230110-S233000-E235959.1410.V07B.HDF5", pd.Timestamp("2023-01-10 23:30:00")),
        ("3B-HHR.MS.MRG.3IMERG.20230111-S120000-E122959.0720.V07B.HDF5", pd.Timestamp("2023-01-11 12:00:00")),
        ("3B-HHR.MS.MRG.3IMERG.20230120-S000000-E002959.0000.V07B.HDF5", pd.Timestamp("2023-01-20 00:00:00")),
    ]
    all_paths: List[str] = []
    for fname, ts in granule_specs:
        secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
        fp = _write_synthetic_imerg_hdf5(raw_dir / fname, time_value=secs, var_name="precipitation")
        all_paths.append(str(fp))

    assert _parse_imerg_granule_timestamp(all_paths[2]) == pd.Timestamp("2023-01-10 23:30:00")

    # 1. IMERGResult.open() clips candidate files strictly to [2023-01-10 00:00, 2023-01-11 23:59:59]
    res_hdf5 = IMERGResult(
        start_date=datetime(2023, 1, 10, 0, 0, 0),
        end_date=datetime(2023, 1, 11, 23, 59, 59, 999999),
        bbox=bbox,
        dataset_name="GPM_3IMERGHH",
        raw_dir=tmp_path / "raw",
        files=all_paths,
    )
    ds_open = res_hdf5.open()
    open_times = [pd.Timestamp(t) for t in ds_open.time.values]
    assert open_times == [
        pd.Timestamp("2023-01-10 00:00:00"),
        pd.Timestamp("2023-01-10 23:30:00"),
        pd.Timestamp("2023-01-11 12:00:00"),
    ]
    ds_open.close()

    # 2. Zarr compilation via extract() pre-filters raw_dir/*.HDF5 and clips to date-only inclusive end_date
    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p")
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=["g1", "g2", "g3"]), \
         patch("earthaccess.download", return_value=all_paths[1:4]):
        mock_login.return_value.authenticated = True
        res_zarr = ext.extract(
            start_date="2023-01-10",
            end_date="2023-01-11",
            bbox=bbox,
            convert_to_zarr=True,
        )

    assert res_zarr.ok
    ds_zarr = res_zarr.open()
    zarr_times = [pd.Timestamp(t) for t in ds_zarr.time.values]
    assert zarr_times == [
        pd.Timestamp("2023-01-10 00:00:00"),
        pd.Timestamp("2023-01-10 23:30:00"),
        pd.Timestamp("2023-01-11 12:00:00"),
    ]
    ds_zarr.close()


def test_imerg_resume_bbox_tolerance_and_coord_order(tmp_path: Path) -> None:
    """Verify 0.06 deg resume bbox tolerance, descending/0-360 coord normalization, and CRS."""
    assert IMERG_RESUME_BBOX_TOLERANCE_DEG == pytest.approx(0.06)

    # Descending latitudes and [0, 360) longitudes crossing prime meridian (West Africa)
    lat_desc = np.array([15.0, 10.0, 5.0, 0.0, -5.0], dtype=np.float64)
    lon_0_360 = np.array([0.0, 10.0, 20.0, 345.0, 355.0], dtype=np.float64)  # wraps to [-15, -5, 0, 10, 20]
    raw_arr = np.arange(25, dtype=np.float32).reshape(1, 5, 5)
    p = _write_synthetic_imerg_hdf5(
        tmp_path / "coords.HDF5",
        time_value=0.0,
        lat=lat_desc,
        lon=lon_0_360,
        var_name="precipitation",
        data=raw_arr,
        lon_first=False,
    )

    west_africa_box = SpatialBoundingBox(lat_min=-5.0, lat_max=15.0, lon_min=-15.0, lon_max=20.0)
    ds = _read_hdf5_granule(p, bbox=west_africa_box)

    assert list(ds.lat.values) == [-5.0, 0.0, 5.0, 10.0, 15.0]
    assert list(ds.lon.values) == [-15.0, -5.0, 0.0, 10.0, 20.0]
    assert bool(np.all(np.diff(ds.lat.values) > 0))
    assert bool(np.all(np.diff(ds.lon.values) > 0))

    crs_res = validate_crs_compliance(ds, strict=True)
    assert crs_res.is_compliant
    assert crs_res.epsg_code == 4326
    ds.close()

    # Resume bbox tolerance: store covers [0.0, 1.0] x [36.0, 37.0]
    # Request [-0.08, 1.08] x [36.0, 37.0] exceeds 0.06 deg tolerance -> must rebuild (not skip)
    zarr_dir = tmp_path / "zarr"
    zarr_dir.mkdir(parents=True, exist_ok=True)
    times = pd.date_range("2023-02-01 00:00", periods=48, freq="30min")
    ds_existing = xr.Dataset(
        {"precipitation": (("time", "lat", "lon"), np.ones((48, 2, 2), dtype=np.float32))},
        coords={"time": times, "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )
    atomic_write_zarr(ds_existing, zarr_dir / "2023.zarr")

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p")
    searched_calls: List[Dict[str, Any]] = []
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data") as mock_search:
        mock_login.return_value.authenticated = True
        mock_search.side_effect = lambda **kw: searched_calls.append(kw) or []

        # Within 0.06 deg (0.02 deg wider) -> skipped download!
        ext.extract(
            start_date="2023-02-01",
            end_date="2023-02-01",
            bbox=SpatialBoundingBox(lat_min=-0.02, lat_max=1.02, lon_min=35.98, lon_max=37.02),
            resume=True,
            convert_to_zarr=True,
        )
        assert len(searched_calls) == 0

        # Beyond 0.06 deg (0.08 deg wider) -> triggers rebuild and search!
        ext.extract(
            start_date="2023-02-01",
            end_date="2023-02-01",
            bbox=SpatialBoundingBox(lat_min=-0.08, lat_max=1.08, lon_min=36.0, lon_max=37.0),
            resume=True,
            convert_to_zarr=True,
        )
        assert len(searched_calls) == 1


def test_imerg_rejects_partial_or_corrupt_download_from_cache(tmp_path: Path) -> None:
    """Verify count/size/h5py validation rejects corrupt batches before cache.save_bytes and injects HTTP timeout."""
    bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)
    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", timeout=17.5)

    # 1. Partial download count (requested 2 granules, returned 1)
    good_h5 = _write_synthetic_imerg_hdf5(tmp_path / "good.HDF5", time_value=0.0)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=["g1", "g2"]), \
         patch("earthaccess.download", return_value=[str(good_h5)]), \
         patch("time.sleep"):
        mock_login.return_value.authenticated = True
        res_partial = ext.extract(
            start_date="2023-04-01",
            end_date="2023-04-01",
            bbox=bbox,
            convert_to_zarr=False,
            keep_cache=True,
        )
    assert not res_partial.ok
    assert "2023-04" in res_partial.failed_months

    # 2. Corrupt HTML error payload disguised as .HDF5 -> unlinked and marked failed (not saved in cache)
    corrupt_dir = tmp_path / "corrupt_dl"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    html_file = corrupt_dir / "bad.HDF5"
    html_file.write_text("<html><body>503 Service Unavailable</body></html>", encoding="utf-8")

    ext2 = IMERGExtractor(output_dir=tmp_path / "run2", username="u", password="p", timeout=12.0)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=["g1"]), \
         patch("earthaccess.download", return_value=[str(html_file)]), \
         patch("time.sleep"):
        mock_login.return_value.authenticated = True
        res_corrupt = ext2.extract(
            start_date="2023-05-01",
            end_date="2023-05-01",
            bbox=bbox,
            convert_to_zarr=False,
            keep_cache=True,
        )

    assert not res_corrupt.ok
    assert "2023-05" in res_corrupt.failed_months
    assert not html_file.exists()

    cache_check = ExtractionCache(
        tmp_path / "run2",
        source="imerg",
        request_params={
            "start_date": "2023-05-01T00:00:00",
            "end_date": "2023-05-01T23:59:59.999999",
            "bbox": bbox,
            "variables": None,
            "dataset_name": "GPM_3IMERGHH",
            "version": "07",
            "harmonize": False,
            "save_zarr": False,
        },
        resume=True,
    )
    assert cache_check.get_status("2023_05") == "failed"
    assert not cache_check.is_done("2023_05")

    # 3. Verify imerg uses shared thread-safe earthaccess_timeout_scope from resilience.py
    import requests

    assert _earthaccess_timeout_scope is earthaccess_timeout_scope
    observed_timeouts: List[Any] = []
    orig_req = requests.Session.request
    try:
        def _spy_request(self_sess: requests.Session, method: str, url: str, **kwargs: Any) -> Any:
            observed_timeouts.append(kwargs.get("timeout"))
            return "ok"

        requests.Session.request = _spy_request  # type: ignore[method-assign]
        with earthaccess_timeout_scope(25.0):
            sess = requests.Session()
            sess.request("GET", "https://example.org")
            sess.request("GET", "https://example.org", timeout=5.0)
    finally:
        requests.Session.request = orig_req  # type: ignore[method-assign]

    assert observed_timeouts == [25.0, 5.0]


def test_imerg_v06_v07_variable_resolution_and_strict_all_vars(tmp_path: Path) -> None:
    """Verify V06/V07 alias resolution and strict failure when any requested variable is missing."""
    # 1. Resolve V06 and V07 interchangeably
    assert resolve_imerg_variables(["precipitationCal", "imerg_rate"], ["precipitation"]) == ["precipitation"]
    assert resolve_imerg_variables(["precipitation", "tp"], ["precipitationCal"]) == ["precipitationCal"]

    # 2. Require ALL requested variables to resolve when strict=True
    with pytest.raises(VariableNotAvailableError):
        resolve_imerg_variables(["precipitation", "missing_var"], ["precipitation"], strict=True)

    # 3. _read_hdf5_granule rejects mixed valid + invalid variable requests
    p = _write_synthetic_imerg_hdf5(
        tmp_path / "v07_vars.HDF5",
        time_value=0.0,
        var_name="precipitation",
        extra_vars={
            "HQprecipitation": (
                np.ones((1, 3, 4), dtype=np.float32),
                {"units": "mm/hr", "_FillValue": np.float32(-9999.9)},
            )
        },
    )
    with pytest.raises(VariableNotAvailableError):
        _read_hdf5_granule(p, variables=["precipitation", "nonexistent_var"])

    # 4. open_imerg_zarr resolves V06 name against V07 store and vice versa
    zdir = tmp_path / "zarr"
    zdir.mkdir(parents=True, exist_ok=True)
    ds_v07 = xr.Dataset(
        {"precipitation": (("time", "lat", "lon"), np.ones((2, 2, 2), dtype=np.float32))},
        coords={"time": pd.date_range("2023-06-01", periods=2, freq="30min"), "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )
    atomic_write_zarr(ds_v07, zdir / "2023.zarr")

    opened = open_imerg_zarr(zdir, "2023-06-01", "2023-06-01", variables=["precipitationCal"])
    assert "precipitation" in opened.data_vars
    opened.close()

    with pytest.raises(VariableNotAvailableError):
        open_imerg_zarr(zdir, "2023-06-01", "2023-06-01", variables=["precipitationCal", "missing_var"])


def test_imerg_subdaily_zarr_resume_and_save_zarr_cache_key(tmp_path: Path) -> None:
    """Verify sub-daily mid-day Zarr resume appends cleanly without skipping afternoon hours and save_zarr hashes."""
    bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
    zarr_dir = tmp_path / "zarr"
    raw_dir = tmp_path / "raw" / "GPM_3IMERGHH" / "2023" / "07"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate 2023.zarr covering 2023-07-01 00:00 .. 12:00 (25 half-hourly steps)
    t_morning = pd.date_range("2023-07-01 00:00", "2023-07-01 12:00", freq="30min")
    ds_morning = xr.Dataset(
        {"precipitation": (("time", "lat", "lon"), np.ones((len(t_morning), 4, 3), dtype=np.float32))},
        coords={
            "time": t_morning,
            "lat": [-1.5, -0.5, 0.5, 1.5],
            "lon": [35.5, 36.5, 37.5],
        },
    )
    atomic_write_zarr(ds_morning, zarr_dir / "2023.zarr")

    # Create afternoon HDF5 granules: 12:30 and 13:00
    t_afternoon = [pd.Timestamp("2023-07-01 12:30:00"), pd.Timestamp("2023-07-01 13:00:00")]
    afternoon_paths: List[str] = []
    for ts in t_afternoon:
        secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
        fname = f"3B-HHR.MS.MRG.3IMERG.{ts.strftime('%Y%m%d-S%H%M%S')}-E000000.0000.V07B.HDF5"
        fp = _write_synthetic_imerg_hdf5(raw_dir / fname, time_value=secs, var_name="precipitation")
        afternoon_paths.append(str(fp))

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=2)
    search_temporals: List[Tuple[str, str]] = []
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data") as mock_search, \
         patch("earthaccess.download", return_value=afternoon_paths):
        mock_login.return_value.authenticated = True
        mock_search.side_effect = lambda **kw: search_temporals.append(kw["temporal"]) or ["g1", "g2"]

        res = ext.extract(
            start_date="2023-07-01 00:00:00",
            end_date="2023-07-01 13:00:00",
            bbox=bbox,
            convert_to_zarr=True,
            resume=True,
            keep_cache=True,
        )

    assert res.ok
    assert len(search_temporals) == 1
    assert search_temporals[0][0] == "2023-07-01 12:30:00"
    assert search_temporals[0][1] == "2023-07-01 13:00:00"

    cov = inspect_zarr_coverage(zarr_dir / "2023.zarr", expected_freq="30min")
    assert cov is not None
    assert cov.min_time == pd.Timestamp("2023-07-01 00:00:00")
    assert cov.max_time == pd.Timestamp("2023-07-01 13:00:00")
    assert cov.internal_gaps == []

    # Cache keys must separate convert_to_zarr=True vs False (save_zarr)
    c_zarr = ExtractionCache(
        tmp_path,
        source="imerg",
        request_params={"bbox": bbox, "version": "07", "harmonize": False, "variables": None, "save_zarr": True},
    )
    c_raw = ExtractionCache(
        tmp_path,
        source="imerg",
        request_params={"bbox": bbox, "version": "07", "harmonize": False, "variables": None, "save_zarr": False},
    )
    assert c_zarr.request_hash != c_raw.request_hash


def test_imerg_zarr_cross_batch_deduplication_and_multiyear_handle_closure(tmp_path: Path) -> None:
    """
    Verify:
    1. Duplicate granule timestamps spanning across Zarr compilation batches are deduplicated globally.
    2. open_imerg_zarr closes all constituent yearly Zarr handles when combined.close() is called.
    """
    bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
    raw_dir = tmp_path / "raw" / "GPM_3IMERGHH" / "2023" / "08"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 granules where t1 is duplicated under two different filenames across batch boundary (batch size = 2)
    t0 = pd.Timestamp("2023-08-01 00:00:00")
    t1 = pd.Timestamp("2023-08-01 00:30:00")
    t2 = pd.Timestamp("2023-08-01 01:00:00")
    specs = [
        ("3B-HHR.MS.MRG.3IMERG.20230801-S000000-E002959.0000.V07A.HDF5", t0),
        ("3B-HHR.MS.MRG.3IMERG.20230801-S003000-E005959.0030.V07A.HDF5", t1),
        ("3B-HHR.MS.MRG.3IMERG.20230801-S003000-E005959.0030.V07B.HDF5", t1),
        ("3B-HHR.MS.MRG.3IMERG.20230801-S010000-E012959.0060.V07B.HDF5", t2),
    ]
    paths: List[str] = []
    for fname, ts in specs:
        secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
        paths.append(str(_write_synthetic_imerg_hdf5(raw_dir / fname, time_value=secs, var_name="precipitation")))

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=2)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=["g1", "g2", "g3", "g4"]), \
         patch("earthaccess.download", return_value=paths):
        mock_login.return_value.authenticated = True
        res = ext.extract(
            start_date="2023-08-01 00:00:00",
            end_date="2023-08-01 01:00:00",
            bbox=bbox,
            convert_to_zarr=True,
            zarr_chunks={"time": 1, "lat": 4, "lon": 3},
            show_progress=False,
        )

    assert res.ok
    with xr.open_zarr(tmp_path / "zarr" / "2023.zarr", consolidated=False) as ds_out:
        out_times = [pd.Timestamp(t) for t in ds_out.time.values]
        assert out_times == [t0, t1, t2]

    # 2. Multi-year open_imerg_zarr closes all underlying yearly stores on combined.close()
    zdir = tmp_path / "multi_zarr"
    for yr in (2022, 2023):
        ds_yr = xr.Dataset(
            {"precipitation": (("time", "lat", "lon"), np.ones((2, 2, 2), dtype=np.float32))},
            coords={"time": pd.date_range(f"{yr}-12-31 23:00", periods=2, freq="30min"), "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
        )
        atomic_write_zarr(ds_yr, zdir / f"{yr}.zarr")

    closed_stores = 0
    orig_open_v3 = __import__("masharikiweather.extract.apis.imerg", fromlist=["_open_zarr_v3_first"])._open_zarr_v3_first

    def _tracked_open(p: Path, **kw: Any) -> xr.Dataset:
        ds_part = orig_open_v3(p, **kw)
        prev_close = getattr(ds_part, "_close", None)

        def _count_close() -> None:
            nonlocal closed_stores
            closed_stores += 1
            if callable(prev_close):
                prev_close()

        ds_part.set_close(_count_close)
        return ds_part

    with patch("masharikiweather.extract.apis.imerg._open_zarr_v3_first", side_effect=_tracked_open):
        ds_multi = open_imerg_zarr(zdir, "2022-12-31", "2023-12-31", variables=["precipitation"])
        assert ds_multi.sizes["time"] == 4
        ds_multi.close()
    assert closed_stores == 2

    # 3. Failing variable resolution in open_imerg_zarr still closes opened stores
    closed_stores = 0
    with patch("masharikiweather.extract.apis.imerg._open_zarr_v3_first", side_effect=_tracked_open):
        with pytest.raises(VariableNotAvailableError):
            open_imerg_zarr(zdir, "2022-12-31", "2023-12-31", variables=["nonexistent_var"])
    assert closed_stores == 1


class _FakeDataGranule:
    """Minimal DataGranule stub exposing ``data_links()`` for download batching tests."""

    def __init__(self, filename: str) -> None:
        self.filename = filename

    def data_links(self) -> List[str]:
        return [f"https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2023/01/{self.filename}"]

    def __repr__(self) -> str:
        return f"_FakeDataGranule({self.filename!r})"


def test_imerg_monthly_download_batching_and_thread_cap(tmp_path: Path) -> None:
    """Verify monthly download batching passes all month granules in one call with bounded threads."""
    bbox = KENYA_BBOX
    granules = [
        _FakeDataGranule(f"3B-HHR.MS.MRG.3IMERG.20230101-S000000-E002959.{i:04d}.V07B.HDF5")
        for i in range(120)
    ]

    def _materialize_all(batch: Sequence[_FakeDataGranule], local_path: str, threads: int = 8) -> List[str]:
        out: List[str] = []
        for idx, g in enumerate(batch):
            p = _write_synthetic_imerg_hdf5(Path(local_path) / g.filename, time_value=float(idx * 1800))
            out.append(str(p))
        return out

    # 1. Default monthly batching with max_workers=16 caps threads at DEFAULT_DOWNLOAD_MAX_THREADS (8)
    ext_capped = IMERGExtractor(output_dir=tmp_path / "run_capped", username="u", password="p", max_workers=16)
    calls_capped: List[Tuple[int, Optional[int]]] = []

    def _dl_capped(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        calls_capped.append((len(batch), kw.get("threads")))
        return _materialize_all(batch, local_path, threads=int(kw.get("threads", 8)))

    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=granules), \
         patch("earthaccess.download", side_effect=_dl_capped):
        mock_login.return_value.authenticated = True
        res = ext_capped.extract(
            start_date="2023-01-01",
            end_date="2023-01-03",
            bbox=bbox,
            convert_to_zarr=False,
            show_progress=False,
        )

    assert res.ok
    assert len(res.files) == 120
    assert calls_capped == [(120, DEFAULT_DOWNLOAD_MAX_THREADS)]

    # 2. Lower max_workers=4 passes threads=4, and explicit download_batch_size=30 splits 120 into 4x30
    ext_explicit = IMERGExtractor(output_dir=tmp_path / "run_explicit", username="u", password="p", max_workers=4)
    calls_explicit: List[Tuple[int, Optional[int]]] = []

    def _dl_explicit(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        calls_explicit.append((len(batch), kw.get("threads")))
        return _materialize_all(batch, local_path, threads=int(kw.get("threads", 4)))

    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=granules), \
         patch("earthaccess.download", side_effect=_dl_explicit):
        mock_login.return_value.authenticated = True
        res_split = ext_explicit.extract(
            start_date="2023-01-01",
            end_date="2023-01-03",
            bbox=bbox,
            convert_to_zarr=False,
            show_progress=False,
            download_batch_size=30,
        )

    assert res_split.ok
    assert len(res_split.files) == 120
    assert calls_explicit == [(30, 4), (30, 4), (30, 4), (30, 4)]


def test_imerg_per_granule_targeted_retry_recovers_corrupt_and_missing(tmp_path: Path) -> None:
    """Verify corrupt/missing granules trigger targeted retries for only the failed subset."""
    bbox = KENYA_BBOX
    filenames = [
        f"3B-HHR.MS.MRG.3IMERG.20230201-S00{i}000-E00{i}959.{i:04d}.V07B.HDF5"
        for i in range(5)
    ]
    granules = [_FakeDataGranule(fn) for fn in filenames]
    recorded_batches: List[List[str]] = []

    def _flaky_download(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        recorded_batches.append([g.filename for g in batch])
        dl_dir = Path(local_path)
        out: List[str] = []
        if len(recorded_batches) == 1:
            # First 3 succeed, index 3 is corrupt HTML, index 4 is omitted (missing)
            for idx, g in enumerate(batch[:3]):
                p = _write_synthetic_imerg_hdf5(dl_dir / g.filename, time_value=float(idx * 1800))
                out.append(str(p))
            corrupt_p = dl_dir / batch[3].filename
            corrupt_p.write_text("<html>503 Service Unavailable</html>", encoding="utf-8")
            out.append(str(corrupt_p))
            return out
        # Attempt 2: only the 2 failed granules should be requested; return valid HDF5 for both
        for idx, g in enumerate(batch):
            p = _write_synthetic_imerg_hdf5(dl_dir / g.filename, time_value=float((idx + 3) * 1800))
            out.append(str(p))
        return out

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=4)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=granules), \
         patch("earthaccess.download", side_effect=_flaky_download), \
         patch("time.sleep"):
        mock_login.return_value.authenticated = True
        res = ext.extract(
            start_date="2023-02-01",
            end_date="2023-02-01",
            bbox=bbox,
            convert_to_zarr=False,
            keep_cache=True,
            show_progress=False,
        )

    assert len(recorded_batches) == 2
    assert recorded_batches[0] == filenames
    assert recorded_batches[1] == filenames[3:]
    assert res.ok is True
    assert res.failed_granules == []
    assert res.failed_months == []
    assert len(res.files) == 5
    for fpath in res.files:
        assert Path(fpath).is_file()
        assert h5py.is_hdf5(fpath)

    cache_check = ExtractionCache(
        tmp_path,
        source="imerg",
        request_params={
            "start_date": "2023-02-01T00:00:00",
            "end_date": "2023-02-01T23:59:59.999999",
            "bbox": bbox,
            "variables": None,
            "dataset_name": "GPM_3IMERGHH",
            "version": "07",
            "harmonize": False,
            "save_zarr": False,
        },
        resume=True,
    )
    assert cache_check.is_done("2023_02")


def test_imerg_permanent_partial_failure_records_failed_granules_and_resumes_cleanly(tmp_path: Path) -> None:
    """Verify permanent single-granule failure records failed_granules and resumes with only missing files."""
    bbox = KENYA_BBOX
    filenames = [
        f"3B-HHR.MS.MRG.3IMERG.20230301-S00{i}000-E00{i}959.{i:04d}.V07B.HDF5"
        for i in range(4)
    ]
    granules = [_FakeDataGranule(fn) for fn in filenames]
    run1_batches: List[List[str]] = []

    def _dl_one_always_fails(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        run1_batches.append([g.filename for g in batch])
        dl_dir = Path(local_path)
        out: List[str] = []
        for idx, g in enumerate(batch):
            if g.filename == filenames[2]:
                continue
            p = _write_synthetic_imerg_hdf5(dl_dir / g.filename, time_value=float(idx * 1800))
            out.append(str(p))
        return out

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=4)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=granules), \
         patch("earthaccess.download", side_effect=_dl_one_always_fails), \
         patch("time.sleep"):
        mock_login.return_value.authenticated = True
        res1 = ext.extract(
            start_date="2023-03-01",
            end_date="2023-03-01",
            bbox=bbox,
            convert_to_zarr=False,
            keep_cache=True,
            show_progress=False,
        )

    assert len(run1_batches) == 4
    assert run1_batches[0] == filenames
    assert all(b == [filenames[2]] for b in run1_batches[1:])
    assert res1.ok is False
    assert res1.failed_granules == [filenames[2]]
    assert res1.failed_months == ["2023-03"]
    assert len(res1.files) == 3
    for fpath in res1.files:
        assert Path(fpath).is_file()

    cache_check = ExtractionCache(
        tmp_path,
        source="imerg",
        request_params={
            "start_date": "2023-03-01T00:00:00",
            "end_date": "2023-03-01T23:59:59.999999",
            "bbox": bbox,
            "variables": None,
            "dataset_name": "GPM_3IMERGHH",
            "version": "07",
            "harmonize": False,
            "save_zarr": False,
        },
        resume=True,
    )
    assert cache_check.get_status("2023_03") == "failed"

    # Second run with resume=True must reuse the 3 valid on-disk files and only download filenames[2]
    run2_batches: List[List[str]] = []

    def _dl_recover_missing(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        run2_batches.append([g.filename for g in batch])
        dl_dir = Path(local_path)
        return [
            str(_write_synthetic_imerg_hdf5(dl_dir / g.filename, time_value=3600.0))
            for g in batch
        ]

    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=granules), \
         patch("earthaccess.download", side_effect=_dl_recover_missing):
        mock_login.return_value.authenticated = True
        res2 = ext.extract(
            start_date="2023-03-01",
            end_date="2023-03-01",
            bbox=bbox,
            convert_to_zarr=False,
            resume=True,
            keep_cache=True,
            show_progress=False,
        )

    assert run2_batches == [[filenames[2]]]
    assert res2.ok is True
    assert res2.failed_granules == []
    assert res2.failed_months == []
    assert len(res2.files) == 4


def test_imerg_compute_compile_batch_size_memory_budgeting() -> None:
    """Verify memory-budgeted Zarr compilation batch sizing across bboxes, RAM, and chunk sizes."""
    kenya_1var_8gb = compute_imerg_compile_batch_size(
        KENYA_BBOX,
        time_chunk=48,
        n_vars=1,
        avail_mb=8192.0,
    )
    assert kenya_1var_8gb == 1488

    ea_1var_16gb = compute_imerg_compile_batch_size(
        EAST_AFRICA_BBOX,
        time_chunk=48,
        n_vars=1,
        avail_mb=16384.0,
    )
    assert ea_1var_16gb == 1488

    ea_6var_8gb = compute_imerg_compile_batch_size(
        EAST_AFRICA_BBOX,
        time_chunk=48,
        n_vars=6,
        avail_mb=8192.0,
    )
    assert 48 <= ea_6var_8gb < 1488
    assert ea_6var_8gb % 48 == 0

    africa_1var_8gb = compute_imerg_compile_batch_size(
        AFRICA_BBOX,
        time_chunk=48,
        n_vars=1,
        avail_mb=8192.0,
    )
    assert 48 <= africa_1var_8gb < 1488
    assert africa_1var_8gb % 48 == 0

    africa_6var_8gb = compute_imerg_compile_batch_size(
        AFRICA_BBOX,
        time_chunk=48,
        n_vars=6,
        avail_mb=8192.0,
    )
    assert africa_6var_8gb == 48

    kenya_weekly_8gb = compute_imerg_compile_batch_size(
        KENYA_BBOX,
        time_chunk=WEEKLY_ZARR_CHUNKS["time"],
        n_vars=1,
        avail_mb=8192.0,
    )
    assert kenya_weekly_8gb == 1344
    assert kenya_weekly_8gb % WEEKLY_ZARR_CHUNKS["time"] == 0

    low_ram_africa = compute_imerg_compile_batch_size(
        AFRICA_BBOX,
        time_chunk=48,
        n_vars=6,
        avail_mb=32.0,
    )
    assert low_ram_africa >= 1


def test_imerg_weekly_zarr_chunks_and_explicit_compile_batch_size(tmp_path: Path) -> None:
    """Verify WEEKLY_ZARR_CHUNKS preset and explicit compile_batch_size multi-batch compilation."""
    assert DEFAULT_ZARR_CHUNKS == {"time": 48, "lat": 100, "lon": 100}
    assert WEEKLY_ZARR_CHUNKS == {"time": 336, "lat": 100, "lon": 100}

    bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
    raw_dir = tmp_path / "raw" / "GPM_3IMERGHH" / "2023" / "09"
    raw_dir.mkdir(parents=True, exist_ok=True)

    t0 = pd.Timestamp("2023-09-01 00:00:00")
    t1 = pd.Timestamp("2023-09-01 00:30:00")
    t2 = pd.Timestamp("2023-09-01 01:00:00")
    specs = [
        ("3B-HHR.MS.MRG.3IMERG.20230901-S000000-E002959.0000.V07A.HDF5", t0),
        ("3B-HHR.MS.MRG.3IMERG.20230901-S003000-E005959.0030.V07A.HDF5", t1),
        ("3B-HHR.MS.MRG.3IMERG.20230901-S003000-E005959.0030.V07B.HDF5", t1),
        ("3B-HHR.MS.MRG.3IMERG.20230901-S010000-E012959.0060.V07B.HDF5", t2),
    ]
    paths: List[str] = []
    for fname, ts in specs:
        secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
        paths.append(str(_write_synthetic_imerg_hdf5(raw_dir / fname, time_value=secs, var_name="precipitation")))

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=2)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", return_value=["g1", "g2", "g3", "g4"]), \
         patch("earthaccess.download", return_value=paths):
        mock_login.return_value.authenticated = True
        res = ext.extract(
            start_date="2023-09-01 00:00:00",
            end_date="2023-09-01 01:00:00",
            bbox=bbox,
            convert_to_zarr=True,
            zarr_chunks=WEEKLY_ZARR_CHUNKS,
            compile_batch_size=2,
            show_progress=False,
        )

    assert res.ok
    with xr.open_zarr(tmp_path / "zarr" / "2023.zarr", consolidated=False) as ds_out:
        out_times = [pd.Timestamp(t) for t in ds_out.time.values]
        assert out_times == [t0, t1, t2]


def test_imerg_allocate_year_budget() -> None:
    """Verify multi-year download thread and memory budget partitioning."""
    assert allocate_imerg_year_budget(3, concurrent_years=2, max_workers=8, avail_mb=8192.0) == (
        2,
        4,
        4096.0,
    )
    assert allocate_imerg_year_budget(5, concurrent_years=6, max_workers=16, avail_mb=16384.0) == (
        DEFAULT_MAX_CONCURRENT_YEARS,
        2,
        4096.0,
    )
    assert allocate_imerg_year_budget(4, concurrent_years=4, max_workers=4, avail_mb=None) == (
        4,
        1,
        None,
    )
    assert allocate_imerg_year_budget(1, concurrent_years=4, max_workers=8, avail_mb=4096.0) == (
        1,
        8,
        4096.0,
    )


def test_imerg_concurrent_years_thread_mode_merges_and_budgets(tmp_path: Path) -> None:
    """Verify concurrent_years=2 extracts 3 years cleanly, logs in once, and budgets threads."""
    bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
    h5_lock = threading.Lock()
    observed_threads: List[Optional[int]] = []

    def _search(short_name: str, temporal: Tuple[str, str], **kw: Any) -> List[_FakeDataGranule]:
        yr = int(temporal[0][:4])
        mo = int(temporal[0][5:7])
        return [_FakeDataGranule(f"3B-HHR.MS.MRG.3IMERG.{yr}{mo:02d}01-S000000-E002959.0000.V07B.HDF5")]

    def _download(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        with h5_lock:
            observed_threads.append(kw.get("threads"))
            out: List[str] = []
            for g in batch:
                ymd = g.filename.split(".")[4][:8]
                ts = pd.Timestamp(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]} 00:00:00")
                secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
                fp = _write_synthetic_imerg_hdf5(Path(local_path) / g.filename, time_value=secs)
                out.append(str(fp))
            return out

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=8)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", side_effect=_search), \
         patch("earthaccess.download", side_effect=_download):
        mock_login.return_value.authenticated = True
        res = ext.extract(
            start_date="2021-12-01",
            end_date="2023-01-31",
            bbox=bbox,
            convert_to_zarr=True,
            concurrent_years=2,
            year_backend="thread",
            show_progress=False,
        )

    assert mock_login.call_count == 1
    assert observed_threads == [4] * 14
    assert res.ok is True
    assert len(res.zarr_stores) == 3
    assert [Path(p).name for p in res.zarr_stores] == ["2021.zarr", "2022.zarr", "2023.zarr"]

    ds = res.open()
    try:
        times = [pd.Timestamp(t) for t in ds.time.values]
        assert len(times) == 14
        assert times[0] == pd.Timestamp("2021-12-01 00:00:00")
        assert times[-1] == pd.Timestamp("2023-01-01 00:00:00")
    finally:
        ds.close()


def test_imerg_concurrent_years_isolates_single_year_failure(tmp_path: Path) -> None:
    """Verify one failing year does not prevent sibling years from completing cleanly."""
    bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
    h5_lock = threading.Lock()

    def _search(short_name: str, temporal: Tuple[str, str], **kw: Any) -> List[_FakeDataGranule]:
        yr = int(temporal[0][:4])
        if yr == 2023:
            raise RuntimeError("Simulated GES DISC outage for 2023")
        return [_FakeDataGranule(f"3B-HHR.MS.MRG.3IMERG.{yr}0101-S000000-E002959.0000.V07B.HDF5")]

    def _download(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        with h5_lock:
            out: List[str] = []
            for g in batch:
                ts = pd.Timestamp("2022-01-01 00:00:00")
                secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
                fp = _write_synthetic_imerg_hdf5(Path(local_path) / g.filename, time_value=secs)
                out.append(str(fp))
            return out

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=4)
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", side_effect=_search), \
         patch("earthaccess.download", side_effect=_download), \
         patch("time.sleep"):
        mock_login.return_value.authenticated = True
        res = ext.extract(
            start_date="2022-01-01",
            end_date="2023-01-01",
            bbox=bbox,
            convert_to_zarr=True,
            concurrent_years=2,
            show_progress=False,
        )

    assert res.ok is False
    assert [Path(p).name for p in res.zarr_stores] == ["2022.zarr"]
    assert any(m.startswith("2023-") for m in res.failed_months)


def test_imerg_extract_gridded_forwards_concurrent_years(tmp_path: Path) -> None:
    """Verify extract_gridded forwards concurrent_years and returns ordered yearly Zarr paths."""
    bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
    h5_lock = threading.Lock()
    observed_threads: List[Optional[int]] = []

    def _search(short_name: str, temporal: Tuple[str, str], **kw: Any) -> List[_FakeDataGranule]:
        yr = int(temporal[0][:4])
        mo = int(temporal[0][5:7])
        return [_FakeDataGranule(f"3B-HHR.MS.MRG.3IMERG.{yr}{mo:02d}01-S000000-E002959.0000.V07B.HDF5")]

    def _download(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        with h5_lock:
            observed_threads.append(kw.get("threads"))
            out: List[str] = []
            for g in batch:
                ymd = g.filename.split(".")[4][:8]
                ts = pd.Timestamp(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]} 00:00:00")
                secs = (ts - pd.Timestamp("1980-01-06 00:00:00")).total_seconds()
                fp = _write_synthetic_imerg_hdf5(Path(local_path) / g.filename, time_value=secs)
                out.append(str(fp))
            return out

    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", side_effect=_search), \
         patch("earthaccess.download", side_effect=_download):
        mock_login.return_value.authenticated = True
        out_paths = extract_gridded(
            source="imerg",
            start_date="2022-12-01",
            end_date="2023-01-31",
            bbox=bbox,
            variables=["precipitation"],
            output_dir=tmp_path / "imerg_out",
            max_workers=8,
            concurrent_years=2,
            username="u",
            password="p",
            show_progress=False,
        )

    assert isinstance(out_paths, list)
    assert [p.name for p in out_paths] == ["2022.zarr", "2023.zarr"]
    assert all(p.exists() for p in out_paths)
    assert observed_threads == [4, 4]


def test_imerg_concurrent_years_invalid_backend_and_subprocess_picklable(tmp_path: Path) -> None:
    """Verify invalid year_backend raises ValueError and subprocess worker is picklable."""
    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p")
    with pytest.raises(ValueError, match="year_backend must be 'thread' or 'process'"):
        ext.extract(
            start_date="2022-01-01",
            end_date="2023-01-01",
            bbox=KENYA_BBOX,
            concurrent_years=2,
            year_backend="invalid",  # type: ignore[arg-type]
        )

    pickled = pickle.dumps(_extract_imerg_year_subprocess)
    assert pickle.loads(pickled) is _extract_imerg_year_subprocess


def test_imerg_resume_half_cell_center_bbox_tail_append_no_data_loss(tmp_path: Path) -> None:
    """Verify 0.1 deg float32 IMERG cell centers resume and tail-append without overwriting prior data."""
    bbox = SpatialBoundingBox(lat_min=-20.0, lat_max=22.0, lon_min=14.0, lon_max=56.0)
    # Native 0.1 deg cell centers inside integer bbox edges, stored as float32
    # (offsets of ~0.050001 to 0.050003 deg from the requested bbox edges).
    lat_centers = np.array([-19.95, 0.05, 21.95], dtype=np.float32)
    lon_centers = np.array([14.05, 35.05, 55.95], dtype=np.float32)

    assert abs(float(lat_centers[0]) - bbox.lat_min) > 0.04
    assert abs(float(lat_centers[-1]) - bbox.lat_max) > 0.04
    assert abs(float(lon_centers[0]) - bbox.lon_min) > 0.04
    assert abs(float(lon_centers[-1]) - bbox.lon_max) > 0.04

    zarr_dir = tmp_path / "zarr"
    zarr_dir.mkdir(parents=True, exist_ok=True)
    day1_times = pd.date_range("2026-01-01 00:00", periods=48, freq="30min")
    ds_existing = xr.Dataset(
        {
            "precipitation": (
                ("time", "lat", "lon"),
                np.ones((len(day1_times), len(lat_centers), len(lon_centers)), dtype=np.float32),
            )
        },
        coords={"time": day1_times, "lat": lat_centers, "lon": lon_centers},
    )
    store_path = zarr_dir / "2026.zarr"
    atomic_write_zarr(ds_existing, store_path)

    day2_times = pd.date_range("2026-01-02 00:00", periods=48, freq="30min")
    day3_times = pd.date_range("2026-01-03 00:00", periods=3, freq="30min")
    epoch = pd.Timestamp("1980-01-06 00:00:00")

    def _granule_name(ts: pd.Timestamp) -> str:
        end_ts = ts + pd.Timedelta(minutes=29, seconds=59)
        minute_of_day = ts.hour * 60 + ts.minute
        return (
            f"3B-HHR-L.MS.MRG.3IMERG.{ts.strftime('%Y%m%d')}-"
            f"S{ts.strftime('%H%M%S')}-E{end_ts.strftime('%H%M%S')}."
            f"{minute_of_day:04d}.V07B.HDF5"
        )

    def _make_search(
        available_times: pd.DatetimeIndex,
        recorded_temporals: List[Tuple[str, str]],
    ) -> Any:
        def _search(short_name: str, temporal: Tuple[str, str], **kw: Any) -> List[_FakeDataGranule]:
            recorded_temporals.append(temporal)
            t_start = pd.Timestamp(temporal[0])
            t_end = pd.Timestamp(temporal[1])
            return [
                _FakeDataGranule(_granule_name(ts))
                for ts in available_times
                if t_start <= ts <= t_end
            ]

        return _search

    def _download(batch: Sequence[_FakeDataGranule], local_path: str, **kw: Any) -> List[str]:
        out: List[str] = []
        for g in batch:
            parts = g.filename.split(".")
            ymd = parts[4].split("-")[0]
            hms = parts[4].split("-")[1][1:]
            ts = pd.Timestamp(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]} {hms[:2]}:{hms[2:4]}:{hms[4:6]}")
            secs = (ts - epoch).total_seconds()
            data = np.full((1, len(lon_centers), len(lat_centers)), 2.5, dtype=np.float32)
            fp = _write_synthetic_imerg_hdf5(
                Path(local_path) / g.filename,
                time_value=secs,
                lat=lat_centers,
                lon=lon_centers,
                var_name="precipitation",
                data=data,
                lon_first=True,
            )
            out.append(str(fp))
        return out

    ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p")

    # Case A: Full-range request (2026-01-01..2026-01-02) must only query the tail window
    # starting at 2026-01-02 00:00:00 and append cleanly without rebuilding 2026-01-01.
    case_a_temporals: List[Tuple[str, str]] = []
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", side_effect=_make_search(day2_times, case_a_temporals)), \
         patch("earthaccess.download", side_effect=_download):
        mock_login.return_value.authenticated = True
        res_a = ext.extract(
            start_date="2026-01-01",
            end_date="2026-01-02",
            bbox=bbox,
            harmonize=False,
            resume=True,
            convert_to_zarr=True,
            show_progress=False,
        )

    assert res_a.ok
    assert len(case_a_temporals) == 1
    assert pd.Timestamp(case_a_temporals[0][0]) == pd.Timestamp("2026-01-02 00:00:00")

    with xr.open_zarr(store_path, consolidated=False) as ds_a:
        times_a = pd.DatetimeIndex(ds_a.time.values)
        expected_a = day1_times.append(day2_times)
        assert len(times_a) == len(expected_a)
        assert (times_a == expected_a).all()

    # Case B: Tail-only request (2026-01-03) against existing 2026.zarr must append
    # and preserve all prior records from 2026-01-01 through 2026-01-02.
    case_b_temporals: List[Tuple[str, str]] = []
    with patch("earthaccess.login") as mock_login, \
         patch("earthaccess.search_data", side_effect=_make_search(day3_times, case_b_temporals)), \
         patch("earthaccess.download", side_effect=_download):
        mock_login.return_value.authenticated = True
        res_b = ext.extract(
            start_date="2026-01-03",
            end_date="2026-01-03",
            bbox=bbox,
            harmonize=False,
            resume=True,
            convert_to_zarr=True,
            show_progress=False,
        )

    assert res_b.ok
    assert len(case_b_temporals) == 1
    assert pd.Timestamp(case_b_temporals[0][0]) == pd.Timestamp("2026-01-03 00:00:00")

    with xr.open_zarr(store_path, consolidated=False) as ds_b:
        times_b = pd.DatetimeIndex(ds_b.time.values)
        expected_b = day1_times.append(day2_times).append(day3_times)
        assert len(times_b) == len(expected_b)
        assert (times_b == expected_b).all()
