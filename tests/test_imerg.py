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
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    BaseGriddedExtractor,
    SpatialBoundingBox,
    VariableNotAvailableError,
    validate_crs_compliance,
)
from masharikiweather.extract.apis.imerg import (
    IMERG_RESUME_BBOX_TOLERANCE_DEG,
    IMERGExtractor,
    IMERGResult,
    _earthaccess_timeout_scope,
    _parse_imerg_granule_timestamp,
    _read_hdf5_granule,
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
    """Verify tightened 0.04 deg resume bbox tolerance, descending/0-360 coord normalization, and CRS."""
    assert IMERG_RESUME_BBOX_TOLERANCE_DEG == pytest.approx(0.04)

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
    # Request [ -0.08, 1.0 ] x [ 36.0, 37.0 ] exceeds 0.04 deg tolerance -> must rebuild (not skip)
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

        # Within 0.04 deg (0.02 deg wider) -> skipped download!
        ext.extract(
            start_date="2023-02-01",
            end_date="2023-02-01",
            bbox=SpatialBoundingBox(lat_min=-0.02, lat_max=1.02, lon_min=35.98, lon_max=37.02),
            resume=True,
            convert_to_zarr=True,
        )
        assert len(searched_calls) == 0

        # Beyond 0.04 deg (0.08 deg wider) -> triggers rebuild and search!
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
    1. Duplicate granule timestamps spanning across Zarr compilation batches are deduplicated globally (MW-33).
    2. open_imerg_zarr closes all constituent yearly Zarr handles when combined.close() is called (MW-38).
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
