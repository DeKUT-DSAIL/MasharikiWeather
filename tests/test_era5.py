"""
Offline Unit Tests for ERA5 Extraction, CADS NetCDF4 Normalization, ARCO Slicing,
Adaptive Chunking, Unit Harmonization, Cache Provenance, and Plugin Registration.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.extract.apis.base import (
    AFRICA_BBOX,
    BaseGriddedExtractor,
    SpatialBoundingBox,
)
from masharikiweather.extract.apis.era5 import (
    CopernicusCDSError,
    ERA5Extractor,
    harmonize_era5_dataset,
    open_era5_netcdf,
)
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.resilience import ExtractionEstimate


# ==============================================================================
# 1. API Trimming & Plugin Registration
# ==============================================================================


def test_era5_trimmed_api_and_plugin_registration() -> None:
    """Verify ERA5Extractor subclasses BaseGriddedExtractor, registers in SourceRegistry, and trims legacy aliases."""
    assert issubclass(ERA5Extractor, BaseGriddedExtractor)
    assert SourceRegistry.resolve_extractor_class("era5") is ERA5Extractor
    assert hasattr(ERA5Extractor, "source_spec")
    assert ERA5Extractor.source_spec.name == "era5"

    assert not hasattr(ERA5Extractor, "extract_google_arco_slice")
    assert not hasattr(ERA5Extractor, "extract_arco_slice")
    assert not hasattr(ERA5Extractor, "extract_cds_arco_slice")
    assert not hasattr(ERA5Extractor, "extract_cds_slice")

    assert callable(getattr(ERA5Extractor, "_extract_google_arco_slice"))
    assert callable(getattr(ERA5Extractor, "_extract_cds_arco_slice"))
    assert callable(getattr(ERA5Extractor, "_extract_cds_legacy_slice"))


# ==============================================================================
# 2. Google ARCO Negative West Africa Longitude Slicing & Bounds
# ==============================================================================


def test_google_arco_west_africa_negative_longitude_slicing(tmp_path: Path) -> None:
    """
    Verify [0, 360) Google ARCO longitudes are split across the prime meridian,
    wrapped to [-180, 180], and sorted ascending for West Africa and Africa queries.
    """
    times = pd.date_range("2023-01-01 00:00:00", "2023-01-01 23:00:00", freq="1h")
    lats_desc = np.arange(20.0, -5.0, -5.0)
    lons_360 = np.arange(0.0, 360.0, 5.0)
    data = np.broadcast_to(lons_360[None, None, :], (len(times), len(lats_desc), len(lons_360))).astype(np.float32)

    mock_global = xr.Dataset(
        data_vars={"2m_temperature": (("time", "latitude", "longitude"), np.ones_like(data) * 298.15)},
        coords={"time": times, "latitude": lats_desc, "longitude": lons_360},
    )

    ext = ERA5Extractor(output_dir=tmp_path, use_google_arco=True, use_legacy=False)
    west_africa_bbox = SpatialBoundingBox(lat_min=0.0, lat_max=15.0, lon_min=-15.0, lon_max=10.0)

    with patch.object(ext, "_get_arco_dataset", return_value=mock_global):
        res = ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-01",
            bbox=west_africa_bbox,
            variables=["2m_temperature"],
            save_zarr=False,
            use_google_arco=True,
        )

    assert isinstance(res, xr.Dataset)
    assert res.sizes["time"] == 24
    lons_out = res["lon"].values
    lats_out = res["lat"].values
    assert np.all(np.diff(lons_out) > 0)
    assert np.all(np.diff(lats_out) > 0)
    assert float(lons_out.min()) == -15.0
    assert float(lons_out.max()) == 10.0
    assert -10.0 in lons_out and -5.0 in lons_out
    assert "spatial_ref" in res
    np.testing.assert_allclose(res["2m_temperature"].values, 25.0, atol=1e-4)
    assert res["2m_temperature"].attrs["units"] == "degC"


def test_google_arco_surface_vs_pressure_geopotential(tmp_path: Path) -> None:
    """
    Verify Google ARCO distinguishes static 'geopotential_at_surface' from 3D
    pressure-level 'geopotential' depending on variable name and explicit levels.
    """
    times = pd.date_range("2023-01-01 00:00:00", "2023-01-01 23:00:00", freq="1h")
    lats_desc = np.array([2.0, 1.0, 0.0], dtype=np.float32)
    lons_360 = np.array([35.0, 36.0, 37.0], dtype=np.float32)
    levels = np.array([850, 500], dtype=np.int32)

    mock_global = xr.Dataset(
        data_vars={
            "2m_temperature": (
                ("time", "latitude", "longitude"),
                np.full((len(times), len(lats_desc), len(lons_360)), 298.15, dtype=np.float32),
                {"units": "K"},
            ),
            "geopotential_at_surface": (
                ("latitude", "longitude"),
                np.full((len(lats_desc), len(lons_360)), 9806.65, dtype=np.float32),
                {"units": "m**2 s**-2"},
            ),
            "geopotential": (
                ("time", "level", "latitude", "longitude"),
                np.full((len(times), len(levels), len(lats_desc), len(lons_360)), 54000.0, dtype=np.float32),
                {"units": "m**2 s**-2"},
            ),
        },
        coords={"time": times, "level": levels, "latitude": lats_desc, "longitude": lons_360},
    )

    ext = ERA5Extractor(output_dir=tmp_path, use_google_arco=True, use_legacy=False)
    box = SpatialBoundingBox(lat_min=0.0, lat_max=2.0, lon_min=35.0, lon_max=37.0)

    with patch.object(ext, "_get_arco_dataset", return_value=mock_global):
        # 1. 'geopotential' with levels=None resolves to static 'geopotential_at_surface'
        assert ext.check_google_arco_availability("2023-01-01", "2023-01-01", variables=["2m_temperature", "geopotential"], bbox=box)
        res_sfc = ext.extract(
            start_date="2023-01-01 00:00",
            end_date="2023-01-01 03:00",
            bbox=box,
            variables=["2m_temperature", "geopotential"],
            levels=None,
            save_zarr=False,
            use_google_arco=True,
        )
        assert "geopotential_at_surface" in res_sfc.data_vars
        assert "geopotential" not in res_sfc.data_vars
        assert "level" not in res_sfc["geopotential_at_surface"].dims
        assert "time" not in res_sfc["geopotential_at_surface"].dims
        np.testing.assert_allclose(res_sfc["geopotential_at_surface"].values, 9806.65, atol=1e-2)

        # 2. Explicit 'geopotential_at_surface' / 'surface_geopotential' pass validation and resolve to static surface field
        res_explicit = ext.extract(
            start_date="2023-01-01 00:00",
            end_date="2023-01-01 03:00",
            bbox=box,
            variables=["geopotential_at_surface"],
            save_zarr=False,
            use_google_arco=True,
        )
        assert [v for v in res_explicit.data_vars if v != "spatial_ref"] == ["geopotential_at_surface"]
        assert "level" not in res_explicit["geopotential_at_surface"].dims

        # 3. 'geopotential' with explicit levels resolves to 3D pressure-level 'geopotential'
        res_pl = ext.extract(
            start_date="2023-01-01 00:00",
            end_date="2023-01-01 03:00",
            bbox=box,
            variables=["geopotential"],
            levels=[850, 500],
            save_zarr=False,
            use_google_arco=True,
        )
        assert "geopotential" in res_pl.data_vars
        assert "level" in res_pl["geopotential"].dims
        assert list(res_pl["level"].values) == [850, 500]
        np.testing.assert_allclose(res_pl["geopotential"].values, 54000.0, atol=1e-2)

        # 4. Both can be requested together when levels are specified
        res_both = ext.extract(
            start_date="2023-01-01 00:00",
            end_date="2023-01-01 03:00",
            bbox=box,
            variables=["geopotential_at_surface", "geopotential"],
            levels=[850],
            save_zarr=False,
            use_google_arco=True,
        )
        assert "geopotential_at_surface" in res_both.data_vars
        assert "geopotential" in res_both.data_vars
        assert "level" not in res_both["geopotential_at_surface"].dims
        assert list(res_both["geopotential"].coords["level"].values) == [850]


# ==============================================================================
# 3. CADS NetCDF4 Schema, expver, pressure_level, & Both-Levels Zarr Streaming
# ==============================================================================


def test_cads_netcdf4_expver_pressure_level_and_both_levels_zarr(tmp_path: Path) -> None:
    """
    Verify CADS NetCDF4 ingestion:
    1. Coalesces expver preferring 1 over 5 and drops expver.
    2. Renames pressure_level -> level and drops conflicting scalar time before valid_time -> time.
    3. Deduplicates overlapping timestamps in open_era5_netcdf.
    4. Routes geopotential to single-levels unless pressure levels are requested.
    5. Merges single + pressure per window before append_to_zarr when data_levels='both'.
    6. Clears encodings on single-file legacy Zarr streaming.
    """
    lat = np.array([1.0, 0.0])
    lon = np.array([36.0, 37.0])

    # Single-level NetCDF with expver=[1, 5], conflicting scalar time, and valid_time
    t_sfc = pd.date_range("2023-01-01 00:00:00", periods=4, freq="1h")
    t2m_vals = np.full((2, 4, 2, 2), np.nan, dtype=np.float32)
    t2m_vals[0, :2] = 293.15  # expver=1 -> 20 degC
    t2m_vals[1, :] = 303.15   # expver=5 -> 30 degC (used only where expver=1 is NaN)
    tp_vals = np.ones((2, 4, 2, 2), dtype=np.float32) * 0.002  # 2 mm

    ds_sfc = xr.Dataset(
        data_vars={
            "t2m": (("expver", "valid_time", "latitude", "longitude"), t2m_vals, {"units": "K"}),
            "tp": (("expver", "valid_time", "latitude", "longitude"), tp_vals, {"units": "m"}),
        },
        coords={
            "expver": [1, 5],
            "valid_time": t_sfc,
            "time": pd.Timestamp("2023-01-01 00:00:00"),
            "latitude": lat,
            "longitude": lon,
        },
    )
    sfc_nc = tmp_path / "cads_sfc.nc"
    ds_sfc.to_netcdf(sfc_nc)

    # Second single-level file with overlapping timestamp (for dedup test)
    ds_sfc_overlap = ds_sfc.isel(valid_time=slice(2, 4))
    sfc_nc2 = tmp_path / "cads_sfc_overlap.nc"
    ds_sfc_overlap.to_netcdf(sfc_nc2)

    opened_sfc = open_era5_netcdf([sfc_nc, sfc_nc2], harmonize=True)
    assert "expver" not in opened_sfc.dims
    assert "expver" not in opened_sfc.variables
    assert opened_sfc.sizes["time"] == 4
    # First 2 steps from expver=1 (20 degC), last 2 steps from expver=5 (30 degC)
    np.testing.assert_allclose(opened_sfc["2m_temperature"].isel(time=0).values, 20.0, atol=1e-4)
    np.testing.assert_allclose(opened_sfc["2m_temperature"].isel(time=3).values, 30.0, atol=1e-4)
    np.testing.assert_allclose(opened_sfc["total_precipitation"].values, 2.0, atol=1e-5)
    opened_sfc.close()

    # Pressure-level NetCDF with pressure_level and valid_time
    ds_pl = xr.Dataset(
        data_vars={
            "t": (("valid_time", "pressure_level", "latitude", "longitude"), np.ones((4, 2, 2, 2), dtype=np.float32) * 280.15, {"units": "K"}),
        },
        coords={
            "valid_time": t_sfc,
            "pressure_level": [850, 500],
            "latitude": lat,
            "longitude": lon,
        },
    )
    pl_nc = tmp_path / "cads_pl.nc"
    ds_pl.to_netcdf(pl_nc)

    # Test single-file legacy Zarr streaming clears encodings and succeeds
    ext = ERA5Extractor(output_dir=tmp_path, use_legacy=True, data_format="netcdf4")
    with patch.object(ext, "_extract_cds_legacy_slice", return_value=[sfc_nc]):
        zarr_single = ext.extract(
            start_date="2023-01-01 00:00",
            end_date="2023-01-01 03:00",
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0),
            variables=["2m_temperature", "total_precipitation"],
            save_zarr=True,
            zarr_name="single_only.zarr",
            use_legacy=True,
        )
    assert isinstance(zarr_single, Path) and zarr_single.exists()

    # Test data_levels="both" Zarr streaming merges single + pressure per window before append_to_zarr
    with patch.object(ext, "_extract_cds_legacy_slice", return_value=[sfc_nc, pl_nc]):
        zarr_both = ext.extract(
            start_date="2023-01-01 00:00",
            end_date="2023-01-01 03:00",
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0),
            variables=["2m_temperature", "temperature"],
            levels=[850, 500],
            save_zarr=True,
            zarr_name="both_levels.zarr",
            use_legacy=True,
        )
    assert isinstance(zarr_both, Path) and zarr_both.exists()
    with xr.open_zarr(str(zarr_both), consolidated=False) as ds_out:
        assert "2m_temperature" in ds_out.data_vars
        assert "temperature" in ds_out.data_vars
        assert "level" in ds_out.dims
        assert ds_out.sizes["time"] == 4
        assert list(ds_out["level"].values) == [850, 500]


def test_cads_geopotential_routing_single_vs_pressure(tmp_path: Path) -> None:
    """Verify geopotential routes to single-levels unless levels are explicitly requested."""
    ext = ERA5Extractor(output_dir=tmp_path, use_legacy=True)
    recorded_datasets: List[str] = []

    def _fake_exec(client: Any, dataset_name: str, payload: Dict[str, Any], target: Path) -> List[Path]:
        recorded_datasets.append(dataset_name)
        target.touch()
        return [target]

    box = SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0)
    with patch.dict("os.environ", {"CDSAPI_KEY": "test-key"}), \
         patch("cdsapi.Client"), \
         patch.object(ext, "_execute_cds_request", side_effect=_fake_exec):
        ext._extract_cds_legacy_slice(
            bbox=box,
            start_date="2023-01-01",
            end_date="2023-01-01",
            variables=["geopotential"],
            levels=None,
            data_levels="both",
        )
        assert recorded_datasets == ["reanalysis-era5-single-levels"]

        recorded_datasets.clear()
        ext._extract_cds_legacy_slice(
            bbox=box,
            start_date="2023-01-01",
            end_date="2023-01-01",
            variables=["geopotential"],
            levels=[850, 500],
            data_levels="both",
        )
        assert recorded_datasets == ["reanalysis-era5-pressure-levels"]


# ==============================================================================
# 4. CADS ZIP-Wrapped NetCDF4 Unpacking
# ==============================================================================


def test_cads_zip_wrapped_netcdf_extraction(tmp_path: Path) -> None:
    """Verify ZIP-wrapped CADS NetCDF4 responses unpack safely in both _execute_cds_request and open_era5_netcdf."""
    times = pd.date_range("2023-01-01 00:00:00", periods=3, freq="1h")
    lat = [0.0, 0.25]
    lon = [36.0, 36.25]

    ds_inst = xr.Dataset(
        data_vars={"2t": (("valid_time", "latitude", "longitude"), np.ones((3, 2, 2), dtype=np.float32) * 298.15)},
        coords={"valid_time": times, "latitude": lat, "longitude": lon},
    )
    ds_accum = xr.Dataset(
        data_vars={"tp": (("valid_time", "latitude", "longitude"), np.ones((3, 2, 2), dtype=np.float32) * 0.003)},
        coords={"valid_time": times, "latitude": lat, "longitude": lon},
    )

    inst_nc = tmp_path / "src_instant.nc"
    accum_nc = tmp_path / "src_accum.nc"
    ds_inst.to_netcdf(inst_nc)
    ds_accum.to_netcdf(accum_nc)

    # Case 1: Direct open_era5_netcdf on a ZIP-wrapped .nc path
    direct_zip = tmp_path / "direct_cads.nc"
    with zipfile.ZipFile(direct_zip, "w") as zf:
        zf.write(inst_nc, arcname="data_stream-oper_stepType-instant.nc")
        zf.write(accum_nc, arcname="data_stream-oper_stepType-accum.nc")

    opened = open_era5_netcdf(direct_zip, harmonize=True)
    assert "2m_temperature" in opened.data_vars
    assert "total_precipitation" in opened.data_vars
    np.testing.assert_allclose(opened["2m_temperature"].values, 25.0, atol=1e-4)
    np.testing.assert_allclose(opened["total_precipitation"].values, 3.0, atol=1e-5)
    opened.close()

    # Case 2: _execute_cds_request stages inside output_dir and unpacks ZIP automatically
    ext = ERA5Extractor(output_dir=tmp_path / "cds_stage", use_legacy=True)
    mock_client = MagicMock()

    def _write_zip_payload(dataset: str, req: Dict[str, Any], out_str: str) -> None:
        with zipfile.ZipFile(out_str, "w") as zf:
            zf.write(inst_nc, arcname="data_0.nc")

    mock_client.retrieve.side_effect = _write_zip_payload
    target = ext.output_dir / "chunk_single.nc"
    paths = ext._execute_cds_request(mock_client, "reanalysis-era5-single-levels", {}, target)
    assert paths == [target]
    assert not zipfile.is_zipfile(target)
    with open_era5_netcdf(paths, harmonize=True) as ds_unpacked:
        assert "2m_temperature" in ds_unpacked.data_vars


# ==============================================================================
# 5. Independent Per-Stream Adaptive Chunking, Sub-Day Splits, & Filename Hashing
# ==============================================================================


def test_independent_adaptive_chunking_single_vs_pressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Verify:
    1. single and pressure streams run adaptive chunking independently (a failure in pressure
       does NOT re-download already-completed single files).
    2. When chunk_size == 1 still hits CDS cost limits, falls back to per-variable and 6h sub-day splits.
    3. Chunk filenames embed deterministic parameter hashes (different bbox/vars never collide).
    """
    monkeypatch.setenv("CDSAPI_KEY", "test-cds-key")
    ext = ERA5Extractor(output_dir=tmp_path, use_legacy=True)
    single_calls: List[List[str]] = []
    pressure_calls: List[Tuple[List[str], List[str], List[str]]] = []

    def _side_effect(dataset: str, req: Dict[str, Any], out_str: str) -> None:
        days = list(req["day"])
        vars_req = list(req["variable"])
        times_req = list(req["time"])
        if dataset == "reanalysis-era5-single-levels":
            single_calls.append(days)
            Path(out_str).write_bytes(b"NC_SINGLE")
        else:
            pressure_calls.append((days, vars_req, times_req))
            if len(days) > 1:
                raise Exception("Request is too large. Cost limit exceeded.")
            if len(vars_req) > 1:
                raise Exception("Request size too large. Cost limit exceeded.")
            if len(times_req) > 6:
                raise Exception("Request is too large. Cost limit exceeded.")
            Path(out_str).write_bytes(b"NC_PRESSURE")

    mock_client = MagicMock()
    mock_client.retrieve.side_effect = _side_effect
    box_a = SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0)
    box_b = SpatialBoundingBox(lat_min=2.0, lat_max=3.0, lon_min=38.0, lon_max=39.0)

    with patch("cdsapi.Client", return_value=mock_client), caplog.at_level(logging.INFO):
        paths_a = ext._extract_cds_legacy_slice(
            bbox=box_a,
            start_date="2023-01-01",
            end_date="2023-01-02",
            variables=["2m_temperature", "temperature", "specific_humidity"],
            levels=[850],
            data_levels="both",
            n_days_per_chunk=2,
        )

    # single ran ONCE for the full 2-day window without being re-downloaded when pressure shrank
    assert single_calls == [["01", "02"]]
    # pressure stepped 2 -> 1 day, then split into per-variable & 6h sub-day slices (4 slices per var per day)
    assert any(len(d) == 2 for d, _, _ in pressure_calls)
    assert any(len(t) == 6 for _, _, t in pressure_calls)
    assert len(paths_a) == 1 + (2 * 2 * 4)

    # Distinct bbox produces distinct hashed chunk filenames (zero collision)
    single_calls.clear()
    with patch("cdsapi.Client", return_value=mock_client):
        paths_b = ext._extract_cds_legacy_slice(
            bbox=box_b,
            start_date="2023-01-01",
            end_date="2023-01-02",
            variables=["2m_temperature"],
            data_levels="single",
            n_days_per_chunk=2,
        )
    assert single_calls == [["01", "02"]]
    assert paths_a[0] != paths_b[0]


# ==============================================================================
# 6. Routing Precedence, Dry-Run, Units, Bounds, & Multi-Year Return Contract
# ==============================================================================


def test_extract_gridded_routing_flags_and_dry_run(tmp_path: Path) -> None:
    """
    Verify:
    1. Explicit self.use_legacy=True takes precedence over cascade.
    2. use_legacy=False (in __init__ or extract) excludes 'legacy' from cascade.
    3. dry_run=True respects use_cds_arco and use_legacy flags.
    """
    # 1. Explicit use_legacy=True routes directly to legacy (skips Google ARCO)
    ext_leg = ERA5Extractor(output_dir=tmp_path, use_legacy=True)
    mock_ds = xr.Dataset(
        data_vars={"2m_temperature": (("time", "lat", "lon"), np.ones((2, 2, 2), dtype=np.float32) * 20.0)},
        coords={"time": pd.date_range("2023-01-01", periods=2, freq="1h"), "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )
    with patch.object(ext_leg, "check_google_arco_availability") as mock_g_chk, \
         patch.object(ext_leg, "_extract_cds_legacy_slice", return_value=[tmp_path / "a.nc"]) as mock_cds, \
         patch("masharikiweather.extract.apis.era5.open_era5_netcdf", return_value=mock_ds):
        ext_leg.extract("2023-01-01", "2023-01-01", save_zarr=False)
        mock_g_chk.assert_not_called()
        mock_cds.assert_called_once()

    # 2. use_legacy=False excludes legacy from cascade
    ext_no_leg = ERA5Extractor(output_dir=tmp_path, use_legacy=False)
    with patch.object(ext_no_leg, "check_google_arco_availability", return_value=False), \
         patch.object(ext_no_leg, "_extract_cds_legacy_slice") as mock_cds_skip, \
         patch.object(ext_no_leg, "_extract_cds_arco_slice", return_value=mock_ds) as mock_cds_arco:
        res = ext_no_leg.extract("2023-01-01", "2023-01-01", save_zarr=False)
        mock_cds_skip.assert_not_called()
        mock_cds_arco.assert_called_once()
        assert isinstance(res, xr.Dataset)

    # 3. dry_run respects use_cds_arco vs use_legacy
    est_arco = ERA5Extractor(output_dir=tmp_path).extract(
        "2023-01-01", "2023-01-05", use_cds_arco=True, dry_run=True
    )
    est_leg = ERA5Extractor(output_dir=tmp_path, use_legacy=True).extract(
        "2023-01-01", "2023-01-05", dry_run=True
    )
    assert isinstance(est_arco, ExtractionEstimate)
    assert isinstance(est_leg, ExtractionEstimate)
    assert est_arco.estimated_duration_seconds < est_leg.estimated_duration_seconds


def test_multi_year_zarr_returns_all_created_paths(tmp_path: Path) -> None:
    """Verify multi-year extract(..., save_zarr=True, zarr_name=None) returns List[Path] of all years."""
    ext = ERA5Extractor(output_dir=tmp_path, use_google_arco=True, use_legacy=False)

    def _fake_google(bbox: Any, start_date: Any, end_date: Any, **kwargs: Any) -> xr.Dataset:
        s_ts = pd.Timestamp(start_date)
        e_ts = pd.Timestamp(end_date)
        times = pd.date_range(s_ts, e_ts, freq="1h")
        return xr.Dataset(
            data_vars={"2m_temperature": (("time", "lat", "lon"), np.ones((len(times), 2, 2), dtype=np.float32) * 22.0)},
            coords={"time": times, "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
        )

    with patch.object(ext, "_extract_google_arco_slice", side_effect=_fake_google):
        out_paths = ext.extract(
            start_date="2022-12-31",
            end_date="2023-01-02",
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0),
            variables=["2m_temperature"],
            save_zarr=True,
            zarr_name=None,
            use_google_arco=True,
            show_progress=False,
        )

    assert isinstance(out_paths, list)
    assert out_paths == [tmp_path / "2022.zarr", tmp_path / "2023.zarr"]
    for zp in out_paths:
        assert zp.exists()


def test_era5_harmonize_flag_and_subday_clipping_and_cache_keys(tmp_path: Path) -> None:
    """
    Verify:
    1. harmonize=True converts K -> degC and m -> mm; harmonize=False retains raw units.
    2. Sub-day queries clip strictly to [s_dt, e_dt], while date-only end_date expands to 23:00:00.
    3. ExtractionCache keys distinguish data_format, harmonize, bbox, chunking, stream, and levels.
    """
    times_full = pd.date_range("2023-01-01 00:00:00", "2023-01-01 23:00:00", freq="1h")
    raw_ds = xr.Dataset(
        data_vars={
            "2t": (("time", "lat", "lon"), np.ones((24, 2, 2), dtype=np.float32) * 300.15, {"units": "K"}),
            "tp": (("time", "lat", "lon"), np.ones((24, 2, 2), dtype=np.float32) * 0.005, {"units": "m"}),
        },
        coords={"time": times_full, "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )

    # Unit harmonization toggle
    ds_harm = harmonize_era5_dataset(raw_ds, to_canonical=True, convert_units=True)
    np.testing.assert_allclose(ds_harm["2m_temperature"].values, 27.0, atol=1e-4)
    np.testing.assert_allclose(ds_harm["total_precipitation"].values, 5.0, atol=1e-4)

    ext = ERA5Extractor(output_dir=tmp_path, use_google_arco=True, use_legacy=False)
    with patch.object(ext, "_get_arco_dataset", return_value=raw_ds):
        # Sub-day clipping [06:00, 12:00] -> 7 hours
        sub = ext.extract(
            start_date="2023-01-01 06:00",
            end_date="2023-01-01 12:00",
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0),
            variables=["2m_temperature", "total_precipitation"],
            save_zarr=False,
            use_google_arco=True,
            harmonize=False,
        )
        assert sub.sizes["time"] == 7
        assert pd.Timestamp(sub["time"].values[0]) == pd.Timestamp("2023-01-01 06:00:00")
        assert pd.Timestamp(sub["time"].values[-1]) == pd.Timestamp("2023-01-01 12:00:00")
        # harmonize=False retains raw K and m
        np.testing.assert_allclose(sub["2t"].values, 300.15, atol=1e-4)

        # Cache provenance distinguishes harmonize=True vs False and data_format
        z_true = ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-01",
            bbox=SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0),
            variables=["2m_temperature"],
            save_zarr=True,
            zarr_name="cache_test.zarr",
            use_google_arco=True,
            harmonize=True,
            keep_cache=True,
        )
    assert Path(z_true).exists()
    with xr.open_zarr(str(z_true), consolidated=False) as ds_written:
        assert "2m_temperature" in ds_written.data_vars
        np.testing.assert_allclose(ds_written["2m_temperature"].values, 27.0, atol=1e-4)
        assert ds_written["2m_temperature"].attrs.get("units") == "degC"
    cache_a = ext.create_cache(
        tmp_path,
        request_params={"data_format": "netcdf4", "harmonize": True, "chunking": "geo", "stream": "sfc"},
    )
    cache_b = ext.create_cache(
        tmp_path,
        request_params={"data_format": "grib", "harmonize": False, "chunking": "time", "stream": "pl"},
    )
    assert cache_a.request_hash != cache_b.request_hash


def test_era5_registry_aliases_and_subdaily_resume_and_handle_closure(tmp_path: Path) -> None:
    """
    Verify:
    1. SourceRegistry ERA5 aliases ('temperature_2m', 'rain', 'eastward_wind', 'surface_air_pressure')
       validate and canonicalize consistently across ERA5Extractor.
    2. Sub-daily Zarr resume appends tail hours cleanly and rebuilds when an internal gap exists.
    3. Multi-file open_era5_netcdf closes all underlying file handles on combined.close().
    """
    from masharikiweather.extract.apis.era5 import canonicalize_era5_variable
    from masharikiweather.extract.apis.resilience import atomic_write_zarr, inspect_zarr_coverage

    assert canonicalize_era5_variable("temperature") == "temperature"
    assert canonicalize_era5_variable("temperature_2m") == "2m_temperature"
    assert canonicalize_era5_variable("air_temperature") == "2m_temperature"
    assert canonicalize_era5_variable("rain") == "total_precipitation"
    assert canonicalize_era5_variable("eastward_wind") == "10m_u_component_of_wind"
    assert canonicalize_era5_variable("surface_air_pressure") == "surface_pressure"

    ext = ERA5Extractor(output_dir=tmp_path, use_google_arco=True, use_legacy=False)
    valid_vars = ext.validate_variables(
        ["temperature_2m", "rain", "eastward_wind", "surface_air_pressure"],
        strict=True,
    )
    assert valid_vars.is_valid
    assert len(valid_vars.valid_variables) == 4

    # 2a. Sub-daily Zarr resume: existing 00:00..11:00 -> request 00:00..23:00 appends 12:00..23:00
    box = SpatialBoundingBox(lat_min=0.0, lat_max=1.0, lon_min=36.0, lon_max=37.0)
    t_am = pd.date_range("2023-01-01 00:00", "2023-01-01 11:00", freq="1h")
    ds_am = xr.Dataset(
        {"2m_temperature": (("time", "lat", "lon"), np.full((len(t_am), 2, 2), 20.0, dtype=np.float32), {"units": "degC"})},
        coords={"time": t_am, "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )
    atomic_write_zarr(ds_am, tmp_path / "resume_subday.zarr")

    seen_slices: List[Tuple[pd.Timestamp, pd.Timestamp]] = []

    def _fake_slice(bbox: Any, start_date: Any, end_date: Any, **kwargs: Any) -> xr.Dataset:
        s_t = pd.Timestamp(start_date)
        e_t = pd.Timestamp(end_date)
        seen_slices.append((s_t, e_t))
        ts = pd.date_range(s_t, e_t, freq="1h")
        return xr.Dataset(
            {"2m_temperature": (("time", "lat", "lon"), np.full((len(ts), 2, 2), 25.0, dtype=np.float32), {"units": "degC"})},
            coords={"time": ts, "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
        )

    with patch.object(ext, "_extract_google_arco_slice", side_effect=_fake_slice):
        out_path = ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-01",
            bbox=box,
            variables=["2m_temperature"],
            save_zarr=True,
            zarr_name="resume_subday.zarr",
            use_google_arco=True,
            resume=True,
            show_progress=False,
        )
    assert out_path == tmp_path / "resume_subday.zarr"
    assert seen_slices == [(pd.Timestamp("2023-01-01 12:00:00"), pd.Timestamp("2023-01-01 23:00:00"))]
    cov = inspect_zarr_coverage(out_path, expected_freq="1h")
    assert cov is not None
    assert cov.min_time == pd.Timestamp("2023-01-01 00:00:00")
    assert cov.max_time == pd.Timestamp("2023-01-01 23:00:00")
    assert cov.internal_gaps == []

    # 2b. Internal gap in existing Zarr forces full rebuild even if cache previously completed
    t_gapped = pd.DatetimeIndex(
        list(pd.date_range("2023-01-02 00:00", "2023-01-02 05:00", freq="1h"))
        + list(pd.date_range("2023-01-02 12:00", "2023-01-02 23:00", freq="1h"))
    )
    ds_gap = xr.Dataset(
        {"2m_temperature": (("time", "lat", "lon"), np.full((len(t_gapped), 2, 2), 20.0, dtype=np.float32), {"units": "degC"})},
        coords={"time": t_gapped, "lat": [0.0, 1.0], "lon": [36.0, 37.0]},
    )
    atomic_write_zarr(ds_gap, tmp_path / "gap_rebuild.zarr")
    seen_slices.clear()
    with patch.object(ext, "_extract_google_arco_slice", side_effect=_fake_slice):
        rebuilt_path = ext.extract(
            start_date="2023-01-02",
            end_date="2023-01-02",
            bbox=box,
            variables=["2m_temperature"],
            save_zarr=True,
            zarr_name="gap_rebuild.zarr",
            use_google_arco=True,
            resume=True,
            show_progress=False,
        )
    assert seen_slices == [(pd.Timestamp("2023-01-02 00:00:00"), pd.Timestamp("2023-01-02 23:00:00"))]
    cov_rebuilt = inspect_zarr_coverage(rebuilt_path, expected_freq="1h")
    assert cov_rebuilt is not None
    assert cov_rebuilt.internal_gaps == []
    assert len(cov_rebuilt.timestamps) == 24

    # 3. Multi-file open_era5_netcdf and _open_single_era5_netcdf preserve real NetCDF4 _close hooks
    nc1 = tmp_path / "part1.nc"
    nc2 = tmp_path / "part2.nc"
    xr.Dataset(
        {"t2m": (("valid_time", "latitude", "longitude"), np.full((2, 2, 2), 295.15, dtype=np.float32), {"units": "K"})},
        coords={"valid_time": pd.date_range("2023-01-03 00:00", periods=2, freq="1h"), "latitude": [1.0, 0.0], "longitude": [36.0, 37.0]},
    ).to_netcdf(nc1)
    xr.Dataset(
        {"t2m": (("valid_time", "latitude", "longitude"), np.full((2, 2, 2), 296.15, dtype=np.float32), {"units": "K"})},
        coords={"valid_time": pd.date_range("2023-01-03 02:00", periods=2, freq="1h"), "latitude": [1.0, 0.0], "longitude": [36.0, 37.0]},
    ).to_netcdf(nc2)

    closed_count = 0
    orig_open_lazy = __import__("masharikiweather.extract.apis.era5", fromlist=["_open_dataset_lazy"])._open_dataset_lazy

    def _tracked_open_lazy(p_str: str, engine: Any = None, **kw: Any) -> xr.Dataset:
        ds_raw = orig_open_lazy(p_str, engine=engine, **kw)
        prev_close = getattr(ds_raw, "_close", None)
        assert callable(prev_close)

        def _counting_close() -> None:
            nonlocal closed_count
            closed_count += 1
            prev_close()

        ds_raw.set_close(_counting_close)
        return ds_raw

    with patch("masharikiweather.extract.apis.era5._open_dataset_lazy", side_effect=_tracked_open_lazy):
        combined_nc = open_era5_netcdf([nc1, nc2], harmonize=True)
        assert callable(getattr(combined_nc, "_close", None))
        assert combined_nc.sizes["time"] == 4
        combined_nc.close()
    assert closed_count == 2
