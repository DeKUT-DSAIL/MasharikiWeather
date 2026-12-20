"""
Unit and regression test suite for MasharikiWeather IMERG and ERA5 pipeline
resilience fixes (weaknesses W1 through W11b).

All tests are 100% offline, deterministic, free of hardcoded filesystem paths,
and clean up any mutated process-wide state (CRS circuit breakers, environment
variables) upon completion.
"""

from __future__ import annotations

import builtins
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from masharikiweather.extract.apis import base as base_mod
from masharikiweather.extract.apis import era5 as era5_mod
from masharikiweather.extract.apis import imerg as imerg_mod
from masharikiweather.extract.apis import resilience as resilience_mod
from masharikiweather.extract.apis.base import (
    SpatialBoundingBox,
    WGS84_CF_ATTRIBUTES,
    _get_wgs84_cf_attributes,
    _reset_crs_circuit_breakers,
    enforce_wgs84_crs,
)
from masharikiweather.extract.apis.era5 import (
    DEFAULT_GOOGLE_ARCO_URL,
    ERA5Extractor,
    _build_checkpoint_windows,
)
from masharikiweather.extract.apis.imerg import (
    DEFAULT_ZARR_CHUNKS,
    IMERGExtractor,
    IMERGResult,
    _compile_imerg_batch_numpy,
    _read_hdf5_granule,
    _read_hdf5_granule_arrays,
    _resolve_imerg_stage_and_backend,
)
from masharikiweather.extract.apis.resilience import (
    _get_cgroup_available_memory_mb,
    _get_slurm_available_memory_mb,
    _parse_slurm_memory_mb,
    append_to_zarr,
    atomic_write_zarr,
    get_available_memory_mb,
    get_process_rss_mb,
)
from masharikiweather.extract.apis.units import convert_dataset_units
from masharikiweather.extract.pipelines import extract_gridded


# =====================================================================
# Shared Fixtures & Synthetic Data Builders
# =====================================================================


@pytest.fixture
def reset_crs_state() -> Iterator[None]:
    """Ensure CRS circuit breakers and LRU cache start and end cleanly."""
    _reset_crs_circuit_breakers()
    try:
        yield
    finally:
        _reset_crs_circuit_breakers()


@pytest.fixture
def clean_slurm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove Slurm memory/CPU environment variables for deterministic tests."""
    for env_key in (
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
    ):
        monkeypatch.delenv(env_key, raising=False)


def _write_synthetic_imerg_h5(
    path: Path,
    *,
    timestamp: pd.Timestamp,
    lat: Optional[np.ndarray] = None,
    lon: Optional[np.ndarray] = None,
    var_name: str = "precipitation",
    values: Optional[np.ndarray] = None,
    units: str = "mm/hr",
    fill_value: float = -9999.9,
    lon_first: bool = True,
    extra_vars: Optional[Dict[str, Tuple[np.ndarray, Dict[str, Any]]]] = None,
) -> Path:
    """Create a synthetic IMERG HDF5 granule file on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lat_arr = np.asarray(
        lat if lat is not None else np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64),
        dtype=np.float64,
    )
    lon_arr = np.asarray(
        lon if lon is not None else np.array([35.5, 36.5, 37.5], dtype=np.float64),
        dtype=np.float64,
    )
    if values is None:
        shape = (1, len(lon_arr), len(lat_arr)) if lon_first else (1, len(lat_arr), len(lon_arr))
        payload = np.full(shape, 4.0, dtype=np.float32)
    else:
        payload = np.asarray(values, dtype=np.float32)

    epoch = pd.Timestamp("1980-01-06 00:00:00")
    seconds_since_epoch = (timestamp - epoch).total_seconds()

    with h5py.File(str(path), "w") as h5f:
        grid = h5f.create_group("Grid")
        ds_lat = grid.create_dataset("lat", data=lat_arr)
        ds_lat.attrs["units"] = "degrees_north"
        ds_lon = grid.create_dataset("lon", data=lon_arr)
        ds_lon.attrs["units"] = "degrees_east"
        ds_time = grid.create_dataset("time", data=np.array([seconds_since_epoch], dtype=np.float64))
        ds_time.attrs["units"] = "seconds since 1980-01-06 00:00:00Z"

        ds_var = grid.create_dataset(var_name, data=payload)
        ds_var.attrs["units"] = units
        ds_var.attrs["_FillValue"] = np.float32(fill_value)
        ds_var.attrs["long_name"] = "Synthetic IMERG precipitation rate"

        if extra_vars:
            for extra_name, (extra_data, extra_attrs) in extra_vars.items():
                ds_extra = grid.create_dataset(extra_name, data=extra_data)
                for ak, av in extra_attrs.items():
                    ds_extra.attrs[ak] = av

    return path


def _imerg_granule_filename(ts: pd.Timestamp) -> str:
    """Build a canonical NASA GPM IMERG half-hourly filename for ``ts``."""
    end_ts = ts + pd.Timedelta(minutes=29, seconds=59)
    return (
        f"3B-HHR.MS.MRG.3IMERG.{ts.strftime('%Y%m%d')}-"
        f"S{ts.strftime('%H%M%S')}-E{end_ts.strftime('%H%M%S')}.0000.V07B.HDF5"
    )


def _make_era5_hourly_dataset(
    start: str,
    periods: int,
    *,
    include_static: bool = True,
    static_offset: float = 0.0,
    temp_offset: float = 0.0,
    lat: Optional[np.ndarray] = None,
    lon: Optional[np.ndarray] = None,
    extra_var: Optional[str] = None,
) -> xr.Dataset:
    """Build a synthetic hourly ERA5 Dataset with optional static 2D fields."""
    times = pd.date_range(start, periods=periods, freq="1h")
    lat_arr = np.asarray(
        lat if lat is not None else np.array([-1.0, -0.5, 0.0, 0.5], dtype=np.float64),
        dtype=np.float64,
    )
    lon_arr = np.asarray(
        lon if lon is not None else np.array([35.0, 35.5, 36.0], dtype=np.float64),
        dtype=np.float64,
    )
    base = np.arange(periods * len(lat_arr) * len(lon_arr), dtype=np.float32).reshape(
        periods, len(lat_arr), len(lon_arr)
    )
    t2m = (290.0 + temp_offset + 0.01 * base).astype(np.float32)

    data_vars: Dict[str, Any] = {
        "2m_temperature": (
            ("time", "lat", "lon"),
            t2m,
            {"units": "K", "long_name": "2 metre temperature"},
        )
    }
    if include_static:
        lsm = np.full((len(lat_arr), len(lon_arr)), 0.75 + static_offset, dtype=np.float32)
        geopot = np.full((len(lat_arr), len(lon_arr)), 15000.0 + static_offset, dtype=np.float32)
        soil = np.full((len(lat_arr), len(lon_arr)), 3.0 + static_offset, dtype=np.float32)
        data_vars["land_sea_mask"] = (("lat", "lon"), lsm, {"units": "1"})
        data_vars["geopotential_at_surface"] = (("lat", "lon"), geopot, {"units": "m2 s-2"})
        data_vars["soil_type"] = (("lat", "lon"), soil, {"units": "1"})
    if extra_var is not None:
        data_vars[extra_var] = (
            ("time", "lat", "lon"),
            np.ones((periods, len(lat_arr), len(lon_arr)), dtype=np.float32),
            {"units": "1"},
        )

    ds = xr.Dataset(
        data_vars,
        coords={"time": times, "lat": lat_arr, "lon": lon_arr},
    )
    return enforce_wgs84_crs(ds, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)


# =====================================================================
# W1: cgroup & Slurm Memory Budgeting + Process RSS
# =====================================================================


class TestW1MemoryBudgetingAndRSS:
    """Tests for cgroup v2/v1, Slurm memory limits, process RSS, and min budgeting."""

    def test_cgroup_v2_unlimited_vs_bounded_and_ancestors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(resilience_mod.sys, "platform", "linux")
        cg_root = tmp_path / "sys_cgroup"
        proc_cg = tmp_path / "proc_cgroup"
        job_dir = cg_root / "slurm" / "job_101"
        job_dir.mkdir(parents=True)
        proc_cg.write_text("0::/slurm/job_101\n", encoding="utf-8")

        # 1. Unlimited ("max") across hierarchy -> returns None
        (job_dir / "memory.max").write_text("max\n", encoding="utf-8")
        (job_dir / "memory.current").write_text(str(512 * 1024 * 1024) + "\n", encoding="utf-8")
        (cg_root / "slurm" / "memory.max").write_text("max\n", encoding="utf-8")
        (cg_root / "memory.max").write_text("max\n", encoding="utf-8")
        assert _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root) is None

        # 2. Numeric byte limit on job cgroup: 4 GiB max, 1 GiB current -> 3072 MiB
        (job_dir / "memory.max").write_text(str(4 * 1024**3) + "\n", encoding="utf-8")
        (job_dir / "memory.current").write_text(str(1 * 1024**3) + "\n", encoding="utf-8")
        avail = _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root)
        assert avail == pytest.approx(3072.0)

        # 3. Tighter ancestor limit takes precedence (minimum across hierarchy)
        (cg_root / "slurm" / "memory.max").write_text(str(2 * 1024**3) + "\n", encoding="utf-8")
        (cg_root / "slurm" / "memory.current").write_text(str(1536 * 1024**2) + "\n", encoding="utf-8")
        avail_min = _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root)
        assert avail_min == pytest.approx(512.0)

        # 4. Usage >= limit clamps cleanly to 0.0
        (job_dir / "memory.current").write_text(str(5 * 1024**3) + "\n", encoding="utf-8")
        avail_clamped = _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root)
        assert avail_clamped == 0.0

    def test_cgroup_v1_unlimited_sentinel_vs_bounded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(resilience_mod.sys, "platform", "linux")
        cg_root = tmp_path / "sys_cgroup"
        proc_cg = tmp_path / "proc_cgroup"
        v1_job = cg_root / "memory" / "slurm" / "job_202"
        v1_job.mkdir(parents=True)
        proc_cg.write_text("4:memory:/slurm/job_202\n", encoding="utf-8")

        # 1. Unlimited sentinel (>= 1 << 60) -> returns None
        unlimited_val = (1 << 60) + 4096
        (v1_job / "memory.limit_in_bytes").write_text(f"{unlimited_val}\n", encoding="utf-8")
        (v1_job / "memory.usage_in_bytes").write_text(str(256 * 1024**2) + "\n", encoding="utf-8")
        assert _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root) is None

        # 2. Bounded cgroup v1 limit: 2 GiB limit, 512 MiB usage -> 1536 MiB
        (v1_job / "memory.limit_in_bytes").write_text(str(2 * 1024**3) + "\n", encoding="utf-8")
        (v1_job / "memory.usage_in_bytes").write_text(str(512 * 1024**2) + "\n", encoding="utf-8")
        avail = _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root)
        assert avail == pytest.approx(1536.0)

        # 3. Usage exceeding limit clamps to 0.0
        (v1_job / "memory.usage_in_bytes").write_text(str(3 * 1024**3) + "\n", encoding="utf-8")
        assert _get_cgroup_available_memory_mb(proc_cgroup_path=proc_cg, cgroup_root=cg_root) == 0.0

    def test_slurm_memory_per_node_and_unit_suffixes(
        self, clean_slurm_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert _get_slurm_available_memory_mb() is None
        assert _parse_slurm_memory_mb("2048") == pytest.approx(2048.0)
        assert _parse_slurm_memory_mb("4G") == pytest.approx(4096.0)
        assert _parse_slurm_memory_mb("4096M") == pytest.approx(4096.0)
        assert _parse_slurm_memory_mb("1048576K") == pytest.approx(1024.0)
        assert _parse_slurm_memory_mb("1T") == pytest.approx(1024.0 * 1024.0)
        assert _parse_slurm_memory_mb("invalid") is None

        # Plain MB minus mocked RSS
        monkeypatch.setenv("SLURM_MEM_PER_NODE", "8192")
        monkeypatch.setattr(resilience_mod, "get_process_rss_mb", lambda: 1024.0)
        assert _get_slurm_available_memory_mb() == pytest.approx(7168.0)

        # Suffix "8G" minus mocked RSS
        monkeypatch.setenv("SLURM_MEM_PER_NODE", "8G")
        assert _get_slurm_available_memory_mb() == pytest.approx(7168.0)

        # RSS exceeding allocation clamps cleanly to >= 0
        monkeypatch.setattr(resilience_mod, "get_process_rss_mb", lambda: 12000.0)
        assert _get_slurm_available_memory_mb() == 0.0

    def test_slurm_memory_per_cpu_times_cpus_per_task(
        self, clean_slurm_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
        monkeypatch.setattr(resilience_mod, "get_process_rss_mb", lambda: 512.0)
        assert _get_slurm_available_memory_mb() == pytest.approx(7680.0)

        # Fallback to SLURM_CPUS_ON_NODE format "3(x2)" when SLURM_CPUS_PER_TASK is absent
        monkeypatch.delenv("SLURM_CPUS_PER_TASK")
        monkeypatch.setenv("SLURM_CPUS_ON_NODE", "3(x2)")
        assert _get_slurm_available_memory_mb() == pytest.approx(2048.0 * 3.0 - 512.0)

        # RSS exceeding CPU allocation clamps to 0.0
        monkeypatch.setattr(resilience_mod, "get_process_rss_mb", lambda: 99999.0)
        assert _get_slurm_available_memory_mb() == 0.0

    def test_get_available_memory_mb_returns_minimum_across_sources(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(resilience_mod, "_get_host_available_memory_mb", lambda: 64000.0)
        monkeypatch.setattr(resilience_mod, "_get_cgroup_available_memory_mb", lambda: 4096.0)
        monkeypatch.setattr(resilience_mod, "_get_slurm_available_memory_mb", lambda: 8192.0)
        assert get_available_memory_mb() == pytest.approx(4096.0)

        # Slurm smaller than cgroup and host
        monkeypatch.setattr(resilience_mod, "_get_slurm_available_memory_mb", lambda: 1500.0)
        assert get_available_memory_mb() == pytest.approx(1500.0)

        # Host smaller than cgroup and Slurm
        monkeypatch.setattr(resilience_mod, "_get_host_available_memory_mb", lambda: 900.0)
        assert get_available_memory_mb() == pytest.approx(900.0)

        # All sources unavailable -> None
        monkeypatch.setattr(resilience_mod, "_get_host_available_memory_mb", lambda: None)
        monkeypatch.setattr(resilience_mod, "_get_cgroup_available_memory_mb", lambda: None)
        monkeypatch.setattr(resilience_mod, "_get_slurm_available_memory_mb", lambda: None)
        assert get_available_memory_mb() is None

    def test_get_process_rss_mb_reads_proc_status_and_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_status = tmp_path / "proc_self_status"
        fake_status.write_text(
            "Name:\tpython\nVmPeak:\t524288 kB\nVmRSS:\t262144 kB\nThreads:\t1\n",
            encoding="utf-8",
        )
        real_path_cls = Path

        def _patched_path(p: Any, *args: Any) -> Path:
            if str(p) == "/proc/self/status" and not args:
                return fake_status
            return real_path_cls(p, *args)

        monkeypatch.setattr(resilience_mod, "Path", _patched_path)
        assert get_process_rss_mb() == pytest.approx(256.0)

        # Missing /proc/self/status falls back to psutil
        fake_missing = tmp_path / "missing_status"
        monkeypatch.setattr(
            resilience_mod,
            "Path",
            lambda p, *args: fake_missing if str(p) == "/proc/self/status" and not args else real_path_cls(p, *args),
        )
        fake_psutil = SimpleNamespace(
            Process=lambda: SimpleNamespace(
                memory_info=lambda: SimpleNamespace(rss=128 * 1024 * 1024)
            )
        )
        monkeypatch.setitem(resilience_mod.sys.modules, "psutil", fake_psutil)
        assert get_process_rss_mb() == pytest.approx(128.0)

        # When psutil also fails, returns None cleanly
        real_import = builtins.__import__

        def _failing_psutil_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "psutil":
                raise ImportError("psutil unavailable")
            return real_import(name, *args, **kwargs)

        monkeypatch.delitem(resilience_mod.sys.modules, "psutil", raising=False)
        monkeypatch.setattr(builtins, "__import__", _failing_psutil_import)
        assert get_process_rss_mb() is None


# =====================================================================
# W2a / W2b / W3 / W11b: IMERG NumPy Batch Buffer & CRS Caching / Circuit Breaker
# =====================================================================


class TestW2W3W11bIMERGBatchNumpyAndCRS:
    """Tests for NumPy batch compilation equivalence, CRS caching, and circuit breakers."""

    def test_numpy_batch_numerical_equivalence_and_physical_handling(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        # Descending latitude and [0, 360) longitudes crossing negative/positive values
        lat_desc = np.array([2.0, 1.0, 0.0, -1.0], dtype=np.float64)
        lon_360 = np.array([358.5, 359.5, 0.5, 1.5], dtype=np.float64)
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=2.5, lon_min=-2.0, lon_max=2.0)

        timestamps = [
            pd.Timestamp("2023-05-01 00:00:00"),
            pd.Timestamp("2023-05-01 00:30:00"),
            pd.Timestamp("2023-05-01 01:00:00"),
        ]
        h5_paths: List[Path] = []
        for idx, ts in enumerate(timestamps):
            # Shape (1, N_lon, N_lat) matching native IMERG HDF5 storage
            arr = np.full((1, len(lon_360), len(lat_desc)), 2.0 * (idx + 1), dtype=np.float32)
            arr[0, 0, 0] = -9999.9  # fill sentinel -> NaN
            arr[0, 1, 1] = -0.75    # unphysical negative -> NaN
            arr[0, 2, 2] = 0.0      # dry pixel preserved as 0.0
            arr[0, 3, 3] = 12.5 + idx
            p = _write_synthetic_imerg_h5(
                tmp_path / f"g_{idx}.HDF5",
                timestamp=ts,
                lat=lat_desc,
                lon=lon_360,
                var_name="precipitation",
                values=arr,
                lon_first=True,
            )
            h5_paths.append(p)

        # Reference path: per-granule _read_hdf5_granule -> xr.concat -> convert_dataset_units -> enforce_wgs84_crs
        ref_raw_parts = [
            _read_hdf5_granule(p, bbox=bbox, variables=["total_precipitation"], harmonize=False, enforce_crs=False)
            for p in h5_paths
        ]
        ref_concat = xr.concat(ref_raw_parts, dim="time").rename({"precipitation": "total_precipitation"})
        ref_converted = convert_dataset_units(ref_concat, step_seconds=1800.0)
        ref_ds = enforce_wgs84_crs(ref_converted, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

        # Fast path: _read_hdf5_granule_arrays -> _compile_imerg_batch_numpy
        payloads = [
            _read_hdf5_granule_arrays(p, bbox=bbox, variables=["total_precipitation"], harmonize=True, step_seconds=1800.0)
            for p in h5_paths
        ]
        fast_ds = _compile_imerg_batch_numpy(payloads, harmonize=True, enforce_crs=True)
        assert fast_ds is not None

        # Verify coordinates sorted ascending & longitudes wrapped to [-180, 180]
        np.testing.assert_allclose(fast_ds["lat"].values, np.array([-1.0, 0.0, 1.0, 2.0]))
        np.testing.assert_allclose(fast_ds["lon"].values, np.array([-1.5, -0.5, 0.5, 1.5]))
        np.testing.assert_array_equal(fast_ds["time"].values, ref_ds["time"].values)

        # Verify exact numerical equivalence including NaN positions
        assert fast_ds["total_precipitation"].dtype == np.float32
        np.testing.assert_allclose(
            fast_ds["total_precipitation"].values,
            ref_ds["total_precipitation"].values,
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )
        # Verify rate-to-depth conversion (mm/h * 0.5 -> mm) and non-negativity
        valid_vals = fast_ds["total_precipitation"].values
        finite_vals = valid_vals[np.isfinite(valid_vals)]
        assert bool(np.all(finite_vals >= 0.0))
        # Spot-check (t=0, lat=-1.0 [orig idx 3], lon=1.5 [orig idx 3]): 12.5 mm/h * 0.5h = 6.25 mm
        assert float(fast_ds["total_precipitation"].sel(time=timestamps[0], lat=-1.0, lon=1.5)) == pytest.approx(6.25)
        # Spot-check masked fill sentinel (lat=2.0 [orig 0], lon=-1.5 [orig 0]) and negative (lat=1.0, lon=-0.5)
        assert np.isnan(float(fast_ds["total_precipitation"].sel(time=timestamps[0], lat=2.0, lon=-1.5)))
        assert np.isnan(float(fast_ds["total_precipitation"].sel(time=timestamps[0], lat=1.0, lon=-0.5)))
        assert fast_ds["total_precipitation"].attrs.get("units") == "mm"
        assert fast_ds["total_precipitation"].attrs.get("grid_mapping") == "spatial_ref"

    def test_numpy_batch_duplicate_and_unsorted_timestamps(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        t0 = pd.Timestamp("2023-06-01 00:00:00")
        t1 = pd.Timestamp("2023-06-01 00:30:00")
        t2 = pd.Timestamp("2023-06-01 01:00:00")

        # Unsorted with duplicate t1 (first occurrence has rate 10.0, duplicate has rate 99.0)
        specs = [
            ("g_t2.HDF5", t2, 6.0),
            ("g_t1_first.HDF5", t1, 10.0),
            ("g_t0.HDF5", t0, 2.0),
            ("g_t1_dup.HDF5", t1, 99.0),
        ]
        payloads = []
        for fname, ts, rate_val in specs:
            p = _write_synthetic_imerg_h5(
                tmp_path / fname,
                timestamp=ts,
                values=np.full((1, 3, 4), rate_val, dtype=np.float32),
            )
            payloads.append(_read_hdf5_granule_arrays(p, harmonize=True, step_seconds=1800.0))

        ds = _compile_imerg_batch_numpy(payloads, harmonize=True, enforce_crs=True)
        assert ds is not None
        assert ds.sizes["time"] == 3
        got_times = [pd.Timestamp(t) for t in ds["time"].values]
        assert got_times == [t0, t1, t2]
        # First occurrence at t1 (10.0 mm/h * 0.5h = 5.0 mm) is deterministically kept
        assert float(ds["total_precipitation"].isel(time=0).values[0, 0]) == pytest.approx(1.0)
        assert float(ds["total_precipitation"].isel(time=1).values[0, 0]) == pytest.approx(5.0)
        assert float(ds["total_precipitation"].isel(time=2).values[0, 0]) == pytest.approx(3.0)

    def test_numpy_batch_mixed_step_seconds_cadences(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        t_hh1 = pd.Timestamp("2023-07-01 00:00:00")
        t_day = pd.Timestamp("2023-07-01 12:00:00")
        t_hh2 = pd.Timestamp("2023-07-01 23:30:00")

        p_hh2 = _write_synthetic_imerg_h5(
            tmp_path / "hh2.HDF5",
            timestamp=t_hh2,
            values=np.full((1, 3, 4), 4.0, dtype=np.float32),
        )
        p_day = _write_synthetic_imerg_h5(
            tmp_path / "day.HDF5",
            timestamp=t_day,
            values=np.full((1, 3, 4), 2.0, dtype=np.float32),
        )
        p_hh1 = _write_synthetic_imerg_h5(
            tmp_path / "hh1.HDF5",
            timestamp=t_hh1,
            values=np.full((1, 3, 4), 8.0, dtype=np.float32),
        )

        # Feed in unsorted order with mixed step_seconds (1800s and 86400s)
        payloads = [
            _read_hdf5_granule_arrays(p_hh2, harmonize=True, step_seconds=1800.0),
            _read_hdf5_granule_arrays(p_day, harmonize=True, step_seconds=86400.0),
            _read_hdf5_granule_arrays(p_hh1, harmonize=True, step_seconds=1800.0),
        ]
        ds = _compile_imerg_batch_numpy(payloads, harmonize=True, enforce_crs=True)
        assert ds is not None
        assert [pd.Timestamp(t) for t in ds["time"].values] == [t_hh1, t_day, t_hh2]
        # 8.0 * 0.5 = 4.0 mm, 2.0 * 24.0 = 48.0 mm, 4.0 * 0.5 = 2.0 mm
        assert float(ds["total_precipitation"].isel(time=0).values[0, 0]) == pytest.approx(4.0)
        assert float(ds["total_precipitation"].isel(time=1).values[0, 0]) == pytest.approx(48.0)
        assert float(ds["total_precipitation"].isel(time=2).values[0, 0]) == pytest.approx(2.0)

    def test_single_enforce_wgs84_crs_call_per_batch_and_skip_per_granule(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        paths = [
            _write_synthetic_imerg_h5(
                tmp_path / f"b_{i}.HDF5",
                timestamp=pd.Timestamp("2023-08-01 00:00:00") + pd.Timedelta(minutes=30 * i),
            )
            for i in range(5)
        ]

        with patch.object(imerg_mod, "enforce_wgs84_crs", wraps=enforce_wgs84_crs) as spy_crs:
            # _read_hdf5_granule(..., enforce_crs=False) must skip CRS enforcement
            ds_one = _read_hdf5_granule(paths[0], enforce_crs=False)
            assert spy_crs.call_count == 0
            assert "spatial_ref" not in ds_one.variables

            # _read_hdf5_granule_arrays never invokes enforce_wgs84_crs
            payloads = [_read_hdf5_granule_arrays(p, harmonize=True) for p in paths]
            assert spy_crs.call_count == 0

            # _compile_imerg_batch_numpy calls enforce_wgs84_crs exactly once for the entire batch
            ds_batch = _compile_imerg_batch_numpy(payloads, harmonize=True, enforce_crs=True)
            assert ds_batch is not None
            assert spy_crs.call_count == 1
            assert "spatial_ref" in ds_batch.variables

    def test_wgs84_cf_attributes_caching_and_mutation_isolation(
        self, reset_crs_state: None
    ) -> None:
        if not base_mod.HAS_PYPROJ or base_mod.pyproj is None:
            pytest.skip("pyproj not installed in test environment")

        with patch.object(
            base_mod.pyproj.CRS,
            "from_epsg",
            wraps=base_mod.pyproj.CRS.from_epsg,
        ) as spy_from_epsg:
            attrs_1 = _get_wgs84_cf_attributes()
            attrs_2 = _get_wgs84_cf_attributes()
            assert spy_from_epsg.call_count == 1
            assert attrs_1["epsg_code"] == "EPSG:4326"
            assert attrs_2["grid_mapping_name"] == "latitude_longitude"

            # Mutating returned dataset spatial_ref attrs cannot corrupt cached attributes
            ds_a = xr.Dataset(
                {"var": (("lat", "lon"), np.ones((2, 2), dtype=np.float32))},
                coords={"lat": [0.0, 1.0], "lon": [35.0, 36.0]},
            )
            enforced_1 = enforce_wgs84_crs(ds_a, standardize_names=False)
            enforced_1["spatial_ref"].attrs["epsg_code"] = "CORRUPTED"
            enforced_1["spatial_ref"].attrs["custom_injected"] = "bad"

            enforced_2 = enforce_wgs84_crs(ds_a, standardize_names=False)
            assert spy_from_epsg.call_count == 1
            assert enforced_2["spatial_ref"].attrs["epsg_code"] == "EPSG:4326"
            assert "custom_injected" not in enforced_2["spatial_ref"].attrs

    def test_crs_circuit_breaker_pyproj_failure_emits_single_warning(
        self, reset_crs_state: None, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_pyproj = SimpleNamespace(
            CRS=SimpleNamespace(from_epsg=MagicMock(side_effect=RuntimeError("proj.db not found")))
        )
        monkeypatch.setattr(base_mod, "HAS_PYPROJ", True)
        monkeypatch.setattr(base_mod, "pyproj", fake_pyproj)
        monkeypatch.setattr(base_mod, "HAS_RIOXARRAY", False)

        ds = xr.Dataset(
            {"precip": (("lat", "lon"), np.ones((2, 2), dtype=np.float32))},
            coords={"lat": [0.0, 1.0], "lon": [35.0, 36.0]},
        )

        with caplog.at_level(logging.WARNING, logger="MasharikiWeather.Extract.Base"):
            for _ in range(5):
                out = enforce_wgs84_crs(ds, standardize_names=False)
                assert "spatial_ref" in out.variables
                assert out["spatial_ref"].attrs["grid_mapping_name"] == "latitude_longitude"
                assert out["spatial_ref"].attrs["epsg_code"] == "EPSG:4326"
                assert out["spatial_ref"].attrs["crs_wkt"] == WGS84_CF_ATTRIBUTES["crs_wkt"]
                assert out["precip"].attrs["grid_mapping"] == "spatial_ref"

        pyproj_warnings = [
            rec for rec in caplog.records
            if rec.levelno == logging.WARNING and "pyproj EPSG:4326 CRS lookup failed" in rec.getMessage()
        ]
        assert len(pyproj_warnings) == 1
        assert fake_pyproj.CRS.from_epsg.call_count == 1

    def test_crs_circuit_breaker_rioxarray_failure_emits_single_warning(
        self, reset_crs_state: None, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not base_mod.HAS_RIOXARRAY:
            pytest.skip("rioxarray not installed in test environment")

        from rioxarray.raster_dataset import RasterDataset

        ds = xr.Dataset(
            {"precip": (("lat", "lon"), np.ones((2, 2), dtype=np.float32))},
            coords={"lat": [0.0, 1.0], "lon": [35.0, 36.0]},
        )

        with patch.object(
            RasterDataset,
            "write_crs",
            side_effect=RuntimeError("simulated rioxarray proj.db error"),
        ) as mock_write_crs:
            with caplog.at_level(logging.WARNING, logger="MasharikiWeather.Extract.Base"):
                for _ in range(5):
                    out = enforce_wgs84_crs(ds, standardize_names=False)
                    assert "spatial_ref" in out.variables
                    assert out["spatial_ref"].attrs["grid_mapping_name"] == "latitude_longitude"
                    assert out["spatial_ref"].attrs["epsg_code"] == "EPSG:4326"
                    assert "crs_wkt" in out["spatial_ref"].attrs
                    assert out["precip"].attrs["grid_mapping"] == "spatial_ref"

        rio_warnings = [
            rec for rec in caplog.records
            if rec.levelno == logging.WARNING and "rioxarray write_crs failed" in rec.getMessage()
        ]
        assert len(rio_warnings) == 1
        assert mock_write_crs.call_count == 1


# =====================================================================
# W4 / W5: Deterministic Staging, Resume, Stale Cleanup & RSS Info Logs
# =====================================================================


class TestW4W5IMERGStagingResumeAndLogs:
    """Tests for deterministic .{year}.staging.zarr lifecycle, resume, cleanup, and RSS logs."""

    def _populate_raw_granules(
        self,
        out_dir: Path,
        year: int,
        month: int,
        count: int,
        *,
        start_hour: int = 0,
    ) -> List[Path]:
        month_dir = out_dir / "raw" / "GPM_3IMERGHH" / str(year) / f"{month:02d}"
        paths: List[Path] = []
        base_ts = pd.Timestamp(year=year, month=month, day=1, hour=start_hour)
        for i in range(count):
            ts = base_ts + pd.Timedelta(minutes=30 * i)
            p = _write_synthetic_imerg_h5(
                month_dir / _imerg_granule_filename(ts),
                timestamp=ts,
                values=np.full((1, 3, 4), float(i + 1) * 2.0, dtype=np.float32),
            )
            paths.append(p)
        return paths

    def test_mid_year_failure_preserves_staging_and_resumes_cleanly(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        out_dir = tmp_path / "imerg_resume"
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)
        self._populate_raw_granules(out_dir, 2023, 1, count=4)
        ext = IMERGExtractor(output_dir=out_dir, max_workers=1)

        real_append = imerg_mod.append_to_zarr
        call_counter = {"n": 0}

        def _fail_on_second_batch(*args: Any, **kwargs: Any) -> Path:
            call_counter["n"] += 1
            if call_counter["n"] == 2:
                raise RuntimeError("Simulated mid-year disk stall on batch 2")
            return real_append(*args, **kwargs)

        with patch.object(imerg_mod, "append_to_zarr", side_effect=_fail_on_second_batch):
            res_fail = ext.extract(
                start_date="2023-01-01 00:00:00",
                end_date="2023-01-01 01:30:00",
                bbox=bbox,
                variables=["total_precipitation"],
                harmonize=True,
                stage="compile",
                compile_batch_size=2,
                resume=True,
                show_progress=False,
            )

        assert isinstance(res_fail, IMERGResult)
        assert res_fail.ok is False
        final_store = out_dir / "zarr" / "2023.zarr"
        staging_store = out_dir / "zarr" / ".2023.staging.zarr"
        assert not final_store.exists()
        assert staging_store.is_dir()

        with xr.open_zarr(staging_store, consolidated=False) as ds_stg:
            assert ds_stg.sizes["time"] == 2

        # Second run resumes from staging and skips the 2 already-compiled granules
        with patch.object(
            imerg_mod,
            "_read_hdf5_granule_arrays",
            wraps=_read_hdf5_granule_arrays,
        ) as spy_decode:
            res_ok = ext.extract(
                start_date="2023-01-01 00:00:00",
                end_date="2023-01-01 01:30:00",
                bbox=bbox,
                variables=["total_precipitation"],
                harmonize=True,
                stage="compile",
                compile_batch_size=2,
                resume=True,
                show_progress=False,
            )

        assert isinstance(res_ok, IMERGResult)
        assert res_ok.ok is True
        assert spy_decode.call_count == 2
        assert final_store.is_dir()
        assert not staging_store.exists()

        with xr.open_zarr(final_store, consolidated=False) as ds_final:
            assert ds_final.sizes["time"] == 4
            expected_depths = [1.0, 2.0, 3.0, 4.0]
            got_depths = [float(ds_final["total_precipitation"].isel(time=i).values[0, 0]) for i in range(4)]
            np.testing.assert_allclose(got_depths, expected_depths)

    def test_corrupted_and_incompatible_staging_deleted_and_rebuilt(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)

        # Case A: Corrupted staging metadata
        out_corrupt = tmp_path / "imerg_corrupt"
        self._populate_raw_granules(out_corrupt, 2023, 2, count=2)
        staging_corrupt = out_corrupt / "zarr" / ".2023.staging.zarr"
        staging_corrupt.mkdir(parents=True)
        (staging_corrupt / "zarr.json").write_text("{not valid json", encoding="utf-8")

        ext_corrupt = IMERGExtractor(output_dir=out_corrupt, max_workers=1)
        res_a = ext_corrupt.extract(
            start_date="2023-02-01 00:00:00",
            end_date="2023-02-01 00:30:00",
            bbox=bbox,
            variables=["total_precipitation"],
            harmonize=True,
            stage="compile",
            resume=True,
            show_progress=False,
        )
        assert isinstance(res_a, IMERGResult)
        assert res_a.ok is True
        assert not staging_corrupt.exists()
        with xr.open_zarr(out_corrupt / "zarr" / "2023.zarr", consolidated=False) as ds_a:
            assert ds_a.sizes["time"] == 2

        # Case B: Variable/bbox mismatch in staging store
        out_mismatch = tmp_path / "imerg_mismatch"
        self._populate_raw_granules(out_mismatch, 2023, 2, count=2)
        staging_mismatch = out_mismatch / "zarr" / ".2023.staging.zarr"
        wrong_ds = xr.Dataset(
            {"wrong_variable": (("time", "lat", "lon"), np.ones((1, 2, 2), dtype=np.float32))},
            coords={
                "time": [pd.Timestamp("2023-02-01 00:00:00")],
                "lat": [10.0, 11.0],
                "lon": [10.0, 11.0],
            },
        )
        atomic_write_zarr(wrong_ds, staging_mismatch)

        ext_mismatch = IMERGExtractor(output_dir=out_mismatch, max_workers=1)
        res_b = ext_mismatch.extract(
            start_date="2023-02-01 00:00:00",
            end_date="2023-02-01 00:30:00",
            bbox=bbox,
            variables=["total_precipitation"],
            harmonize=True,
            stage="compile",
            resume=True,
            show_progress=False,
        )
        assert isinstance(res_b, IMERGResult)
        assert res_b.ok is True
        assert not staging_mismatch.exists()
        with xr.open_zarr(out_mismatch / "zarr" / "2023.zarr", consolidated=False) as ds_b:
            assert "total_precipitation" in ds_b.data_vars
            assert "wrong_variable" not in ds_b.data_vars
            assert ds_b.sizes["time"] == 2

    def test_incomplete_staging_not_promoted_when_local_granules_empty(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        out_dir = tmp_path / "imerg_incomplete_stg"
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
        staging_store = out_dir / "zarr" / ".2023.staging.zarr"
        partial_ds = xr.Dataset(
            {
                "total_precipitation": (
                    ("time", "lat", "lon"),
                    np.ones((2, 4, 3), dtype=np.float32),
                )
            },
            coords={
                "time": pd.date_range("2023-03-01 00:00:00", periods=2, freq="30min"),
                "lat": np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64),
                "lon": np.array([35.5, 36.5, 37.5], dtype=np.float64),
            },
        )
        partial_ds = enforce_wgs84_crs(partial_ds, standardize_names=False)
        atomic_write_zarr(partial_ds, staging_store)

        ext = IMERGExtractor(output_dir=out_dir, max_workers=1)
        res = ext.extract(
            start_date="2023-03-01",
            end_date="2023-03-01",
            bbox=bbox,
            variables=["total_precipitation"],
            harmonize=True,
            stage="compile",
            resume=True,
            show_progress=False,
        )
        assert isinstance(res, IMERGResult)
        assert res.ok is False
        assert any("Incomplete IMERG staging store" in err for err in res.zarr_errors)
        assert not (out_dir / "zarr" / "2023.zarr").exists()
        assert staging_store.is_dir()

    @pytest.mark.parametrize(
        "mode_kwargs",
        [
            {"overwrite": True, "resume": True},
            {"overwrite": False, "resume": False},
            {"overwrite": False, "resume": True},
        ],
    )
    def test_stale_legacy_tmp_and_bak_cleanup(
        self,
        tmp_path: Path,
        reset_crs_state: None,
        mode_kwargs: Dict[str, bool],
    ) -> None:
        out_dir = tmp_path / f"imerg_cleanup_{mode_kwargs['overwrite']}_{mode_kwargs['resume']}"
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)
        self._populate_raw_granules(out_dir, 2023, 4, count=2)

        zarr_root = out_dir / "zarr"
        stale_tmp = zarr_root / ".2023.deadbeef.tmp.zarr"
        stale_bak = zarr_root / ".2023.cafebabe.bak.zarr"
        stale_tmp.mkdir(parents=True)
        stale_bak.mkdir(parents=True)
        (stale_tmp / "marker.txt").write_text("stale", encoding="utf-8")
        (stale_bak / "marker.txt").write_text("stale", encoding="utf-8")

        ext = IMERGExtractor(output_dir=out_dir, max_workers=1)
        res = ext.extract(
            start_date="2023-04-01 00:00:00",
            end_date="2023-04-01 00:30:00",
            bbox=bbox,
            variables=["total_precipitation"],
            harmonize=True,
            stage="compile",
            show_progress=False,
            **mode_kwargs,
        )
        assert isinstance(res, IMERGResult)
        assert res.ok is True
        assert (zarr_root / "2023.zarr").is_dir()
        assert not stale_tmp.exists()
        assert not stale_bak.exists()

    def test_per_batch_info_rss_logs_emitted_when_show_progress_false(
        self,
        tmp_path: Path,
        reset_crs_state: None,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        out_dir = tmp_path / "imerg_logs"
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)
        self._populate_raw_granules(out_dir, 2022, 12, count=2)
        self._populate_raw_granules(out_dir, 2023, 1, count=4)
        monkeypatch.setattr(imerg_mod, "get_process_rss_mb", lambda: 256.5)

        ext = IMERGExtractor(output_dir=out_dir, max_workers=2)
        with caplog.at_level(logging.INFO, logger="MasharikiWeather.IMERG"):
            res = ext.extract(
                start_date="2022-12-01 00:00:00",
                end_date="2023-01-01 01:30:00",
                bbox=bbox,
                variables=["total_precipitation"],
                harmonize=True,
                stage="compile",
                compile_batch_size=2,
                concurrent_years=2,
                year_backend="thread",
                show_progress=False,
            )

        assert isinstance(res, IMERGResult)
        assert res.ok is True

        batch_logs = [
            rec.getMessage()
            for rec in caplog.records
            if rec.levelno == logging.INFO and "IMERG compile year=" in rec.getMessage()
        ]
        # Year 2022 -> 1 batch; Year 2023 -> 2 batches
        assert len(batch_logs) == 3
        for msg in batch_logs:
            assert "batch=" in msg
            assert "steps=" in msg
            assert "cumulative=" in msg
            assert "%" in msg
            assert "elapsed=" in msg
            assert "RSS=256.5MB" in msg

        y2023_logs = [m for m in batch_logs if "year=2023" in m]
        assert any("batch=1/2" in m and "cumulative=2/4 (50.0%)" in m for m in y2023_logs)
        assert any("batch=2/2" in m and "cumulative=4/4 (100.0%)" in m for m in y2023_logs)


# =====================================================================
# W6: IMERG Stage Decoupling, year_backend Resolution & pipelines.py Forwarding
# =====================================================================


class TestW6StageDecouplingAndPipelineForwarding:
    """Tests for IMERG stage decoupling, year_backend resolution, and pipeline forwarding."""

    def test_stage_download_compile_and_all_workflows(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        out_dir = tmp_path / "imerg_stages"
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)
        ts_list = [
            pd.Timestamp("2023-05-01 00:00:00"),
            pd.Timestamp("2023-05-01 00:30:00"),
        ]
        fnames = [_imerg_granule_filename(ts) for ts in ts_list]

        def _fake_download(granules: Sequence[Any], dest: str, **kwargs: Any) -> List[str]:
            dest_dir = Path(dest)
            written: List[str] = []
            for g in granules:
                idx = fnames.index(g["filename"])
                p = _write_synthetic_imerg_h5(
                    dest_dir / g["filename"],
                    timestamp=ts_list[idx],
                    values=np.full((1, 3, 4), 6.0, dtype=np.float32),
                )
                written.append(str(p))
            return written

        fake_earthaccess = SimpleNamespace(
            search_data=MagicMock(return_value=[{"filename": fn} for fn in fnames]),
            download=MagicMock(side_effect=_fake_download),
        )
        ext = IMERGExtractor(output_dir=out_dir, max_workers=1)

        # 1. stage="download" downloads HDF5 granules without compiling Zarr
        with (
            patch.dict(imerg_mod.os.environ, {}, clear=False),
            patch.dict("sys.modules", {"earthaccess": fake_earthaccess}),
            patch.object(imerg_mod, "_login_earthdata_non_interactive", return_value=SimpleNamespace(authenticated=True)) as mock_login,
        ):
            res_dl = ext.extract(
                start_date="2023-05-01 00:00:00",
                end_date="2023-05-01 00:30:00",
                bbox=bbox,
                variables=["total_precipitation"],
                harmonize=True,
                stage="download",
                show_progress=False,
            )

        assert isinstance(res_dl, IMERGResult)
        assert res_dl.ok is True
        assert mock_login.call_count == 1
        assert len(res_dl.files) == 2
        assert res_dl.zarr_dir is None
        assert res_dl.zarr_stores == []
        assert not (out_dir / "zarr" / "2023.zarr").exists()

        # 2. stage="compile" compiles strictly from local HDF5 without remote login/search/download
        forbidden_earthaccess = SimpleNamespace(
            search_data=MagicMock(side_effect=AssertionError("remote search forbidden in compile stage")),
            download=MagicMock(side_effect=AssertionError("remote download forbidden in compile stage")),
        )
        with (
            patch.dict("sys.modules", {"earthaccess": forbidden_earthaccess}),
            patch.object(
                imerg_mod,
                "_login_earthdata_non_interactive",
                side_effect=AssertionError("Earthdata login forbidden in compile stage"),
            ),
        ):
            res_comp = ext.extract(
                start_date="2023-05-01 00:00:00",
                end_date="2023-05-01 00:30:00",
                bbox=bbox,
                variables=["total_precipitation"],
                harmonize=True,
                stage="compile",
                show_progress=False,
            )

        assert isinstance(res_comp, IMERGResult)
        assert res_comp.ok is True
        assert len(res_comp.zarr_stores) == 1
        assert Path(res_comp.zarr_stores[0]).is_dir()

        # 3. stage="all" executes download and compile end-to-end
        out_all = tmp_path / "imerg_stage_all"
        ext_all = IMERGExtractor(output_dir=out_all, max_workers=1)
        with (
            patch.dict("sys.modules", {"earthaccess": fake_earthaccess}),
            patch.object(imerg_mod, "_login_earthdata_non_interactive", return_value=SimpleNamespace(authenticated=True)),
        ):
            res_all = ext_all.extract(
                start_date="2023-05-01 00:00:00",
                end_date="2023-05-01 00:30:00",
                bbox=bbox,
                variables=["total_precipitation"],
                harmonize=True,
                stage="all",
                show_progress=False,
            )

        assert isinstance(res_all, IMERGResult)
        assert res_all.ok is True
        assert len(res_all.zarr_stores) == 1
        with xr.open_zarr(res_all.zarr_stores[0], consolidated=False) as ds_all:
            assert ds_all.sizes["time"] == 2
            assert float(ds_all["total_precipitation"].isel(time=0).values[0, 0]) == pytest.approx(3.0)

    def test_invalid_stage_and_year_backend_resolution(self, tmp_path: Path) -> None:
        ext = IMERGExtractor(output_dir=tmp_path / "imerg_invalid")
        with pytest.raises(ValueError, match="stage"):
            ext.extract(
                start_date="2023-05-01",
                end_date="2023-05-01",
                stage="invalid",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="convert_to_zarr"):
            ext.extract(
                start_date="2023-05-01",
                end_date="2023-05-01",
                stage="compile",
                convert_to_zarr=False,
            )
        with pytest.raises(ValueError, match="stage"):
            extract_gridded(
                source="imerg",
                start_date="2023-05-01",
                end_date="2023-05-01",
                output_dir=tmp_path / "pipe_invalid",
                stage="invalid",  # type: ignore[arg-type]
            )

        # year_backend defaults & explicit overrides
        assert _resolve_imerg_stage_and_backend("compile", None) == ("compile", "process")
        assert _resolve_imerg_stage_and_backend("download", None) == ("download", "thread")
        assert _resolve_imerg_stage_and_backend("all", None) == ("all", "thread")
        assert _resolve_imerg_stage_and_backend("compile", "thread") == ("compile", "thread")
        assert _resolve_imerg_stage_and_backend("download", "process") == ("download", "process")
        assert _resolve_imerg_stage_and_backend("all", "process") == ("all", "process")
        with pytest.raises(ValueError, match="year_backend"):
            _resolve_imerg_stage_and_backend("all", "invalid")  # type: ignore[arg-type]

    def test_extract_gridded_forwards_stage_and_checkpoint_days(self, tmp_path: Path) -> None:
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=38.0)

        # IMERG forwarding: stage forwarded, checkpoint_days excluded
        fake_imerg_res = IMERGResult(
            start_date=pd.Timestamp("2023-05-01").to_pydatetime(),
            end_date=pd.Timestamp("2023-05-02").to_pydatetime(),
            bbox=bbox,
            dataset_name="GPM_3IMERGHH",
            raw_dir=tmp_path / "imerg_pipe" / "raw",
            zarr_dir=None,
        )
        with patch.object(IMERGExtractor, "extract", return_value=fake_imerg_res) as mock_imerg_extract:
            out_imerg = extract_gridded(
                source="imerg",
                start_date="2023-05-01",
                end_date="2023-05-02",
                bbox=bbox,
                output_dir=tmp_path / "imerg_pipe",
                stage="download",
                checkpoint_days=15,
                save_zarr=True,
                show_progress=False,
            )
        assert out_imerg == tmp_path / "imerg_pipe" / "raw"
        _, imerg_kw = mock_imerg_extract.call_args
        assert imerg_kw["stage"] == "download"
        assert "checkpoint_days" not in imerg_kw

        # ERA5 forwarding: checkpoint_days forwarded, stage excluded
        fake_era5_path = tmp_path / "era5_pipe" / "2023.zarr"
        with patch.object(ERA5Extractor, "extract", return_value=fake_era5_path) as mock_era5_extract:
            out_era5 = extract_gridded(
                source="era5",
                start_date="2023-05-01",
                end_date="2023-05-05",
                bbox=bbox,
                output_dir=tmp_path / "era5_pipe",
                stage="compile",
                checkpoint_days=14,
                save_zarr=True,
                show_progress=False,
            )
        assert out_era5 == fake_era5_path
        _, era5_kw = mock_era5_extract.call_args
        assert era5_kw["checkpoint_days"] == 14
        assert "stage" not in era5_kw


# =====================================================================
# W7 / W8 / W9 / W10 / W11a: ERA5 24h Chunking, Zarr Append, Checkpointing & ARCO Options
# =====================================================================


class TestW7ToW11aERA5ChunkingAppendAndCheckpointing:
    """Tests for ERA5 24h chunking, append_to_zarr hardening, ARCO checkpointing, and ARCO options."""

    def test_w7_default_chunk_sizes_era5_24h_and_imerg_48(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        assert DEFAULT_ZARR_CHUNKS["time"] == 48

        # 24h divides 28, 29, 30, and 31-day months evenly
        for days_in_month in (28, 29, 30, 31):
            assert (days_in_month * 24) % 24 == 0

        # Verify ERA5 Zarr output writes 24-hour time chunks by default
        out_dir = tmp_path / "era5_chunks"
        ext = ERA5Extractor(output_dir=out_dir)
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.0, lon_min=34.5, lon_max=36.5)
        ds_72h = _make_era5_hourly_dataset("2024-01-01 00:00:00", periods=72, include_static=True)

        with patch.object(ext, "_extract_google_arco_slice", return_value=ds_72h):
            zarr_path = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-03",
                bbox=bbox,
                variables=["2m_temperature"],
                use_google_arco=True,
                save_zarr=True,
                checkpoint_days=None,
                show_progress=False,
            )

        assert isinstance(zarr_path, Path)
        grp = zarr.open_group(str(zarr_path), mode="r")
        assert grp["2m_temperature"].chunks[0] == 24

    def test_w8_append_to_zarr_filters_static_2d_variables_intact(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        store = tmp_path / "era5_static.zarr"
        ds1 = _make_era5_hourly_dataset(
            "2024-01-01 00:00:00", periods=24, include_static=True, static_offset=0.0
        )
        ds2 = _make_era5_hourly_dataset(
            "2024-01-02 00:00:00", periods=24, include_static=True, static_offset=50.0, temp_offset=5.0
        )
        ds2_orig_vars = set(ds2.data_vars)

        append_to_zarr(ds1, store, append_dim="time", chunks={"time": 24, "lat": 4, "lon": 3})
        append_to_zarr(ds2, store, append_dim="time", chunks={"time": 24, "lat": 4, "lon": 3})

        # Incoming ds2 must not be mutated
        assert set(ds2.data_vars) == ds2_orig_vars

        with xr.open_zarr(store, consolidated=False) as combined:
            assert combined.sizes["time"] == 48
            for static_name in ("land_sea_mask", "geopotential_at_surface", "soil_type"):
                assert static_name in combined.data_vars
                assert combined[static_name].dims == ("lat", "lon")
                np.testing.assert_allclose(combined[static_name].values, ds1[static_name].values)
            assert "spatial_ref" in combined.variables

    def test_w8_append_to_zarr_preflight_schema_validation_before_mutation(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        store = tmp_path / "era5_schema.zarr"
        ds1 = _make_era5_hourly_dataset("2024-01-01 00:00:00", periods=24, include_static=True)
        append_to_zarr(ds1, store, append_dim="time", chunks={"time": 24, "lat": 2, "lon": 3})

        # 1. Extra variable not in store
        ds_extra = _make_era5_hourly_dataset(
            "2024-01-02 00:00:00", periods=24, include_static=False, extra_var="unexpected_var"
        )
        with pytest.raises(ValueError, match="Schema mismatch"):
            append_to_zarr(ds_extra, store, append_dim="time")

        # 2. Missing time-varying store variable
        ds_missing = xr.Dataset(
            {"other_var": (("time", "lat", "lon"), np.ones((24, 4, 3), dtype=np.float32))},
            coords={
                "time": pd.date_range("2024-01-02 00:00:00", periods=24, freq="1h"),
                "lat": ds1["lat"].values,
                "lon": ds1["lon"].values,
            },
        )
        with pytest.raises(ValueError, match="Schema mismatch"):
            append_to_zarr(ds_missing, store, append_dim="time")

        # 3. Mismatched non-append spatial shape
        ds_bad_shape = _make_era5_hourly_dataset(
            "2024-01-02 00:00:00",
            periods=24,
            include_static=False,
            lat=np.array([-1.0, 0.0], dtype=np.float64),
        )
        with pytest.raises(ValueError, match="Shape mismatch"):
            append_to_zarr(ds_bad_shape, store, append_dim="time")

        # 4. Mismatched non-append dimension order/names
        ds_bad_dims = _make_era5_hourly_dataset(
            "2024-01-02 00:00:00", periods=24, include_static=False
        ).transpose("time", "lon", "lat")
        with pytest.raises(ValueError, match="Dimension mismatch"):
            append_to_zarr(ds_bad_dims, store, append_dim="time")

        # 5. Incompatible non-append chunk size (store lat chunk is 2; requesting 3 is incompatible)
        ds_ok = _make_era5_hourly_dataset("2024-01-02 00:00:00", periods=24, include_static=False)
        with pytest.raises(ValueError, match="Chunk size mismatch"):
            append_to_zarr(ds_ok, store, append_dim="time", chunks={"time": 24, "lat": 3, "lon": 3})

        # Store must remain completely untouched after all failed pre-flight checks
        with xr.open_zarr(store, consolidated=False) as intact:
            assert intact.sizes["time"] == 24
            np.testing.assert_allclose(intact["2m_temperature"].values, ds1["2m_temperature"].values)

    def test_w8_append_to_zarr_partial_chunk_realignment(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        store = tmp_path / "era5_partial.zarr"
        ds_part1 = _make_era5_hourly_dataset("2024-01-01 00:00:00", periods=30, include_static=True)
        ds_part2 = _make_era5_hourly_dataset(
            "2024-01-02 06:00:00", periods=18, include_static=True, temp_offset=3.0
        )

        # Initial store has time chunk=24, len=30 (trailing partial chunk of 6)
        append_to_zarr(ds_part1, store, append_dim="time", chunks={"time": 24, "lat": 4, "lon": 3})

        # realign_partial_chunk=False raises before any mutation
        with pytest.raises(ValueError, match="partial trailing chunk"):
            append_to_zarr(
                ds_part2,
                store,
                append_dim="time",
                chunks={"time": 24, "lat": 4, "lon": 3},
                realign_partial_chunk=False,
            )
        with xr.open_zarr(store, consolidated=False) as untouched:
            assert untouched.sizes["time"] == 30

        # realign_partial_chunk=True realigns trailing chunk and preserves all 48 steps
        append_to_zarr(
            ds_part2,
            store,
            append_dim="time",
            chunks={"time": 24, "lat": 4, "lon": 3},
            realign_partial_chunk=True,
        )
        expected = xr.concat([ds_part1[["2m_temperature"]], ds_part2[["2m_temperature"]]], dim="time")
        with xr.open_zarr(store, consolidated=False) as final_ds:
            assert final_ds.sizes["time"] == 48
            np.testing.assert_array_equal(final_ds["time"].values, expected["time"].values)
            np.testing.assert_allclose(
                final_ds["2m_temperature"].values,
                expected["2m_temperature"].values,
            )
            np.testing.assert_allclose(final_ds["land_sea_mask"].values, ds_part1["land_sea_mask"].values)

    def test_w8_append_to_zarr_transactional_rollback_regular_and_realignment(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        # Case A: Regular chunk-aligned append fails with KeyboardInterrupt (BaseException)
        store_reg = tmp_path / "era5_rollback_reg.zarr"
        ds1 = _make_era5_hourly_dataset("2024-01-01 00:00:00", periods=24, include_static=True)
        ds2 = _make_era5_hourly_dataset("2024-01-02 00:00:00", periods=24, include_static=False, temp_offset=2.0)
        append_to_zarr(ds1, store_reg, append_dim="time", chunks={"time": 24, "lat": 4, "lon": 3})

        def _mutating_interrupt(self_ds: xr.Dataset, target: Any, **kwargs: Any) -> Any:
            grp = zarr.open_group(str(target), mode="r+")
            grp["2m_temperature"].resize((36, 4, 3))
            grp["time"].resize((36,))
            raise KeyboardInterrupt("Simulated SIGINT mid-append")

        with patch.object(xr.Dataset, "to_zarr", autospec=True, side_effect=_mutating_interrupt):
            with pytest.raises(KeyboardInterrupt):
                append_to_zarr(ds2, store_reg, append_dim="time", chunks={"time": 24, "lat": 4, "lon": 3})

        with xr.open_zarr(store_reg, consolidated=False) as rolled_reg:
            assert rolled_reg.sizes["time"] == 24
            np.testing.assert_array_equal(rolled_reg["time"].values, ds1["time"].values)
            np.testing.assert_allclose(rolled_reg["2m_temperature"].values, ds1["2m_temperature"].values)

        # Case B: Mid-realignment failure after trailing 6 steps were truncated
        store_realign = tmp_path / "era5_rollback_realign.zarr"
        ds_p1 = _make_era5_hourly_dataset("2024-01-01 00:00:00", periods=30, include_static=True)
        ds_p2 = _make_era5_hourly_dataset("2024-01-02 06:00:00", periods=18, include_static=False)
        append_to_zarr(ds_p1, store_realign, append_dim="time", chunks={"time": 24, "lat": 4, "lon": 3})

        with patch.object(
            xr.Dataset,
            "to_zarr",
            autospec=True,
            side_effect=RuntimeError("Simulated I/O failure during realigned append"),
        ):
            with pytest.raises(RuntimeError, match="realigned append"):
                append_to_zarr(
                    ds_p2,
                    store_realign,
                    append_dim="time",
                    chunks={"time": 24, "lat": 4, "lon": 3},
                    realign_partial_chunk=True,
                )

        # Store must be restored to full 30 steps including the exact trailing 6 steps
        with xr.open_zarr(store_realign, consolidated=False) as rolled_realign:
            assert rolled_realign.sizes["time"] == 30
            np.testing.assert_array_equal(rolled_realign["time"].values, ds_p1["time"].values)
            np.testing.assert_allclose(
                rolled_realign["2m_temperature"].values,
                ds_p1["2m_temperature"].values,
            )

    def test_w9_build_checkpoint_windows_boundaries_leap_year_and_subhour(self) -> None:
        # 1. Leap year Feb 2024 boundary (includes Feb 29)
        w_leap = _build_checkpoint_windows("2024-02-27 00:00:00", "2024-03-02 23:00:00", checkpoint_days=2)
        assert w_leap == [
            (pd.Timestamp("2024-02-27 00:00:00"), pd.Timestamp("2024-02-28 23:00:00")),
            (pd.Timestamp("2024-02-29 00:00:00"), pd.Timestamp("2024-03-01 23:00:00")),
            (pd.Timestamp("2024-03-02 00:00:00"), pd.Timestamp("2024-03-02 23:00:00")),
        ]

        # 2. Sub-hour timestamps snapped cleanly with zero gaps or overlaps
        w_sub = _build_checkpoint_windows("2024-01-01 00:30:00", "2024-02-05 23:30:00", checkpoint_days=10)
        assert w_sub[0][0] == pd.Timestamp("2024-01-01 01:00:00")
        assert w_sub[-1][1] == pd.Timestamp("2024-02-05 23:00:00")
        for idx, (ws, we) in enumerate(w_sub):
            hours = int((we - ws) / pd.Timedelta(hours=1)) + 1
            if idx < len(w_sub) - 1:
                assert hours == 240  # exact multiple of 24h
                assert w_sub[idx + 1][0] == we + pd.Timedelta(hours=1)
            else:
                assert hours >= 1

        # 3. Short span (<= checkpoint_days) yields a single window
        w_short = _build_checkpoint_windows("2024-06-01 00:00:00", "2024-06-03 23:00:00", checkpoint_days=10)
        assert len(w_short) == 1
        assert w_short[0] == (pd.Timestamp("2024-06-01 00:00:00"), pd.Timestamp("2024-06-03 23:00:00"))

        # 4. Invalid checkpoint_days rejected
        for bad_val in (0, -3, True):
            with pytest.raises(ValueError, match="checkpoint_days"):
                _build_checkpoint_windows("2024-01-01", "2024-01-05", checkpoint_days=bad_val)  # type: ignore[arg-type]

    def test_w10_google_arco_multi_window_checkpointing(
        self,
        tmp_path: Path,
        reset_crs_state: None,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        out_dir = tmp_path / "era5_google_ckpt"
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.0, lon_min=34.5, lon_max=36.5)
        ext = ERA5Extractor(output_dir=out_dir)
        monkeypatch.setattr(era5_mod, "get_process_rss_mb", lambda: 312.0)

        slice_calls: List[Tuple[pd.Timestamp, pd.Timestamp, bool]] = []

        def _fake_google_slice(
            *,
            bbox: SpatialBoundingBox,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            levels: Any = None,
            harmonize: bool = True,
            exclude_static: bool = False,
        ) -> xr.Dataset:
            s_t = pd.Timestamp(start_date)
            e_t = pd.Timestamp(end_date)
            slice_calls.append((s_t, e_t, exclude_static))
            n_hours = int((e_t - s_t) / pd.Timedelta(hours=1)) + 1
            return _make_era5_hourly_dataset(
                s_t.isoformat(),
                periods=n_hours,
                include_static=not exclude_static,
                temp_offset=float(len(slice_calls)),
            )

        with (
            patch.object(ext, "_extract_google_arco_slice", side_effect=_fake_google_slice),
            patch.object(era5_mod, "atomic_write_zarr", wraps=atomic_write_zarr) as spy_atomic,
            patch.object(era5_mod, "append_to_zarr", wraps=append_to_zarr) as spy_append,
            caplog.at_level(logging.INFO, logger="MasharikiWeather.ERA5"),
        ):
            zarr_path = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-05",
                bbox=bbox,
                variables=["2m_temperature"],
                use_google_arco=True,
                save_zarr=True,
                checkpoint_days=2,
                show_progress=False,
            )

        assert isinstance(zarr_path, Path)
        assert len(slice_calls) == 3
        assert slice_calls[0][2] is False  # Window 1 includes static 2D fields
        assert slice_calls[1][2] is True   # Window 2 excludes static fields
        assert slice_calls[2][2] is True   # Window 3 excludes static fields
        assert spy_atomic.call_count == 1
        assert spy_append.call_count == 2

        ckpt_logs = [
            rec.getMessage()
            for rec in caplog.records
            if rec.levelno == logging.INFO and "ERA5 google_arco checkpoint" in rec.getMessage()
        ]
        assert len(ckpt_logs) == 3
        assert any("checkpoint 1/3" in m and "RSS: 312.0 MB" in m for m in ckpt_logs)
        assert any("checkpoint 3/3" in m and "RSS: 312.0 MB" in m for m in ckpt_logs)

        with xr.open_zarr(zarr_path, consolidated=False) as ds_out:
            assert ds_out.sizes["time"] == 120
            expected_times = pd.date_range("2024-01-01 00:00:00", periods=120, freq="1h")
            np.testing.assert_array_equal(ds_out["time"].values, expected_times.to_numpy())
            for static_var in ("land_sea_mask", "geopotential_at_surface", "soil_type"):
                assert static_var in ds_out.data_vars
                assert ds_out[static_var].dims == ("lat", "lon")

    def test_w10_cds_arco_multi_window_checkpointing(
        self,
        tmp_path: Path,
        reset_crs_state: None,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        out_dir = tmp_path / "era5_cds_ckpt"
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.0, lon_min=34.5, lon_max=36.5)
        ext = ERA5Extractor(output_dir=out_dir)
        monkeypatch.setattr(era5_mod, "get_process_rss_mb", lambda: 180.2)

        cds_calls: List[Tuple[pd.Timestamp, pd.Timestamp]] = []

        def _fake_cds_slice(
            *,
            bbox: SpatialBoundingBox,
            start_date: Any,
            end_date: Any,
            **kwargs: Any,
        ) -> xr.Dataset:
            s_t = pd.Timestamp(start_date)
            e_t = pd.Timestamp(end_date)
            cds_calls.append((s_t, e_t))
            n_hours = int((e_t - s_t) / pd.Timedelta(hours=1)) + 1
            return _make_era5_hourly_dataset(
                s_t.isoformat(),
                periods=n_hours,
                include_static=True,
                temp_offset=float(len(cds_calls)),
            )

        with (
            patch.object(ext, "_extract_cds_arco_slice", side_effect=_fake_cds_slice),
            patch.object(era5_mod, "atomic_write_zarr", wraps=atomic_write_zarr) as spy_atomic,
            patch.object(era5_mod, "append_to_zarr", wraps=append_to_zarr) as spy_append,
            caplog.at_level(logging.INFO, logger="MasharikiWeather.ERA5"),
        ):
            zarr_path = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-05",
                bbox=bbox,
                variables=["2m_temperature"],
                use_cds_arco=True,
                save_zarr=True,
                checkpoint_days=2,
                show_progress=False,
            )

        assert isinstance(zarr_path, Path)
        assert len(cds_calls) == 3
        assert spy_atomic.call_count == 1
        assert spy_append.call_count == 2

        ckpt_logs = [
            rec.getMessage()
            for rec in caplog.records
            if rec.levelno == logging.INFO and "ERA5 cds_arco checkpoint" in rec.getMessage()
        ]
        assert len(ckpt_logs) == 3
        assert all("RSS: 180.2 MB" in m for m in ckpt_logs)

        with xr.open_zarr(zarr_path, consolidated=False) as ds_out:
            assert ds_out.sizes["time"] == 120
            expected_times = pd.date_range("2024-01-01 00:00:00", periods=120, freq="1h")
            np.testing.assert_array_equal(ds_out["time"].values, expected_times.to_numpy())

    def test_w11a_arco_storage_options_and_max_concurrency_forwarding(
        self, tmp_path: Path
    ) -> None:
        dummy_ds = xr.Dataset()

        # 1. Default Google ARCO gs:// URL uses anon token and default_fill_cache=False
        ext_default = ERA5Extractor(output_dir=tmp_path / "arco_default")
        with patch.object(era5_mod, "_open_zarr_lazy", return_value=dummy_ds) as mock_open:
            ext_default._get_arco_dataset()
        args, kwargs = mock_open.call_args
        assert args[0] == DEFAULT_GOOGLE_ARCO_URL
        assert kwargs["storage_options"] == {"token": "anon", "default_fill_cache": False}

        # 2. Custom arco_storage_options and arco_max_concurrency forwarded cleanly
        ext_custom = ERA5Extractor(
            output_dir=tmp_path / "arco_custom",
            arco_storage_options={"token": "cloud", "timeout": 90},
            arco_max_concurrency=16,
        )
        with patch.object(era5_mod, "_open_zarr_lazy", return_value=dummy_ds) as mock_open:
            ext_custom._get_arco_dataset()
        _, kwargs_custom = mock_open.call_args
        assert kwargs_custom["storage_options"] == {
            "token": "cloud",
            "default_fill_cache": False,
            "timeout": 90,
            "batch_size": 16,
        }

        # 3. Alternate HTTPS mirror URL sets default_fill_cache=False without forcing GCS anon token
        alt_url = "https://mirror.example.org/era5/arco.zarr"
        ext_alt = ERA5Extractor(
            output_dir=tmp_path / "arco_alt",
            arco_url=alt_url,
            arco_max_concurrency=8,
        )
        with patch.object(era5_mod, "_open_zarr_lazy", return_value=dummy_ds) as mock_open:
            ext_alt._get_arco_dataset()
        args_alt, kwargs_alt = mock_open.call_args
        assert args_alt[0] == alt_url
        assert kwargs_alt["storage_options"] == {
            "default_fill_cache": False,
            "batch_size": 8,
        }

        # 4. Invalid arco_max_concurrency rejected at init
        for bad_conc in (0, -4, True):
            with pytest.raises(ValueError, match="arco_max_concurrency"):
                ERA5Extractor(output_dir=tmp_path / "arco_bad", arco_max_concurrency=bad_conc)  # type: ignore[arg-type]

    def test_w10_google_arco_static_only_zarr_single_and_multi_window(
        self,
        tmp_path: Path,
        reset_crs_state: None,
    ) -> None:
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.0, lon_min=34.5, lon_max=36.5)
        lats = np.array([-1.5, -0.5, 0.5], dtype=np.float32)
        lons = np.array([34.5, 35.5, 36.5], dtype=np.float32)
        expected_vals = np.arange(9, dtype=np.float32).reshape(3, 3) * 1000.0 + 9806.65

        def _make_static_ds() -> xr.Dataset:
            return xr.Dataset(
                data_vars={
                    "geopotential_at_surface": (
                        ("lat", "lon"),
                        expected_vals.copy(),
                        {"units": "m**2 s**-2"},
                    )
                },
                coords={"lat": lats.copy(), "lon": lons.copy()},
            )

        def _make_slice_fn(calls: List[bool]) -> Any:
            def _fake_slice(
                *,
                bbox: SpatialBoundingBox,
                start_date: Any,
                end_date: Any,
                variables: Any = None,
                levels: Any = None,
                harmonize: bool = True,
                exclude_static: bool = False,
            ) -> xr.Dataset:
                calls.append(exclude_static)
                if exclude_static:
                    return xr.Dataset()
                return _make_static_ds()

            return _fake_slice

        # 1. Single-window static-only extraction (save_zarr=True, checkpoint_days=30)
        single_dir = tmp_path / "static_single"
        ext_single = ERA5Extractor(output_dir=single_dir)
        single_calls: List[bool] = []
        with (
            patch.object(ext_single, "_extract_google_arco_slice", side_effect=_make_slice_fn(single_calls)),
            patch.object(era5_mod, "atomic_write_zarr", wraps=atomic_write_zarr) as spy_atomic,
            patch.object(era5_mod, "append_to_zarr", wraps=append_to_zarr) as spy_append,
        ):
            single_zarr = ext_single.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                bbox=bbox,
                variables=["geopotential"],
                use_google_arco=True,
                save_zarr=True,
                checkpoint_days=30,
                show_progress=False,
            )

        assert isinstance(single_zarr, Path)
        assert single_calls == [False]
        assert spy_atomic.call_count == 1
        assert spy_append.call_count == 0
        with xr.open_zarr(single_zarr, consolidated=False) as ds_out:
            assert "time" not in ds_out.dims
            assert "geopotential_at_surface" in ds_out.data_vars
            assert ds_out["geopotential_at_surface"].dims == ("lat", "lon")
            np.testing.assert_allclose(ds_out["geopotential_at_surface"].values, expected_vals)

        # 2. Multi-window static-only extraction (checkpoint_days=2 over 5 days = 3 windows)
        multi_dir = tmp_path / "static_multi"
        ext_multi = ERA5Extractor(output_dir=multi_dir)
        multi_calls: List[bool] = []
        with (
            patch.object(ext_multi, "_extract_google_arco_slice", side_effect=_make_slice_fn(multi_calls)),
            patch.object(era5_mod, "atomic_write_zarr", wraps=atomic_write_zarr) as spy_atomic,
            patch.object(era5_mod, "append_to_zarr", wraps=append_to_zarr) as spy_append,
        ):
            multi_zarr = ext_multi.extract(
                start_date="2024-01-01",
                end_date="2024-01-05",
                bbox=bbox,
                variables=["geopotential"],
                use_google_arco=True,
                save_zarr=True,
                checkpoint_days=2,
                show_progress=False,
            )

        assert isinstance(multi_zarr, Path)
        assert multi_calls == [False]
        assert spy_atomic.call_count == 1
        assert spy_append.call_count == 0
        with xr.open_zarr(multi_zarr, consolidated=False) as ds_out:
            assert "time" not in ds_out.dims
            assert "geopotential_at_surface" in ds_out.data_vars
            assert ds_out["geopotential_at_surface"].dims == ("lat", "lon")
            np.testing.assert_allclose(ds_out["geopotential_at_surface"].values, expected_vals)

        # 3. Existing static-only Zarr with simulated append_existing_zarr=True (single & multi-window)
        fake_cov = resilience_mod.ZarrCoverage(
            pd.Timestamp("2024-01-01 00:00:00"),
            pd.Timestamp("2024-01-01 23:00:00"),
            {"geopotential"},
            (-1.5, 34.5, 1.0, 36.5),
            freq="1h",
        )
        fake_delta = [(pd.Timestamp("2024-01-02 00:00:00"), pd.Timestamp("2024-01-06 23:00:00"))]

        for label, ckpt_days, end_date in (
            ("single_resume", 30, "2024-01-02"),
            ("multi_resume", 2, "2024-01-06"),
        ):
            resume_dir = tmp_path / label
            resume_zarr = resume_dir / "2024.zarr"
            atomic_write_zarr(_make_static_ds(), resume_zarr, mode="w", zarr_format=3, consolidated=False)
            ext_resume = ERA5Extractor(output_dir=resume_dir)
            resume_calls: List[bool] = []
            with (
                patch.object(era5_mod, "inspect_zarr_coverage", return_value=fake_cov),
                patch.object(era5_mod, "compute_missing_zarr_windows", return_value=(fake_delta, False)),
                patch.object(ext_resume, "_extract_google_arco_slice", side_effect=_make_slice_fn(resume_calls)),
                patch.object(era5_mod, "atomic_write_zarr", wraps=atomic_write_zarr) as spy_atomic,
                patch.object(era5_mod, "append_to_zarr", wraps=append_to_zarr) as spy_append,
            ):
                out_zarr = ext_resume.extract(
                    start_date="2024-01-01",
                    end_date=end_date,
                    bbox=bbox,
                    variables=["geopotential"],
                    use_google_arco=True,
                    save_zarr=True,
                    resume=True,
                    checkpoint_days=ckpt_days,
                    show_progress=False,
                )

            assert isinstance(out_zarr, Path)
            assert resume_calls == [True]
            assert spy_atomic.call_count == 0
            assert spy_append.call_count == 0
            with xr.open_zarr(out_zarr, consolidated=False) as ds_out:
                assert "time" not in ds_out.dims
                assert "geopotential_at_surface" in ds_out.data_vars
                np.testing.assert_allclose(ds_out["geopotential_at_surface"].values, expected_vals)

    def test_era5_google_arco_staging_and_resume_after_mid_checkpoint_failure(
        self,
        tmp_path: Path,
        reset_crs_state: None,
    ) -> None:
        out_dir = tmp_path / "era5_staging_resume"
        bbox = SpatialBoundingBox(lat_min=-1.0, lat_max=0.5, lon_min=35.0, lon_max=36.0)
        ext = ERA5Extractor(output_dir=out_dir)

        final_zarr = out_dir / "2024.zarr"
        staging_zarr = out_dir / ".2024.zarr.staging.zarr"

        # Run 1: checkpoint 1 succeeds (Jan 1-2), checkpoint 2 fails (Jan 3-4)
        run1_windows: List[Tuple[pd.Timestamp, pd.Timestamp, bool]] = []

        def _fail_second_window(
            *,
            bbox: SpatialBoundingBox,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            levels: Any = None,
            harmonize: bool = True,
            exclude_static: bool = False,
        ) -> xr.Dataset:
            s_t = pd.Timestamp(start_date)
            e_t = pd.Timestamp(end_date)
            run1_windows.append((s_t, e_t, exclude_static))
            if len(run1_windows) == 2:
                raise RuntimeError("Simulated mid-checkpoint outage")
            n_hours = int((e_t - s_t) / pd.Timedelta(hours=1)) + 1
            ds_raw = _make_era5_hourly_dataset(
                s_t.isoformat(),
                periods=n_hours,
                include_static=not exclude_static,
            )
            return era5_mod.harmonize_era5_dataset(ds_raw, to_canonical=True) if harmonize else ds_raw

        with patch.object(ext, "_extract_google_arco_slice", side_effect=_fail_second_window):
            with pytest.raises(RuntimeError, match="Simulated mid-checkpoint outage"):
                ext.extract(
                    start_date="2024-01-01",
                    end_date="2024-01-05",
                    bbox=bbox,
                    variables=["2m_temperature"],
                    use_google_arco=True,
                    save_zarr=True,
                    resume=True,
                    checkpoint_days=2,
                    show_progress=False,
                )

        assert len(run1_windows) == 2
        assert not final_zarr.exists()
        assert staging_zarr.exists()
        with xr.open_zarr(staging_zarr, consolidated=False) as ds_stg:
            assert ds_stg.sizes["time"] == 48

        # Run 2: resume=True reuses staging store, skips Jan 1-2, appends Jan 3-5, promotes atomically
        run2_windows: List[Tuple[pd.Timestamp, pd.Timestamp, bool]] = []

        def _succeed_remaining(
            *,
            bbox: SpatialBoundingBox,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            levels: Any = None,
            harmonize: bool = True,
            exclude_static: bool = False,
        ) -> xr.Dataset:
            s_t = pd.Timestamp(start_date)
            e_t = pd.Timestamp(end_date)
            run2_windows.append((s_t, e_t, exclude_static))
            n_hours = int((e_t - s_t) / pd.Timedelta(hours=1)) + 1
            ds_raw = _make_era5_hourly_dataset(
                s_t.isoformat(),
                periods=n_hours,
                include_static=not exclude_static,
            )
            return era5_mod.harmonize_era5_dataset(ds_raw, to_canonical=True) if harmonize else ds_raw

        with patch.object(ext, "_extract_google_arco_slice", side_effect=_succeed_remaining):
            res_path = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-05",
                bbox=bbox,
                variables=["2m_temperature"],
                use_google_arco=True,
                save_zarr=True,
                resume=True,
                checkpoint_days=2,
                show_progress=False,
            )

        assert res_path == final_zarr
        assert final_zarr.exists()
        assert not staging_zarr.exists()
        assert len(run2_windows) == 2
        assert run2_windows[0][0] == pd.Timestamp("2024-01-03 00:00:00")
        assert run2_windows[0][2] is True
        assert run2_windows[1][0] == pd.Timestamp("2024-01-05 00:00:00")
        assert run2_windows[1][2] is True

        with xr.open_zarr(final_zarr, consolidated=False) as ds_out:
            assert ds_out.sizes["time"] == 120
            expected = pd.date_range("2024-01-01 00:00:00", periods=120, freq="1h")
            np.testing.assert_array_equal(ds_out["time"].values, expected.to_numpy())
            assert "geopotential_at_surface" in ds_out.data_vars

    def test_era5_cascade_fallback_resume_does_not_duplicate_timestamps(
        self,
        tmp_path: Path,
        reset_crs_state: None,
    ) -> None:
        out_dir = tmp_path / "era5_cascade_resume"
        bbox = SpatialBoundingBox(lat_min=-1.0, lat_max=0.5, lon_min=35.0, lon_max=36.0)
        zarr_path = out_dir / "2024.zarr"

        # Pre-populate 2024.zarr with Jan 1-2 (48 hourly steps)
        ds_init = era5_mod.harmonize_era5_dataset(
            _make_era5_hourly_dataset("2024-01-01 00:00:00", periods=48, include_static=True),
            to_canonical=True,
        )
        atomic_write_zarr(ds_init, zarr_path, mode="w", zarr_format=3, consolidated=False)

        ext = ERA5Extractor(
            output_dir=out_dir,
            use_legacy=False,
            use_google_arco=False,
            use_cds_arco=False,
        )

        google_calls: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        cds_calls: List[Tuple[pd.Timestamp, pd.Timestamp]] = []

        def _fake_google(
            *,
            bbox: SpatialBoundingBox,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            levels: Any = None,
            harmonize: bool = True,
            exclude_static: bool = False,
        ) -> xr.Dataset:
            s_t = pd.Timestamp(start_date)
            e_t = pd.Timestamp(end_date)
            google_calls.append((s_t, e_t))
            if len(google_calls) == 2:
                raise RuntimeError("Simulated Google ARCO failure on Jan 5-6")
            n_hours = int((e_t - s_t) / pd.Timedelta(hours=1)) + 1
            ds_raw = _make_era5_hourly_dataset(s_t.isoformat(), periods=n_hours, include_static=not exclude_static)
            return era5_mod.harmonize_era5_dataset(ds_raw, to_canonical=True) if harmonize else ds_raw

        def _fake_cds(
            *,
            bbox: SpatialBoundingBox,
            start_date: Any,
            end_date: Any,
            **kwargs: Any,
        ) -> xr.Dataset:
            s_t = pd.Timestamp(start_date)
            e_t = pd.Timestamp(end_date)
            cds_calls.append((s_t, e_t))
            n_hours = int((e_t - s_t) / pd.Timedelta(hours=1)) + 1
            ds_raw = _make_era5_hourly_dataset(s_t.isoformat(), periods=n_hours, include_static=True)
            return era5_mod.harmonize_era5_dataset(ds_raw, to_canonical=True) if kwargs.get("harmonize", True) else ds_raw

        with (
            patch.object(ext, "check_google_arco_availability", return_value=True),
            patch.object(ext, "_extract_google_arco_slice", side_effect=_fake_google),
            patch.object(ext, "_extract_cds_arco_slice", side_effect=_fake_cds),
        ):
            out = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-06",
                bbox=bbox,
                variables=["2m_temperature"],
                save_zarr=True,
                resume=True,
                checkpoint_days=2,
                show_progress=False,
            )

        assert out == zarr_path
        assert len(google_calls) == 2
        assert google_calls[0] == (pd.Timestamp("2024-01-03 00:00:00"), pd.Timestamp("2024-01-04 23:00:00"))
        assert google_calls[1] == (pd.Timestamp("2024-01-05 00:00:00"), pd.Timestamp("2024-01-06 23:00:00"))
        # CDS ARCO must only fetch the remaining uncovered tail (Jan 5-6)
        assert cds_calls == [(pd.Timestamp("2024-01-05 00:00:00"), pd.Timestamp("2024-01-06 23:00:00"))]

        with xr.open_zarr(zarr_path, consolidated=False) as ds_out:
            assert ds_out.sizes["time"] == 144
            expected = pd.date_range("2024-01-01 00:00:00", periods=144, freq="1h")
            np.testing.assert_array_equal(ds_out["time"].values, expected.to_numpy())


class TestIMERGValidationPromotionAndOpenFixes:
    """Regression tests for IMERG truncated HDF5 check, failed-year gating, and open() var filtering."""

    def test_validate_single_granule_rejects_missing_grid_time_and_truncated_hdf5(
        self, tmp_path: Path
    ) -> None:
        # 1. Valid HDF5 missing Grid/time passes h5py.is_hdf5 but must be rejected & unlinked
        missing_time = tmp_path / "missing_time.HDF5"
        with h5py.File(str(missing_time), "w") as h5f:
            grid = h5f.create_group("Grid")
            grid.create_dataset("lat", data=np.array([0.0, 1.0], dtype=np.float64))
        assert h5py.is_hdf5(str(missing_time))
        ok_path, err = imerg_mod._validate_single_granule(missing_time)
        assert ok_path is None
        assert err is not None and "truncated or unreadable" in err.lower()
        assert not missing_time.exists()

        # 2. Truncated HDF5 keeping superblock header must be rejected & unlinked
        good_h5 = _write_synthetic_imerg_h5(
            tmp_path / "truncated.HDF5",
            timestamp=pd.Timestamp("2024-01-01 00:00:00"),
            values=np.arange(1200, dtype=np.float32).reshape(1, 30, 40),
            lat=np.linspace(-1.5, 1.4, 30),
            lon=np.linspace(34.0, 37.9, 40),
        )
        raw_bytes = good_h5.read_bytes()
        good_h5.write_bytes(raw_bytes[: max(512, len(raw_bytes) // 3)])
        if h5py.is_hdf5(str(good_h5)):
            ok_path2, err2 = imerg_mod._validate_single_granule(good_h5)
            assert ok_path2 is None
            assert err2 is not None
            assert not good_h5.exists()
        else:
            ok_path2, err2 = imerg_mod._validate_single_granule(good_h5)
            assert ok_path2 is None
            assert err2 is not None
            assert not good_h5.exists()

    def test_stage_all_skips_zarr_promotion_when_year_has_download_failures(
        self, tmp_path: Path
    ) -> None:
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
        ts0 = pd.Timestamp("2024-01-01 00:00:00")
        ts1 = pd.Timestamp("2024-01-01 00:30:00")
        fn0 = _imerg_granule_filename(ts0)
        fn1 = _imerg_granule_filename(ts1)
        granules = [
            {"meta": {"native-id": fn0}, "umm": {"GranuleUR": fn0, "DataGranule": {"Identifiers": [{"Identifier": fn0}]}}},
            {"meta": {"native-id": fn1}, "umm": {"GranuleUR": fn1, "DataGranule": {"Identifiers": [{"Identifier": fn1}]}}},
        ]

        def _partial_dl(batch: Sequence[Any], local_path: str, **kwargs: Any) -> List[str]:
            dl_dir = Path(local_path)
            out: List[str] = []
            for g in batch:
                nid = g["meta"]["native-id"]
                if nid == fn1:
                    continue
                fp = _write_synthetic_imerg_h5(dl_dir / nid, timestamp=ts0)
                out.append(str(fp))
            return out

        ext = IMERGExtractor(output_dir=tmp_path, username="u", password="p", max_workers=2)
        with (
            patch("earthaccess.login") as mock_login,
            patch("earthaccess.search_data", return_value=granules),
            patch("earthaccess.download", side_effect=_partial_dl),
            patch("time.sleep"),
        ):
            mock_login.return_value.authenticated = True
            res = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-01",
                bbox=bbox,
                convert_to_zarr=True,
                stage="all",
                show_progress=False,
            )

        assert res.ok is False
        assert "2024-01" in res.failed_months
        assert res.zarr_stores == []
        assert not (tmp_path / "zarr" / "2024.zarr").exists()

    def test_imerg_result_open_hdf5_fallback_respects_requested_variables(
        self, tmp_path: Path, reset_crs_state: None
    ) -> None:
        bbox = SpatialBoundingBox(lat_min=-1.5, lat_max=1.5, lon_min=35.5, lon_max=37.5)
        ts0 = pd.Timestamp("2024-01-01 00:00:00")
        h5_path = _write_synthetic_imerg_h5(
            tmp_path / _imerg_granule_filename(ts0),
            timestamp=ts0,
            var_name="precipitation",
            extra_vars={
                "probabilityLiquidPrecipitation": (
                    np.full((1, 3, 4), 85.0, dtype=np.float32),
                    {"units": "%"},
                )
            },
        )

        res = IMERGResult(
            start_date=ts0.to_pydatetime(),
            end_date=ts0.to_pydatetime(),
            bbox=bbox,
            dataset_name="GPM_3IMERGHH",
            raw_dir=tmp_path,
            zarr_dir=None,
            files=[str(h5_path)],
            harmonize=False,
            max_workers=1,
            requested_variables=["precipitation"],
        )

        with res.open() as ds_out:
            data_vars = {str(v) for v in ds_out.data_vars if v != "spatial_ref"}
            assert data_vars == {"precipitation"}
            assert "probabilityLiquidPrecipitation" not in ds_out.data_vars
            assert "probability_liquid_precipitation" not in ds_out.data_vars
