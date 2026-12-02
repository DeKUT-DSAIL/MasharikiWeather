"""
Unit tests for extraction resilience, progress reporting, rate limiting,
manifest-backed caching, and pre-flight dry-run estimation.
"""

from __future__ import annotations

import builtins
import inspect
import io
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.dataset import extract_gridded, extract_stations, pull_weather_data
from masharikiweather.extract.apis.base import BaseExtractor, SpatialBoundingBox
from masharikiweather.extract.apis.era5 import ERA5Extractor
from masharikiweather.extract.apis.ghcnd import GHCNExtractor
from masharikiweather.extract.apis.imerg import IMERGExtractor
from masharikiweather.extract.apis.tahmo import TAHMOExtractor
from masharikiweather.extract.apis.credentials import CredentialsError
from masharikiweather.extract.apis.resilience import (
    CACHE_MANIFEST_SCHEMA_VERSION,
    GHCN_MAX_WORKERS_CAP,
    MAX_WORKERS_CAP,
    TAHMO_MAX_WORKERS_CAP,
    ExtractionCache,
    ExtractionEstimate,
    ExtractionManifestSummary,
    RateLimiter,
    ZarrCoverage,
    _NoOpProgressBar,
    _extract_retry_after_seconds,
    allocate_worker_budget,
    append_to_zarr,
    atomic_write_file,
    atomic_write_parquet,
    atomic_write_zarr,
    clamp_max_workers,
    compute_missing_zarr_windows,
    compute_parameter_hash,
    estimate_extraction,
    get_available_memory_mb,
    get_default_user_agent,
    http_get_bytes,
    inspect_zarr_coverage,
    make_progress_bar,
    retry_with_backoff,
    stream_merge_parquet,
    unpack_if_zip,
)


# ---------------------------------------------------------------------------
# 1. Source-Adaptive Progress Bar Tests
# ---------------------------------------------------------------------------


class TestProgressBar:
    """Tests for make_progress_bar and _NoOpProgressBar."""

    @pytest.mark.parametrize(
        "source,expected_unit,expected_desc",
        [
            ("tahmo", "station", "TAHMO stations"),
            ("era5", "chunk", "ERA5 chunks"),
            ("era5_arco", "chunk", "ERA5 ARCO chunks"),
            ("imerg", "granule", "IMERG granules"),
            ("open_meteo", "tile", "Open-Meteo tiles"),
            ("openmeteo", "tile", "Open-Meteo tiles"),
            ("ghcn", "station", "GHCN stations"),
        ],
    )
    def test_source_adaptive_desc_and_unit(
        self,
        source: str,
        expected_unit: str,
        expected_desc: str,
    ) -> None:
        buf = io.StringIO()
        pbar = make_progress_bar(
            [1, 2, 3],
            source=source,
            total=3,
            show_progress=True,
            file=buf,
        )
        try:
            assert pbar.unit == expected_unit
            assert pbar.desc == expected_desc
        finally:
            pbar.close()

    def test_show_progress_false_and_initial_on_resume(self) -> None:
        pbar = make_progress_bar(
            total=10,
            initial=4,
            source="tahmo",
            show_progress=False,
        )
        try:
            assert pbar.disable is True
            assert pbar.n == 4
            assert pbar.total == 10
        finally:
            pbar.close()

    def test_noop_fallback_when_tqdm_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "tqdm.auto" or name.startswith("tqdm"):
                raise ImportError("Simulated missing tqdm")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _fake_import)

        pbar = make_progress_bar(
            ["a", "b", "c"],
            source="imerg",
            total=3,
            initial=1,
            show_progress=False,
        )
        assert isinstance(pbar, _NoOpProgressBar)
        assert pbar.unit == "granule"
        assert pbar.desc == "IMERG granules"
        assert pbar.disable is True
        assert pbar.n == 1

        collected: List[str] = []
        with pbar as ctx:
            for item in ctx:
                collected.append(item)
            ctx.set_description("updated")
            ctx.set_postfix(cached=1)
            ctx.refresh()
            ctx.write("log line")
            ctx.update(2)

        assert collected == ["a", "b", "c"]
        assert pbar.desc == "updated"
        assert pbar.n == 6


# ---------------------------------------------------------------------------
# 2. ExtractionCache & manifest.json Checkpointing Tests
# ---------------------------------------------------------------------------


class TestExtractionCache:
    """Tests for ExtractionCache determinism, atomic I/O, resume, and thread safety."""

    def test_request_hash_determinism_and_sensitivity(self, tmp_path: Path) -> None:
        bbox = SpatialBoundingBox(lat_min=-4.0, lat_max=4.0, lon_min=33.0, lon_max=42.0)
        base_params: Dict[str, Any] = {
            "variables": ["precipitation", "temperature"],
            "start_date": "2023-01-01",
            "end_date": "2023-01-05",
            "bbox": bbox,
        }
        reordered_params: Dict[str, Any] = {
            "bbox": bbox,
            "end_date": "2023-01-05",
            "start_date": "2023-01-01",
            "variables": ["precipitation", "temperature"],
        }

        c1 = ExtractionCache(tmp_path, "tahmo", base_params)
        c2 = ExtractionCache(tmp_path, "tahmo", reordered_params)
        assert c1.request_hash == c2.request_hash

        diff_vars = dict(base_params, variables=["precipitation"])
        diff_start = dict(base_params, start_date="2023-01-02")
        diff_end = dict(base_params, end_date="2023-01-06")
        diff_bbox = dict(
            base_params,
            bbox=SpatialBoundingBox(lat_min=-5.0, lat_max=4.0, lon_min=33.0, lon_max=42.0),
        )

        hashes = {
            c1.request_hash,
            ExtractionCache(tmp_path, "tahmo", diff_vars).request_hash,
            ExtractionCache(tmp_path, "tahmo", diff_start).request_hash,
            ExtractionCache(tmp_path, "tahmo", diff_end).request_hash,
            ExtractionCache(tmp_path, "tahmo", diff_bbox).request_hash,
        }
        assert len(hashes) == 5

    def test_atomic_writes_tmp_file_does_not_mark_completed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache = ExtractionCache(tmp_path, "tahmo", {"start_date": "2023-01-01"})
        df = pd.DataFrame({"val": [1.0, 2.0]})

        def _crash_replace(src: Any, dst: Any) -> None:
            raise OSError("Simulated crash before atomic rename")

        monkeypatch.setattr(os, "replace", _crash_replace)
        with pytest.raises(OSError, match="Simulated crash"):
            cache.save_parquet("TA001", df)

        # Sibling .tmp file must be cleaned up on failure and target never created
        assert list(cache.cache_dir.glob("*.tmp")) == []
        assert not (cache.cache_dir / "TA001.parquet").exists()
        assert cache.is_done("TA001") is False

        monkeypatch.undo()
        manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema_version"] == CACHE_MANIFEST_SCHEMA_VERSION
        assert "TA001" not in manifest["partitions"]

    def test_parquet_dataset_and_bytes_round_trips(self, tmp_path: Path) -> None:
        cache = ExtractionCache(tmp_path, "era5", {"start_date": "2023-01-01"})

        df = pd.DataFrame(
            {"station": ["S1", "S2"], "temp": [22.5, 24.1]},
            index=pd.Index([0, 1], name="idx"),
        )
        pq_path = cache.save_parquet("part_pq", df)
        assert pq_path.is_file()
        assert cache.is_done("part_pq") is True
        loaded_df = cache.load_parquet("part_pq")
        pd.testing.assert_frame_equal(loaded_df, df)

        ds = xr.Dataset(
            {"t2m": (("time", "lat", "lon"), np.ones((2, 2, 2), dtype=np.float32))},
            coords={"time": [0, 1], "lat": [0.0, 1.0], "lon": [35.0, 36.0]},
        )
        nc_path = cache.save_dataset("part_nc", ds, fmt="netcdf")
        assert nc_path.is_file()
        assert cache.is_done("part_nc") is True
        with cache.load_dataset("part_nc") as loaded_ds:
            xr.testing.assert_identical(loaded_ds, ds)

        payload = b"\x00\x01mashariki-raw-bytes\xff"
        raw_path = cache.save_bytes("part_bin", payload, suffix=".bin")
        assert raw_path.is_file()
        assert cache.is_done("part_bin") is True
        assert cache.get_path("part_bin") == raw_path
        assert raw_path.read_bytes() == payload

    def test_mark_empty_and_mark_failed_resume_behavior(self, tmp_path: Path) -> None:
        params = {"start_date": "2023-01-01", "end_date": "2023-01-02"}
        cache = ExtractionCache(tmp_path, "tahmo", params, resume=True)
        cache.mark_empty("EMPTY_STN")
        cache.mark_failed("BAD_STN", RuntimeError("HTTP 503"))

        resumed = ExtractionCache(tmp_path, "tahmo", params, resume=True)
        assert resumed.is_done("EMPTY_STN") is True
        assert resumed.is_done("BAD_STN") is False

        summary = resumed.summary()
        assert isinstance(summary, ExtractionManifestSummary)
        assert summary.empty == 1
        assert summary.failed == 1
        assert summary.failed_items == {"BAD_STN": "HTTP 503"}
        assert resumed.get_failed() == {"BAD_STN": "HTTP 503"}

    def test_overwrite_bypasses_cache(self, tmp_path: Path) -> None:
        params = {"start_date": "2023-01-01"}
        cache = ExtractionCache(tmp_path, "tahmo", params, resume=True)
        cache.save_parquet("TA001", pd.DataFrame({"x": [1]}))
        cache.mark_empty("TA002")
        assert cache.is_done("TA001") is True
        assert cache.is_done("TA002") is True

        overwrite_cache = ExtractionCache(tmp_path, "tahmo", params, resume=True, overwrite=True)
        assert overwrite_cache.is_done("TA001") is False
        assert overwrite_cache.is_done("TA002") is False

    def test_thread_safe_concurrent_writes(self, tmp_path: Path) -> None:
        cache = ExtractionCache(tmp_path, "tahmo", {"start_date": "2023-01-01"})

        def _worker(idx: int) -> None:
            key = f"STN_{idx:03d}"
            if idx % 5 == 0:
                cache.mark_empty(key)
            elif idx % 7 == 0:
                cache.mark_failed(key, f"err_{idx}")
            else:
                cache.save_parquet(key, pd.DataFrame({"val": [float(idx)]}))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_worker, range(30)))

        manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8"))
        assert len(manifest["partitions"]) == 30

        summary = cache.summary()
        assert summary.total == 30
        assert summary.completed + summary.empty + summary.failed == 30

    def test_cleanup_keep_on_failure_behavior(self, tmp_path: Path) -> None:
        params_fail = {"case": "with_failure"}
        c_fail = ExtractionCache(tmp_path, "tahmo", params_fail)
        c_fail.save_parquet("OK", pd.DataFrame({"v": [1]}))
        c_fail.mark_failed("ERR", "timeout")

        assert c_fail.cleanup(keep_on_failure=True) is False
        assert c_fail.cache_dir.exists() is True

        assert c_fail.cleanup(keep_on_failure=False) is True
        assert c_fail.cache_dir.exists() is False

        params_ok = {"case": "clean"}
        c_ok = ExtractionCache(tmp_path, "tahmo", params_ok)
        c_ok.save_parquet("OK", pd.DataFrame({"v": [1]}))
        assert c_ok.cleanup(keep_on_failure=True) is True
        assert c_ok.cache_dir.exists() is False


# ---------------------------------------------------------------------------
# 3. RateLimiter & retry_with_backoff Tests
# ---------------------------------------------------------------------------


class TestRateLimiterAndRetry:
    """Tests for RateLimiter and retry_with_backoff with mocked time.sleep."""

    def test_rate_limiter_enforces_spacing_after_burst(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = {"t": 100.0}
        sleeps: List[float] = []

        def _fake_monotonic() -> float:
            return clock["t"]

        def _fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock["t"] += seconds

        monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.monotonic", _fake_monotonic)
        monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.sleep", _fake_sleep)

        limiter = RateLimiter(requests_per_second=2.0, burst=2)
        assert limiter.acquire() == 0.0
        assert limiter.acquire() == 0.0
        assert sleeps == []

        waited = limiter.acquire()
        assert waited == pytest.approx(0.5)
        assert sleeps == [pytest.approx(0.5)]

        with limiter:
            pass
        assert len(sleeps) == 2
        assert sleeps[1] == pytest.approx(0.5)

    def test_retry_with_backoff_exponential_and_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps: List[float] = []
        retries_seen: List[int] = []
        attempts = {"count": 0}

        monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.sleep", sleeps.append)

        def _flaky() -> str:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise ConnectionError(f"transient #{attempts['count']}")
            return "ok"

        result = retry_with_backoff(
            _flaky,
            max_retries=3,
            base_delay=1.0,
            max_delay=10.0,
            jitter=False,
            retry_on=(ConnectionError,),
            on_retry=lambda attempt, exc, delay: retries_seen.append(attempt),
        )

        assert result == "ok"
        assert attempts["count"] == 3
        assert retries_seen == [1, 2]
        assert sleeps == [1.0, 2.0]

    def test_retry_with_backoff_honors_retry_after(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps: List[float] = []
        monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.sleep", sleeps.append)

        class _RateLimitError(Exception):
            def __init__(self, retry_after: str) -> None:
                super().__init__("429 Too Many Requests")
                self.response = SimpleNamespace(headers={"Retry-After": retry_after})

        calls = {"n": 0}

        def _call() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise _RateLimitError("12")
            return "recovered"

        out = retry_with_backoff(
            _call,
            max_retries=2,
            base_delay=1.0,
            max_delay=60.0,
            jitter=False,
            retry_on=(_RateLimitError,),
        )
        assert out == "recovered"
        assert sleeps == [12.0]

    def test_retry_with_backoff_stops_immediately_on_non_retryable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sleeps: List[float] = []
        monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.sleep", sleeps.append)

        calls = {"n": 0}

        def _fatal() -> None:
            calls["n"] += 1
            raise ValueError("Invalid parameter")

        with pytest.raises(ValueError, match="Invalid parameter"):
            retry_with_backoff(
                _fatal,
                max_retries=3,
                base_delay=1.0,
                retry_on=(TimeoutError,),
            )

        assert calls["n"] == 1
        assert sleeps == []


# ---------------------------------------------------------------------------
# 4. Pre-Flight Dry-Run & BaseExtractor Helper Tests
# ---------------------------------------------------------------------------


class TestDryRunAndBaseHelpers:
    """Tests for estimate_extraction, dry_run flags, and BaseExtractor helpers."""

    @pytest.mark.parametrize(
        "source,expected_unit",
        [
            ("tahmo", "station"),
            ("era5", "chunk"),
            ("era5_arco", "chunk"),
            ("imerg", "granule"),
            ("open_meteo", "tile"),
        ],
    )
    def test_estimate_extraction_unit_names_and_metrics(
        self,
        source: str,
        expected_unit: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _no_network(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Network access is forbidden during dry-run estimation")

        monkeypatch.setattr(socket, "create_connection", _no_network)

        est = estimate_extraction(
            source=source,
            start_date="2023-01-01",
            end_date="2023-01-03",
            bbox=[-1.5, 36.0, 1.5, 38.0],
            variables=["precipitation", "temperature"],
        )
        assert isinstance(est, ExtractionEstimate)
        assert est.unit_name == expected_unit
        assert est.num_units > 0
        assert est.estimated_requests > 0
        assert est.estimated_size_mb > 0.0
        assert est.summary_text != ""
        assert expected_unit in est.summary_text

    def test_extract_stations_dry_run_no_network_no_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _no_network(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Network access is forbidden during dry_run=True")

        monkeypatch.setattr(socket, "create_connection", _no_network)
        out_dir = tmp_path / "stations_out_should_not_exist"

        est = extract_stations(
            source="tahmo",
            start_date="2023-01-01",
            end_date="2023-01-05",
            bbox=[-2.0, 35.0, 2.0, 39.0],
            variables=["pr"],
            output_dir=out_dir,
            stations=["TA00001", "TA00002", "TA00003"],
            dry_run=True,
        )

        assert isinstance(est, ExtractionEstimate)
        assert est.unit_name == "station"
        assert est.num_units == 3
        assert est.estimated_requests > 0
        assert est.estimated_size_mb > 0.0
        assert out_dir.exists() is False

    def test_extract_gridded_dry_run_no_network_no_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _no_network(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Network access is forbidden during dry_run=True")

        monkeypatch.setattr(socket, "create_connection", _no_network)
        out_dir = tmp_path / "gridded_out_should_not_exist"

        est = extract_gridded(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-10",
            bbox=[-2.0, 35.0, 2.0, 39.0],
            variables=["2m_temperature", "total_precipitation"],
            output_dir=out_dir,
            chunk_days=5,
            dry_run=True,
        )

        assert isinstance(est, ExtractionEstimate)
        assert est.unit_name == "chunk"
        assert est.num_units == 2
        assert est.estimated_requests == 2
        assert est.estimated_size_mb > 0.0
        assert out_dir.exists() is False

    def test_base_extractor_resilience_helpers(self, tmp_path: Path) -> None:
        class _DummyExtractor(BaseExtractor):
            extractor_name = "imerg"

            def extract(self, *args: Any, **kwargs: Any) -> Any:
                return None

        ext = _DummyExtractor()
        buf = io.StringIO()
        pbar = ext.progress_bar(total=5, show_progress=True, file=buf)
        try:
            assert pbar.unit == "granule"
            assert pbar.disable is False
        finally:
            pbar.close()

        cache = ext.create_cache(tmp_path, {"start_date": "2023-01-01"})
        assert isinstance(cache, ExtractionCache)
        assert cache.source == "imerg"

        limiter = ext.create_rate_limiter(requests_per_second=5.0, burst=2)
        assert isinstance(limiter, RateLimiter)

        est = ext.estimate_extraction(
            start_date="2023-01-01",
            end_date="2023-01-01",
            bbox=[-1.0, 36.0, 1.0, 38.0],
        )
        assert isinstance(est, ExtractionEstimate)
        assert est.unit_name == "granule"
        assert est.num_units == 48


# ---------------------------------------------------------------------------
# 5. Extractor Integration Tests (Mocked Network)
# ---------------------------------------------------------------------------


class TestExtractorIntegration:
    """Mocked integration tests for wired extractors."""

    def test_tahmo_extract_failure_retention_and_resume(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ext = TAHMOExtractor(
            output_dir=tmp_path,
            api_key="test_key",
            api_secret="test_secret",
            request_delay=0.0,
            max_workers=1,
        )

        called_run1: List[str] = []

        def _make_df(val: float) -> pd.DataFrame:
            idx = pd.date_range("2023-01-01", periods=2, freq="1h", name="time")
            return pd.DataFrame({"pr": [val, val + 1.0]}, index=idx)

        def _fake_extract_run1(
            station_code: str,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            **kwargs: Any,
        ) -> pd.DataFrame:
            called_run1.append(station_code)
            if station_code == "TA00003":
                raise ValueError("Persistent station error")
            return _make_df(1.0 if station_code == "TA00001" else 2.0)

        monkeypatch.setattr(ext, "_extract_station", _fake_extract_run1)

        res1 = ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-02",
            stations=["TA00001", "TA00002", "TA00003"],
            parquet_layout="station",
            generate_metadata=False,
            show_progress=False,
            resume=True,
            keep_cache=False,
        )

        assert sorted(called_run1) == ["TA00001", "TA00002", "TA00003"]
        assert "TA00001" in res1 and "TA00002" in res1
        assert "TA00003" not in res1

        manifests = list((tmp_path / ".extract_cache" / "tahmo").glob("*/manifest.json"))
        assert len(manifests) == 1
        manifest_data = json.loads(manifests[0].read_text(encoding="utf-8"))
        assert manifest_data["partitions"]["TA00001"]["status"] == "completed"
        assert manifest_data["partitions"]["TA00002"]["status"] == "completed"
        assert manifest_data["partitions"]["TA00003"]["status"] == "failed"

        called_run2: List[str] = []

        def _fake_extract_run2(
            station_code: str,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            **kwargs: Any,
        ) -> pd.DataFrame:
            called_run2.append(station_code)
            return _make_df(3.0)

        monkeypatch.setattr(ext, "_extract_station", _fake_extract_run2)

        res2 = ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-02",
            stations=["TA00001", "TA00002", "TA00003"],
            parquet_layout="station",
            generate_metadata=False,
            show_progress=False,
            resume=True,
            keep_cache=False,
        )

        assert called_run2 == ["TA00003"]
        assert set(res2.keys()) == {"TA00001", "TA00002", "TA00003"}
        assert list((tmp_path / ".extract_cache" / "tahmo").glob("*/manifest.json")) == []

    def test_extractors_dry_run_no_network(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _no_network(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Network access is forbidden during dry_run=True")

        monkeypatch.setattr(socket, "create_connection", _no_network)
        bbox = SpatialBoundingBox(lat_min=-2.0, lat_max=2.0, lon_min=35.0, lon_max=39.0)

        tahmo_est = TAHMOExtractor(
            output_dir=tmp_path / "tahmo",
            api_key="k",
            api_secret="s",
        ).extract(
            "2023-01-01",
            "2023-01-03",
            stations=["TA00001", "TA00002"],
            dry_run=True,
        )
        assert isinstance(tahmo_est, ExtractionEstimate)
        assert tahmo_est.source == "tahmo"
        assert tahmo_est.unit_name == "station"
        assert tahmo_est.num_units == 2

        era5_est = ERA5Extractor(output_dir=tmp_path / "era5").extract(
            "2023-01-01",
            "2023-01-05",
            bbox=bbox,
            variables=["2m_temperature"],
            dry_run=True,
        )
        assert isinstance(era5_est, ExtractionEstimate)
        assert era5_est.source == "era5"
        assert era5_est.unit_name == "chunk"
        assert era5_est.num_units == 1

        imerg_est = IMERGExtractor(output_dir=tmp_path / "imerg").extract(
            "2023-01-01",
            "2023-01-02",
            bbox=bbox,
            dry_run=True,
        )
        assert isinstance(imerg_est, ExtractionEstimate)
        assert imerg_est.source == "imerg"
        assert imerg_est.unit_name == "granule"
        assert imerg_est.num_units == 96

        ghcn_est = GHCNExtractor(output_dir=tmp_path / "ghcn").extract(
            "2023-01-01",
            "2023-01-03",
            stations=["KE000063740"],
            dry_run=True,
        )
        assert isinstance(ghcn_est, ExtractionEstimate)
        assert ghcn_est.source in ("ghcn", "ghcnd")
        assert ghcn_est.unit_name == "station"
        assert ghcn_est.num_units == 1


# ---------------------------------------------------------------------------
# 6. Max Workers Clamping and Multi-Source Kwarg Forwarding Tests
# ---------------------------------------------------------------------------


class TestMaxWorkersClampAndKwargForwarding:
    """Validate max_workers clamping and strict kwarg filtering across multi-source pulls."""

    def test_clamp_max_workers_bounds(self) -> None:
        assert MAX_WORKERS_CAP == 16
        assert TAHMO_MAX_WORKERS_CAP == 16
        assert GHCN_MAX_WORKERS_CAP == 24
        assert clamp_max_workers(None) == 4
        assert clamp_max_workers(8) == 8
        assert clamp_max_workers(48, source="imerg") == 48

        with pytest.warns(UserWarning, match="below minimum"):
            assert clamp_max_workers(0) == 1

        with pytest.warns(UserWarning, match="exceeds maximum allowed"):
            assert clamp_max_workers(200, source="tahmo") == 16

        with pytest.warns(UserWarning, match="exceeds maximum allowed"):
            assert clamp_max_workers(200, source="ghcnd") == 24

    def test_pull_weather_data_filters_kwargs_and_clamps_max_workers(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorded: Dict[str, Any] = {}

        class _StubTAHMOExtractor:
            def __init__(
                self,
                output_dir: Any,
                api_key: Any = None,
                api_secret: Any = None,
                max_workers: int = 4,
                show_progress: bool = True,
                resume: bool = True,
                overwrite: bool = False,
                keep_cache: bool = False,
            ) -> None:
                recorded["tahmo_init_workers"] = max_workers
                self.output_dir = Path(output_dir)

            def extract(
                self,
                start_date: Any,
                end_date: Any,
                bbox: Any = None,
                variables: Any = None,
                save_parquet: bool = True,
                max_workers: int = 4,
                show_progress: bool = True,
                resume: bool = True,
                overwrite: bool = False,
                keep_cache: bool = False,
            ) -> Dict[str, Path]:
                recorded["tahmo_extract_workers"] = max_workers
                p = self.output_dir / "2023.parquet"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"PAR1")
                return {"2023": p}

        class _StubGHCNExtractor:
            def __init__(
                self,
                output_dir: Any,
                resolution: str = "daily",
                show_progress: bool = True,
                resume: bool = True,
                overwrite: bool = False,
                keep_cache: bool = False,
            ) -> None:
                recorded["ghcn_init_called"] = True
                self.output_dir = Path(output_dir)

            def extract(
                self,
                start_date: Any,
                end_date: Any,
                bbox: Any = None,
                variables: Any = None,
                save_parquet: bool = True,
                show_progress: bool = True,
                resume: bool = True,
                overwrite: bool = False,
                keep_cache: bool = False,
            ) -> Dict[str, Path]:
                recorded["ghcn_extract_called"] = True
                p = self.output_dir / "ghcn.parquet"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"PAR1")
                return {"ghcn": p}

        class _StubERA5Extractor:
            def __init__(
                self,
                output_dir: Any,
                use_legacy: Any = None,
                use_cds_arco: Any = None,
                use_google_arco: Any = None,
                data_format: Any = None,
                prefer_arco: Any = None,
                force_cds: Any = None,
                cds_key: Any = None,
                cds_url: Any = None,
                cds_arco_url: Any = None,
                chunking: Any = None,
                stream: Any = None,
                show_progress: bool = True,
                resume: bool = True,
                overwrite: bool = False,
                keep_cache: bool = False,
            ) -> None:
                recorded["era5_init_called"] = True
                recorded["era5_init_data_format"] = data_format
                self.output_dir = Path(output_dir)

            def extract(
                self,
                start_date: Any,
                end_date: Any,
                bbox: Any = None,
                variables: Any = None,
                levels: Any = None,
                save_zarr: bool = True,
                use_legacy: Any = None,
                use_cds_arco: Any = None,
                use_google_arco: Any = None,
                data_format: Any = None,
                force_cds: Any = None,
                prefer_arco: Any = None,
                chunk_days: int = 5,
                chunking: Any = None,
                stream: Any = None,
                cds_key: Any = None,
                cds_url: Any = None,
                cds_arco_url: Any = None,
                show_progress: bool = True,
                resume: bool = True,
                overwrite: bool = False,
                keep_cache: bool = False,
            ) -> Path:
                recorded["era5_extract_called"] = True
                recorded["era5_extract_data_format"] = data_format
                p = self.output_dir / "era5.zarr"
                p.mkdir(parents=True, exist_ok=True)
                return p

        import masharikiweather.extract.apis.tahmo as tahmo_mod
        import masharikiweather.extract.apis.ghcnd as ghcnd_mod
        import masharikiweather.extract.apis.era5 as era5_mod

        real_era5_cls = era5_mod.ERA5Extractor
        assert inspect.signature(real_era5_cls.__init__).parameters["data_format"].default == "netcdf4"
        assert inspect.signature(real_era5_cls.extract).parameters["data_format"].default is None
        assert real_era5_cls(output_dir=tmp_path / "era5_default_sig").data_format == "netcdf4"
        assert inspect.signature(extract_gridded).parameters["data_format"].default == "netcdf4"

        monkeypatch.setattr(tahmo_mod, "TAHMOExtractor", _StubTAHMOExtractor)
        monkeypatch.setattr(ghcnd_mod, "GHCNExtractor", _StubGHCNExtractor)
        monkeypatch.setattr(era5_mod, "ERA5Extractor", _StubERA5Extractor)

        with pytest.warns(UserWarning, match="exceeds maximum allowed"):
            res = pull_weather_data(
                start_date="2023-01-01",
                end_date="2023-01-02",
                bbox=[-2.0, 35.0, 2.0, 39.0],
                station_source=["tahmo", "ghcn"],
                gridded_source=["era5"],
                output_dir=tmp_path,
                max_workers=200,
                show_progress=False,
            )

        assert recorded["tahmo_init_workers"] == 16
        assert recorded["tahmo_extract_workers"] == 16
        assert recorded["ghcn_init_called"] is True
        assert recorded["ghcn_extract_called"] is True
        assert recorded["era5_init_called"] is True
        assert recorded["era5_extract_called"] is True
        assert recorded["era5_init_data_format"] == "netcdf4"
        assert recorded["era5_extract_data_format"] == "netcdf4"
        assert res["stations"]["tahmo"] is not None
        assert res["stations"]["ghcn"] is not None
        assert res["gridded"]["era5"] is not None

        # Sequential mode (concurrent_sources=False) gives TAHMO the full clamped cap (16)
        recorded.clear()
        with pytest.warns(UserWarning, match="exceeds maximum allowed"):
            pull_weather_data(
                start_date="2023-01-01",
                end_date="2023-01-02",
                bbox=[-2.0, 35.0, 2.0, 39.0],
                station_source=["tahmo", "ghcn"],
                gridded_source=["era5"],
                output_dir=tmp_path / "seq",
                max_workers=200,
                concurrent_sources=False,
                show_progress=False,
            )
        assert recorded["tahmo_init_workers"] == 16
        assert recorded["tahmo_extract_workers"] == 16

        # Direct extract_stations / extract_gridded calls with max_workers=200 must also not raise TypeError
        ghcn_res = extract_stations(
            source="ghcn",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path / "direct_ghcn",
            max_workers=200,
            show_progress=False,
        )
        assert isinstance(ghcn_res, dict)

        era5_res = extract_gridded(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path / "direct_era5",
            max_workers=200,
            show_progress=False,
        )
        assert isinstance(era5_res, Path)


# ---------------------------------------------------------------------------
# 7. RAM-Safe Streaming and Worker Budget Tests
# ---------------------------------------------------------------------------


class TestRamSafeStreamingAndBudget:
    """Validate memory query, worker budget allocation, Parquet streaming merge, and Zarr append."""

    def test_get_available_memory_mb(self) -> None:
        mem = get_available_memory_mb()
        if mem is not None:
            assert mem > 0.0

    def test_allocate_worker_budget(self) -> None:
        outer, per_src = allocate_worker_budget(3, 200)
        assert (outer, per_src) == (3, 66)

        with pytest.warns(UserWarning, match="exceeds maximum allowed"):
            outer_capped, per_capped = allocate_worker_budget(3, 200, max_cap=MAX_WORKERS_CAP)
        assert (outer_capped, per_capped) == (3, 5)
        assert outer_capped * per_capped <= MAX_WORKERS_CAP

        outer_1, per_1 = allocate_worker_budget(1, 8)
        assert (outer_1, per_1) == (1, 8)

    def test_stream_merge_parquet_heterogeneous_schemas(self, tmp_path: Path) -> None:
        p1 = tmp_path / "s1.parquet"
        p2 = tmp_path / "s2.parquet"
        pd.DataFrame({"station_id": ["S1", "S1"], "te": [21.0, 22.0]}).to_parquet(p1)
        pd.DataFrame({"station_id": ["S2"], "pr": [1.5]}).to_parquet(p2)

        out = tmp_path / "merged.parquet"
        merged_path = stream_merge_parquet([p1, p2], out, batch_size=1, delete_inputs=True)
        assert merged_path == out
        assert out.is_file()
        assert not p1.exists()
        assert not p2.exists()

        df = pd.read_parquet(out)
        assert len(df) == 3
        assert set(["station_id", "te", "pr"]).issubset(df.columns)

    def test_append_to_zarr(self, tmp_path: Path) -> None:
        store = tmp_path / "test.zarr"
        t1 = pd.date_range("2023-01-01", periods=2, freq="h")
        t2 = pd.date_range("2023-01-01T02:00:00", periods=2, freq="h")
        ds1 = xr.Dataset(
            {"t2m": (("time", "lat"), np.ones((2, 2)))},
            coords={"time": t1, "lat": [0.0, 1.0]},
        )
        ds2 = xr.Dataset(
            {"t2m": (("time", "lat"), np.full((2, 2), 2.0))},
            coords={"time": t2, "lat": [0.0, 1.0]},
        )

        append_to_zarr(ds1, store)
        append_to_zarr(ds2, store)

        opened = xr.open_zarr(store, consolidated=False)
        assert opened.sizes["time"] == 4
        assert float(opened["t2m"].isel(time=0, lat=0).values) == 1.0
        assert float(opened["t2m"].isel(time=3, lat=0).values) == 2.0


def test_pull_weather_data_extracts_only_requested_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pull_weather_data does not pull default era5/tahmo when omitted."""
    called: List[str] = []

    def _fake_station(**kwargs: Any) -> Dict[str, Path]:
        called.append(f"station:{kwargs['source']}")
        return {}

    def _fake_gridded(**kwargs: Any) -> Path:
        called.append(f"gridded:{kwargs['source']}")
        return tmp_path / "out.zarr"

    def _no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Live network access is forbidden in unit tests")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr("masharikiweather.dataset.extract_stations", _fake_station)
    monkeypatch.setattr("masharikiweather.dataset.extract_gridded", _fake_gridded)

    with pytest.raises(ValueError, match="station_source"):
        pull_weather_data("2023-01-01", "2023-01-02", output_dir=tmp_path)

    res_st = pull_weather_data("2023-01-01", "2023-01-02", station_source=["ghcn"], output_dir=tmp_path)
    assert called == ["station:ghcn"]
    assert res_st["gridded"] == {}

    called.clear()
    res_gr = pull_weather_data("2023-01-01", "2023-01-02", gridded_source=["imerg"], output_dir=tmp_path)
    assert called == ["gridded:imerg"]
    assert res_gr["stations"] == {}


def test_extraction_cache_cross_hash_reuse_and_ttl_lifecycle(tmp_path: Path) -> None:
    """Verify strictly compatible v2 peer hashes are reused, mismatches rejected, and expired caches pruned."""
    import time

    c1 = ExtractionCache(
        tmp_path,
        source="tahmo",
        request_params={
            "start_date": "20230101",
            "end_date": "20230630",
            "bbox": [-5.0, 29.0, 5.0, 42.0],
            "variables": ["te"],
            "stations": ["TA00001", "TA00002"],
            "run_tag": "run_a",
        },
    )
    df_st = pd.DataFrame({"time": [pd.Timestamp("2023-01-01")], "te": [22.5]})
    c1.save_parquet("TA00001_20230101_20230630", df_st)

    # Identical scientific parameters with different non-scientific metadata -> safe peer reuse
    c_compat = ExtractionCache(
        tmp_path,
        source="tahmo",
        request_params={
            "start_date": "20230101",
            "end_date": "20230630",
            "bbox": [-5.0, 29.0, 5.0, 42.0],
            "variables": ["te"],
            "stations": ["TA00001", "TA00002"],
            "run_tag": "run_b",
        },
    )
    assert c_compat.request_hash != c1.request_hash
    assert c_compat.is_done("TA00001_20230101_20230630") is True
    loaded = c_compat.load_parquet("TA00001_20230101_20230630")
    assert float(loaded["te"].iloc[0]) == 22.5

    # Different bbox or station list -> MUST NOT reuse under schema_version=2 (MW-01)
    c2 = ExtractionCache(
        tmp_path,
        source="tahmo",
        request_params={
            "start_date": "20230101",
            "end_date": "20230630",
            "bbox": [-2.0, 34.0, 2.0, 38.0],
            "variables": ["te"],
            "stations": ["TA00001"],
        },
    )
    assert c2.request_hash != c1.request_hash
    assert c2.is_done("TA00001_20230101_20230630") is False

    # Incompatible variables -> no reuse
    c3 = ExtractionCache(
        tmp_path,
        source="tahmo",
        request_params={
            "start_date": "20230101",
            "end_date": "20230630",
            "bbox": [-1.0, 35.0, 1.0, 37.0],
            "variables": ["te"],
        },
    )
    c3.save_parquet("TA00003_20230101_20230630", df_st)

    c4 = ExtractionCache(
        tmp_path,
        source="tahmo",
        request_params={
            "start_date": "20230101",
            "end_date": "20230630",
            "bbox": [-1.0, 35.0, 1.0, 37.0],
            "variables": ["te", "pr"],
        },
    )
    assert c4.is_done("TA00003_20230101_20230630") is False

    # TTL lifecycle: backdate c1 manifest updated_at by 10 days -> pruned when c5 initializes with 7-day TTL
    with open(c1.manifest_path, "r", encoding="utf-8") as fh:
        m1 = json.load(fh)
    m1["updated_at"] = time.time() - (10.0 * 86400.0)
    with open(c1.manifest_path, "w", encoding="utf-8") as fh:
        json.dump(m1, fh)

    c5 = ExtractionCache(
        tmp_path,
        source="tahmo",
        request_params={"start_date": "20240101", "end_date": "20240102"},
        cache_ttl_days=7.0,
    )
    assert not c1.cache_dir.exists()
    assert c5.cache_dir.exists()


# ---------------------------------------------------------------------------
# 8. Phase 1 Remediation Verification Tests (MW-01, MW-20, MW-26, MW-30, MW-37, MW-41, MW-53)
# ---------------------------------------------------------------------------


def test_cache_rejects_cross_bbox_and_param_mismatch(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify schema_version=2 enforcement, pre-v2 rejection, and strict parameter equality (MW-01)."""
    import logging

    base_params: Dict[str, Any] = {
        "start_date": "2023-01-01",
        "end_date": "2023-01-31",
        "bbox": SpatialBoundingBox(lat_min=-4.7, lat_max=5.5, lon_min=33.8, lon_max=41.9),
        "stations": ["TA00001", "TA00002"],
        "levels": [850, 700],
        "chosen": "cds_arco",
        "variables": ["2m_temperature", "total_precipitation"],
        "version": "V07B",
        "harmonize": True,
        "dataset": "controlled",
        "data_format": "netcdf4",
        "stream": "oper",
        "chunking": "time",
        "save_zarr": True,
        "cds_arco_url": "https://example.org/arco/v1",
    }

    c_base = ExtractionCache(tmp_path, source="era5", request_params=base_params)
    manifest_disk = json.loads(c_base.manifest_path.read_text(encoding="utf-8"))
    assert manifest_disk["schema_version"] == 2

    df = pd.DataFrame({"val": [1.0, 2.0]})
    c_base.save_parquet("2023-01", df)
    c_base.save_parquet("TA00001_20230101_20230131", df)

    # Every strict provenance/scientific parameter change MUST reject peer reuse
    mismatches: List[Tuple[str, Any]] = [
        ("bbox", SpatialBoundingBox(lat_min=-18.0, lat_max=19.0, lon_min=17.0, lon_max=52.0)),
        ("stations", ["TA00001"]),
        ("levels", [850, 500]),
        ("chosen", "google_arco"),
        ("variables", ["2m_temperature"]),
        ("version", "V06B"),
        ("harmonize", False),
        ("dataset", "raw"),
        ("data_format", "grib"),
        ("stream", "wave"),
        ("chunking", "geo"),
        ("save_zarr", False),
        ("cds_arco_url", "https://example.org/arco/v2"),
        # Explicit date keys MUST NOT bypass start_date / end_date equality checks
        ("end_date", "2023-01-15"),
        ("start_date", "2023-01-05"),
    ]

    for field_name, altered_val in mismatches:
        mutated = dict(base_params)
        mutated[field_name] = altered_val
        c_mut = ExtractionCache(tmp_path, source="era5", request_params=mutated)
        assert c_mut.is_done("2023-01") is False, f"Expected mismatch on '{field_name}' to reject month key"
        assert (
            c_mut.is_done("TA00001_20230101_20230131") is False
        ), f"Expected mismatch on '{field_name}' to reject explicit-date key"

    # Pre-v2 manifest rejection (both missing schema_version and explicit schema_version=1)
    legacy_dir = tmp_path / "legacy_case"
    legacy_params = {"start_date": "2023-02-01", "end_date": "2023-02-05", "bbox": [-1.0, 35.0, 1.0, 37.0]}
    c_seed = ExtractionCache(legacy_dir, source="tahmo", request_params=legacy_params)
    c_seed.save_parquet("STN_OLD", df)

    # Downgrade on-disk manifest to schema_version=1
    m_v1 = json.loads(c_seed.manifest_path.read_text(encoding="utf-8"))
    m_v1["schema_version"] = 1
    c_seed.manifest_path.write_text(json.dumps(m_v1), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="MasharikiWeather.Extract.Resilience"):
        c_reload = ExtractionCache(legacy_dir, source="tahmo", request_params=legacy_params, resume=True)
        assert c_reload.is_done("STN_OLD") is False
        # Repeated check on the same directory logs only once
        c_reload_again = ExtractionCache(legacy_dir, source="tahmo", request_params=legacy_params, resume=True)
        assert c_reload_again.is_done("STN_OLD") is False

    v1_warnings = [rec.message for rec in caplog.records if "pre-v2" in rec.message]
    assert len(v1_warnings) == 1

    # Peer cache with missing schema_version (implicit v1) must also be rejected
    peer_legacy_dir = tmp_path / "peer_legacy"
    c_peer_v1 = ExtractionCache(peer_legacy_dir, source="imerg", request_params={"start_date": "2023-03-01", "end_date": "2023-03-05", "note": "a"})
    c_peer_v1.save_parquet("2023_03", df)
    m_peer = json.loads(c_peer_v1.manifest_path.read_text(encoding="utf-8"))
    del m_peer["schema_version"]
    c_peer_v1.manifest_path.write_text(json.dumps(m_peer), encoding="utf-8")

    c_peer_new = ExtractionCache(peer_legacy_dir, source="imerg", request_params={"start_date": "2023-03-01", "end_date": "2023-03-05", "note": "b"})
    assert c_peer_new.is_done("2023_03") is False


def test_transient_errors_mark_failed_not_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify transient errors mark failed (not empty) and retry_with_backoff fails fast on deterministic errors (MW-20, MW-40)."""
    import ssl
    import urllib.error

    params = {"start_date": "2023-01-01", "end_date": "2023-01-03", "stations": ["STN1", "STN2", "STN3"]}
    cache = ExtractionCache(tmp_path, source="ghcnd", request_params=params)

    cache.mark_empty("STN1")
    cache.mark_failed("STN2", RuntimeError("HTTP 503 Service Unavailable"))
    cache.save_parquet("STN3", pd.DataFrame({"val": [10.0]}))

    assert cache.get_status("STN1") == "empty"
    assert cache.get_status("STN2") == "failed"
    assert cache.get_status("STN3") == "completed"
    assert cache.is_done("STN1") is True
    assert cache.is_done("STN2") is False
    assert cache.is_done("STN3") is True
    assert cache.get_path("STN2") is None
    assert cache.get_failed() == {"STN2": "HTTP 503 Service Unavailable"}

    # Resumed instance preserves distinction between empty and failed
    resumed = ExtractionCache(tmp_path, source="ghcnd", request_params=params, resume=True)
    assert resumed.is_done("STN1") is True
    assert resumed.is_done("STN2") is False
    assert resumed.summary().empty == 1
    assert resumed.summary().failed == 1
    assert resumed.summary().completed == 1

    # Marking a previously completed key as failed invalidates is_done and get_path
    resumed.mark_failed("STN3", TimeoutError("read timed out"))
    assert resumed.is_done("STN3") is False
    assert resumed.get_path("STN3") is None

    # Sibling hash MUST NOT promote failed or empty entries
    sibling = ExtractionCache(tmp_path, source="ghcnd", request_params=dict(params, run_id="2"))
    assert sibling.is_done("STN2") is False
    assert sibling.is_done("STN1") is False

    # retry_with_backoff: fail fast on SSLError, CredentialsError, and non-429 4xx
    sleeps: List[float] = []
    monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.sleep", sleeps.append)

    for fatal_exc in (
        ssl.SSLError("certificate verify failed"),
        CredentialsError("TAHMO", "Missing key"),
        urllib.error.HTTPError("https://example.org", 404, "Not Found", hdrs={}, fp=None),  # type: ignore[arg-type]
        urllib.error.HTTPError("https://example.org", 403, "Forbidden", hdrs={}, fp=None),  # type: ignore[arg-type]
    ):
        calls = {"n": 0}

        def _raise_fatal(exc: BaseException = fatal_exc) -> None:
            calls["n"] += 1
            raise exc

        with pytest.raises(type(fatal_exc)):
            retry_with_backoff(_raise_fatal, max_retries=3, base_delay=1.0, jitter=False)
        assert calls["n"] == 1
        assert sleeps == []

    # retry_with_backoff: retries HTTP 429 with urllib-style direct exc.headers Retry-After
    attempts = {"n": 0}

    def _flaky_429() -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                "https://example.org",
                429,
                "Too Many Requests",
                hdrs={"Retry-After": "7"},  # type: ignore[arg-type]
                fp=None,
            )
        return "ok"

    assert retry_with_backoff(_flaky_429, max_retries=2, base_delay=1.0, jitter=False) == "ok"
    assert attempts["n"] == 2
    assert sleeps == [7.0]


def test_subdaily_zarr_coverage_and_internal_gap_detection(tmp_path: Path) -> None:
    """Verify exact sub-daily UTC-naive Zarr coverage and head/internal/tail gap detection (MW-26, MW-55)."""
    # 1. Hourly store with an internal gap: 06:00..09:00 and 13:00..16:00 (missing 10:00..12:00)
    t_part1 = pd.date_range("2023-01-01 06:00:00", periods=4, freq="1h")
    t_part2 = pd.date_range("2023-01-01 13:00:00", periods=4, freq="1h")
    times = t_part1.append(t_part2)
    ds_hourly = xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.ones((len(times), 2, 2), dtype=np.float32))},
        coords={"time": times, "lat": [-1.0, 1.0], "lon": [36.0, 38.0]},
    )
    hourly_store = tmp_path / "hourly_gapped.zarr"
    atomic_write_zarr(ds_hourly, hourly_store)

    cov = inspect_zarr_coverage(hourly_store)
    assert cov is not None
    assert isinstance(cov, ZarrCoverage)

    # Backward-compatible 4-tuple unpacking preserves sub-daily precision (no floor("D"))
    ex_min, ex_max, ex_vars, ex_bbox = cov
    assert ex_min == pd.Timestamp("2023-01-01 06:00:00")
    assert ex_max == pd.Timestamp("2023-01-01 16:00:00")
    assert ex_vars == {"t2m"}
    assert ex_bbox == (-1.0, 36.0, 1.0, 38.0)
    assert cov.freq == pd.Timedelta(hours=1)
    assert cov.internal_gaps == [(pd.Timestamp("2023-01-01 10:00:00"), pd.Timestamp("2023-01-01 12:00:00"))]

    # Request spanning head + internal gap + tail -> returns all 3 intervals with needs_rebuild=True
    deltas, needs_rebuild = compute_missing_zarr_windows(
        "2023-01-01 00:00:00",
        "2023-01-01 23:00:00",
        cov,
    )
    assert needs_rebuild is True
    assert deltas == [
        (pd.Timestamp("2023-01-01 00:00:00"), pd.Timestamp("2023-01-01 05:00:00")),
        (pd.Timestamp("2023-01-01 10:00:00"), pd.Timestamp("2023-01-01 12:00:00")),
        (pd.Timestamp("2023-01-01 17:00:00"), pd.Timestamp("2023-01-01 23:00:00")),
    ]

    # Request strictly inside the contiguous first block (06:00..09:00) -> no gaps, no rebuild
    deltas_sub, rebuild_sub = compute_missing_zarr_windows("2023-01-01 06:00:00", "2023-01-01 09:00:00", cov)
    assert deltas_sub == []
    assert rebuild_sub is False

    # 2. Contiguous 30-min (IMERG-like) store interrupted mid-day at 12:00 -> append-safe tail starting 12:30
    t_half = pd.date_range("2023-01-01 00:00:00", "2023-01-01 12:00:00", freq="30min")
    ds_imerg = xr.Dataset(
        {"precipitation": (("time", "lat", "lon"), np.zeros((len(t_half), 2, 2), dtype=np.float32))},
        coords={"time": t_half, "lat": [0.0, 0.1], "lon": [36.0, 36.1]},
    )
    imerg_store = tmp_path / "imerg_halfday.zarr"
    atomic_write_zarr(ds_imerg, imerg_store)
    cov_imerg = inspect_zarr_coverage(imerg_store)
    assert cov_imerg is not None
    assert cov_imerg.freq == pd.Timedelta(minutes=30)
    assert cov_imerg.internal_gaps == []

    # tz-aware +03:00 input converts to UTC before comparison (03:00+03:00 == 00:00Z, 2023-01-02T02:30+03:00 == 23:30Z)
    deltas_tail, rebuild_tail = compute_missing_zarr_windows(
        "2023-01-01T03:00:00+03:00",
        "2023-01-02T02:30:00+03:00",
        cov_imerg,
    )
    assert rebuild_tail is False
    assert deltas_tail == [(pd.Timestamp("2023-01-01 12:30:00"), pd.Timestamp("2023-01-01 23:30:00"))]

    # 3. Zarr v2 store fallback opens cleanly
    v2_store = tmp_path / "legacy_v2.zarr"
    ds_imerg.to_zarr(v2_store, mode="w", zarr_format=2)
    cov_v2 = inspect_zarr_coverage(v2_store)
    assert cov_v2 is not None
    assert cov_v2.min_time == pd.Timestamp("2023-01-01 00:00:00")
    assert cov_v2.max_time == pd.Timestamp("2023-01-01 12:00:00")


def test_atomic_writers_preserve_existing_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify atomic_write_file, atomic_write_parquet, atomic_write_zarr, and unpack_if_zip (MW-37, MW-41, MW-55)."""
    import warnings
    import zipfile

    # 1. atomic_write_file preserves existing file on writer failure and stages inside target.parent
    file_target = tmp_path / "sample.txt"
    atomic_write_file("original content", file_target)
    assert file_target.read_text(encoding="utf-8") == "original content"

    staged_parents: List[Path] = []

    def _failing_writer(tmp_p: Path) -> None:
        staged_parents.append(tmp_p.parent)
        tmp_p.write_text("partial corrupt data", encoding="utf-8")
        raise RuntimeError("disk write failed")

    with pytest.raises(RuntimeError, match="disk write failed"):
        atomic_write_file(_failing_writer, file_target)

    assert staged_parents == [tmp_path]
    assert file_target.read_text(encoding="utf-8") == "original content"
    assert list(tmp_path.glob("*.tmp")) == []

    # 2. atomic_write_parquet preserves existing Parquet on failure
    pq_target = tmp_path / "obs.parquet"
    df_orig = pd.DataFrame({"station_id": ["S1"], "temp": [20.5]})
    atomic_write_parquet(df_orig, pq_target)
    pd.testing.assert_frame_equal(pd.read_parquet(pq_target), df_orig)

    def _fail_to_parquet(self: Any, path: Any, **kwargs: Any) -> None:
        Path(path).write_bytes(b"corrupt")
        raise OSError("parquet serialization error")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _fail_to_parquet)
    with pytest.raises(OSError, match="parquet serialization error"):
        atomic_write_parquet(pd.DataFrame({"station_id": ["S2"], "temp": [99.9]}), pq_target)
    monkeypatch.undo()

    pd.testing.assert_frame_equal(pd.read_parquet(pq_target), df_orig)
    assert list(tmp_path.glob("*.tmp")) == []

    # 3. atomic_write_zarr writes Zarr v3 with consolidated=False (no consolidated warning) and rolls back on failure
    zarr_target = tmp_path / "grid.zarr"
    ds_orig = xr.Dataset(
        {"t2m": (("time", "lat"), np.full((2, 2), 15.0, dtype=np.float32))},
        coords={"time": pd.date_range("2023-01-01", periods=2, freq="1h"), "lat": [0.0, 1.0]},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        atomic_write_zarr(ds_orig, zarr_target)
    consolidated_warns = [w for w in caught if "Consolidated" in str(w.message) or "consolidated" in str(w.message)]
    assert consolidated_warns == []

    # Failure during second os.replace rolls back backup -> original store intact
    real_replace = os.replace
    replace_calls = {"n": 0}

    def _fail_second_replace(src: Any, dst: Any) -> None:
        replace_calls["n"] += 1
        if replace_calls["n"] == 2:
            raise OSError("simulated swap failure")
        real_replace(src, dst)

    ds_new = xr.Dataset(
        {"t2m": (("time", "lat"), np.full((2, 2), 99.0, dtype=np.float32))},
        coords={"time": pd.date_range("2023-01-01", periods=2, freq="1h"), "lat": [0.0, 1.0]},
    )
    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(OSError, match="simulated swap failure"):
        atomic_write_zarr(ds_new, zarr_target)
    monkeypatch.undo()

    with xr.open_zarr(str(zarr_target), consolidated=False) as reopened:
        assert float(reopened["t2m"].isel(time=0, lat=0).values) == pytest.approx(15.0)
    assert list(tmp_path.glob("*.tmp.zarr")) == []
    assert list(tmp_path.glob("*.bak.zarr")) == []

    # 4. unpack_if_zip: non-zip passthrough, valid zip unpack, and path traversal rejection
    plain_file = tmp_path / "plain.nc"
    plain_file.write_bytes(b"NOT_A_ZIP")
    assert unpack_if_zip(plain_file) == [plain_file]

    good_zip = tmp_path / "archive.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("nested/data.nc", b"NETCDF_BYTES")
        zf.writestr("meta.txt", b"META")

    extract_dir = tmp_path / "unpacked"
    extracted = unpack_if_zip(good_zip, dest_dir=extract_dir)
    assert len(extracted) == 2
    assert (extract_dir / "nested" / "data.nc").read_bytes() == b"NETCDF_BYTES"
    assert (extract_dir / "meta.txt").read_bytes() == b"META"

    bad_zip = tmp_path / "zip_slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"PWNED")

    safe_dest = tmp_path / "safe_dest"
    with pytest.raises(ValueError, match="Unsafe path traversal"):
        unpack_if_zip(bad_zip, dest_dir=safe_dest)
    assert not (tmp_path / "escape.txt").exists()


def test_http_client_utc_retry_after_and_locked_prune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify http_get_bytes, UTC HTTP-date Retry-After parsing, locked prune_expired, pyarrow guard, and OS memory (MW-53)."""
    import time as time_mod
    from datetime import datetime, timezone
    from email.utils import format_datetime
    import requests

    # 1. Honest User-Agent & retry on 429/503 with preserved body details + fail fast on 404/SSLError
    sleeps: List[float] = []
    monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.sleep", sleeps.append)

    ua = get_default_user_agent()
    assert ua.startswith("MasharikiWeather/")
    assert "Mozilla" not in ua and "Chrome" not in ua

    seen_headers: List[Dict[str, str]] = []
    responses = [
        SimpleNamespace(status_code=429, reason="Too Many Requests", headers={"Retry-After": "3"}, text="rate limited", content=b"rate limited"),
        SimpleNamespace(status_code=503, reason="Service Unavailable", headers={}, text="upstream down", content=b"upstream down"),
        SimpleNamespace(status_code=200, reason="OK", headers={}, text="ok", content=b"PAYLOAD_OK"),
    ]

    class _FakeSession:
        def __init__(self, seq: List[Any]) -> None:
            self._seq = list(seq)
            self.calls = 0

        def get(self, url: str, *, params: Any = None, headers: Any = None, timeout: Any = None, verify: Any = True) -> Any:
            self.calls += 1
            seen_headers.append(dict(headers or {}))
            nxt = self._seq.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    sess = _FakeSession(responses)
    data = http_get_bytes("https://api.example.org/data", params={"k": "v"}, session=sess, max_retries=3)
    assert data == b"PAYLOAD_OK"
    assert sess.calls == 3
    assert seen_headers[0]["User-Agent"] == ua
    assert sleeps[0] == pytest.approx(3.0)

    # Non-429 4xx fails fast on attempt 1 and preserves error body details
    sleeps.clear()
    sess_404 = _FakeSession([
        SimpleNamespace(status_code=404, reason="Not Found", headers={}, text="station TA99999 does not exist", content=b"station TA99999 does not exist"),
    ])
    with pytest.raises(requests.HTTPError, match="station TA99999 does not exist"):
        http_get_bytes("https://api.example.org/missing", session=sess_404, max_retries=3)
    assert sess_404.calls == 1
    assert sleeps == []

    # SSLError fails fast on attempt 1
    sess_ssl = _FakeSession([requests.exceptions.SSLError("TLS handshake failed")])
    with pytest.raises(requests.exceptions.SSLError):
        http_get_bytes("https://api.example.org/tls", session=sess_ssl, max_retries=3)
    assert sess_ssl.calls == 1
    assert sleeps == []

    # 2. _extract_retry_after_seconds parses naive HTTP-date explicitly as UTC (regardless of local TZ)
    fixed_now = 1_700_000_000.0
    monkeypatch.setattr("masharikiweather.extract.apis.resilience.time.time", lambda: fixed_now)
    future_utc = datetime.fromtimestamp(fixed_now + 45.0, tz=timezone.utc)
    # Naive HTTP-date format without timezone suffix (RFC 850/asctime style -> parsedate_to_datetime yields naive dt)
    naive_http_date = future_utc.strftime("%a %b %d %H:%M:%S %Y")
    exc_direct_headers = SimpleNamespace(headers={"retry-after": naive_http_date})
    parsed_naive = _extract_retry_after_seconds(exc_direct_headers)  # type: ignore[arg-type]
    assert parsed_naive == pytest.approx(45.0, abs=1.0)

    rfc_gmt_date = format_datetime(future_utc, usegmt=True)
    exc_resp_headers = SimpleNamespace(response=SimpleNamespace(headers={"Retry-After": rfc_gmt_date}))
    parsed_gmt = _extract_retry_after_seconds(exc_resp_headers)  # type: ignore[arg-type]
    assert parsed_gmt == pytest.approx(45.0, abs=1.0)
    monkeypatch.undo()

    # 3. Locked concurrent prune_expired removes expired caches safely across threads
    expired_dirs: List[Path] = []
    for idx in range(6):
        c_old = ExtractionCache(tmp_path, source="tahmo", request_params={"batch": idx}, cache_ttl_days=None)
        m = json.loads(c_old.manifest_path.read_text(encoding="utf-8"))
        m["updated_at"] = time_mod.time() - (15.0 * 86400.0)
        c_old.manifest_path.write_text(json.dumps(m), encoding="utf-8")
        expired_dirs.append(c_old.cache_dir)

    c_fresh = ExtractionCache(tmp_path, source="tahmo", request_params={"batch": "fresh"}, cache_ttl_days=None)

    def _run_prune(_: int) -> int:
        return c_fresh.prune_expired(max_age_days=7.0)

    with ThreadPoolExecutor(max_workers=6) as pool:
        counts = list(pool.map(_run_prune, range(6)))

    assert sum(counts) == 6
    assert all(not d.exists() for d in expired_dirs)
    assert c_fresh.cache_dir.exists()

    # 4. Guarded pyarrow import in stream_merge_parquet
    real_import = builtins.__import__

    def _block_pyarrow(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("Simulated missing pyarrow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pyarrow)
    with pytest.raises(ImportError, match="pyarrow is required"):
        stream_merge_parquet([], tmp_path / "out.parquet")
    monkeypatch.undo()

    # 5. get_available_memory_mb handles simulated macOS without /proc/meminfo or psutil
    real_is_file = Path.is_file

    def _no_proc_meminfo(self: Path) -> bool:
        if str(self) == "/proc/meminfo":
            return False
        return real_is_file(self)

    def _block_psutil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "psutil":
            raise ImportError("Simulated missing psutil")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", _no_proc_meminfo)
    monkeypatch.setattr(builtins, "__import__", _block_psutil)
    monkeypatch.setattr("masharikiweather.extract.apis.resilience.sys.platform", "darwin")
    monkeypatch.setattr(
        "masharikiweather.extract.apis.resilience.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=(
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                "Pages free:                               10000.\n"
                "Pages inactive:                           20000.\n"
                "Pages speculative:                         2000.\n"
            ),
        ),
    )
    mac_mem = get_available_memory_mb()
    assert mac_mem == pytest.approx((32000 * 16384) / (1024.0 * 1024.0))


def test_deterministic_filename_hashing_and_per_station_resume(tmp_path: Path) -> None:
    """Verify deterministic parameter hashing (MW-30) and per-station resume isolation."""
    bbox_ke = SpatialBoundingBox(lat_min=-4.7, lat_max=5.5, lon_min=33.8, lon_max=41.9)
    bbox_ea = SpatialBoundingBox(lat_min=-18.0, lat_max=19.0, lon_min=17.0, lon_max=52.0)

    params_a = {
        "bbox": bbox_ke,
        "stations": ["TA00001", "TA00002"],
        "variables": ["2m_temperature", "total_precipitation"],
        "levels": [850, 700],
        "format": "netcdf4",
        "dataset": "controlled",
    }
    params_a_reordered = {
        "dataset": "controlled",
        "format": "netcdf4",
        "levels": [850, 700],
        "variables": ["2m_temperature", "total_precipitation"],
        "stations": ["TA00001", "TA00002"],
        "bbox": bbox_ke,
    }
    assert compute_parameter_hash(params_a) == compute_parameter_hash(params_a_reordered)
    assert len(compute_parameter_hash(params_a, length=12)) == 12

    # Every scientific/provenance change produces a distinct filename hash
    variants = [
        dict(params_a, bbox=bbox_ea),
        dict(params_a, stations=["TA00001"]),
        dict(params_a, variables=["2m_temperature"]),
        dict(params_a, levels=[500]),
        dict(params_a, format="grib"),
        dict(params_a, dataset="raw"),
    ]
    hashes = {compute_parameter_hash(params_a)} | {compute_parameter_hash(v) for v in variants}
    assert len(hashes) == len(variants) + 1

    # Per-station resume: completed station resumes cleanly while failed station retries;
    # changing bbox or station list isolates the run under a new hash without cross-poisoning.
    run_params = {
        "start_date": "2023-01-01",
        "end_date": "2023-01-10",
        "bbox": bbox_ke,
        "stations": ["TA00001", "TA00002"],
        "dataset": "controlled",
    }
    c1 = ExtractionCache(tmp_path, source="tahmo", request_params=run_params)
    c1.save_parquet("TA00001", pd.DataFrame({"te": [22.0]}))
    c1.mark_failed("TA00002", RuntimeError("InfluxDB timeout"))

    c_resume = ExtractionCache(tmp_path, source="tahmo", request_params=run_params, resume=True)
    assert c_resume.is_done("TA00001") is True
    assert c_resume.is_done("TA00002") is False

    c_diff_dataset = ExtractionCache(tmp_path, source="tahmo", request_params=dict(run_params, dataset="raw"))
    assert c_diff_dataset.request_hash != c1.request_hash
    assert c_diff_dataset.is_done("TA00001") is False


def test_http_session_timeout_and_earthaccess_timeout_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MW-19 shared HTTP timeout helpers inject timeouts and restore cleanly."""
    import sys
    import threading
    import types
    import requests
    from masharikiweather.extract.apis.resilience import (
        DEFAULT_EARTHACCESS_TIMEOUT,
        DEFAULT_HTTP_TIMEOUT,
        configure_http_session_timeout,
        earthaccess_timeout_scope,
    )

    assert DEFAULT_HTTP_TIMEOUT > 0
    assert DEFAULT_EARTHACCESS_TIMEOUT > 0

    # 1. configure_http_session_timeout injects default timeout and preserves explicit overrides
    captured: List[Dict[str, Any]] = []

    class _FakeSession:
        def request(self, method: str, url: str, **kwargs: Any) -> str:
            captured.append({"method": method, "url": url, "timeout": kwargs.get("timeout")})
            return "ok"

    sess = configure_http_session_timeout(_FakeSession(), timeout=45.0)
    assert sess.request("GET", "https://example.invalid/a") == "ok"
    assert sess.request("GET", "https://example.invalid/b", timeout=12.0) == "ok"
    assert captured[0]["timeout"] == 45.0
    assert captured[1]["timeout"] == 12.0

    with pytest.raises(ValueError, match="timeout"):
        configure_http_session_timeout(_FakeSession(), timeout=0.0)
    for bad_timeout in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        with pytest.raises(ValueError, match="timeout"):
            configure_http_session_timeout(_FakeSession(), timeout=bad_timeout)  # type: ignore[arg-type]

    # 2. earthaccess_timeout_scope enforces timeouts on real requests.Session subclasses,
    #    deduplicates aliased sessions, avoids __dict__ pollution, and restores cleanly.
    sess_captured: List[Tuple[str, Optional[float]]] = []

    def _mock_base_request(self_s: Any, method: str, url: str, **kwargs: Any) -> str:
        sess_captured.append((threading.current_thread().name, kwargs.get("timeout")))
        return "req_ok"

    monkeypatch.setattr(requests.Session, "request", _mock_base_request)

    class _RealEarthaccessSession(requests.Session):
        pass

    real_ea_sess = _RealEarthaccessSession()

    ea_captured: List[Optional[float]] = []

    class _BoundEASession:
        def request(self, method: str, url: str, **kwargs: Any) -> str:
            ea_captured.append(kwargs.get("timeout"))
            return "ea_ok"

    fake_duck_sess = _BoundEASession()
    fake_ea_mod = types.ModuleType("earthaccess")
    # Alias real_ea_sess across both __auth__ and __store__ to verify deduplication
    fake_ea_mod.__auth__ = types.SimpleNamespace(  # type: ignore[attr-defined]
        _session=real_ea_sess,
        session=fake_duck_sess,
    )
    fake_ea_mod.__store__ = types.SimpleNamespace(  # type: ignore[attr-defined]
        _session=real_ea_sess,
        _requests_session=fake_duck_sess,
    )
    monkeypatch.setitem(sys.modules, "earthaccess", fake_ea_mod)

    with earthaccess_timeout_scope(timeout=75.0):
        assert real_ea_sess.request("GET", "https://earthdata.invalid/real") == "req_ok"
        assert fake_duck_sess.request("GET", "https://earthdata.invalid/duck") == "ea_ok"
        assert requests.Session().request("GET", "https://earthdata.invalid/s") == "req_ok"

    assert [t for _, t in sess_captured] == [75.0, 75.0]
    assert ea_captured == [75.0]

    # Zero attribute pollution and clean restoration after exiting scope
    assert "request" not in real_ea_sess.__dict__
    assert "request" not in fake_duck_sess.__dict__
    assert requests.Session.request is _mock_base_request
    assert real_ea_sess.request("GET", "https://earthdata.invalid/after_real") == "req_ok"
    assert fake_duck_sess.request("GET", "https://earthdata.invalid/after_duck") == "ea_ok"
    assert sess_captured[-1][1] is None
    assert ea_captured[-1] is None

    # 3. Concurrent threads exiting out of LIFO order remain isolated and restore cleanly
    sess_captured.clear()
    t1_entered = threading.Event()
    t2_entered = threading.Event()
    t1_exited = threading.Event()
    thread_results: Dict[str, Optional[float]] = {}

    def _worker_1() -> None:
        with earthaccess_timeout_scope(timeout=10.0):
            t1_entered.set()
            assert t2_entered.wait(timeout=5.0)
            real_ea_sess.request("GET", "https://earthdata.invalid/t1")
        t1_exited.set()

    def _worker_2() -> None:
        assert t1_entered.wait(timeout=5.0)
        with earthaccess_timeout_scope(timeout=20.0):
            t2_entered.set()
            # Wait until worker 1 has exited BEFORE worker 2 issues its request (non-LIFO exit)
            assert t1_exited.wait(timeout=5.0)
            real_ea_sess.request("GET", "https://earthdata.invalid/t2")

    th1 = threading.Thread(target=_worker_1, name="T1")
    th2 = threading.Thread(target=_worker_2, name="T2")
    th1.start()
    th2.start()
    th1.join(timeout=10.0)
    th2.join(timeout=10.0)
    assert not th1.is_alive() and not th2.is_alive()

    for name, observed_timeout in sess_captured:
        thread_results[name] = observed_timeout
    assert thread_results["T1"] == 10.0
    assert thread_results["T2"] == 20.0
    assert requests.Session.request is _mock_base_request
    assert "request" not in real_ea_sess.__dict__

    real_ea_sess.request("GET", "https://earthdata.invalid/main_after")
    assert sess_captured[-1][1] is None

    for bad_timeout in (0.0, -5.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="timeout"):
            with earthaccess_timeout_scope(timeout=bad_timeout):
                pass





