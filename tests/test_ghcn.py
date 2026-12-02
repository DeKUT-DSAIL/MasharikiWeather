"""
Unit tests for GHCN-Daily, GHCN-Hourly, and GHCNExtractor remediation.

Covers API trimming, SourceRegistry registration, bounding-box and explicit-station
intersection, inventory coercion and vectorization, QC ordering before derived
variables, GHCNh quality-code filtering, PyArrow predicate pushdown and batching,
HTTP error propagation vs empty-cache poisoning, canonical MultiIndex wide output,
hashed atomic Parquet writes, cache isolation, and Phase 2 catalog roundtrip.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests

import masharikiweather.extract.apis.ghcnd as ghcnd_mod
from masharikiweather.extract.apis.base import (
    KENYA_BBOX,
    BaseStationExtractor,
    SpatialBoundingBox,
)
from masharikiweather.extract.apis.ghcnd import (
    DEFAULT_GHCN_PARAMETERS,
    GHCNDaily,
    GHCNDailyLexicon,
    GHCNExtractor,
    GHCNHourly,
    GHCNHourlyLexicon,
    _canonicalize_ghcn_variable,
    _get_ghcn_aggregation_method,
    clean_daily_dataframe,
    resolve_daily_variable,
    resolve_hourly_variable,
    to_wide,
)
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.resilience import ExtractionCache, ExtractionEstimate


# ==============================================================================
# Helpers
# ==============================================================================


def _make_daily_metadata(stations: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(stations)


def _make_hourly_metadata(stations: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(stations)


# ==============================================================================
# MW-59 & MW-60: API Trimming & Plugin Registration
# ==============================================================================


def test_ghcn_trimmed_dead_api_and_registry_contract() -> None:
    """Verify dead module wrappers and unused obstore import are removed and plugin registered."""
    removed_symbols = (
        "GHCN",
        "query_ghcn_daily",
        "query_ghcn_hourly",
        "ghcn_daily",
        "ghcn_hourly",
        "check_ghcn_availability",
        "check_station_coverage",
        "check_variable_activeness",
        "get_stations_variable_activeness",
        "get_variable_lifecycle",
        "get_station_series",
        "get_stations",
        "get_african_stations",
        "haversine_distance",
        "align_to_reference_grid",
        "find_nearest_stations",
        "find_nearest_grid_point",
        "obs",
        "HAS_OBSTORE",
    )
    for sym in removed_symbols:
        assert not hasattr(ghcnd_mod, sym), f"Removed symbol {sym!r} still exists on ghcnd module"

    assert not hasattr(GHCNDaily, "fetch")
    assert not hasattr(GHCNDaily, "fetch_sync")
    assert not hasattr(GHCNHourly, "fetch")
    assert not hasattr(GHCNHourly, "fetch_sync")
    assert hasattr(GHCNDaily, "_fetch")
    assert hasattr(GHCNHourly, "_fetch")

    assert issubclass(GHCNExtractor, BaseStationExtractor)
    assert GHCNExtractor.modality == "station"
    assert SourceRegistry.get("ghcn").name == "ghcn"
    assert SourceRegistry.get("ghcnd").name == "ghcn"
    assert SourceRegistry.resolve_extractor_class("ghcn") is GHCNExtractor
    assert SourceRegistry.resolve_extractor_class("ghcnd") is GHCNExtractor
    assert getattr(GHCNExtractor, "source_spec").name == "ghcn"


# ==============================================================================
# MW-06: Stations and Bounds Intersection
# ==============================================================================


def test_ghcn_stations_and_bounds_intersection(tmp_path: Path, monkeypatch: Any) -> None:
    """Intersect explicit stations with bbox when both given; never expand/drop when bbox=None."""
    daily_meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
        {"ID": "KE000063612", "LAT": 3.12, "LON": 35.62, "ELEV": 515.0, "NAME": "LODWAR"},
        {"ID": "USW00094728", "LAT": 40.78, "LON": -73.97, "ELEV": 40.0, "NAME": "NY_CENTRAL_PARK"},
    ])
    hourly_meta = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "NAIROBI", "ICAO": "HKJK"},
        {"ID": "KEI0000HKNW", "LAT": -1.33, "LON": 36.82, "ELEV": 1680.0, "NAME": "WILSON", "ICAO": "HKNW"},
        {"ID": "USW00094728", "LAT": 40.78, "LON": -73.97, "ELEV": 40.0, "NAME": "NY", "ICAO": "KNYC"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": daily_meta))
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": hourly_meta))

    # 1. GHCNDaily: explicit stations + Kenya bbox -> intersection only (drops USW, does not add LODWAR)
    daily_inter = GHCNDaily(
        stations=["KE000063740", "USW00094728"],
        bounds=KENYA_BBOX,
        cache_dir=str(tmp_path / "d1"),
    )
    assert daily_inter.stations == ["KE000063740"]

    # 2. GHCNHourly: explicit ICAO + out-of-bounds station + Kenya bbox -> intersection only
    hourly_inter = GHCNHourly(
        stations=["HKJK", "USW00094728"],
        bounds=KENYA_BBOX,
        cache_dir=str(tmp_path / "h1"),
    )
    assert hourly_inter.stations == ["KEI0000HKJK"]

    # 3. GHCNExtractor: explicit non-African station with bbox=None must NOT be dropped by AFRICA_BBOX
    captured_stations: List[List[str]] = []

    async def _fake_daily_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        captured_stations.append(list(self.stations))
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01")],
            "lat": [40.78],
            "lon": [-73.97],
            "elev": [40.0],
            "station": ["USW00094728"],
            "observation": [5.0],
            "variable": ["t2m_max"],
            "lat_lon": ["40.78_-73.97"],
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _fake_daily_fetch)

    ext = GHCNExtractor(output_dir=tmp_path / "ext_no_bbox", region="africa")
    df_out = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-01",
        stations=["USW00094728"],
        bbox=None,
        variables=["t2m_max"],
        save_parquet=False,
        show_progress=False,
    )
    assert captured_stations == [["USW00094728"]]
    assert ("USW00094728", "2m_temperature_max") in df_out.columns

    # 4. GHCNExtractor: explicit USW00094728 + KENYA_BBOX -> empty intersection
    captured_stations.clear()
    df_empty = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-01",
        stations=["USW00094728"],
        bbox=KENYA_BBOX,
        variables=["t2m_max"],
        save_parquet=False,
        show_progress=False,
    )
    assert captured_stations == []
    assert df_empty.empty


# ==============================================================================
# MW-22 & MW-51: Coverage Summary, Coercion, Vectorization, Warnings, Cache Cleanup
# ==============================================================================


def test_ghcn_get_coverage_summary_returns_dataframe(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify GHCNDaily.get_coverage_summary returns a populated DataFrame (MW-22)."""
    cache_dir = tmp_path / "ghcn_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"}
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    pq_df = pd.DataFrame({
        "ID": ["KE000063740", "KE000063740"],
        "DATE": ["20240101", "20240102"],
        "DATA_VALUE": [100, 200],
        "Q_FLAG": ["", ""],
    })
    pq_df.to_parquet(cache_dir / "d_KE000063740_PRCP.parquet", index=False)

    daily = GHCNDaily(stations=["KE000063740"], cache_dir=str(cache_dir))
    monkeypatch.setattr(
        GHCNDaily,
        "get_station_inventory",
        classmethod(lambda cls, cache_dir="": pd.DataFrame(columns=["ID", "data_start_year", "data_end_year"])),
    )
    cov = daily.get_coverage_summary(variables=["tp", "t2m_max"], start_date="2024-01-01", end_date="2024-01-02")

    assert isinstance(cov, pd.DataFrame)
    assert len(cov) == 2
    tp_row = cov[cov["variable"] == "tp"].iloc[0]
    assert tp_row["total_records"] == 2
    assert tp_row["records_in_window"] == 2
    tmax_row = cov[cov["variable"] == "t2m_max"].iloc[0]
    assert tmax_row["total_records"] == 0


def test_ghcn_inventory_coercion_vectorization_and_cache_cleanup(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify inventory coercion, DTR late-start check, hourly filter/warning, and cache cleanup (MW-51)."""
    cache_dir = tmp_path / "inv_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Malformed inventory rows in ghcnd-inventory.txt must coerce safely without raising
    inv_txt = cache_dir / "ghcnd-inventory.txt"
    inv_txt.write_text(
        "KE000063740  -1.3170   36.9170 TMAX 2020 2024\n"
        "KE000063740  -1.3170   36.9170 TMIN 2021 2024\n"
        "BADSTATION1     bad       bad  PRCP XXXX YYYY\n"
        "KE000063612   3.1170   35.6170 PRCP 1990 2025\n",
        encoding="utf-8",
    )

    st_inv = GHCNDaily.get_station_inventory(cache_dir=str(cache_dir))
    assert set(st_inv["ID"]) == {"KE000063740", "KE000063612"}
    assert st_inv.loc[st_inv["ID"] == "KE000063740", "data_start_year"].iloc[0] == 2020

    var_inv = GHCNDaily.get_variable_inventory(cache_dir=str(cache_dir))
    assert set(var_inv["ID"]) == {"KE000063740", "KE000063612"}

    # 2. Vectorized activeness & DTR first_yr > dt_end_yr check
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))
    monkeypatch.setattr(
        GHCNDaily,
        "get_country_metadata",
        classmethod(lambda cls, cache_dir="": pd.DataFrame([{"country_code": "KE", "country_name": "Kenya"}])),
    )

    stations_df = GHCNDaily.get_stations(region="kenya", cache_dir=str(cache_dir))
    assert stations_df["tmax_window"].iloc[0] == "2020 - 2024"
    assert stations_df["rain_status"].iloc[0] == "Not Recorded"

    daily = GHCNDaily(stations=["KE000063740"], cache_dir=str(cache_dir))
    act_df = daily.validate_variable_activeness(
        variables=["dtr"],
        start_date="2010-01-01",
        end_date="2015-12-31",
    )
    assert act_df["is_reporting_in_window"].iloc[0] is np.bool_(False)
    assert "Late Start" in act_df["query_status"].iloc[0]

    # 3. Surface inventory errors in get_stations via warning
    monkeypatch.setattr(
        GHCNDaily,
        "get_station_inventory",
        classmethod(lambda cls, cache_dir="": (_ for _ in ()).throw(RuntimeError("inventory offline"))),
    )
    with pytest.warns(RuntimeWarning, match="Failed to enrich GHCN-Daily stations"):
        GHCNDaily.get_stations(region="kenya", cache_dir=str(cache_dir), include_inventory=True)

    # 4. GHCNHourly.get_stations warns when metadata lacks lifecycle columns, filters when present
    hourly_no_yr = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "HKJK"},
    ])
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": hourly_no_yr))
    with pytest.warns(UserWarning, match="lacks lifecycle end-year columns"):
        GHCNHourly.get_stations(region="kenya", cache_dir=str(cache_dir), active_only=True)

    hourly_with_yr = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "HKJK", "END_YEAR": 2024},
        {"ID": "KEI0000OLD1", "LAT": -1.30, "LON": 36.90, "ELEV": 1600.0, "NAME": "OLD1", "END_YEAR": 1998},
    ])
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": hourly_with_yr))
    filtered_h = GHCNHourly.get_stations(region="kenya", cache_dir=str(cache_dir), min_year=2020)
    assert filtered_h["ID"].tolist() == ["KEI0000HKJK"]

    # 5. keep_cache=False deletes output_dir/cache as well as .extract_cache
    out_dir = tmp_path / "cleanup_run"

    async def _ok_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir, "temp_marker.txt").write_text("x", encoding="utf-8")
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01")],
            "lat": [-1.32],
            "lon": [36.92],
            "elev": [1624.0],
            "station": ["KE000063740"],
            "observation": [25.0],
            "variable": ["t2m_max"],
            "lat_lon": ["-1.32_36.92"],
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _ok_fetch)
    ext = GHCNExtractor(output_dir=out_dir)
    out_pq = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-01",
        stations=["KE000063740"],
        variables=["t2m_max"],
        save_parquet=True,
        keep_cache=False,
        show_progress=False,
    )
    assert isinstance(out_pq, Path) and out_pq.is_file()
    assert not (out_dir / "cache").exists()


# ==============================================================================
# MW-35, MW-33, MW-32: QC Before Derived Vars, Row-wise t2m Backfill, Quality Codes
# ==============================================================================


def test_ghcn_qc_runs_before_derived_vars_and_rowwise_t2m_backfill(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify QC runs before t2m/dtr derivation, t2m backfills row-wise, and multiday regexes work."""
    # 1. Multiday QC regex checks (MW-35)
    qc_df = pd.DataFrame({
        "variable": ["multiday_rain", "multiday_rain", "multiday_days", "multiday_days"],
        "observation": [200.0, 2000.0, 5.0, 500.0],
    })
    cleaned = clean_daily_dataframe(qc_df, apply_qc=True)
    assert cleaned["observation"].tolist() == [200.0, 5.0]

    # 2. DEFAULT_GHCN_PARAMETERS aligned with GHCNDailyLexicon & SourceSpec (MW-32)
    assert "t2m_mean" in GHCNDailyLexicon
    assert resolve_daily_variable("t2m_mean")[0] == "TAVG"
    param_ids = {p["parameter_id"] for p in DEFAULT_GHCN_PARAMETERS}
    assert {"2m_temperature", "2m_temperature_max", "2m_temperature_min", "total_precipitation"}.issubset(param_ids)

    # 3. QC before derived t2m/dtr + row-wise t2m backfill
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"}
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    # Day 1: TAVG present (22.0 C); Day 2: TAVG absent, TMAX=30.0 C, TMIN=18.0 C -> backfill 24.0 C;
    # Day 3: TAVG absent, TMAX=999.9 C (spike=9999 tenths) and TMIN=-999.9 C (spike=-9999 tenths) -> MUST be rejected!
    raw_by_elem = {
        "TAVG": pd.DataFrame({
            "ID": ["KE000063740"],
            "DATE": ["20240101"],
            "DATA_VALUE": [220.0],
            "Q_FLAG": [""],
        }),
        "TMAX": pd.DataFrame({
            "ID": ["KE000063740", "KE000063740", "KE000063740"],
            "DATE": ["20240101", "20240102", "20240103"],
            "DATA_VALUE": [280.0, 300.0, 9999.0],
            "Q_FLAG": ["", "", ""],
        }),
        "TMIN": pd.DataFrame({
            "ID": ["KE000063740", "KE000063740", "KE000063740"],
            "DATE": ["20240101", "20240102", "20240103"],
            "DATA_VALUE": [160.0, 180.0, -9999.0],
            "Q_FLAG": ["", "", ""],
        }),
    }

    async def _fake_st_elem(self: GHCNDaily, station: str, element: str) -> pd.DataFrame:
        return raw_by_elem.get(element, pd.DataFrame())

    monkeypatch.setattr(GHCNDaily, "_fetch_station_element", _fake_st_elem)

    daily = GHCNDaily(stations=["KE000063740"], cache_dir=str(tmp_path / "d_qc"))
    res = daily._run_async(
        daily._fetch(
            variables=["t2m", "dtr"],
            start_date="2024-01-01",
            end_date="2024-01-03",
            format="long",
            apply_qc=True,
        )
    )
    t2m_rows = res[res["variable"] == "t2m"].sort_values("time")
    dtr_rows = res[res["variable"] == "dtr"].sort_values("time")

    assert t2m_rows["time"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-01-02"]
    assert t2m_rows["observation"].tolist() == pytest.approx([22.0, 24.0])
    # Day 3 spike pair (999.9 - (-999.9)) must NOT produce a derived t2m or dtr row
    assert dtr_rows["time"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-01-02"]
    assert dtr_rows["observation"].tolist() == pytest.approx([12.0, 12.0])


def test_ghcn_hourly_quality_code_filtering_and_utc_normalization(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify GHCNHourly._fetch filters *_Quality_Code before derived vars and emits tz-naive UTC (MW-33)."""
    hourly_meta = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "HKJK", "ICAO": "HKJK"}
    ])
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": hourly_meta))

    raw_hourly = pd.DataFrame({
        "STATION": ["KEI0000HKJK", "KEI0000HKJK", "KEI0000HKJK"],
        "DATE": ["2024-01-01T09:00:00+03:00", "2024-01-01T09:00:00+03:00", "2024-01-01T10:00:00Z"],
        "LATITUDE": ["-1.32", "-1.32", "-1.32"],
        "LONGITUDE": ["36.92", "36.92", "36.92"],
        "ELEVATION": ["1624.0", "1624.0", "1624.0"],
        "temperature": [24.0, 26.0, 25.0],
        "temperature_Quality_Code": ["1", "1", "3"],  # code 3 is erroneous
        "dew_point_temperature": [14.0, 14.0, 15.0],
        "dew_point_temperature_Quality_Code": ["1", "1", "1"],
        "precipitation": [2.0, 3.0, 1.0],
        "precipitation_Quality_Code": ["1", "1", "7"],  # code 7 is erroneous
    })

    async def _fake_st_year(self: GHCNHourly, station: str, year: int, access_method: str = "auto") -> pd.DataFrame:
        return raw_hourly.copy()

    monkeypatch.setattr(GHCNHourly, "_fetch_station_year", _fake_st_year)

    hourly = GHCNHourly(stations=["KEI0000HKJK"], cache_dir=str(tmp_path / "h_qc"))
    res = hourly._run_async(
        hourly._fetch(
            variables=["t2m", "rh", "tp"],
            start_date="2024-01-01T00:00:00",
            end_date="2024-01-01T23:59:59",
            format="long",
            apply_qc=True,
        )
    )
    assert res["time"].dt.tz is None
    # 09:00+03:00 converts to 06:00:00 UTC naive; duplicates sum for precip and mean for t2m
    t2m_06 = res[(res["variable"] == "t2m") & (res["time"] == pd.Timestamp("2024-01-01 06:00:00"))]
    tp_06 = res[(res["variable"] == "tp") & (res["time"] == pd.Timestamp("2024-01-01 06:00:00"))]
    assert len(t2m_06) == 1 and t2m_06["observation"].iloc[0] == pytest.approx(25.0)
    assert len(tp_06) == 1 and tp_06["observation"].iloc[0] == pytest.approx(5.0)
    # 10:00Z erroneous t2m (code 3) and tp (code 7) must be excluded (and RH at 10:00Z must not be computed from bad T)
    assert res[(res["variable"] == "t2m") & (res["time"] == pd.Timestamp("2024-01-01 10:00:00"))].empty
    assert res[(res["variable"] == "rh") & (res["time"] == pd.Timestamp("2024-01-01 10:00:00"))].empty
    assert res[(res["variable"] == "tp") & (res["time"] == pd.Timestamp("2024-01-01 10:00:00"))].empty


# ==============================================================================
# MW-21: PyArrow Predicate Pushdown & Post-Resolution Batching
# ==============================================================================


def test_ghcn_large_station_list_batches_and_filters_memory_safely(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify by_year PyArrow predicate pushdown and batching when stations=None (MW-21)."""
    # 1. PyArrow predicate pushdown on by_year Parquet bytes
    tbl = pa.table({
        "ID": ["KE000000001", "US000000001", "KE000000002", "BR000000001"],
        "DATE": ["20240101", "20240101", "20240101", "20240101"],
        "DATA_VALUE": [120, 50, 80, 10],
        "Q_FLAG": ["", "", "", ""],
    })
    buf = io.BytesIO()
    pq.write_table(tbl, buf)
    parquet_bytes = buf.getvalue()

    monkeypatch.setattr(
        ghcnd_mod,
        "_list_s3_prefix_keys",
        lambda bucket, prefix, rate_limiter=None: ["parquet/by_year/YEAR=2024/ELEMENT=PRCP/part-0.parquet"],
    )
    monkeypatch.setattr(
        ghcnd_mod,
        "http_get_bytes",
        lambda url, **kwargs: parquet_bytes,
    )

    daily = GHCNDaily(stations=["KE000000001"], cache_dir=str(tmp_path / "by_year_cache"))
    filtered = daily._run_async(daily._fetch_year_element(2024, "PRCP", stations=["KE000000001"]))
    assert filtered["ID"].tolist() == ["KE000000001"]
    assert filtered["DATA_VALUE"].tolist() == [120]

    # 2. GHCNExtractor.extract batches even when stations=None after resolving bbox stations
    many_stations = [
        {"ID": f"KE0000{i:05d}", "LAT": 0.0, "LON": 36.0, "ELEV": 1500.0, "NAME": f"ST_{i}"}
        for i in range(60)
    ]
    meta_df = _make_daily_metadata(many_stations)
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta_df))

    batch_calls: List[int] = []

    async def _fake_batch_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        batch_calls.append(len(self.stations))
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01")] * len(self.stations),
            "lat": [0.0] * len(self.stations),
            "lon": [36.0] * len(self.stations),
            "elev": [1500.0] * len(self.stations),
            "station": list(self.stations),
            "observation": [10.0] * len(self.stations),
            "variable": ["precipitation"] * len(self.stations),
            "lat_lon": ["0.0_36.0"] * len(self.stations),
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _fake_batch_fetch)

    ext = GHCNExtractor(output_dir=tmp_path / "batched_none")
    out_pq = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-01",
        bbox=KENYA_BBOX,
        stations=None,
        variables=["precipitation"],
        save_parquet=True,
        show_progress=False,
    )
    assert isinstance(out_pq, Path) and out_pq.is_file()
    assert len(batch_calls) >= 3  # 60 stations split into batches <= 25
    assert all(n <= 25 for n in batch_calls)
    merged = pd.read_parquet(out_pq)
    assert merged["station_id"].nunique() == 60


# ==============================================================================
# MW-20: HTTP 429/5xx Error Propagation vs Empty Cache Poisoning
# ==============================================================================


def test_ghcn_transient_errors_mark_failed_not_empty(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify HTTP 429/503 propagates into cache.mark_failed() rather than empty-cache poisoning (MW-20)."""
    resp_503 = requests.Response()
    resp_503.status_code = 503
    resp_503.reason = "Service Unavailable"
    err_503 = requests.HTTPError("HTTP 503 Service Unavailable", response=resp_503)

    monkeypatch.setattr(ghcnd_mod, "http_get_bytes", lambda *args, **kwargs: (_ for _ in ()).throw(err_503))

    out_dir = tmp_path / "err_run"
    ext = GHCNExtractor(output_dir=out_dir)

    with pytest.raises(requests.HTTPError, match="503"):
        ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-02",
            stations=["KE000063740"],
            variables=["precipitation"],
            save_parquet=True,
            resume=True,
            keep_cache=True,
            show_progress=False,
        )

    # Verify manifest recorded 'failed' and NOT 'empty'
    manifest_files = list((out_dir / ".extract_cache").rglob("manifest.json"))
    assert len(manifest_files) == 1
    manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
    assert manifest["partitions"]["ghcn_data"]["status"] == "failed"

    # Subsequent resumed call must NOT treat failed partition as done/empty; if network recovers, it succeeds
    async def _recovered_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01")],
            "lat": [-1.32],
            "lon": [36.92],
            "elev": [1624.0],
            "station": ["KE000063740"],
            "observation": [12.5],
            "variable": ["precipitation"],
            "lat_lon": ["-1.32_36.92"],
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _recovered_fetch)
    resumed_out = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740"],
        variables=["precipitation"],
        save_parquet=True,
        resume=True,
        keep_cache=True,
        show_progress=False,
    )
    assert isinstance(resumed_out, Path) and resumed_out.is_file()
    df_loaded = pd.read_parquet(resumed_out)
    assert df_loaded["total_precipitation"].iloc[0] == pytest.approx(12.5)


# ==============================================================================
# MW-12, MW-30, MW-41: Wide MultiIndex, Hashed Atomic Parquet, Dataset Roundtrip
# ==============================================================================


def test_ghcn_to_wide_multiindex_and_hashed_atomic_parquet(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify tz-naive UTC MultiIndex(['station_id', 'parameter']) in to_wide and hashed atomic filenames."""
    # 1. to_wide with 1 variable and duplicate precip timestamps sums instead of averaging
    df_1var = pd.DataFrame({
        "time": ["2024-01-01T00:00:00+03:00", "2024-01-01T00:00:00+03:00", "2024-01-02T00:00:00Z"],
        "station": ["KE000063740", "KE000063740", "KE000063612"],
        "variable": ["total_precipitation", "total_precipitation", "total_precipitation"],
        "observation": [4.0, 6.0, 2.5],
    })
    wide = to_wide(df_1var)
    assert wide.index.name == "time"
    assert isinstance(wide.index, pd.DatetimeIndex)
    assert wide.index.tz is None
    assert wide.index[0] == pd.Timestamp("2023-12-31 21:00:00")
    assert isinstance(wide.columns, pd.MultiIndex)
    assert wide.columns.names == ["station_id", "parameter"]
    assert wide[("KE000063740", "total_precipitation")].iloc[0] == pytest.approx(10.0)

    # Empty to_wide preserves schema
    empty_wide = to_wide(pd.DataFrame())
    assert empty_wide.index.name == "time"
    assert isinstance(empty_wide.columns, pd.MultiIndex)
    assert empty_wide.columns.names == ["station_id", "parameter"]

    # 2. Hashed filenames differentiate parameter sets & bboxes (MW-30)
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
        {"ID": "KE000063612", "LAT": 3.12, "LON": 35.62, "ELEV": 515.0, "NAME": "LODWAR"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    async def _fake_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01")] * len(self.stations),
            "lat": [-1.32] * len(self.stations),
            "lon": [36.92] * len(self.stations),
            "elev": [1624.0] * len(self.stations),
            "station": list(self.stations),
            "observation": [25.0] * len(self.stations),
            "variable": [kwargs["variables"][0]] * len(self.stations),
            "lat_lon": ["-1.32_36.92"] * len(self.stations),
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _fake_fetch)

    ext = GHCNExtractor(output_dir=tmp_path / "hashed")
    p1 = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740"],
        variables=["t2m_max"],
        save_parquet=True,
        show_progress=False,
    )
    p2 = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740", "KE000063612"],
        variables=["t2m_max"],
        save_parquet=True,
        show_progress=False,
    )
    assert p1 != p2
    assert p1.exists() and p2.exists()


def test_ghcn_extractor_writes_canonical_semi_wide_parquet_and_catalogs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify GHCNExtractor writes canonical Phase 2 semi-wide Parquet and metadata catalogs with per-station IDs (MW-12)."""
    root = tmp_path / "mw_root"
    ghcn_dir = root / "obs" / "ghcn"
    ghcn_dir.mkdir(parents=True, exist_ok=True)

    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
        {"ID": "KE000063612", "LAT": 3.12, "LON": 35.62, "ELEV": np.nan, "NAME": "LODWAR"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    async def _fake_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02")],
            "lat": [-1.32, 3.12, -1.32, 3.12],
            "lon": [36.92, 35.62, 36.92, 35.62],
            "elev": [1624.0, np.nan, 1624.0, np.nan],
            "station": ["KE000063740", "KE000063612", "KE000063740", "KE000063612"],
            "observation": [28.0, 34.0, 29.0, 35.0],
            "variable": ["t2m_max", "t2m_max", "t2m_max", "t2m_max"],
            "lat_lon": ["-1.32_36.92", "3.12_35.62", "-1.32_36.92", "3.12_35.62"],
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _fake_fetch)

    ext = GHCNExtractor(output_dir=ghcn_dir)
    out_pq = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740", "KE000063612"],
        variables=["t2m_max"],
        save_parquet=True,
        show_progress=False,
    )
    inst_p, param_p = ext.generate_metadata_catalogs(stations_df=meta)
    inst_df = pd.read_parquet(inst_p)
    assert pd.isna(inst_df.loc[inst_df["station_id"] == "KE000063612", "elevation"].iloc[0])
    assert inst_df["country"].isna().all()
    assert param_p.is_file()
    param_df = pd.read_parquet(param_p)
    assert {"parameter_id", "canonical_name", "units", "resampling_method"}.issubset(param_df.columns)
    assert "2m_temperature_max" in set(param_df["parameter_id"])

    semi_df = pd.read_parquet(out_pq)
    assert list(semi_df.columns) == ["time", "station_id", "2m_temperature_max"]
    assert pd.api.types.is_datetime64_any_dtype(semi_df["time"])
    assert semi_df["time"].dt.tz is None
    assert set(semi_df["station_id"]) == {"KE000063740", "KE000063612"}
    assert "ghcn" not in set(semi_df["station_id"])
    row_jkia = semi_df[(semi_df["time"] == pd.Timestamp("2024-01-01")) & (semi_df["station_id"] == "KE000063740")]
    row_lodwar = semi_df[(semi_df["time"] == pd.Timestamp("2024-01-02")) & (semi_df["station_id"] == "KE000063612")]
    assert row_jkia["2m_temperature_max"].iloc[0] == pytest.approx(28.0)
    assert row_lodwar["2m_temperature_max"].iloc[0] == pytest.approx(35.0)


# ==============================================================================
# Phase 2 Compliance: Hourly ICAO, Units, Canonicalization, Error & Cache Safety
# ==============================================================================


def test_ghcn_hourly_extractor_icao_pressure_canonical_t_and_auto_503(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify hourly ICAO resolution, hPa->Pa conversion, 't'->'2m_temperature', and auto 503 failure marking."""
    hourly_meta = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "NAIROBI", "ICAO": "HKJK"}
    ])
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": hourly_meta))

    raw_hourly = pd.DataFrame({
        "STATION": ["KEI0000HKJK"],
        "DATE": ["2024-01-01T06:00:00Z"],
        "LATITUDE": [-1.32],
        "LONGITUDE": [36.92],
        "ELEVATION": [1624.0],
        "temperature": [22.5],
        "station_level_pressure": [835.2],
        "sea_level_pressure": [1013.2],
    })

    async def _fake_st_year(self: GHCNHourly, station: str, year: int, access_method: str = "auto") -> pd.DataFrame:
        return raw_hourly.copy()

    monkeypatch.setattr(GHCNHourly, "_fetch_station_year", _fake_st_year)

    ext = GHCNExtractor(output_dir=tmp_path / "hourly_ok", resolution="hourly")
    wide_df = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-01",
        stations=["HKJK"],
        variables=["t", "station_level_pressure", "sea_level_pressure"],
        save_parquet=False,
        format="wide",
        show_progress=False,
    )
    assert isinstance(wide_df, pd.DataFrame)
    assert ("KEI0000HKJK", "2m_temperature") in wide_df.columns
    assert ("KEI0000HKJK", "pressure_level_temperature") not in wide_df.columns
    assert ("KEI0000HKJK", "surface_pressure") in wide_df.columns
    assert ("KEI0000HKJK", "mean_sea_level_pressure") in wide_df.columns
    assert wide_df[("KEI0000HKJK", "2m_temperature")].iloc[0] == pytest.approx(22.5)
    assert wide_df[("KEI0000HKJK", "surface_pressure")].iloc[0] == pytest.approx(83520.0)
    assert wide_df[("KEI0000HKJK", "mean_sea_level_pressure")].iloc[0] == pytest.approx(101320.0)

    # HTTP 503 under method='auto' with empty POR fallback must mark_failed (NOT mark_empty)
    resp_503 = requests.Response()
    resp_503.status_code = 503
    resp_503.reason = "Service Unavailable"
    err_503 = requests.HTTPError("HTTP 503 Service Unavailable", response=resp_503)

    async def _fail_st_year(self: GHCNHourly, station: str, year: int, access_method: str = "auto") -> pd.DataFrame:
        raise err_503

    async def _empty_por(self: GHCNHourly, station: str) -> pd.DataFrame:
        return pd.DataFrame()

    monkeypatch.setattr(GHCNHourly, "_fetch_station_year", _fail_st_year)
    monkeypatch.setattr(GHCNHourly, "_fetch_station_por", _empty_por)

    err_dir = tmp_path / "hourly_503"
    ext_err = GHCNExtractor(output_dir=err_dir, resolution="hourly")
    with pytest.raises(requests.HTTPError, match="503"):
        ext_err.extract(
            start_date="2024-01-01",
            end_date="2024-01-01",
            stations=["HKJK"],
            variables=["t"],
            save_parquet=True,
            resume=True,
            keep_cache=True,
            show_progress=False,
        )

    manifest_files = list((err_dir / ".extract_cache").rglob("manifest.json"))
    assert len(manifest_files) == 1
    manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
    assert manifest["partitions"]["ghcn_data"]["status"] == "failed"


def test_ghcn_alternating_save_parquet_and_wide_no_cache_collision(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify alternating save_parquet=True and save_parquet=False on same output_dir never collides."""
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"}
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    fetch_count = 0

    async def _fake_fetch(self: GHCNDaily, **kwargs: Any) -> pd.DataFrame:
        nonlocal fetch_count
        fetch_count += 1
        return pd.DataFrame({
            "time": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")],
            "lat": [-1.32, -1.32],
            "lon": [36.92, 36.92],
            "elev": [1624.0, 1624.0],
            "station": ["KE000063740", "KE000063740"],
            "observation": [28.0, 29.5],
            "variable": ["t2m_max", "t2m_max"],
            "lat_lon": ["-1.32_36.92", "-1.32_36.92"],
        })

    monkeypatch.setattr(GHCNDaily, "_fetch", _fake_fetch)

    out_dir = tmp_path / "shared_cache_dir"
    ext = GHCNExtractor(output_dir=out_dir)

    pq_path = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740"],
        variables=["t2m_max"],
        save_parquet=True,
        format="wide",
        resume=True,
        keep_cache=True,
        show_progress=False,
    )
    assert isinstance(pq_path, Path) and pq_path.is_file()
    semi_df = pd.read_parquet(pq_path)
    assert list(semi_df.columns) == ["time", "station_id", "2m_temperature_max"]

    wide_df = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740"],
        variables=["t2m_max"],
        save_parquet=False,
        format="wide",
        resume=True,
        keep_cache=True,
        show_progress=False,
    )
    assert isinstance(wide_df, pd.DataFrame)
    assert isinstance(wide_df.columns, pd.MultiIndex)
    assert wide_df.columns.names == ["station_id", "parameter"]
    assert ("KE000063740", "2m_temperature_max") in wide_df.columns
    assert wide_df[("KE000063740", "2m_temperature_max")].iloc[0] == pytest.approx(28.0)

    # Re-run both modes from cache without refetching or corrupting schemas
    calls_before_resume = fetch_count
    pq_path_2 = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740"],
        variables=["t2m_max"],
        save_parquet=True,
        format="wide",
        resume=True,
        keep_cache=True,
        show_progress=False,
    )
    wide_df_2 = ext.extract(
        start_date="2024-01-01",
        end_date="2024-01-02",
        stations=["KE000063740"],
        variables=["t2m_max"],
        save_parquet=False,
        format="wide",
        resume=True,
        keep_cache=True,
        show_progress=False,
    )
    assert fetch_count == calls_before_resume
    assert pq_path_2 == pq_path
    assert isinstance(wide_df_2.columns, pd.MultiIndex)
    assert ("KE000063740", "2m_temperature_max") in wide_df_2.columns


def test_ghcn_daily_partial_variable_s3_503_propagates_with_ncei_fallback(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify partial-variable S3 HTTP 503 is not swallowed when another station enters NCEI fallback."""
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
        {"ID": "KE000063612", "LAT": 3.12, "LON": 35.62, "ELEV": 515.0, "NAME": "LODWAR"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    resp_503 = requests.Response()
    resp_503.status_code = 503
    resp_503.reason = "Service Unavailable"
    err_503 = requests.HTTPError("HTTP 503 Service Unavailable", response=resp_503)

    async def _partial_s3(self: GHCNDaily, station: str, element: str) -> pd.DataFrame:
        if station == "KE000063740" and element == "TMAX":
            return pd.DataFrame({
                "ID": ["KE000063740"],
                "DATE": ["20240101"],
                "DATA_VALUE": [280.0],
                "Q_FLAG": [""],
            })
        if station == "KE000063740" and element == "PRCP":
            raise err_503
        # KE000063612 absent on S3 -> enters NCEI fallback
        return pd.DataFrame()

    async def _ncei_only_st2(self: GHCNDaily, station: str) -> pd.DataFrame:
        if station == "KE000063612":
            return pd.DataFrame({
                "STATION": ["KE000063612"],
                "DATE": ["2024-01-01"],
                "TMAX": [340.0],
                "PRCP": [50.0],
            })
        return pd.DataFrame()

    monkeypatch.setattr(GHCNDaily, "_fetch_station_element", _partial_s3)
    monkeypatch.setattr(GHCNDaily, "_fetch_ncei_station", _ncei_only_st2)

    daily = GHCNDaily(stations=["KE000063740", "KE000063612"], cache_dir=str(tmp_path / "partial_503"))
    with pytest.raises(requests.HTTPError, match="503"):
        daily._run_async(
            daily._fetch(
                variables=["t2m_max", "precipitation"],
                start_date="2024-01-01",
                end_date="2024-01-01",
                format="long",
            )
        )

    # When NCEI recovers KE000063740 with valid non-empty data, error is cleared
    async def _ncei_recovers_both(self: GHCNDaily, station: str) -> pd.DataFrame:
        return pd.DataFrame({
            "STATION": [station],
            "DATE": ["2024-01-01"],
            "TMAX": [280.0 if station == "KE000063740" else 340.0],
            "PRCP": [120.0 if station == "KE000063740" else 50.0],
        })

    monkeypatch.setattr(GHCNDaily, "_fetch_ncei_station", _ncei_recovers_both)
    recovered = daily._run_async(
        daily._fetch(
            variables=["t2m_max", "precipitation"],
            start_date="2024-01-01",
            end_date="2024-01-01",
            format="long",
        )
    )
    assert set(recovered["station"]) == {"KE000063740", "KE000063612"}
    st1_prcp = recovered[(recovered["station"] == "KE000063740") & (recovered["variable"] == "precipitation")]
    assert st1_prcp["observation"].iloc[0] == pytest.approx(12.0)


def test_ghcn_lexicon_canonicalization_aggregation_and_pr_qc() -> None:
    """Verify GHCN canonicalization, lexicon parity, to_wide aggregation (dapr/wt03/wt08), and 'pr' QC bounds."""
    assert _canonicalize_ghcn_variable("t") == "2m_temperature"
    assert _canonicalize_ghcn_variable("dapr") == "multiday_precipitation_days"
    assert _canonicalize_ghcn_variable("multiday_days") == "multiday_precipitation_days"
    assert _canonicalize_ghcn_variable("wt03") == "thunderstorm_indicator"
    assert _canonicalize_ghcn_variable("wt08") == "dust_haze_indicator"
    assert _canonicalize_ghcn_variable("obs_temp") == "2m_temperature"
    assert _canonicalize_ghcn_variable("stp") == "surface_pressure"
    assert _canonicalize_ghcn_variable("slp") == "mean_sea_level_pressure"

    assert _get_ghcn_aggregation_method("dapr") == "sum"
    assert _get_ghcn_aggregation_method("wt03") == "max"
    assert _get_ghcn_aggregation_method("wt08") == "max"

    # Daily & hourly lexicon parity + SourceRegistry resolution fallback
    elem_obs, conv_obs, _ = resolve_daily_variable("observation_temperature")
    assert elem_obs == "TOBS" and conv_obs(245.0) == pytest.approx(24.5)
    assert resolve_daily_variable("awdr")[0] == "AWDR"
    assert resolve_daily_variable("wind_direction")[0] == "AWDR"
    assert resolve_daily_variable("wind_from_direction")[0] == "AWDR"
    assert resolve_daily_variable("rhav")[0] == "RHAV"
    assert resolve_daily_variable("relative_humidity")[0] == "RHAV"
    elem_air, conv_air, _ = resolve_daily_variable("air_temperature")
    assert elem_air == "TAVG" and conv_air(210.0) == pytest.approx(21.0)

    col_stp, conv_stp, _ = resolve_hourly_variable("station_level_pressure")
    assert col_stp == "station_level_pressure" and conv_stp(840.0) == pytest.approx(84000.0)
    col_slp, conv_slp, _ = resolve_hourly_variable("sea_level_pressure")
    assert col_slp == "sea_level_pressure" and conv_slp(1012.5) == pytest.approx(101250.0)
    col_msl, conv_msl, _ = resolve_hourly_variable("msl")
    assert col_msl == "sea_level_pressure" and conv_msl(1010.0) == pytest.approx(101000.0)
    assert "station_level_pressure" in GHCNHourlyLexicon
    assert "sea_level_pressure" in GHCNHourlyLexicon

    # to_wide physical aggregation for dapr (sum), wt03 (max), wt08 (max)
    dup_df = pd.DataFrame({
        "time": ["2024-01-01"] * 6,
        "station": ["KE000063740"] * 6,
        "variable": ["dapr", "dapr", "wt03", "wt03", "wt08", "wt08"],
        "observation": [2.0, 3.0, 0.0, 1.0, 0.0, 1.0],
    })
    wide = to_wide(dup_df)
    assert wide[("KE000063740", "dapr")].iloc[0] == pytest.approx(5.0)
    assert wide[("KE000063740", "wt03")].iloc[0] == pytest.approx(1.0)
    assert wide[("KE000063740", "wt08")].iloc[0] == pytest.approx(1.0)

    # clean_daily_dataframe enforces [0.0, 500.0] mm bounds on 'pr' alias
    pr_df = pd.DataFrame({
        "variable": ["pr", "pr", "pr", "pr", "pr"],
        "observation": [-5.0, 0.0, 42.5, 500.0, 550.0],
    })
    cleaned_pr = clean_daily_dataframe(pr_df, apply_qc=True)
    assert cleaned_pr["observation"].tolist() == pytest.approx([0.0, 42.5, 500.0])


def test_ghcn_extractor_dry_run(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify GHCNExtractor.extract(..., dry_run=True) returns ExtractionEstimate without network I/O."""
    monkeypatch.setattr(
        ghcnd_mod,
        "http_get_bytes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Network call prohibited during dry_run")),
    )

    ext_daily = GHCNExtractor(output_dir=tmp_path / "dry_daily", resolution="daily")
    est_daily = ext_daily.extract(
        start_date="2024-01-01",
        end_date="2024-01-31",
        stations=["KE000063740", "KE000063612"],
        variables=["t2m_max", "precipitation"],
        dry_run=True,
    )
    assert isinstance(est_daily, ExtractionEstimate)
    assert est_daily.num_units >= 1
    assert est_daily.estimated_requests >= 1
    assert est_daily.estimated_size_mb >= 0.0

    ext_hourly = GHCNExtractor(output_dir=tmp_path / "dry_hourly", resolution="hourly")
    est_hourly = ext_hourly.extract(
        start_date="2024-01-01",
        end_date="2024-01-07",
        stations=["HKJK"],
        variables=["t", "station_level_pressure"],
        dry_run=True,
    )
    assert isinstance(est_hourly, ExtractionEstimate)
    assert est_hourly.num_units >= 1
    assert est_hourly.estimated_requests >= 1


def test_ghcn_daily_qc_preserves_wind_direction_and_bounds_rh() -> None:
    """Verify wind_direction/wind_from_direction use [0, 360] deg bounds and RH uses [0, 100] % (MW-35)."""
    df = pd.DataFrame({
        "variable": [
            "wind_direction",
            "wind_direction",
            "wind_direction",
            "wind_from_direction",
            "awdr",
            "wind_speed",
            "wind_speed",
            "relative_humidity",
            "relative_humidity",
            "rhav",
        ],
        "observation": [45.0, 270.0, 400.0, 180.0, 355.0, 12.0, 95.0, 65.0, 120.0, -5.0],
    })
    cleaned = clean_daily_dataframe(df, apply_qc=True)
    kept_pairs = list(zip(cleaned["variable"].tolist(), cleaned["observation"].tolist()))
    assert kept_pairs == [
        ("wind_direction", 45.0),
        ("wind_direction", 270.0),
        ("wind_from_direction", 180.0),
        ("awdr", 355.0),
        ("wind_speed", 12.0),
        ("relative_humidity", 65.0),
    ]


def test_ghcn_daily_ncei_fallback_does_not_double_s3_precipitation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify NCEI fallback replaces prior S3 extensive observations rather than doubling PRCP (MW-20/MW-33)."""
    meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    resp_503 = requests.Response()
    resp_503.status_code = 503
    resp_503.reason = "Service Unavailable"
    err_503 = requests.HTTPError("HTTP 503 Service Unavailable", response=resp_503)

    async def _partial_s3(self: GHCNDaily, station: str, element: str) -> pd.DataFrame:
        if element == "PRCP":
            return pd.DataFrame({
                "ID": [station],
                "DATE": ["20240101"],
                "DATA_VALUE": [100.0],  # 10.0 mm
                "Q_FLAG": [""],
            })
        raise err_503

    async def _ncei_full(self: GHCNDaily, station: str) -> pd.DataFrame:
        return pd.DataFrame({
            "STATION": [station],
            "DATE": ["2024-01-01"],
            "PRCP": [100.0],  # 10.0 mm
            "TMAX": [280.0],  # 28.0 degC
        })

    monkeypatch.setattr(GHCNDaily, "_fetch_station_element", _partial_s3)
    monkeypatch.setattr(GHCNDaily, "_fetch_ncei_station", _ncei_full)

    daily = GHCNDaily(stations=["KE000063740"], cache_dir=str(tmp_path / "daily_no_double"))
    out = daily._run_async(
        daily._fetch(
            variables=["precipitation", "t2m_max"],
            start_date="2024-01-01",
            end_date="2024-01-01",
            format="long",
        )
    )
    prcp_vals = out.loc[out["variable"] == "precipitation", "observation"].tolist()
    tmax_vals = out.loc[out["variable"] == "t2m_max", "observation"].tolist()
    assert prcp_vals == pytest.approx([10.0])
    assert tmax_vals == pytest.approx([28.0])


def test_ghcn_hourly_por_fallback_does_not_double_s3_precipitation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify POR fallback replaces prior per-year S3 frames rather than doubling overlapping-year precip (MW-20/MW-33)."""
    meta = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA", "ICAO": "HKJK"},
    ])
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": meta))

    resp_503 = requests.Response()
    resp_503.status_code = 503
    resp_503.reason = "Service Unavailable"
    err_503 = requests.HTTPError("HTTP 503 Service Unavailable", response=resp_503)

    async def _partial_year(
        self: GHCNHourly, station: str, year: int, access_method: str = "auto"
    ) -> pd.DataFrame:
        if year == 2023:
            return pd.DataFrame({
                "STATION": [station],
                "DATE": ["2023-06-01T12:00:00"],
                "LATITUDE": [-1.32],
                "LONGITUDE": [36.92],
                "ELEVATION": [1624.0],
                "precipitation": [5.0],
                "precipitation_Quality_Code": ["5"],
            })
        raise err_503

    async def _por_full(self: GHCNHourly, station: str) -> pd.DataFrame:
        return pd.DataFrame({
            "STATION": [station, station],
            "DATE": ["2023-06-01T12:00:00", "2024-06-01T12:00:00"],
            "LATITUDE": [-1.32, -1.32],
            "LONGITUDE": [36.92, 36.92],
            "ELEVATION": [1624.0, 1624.0],
            "precipitation": [5.0, 3.0],
            "precipitation_Quality_Code": ["5", "5"],
        })

    monkeypatch.setattr(GHCNHourly, "_fetch_station_year", _partial_year)
    monkeypatch.setattr(GHCNHourly, "_fetch_station_por", _por_full)

    hourly = GHCNHourly(stations=["KEI0000HKJK"], cache_dir=str(tmp_path / "hourly_no_double"))
    out = hourly._run_async(
        hourly._fetch(
            variables=["precipitation"],
            start_date="2023-01-01",
            end_date="2024-12-31",
            format="long",
            access_method="auto",
        )
    )
    out = out.sort_values("time").reset_index(drop=True)
    assert out["observation"].tolist() == pytest.approx([5.0, 3.0])


def test_ghcn_parquet_roundtrip_preserves_station_ids_in_dataset(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """
    Verify MW-12 round-trip: GHCN Parquet outputs (both canonical semi-wide
    and legacy flattened '{station_id}_{var}' files) preserve individual GHCN
    station IDs in MasharikiWeatherDataset without collapsing them into a
    synthetic 'ghcn' station.
    """
    from masharikiweather.dataset import MasharikiWeatherDataset

    monkeypatch.setattr(MasharikiWeatherDataset, "interpolate_topography", lambda self, *a, **kw: None)

    # 1. Canonical semi-wide Parquet produced by GHCNExtractor._to_canonical_semi_wide
    root_canon = tmp_path / "canonical"
    obs_canon = root_canon / "obs" / "ghcn"
    meta_canon = obs_canon / "metadata"
    meta_canon.mkdir(parents=True, exist_ok=True)

    raw_long = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["2023-05-01", "2023-05-01", "2023-05-02", "2023-05-02"]
            ),
            "station_id": ["KE000063740", "KE000063612", "KE000063740", "KE000063612"],
            "variable": ["2m_temperature", "2m_temperature", "total_precipitation", "total_precipitation"],
            "observation": [24.0, 31.5, 4.2, 0.0],
        }
    )
    semi_wide = GHCNExtractor._to_canonical_semi_wide(raw_long)
    semi_wide.to_parquet(obs_canon / "2023.parquet", index=False)

    pd.DataFrame(
        {
            "station_id": ["KE000063740", "KE000063612"],
            "latitude": [-1.32, 3.12],
            "longitude": [36.92, 35.62],
            "elevation": [1624.0, 515.0],
            "network": ["ghcn", "ghcn"],
        }
    ).set_index("station_id").to_parquet(meta_canon / "installation.parquet")

    ds_canon = MasharikiWeatherDataset(
        root_dir=root_canon,
        source_obs=["ghcn"],
        years=[2023],
        use_hf=False,
    )
    station_ids_canon = set(ds_canon.observations.columns.get_level_values(0).unique())
    assert station_ids_canon == {"KE000063740", "KE000063612"}
    assert "ghcn" not in station_ids_canon
    assert ds_canon.observations.loc[pd.Timestamp("2023-05-01"), ("KE000063740", "2m_temperature")] == pytest.approx(24.0)
    assert ds_canon.observations.loc[pd.Timestamp("2023-05-01"), ("KE000063612", "2m_temperature")] == pytest.approx(31.5)
    ds_canon.close()

    # 2. Legacy flattened '{station_id}_{parameter}' Parquet compatibility
    root_legacy = tmp_path / "legacy"
    obs_legacy = root_legacy / "obs" / "ghcn"
    meta_legacy = obs_legacy / "metadata"
    meta_legacy.mkdir(parents=True, exist_ok=True)

    legacy_df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2023-05-01", "2023-05-02"]),
            "KE000063740_2m_temperature": [23.0, 24.5],
            "KE000063612_2m_temperature": [30.0, 32.0],
        }
    )
    legacy_df.to_parquet(obs_legacy / "2023.parquet", index=False)
    pd.DataFrame(
        {
            "station_id": ["KE000063740", "KE000063612"],
            "latitude": [-1.32, 3.12],
            "longitude": [36.92, 35.62],
            "elevation": [1624.0, 515.0],
            "network": ["ghcn", "ghcn"],
        }
    ).set_index("station_id").to_parquet(meta_legacy / "installation.parquet")

    ds_legacy = MasharikiWeatherDataset(
        root_dir=root_legacy,
        source_obs=["ghcn"],
        years=[2023],
        use_hf=False,
    )
    station_ids_legacy = set(ds_legacy.observations.columns.get_level_values(0).unique())
    assert station_ids_legacy == {"KE000063740", "KE000063612"}
    assert "ghcn" not in station_ids_legacy
    assert ds_legacy.observations.loc[pd.Timestamp("2023-05-02"), ("KE000063612", "2m_temperature")] == pytest.approx(32.0)
    ds_legacy.close()


def test_ghcn_real_csv_and_parquet_bytes_fetch_to_wide_and_coverage(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """
    Verify real-format binary CSV, Parquet, and pipe-separated PSV payloads through
    GHCNDaily._fetch_ncei_station, GHCNHourly._fetch_station_year, _fetch, to_wide,
    and get_coverage_summary (`MW-56`).
    """
    # 1. GHCNDaily: real CSV bytes via NCEI fallback + real Parquet cache -> _fetch -> to_wide -> get_coverage_summary
    daily_cache = tmp_path / "daily_real_fmt"
    daily_cache.mkdir(parents=True, exist_ok=True)
    daily_meta = _make_daily_metadata([
        {"ID": "KE000063740", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA"},
    ])
    monkeypatch.setattr(GHCNDaily, "get_station_metadata", classmethod(lambda cls, cache_dir="": daily_meta))
    monkeypatch.setattr(
        GHCNDaily,
        "get_station_inventory",
        classmethod(lambda cls, cache_dir="": pd.DataFrame(columns=["ID", "data_start_year", "data_end_year"])),
    )

    resp_404 = requests.Response()
    resp_404.status_code = 404
    err_404 = requests.HTTPError("404 Not Found", response=resp_404)

    real_ncei_csv = (
        "STATION,DATE,TMAX,TMIN,PRCP\n"
        "KE000063740,2024-03-01,285,155,45\n"
        "KE000063740,2024-03-02,295,165,0\n"
    ).encode("utf-8")

    def _mock_daily_http(url: str, **kwargs: Any) -> bytes:
        if url.endswith("KE000063740.csv"):
            return real_ncei_csv
        raise err_404

    monkeypatch.setattr(ghcnd_mod, "http_get_bytes", _mock_daily_http)

    daily = GHCNDaily(stations=["KE000063740"], cache_dir=str(daily_cache))
    long_daily = daily._run_async(
        daily._fetch(
            variables=["t2m_max", "tp"],
            start_date="2024-03-01",
            end_date="2024-03-02",
            format="long",
        )
    )
    assert not long_daily.empty
    assert (daily_cache / "ncei_KE000063740.parquet").is_file()

    wide_daily = to_wide(long_daily)
    assert isinstance(wide_daily.columns, pd.MultiIndex)
    assert wide_daily.columns.names == ["station_id", "parameter"]
    assert wide_daily.loc[pd.Timestamp("2024-03-01"), ("KE000063740", "t2m_max")] == pytest.approx(28.5)
    assert wide_daily.loc[pd.Timestamp("2024-03-01"), ("KE000063740", "tp")] == pytest.approx(4.5)

    # Seed real per-element cached Parquet and verify get_coverage_summary reads it cleanly
    pd.DataFrame(
        {
            "ID": ["KE000063740", "KE000063740"],
            "DATE": ["20240301", "20240302"],
            "DATA_VALUE": [45, 0],
            "Q_FLAG": ["", ""],
        }
    ).to_parquet(daily_cache / "d_KE000063740_PRCP.parquet", index=False)
    cov_df = daily.get_coverage_summary(variables=["tp"], start_date="2024-03-01", end_date="2024-03-02")
    assert len(cov_df) == 1
    assert int(cov_df["total_records"].iloc[0]) == 2
    assert int(cov_df["records_in_window"].iloc[0]) == 2

    # 2. GHCNHourly: real binary Parquet bytes AND pipe-separated PSV bytes through _fetch_station_year
    hourly_cache = tmp_path / "hourly_real_fmt"
    hourly_cache.mkdir(parents=True, exist_ok=True)
    hourly_meta = _make_hourly_metadata([
        {"ID": "KEI0000HKJK", "LAT": -1.32, "LON": 36.92, "ELEV": 1624.0, "NAME": "JKIA", "ICAO": "HKJK"},
        {"ID": "KEI0000HKNW", "LAT": -1.33, "LON": 36.82, "ELEV": 1680.0, "NAME": "WILSON", "ICAO": "HKNW"},
    ])
    monkeypatch.setattr(GHCNHourly, "get_station_metadata", classmethod(lambda cls, cache_dir="": hourly_meta))

    pq_tbl = pa.table(
        {
            "STATION": ["KEI0000HKJK"],
            "DATE": ["2024-03-01T12:00:00Z"],
            "LATITUDE": [-1.32],
            "LONGITUDE": [36.92],
            "ELEVATION": [1624.0],
            "temperature": [24.2],
            "temperature_Quality_Code": ["5"],
        }
    )
    pq_buf = io.BytesIO()
    pq.write_table(pq_tbl, pq_buf)
    real_hourly_pq_bytes = pq_buf.getvalue()

    real_hourly_psv_bytes = (
        "STATION|DATE|LATITUDE|LONGITUDE|ELEVATION|temperature|temperature_Quality_Code\n"
        "KEI0000HKNW|2024-03-01T12:00:00Z|-1.33|36.82|1680.0|23.1|5\n"
    ).encode("utf-8")

    def _mock_hourly_http(url: str, **kwargs: Any) -> bytes:
        if "KEI0000HKJK" in url and url.endswith(".parquet"):
            return real_hourly_pq_bytes
        if "KEI0000HKNW" in url and url.endswith(".psv"):
            return real_hourly_psv_bytes
        raise err_404

    monkeypatch.setattr(ghcnd_mod, "http_get_bytes", _mock_hourly_http)

    hourly = GHCNHourly(stations=["KEI0000HKJK", "KEI0000HKNW"], cache_dir=str(hourly_cache))
    long_hourly = hourly._run_async(
        hourly._fetch(
            variables=["t2m"],
            start_date="2024-03-01T00:00:00",
            end_date="2024-03-01T23:59:59",
            format="long",
            access_method="auto",
        )
    )
    wide_hourly = to_wide(long_hourly)
    assert wide_hourly.loc[pd.Timestamp("2024-03-01 12:00:00"), ("KEI0000HKJK", "t2m")] == pytest.approx(24.2)
    assert wide_hourly.loc[pd.Timestamp("2024-03-01 12:00:00"), ("KEI0000HKNW", "t2m")] == pytest.approx(23.1)

