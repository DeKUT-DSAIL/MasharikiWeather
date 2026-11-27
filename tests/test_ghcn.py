"""
Unit tests for GHCN-Daily, GHCN-Hourly, and GHCNExtractor remediation.

Covers API trimming, SourceRegistry registration, bounding-box and explicit-station
intersection, inventory coercion and vectorization, QC ordering before derived
variables, GHCNh quality-code filtering, PyArrow predicate pushdown and batching,
HTTP error propagation vs empty-cache poisoning, canonical MultiIndex wide output,
hashed atomic Parquet writes, and MasharikiWeatherDataset roundtrip integration.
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
from masharikiweather.dataset import MasharikiWeatherDataset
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
    clean_daily_dataframe,
    resolve_daily_variable,
    to_wide,
)
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.resilience import ExtractionCache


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
    assert SourceRegistry.resolve_extractor_class("ghcn") is GHCNExtractor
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


def test_ghcn_parquet_roundtrip_preserves_station_ids_in_dataset(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify GHCNExtractor Parquet and catalogs load cleanly into MasharikiWeatherDataset with per-station IDs (MW-12)."""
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

    semi_df = pd.read_parquet(out_pq)
    assert list(semi_df.columns) == ["time", "station_id", "2m_temperature_max"]
    assert set(semi_df["station_id"]) == {"KE000063740", "KE000063612"}

    ds = MasharikiWeatherDataset(
        root_dir=root,
        years=[2024],
        source_obs=["ghcn"],
        interpolate_topo=False,
    )
    obs = ds.observations
    assert ("KE000063740", "2m_temperature_max") in obs.columns
    assert ("KE000063612", "2m_temperature_max") in obs.columns
    assert ("ghcn", "2m_temperature_max") not in obs.columns
    assert obs.loc[pd.Timestamp("2024-01-01"), ("KE000063740", "2m_temperature_max")] == pytest.approx(28.0)
    assert obs.loc[pd.Timestamp("2024-01-02"), ("KE000063612", "2m_temperature_max")] == pytest.approx(35.0)
