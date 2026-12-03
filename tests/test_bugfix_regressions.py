"""Regression unit tests covering extraction, dataset I/O, physical aggregation, and unit conversions."""

from __future__ import annotations

import json
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import dagster as dg
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from masharikiweather.dataset import MasharikiWeatherDataset
from masharikiweather.extract.apis.base import SpatialBoundingBox
from masharikiweather.extract.apis.dagster_pipeline import materialize_extraction
from masharikiweather.extract.apis.era5 import (
    ERA5Extractor,
    _disambiguate_single_vs_pressure_geopotential,
    resample_era5,
)
from masharikiweather.extract.apis.ghcnd import (
    GHCNExtractor,
    _deduplicate_long_observations,
    _list_s3_prefix_keys,
    clean_hourly_dataframe,
)
from masharikiweather.extract.apis.imerg import IMERGExtractor, IMERGResult, _read_hdf5_granule
from masharikiweather.extract.apis.reanalysis.merra2 import MERRA2
from masharikiweather.extract.apis.resilience import (
    ExtractionCache,
    atomic_write_zarr,
    stream_merge_parquet,
)
from masharikiweather.extract.apis.satellite import landsaf as landsaf_mod
from masharikiweather.extract.apis.satellite.landsaf import LANDSAF
from masharikiweather.extract.apis.satellite.pvgis import PVGIS
from masharikiweather.extract.apis.satellite.tropomi import TROPOMI
from masharikiweather.extract.apis.tahmo import TAHMOExtractor
from masharikiweather.extract.apis.units import convert_dataset_units


def _make_minimal_dataset(
    tmp_path: Path,
    obs_df: pd.DataFrame,
    stations: Optional[List[Dict[str, Any]]] = None,
    imputation_method: Optional[str] = None,
) -> MasharikiWeatherDataset:
    """Create a minimal offline MasharikiWeatherDataset fixture."""
    obs_dir = tmp_path / "obs" / "tahmo"
    meta_dir = obs_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    obs_df.to_parquet(obs_dir / "2024.parquet", index=True)

    st_rows = stations or [
        {"station_id": "S1", "name": "Station One", "latitude": -1.28, "longitude": 36.82, "elevation": 1700.0},
    ]
    st_df = pd.DataFrame(st_rows).set_index("station_id")
    st_df.to_parquet(meta_dir / "installation.parquet", index=True)

    return MasharikiWeatherDataset(
        root=tmp_path,
        source_obs=["tahmo"],
        years=[2024],
        use_hf=False,
        imputation_method=imputation_method,
    )


def test_patch_flat_unit_conversion() -> None:
    """Verify patch_flat suffixed variables convert physical units."""
    times = pd.date_range("2024-01-01", periods=2, freq="1h")
    ds = xr.Dataset(
        {
            "total_precipitation_px0": (
                ("time", "station"),
                np.array([[0.002], [0.005]], dtype=np.float32),
                {"units": "m"},
            ),
            "2m_temperature_px0": (
                ("time", "station"),
                np.array([[295.15], [296.15]], dtype=np.float32),
                {"units": "K"},
            ),
        },
        coords={"time": times, "station": ["S1"]},
    )
    out = convert_dataset_units(ds)
    assert out["total_precipitation_px0"].attrs.get("units") == "mm"
    assert out["2m_temperature_px0"].attrs.get("units") == "degC"
    np.testing.assert_allclose(out["total_precipitation_px0"].values.ravel(), [2.0, 5.0], rtol=1e-5)
    np.testing.assert_allclose(out["2m_temperature_px0"].values.ravel(), [22.0, 23.0], atol=1e-4)


def test_dataset_circular_wind_direction_and_min_resample(tmp_path: Path) -> None:
    """Verify circular mean for wind_direction across 0/360 wrap and resample('min')."""
    idx = pd.date_range("2024-01-01 00:00", periods=4, freq="30min")
    cols = pd.MultiIndex.from_tuples(
        [("S1", "wind_direction"), ("S1", "2m_temperature"), ("S1", "total_precipitation")],
        names=["station_id", "parameter"],
    )
    obs = pd.DataFrame(
        [
            [355.0, 20.0, 1.0],
            [5.0, 22.0, 2.0],
            [180.0, 24.0, 0.0],
            [180.0, 26.0, 0.5],
        ],
        index=idx,
        columns=cols,
    )
    obs.index.name = "time"
    ds = _make_minimal_dataset(tmp_path, obs)

    assert ds._get_optimal_extraction_method("msl") == "linear"
    assert ds._get_optimal_extraction_method("mean_sea_level_pressure") == "linear"
    assert ds._get_optimal_extraction_method("vapor_pressure") == "linear"
    assert ds._get_optimal_extraction_method("sp") == "hydrostatic"
    assert ds._get_optimal_extraction_method("surface_pressure") == "hydrostatic"

    hourly = ds.resample("1h").observations
    wd0 = float(hourly.loc[pd.Timestamp("2024-01-01 00:00"), ("S1", "wind_direction")])
    assert (wd0 < 1.0) or (wd0 > 359.0)
    assert float(hourly.loc[pd.Timestamp("2024-01-01 00:00"), ("S1", "total_precipitation")]) == pytest.approx(3.0)

    min_df = ds.resample("60min").observations
    assert float(min_df.loc[pd.Timestamp("2024-01-01 00:00"), ("S1", "2m_temperature")]) == pytest.approx(21.0)

    min_temp = MasharikiWeatherDataset(
        root=tmp_path,
        source_obs=["tahmo"],
        years=[2024],
        use_hf=False,
        aggregation_methods={"2m_temperature": "min"},
    )
    res_min = min_temp.resample("2h").observations
    assert float(res_min.loc[pd.Timestamp("2024-01-01 00:00"), ("S1", "2m_temperature")]) == pytest.approx(20.0)


def test_dataset_leak_free_imputation_and_available_years_and_zipstore(tmp_path: Path) -> None:
    """Verify leak-free diurnal/linear imputation, YYYY-MM-DD file discovery, and ZipStore read."""
    idx = pd.date_range("2024-01-01 00:00", periods=72, freq="1h")
    cols = pd.MultiIndex.from_tuples([("S1", "2m_temperature")], names=["station_id", "parameter"])
    vals = np.full(len(idx), 20.0, dtype=np.float32)
    vals[12] = 20.0
    vals[36] = np.nan
    vals[60] = 40.0
    obs = pd.DataFrame(vals.reshape(-1, 1), index=idx, columns=cols)
    obs.index.name = "time"

    ds_diurnal = _make_minimal_dataset(
        tmp_path / "diurnal",
        obs,
        imputation_method="diurnal_climatology",
    )
    filled_12 = float(ds_diurnal.observations.loc[pd.Timestamp("2024-01-02 12:00"), ("S1", "2m_temperature")])
    assert filled_12 == pytest.approx(30.0, abs=1e-4)

    idx_lin = idx[:48]
    lin_vals = np.full(len(idx_lin), 10.0, dtype=np.float32)
    lin_vals[22:24] = np.nan
    lin_vals[24:] = 40.0
    obs_lin = pd.DataFrame(lin_vals.reshape(-1, 1), index=idx_lin, columns=cols)
    obs_lin.index.name = "time"
    ds_lin = _make_minimal_dataset(
        tmp_path / "linear",
        obs_lin,
        imputation_method="temporal_linear",
    )
    assert float(ds_lin.observations.loc[pd.Timestamp("2024-01-01 23:00"), ("S1", "2m_temperature")]) == pytest.approx(30.0)

    import inspect
    import masharikiweather.dataset as dataset_mod

    assert not hasattr(dataset_mod, "extract_stations")
    assert not hasattr(dataset_mod, "extract_gridded")
    assert not hasattr(MasharikiWeatherDataset, "test_set_start")
    assert not hasattr(MasharikiWeatherDataset, "get_spatial_split")
    assert "split" not in inspect.signature(MasharikiWeatherDataset.get_observations).parameters

    dag_root = tmp_path / "dagster_root"
    (dag_root / "obs" / "tahmo").mkdir(parents=True, exist_ok=True)
    (dag_root / "obs" / "ghcn").mkdir(parents=True, exist_ok=True)
    obs_lin.iloc[:1].to_parquet(dag_root / "obs" / "tahmo" / "2024-01-01.parquet")
    obs_lin.iloc[:1].to_parquet(dag_root / "obs" / "ghcn" / "ghcn_daily_20240101_20240107_abc.parquet")
    ds_dag = MasharikiWeatherDataset(root=dag_root, source_obs=["tahmo", "ghcn"], years=[2024], use_hf=False)
    assert 2024 in ds_dag.available_years
    assert len(ds_dag._filter_obs_parquet_files(dag_root / "obs" / "tahmo", "tahmo")) == 1
    assert len(ds_dag._filter_obs_parquet_files(dag_root / "obs" / "ghcn", "ghcn")) == 1

    topo_zarr = tmp_path / "diurnal" / "topography" / "africa_topography.zarr"
    ds_topo = xr.Dataset(
        {"dem": (("latitude", "longitude"), np.array([[1500.0, 1600.0], [1700.0, 1800.0]], dtype=np.float32))},
        coords={"latitude": [-1.5, -0.5], "longitude": [36.0, 37.0]},
    )
    atomic_write_zarr(ds_topo, topo_zarr, zarr_format=3, consolidated=False)
    zip_path = tmp_path / "diurnal" / "topography" / "africa_topography.zarr.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in topo_zarr.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=f.relative_to(topo_zarr))

    with patch("fsspec.get_mapper", side_effect=AssertionError("fsspec must not be called for local .zarr.zip")):
        opened_zip = ds_diurnal._open_zipped_zarr("topography/africa_topography.zarr.zip", lazy=True)
        assert opened_zip is not None
        assert "dem" in opened_zip.data_vars
        assert float(opened_zip["dem"].values[0, 0]) == pytest.approx(1500.0)
        opened_zip.close()


def test_era5_resample_geopotential_and_bbox_resume(tmp_path: Path) -> None:
    """Verify ERA5 gust max, extra accum sum, geopotential disambiguation, and 0.05 bbox resume."""
    t = pd.date_range("2024-01-01 00:00", periods=4, freq="1h")
    ds = xr.Dataset(
        {
            "fg10": (("time", "lat", "lon"), np.array([[[5.0]], [[18.0]], [[7.0]], [[9.0]]], dtype=np.float32)),
            "pev": (("time", "lat", "lon"), np.array([[[1.0]], [[2.0]], [[3.0]], [[4.0]]], dtype=np.float32)),
            "2m_temperature": (("time", "lat", "lon"), np.array([[[20.0]], [[22.0]], [[24.0]], [[26.0]]], dtype=np.float32)),
        },
        coords={"time": t, "lat": [0.0], "lon": [36.0]},
    )
    res = resample_era5(ds, "2h")
    np.testing.assert_allclose(res["fg10"].values.ravel(), [18.0, 9.0])
    np.testing.assert_allclose(res["pev"].values.ravel(), [3.0, 7.0])
    np.testing.assert_allclose(res["2m_temperature"].values.ravel(), [21.0, 25.0])

    ds_sfc = xr.Dataset(
        {"geopotential": (("time", "lat", "lon"), np.full((2, 1, 1), 15000.0, dtype=np.float32))},
        coords={"time": t[:2], "lat": [0.0], "lon": [36.0]},
    )
    ds_pl = xr.Dataset(
        {"geopotential": (("time", "level", "lat", "lon"), np.full((2, 1, 1, 1), 54000.0, dtype=np.float32))},
        coords={"time": t[:2], "level": [500], "lat": [0.0], "lon": [36.0]},
    )
    disamb = _disambiguate_single_vs_pressure_geopotential([ds_sfc, ds_pl])
    merged = xr.merge(disamb, compat="override")
    assert "surface_geopotential" in merged.data_vars
    assert "geopotential" in merged.data_vars
    assert "level" in merged["geopotential"].dims
    assert "level" not in merged["surface_geopotential"].dims

    zarr_path = tmp_path / "2024.zarr"
    small_ds = xr.Dataset(
        {"2m_temperature": (("time", "lat", "lon"), np.full((24, 2, 2), 21.0, dtype=np.float32))},
        coords={
            "time": pd.date_range("2024-01-01 00:00", periods=24, freq="1h"),
            "lat": [-0.85, -0.5],
            "lon": [36.5, 37.0],
        },
    )
    atomic_write_zarr(small_ds, zarr_path, zarr_format=3, consolidated=False)
    ext = ERA5Extractor(output_dir=tmp_path, use_google_arco=True, use_legacy=False)
    seen_calls: List[Any] = []

    def _fake_arco(**kwargs: Any) -> xr.Dataset:
        seen_calls.append(kwargs["bbox"])
        ts = pd.date_range("2024-01-01 00:00", periods=24, freq="1h")
        return xr.Dataset(
            {"2m_temperature": (("time", "lat", "lon"), np.full((len(ts), 2, 2), 22.0, dtype=np.float32))},
            coords={"time": ts, "lat": [-1.0, -0.5], "lon": [36.5, 37.0]},
        )

    with patch.object(ext, "_extract_google_arco_slice", side_effect=_fake_arco):
        ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-01",
            bbox=SpatialBoundingBox(lat_min=-1.0, lat_max=-0.5, lon_min=36.5, lon_max=37.0),
            variables=["2m_temperature"],
            save_zarr=True,
            zarr_name="2024.zarr",
            resume=True,
            show_progress=False,
        )
    assert len(seen_calls) == 1


def test_imerg_requested_variables_and_daily_transition(tmp_path: Path) -> None:
    """Verify IMERGResult forwards requested_variables and daily product skips HH transition."""
    zarr_dir = tmp_path / "zarr"
    zarr_dir.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {
            "precipitationCal": (("time", "lat", "lon"), np.ones((2, 1, 1), dtype=np.float32)),
            "randomError": (("time", "lat", "lon"), np.zeros((2, 1, 1), dtype=np.float32)),
        },
        coords={"time": pd.date_range("2024-01-01", periods=2, freq="30min"), "lat": [0.0], "lon": [36.0]},
    )
    atomic_write_zarr(ds, zarr_dir / "2024.zarr", zarr_format=3, consolidated=False)
    res = IMERGResult(
        start_date=pd.Timestamp("2024-01-01 00:00:00"),
        end_date=pd.Timestamp("2024-01-01 23:59:59"),
        bbox=SpatialBoundingBox(lat_min=-1.0, lat_max=1.0, lon_min=35.0, lon_max=37.0),
        dataset_name="GPM_3IMERGHH",
        raw_dir=tmp_path / "raw",
        zarr_dir=zarr_dir,
        zarr_stores=[str(zarr_dir / "2024.zarr")],
        requested_variables=["precipitationCal"],
    )
    opened = res.open()
    assert list(opened.data_vars) == ["precipitationCal"]
    opened.close()

    searched_short_names: List[str] = []
    fake_ea = types.ModuleType("earthaccess")

    def _search_data(short_name: str, **kwargs: Any) -> List[Any]:
        searched_short_names.append(short_name)
        return []

    fake_ea.login = lambda **kwargs: types.SimpleNamespace(authenticated=True)  # type: ignore[attr-defined]
    fake_ea.search_data = _search_data  # type: ignore[attr-defined]
    fake_ea.download = lambda *a, **kw: []  # type: ignore[attr-defined]

    ext = IMERGExtractor(output_dir=tmp_path, dataset_name="GPM_3IMERGDF")
    with patch.dict("sys.modules", {"earthaccess": fake_ea}), patch(
        "masharikiweather.extract.apis.credentials.CredentialsManager.get_earthdata_credentials",
        return_value={"username": "u", "password": "p", "token": "t"},
    ):
        ext.extract(
            start_date="2025-11-01",
            end_date="2025-11-02",
            bbox=SpatialBoundingBox(lat_min=-1.0, lat_max=0.0, lon_min=36.0, lon_max=37.0),
            convert_to_zarr=False,
            show_progress=False,
        )
    assert searched_short_names == ["GPM_3IMERGDF"]


def test_ghcn_qc_pagination_defaults_and_metadata_merge(tmp_path: Path) -> None:
    """Verify GHCN hourly QC isolation, min_count=1, S3 pagination, hourly defaults, and metadata merge."""
    raw = pd.DataFrame(
        {
            "temperature": [22.0, -5.0],
            "dew_point_temperature": [9999.0, 12.0],
            "wind_direction": [350.0, 10.0],
        }
    )
    cleaned = clean_hourly_dataframe(raw)
    assert float(cleaned.loc[0, "temperature"]) == pytest.approx(22.0)
    assert pd.isna(cleaned.loc[0, "dew_point_temperature"])
    assert pd.isna(cleaned.loc[1, "temperature"])

    long_df = pd.DataFrame(
        {
            "time": [
                pd.Timestamp("2024-01-01 00:00"),
                pd.Timestamp("2024-01-01 00:00"),
                pd.Timestamp("2024-01-01 00:00"),
                pd.Timestamp("2024-01-01 00:00"),
            ],
            "station": ["S1", "S1", "S1", "S1"],
            "variable": ["precipitation", "precipitation", "wind_direction", "wind_direction"],
            "observation": [np.nan, np.nan, 355.0, 5.0],
        }
    )
    deduped = _deduplicate_long_observations(long_df)
    pr_val = float(deduped.loc[deduped["variable"] == "precipitation", "observation"].iloc[0])
    wd_val = float(deduped.loc[deduped["variable"] == "wind_direction", "observation"].iloc[0])
    assert np.isnan(pr_val)
    assert (wd_val < 1.0) or (wd_val > 359.0)

    page1 = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<IsTruncated>true</IsTruncated>"
        b"<NextContinuationToken>tok+1</NextContinuationToken>"
        b"<Contents><Key>p/a.parquet</Key></Contents>"
        b"</ListBucketResult>"
    )
    page2 = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<IsTruncated>false</IsTruncated>"
        b"<Contents><Key>p/b.parquet</Key></Contents>"
        b"</ListBucketResult>"
    )
    with patch("masharikiweather.extract.apis.ghcnd.http_get_bytes", side_effect=[page1, page2]) as mock_get:
        keys = _list_s3_prefix_keys("bucket", "p/")
    assert keys == ["p/a.parquet", "p/b.parquet"]
    assert "continuation-token=tok%2B1" in mock_get.call_args_list[1].args[0]

    hr_ext = GHCNExtractor(output_dir=tmp_path, resolution="hourly")
    captured_vars: List[Any] = []
    orig_est = hr_ext.estimate_extraction

    def _spy_est(**kw: Any) -> Any:
        captured_vars.append(kw.get("variables"))
        return orig_est(**kw)

    with patch.object(hr_ext, "estimate_extraction", side_effect=_spy_est):
        hr_ext.extract(start_date="2024-01-01", end_date="2024-01-02", stations=["KE000063740"], dry_run=True)
    assert "temperature" in captured_vars[0]
    assert "t2m_max" not in captured_vars[0]

    ext_d = GHCNExtractor(output_dir=tmp_path, resolution="daily")
    ext_h = GHCNExtractor(output_dir=tmp_path, resolution="hourly")
    ext_d.generate_metadata_catalogs(
        stations_df=pd.DataFrame([{"station_id": "D1", "name": "Daily", "latitude": -1.0, "longitude": 36.0, "elevation": 1600.0}])
    )
    ext_h.generate_metadata_catalogs(
        stations_df=pd.DataFrame([{"station_id": "H1", "name": "Hourly", "latitude": -1.1, "longitude": 36.1, "elevation": 1650.0}])
    )
    inst_df = pd.read_parquet(tmp_path / "metadata" / "installation.parquet")
    ids = set(inst_df.index.astype(str)) | set(inst_df.get("station_id", pd.Series(dtype=str)).astype(str))
    assert "D1" in ids and "H1" in ids

    hr_meta_dir = tmp_path / "hr_gen_meta"
    hr_meta_ext = GHCNExtractor(output_dir=hr_meta_dir, resolution="hourly")

    async def _fake_fetch(**kw: Any) -> pd.DataFrame:
        assert "generate_metadata" not in kw
        return pd.DataFrame(
            {
                "time": [pd.Timestamp("2024-01-01 00:00")],
                "lat": [-1.28],
                "lon": [36.82],
                "elev": [1624.0],
                "station": ["KE000063740"],
                "station_id": ["KE000063740"],
                "variable": ["temperature"],
                "observation": [21.5],
                "lat_lon": ["-1.28,36.82"],
            }
        )

    meta_sample = pd.DataFrame(
        [{"station_id": "KE000063740", "name": "Nairobi", "latitude": -1.28, "longitude": 36.82, "elevation": 1624.0}]
    )
    with patch("masharikiweather.extract.apis.ghcnd.GHCNHourly._fetch", side_effect=_fake_fetch), patch(
        "masharikiweather.extract.apis.ghcnd.GHCNHourly.get_stations", return_value=meta_sample
    ):
        res_hr_pq = hr_meta_ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-01",
            stations=["KE000063740"],
            generate_metadata=True,
            save_parquet=True,
            show_progress=False,
        )
    assert isinstance(res_hr_pq, Path) and res_hr_pq.exists()
    assert (hr_meta_dir / "metadata" / "installation.parquet").exists()


def test_resilience_dagster_and_auxiliary_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify peer key isolation, stream_merge_parquet path safety, mixed Dagster cadence, and aux fixes."""
    c_sp = ExtractionCache(tmp_path / "peer", source="cds", request_params={"start_date": "2024-01-01", "end_date": "2024-01-02", "save_parquet": True})
    c_sp.save_bytes("item", b"abc")
    c_nos = ExtractionCache(tmp_path / "peer", source="cds", request_params={"start_date": "2024-01-01", "end_date": "2024-01-02", "save_parquet": False})
    assert c_nos.is_done("item") is False

    pq_dir = tmp_path / "pq_rel"
    pq_dir.mkdir(parents=True, exist_ok=True)
    out_file = pq_dir / "merged.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(out_file)
    other = pq_dir / "other.parquet"
    pd.DataFrame({"a": [2]}).to_parquet(other)
    monkeypatch.chdir(pq_dir)
    res_p = stream_merge_parquet([Path("merged.parquet"), Path("other.parquet")], out_file, delete_inputs=True)
    assert res_p.exists()
    assert not other.exists()
    assert len(pd.read_parquet(res_p)) == 2

    monthly_p = dg.MonthlyPartitionsDefinition(start_date="2024-01-01")
    yearly_p = dg.TimeWindowPartitionsDefinition(start=pd.Timestamp("2024-01-01").to_pydatetime(), cron_schedule="0 0 1 1 *", fmt="%Y-%m-%d")

    @dg.asset(key=dg.AssetKey(["gridded", "m_asset"]), partitions_def=monthly_p)
    def _m_asset(context) -> str:  # type: ignore[no-untyped-def]
        return context.partition_key

    @dg.asset(key=dg.AssetKey(["obs", "y_asset"]), partitions_def=yearly_p)
    def _y_asset(context) -> str:  # type: ignore[no-untyped-def]
        return context.partition_key

    dag_res = materialize_extraction(
        assets=[_m_asset, _y_asset],
        partition_keys=["2024-01-01"],
        root_dir=tmp_path / "dag_mixed",
        show_progress=False,
    )
    assert len(dag_res) == 2 and all(r.success for r in dag_res)

    def _power_mock(url: str, params: Optional[Dict[str, Any]] = None, **kwargs: Any) -> bytes:
        return json.dumps({"properties": {"parameter": {"PS": {"2024010100": 83.0}}}}).encode("utf-8")

    m2 = MERRA2(cache_dir=tmp_path / "m2", rate_limit_delay=0.0)
    monkeypatch.setattr(MERRA2, "_has_earthdata_auth", property(lambda self: False))
    monkeypatch.setattr("masharikiweather.extract.apis.reanalysis.merra2.http_get_bytes", _power_mock)
    df_ps = m2.extract(lat=-1.28, lon=36.82, start_date="2024-01-01", end_date="2024-01-01", variables=["ps"])
    assert float(df_ps.iloc[0, 0]) == pytest.approx(830.0)

    monkeypatch.setenv("MW_ALLOW_SYNTHETIC_FALLBACK", "1")
    recorded_landsaf_urls: List[str] = []

    def _ls_mock(url: str, **kwargs: Any) -> bytes:
        recorded_landsaf_urls.append(url)
        return json.dumps(
            {
                "hourly": {
                    "time": ["2024-01-01T12:00:00Z"],
                    "shortwave_radiation": [0.0],
                    "temperature_2m": [0.0],
                    "cloud_cover": [0.0],
                }
            }
        ).encode("utf-8")

    monkeypatch.setattr(landsaf_mod, "http_get_bytes", _ls_mock)
    ls = LANDSAF(cache_dir=tmp_path / "ls", rate_limit_delay=0.0)
    df_ls = ls.extract(lat=0.0, lon=36.0, start_date="2024-01-01", end_date="2024-01-01", variables=["lst"], frequency="1h")
    assert "archive-api.open-meteo.com" in recorded_landsaf_urls[0]
    assert float(df_ls.loc[pd.Timestamp("2024-01-01 12:00:00"), "lst"]) == pytest.approx(-2.5, abs=0.05)

    def _trop_mock(url: str, **kwargs: Any) -> bytes:
        return json.dumps(
            {
                "hourly": {
                    "time": ["2024-01-01T11:00:00Z"],
                    "nitrogen_dioxide": [0.0],
                    "carbon_monoxide": [0.0],
                    "sulphur_dioxide": [0.0],
                    "ozone": [0.0],
                    "aerosol_optical_depth": [0.0],
                    "dust": [0.0],
                }
            }
        ).encode("utf-8")

    monkeypatch.setattr("masharikiweather.extract.apis.satellite.tropomi.http_get_bytes", _trop_mock)
    tr = TROPOMI(cache_dir=tmp_path / "tr", rate_limit_delay=0.0)
    df_tr = tr.extract(lat=0.0, lon=36.0, start_date="2024-01-01", end_date="2024-01-01", variables=["absorbing_aerosol_index"])
    assert float(df_tr.iloc[0, 0]) == pytest.approx(-0.15)

    def _pv_mock(url: str, **kwargs: Any) -> bytes:
        return json.dumps(
            {
                "outputs": {
                    "hourly": [
                        {"time": "20200101:0810", "G(i)": 500.0, "T2m": None},
                    ]
                }
            }
        ).encode("utf-8")

    monkeypatch.setattr("masharikiweather.extract.apis.satellite.pvgis.http_get_bytes", _pv_mock)
    pv = PVGIS(cache_dir=tmp_path / "pv", rate_limit_delay=0.0)
    df_pv = pv.extract(lat=-1.28, lon=36.82, start_date="2020-01-01", end_date="2020-01-01", variables=["ghi", "t2m"])
    assert "ghi" in df_pv.columns and "t2m" not in df_pv.columns


def test_imerg_hdf5_reference_attr_stripping_and_tahmo_live_units(tmp_path: Path) -> None:
    """Verify IMERG strips HDF5 Reference DIMENSION_LIST attrs for Zarr v3 and TAHMO converts kPa, rh fraction, and ra."""
    h5py = pytest.importorskip("h5py")

    h5_path = tmp_path / "imerg_with_refs.HDF5"
    with h5py.File(h5_path, "w") as f:
        grp = f.create_group("Grid")
        t_ds = grp.create_dataset("time", data=np.array([1388534400], dtype=np.int64))
        t_ds.attrs["units"] = np.bytes_("seconds since 1980-01-06 00:00:00Z")
        t_ds.attrs["calendar"] = np.bytes_("proleptic_gregorian")
        lat_ds = grp.create_dataset("lat", data=np.array([-1.45, -1.35], dtype=np.float64))
        lon_ds = grp.create_dataset("lon", data=np.array([36.55, 36.65], dtype=np.float64))
        t_ds.make_scale("time")
        lon_ds.make_scale("lon")
        lat_ds.make_scale("lat")

        p_ds = grp.create_dataset(
            "precipitation",
            data=np.full((1, 2, 2), 2.0, dtype=np.float32),
        )
        p_ds.dims[0].attach_scale(t_ds)
        p_ds.dims[1].attach_scale(lon_ds)
        p_ds.dims[2].attach_scale(lat_ds)
        p_ds.attrs["units"] = np.bytes_("mm/hr")
        p_ds.attrs["Units"] = np.bytes_("mm/hr")
        p_ds.attrs["_FillValue"] = np.float32(-9999.9)

    ds_one = _read_hdf5_granule(
        h5_path,
        bbox=SpatialBoundingBox(lat_min=-1.5, lat_max=-1.0, lon_min=36.0, lon_max=37.0),
        variables=["total_precipitation"],
        harmonize=True,
        step_seconds=1800.0,
    )
    tp_attrs = ds_one["total_precipitation"].attrs
    assert "DIMENSION_LIST" not in tp_attrs
    assert "Units" not in tp_attrs
    assert tp_attrs.get("units") == "mm"
    json.dumps(tp_attrs)

    zarr_out = tmp_path / "imerg_ref_clean.zarr"
    atomic_write_zarr(ds_one.chunk({"time": 1}), zarr_out, mode="w", zarr_format=3, consolidated=False)
    with xr.open_zarr(zarr_out) as reopened:
        np.testing.assert_allclose(reopened["total_precipitation"].values, 1.0, rtol=1e-5)

    idx = pd.date_range("2024-01-01 00:00", periods=2, freq="5min")
    raw_df = pd.DataFrame(
        {
            "ap": [82.4, 82.5],
            "lp": [82.1, 82.2],
            "lp_logger": [82.1, 82.2],
            "vp": [1.5, 1.6],
            "rh": [0.53, 0.85],
            "ra": [200.0, 400.0],
        },
        index=idx,
    )
    harm_flux = TAHMOExtractor._harmonize_station_units(raw_df, integrate_radiation=False)
    np.testing.assert_allclose(harm_flux["ap"].to_numpy(), [82400.0, 82500.0], rtol=1e-5)
    np.testing.assert_allclose(harm_flux["lp"].to_numpy(), [82100.0, 82200.0], rtol=1e-5)
    np.testing.assert_allclose(harm_flux["lp_logger"].to_numpy(), [82100.0, 82200.0], rtol=1e-5)
    np.testing.assert_allclose(harm_flux["vp"].to_numpy(), [1500.0, 1600.0], rtol=1e-5)
    np.testing.assert_allclose(harm_flux["rh"].to_numpy(), [53.0, 85.0], rtol=1e-5)
    np.testing.assert_allclose(harm_flux["ra"].to_numpy(), [200.0, 400.0], rtol=1e-5)

    harm_energy = TAHMOExtractor._harmonize_station_units(raw_df, integrate_radiation=True)
    np.testing.assert_allclose(harm_energy["ra"].to_numpy(), [200.0 * 300.0, 400.0 * 300.0], rtol=1e-5)
