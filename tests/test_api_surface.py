"""
Public API surface and deprecation shim tests.

Verifies:
- Deleted legacy aliases, duplicated helpers, and redundant wrapper shims are absent
  from their defining modules and from masharikiweather.extract.apis.
- masharikiweather.extract.apis.__all__ matches _LAZY_MODULE_MAPPING exactly and all
  exported symbols resolve cleanly.
- Canonical public API methods and constants remain present and intact.
- Retained 1-release deprecation shims emit DeprecationWarning and delegate faithfully.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import pytest

import masharikiweather
import masharikiweather.dataset as dataset_mod
import masharikiweather.extract as extract_mod
import masharikiweather.extract.apis as apis_mod
import masharikiweather.extract.apis.dagster_assets as dagster_assets_mod
import masharikiweather.extract.apis.reanalysis as reanalysis_mod
import masharikiweather.extract.apis.reanalysis.cams as cams_mod
import masharikiweather.extract.apis.reanalysis.common as reanalysis_common
import masharikiweather.extract.apis.reanalysis.merra2 as merra2_mod
import masharikiweather.extract.apis.reanalysis.open_meteo as open_meteo_mod
import masharikiweather.extract.apis.satellite as satellite_mod
import masharikiweather.extract.apis.satellite.common as satellite_common
import masharikiweather.extract.apis.satellite.landsaf as landsaf_mod
import masharikiweather.extract.apis.satellite.nasa_power as nasa_power_mod
import masharikiweather.extract.apis.satellite.pvgis as pvgis_mod
import masharikiweather.extract.apis.satellite.sarah3 as sarah3_mod
import masharikiweather.extract.apis.satellite.tropomi as tropomi_mod
from masharikiweather.dataset import MasharikiWeatherDataset
from masharikiweather.extract.apis.reanalysis import CAMS, OpenMeteo, ReanalysisExtractor
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.satellite import PVGIS, NASAPower, SatelliteExtractor


def test_trimmed_public_api_and_no_duplicate_helpers() -> None:
    """
    Verify deleted legacy symbols are removed across modules, extract.apis.__all__
    matches _LAZY_MODULE_MAPPING exactly, and canonical public API symbols resolve.
    """
    deleted_point_wrapper_symbols: Tuple[str, ...] = (
        "CAMSWrapper",
        "MERRA2Wrapper",
        "OpenMeteoWrapper",
        "NASAPowerWrapper",
        "PVGISWrapper",
        "SARAH3Wrapper",
        "LANDSAFWrapper",
        "TROPOMIWrapper",
        "NasaPower",
        "Landsaf",
        "simulate_pvgis_pv",
        "get_cams_data",
        "get_merra2_data",
        "get_open_meteo_data",
        "get_nasa_power_data",
        "get_pvgis_data",
        "get_sarah3_data",
        "get_landsaf_data",
        "get_tropomi_data",
        "query_cams",
        "query_merra2",
        "query_open_meteo",
        "query_nasa_power",
        "query_pvgis",
        "query_sarah3",
        "query_landsaf",
        "query_tropomi",
    )

    module_symbol_checks: List[Tuple[Any, Tuple[str, ...]]] = [
        (apis_mod, deleted_point_wrapper_symbols),
        (extract_mod, deleted_point_wrapper_symbols),
        (
            reanalysis_mod,
            (
                "CAMSWrapper",
                "MERRA2Wrapper",
                "OpenMeteoWrapper",
                "get_cams_data",
                "get_merra2_data",
                "get_open_meteo_data",
                "query_cams",
                "query_merra2",
                "query_open_meteo",
            ),
        ),
        (
            satellite_mod,
            (
                "NASAPowerWrapper",
                "PVGISWrapper",
                "SARAH3Wrapper",
                "LANDSAFWrapper",
                "TROPOMIWrapper",
                "NasaPower",
                "Landsaf",
                "simulate_pvgis_pv",
                "get_nasa_power_data",
                "get_pvgis_data",
                "get_sarah3_data",
                "get_landsaf_data",
                "get_tropomi_data",
                "query_nasa_power",
                "query_pvgis",
                "query_sarah3",
                "query_landsaf",
                "query_tropomi",
            ),
        ),
        (cams_mod, ("CAMSWrapper", "get_cams_data", "query_cams")),
        (merra2_mod, ("MERRA2Wrapper", "get_merra2_data", "query_merra2")),
        (open_meteo_mod, ("OpenMeteoWrapper", "get_open_meteo_data", "query_open_meteo")),
        (nasa_power_mod, ("NASAPowerWrapper", "NasaPower", "get_nasa_power_data", "query_nasa_power")),
        (pvgis_mod, ("PVGISWrapper", "simulate_pvgis_pv", "get_pvgis_data", "query_pvgis")),
        (sarah3_mod, ("SARAH3Wrapper", "get_sarah3_data", "query_sarah3")),
        (landsaf_mod, ("LANDSAFWrapper", "Landsaf", "get_landsaf_data", "query_landsaf")),
        (tropomi_mod, ("TROPOMIWrapper", "get_tropomi_data", "query_tropomi")),
        (
            dagster_assets_mod,
            ("decode_cds_insitu_dataframe", "write_station_metadata_parquets"),
        ),
        (
            apis_mod,
            (
                "decode_cds_insitu_dataframe",
                "write_station_metadata_parquets",
                "GHCN",
                "get_stations",
                "get_african_stations",
                "parse_cds_insitu_dataset",
            ),
        ),
        (
            reanalysis_common,
            ("_safe_request", "_BaseDatasetWrapper", "_parse_date", "_normalize_locations"),
        ),
        (
            satellite_common,
            ("_safe_request", "_BaseDatasetWrapper", "_parse_date", "_normalize_locations"),
        ),
    ]

    for target_mod, forbidden in module_symbol_checks:
        for sym in forbidden:
            assert not hasattr(target_mod, sym), (
                f"Deleted symbol {sym!r} is still exposed on {target_mod.__name__}"
            )
            if hasattr(target_mod, "__all__"):
                assert sym not in target_mod.__all__, (
                    f"Deleted symbol {sym!r} is still listed in {target_mod.__name__}.__all__"
                )

    # Deleted methods on canonical classes
    assert not hasattr(CAMS, "fetch_solar_point")
    assert not hasattr(MasharikiWeatherDataset, "load_gridded_data")
    assert not hasattr(MasharikiWeatherDataset, "get_stations_metadata")

    # Verify extract.apis.__all__ matches _LAZY_MODULE_MAPPING with zero duplicates
    all_exports = apis_mod.__all__
    assert len(all_exports) == len(set(all_exports)), "Duplicate entries found in extract.apis.__all__"
    assert sorted(all_exports) == sorted(apis_mod._LAZY_MODULE_MAPPING.keys())

    # Verify every exported name on extract.apis resolves cleanly
    for name in all_exports:
        resolved = getattr(apis_mod, name)
        assert resolved is not None, f"Exported symbol {name!r} resolved to None"

    # Verify every exported name on extract resolves cleanly
    for name in extract_mod.__all__:
        resolved = getattr(extract_mod, name)
        assert resolved is not None, f"extract.{name!r} resolved to None"

    # Verify canonical public methods and symbols exist
    import masharikiweather.extract.pipelines as pipelines_mod

    assert callable(getattr(MasharikiWeatherDataset, "get_source_observations", None))
    assert callable(getattr(MasharikiWeatherDataset, "load_gridded_datasets", None))
    assert callable(getattr(masharikiweather, "extract_stations", None))
    assert callable(getattr(masharikiweather, "extract_gridded", None))
    assert masharikiweather.extract_stations is pipelines_mod.extract_stations
    assert masharikiweather.extract_gridded is pipelines_mod.extract_gridded
    assert not hasattr(dataset_mod, "extract_stations")
    assert not hasattr(dataset_mod, "extract_gridded")

    for canonical_api_sym in (
        "build_mashariki_definitions",
        "ASSET_KEY_TAHMO",
        "ASSET_KEY_GHCN",
        "ASSET_KEY_CDS_INSITU",
        "ASSET_KEY_ERA5",
        "ASSET_KEY_IMERG",
        "SourceRegistry",
        "PathResolver",
    ):
        assert hasattr(apis_mod, canonical_api_sym), f"Missing canonical export {canonical_api_sym!r}"
        assert getattr(apis_mod, canonical_api_sym) is not None


def test_deprecation_shims_emit_warnings_and_delegate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify all retained 1-release deprecation shims emit DeprecationWarning and
    delegate faithfully to their canonical replacements.
    """
    import masharikiweather.extract.pipelines as pipelines_mod

    # 1. pull_station_data -> extract_stations
    station_calls: List[Dict[str, Any]] = []
    sentinel_station_df = pd.DataFrame({"time": [pd.Timestamp("2023-01-01")], "2m_temperature": [22.0]})

    def _mock_extract_stations(**kwargs: Any) -> pd.DataFrame:
        station_calls.append(dict(kwargs))
        return sentinel_station_df

    monkeypatch.setattr(pipelines_mod, "extract_stations", _mock_extract_stations)
    with pytest.warns(DeprecationWarning, match="0.4.0"):
        res_station = pipelines_mod.pull_station_data(
            source="tahmo",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path / "stations",
            save_parquet=False,
        )
    assert res_station is sentinel_station_df
    assert len(station_calls) == 1
    assert station_calls[0]["source"] == "tahmo"
    assert station_calls[0]["save_parquet"] is False

    # 2. pull_gridded_data -> extract_gridded
    gridded_calls: List[Dict[str, Any]] = []
    sentinel_gridded_path = tmp_path / "gridded" / "2023.zarr"

    def _mock_extract_gridded(**kwargs: Any) -> Path:
        gridded_calls.append(dict(kwargs))
        return sentinel_gridded_path

    monkeypatch.setattr(pipelines_mod, "extract_gridded", _mock_extract_gridded)
    with pytest.warns(DeprecationWarning, match="0.4.0"):
        res_gridded = pipelines_mod.pull_gridded_data(
            source="era5",
            start_date="2023-01-01",
            end_date="2023-01-02",
            output_dir=tmp_path / "gridded",
            save_zarr=True,
        )
    assert res_gridded == sentinel_gridded_path
    assert len(gridded_calls) == 1
    assert gridded_calls[0]["source"] == "era5"
    assert gridded_calls[0]["save_zarr"] is True

    # 3. MasharikiWeatherDataset.download_gridded_datasets -> _download_hf_gridded_datasets
    bare_ds = MasharikiWeatherDataset.__new__(MasharikiWeatherDataset)
    download_calls: List[Dict[str, Any]] = []

    def _mock_download_hf(
        groups: List[str],
        years: Any = None,
        force: bool = False,
        optimize: bool = False,
        swap: Any = None,
        num_workers: int = 16,
    ) -> None:
        download_calls.append(
            {
                "groups": groups,
                "years": years,
                "force": force,
                "optimize": optimize,
                "swap": swap,
                "num_workers": num_workers,
            }
        )

    monkeypatch.setattr(bare_ds, "_download_hf_gridded_datasets", _mock_download_hf)
    with pytest.warns(DeprecationWarning, match=r"0\.4\.0.*load_gridded_datasets"):
        bare_ds.download_gridded_datasets(
            groups=["era5_sl"],
            years=[2023],
            force=True,
            optimize=True,
            num_workers=4,
        )
    assert download_calls == [
        {
            "groups": ["era5_sl"],
            "years": [2023],
            "force": True,
            "optimize": True,
            "swap": None,
            "num_workers": 4,
        }
    ]

    # 4. ReanalysisExtractor -> SourceRegistry.create_extractor(...).extract(...)
    reanalysis_registry_calls: List[Tuple[str, Dict[str, Any]]] = []
    sentinel_reanalysis_df = pd.DataFrame(
        {"temperature_2m": [21.5]},
        index=pd.DatetimeIndex([pd.Timestamp("2023-01-01 00:00:00")], name="time"),
    )

    class _DummyExtractor:
        def __init__(self, source: str, out_df: pd.DataFrame) -> None:
            self.source = source
            self.out_df = out_df
            self.extract_calls: List[Dict[str, Any]] = []

        def extract(self, **kwargs: Any) -> pd.DataFrame:
            self.extract_calls.append(dict(kwargs))
            return self.out_df

    dummy_reanalysis = _DummyExtractor("open_meteo", sentinel_reanalysis_df)

    def _mock_create_reanalysis(source: str, **kwargs: Any) -> _DummyExtractor:
        reanalysis_registry_calls.append((source, dict(kwargs)))
        return dummy_reanalysis

    monkeypatch.setattr(SourceRegistry, "create_extractor", staticmethod(_mock_create_reanalysis))
    with pytest.warns(DeprecationWarning, match="0.4.0"):
        rean_shim = ReanalysisExtractor(output_dir=tmp_path / "rean_shim", source="open_meteo")
    rean_df = rean_shim.extract(
        start_date="2023-01-01",
        end_date="2023-01-01",
        locations=[{"name": "nairobi", "lat": -1.286, "lon": 36.817}],
        variables="temperature_2m",
        save_parquet=False,
    )
    assert rean_df is sentinel_reanalysis_df
    assert reanalysis_registry_calls and reanalysis_registry_calls[0][0] == "open_meteo"
    assert len(dummy_reanalysis.extract_calls) == 1
    assert dummy_reanalysis.extract_calls[0]["variables"] == ["temperature_2m"]

    # 5. SatelliteExtractor -> SourceRegistry.create_extractor(...).extract(...)
    sat_registry_calls: List[Tuple[str, Dict[str, Any]]] = []
    sentinel_sat_df = pd.DataFrame(
        {"ghi": [550.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2020-01-01 09:00:00")], name="time"),
    )
    dummy_sat = _DummyExtractor("pvgis", sentinel_sat_df)

    def _mock_create_sat(source: str, **kwargs: Any) -> _DummyExtractor:
        sat_registry_calls.append((source, dict(kwargs)))
        return dummy_sat

    monkeypatch.setattr(SourceRegistry, "create_extractor", staticmethod(_mock_create_sat))
    with pytest.warns(DeprecationWarning, match="0.4.0"):
        sat_shim = SatelliteExtractor(output_dir=tmp_path / "sat_shim", source="pvgis")
    sat_df = sat_shim.extract(
        start_date="2020-01-01",
        end_date="2020-01-02",
        locations=[{"name": "nairobi", "lat": -1.286, "lon": 36.817}],
        variables=["ghi"],
        save_parquet=False,
    )
    assert sat_df is sentinel_sat_df
    assert sat_registry_calls and sat_registry_calls[0][0] == "pvgis"
    assert len(dummy_sat.extract_calls) == 1
    assert dummy_sat.extract_calls[0]["variables"] == ["ghi"]

    # 6. .query() on BasePointAPIWrapper subclasses delegates to .extract()
    for cls, var_name in (
        (OpenMeteo, "temperature_2m"),
        (NASAPower, "ghi"),
        (CAMS, "pm2_5"),
        (PVGIS, "ghi"),
    ):
        inst = cls(cache_dir=tmp_path / f"query_{cls.__name__}", rate_limit_delay=0.0)
        captured: List[Dict[str, Any]] = []
        expected = pd.DataFrame(
            {var_name: [1.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2024-01-01 00:00:00")], name="time"),
        )

        def _fake_extract(
            *args: Any,
            _captured: List[Dict[str, Any]] = captured,
            _expected: pd.DataFrame = expected,
            **kwargs: Any,
        ) -> pd.DataFrame:
            _captured.append(dict(kwargs))
            return _expected

        monkeypatch.setattr(inst, "extract", _fake_extract)
        with pytest.warns(DeprecationWarning, match=r"query\(\) is deprecated.*extract\(\)"):
            out = inst.query(lat=-1.286, lon=36.817, variables=[var_name])
        assert out is expected
        assert captured == [{"lat": -1.286, "lon": 36.817, "variables": [var_name]}]
