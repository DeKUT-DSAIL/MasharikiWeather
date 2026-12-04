"""
Test suite for TAHMO metadata scoping, station lifecycle timestamps, dynamic sensor counts,
33-variable catalog CF compliance, and instantiation-time topography enrichment.

Scientific Mandates:
- No emojis in code or test files.
- Full type annotations on helper fixtures and test functions.
- No hardcoded local paths; use pytest tmp_path fixture.
- Deterministic synthetic fixtures with network isolation.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from masharikiweather.dataset import (
    CANONICAL_VARIABLE_METADATA,
    MasharikiWeatherDataset,
    canonicalize_variable_name,
)
from masharikiweather.extract.apis.base import EAST_AFRICA_BBOX, KENYA_BBOX, BaseStationExtractor
from masharikiweather.extract.apis.credentials import CredentialsError
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.resilience import ExtractionCache
from masharikiweather.extract.apis.tahmo import (
    DEFAULT_TAHMO_PARAMETERS,
    SENSOR_COL_PATTERN,
    TAHMO_CANONICAL_TO_SHORT,
    TAHMO_SHORT_TO_CANONICAL,
    TAHMO_SPEC,
    TAHMOExtractor,
    _build_tahmo_source_spec,
    _get_tahmo_aggregation,
    _split_sensor_column,
    _to_utc_naive_series,
    canonicalize_tahmo_variable,
    tahmo_canonical_to_short,
)
from masharikiweather.extract.apis.units import get_aggregation_method, resolve_variable_spec

EXPECTED_33_TAHMO_CODES: List[str] = [
    "ap", "cp", "dw", "ec", "ew", "ht", "lb", "ld", "le", "lp",
    "lt", "mp", "pd", "pr", "pt", "pw", "rh", "rn", "sd", "sm",
    "sr", "tc", "td", "te", "tp", "uv", "vp", "wd", "wg", "wl",
    "wq", "ws", "wv",
]

VALID_PHYSICAL_TYPES: Set[str] = {
    "PHYSICAL",
    "PRECIPITATION",
    "HYDROLOGICAL",
    "RADIATION",
    "ELECTRICAL",
    "DIAGNOSTIC",
}


def _create_synthetic_topography_zarr(topo_path: Path) -> Path:
    """
    Create a synthetic multi-scale topography Zarr dataset.

    Mathematical docstring:
        Spatial dimensions: (lat: 10, lon: 10).
        Variables: dem, Slope, Aspect, TPI_2000M, TPI_10000M, STD_2000M,
                   SN_DERIVATIVE, WE_DERIVATIVE, Aspect_sin, Aspect_cos.

    Args:
        topo_path: Path to target .zarr directory.

    Returns:
        Path to written Zarr directory.
    """
    lats = np.linspace(1.0, -2.0, 10, dtype=np.float32)
    lons = np.linspace(34.0, 38.0, 10, dtype=np.float32)
    topo_ds = xr.Dataset(
        data_vars={
            "dem": (["lat", "lon"], np.full((10, 10), 1680.0, dtype=np.float32)),
            "Slope": (["lat", "lon"], np.full((10, 10), 4.5, dtype=np.float32)),
            "Aspect": (["lat", "lon"], np.full((10, 10), 135.0, dtype=np.float32)),
            "TPI_2000M": (["lat", "lon"], np.full((10, 10), 12.0, dtype=np.float32)),
            "TPI_10000M": (["lat", "lon"], np.full((10, 10), 28.0, dtype=np.float32)),
            "STD_2000M": (["lat", "lon"], np.full((10, 10), 8.5, dtype=np.float32)),
            "SN_DERIVATIVE": (["lat", "lon"], np.full((10, 10), 0.05, dtype=np.float32)),
            "WE_DERIVATIVE": (["lat", "lon"], np.full((10, 10), -0.02, dtype=np.float32)),
            "Aspect_sin": (["lat", "lon"], np.full((10, 10), float(np.sin(np.radians(135.0))), dtype=np.float32)),
            "Aspect_cos": (["lat", "lon"], np.full((10, 10), float(np.cos(np.radians(135.0))), dtype=np.float32)),
        },
        coords={"lat": lats, "lon": lons},
    )
    topo_ds.to_zarr(topo_path, consolidated=True)
    return topo_path


class TestTahmoMetadata:
    """
    Comprehensive test suite for TAHMO metadata source scoping,
    non-null lifecycle timestamps, dynamic sensor count resolution, 33-variable CF catalog,
    and instantiation topography persistence.
    """

    def test_tahmo_source_scoping(self, tmp_path: Path) -> None:
        """
        Verify that instantiating MasharikiWeatherDataset(root_dir=tmp_dir, source_obs=['tahmo'])
        strictly scopes stations_table and parameters_table to TAHMO sources, excluding
        competing observational networks (such as GHCN or CDS In-Situ).

        Mathematical docstring:
            Input: Multi-network metadata registries containing N_tahmo=2 and N_ghcn=2 stations.
            Output: stations_table with shape (2, C_metadata) where network == 'tahmo' for all rows.
        """
        # 1. Source-specific directory structure test
        tahmo_meta = tmp_path / "obs" / "tahmo" / "metadata"
        ghcn_meta = tmp_path / "obs" / "ghcn" / "metadata"
        tahmo_meta.mkdir(parents=True)
        ghcn_meta.mkdir(parents=True)

        tahmo_stations = pd.DataFrame(
            {
                "latitude": [-1.28, -0.10],
                "longitude": [36.82, 34.75],
                "network": ["tahmo", "tahmo"],
                "elevation": [1680.0, 1131.0],
                "station_name": ["Nairobi Station", "Kisumu Station"],
                "country": ["KE", "KE"],
                "start_date": ["2018-01-01", "2019-05-01"],
                "end_date": ["2023-12-31", "2023-12-31"],
                "sensor_count": [4, 3],
            },
            index=pd.Index(["TA00001", "TA00002"], name="station_id"),
        )
        tahmo_stations.to_parquet(tahmo_meta / "installation.parquet")

        ghcn_stations = pd.DataFrame(
            {
                "latitude": [-0.5, 0.2],
                "longitude": [37.0, 35.5],
                "network": ["ghcn", "ghcn"],
                "elevation": [1500.0, 1200.0],
                "station_name": ["Nyeri Met", "Eldoret Met"],
                "country": ["KE", "KE"],
                "start_date": ["1980-01-01", "1990-01-01"],
                "end_date": ["2023-12-31", "2023-12-31"],
                "sensor_count": [1, 1],
            },
            index=pd.Index(["KE000063612", "KE000063624"], name="station_id"),
        )
        ghcn_stations.to_parquet(ghcn_meta / "installation.parquet")

        tahmo_params = pd.DataFrame(
            {
                "standard_name": ["surface_air_pressure", "air_temperature"],
                "units": ["hPa", "degC"],
                "physical_type": ["PHYSICAL", "PHYSICAL"],
                "network": ["tahmo", "tahmo"],
            },
            index=pd.Index(["surface_pressure", "2m_temperature"], name="parameter"),
        )
        tahmo_params.to_parquet(tahmo_meta / "parameters.parquet")

        ghcn_params = pd.DataFrame(
            {
                "standard_name": ["precipitation_flux"],
                "units": ["mm"],
                "physical_type": ["PRECIPITATION"],
                "network": ["ghcn"],
            },
            index=pd.Index(["prcp"], name="parameter"),
        )
        ghcn_params.to_parquet(ghcn_meta / "parameters.parquet")

        ds = MasharikiWeatherDataset(root_dir=tmp_path, source_obs=["tahmo"], use_hf=False)

        assert hasattr(ds, "stations_table")
        assert len(ds.stations_table) == 2
        assert "TA00001" in ds.stations_table.index
        assert "TA00002" in ds.stations_table.index
        assert "KE000063612" not in ds.stations_table.index
        assert "KE000063624" not in ds.stations_table.index
        assert (ds.stations_table["network"] == "tahmo").all()

        assert hasattr(ds, "parameters_table")
        # Parameter catalogs for TAHMO are expanded to the full 33-variable catalog
        assert len(ds.parameters_table) == 33
        assert "surface_pressure" in ds.parameters_table.index
        assert "2m_temperature" in ds.parameters_table.index
        assert "prcp" not in ds.parameters_table.index

    def test_tahmo_source_scoping_from_global_composite(self, tmp_path: Path) -> None:
        """
        Verify that when loading from a global metadata/installation.parquet containing
        mixed sources, source_obs=['tahmo'] correctly filters by network == 'tahmo'.
        """
        meta_dir = tmp_path / "metadata"
        meta_dir.mkdir(parents=True)

        composite_stations = pd.DataFrame(
            {
                "latitude": [-1.28, -0.5],
                "longitude": [36.82, 37.0],
                "network": ["tahmo", "ghcn"],
                "elevation": [1680.0, 1500.0],
                "station_name": ["TAHMO Station 1", "GHCN Station 1"],
                "start_date": ["2018-01-01", "1980-01-01"],
                "end_date": ["2023-12-31", "2023-12-31"],
                "sensor_count": [3, 1],
            },
            index=pd.Index(["TA00001", "KE000063612"], name="station_id"),
        )
        composite_stations.to_parquet(meta_dir / "installation.parquet")

        composite_params = pd.DataFrame(
            {
                "standard_name": ["surface_air_pressure", "precipitation_flux"],
                "network": ["tahmo", "ghcn"],
                "physical_type": ["PHYSICAL", "PRECIPITATION"],
            },
            index=pd.Index(["surface_pressure", "ghcn_prcp"], name="parameter"),
        )
        composite_params.to_parquet(meta_dir / "parameters.parquet")

        ds = MasharikiWeatherDataset(root_dir=tmp_path, source_obs=["tahmo"], use_hf=False)

        assert len(ds.stations_table) == 1
        assert "TA00001" in ds.stations_table.index
        assert "KE000063612" not in ds.stations_table.index
        assert (ds.stations_table["network"] == "tahmo").all()

        # Parameter catalogs for TAHMO are expanded to the full 33-variable catalog
        assert len(ds.parameters_table) == 33
        assert "surface_pressure" in ds.parameters_table.index
        assert "ghcn_prcp" not in ds.parameters_table.index

    def test_station_dates_no_nans(self, tmp_path: Path) -> None:
        """
        Verify that valid stations with observation records or asset metadata
        have non-null start_date and end_date timestamps, and start_date <= end_date.

        Mathematical docstring:
            Input: Station observations spanning t_min = 2023-01-01 02:00:00 to
                   t_max = 2023-01-01 08:00:00 UTC.
            Assertion:
                pd.notna(start_date) is True
                pd.notna(end_date) is True
                start_date <= end_date
        """
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        # 1. Observations on disk spanning 6 hours
        idx = pd.date_range("2023-01-01 02:00", periods=7, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([
            ("TA00001", "te_S001"),
            ("TA00001", "rh_S001"),
        ])
        obs_matrix = pd.DataFrame(22.5, index=idx, columns=cols)
        flat_obs = obs_matrix.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat_obs.to_parquet(obs_dir / "2023.parquet")

        # 2. Installation table with NaT for station 1 (derived from observations)
        #    and explicit asset metadata dates for station 2
        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28, -0.10],
                "longitude": [36.82, 34.75],
                "network": ["tahmo", "tahmo"],
                "elevation": [1680.0, 1131.0],
                "start_date": [pd.NaT, "2018-05-10 00:00:00"],
                "end_date": [pd.NaT, "2022-12-31 23:59:59"],
                "sensor_count": [1, 2],
            },
            index=pd.Index(["TA00001", "TA00002"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root_dir=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        # Verify TA00001 resolved start_date from observational data and dropped end_date/sensor_count/station_name
        r1 = ds.stations_table.loc["TA00001"]
        assert pd.notna(r1["start_date"]), "TA00001 start_date must not be NaN/NaT"
        assert pd.to_datetime(r1["start_date"]).strftime("%Y-%m-%d %H:%M") == "2023-01-01 02:00"
        assert "end_date" not in ds.stations_table.columns
        assert "sensor_count" not in ds.stations_table.columns
        assert "station_name" not in ds.stations_table.columns

        # Verify TA00002 retained asset metadata start_date
        r2 = ds.stations_table.loc["TA00002"]
        assert pd.notna(r2["start_date"]), "TA00002 start_date must not be NaN/NaT"
        assert pd.to_datetime(r2["start_date"]) == pd.Timestamp("2018-05-10 00:00:00")

    def test_station_dates_asset_column_fallback(self, tmp_path: Path) -> None:
        """
        Verify that when stations_table contains raw TAHMO asset metadata columns
        ('installationdate', 'created', 'closed', 'decommissiondate'), start_date and
        end_date fall back to these columns without remaining NaT.
        """
        meta_dir = tmp_path / "metadata"
        meta_dir.mkdir(parents=True)

        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28],
                "longitude": [36.82],
                "network": ["tahmo"],
                "elevation": [1680.0],
                "start_date": [pd.NaT],
                "end_date": [pd.NaT],
                "installationdate": ["2016-04-15T08:30:00Z"],
                "closed": ["2021-10-31T18:00:00Z"],
                "sensor_count": [2],
            },
            index=pd.Index(["TA00003"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root_dir=tmp_path, source_obs=["tahmo"], use_hf=False)

        r3 = ds.stations_table.loc["TA00003"]
        assert pd.notna(r3["start_date"]), "start_date should be resolved from installationdate"
        assert pd.to_datetime(r3["start_date"]) == pd.Timestamp("2016-04-15 08:30:00", tz="UTC")
        assert "end_date" not in ds.stations_table.columns

    def test_deprecated_metadata_columns_removed(self, tmp_path: Path) -> None:
        """
        Verify that redundant/misleading metadata columns ('station_name', 'end_date',
        'sensor_count') are removed from stations_table/installation, and 'canonical_name'
        is removed from parameters_table.
        """
        obs_dir = tmp_path / "obs" / "tahmo"
        meta_dir = tmp_path / "metadata"
        obs_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        idx = pd.date_range("2023-01-01 00:00", periods=4, freq="h", tz="UTC")
        cols = pd.MultiIndex.from_tuples([
            ("TA00001", "te_S1"),
            ("TA00002", "rh_S001"),
        ])
        data = np.full((4, 2), 25.0, dtype=np.float32)
        df_obs = pd.DataFrame(data, index=idx, columns=cols)
        flat_obs = df_obs.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "station_id"})
        flat_obs.to_parquet(obs_dir / "2023.parquet")

        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28, -0.10],
                "longitude": [36.82, 34.75],
                "network": ["tahmo", "tahmo"],
                "elevation": [1680.0, 1131.0],
                "station_name": ["St1", "St2"],
                "start_date": [pd.NaT, pd.NaT],
                "end_date": [pd.NaT, pd.NaT],
                "sensor_count": [1, 1],
            },
            index=pd.Index(["TA00001", "TA00002"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        ds = MasharikiWeatherDataset(root_dir=tmp_path, years=[2023], source_obs=["tahmo"], use_hf=False)

        for col in ("station_name", "end_date", "sensor_count"):
            assert col not in ds.stations_table.columns
            assert col not in ds.installation.columns
        assert "name" in ds.stations_table.columns
        assert "canonical_name" not in ds.parameters_table.columns

    def test_tahmo_33_variable_parameters_table(self, tmp_path: Path) -> None:
        """
        Verify that all 33 TAHMO variables appear in the parameters table with
        CF standard names, units, physical types, and resampling methods.

        Mathematical docstring:
            Input: TAHMO parameter catalog generated from DEFAULT_TAHMO_PARAMETERS.
            Validation:
                card(parameters_table) == 33
                set(short_code) == {ap, cp, dw, ec, ew, ht, lb, ld, le, lp, lt, mp,
                                    pd, pr, pt, pw, rh, rn, sd, sm, sr, tc, td, te,
                                    tp, uv, vp, wd, wg, wl, wq, ws, wv}
                For all v in parameters_table: physical_type in VALID_PHYSICAL_TYPES
        """
        extractor = TAHMOExtractor(output_dir=tmp_path, api_key="dummy", api_secret="dummy")
        mock_stations = pd.DataFrame([
            {
                "station_code": "TA00001",
                "name": "Nairobi Hub",
                "lat": -1.28,
                "lon": 36.82,
                "elevation": 1680.0,
                "country": "KE",
                "start_date": "2018-01-01",
                "end_date": "2023-12-31",
                "sensor_count": 4,
            }
        ])
        inst_p, param_p = extractor.generate_metadata_catalogs(
            stations_df=mock_stations,
            output_dir=tmp_path / "obs" / "tahmo" / "metadata",
        )

        assert inst_p.exists()
        assert param_p.exists()

        ds = MasharikiWeatherDataset(root_dir=tmp_path, source_obs=["tahmo"], use_hf=False)

        assert hasattr(ds, "parameters_table")
        assert len(ds.parameters_table) == 33, f"Expected exactly 33 TAHMO parameters, found {len(ds.parameters_table)}"

        table = ds.parameters_table
        assert "short_code" in table.columns
        assert "standard_name" in table.columns
        assert "physical_type" in table.columns
        assert "units" in table.columns

        actual_codes = set(table["short_code"])
        expected_codes = set(EXPECTED_33_TAHMO_CODES)
        missing_codes = expected_codes - actual_codes
        assert not missing_codes, f"Missing TAHMO short codes: {missing_codes}"

        # Verify each parameter possesses valid CF metadata and physical types
        for idx_val, row in table.iterrows():
            code = row["short_code"]
            std_name = row["standard_name"]
            phys_type = row["physical_type"]
            units = row["units"]

            assert pd.notna(std_name) and len(str(std_name).strip()) > 0, f"Empty standard_name for {code}"
            assert phys_type in VALID_PHYSICAL_TYPES, f"Invalid physical_type '{phys_type}' for {code}"
            assert pd.notna(units) and len(str(units).strip()) > 0, f"Empty units for {code}"

        # Verify bidirectional dictionary coverage and SourceRegistry alignment
        tahmo_reg_vars = SourceRegistry.get("tahmo").variables
        for code in EXPECTED_33_TAHMO_CODES:
            assert code in TAHMO_SHORT_TO_CANONICAL, f"Missing {code} in TAHMO_SHORT_TO_CANONICAL"
            canon_name = TAHMO_SHORT_TO_CANONICAL[code]
            assert canon_name in TAHMO_CANONICAL_TO_SHORT, f"Missing {canon_name} in TAHMO_CANONICAL_TO_SHORT"
            assert canon_name in tahmo_reg_vars, f"Missing {canon_name} in SourceRegistry tahmo catalog"

    def test_stations_parquet_topography_columns(self, tmp_path: Path) -> None:
        """
        Verify that upon dataset instantiation (__init__), stations.parquet (and installation.parquet)
        is written to disk containing all terrain features
        from africa_topography.zarr (dem, Slope, Aspect, TPI_2000M, TPI_10000M, etc.).

        Mathematical docstring:
            Input: africa_topography.zarr with 10 terrain variables.
                   stations table with station at (-1.28, 36.82).
            Output: stations.parquet with columns dem, Slope, Aspect, TPI_2000M, TPI_10000M,
                    STD_2000M, SN_DERIVATIVE, WE_DERIVATIVE, Aspect_sin, Aspect_cos.
        """
        topo_dir = tmp_path / "topography"
        meta_dir = tmp_path / "metadata"
        topo_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        # 1. Create synthetic Africa topography Zarr
        _create_synthetic_topography_zarr(topo_dir / "africa_topography.zarr")

        # 2. Write initial station installation file
        inst_df = pd.DataFrame(
            {
                "latitude": [-1.28, -0.50, -0.10],
                "longitude": [36.82, 37.00, 34.75],
                "network": ["tahmo", "tahmo", "tahmo"],
                "elevation": [1680.0, 1500.0, np.nan],
                "station_name": ["Nairobi Hub", "Nyeri High", "Kisumu Plain"],
                "country": ["KE", "KE", "KE"],
                "start_date": ["2018-01-01", "2019-01-01", "2020-01-01"],
                "end_date": ["2023-12-31", "2023-12-31", "2023-12-31"],
                "sensor_count": [4, 2, 1],
            },
            index=pd.Index(["TA00001", "TA00002", "TA00003"], name="station_id"),
        )
        inst_df.to_parquet(meta_dir / "installation.parquet")

        # 3. Instantiate dataset: should automatically trigger interpolate_topography
        #    and persist updated station metadata to stations.parquet
        ds = MasharikiWeatherDataset(
            root_dir=tmp_path,
            source_obs=["tahmo"],
            extended_topo_vars="all",
            use_hf=False,
        )

        expected_topo_cols = [
            "dem",
            "Slope",
            "Aspect",
            "TPI_2000M",
            "TPI_10000M",
            "STD_2000M",
            "SN_DERIVATIVE",
            "WE_DERIVATIVE",
            "Aspect_sin",
            "Aspect_cos",
        ]

        # Verify in-memory DataFrame contains all terrain attributes
        for col in expected_topo_cols:
            assert col in ds.stations_table.columns, f"Topography column '{col}' missing from ds.stations_table"
            assert pd.notna(ds.stations_table[col]).all(), f"NaN values detected in '{col}'"

        # Verify physical persistence on disk across standard locations
        persisted_paths = [
            tmp_path / "metadata" / "stations.parquet",
            tmp_path / "metadata" / "installation.parquet",
            tmp_path / "stations.parquet",
            tmp_path / "installation.parquet",
        ]

        for p in persisted_paths:
            assert p.exists(), f"Metadata parquet missing from {p}"
            saved_df = pd.read_parquet(p)
            for col in expected_topo_cols:
                assert col in saved_df.columns, f"Column '{col}' was not saved to {p}"
                assert pd.notna(saved_df[col]).all(), f"NaN values in saved '{col}' at {p}"

        # Verify elevation synchronization:
        # Station with missing elevation (TA00003) must be synchronized and filled from dem
        assert pd.notna(ds.stations_table.loc["TA00003", "elevation"]), "Missing elevation must be filled by dem"
        assert ds.stations_table.loc["TA00003", "elevation"] == ds.stations_table.loc["TA00003", "dem"]

        # Station with matching elevation (TA00001)
        assert ds.stations_table.loc["TA00001", "elevation"] == ds.stations_table.loc["TA00001", "dem"]

        # Station with distinct ground-truth elevation preserves ground-truth while dem is present
        assert ds.stations_table.loc["TA00002", "elevation"] == 1500.0
        assert ds.stations_table.loc["TA00002", "dem"] == 1680.0


class TestTahmoMetadataAndIngestion:
    """
    Comprehensive test suite for TAHMO API trimming, plugin registration,
    single-layer resilience, InfluxDB/corrupt cache recovery, inclusive dates,
    bbox/per-station coverage, uv_index regex safety, unit harmonization,
    ordinal-slot Zarr schema, atomic writes, and unknown country handling.
    """

    def test_tahmo_api_trimming_and_registry_contract(self, tmp_path: Path) -> None:
        """
        Verify dead methods are deleted, extract_station is private, and TAHMOExtractor
        subclasses BaseStationExtractor and registers with SourceRegistry.
        """
        assert not hasattr(TAHMOExtractor, "_parse_measurements_payload")
        assert not hasattr(TAHMOExtractor, "_build_non_destructive_dataframe")
        assert not hasattr(TAHMOExtractor, "extract_station")
        assert callable(getattr(TAHMOExtractor, "_extract_station"))
        assert issubclass(TAHMOExtractor, BaseStationExtractor)
        assert SourceRegistry.resolve_extractor_class("tahmo") is TAHMOExtractor
        assert getattr(TAHMOExtractor, "source_spec").name == "tahmo"
        assert TAHMO_SPEC is TAHMOExtractor.source_spec
        assert TAHMO_SPEC is SourceRegistry.get("tahmo")
        assert len(TAHMO_SPEC.variables) >= 33

        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s")
        assert isinstance(ext, BaseStationExtractor)
        ext.close()

    def test_tahmo_single_retry_layer_and_fail_fast_ssl(self, tmp_path: Path) -> None:
        """
        Verify retries and RateLimiter run once per chunk in _request(), fail fast on
        SSLError, CredentialsError, and non-429 4xx, parse HTTP-date Retry-After headers,
        support custom ca_bundle, and close thread-local sessions cleanly.
        """
        ca_file = tmp_path / "custom_ca.pem"
        ca_file.write_text("DUMMY_CERT", encoding="utf-8")

        ext = TAHMOExtractor(
            output_dir=tmp_path,
            api_key="k",
            api_secret="s",
            request_delay=0.0,
            transient_retry_delay=0.0,
            retry_delay=0.0,
            retries=2,
            ca_bundle=ca_file,
        )

        # 1. Single retry layer: retries=2 means 2 HTTP attempts across 1 chunk (not 2*3=6)
        mock_session = MagicMock()
        mock_session.get.side_effect = requests.exceptions.ConnectionError("transient drop")
        ext._local.session = mock_session

        with patch("time.sleep"):
            results = ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-01",
                stations=["TA00001"],
                generate_metadata=False,
                show_progress=False,
                keep_cache=True,
            )
        assert mock_session.get.call_count == 2
        assert "TA00001" in ext.failed_stations
        assert results == {}

        # Verify ca_bundle passed as verify argument
        _, call_kwargs = mock_session.get.call_args
        assert call_kwargs["verify"] == str(ca_file)

        # 2. Fail fast on SSLError (1 attempt, 0 sleeps)
        mock_session.reset_mock()
        mock_session.get.side_effect = requests.exceptions.SSLError("bad cert")
        with patch("time.sleep") as mock_sleep:
            with pytest.raises(requests.exceptions.SSLError):
                ext._request("services/assets/v2/stations")
        assert mock_session.get.call_count == 1
        mock_sleep.assert_not_called()

        # 3. Fail fast on non-429 4xx (e.g. HTTP 404) and HTTP 401 CredentialsError
        for status_code, expected_exc in [(404, requests.HTTPError), (401, CredentialsError)]:
            mock_session.reset_mock()
            resp_err = MagicMock()
            resp_err.status_code = status_code
            resp_err.raise_for_status.side_effect = requests.HTTPError(
                f"HTTP {status_code}", response=resp_err
            )
            mock_session.get.side_effect = None
            mock_session.get.return_value = resp_err
            with patch("time.sleep") as mock_sleep:
                with pytest.raises(expected_exc):
                    ext._request("services/assets/v2/stations")
            assert mock_session.get.call_count == 1
            mock_sleep.assert_not_called()

        # 4. HTTP 429 parses HTTP-date Retry-After without float() crash
        mock_session.reset_mock()
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.content = b'{"data": []}'
        resp_200.json.return_value = {"data": []}
        mock_session.get.side_effect = [resp_429, resp_200]
        with patch("time.sleep") as mock_sleep:
            out = ext._request("services/assets/v2/stations")
        assert out == {"data": []}
        assert mock_session.get.call_count == 2
        mock_sleep.assert_called_once()

        # 5. Tracked sessions are closed on close()
        ext._local = type(ext._local)()
        real_sess = ext._get_thread_session()
        with patch.object(real_sess, "close", wraps=real_sess.close) as close_spy:
            ext.close()
        close_spy.assert_called_once()

    def test_tahmo_influx_error_and_corrupt_parquet_rebuild(self, tmp_path: Path) -> None:
        """
        Verify InfluxDB error payloads raise and mark cache failed (not empty),
        confirmed 200 OK empty responses mark empty, and corrupt yearly Parquets
        are rebuilt on resume rather than skipped.
        """
        ext = TAHMOExtractor(
            output_dir=tmp_path,
            api_key="k",
            api_secret="s",
            request_delay=0.0,
            transient_retry_delay=0.0,
            retries=1,
        )

        # 1. Series error payload raises in _parse_measurements_fast
        err_payload = {"results": [{"error": "database timeout"}]}
        with pytest.raises(RuntimeError, match="database timeout"):
            ext._parse_measurements_fast(err_payload)

        # 2. Failed request marks cache failed (not empty) so resume=True retries it
        with patch.object(ext, "_request", side_effect=RuntimeError("InfluxDB error")):
            ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                stations=["TA00001"],
                generate_metadata=False,
                show_progress=False,
                keep_cache=True,
            )
        assert "TA00001" in ext.failed_stations

        # Confirm cache recorded 'failed' and NOT 'empty'
        cache_dirs = list((ext.output_dir / ".extract_cache" / "tahmo").glob("*"))
        assert len(cache_dirs) == 1
        manifest = pd.read_json(cache_dirs[0] / "manifest.json")
        part_entry = manifest["partitions"]["2024/TA00001/20240101T000000_20240102T235959"]
        assert part_entry["status"] == "failed"

        # 3. Confirmed 200 OK empty response marks cache 'empty'
        ext2 = TAHMOExtractor(
            output_dir=tmp_path / "empty_case",
            api_key="k",
            api_secret="s",
            request_delay=0.0,
        )
        with patch.object(ext2, "_request", return_value={"results": [{"series": []}]}):
            ext2.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                stations=["TA00001"],
                generate_metadata=False,
                show_progress=False,
                keep_cache=True,
            )
        cache_dirs2 = list((ext2.output_dir / ".extract_cache" / "tahmo").glob("*"))
        assert len(cache_dirs2) == 1
        manifest2 = pd.read_json(cache_dirs2[0] / "manifest.json")
        assert (
            manifest2["partitions"]["2024/TA00001/20240101T000000_20240102T235959"]["status"]
            == "empty"
        )

        # 4. Corrupt existing yearly Parquet triggers rebuild on resume=True
        corrupt_dir = tmp_path / "corrupt_case"
        (corrupt_dir / "controlled").mkdir(parents=True)
        corrupt_parquet = corrupt_dir / "controlled" / "2024.parquet"
        corrupt_parquet.write_bytes(b"NOT_A_VALID_PARQUET")
        assert TAHMOExtractor._inspect_existing_yearly_parquet(corrupt_parquet) is None

        ext3 = TAHMOExtractor(
            output_dir=corrupt_dir,
            api_key="k",
            api_secret="s",
            request_delay=0.0,
        )
        valid_payload = {
            "results": [
                {
                    "series": [
                        {
                            "columns": ["time", "quality", "variable", "sensor", "value"],
                            "values": [["2024-01-01T12:00:00Z", 1, "te", "S1", 23.5]],
                        }
                    ]
                }
            ]
        }
        with patch.object(ext3, "_request", return_value=valid_payload):
            res = ext3.extract(
                start_date="2024-01-01",
                end_date="2024-01-02",
                stations=["TA00001"],
                generate_metadata=False,
                show_progress=False,
                resume=True,
            )
        assert "2024" in res
        rebuilt_df = pd.read_parquet(res["2024"])
        assert len(rebuilt_df) == 1
        assert float(rebuilt_df["te"].iloc[0]) == pytest.approx(23.5)

    def test_tahmo_inclusive_single_day_and_utc_naive(self, tmp_path: Path) -> None:
        """
        Verify single-day s_date == e_date queries succeed, expand date-only end
        bounds to 23:59:59.999999, and emit tz-naive UTC timestamps from non-UTC offsets.
        """
        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s", request_delay=0.0)
        captured_params: List[Dict[str, Any]] = []

        def _mock_req(endpoint: str, params: Any = None, **kwargs: Any) -> Dict[str, Any]:
            captured_params.append(dict(params or {}))
            return {
                "results": [
                    {
                        "series": [
                            {
                                "columns": ["time", "quality", "variable", "sensor", "value"],
                                "values": [
                                    ["2024-01-15T00:00:00+03:00", 1, "te", "S1", 19.0],
                                    ["2024-01-15T23:55:00Z", 1, "te", "S1", 21.0],
                                ],
                            }
                        ]
                    }
                ]
            }

        with patch.object(ext, "_request", side_effect=_mock_req):
            df_day = ext._extract_station("TA00001", "2024-01-15", "2024-01-15")
            assert len(captured_params) == 1
            assert captured_params[0]["start"] == "2024-01-15T00:00:00Z"
            assert captured_params[0]["end"] == "2024-01-15T23:59:59Z"
            assert df_day.index.tz is None
            assert pd.Timestamp("2024-01-15 23:55:00") in df_day.index
            # 00:00+03:00 converted to 2024-01-14 21:00 UTC is clipped outside [Jan 15 00:00, Jan 15 23:59:59]
            assert pd.Timestamp("2024-01-14 21:00:00") not in df_day.index

            # Exact identical timestamp bounds also succeed
            df_instant = ext._extract_station("TA00001", "2024-01-15T23:55:00Z", "2024-01-15T23:55:00Z")
            assert len(df_instant) == 1

    def test_tahmo_bbox_with_stations_per_station_coverage_and_hashes(self, tmp_path: Path) -> None:
        """
        Verify bbox filtering applies even when explicit stations are passed,
        per-station coverage in _inspect_existing_yearly_parquet detects stations
        ending early, and Zarr filenames / cache keys embed parameter hashes.
        """
        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s", request_delay=0.0)

        # 1. Enforce bbox even when stations is supplied
        mock_bbox_stations = pd.DataFrame([
            {"station_code": "TA00001", "name": "Nairobi", "lat": -1.28, "lon": 36.82, "elevation": 1680.0, "country": "KE", "status": 1, "start_date": pd.Timestamp("2018-01-01")},
        ])
        called_stations: List[Tuple[str, str, str]] = []

        def _fake_station(
            station_code: str,
            start_date: Any,
            end_date: Any,
            variables: Any = None,
            **kwargs: Any,
        ) -> pd.DataFrame:
            s_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")
            e_str = pd.Timestamp(end_date).strftime("%Y-%m-%d")
            called_stations.append((station_code, s_str, e_str))
            idx = pd.date_range(s_str, e_str, freq="D")
            return pd.DataFrame({"te_S1": np.full(len(idx), 22.0, dtype=np.float32)}, index=idx)

        with patch.object(ext, "get_stations", return_value=mock_bbox_stations), \
             patch.object(ext, "_extract_station", side_effect=_fake_station):
            res = ext.extract(
                start_date="2023-01-01",
                end_date="2023-01-05",
                stations=["TA00001", "TA99999"],  # TA99999 outside KENYA_BBOX
                bbox=KENYA_BBOX,
                save_zarr=True,
                generate_metadata=False,
                show_progress=False,
            )

        assert [c[0] for c in called_stations] == ["TA00001"]
        assert "TA99999" not in [c[0] for c in called_stations]
        # Zarr filename includes deterministic 8-char request hash suffix
        assert "_zarr" in res
        zarr_name = Path(res["_zarr"]).name
        assert zarr_name.startswith("tahmo_stations_20230101_20230105_")
        assert len(zarr_name.replace("tahmo_stations_20230101_20230105_", "").replace(".zarr", "")) == 8

        # 2. Per-station coverage: TA00001 covers Jan 1-10, TA00002 ends early at Jan 5
        inc_dir = tmp_path / "per_station_cov"
        ext_inc = TAHMOExtractor(output_dir=inc_dir, api_key="k", api_secret="s", request_delay=0.0)
        seed_df = pd.concat(
            [
                pd.DataFrame(
                    {
                        "time": pd.date_range("2023-01-01", "2023-01-10", freq="D"),
                        "station_id": "TA00001",
                        "sensor_id": "S1",
                        "te": np.float32(20.0),
                    }
                ),
                pd.DataFrame(
                    {
                        "time": pd.date_range("2023-01-01", "2023-01-05", freq="D"),
                        "station_id": "TA00002",
                        "sensor_id": "S1",
                        "te": np.float32(21.0),
                    }
                ),
            ],
            ignore_index=True,
        )
        seed_df.to_parquet(ext_inc.output_dir / "2023.parquet", index=False)

        inspected = TAHMOExtractor._inspect_existing_yearly_parquet(ext_inc.output_dir / "2023.parquet")
        assert inspected is not None
        _, _, st_set, _, per_st_bounds = inspected
        assert st_set == {"TA00001", "TA00002"}
        assert per_st_bounds["TA00001"] == (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-10"))
        assert per_st_bounds["TA00002"] == (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-05"))

        called_stations.clear()
        with patch.object(ext_inc, "_extract_station", side_effect=_fake_station):
            res_inc = ext_inc.extract(
                start_date="2023-01-01",
                end_date="2023-01-10",
                stations=["TA00001", "TA00002"],
                generate_metadata=False,
                show_progress=False,
                incremental=True,
            )

        # Only TA00002 should be fetched for uncovered Jan 6-10
        assert called_stations == [("TA00002", "2023-01-06", "2023-01-10")]
        merged = pd.read_parquet(res_inc["2023"])
        ta2_max = pd.to_datetime(merged.loc[merged["station_id"] == "TA00002", "time"]).max()
        assert ta2_max == pd.Timestamp("2023-01-10")

    def test_tahmo_sensor_pattern_uv_index_and_33_vars_resolution(self) -> None:
        """
        Verify SENSOR_COL_PATTERN does not misclassify uv_index as variable='uv', sensor='index',
        and verify all 33 TAHMO variables resolve through registry.py and units.py.
        """
        assert SENSOR_COL_PATTERN.match("uv_index") is None
        assert _split_sensor_column("uv_index") == ("uv_index", None)
        assert _split_sensor_column("te_S001402") == ("te", "S001402")
        assert _split_sensor_column("2m_temperature_S001") == ("2m_temperature", "S001")

        idx = pd.date_range("2024-01-01", periods=2, freq="h")
        df_uv = pd.DataFrame({"uv_index": [3.5, 4.0], "te_S001": [22.0, 23.0]}, index=idx)
        semi = TAHMOExtractor._station_df_to_semi_wide(df_uv, "TA00001")
        assert "uv_index" in semi.columns
        assert "uv" not in semi.columns
        assert set(semi["sensor_id"].unique()) == {"primary", "S001"}
        assert "index" not in set(semi["sensor_id"].unique())

        for code in EXPECTED_33_TAHMO_CODES:
            spec_reg = SourceRegistry.resolve_variable("tahmo", code)
            assert spec_reg is not None
            assert resolve_variable_spec(code) is not None or spec_reg.canonical_name in (
                "permittivity_pore_water",
                "temperature_probe",
            )

    def test_tahmo_unit_conversion_hpa_to_pa_and_sr_flux(self, tmp_path: Path) -> None:
        """
        Verify kPa -> Pa conversion for ap, lp, lp_logger, vp, fraction -> % for rh,
        and W m-2 flux / J m**-2 integration for sr and ra via units.py.
        """
        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s", request_delay=0.0)
        payload = {
            "results": [
                {
                    "series": [
                        {
                            "columns": ["time", "quality", "variable", "sensor", "value"],
                            "values": [
                                ["2024-04-01T09:00:00Z", 1, "ap", "S1", 85.0],
                                ["2024-04-01T09:05:00Z", 1, "ap", "S1", 85.1],
                                ["2024-04-01T09:00:00Z", 1, "lp", None, 84.5],
                                ["2024-04-01T09:05:00Z", 1, "lp", None, 84.6],
                                ["2024-04-01T09:00:00Z", 1, "lp_logger", None, 84.5],
                                ["2024-04-01T09:05:00Z", 1, "lp_logger", None, 84.6],
                                ["2024-04-01T09:00:00Z", 1, "vp", "S2", 1.5],
                                ["2024-04-01T09:05:00Z", 1, "vp", "S2", 1.6],
                                ["2024-04-01T09:00:00Z", 1, "rh", None, 0.55],
                                ["2024-04-01T09:05:00Z", 1, "rh", None, 0.85],
                                ["2024-04-01T09:00:00Z", 1, "sr", None, 500.0],
                                ["2024-04-01T09:05:00Z", 1, "sr", None, 600.0],
                                ["2024-04-01T09:00:00Z", 1, "ra", None, 500.0],
                                ["2024-04-01T09:05:00Z", 1, "ra", None, 600.0],
                            ],
                        }
                    ]
                }
            ]
        }

        with patch.object(ext, "_request", return_value=payload):
            df_flux = ext._extract_station("TA00001", "2024-04-01", "2024-04-01")
            np.testing.assert_allclose(df_flux["ap_S1"].to_numpy(), [85000.0, 85100.0], rtol=1e-5)
            np.testing.assert_allclose(df_flux["lp"].to_numpy(), [84500.0, 84600.0], rtol=1e-5)
            np.testing.assert_allclose(df_flux["lp_logger"].to_numpy(), [84500.0, 84600.0], rtol=1e-5)
            np.testing.assert_allclose(df_flux["vp_S2"].to_numpy(), [1500.0, 1600.0], rtol=1e-5)
            np.testing.assert_allclose(df_flux["rh"].to_numpy(), [55.0, 85.0], rtol=1e-5)
            # sr and ra kept in W m**-2 intensive flux by default
            np.testing.assert_allclose(df_flux["sr"].to_numpy(), [500.0, 600.0], rtol=1e-5)
            np.testing.assert_allclose(df_flux["ra"].to_numpy(), [500.0, 600.0], rtol=1e-5)
            assert get_aggregation_method("surface_downwelling_shortwave_flux") == "mean"

            # Optional integration over inferred 300s step -> J m**-2
            df_energy = ext._extract_station(
                "TA00001",
                "2024-04-01",
                "2024-04-01",
                integrate_radiation=True,
            )
            np.testing.assert_allclose(
                df_energy["sr"].to_numpy(),
                [500.0 * 300.0, 600.0 * 300.0],
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                df_energy["ra"].to_numpy(),
                [500.0 * 300.0, 600.0 * 300.0],
                rtol=1e-5,
            )

    def test_tahmo_ordinal_slot_zarr_and_atomic_writes_and_dataset_cache_key(
        self, tmp_path: Path
    ) -> None:
        """
        Verify ordinal-slot Zarr schema (time, station, {var}_slot) + {var}_sensor_id,
        atomic preservation on Zarr write failure, and dataset ('controlled'/'raw') cache isolation.
        """
        idx = pd.date_range("2024-01-01", periods=3, freq="h")
        dataframes = {
            "TA00001": pd.DataFrame(
                {
                    "te_S1": np.array([20.0, 21.0, 22.0], dtype=np.float32),
                    "te_S2": np.array([20.5, 21.5, 22.5], dtype=np.float32),
                    "ap": np.array([85000.0, 85100.0, 85200.0], dtype=np.float32),
                    "uv_index": np.array([2.0, 3.0, 4.0], dtype=np.float32),
                },
                index=idx,
            ),
            "TA00002": pd.DataFrame(
                {
                    "te_S3": np.array([24.0, 25.0, 26.0], dtype=np.float32),
                    "ap": np.array([88000.0, 88100.0, 88200.0], dtype=np.float32),
                },
                index=idx,
            ),
        }

        zarr_path = tmp_path / "ordinal_test.zarr"
        written = TAHMOExtractor._write_zarr_ordinal_slots(zarr_path, dataframes=dataframes)
        assert written == zarr_path

        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s")
        ds = ext.open_zarr(zarr_path)
        assert ds["te"].dims == ("time", "station", "te_slot")
        assert ds["te_sensor_id"].dims == ("station", "te_slot")
        assert ds["ap"].dims == ("time", "station")
        assert ds["ap"].attrs["units"] == "Pa"
        assert ds["uv_index"].dims == ("time", "station")
        assert pd.DatetimeIndex(ds["time"].values).tz is None

        # Atomic rollback: if a subsequent Zarr write raises mid-flight, original store remains intact
        with patch("xarray.Dataset.to_zarr", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                TAHMOExtractor._write_zarr_ordinal_slots(zarr_path, dataframes=dataframes)
        ds_after = ext.open_zarr(zarr_path)
        assert "te" in ds_after and "ap" in ds_after

        # Dataset tier ('controlled' vs 'raw') produces distinct cache request hashes
        c_ctrl = ExtractionCache(
            tmp_path,
            source="tahmo",
            request_params={"start_date": "2024-01-01", "end_date": "2024-01-02", "dataset": "controlled"},
        )
        c_raw = ExtractionCache(
            tmp_path,
            source="tahmo",
            request_params={"start_date": "2024-01-01", "end_date": "2024-01-02", "dataset": "raw"},
        )
        assert c_ctrl.request_hash != c_raw.request_hash

    def test_tahmo_unknown_country_defaults_to_none_not_ke(self, tmp_path: Path) -> None:
        """
        Verify unknown station country defaults to None (never 'KE') and unknown
        elevation defaults to NaN (never 0.0) in get_stations and MetadataCatalogWriter.
        """
        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s")
        mock_raw = {
            "data": [
                {
                    "code": "TA00777",
                    "name": "No Country Station",
                    "status": 1,
                    "location": {"latitude": 1.25, "longitude": 32.5},
                }
            ]
        }
        with patch.object(ext, "_request", return_value=mock_raw):
            st_df = ext.get_stations()

        assert len(st_df) == 1
        assert st_df["country"].iloc[0] is None
        assert pd.isna(st_df["elevation"].iloc[0])

        inst_p, _ = ext.generate_metadata_catalogs(stations_df=st_df)
        inst_df = pd.read_parquet(inst_p)
        assert inst_df["country"].iloc[0] is None
        assert pd.isna(inst_df["elevation"].iloc[0])

    def test_tahmo_physical_deduplication_extract_semi_wide_and_zarr(self, tmp_path: Path) -> None:
        """
        Verify physically conservative deduplication (sum with min_count=1 for
        extensive precipitation, max for gust, mean for intensive temperature/rain_rate)
        across _extract_station, _station_df_to_semi_wide, and _write_zarr_ordinal_slots.
        """
        assert _get_tahmo_aggregation("pr") == "sum"
        assert _get_tahmo_aggregation("pr_S1") == "sum"
        assert _get_tahmo_aggregation("wg") == "max"
        assert _get_tahmo_aggregation("te") == "mean"
        assert _get_tahmo_aggregation("rn") == "mean"
        assert _get_tahmo_aggregation("tp") == "mean"
        assert _get_tahmo_aggregation("sr", integrate_radiation=False) == "mean"
        assert _get_tahmo_aggregation("sr", integrate_radiation=True) == "sum"

        # 1. _extract_station physical deduplication (including all-NaN sum -> NaN)
        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s", request_delay=0.0)
        dup_payload = {
            "results": [
                {
                    "series": [
                        {
                            "columns": ["time", "quality", "variable", "sensor", "value"],
                            "values": [
                                ["2024-03-01T00:00:00Z", 1, "pr", None, 1.5],
                                ["2024-03-01T00:00:00Z", 1, "pr", None, 2.5],
                                ["2024-03-01T01:00:00Z", 0, "pr", None, 9.0],
                                ["2024-03-01T01:00:00Z", 0, "pr", None, 8.0],
                                ["2024-03-01T00:00:00Z", 1, "wg", "S1", 6.0],
                                ["2024-03-01T00:00:00Z", 1, "wg", "S1", 14.0],
                                ["2024-03-01T00:00:00Z", 1, "te", "S1", 20.0],
                                ["2024-03-01T00:00:00Z", 1, "te", "S1", 24.0],
                                ["2024-03-01T00:00:00Z", 1, "rn", None, 4.0],
                                ["2024-03-01T00:00:00Z", 1, "rn", None, 8.0],
                            ],
                        }
                    ]
                }
            ]
        }
        with patch.object(ext, "_request", return_value=dup_payload):
            df_ex = ext._extract_station("TA00001", "2024-03-01", "2024-03-01")
        t0 = pd.Timestamp("2024-03-01 00:00:00")
        t1 = pd.Timestamp("2024-03-01 01:00:00")
        assert float(df_ex.loc[t0, "pr"]) == pytest.approx(4.0)
        assert pd.isna(df_ex.loc[t1, "pr"])
        assert float(df_ex.loc[t0, "wg_S1"]) == pytest.approx(14.0)
        assert float(df_ex.loc[t0, "te_S1"]) == pytest.approx(22.0)
        assert float(df_ex.loc[t0, "rn"]) == pytest.approx(6.0)

        # 2. _station_df_to_semi_wide physical deduplication (pre-semi-wide and wide)
        dup_semi = pd.DataFrame(
            {
                "time": [t0, t0, t1, t1],
                "station_id": ["TA00001"] * 4,
                "sensor_id": ["S1"] * 4,
                "pr": [1.0, 3.0, np.nan, np.nan],
                "wg": [5.0, 11.0, 3.0, 7.0],
                "te": [18.0, 22.0, 21.0, 23.0],
                "rn": [2.0, 6.0, 1.0, 3.0],
                "sr": [100.0, 200.0, 50.0, 150.0],
            }
        )
        dedup_semi = TAHMOExtractor._station_df_to_semi_wide(dup_semi, "TA00001")
        assert len(dedup_semi) == 2
        row0 = dedup_semi[dedup_semi["time"] == t0].iloc[0]
        row1 = dedup_semi[dedup_semi["time"] == t1].iloc[0]
        assert float(row0["pr"]) == pytest.approx(4.0)
        assert pd.isna(row1["pr"])
        assert float(row0["wg"]) == pytest.approx(11.0)
        assert float(row0["te"]) == pytest.approx(20.0)
        assert float(row0["rn"]) == pytest.approx(4.0)
        assert float(row0["sr"]) == pytest.approx(150.0)

        dedup_semi_ir = TAHMOExtractor._station_df_to_semi_wide(
            dup_semi, "TA00001", integrate_radiation=True
        )
        assert float(dedup_semi_ir[dedup_semi_ir["time"] == t0].iloc[0]["sr"]) == pytest.approx(300.0)

        # 3. _write_zarr_ordinal_slots physical deduplication (wide & semi-wide inputs)
        dup_wide = pd.DataFrame(
            {
                "pr": np.array([1.2, 2.8], dtype=np.float32),
                "wg_S1": np.array([8.0, 15.0], dtype=np.float32),
                "te_S1": np.array([19.0, 21.0], dtype=np.float32),
                "rn": np.array([3.0, 9.0], dtype=np.float32),
            },
            index=pd.DatetimeIndex([t0, t0], name="time"),
        )
        zarr_wide = tmp_path / "dedup_wide.zarr"
        TAHMOExtractor._write_zarr_ordinal_slots(zarr_wide, dataframes={"TA00001": dup_wide})
        ds_w = ext.open_zarr(zarr_wide)
        assert float(ds_w["pr"].sel(time=t0, station="TA00001").values) == pytest.approx(4.0)
        assert float(ds_w["wg"].sel(time=t0, station="TA00001", wg_slot=0).values) == pytest.approx(15.0)
        assert float(ds_w["te"].sel(time=t0, station="TA00001", te_slot=0).values) == pytest.approx(20.0)
        assert float(ds_w["rn"].sel(time=t0, station="TA00001").values) == pytest.approx(6.0)

        pf = tmp_path / "dup_semi.parquet"
        dup_semi.to_parquet(pf, index=False)
        zarr_semi = tmp_path / "dedup_semi.zarr"
        TAHMOExtractor._write_zarr_ordinal_slots(zarr_semi, station_files=[("TA00001", pf)])
        ds_s = ext.open_zarr(zarr_semi)
        assert float(ds_s["pr"].sel(time=t0, station="TA00001", pr_slot=0).values) == pytest.approx(4.0)
        assert float(ds_s["wg"].sel(time=t0, station="TA00001", wg_slot=0).values) == pytest.approx(11.0)
        assert float(ds_s["te"].sel(time=t0, station="TA00001", te_slot=0).values) == pytest.approx(20.0)
        assert float(ds_s["rn"].sel(time=t0, station="TA00001", rn_slot=0).values) == pytest.approx(4.0)

    def test_tahmo_33_variable_parity_with_registry_and_sensor_case_insensitivity(
        self, tmp_path: Path
    ) -> None:
        """
        Verify 33-variable parity with SourceRegistry.get('tahmo'),
        fallback SourceSpec variable population, tp non-collision with ERA5,
        and case-insensitive SENSOR_COL_PATTERN splitting.
        """
        reg_spec = SourceRegistry.get("tahmo")
        assert TAHMO_SPEC is reg_spec

        # Fallback _build_tahmo_source_spec populates variables when tahmo is absent
        with patch.object(SourceRegistry, "has", return_value=False):
            fallback_spec = _build_tahmo_source_spec()
        assert len(fallback_spec.variables) >= 33
        assert "surface_downwelling_shortwave_flux" in fallback_spec.variables

        # 33-variable parity against SourceRegistry.get("tahmo").variables
        assert len(DEFAULT_TAHMO_PARAMETERS) == 33
        for param in DEFAULT_TAHMO_PARAMETERS:
            code = param["short_code"]
            canon = param["canonical_name"]
            assert TAHMO_SHORT_TO_CANONICAL[code] == canon
            assert TAHMO_CANONICAL_TO_SHORT[canon] == code
            reg_var = SourceRegistry.resolve_variable("tahmo", code)
            assert reg_var.canonical_name == canon
            assert param["units"] == reg_var.canonical_unit
            assert param["resampling_method"] == reg_var.aggregation
            assert param["standard_name"] == reg_var.cf_standard_name
            assert param["physical_type"] == reg_var.physical_type

        # Specific canonical variable alignments and aliases
        assert canonicalize_tahmo_variable("sr") == "surface_downwelling_shortwave_flux"
        assert canonicalize_tahmo_variable("ssrd") == "surface_solar_radiation_downwards"
        assert tahmo_canonical_to_short("surface_solar_radiation_downwards") == "sr"
        assert canonicalize_tahmo_variable("rn") == "precipitation_rate"
        assert tahmo_canonical_to_short("rain_rate") == "rn"
        assert canonicalize_tahmo_variable("tp") == "temperature_probe"
        assert tahmo_canonical_to_short("precipitation_temperature") == "tp"

        # Zarr metadata for 'tp' must resolve to TAHMO temperature_probe (degC/mean), NOT ERA5 total_precipitation
        idx = pd.date_range("2024-01-01", periods=2, freq="h")
        zarr_tp = tmp_path / "tp_check.zarr"
        TAHMOExtractor._write_zarr_ordinal_slots(
            zarr_tp,
            dataframes={"TA00001": pd.DataFrame({"tp": np.array([15.0, 16.0], dtype=np.float32)}, index=idx)},
        )
        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s")
        ds_tp = ext.open_zarr(zarr_tp)
        assert ds_tp["tp"].attrs["canonical_name"] == "temperature_probe"
        assert ds_tp["tp"].attrs["units"] == "degC"
        assert ds_tp["tp"].attrs["resampling_method"] == "mean"

        # Case-insensitive SENSOR_COL_PATTERN matching while leaving uv_index untouched
        assert _split_sensor_column("te_SENSOR_1") == ("te", "SENSOR_1")
        assert _split_sensor_column("te_Sensor_1") == ("te", "Sensor_1")
        assert _split_sensor_column("te_sensor_1") == ("te", "sensor_1")
        assert _split_sensor_column("te_s1") == ("te", "s1")
        assert _split_sensor_column("te_1") == ("te", "1")
        assert _split_sensor_column("uv_index") == ("uv_index", None)
        assert SENSOR_COL_PATTERN.match("te_SENSOR_1") is not None
        assert SENSOR_COL_PATTERN.match("uv_index") is None

    def test_tahmo_scoped_parquet_filename_hashing(self, tmp_path: Path) -> None:
        """
        Verify scoped Parquet filename hashing: default calls write '{year}.parquet'
        and '{code}_{s}_{e}.parquet', while scoped dataset/bbox/variables/harmonize/
        integrate_radiation calls write distinct hashed filenames without overwriting.
        """
        idx = pd.date_range("2024-01-01", periods=2, freq="h")
        sample_df = pd.DataFrame(
            {
                "te_S1": np.array([21.0, 22.0], dtype=np.float32),
                "pr": np.array([0.0, 1.0], dtype=np.float32),
            },
            index=idx,
        )
        mock_stations = pd.DataFrame(
            [
                {
                    "station_code": "TA00001",
                    "name": "Nairobi",
                    "lat": -1.28,
                    "lon": 36.82,
                    "elevation": 1680.0,
                    "country": "KE",
                    "status": 1,
                    "start_date": pd.Timestamp("2018-01-01"),
                }
            ]
        )

        ext_ctrl = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s", request_delay=0.0)
        ext_raw = TAHMOExtractor(
            output_dir=tmp_path, api_key="k", api_secret="s", dataset="raw", request_delay=0.0
        )

        with patch.object(ext_ctrl, "_extract_station", return_value=sample_df), \
             patch.object(ext_ctrl, "get_stations", return_value=mock_stations), \
             patch.object(ext_raw, "_extract_station", return_value=sample_df):
            # Default unscoped yearly & station paths
            res_default = ext_ctrl.extract(
                "2024-01-01", "2024-01-02", stations=["TA00001"], generate_metadata=False, show_progress=False
            )
            res_default_st = ext_ctrl.extract(
                "2024-01-01",
                "2024-01-02",
                stations=["TA00001"],
                parquet_layout="station",
                generate_metadata=False,
                show_progress=False,
            )
            # Scoped variants
            res_raw = ext_raw.extract(
                "2024-01-01", "2024-01-02", stations=["TA00001"], generate_metadata=False, show_progress=False
            )
            res_bbox_ke = ext_ctrl.extract(
                "2024-01-01",
                "2024-01-02",
                stations=["TA00001"],
                bbox=KENYA_BBOX,
                generate_metadata=False,
                show_progress=False,
            )
            res_bbox_ea = ext_ctrl.extract(
                "2024-01-01",
                "2024-01-02",
                stations=["TA00001"],
                bbox=EAST_AFRICA_BBOX,
                generate_metadata=False,
                show_progress=False,
            )
            res_var_te = ext_ctrl.extract(
                "2024-01-01",
                "2024-01-02",
                stations=["TA00001"],
                variables=["te"],
                generate_metadata=False,
                show_progress=False,
            )
            res_var_pr = ext_ctrl.extract(
                "2024-01-01",
                "2024-01-02",
                stations=["TA00001"],
                variables=["pr"],
                generate_metadata=False,
                show_progress=False,
            )
            res_st_scoped = ext_ctrl.extract(
                "2024-01-01",
                "2024-01-02",
                stations=["TA00001"],
                variables=["te"],
                parquet_layout="station",
                generate_metadata=False,
                show_progress=False,
            )

        assert Path(res_default["2024"]).name == "2024.parquet"
        assert Path(res_default["2024"]).parent.name == "controlled"
        assert Path(res_raw["2024"]).name == "2024.parquet"
        assert Path(res_raw["2024"]).parent.name == "raw"
        assert Path(res_default_st["TA00001"]).name == "TA00001_20240101_20240102.parquet"
        assert Path(res_st_scoped["TA00001"]).name.startswith("TA00001_20240101_20240102_")
        assert Path(res_st_scoped["TA00001"]).name != Path(res_default_st["TA00001"]).name

        yearly_paths = [
            Path(res_default["2024"]),
            Path(res_raw["2024"]),
            Path(res_bbox_ke["2024"]),
            Path(res_bbox_ea["2024"]),
            Path(res_var_te["2024"]),
            Path(res_var_pr["2024"]),
        ]
        assert len({p.resolve() for p in yearly_paths}) == len(yearly_paths)
        for p in yearly_paths:
            assert p.exists()

    def test_tahmo_integrate_radiation_provenance_cache_index_and_fail_fast(
        self, tmp_path: Path
    ) -> None:
        """
        Verify Parquet and Zarr provenance metadata:
        1. b'mw_integrate_radiation' Parquet provenance metadata and Zarr root/slot/sr attrs.
        2. save_parquet=False cache hit restores tz-naive sorted DatetimeIndex(name='time').
        3. Fail-fast on CredentialsError and SSLError across multi-station extract().
        4. Legacy .station_cache guard for non-default dataset/harmonize/integrate_radiation.
        """
        import pyarrow.parquet as pq

        idx = pd.date_range("2024-05-01", periods=2, freq="5min", name="time")
        sr_df = pd.DataFrame(
            {
                "sr": np.array([150000.0, 180000.0], dtype=np.float32),
                "te_S1": np.array([22.0, 22.5], dtype=np.float32),
            },
            index=idx,
        )

        # 1. integrate_radiation provenance in yearly Parquet & ordinal-slot Zarr
        ir_dir = tmp_path / "ir_case"
        ext_ir = TAHMOExtractor(output_dir=ir_dir, api_key="k", api_secret="s", request_delay=0.0)
        with patch.object(ext_ir, "_extract_station", return_value=sr_df):
            res_ir = ext_ir.extract(
                "2024-05-01",
                "2024-05-01",
                stations=["TA00001"],
                integrate_radiation=True,
                save_zarr=True,
                generate_metadata=False,
                show_progress=False,
            )
        pq_path = Path(res_ir["2024"])
        meta = pq.read_schema(pq_path).metadata or {}
        assert meta.get(b"mw_integrate_radiation") == b"True"
        assert (
            TAHMOExtractor._inspect_existing_yearly_parquet(
                pq_path, expected_integrate_radiation=True
            )
            is not None
        )
        assert (
            TAHMOExtractor._inspect_existing_yearly_parquet(
                pq_path, expected_integrate_radiation=False
            )
            is None
        )

        ds_zarr = ext_ir.open_zarr(res_ir["_zarr"])
        assert ds_zarr.attrs["source"] == "tahmo"
        assert ds_zarr.attrs["layout"] == "ordinal_slots"
        assert ds_zarr.attrs["schema_version"] == 1
        assert ds_zarr.attrs["dataset"] == "controlled"
        assert ds_zarr["te"].attrs["slot_dim"] == "te_slot"
        assert ds_zarr["te"].attrs["sensor_id_var"] == "te_sensor_id"
        assert ds_zarr["sr"].attrs["canonical_name"] == "surface_solar_radiation_downwards"
        assert ds_zarr["sr"].attrs["units"] == "J m**-2"
        assert ds_zarr["sr"].attrs["resampling_method"] == "sum"

        # 2. save_parquet=False cache hit preserves tz-naive sorted DatetimeIndex(name="time")
        mem_dir = tmp_path / "mem_cache"
        ext_mem = TAHMOExtractor(output_dir=mem_dir, api_key="k", api_secret="s", request_delay=0.0)
        with patch.object(ext_mem, "_extract_station", return_value=sr_df) as spy_fetch:
            res_fresh = ext_mem.extract(
                "2024-05-01",
                "2024-05-01",
                stations=["TA00001"],
                save_parquet=False,
                keep_cache=True,
                generate_metadata=False,
                show_progress=False,
            )
            assert spy_fetch.call_count == 1
            res_hit = ext_mem.extract(
                "2024-05-01",
                "2024-05-01",
                stations=["TA00001"],
                save_parquet=False,
                resume=True,
                keep_cache=True,
                generate_metadata=False,
                show_progress=False,
            )
            assert spy_fetch.call_count == 1
        df_fresh = res_fresh["TA00001"]
        df_hit = res_hit["TA00001"]
        assert isinstance(df_hit.index, pd.DatetimeIndex)
        assert df_hit.index.name == "time"
        assert df_hit.index.tz is None
        assert df_hit.index.is_monotonic_increasing
        assert list(df_hit.columns) == list(df_fresh.columns)
        pd.testing.assert_index_equal(df_hit.index, df_fresh.index)

        # 3. Fail-fast CredentialsError and SSLError (never repeat across remaining stations)
        for fatal_exc in (
            CredentialsError("TAHMO DataHub", "HTTP 401"),
            requests.exceptions.SSLError("TLS failure"),
        ):
            ff_dir = tmp_path / f"ff_{type(fatal_exc).__name__}"
            ext_ff = TAHMOExtractor(
                output_dir=ff_dir, api_key="k", api_secret="s", request_delay=0.0, max_workers=1
            )
            with patch.object(ext_ff, "_extract_station", side_effect=fatal_exc) as spy_ff:
                with pytest.raises(type(fatal_exc)):
                    ext_ff.extract(
                        "2024-05-01",
                        "2024-05-01",
                        stations=["TA00001", "TA00002", "TA00003"],
                        generate_metadata=False,
                        show_progress=False,
                    )
                assert spy_ff.call_count == 1

            with patch.object(ext_ff, "_extract_station", side_effect=fatal_exc) as spy_ff_st:
                with pytest.raises(type(fatal_exc)):
                    ext_ff.extract(
                        "2024-05-01",
                        "2024-05-01",
                        stations=["TA00001", "TA00002", "TA00003"],
                        parquet_layout="station",
                        generate_metadata=False,
                        show_progress=False,
                    )
                assert spy_ff_st.call_count == 1

        # 4. Legacy .station_cache guard rejects untagged cache when dataset='raw'
        leg_dir = tmp_path / "legacy_guard"
        leg_cache = leg_dir / "raw" / ".station_cache" / "2024"
        leg_cache.mkdir(parents=True)
        pd.DataFrame({"time": idx, "te_S1": [10.0, 11.0]}).to_parquet(
            leg_cache / "TA00001.parquet", index=False
        )
        ext_leg_raw = TAHMOExtractor(
            output_dir=leg_dir, api_key="k", api_secret="s", dataset="raw", request_delay=0.0
        )
        with patch.object(ext_leg_raw, "_extract_station", return_value=sr_df) as spy_leg:
            ext_leg_raw.extract(
                "2024-05-01",
                "2024-05-01",
                stations=["TA00001"],
                generate_metadata=False,
                show_progress=False,
            )
            assert spy_leg.call_count == 1

        # 5. existing_prev_path cleanup & original yearly Parquet preservation on unhandled failure
        rb_dir = tmp_path / "prev_rollback"
        (rb_dir / "controlled").mkdir(parents=True)
        seed_pq = rb_dir / "controlled" / "2024.parquet"
        pd.DataFrame(
            {
                "time": pd.date_range("2024-05-01", "2024-05-02", freq="D"),
                "station_id": "TA00001",
                "sensor_id": "S1",
                "te": np.float32(20.0),
            }
        ).to_parquet(seed_pq, index=False)
        ext_rb = TAHMOExtractor(output_dir=rb_dir, api_key="k", api_secret="s", request_delay=0.0, max_workers=1)
        with patch.object(
            ext_rb, "_extract_station", side_effect=CredentialsError("TAHMO DataHub", "HTTP 401")
        ):
            with pytest.raises(CredentialsError):
                ext_rb.extract(
                    "2024-05-01",
                    "2024-05-05",
                    stations=["TA00001", "TA00002"],
                    generate_metadata=False,
                    show_progress=False,
                    incremental=True,
                )
        assert seed_pq.exists()
        assert list((rb_dir / "controlled").glob("*.prev")) == []
        assert len(pd.read_parquet(seed_pq)) == 2

    def test_tahmo_mixed_iso8601_timestamps_pandas3(self, tmp_path: Path) -> None:
        """
        Verify mixed ISO8601 timestamp parsing (+03:00, Z, .500Z)
        under pandas 3.0 across _to_utc_naive_series, _extract_station,
        _station_df_to_semi_wide, and _write_zarr_ordinal_slots.
        """
        mixed_series = pd.Series(
            [
                "2024-06-01T03:00:00+03:00",
                "2024-06-01T00:05:00Z",
                "2024-06-01T00:10:00.500Z",
            ]
        )
        parsed = _to_utc_naive_series(mixed_series)
        assert parsed.dt.tz is None
        assert parsed.iloc[0] == pd.Timestamp("2024-06-01 00:00:00")
        assert parsed.iloc[1] == pd.Timestamp("2024-06-01 00:05:00")
        assert parsed.iloc[2] == pd.Timestamp("2024-06-01 00:10:00.500000")

        ext = TAHMOExtractor(output_dir=tmp_path, api_key="k", api_secret="s", request_delay=0.0)
        mixed_payload = {
            "results": [
                {
                    "series": [
                        {
                            "columns": ["time", "quality", "variable", "sensor", "value"],
                            "values": [
                                ["2024-06-01T03:00:00+03:00", 1, "te", "S1", 20.0],
                                ["2024-06-01T00:05:00Z", 1, "te", "S1", 21.0],
                                ["2024-06-01T00:10:00.500Z", 1, "te", "S1", 22.0],
                            ],
                        }
                    ]
                }
            ]
        }
        with patch.object(ext, "_request", return_value=mixed_payload):
            df_ex = ext._extract_station("TA00001", "2024-06-01", "2024-06-01")
        assert len(df_ex) == 3
        assert df_ex.index.tz is None
        assert pd.Timestamp("2024-06-01 00:00:00") in df_ex.index
        assert pd.Timestamp("2024-06-01 00:10:00.500000") in df_ex.index

        raw_mixed_df = pd.DataFrame(
            {
                "time": [
                    "2024-06-01T03:00:00+03:00",
                    "2024-06-01T00:05:00Z",
                    "2024-06-01T00:10:00.500Z",
                ],
                "te_S1": np.array([20.0, 21.0, 22.0], dtype=np.float32),
            }
        )
        semi = TAHMOExtractor._station_df_to_semi_wide(raw_mixed_df, "TA00001")
        assert len(semi) == 3
        assert semi["time"].dt.tz is None

        zarr_mixed = tmp_path / "mixed_iso.zarr"
        TAHMOExtractor._write_zarr_ordinal_slots(zarr_mixed, dataframes={"TA00001": raw_mixed_df})
        ds_m = ext.open_zarr(zarr_mixed)
        assert ds_m.sizes["time"] == 3
        assert pd.DatetimeIndex(ds_m["time"].values).tz is None


def test_dataset_reads_tahmo_ordinal_slot_zarr(tmp_path: Path) -> None:
    """
    Verify round-trip: TAHMOExtractor._write_zarr_ordinal_slots writes
    compact ("time", "station", "{var}_slot") Zarr arrays and MasharikiWeatherDataset
    reads them cleanly without Cartesian product explosion while preserving
    multi-sensor columns and physical values.
    """
    obs_dir = tmp_path / "obs" / "tahmo"
    meta_dir = obs_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    times = pd.date_range("2023-06-01 00:00:00", periods=4, freq="h")
    st1_df = pd.DataFrame(
        {
            "time": times,
            "te_S101": np.array([20.0, 21.0, 22.0, 23.0], dtype=np.float32),
            "te_S102": np.array([20.5, 21.5, 22.5, 23.5], dtype=np.float32),
            "pr_S201": np.array([0.0, 1.2, 0.4, 0.0], dtype=np.float32),
        }
    )
    st2_df = pd.DataFrame(
        {
            "time": times,
            "te_S301": np.array([18.0, 19.0, 20.0, 21.0], dtype=np.float32),
            "rh_S302": np.array([65.0, 66.0, 67.0, 68.0], dtype=np.float32),
        }
    )

    zarr_path = obs_dir / "2023.zarr"
    TAHMOExtractor._write_zarr_ordinal_slots(
        zarr_path,
        dataframes={"TA00001": st1_df, "TA00002": st2_df},
    )

    inst_df = pd.DataFrame(
        {
            "station_id": ["TA00001", "TA00002"],
            "latitude": [-1.28, -0.30],
            "longitude": [36.82, 36.07],
            "elevation": [1680.0, 1850.0],
            "network": ["tahmo", "tahmo"],
        }
    ).set_index("station_id")
    inst_df.to_parquet(meta_dir / "installation.parquet")

    ds = MasharikiWeatherDataset(
        root_dir=tmp_path,
        source_obs=["tahmo"],
        years=[2023],
        prefer_zarr=True,
        use_hf=False,
    )
    assert not ds.observations.empty
    assert len(ds.observations) == 4
    assert isinstance(ds.observations.columns, pd.MultiIndex)
    assert set(ds.observations.columns.get_level_values(0).unique()) == {"TA00001", "TA00002"}

    # Verify multi-sensor columns survived ordinal-slot decoding without Cartesian explosion
    ta1_params = set(ds.observations["TA00001"].columns)
    assert any("S101" in p for p in ta1_params)
    assert any("S102" in p for p in ta1_params)
    assert any("S201" in p for p in ta1_params)
    assert ds.observations.loc[times[1], ("TA00001", next(p for p in ta1_params if "S101" in p))] == pytest.approx(21.0)
    assert ds.observations.loc[times[1], ("TA00001", next(p for p in ta1_params if "S102" in p))] == pytest.approx(21.5)
    assert ds.observations.loc[times[1], ("TA00001", next(p for p in ta1_params if "S201" in p))] == pytest.approx(1.2)

    ta2_params = set(ds.observations["TA00002"].columns)
    assert any("S301" in p for p in ta2_params)
    assert any("S302" in p for p in ta2_params)
    assert ds.observations.loc[times[2], ("TA00002", next(p for p in ta2_params if "S301" in p))] == pytest.approx(20.0)
    assert ds.observations.loc[times[2], ("TA00002", next(p for p in ta2_params if "S302" in p))] == pytest.approx(67.0)
    ds.close()


def test_tahmo_tiered_output_dir_manifest_and_extract_stations_raw(tmp_path: Path) -> None:
    """
    Verify TAHMOExtractor tier directory appending, idempotency, conflict guard,
    persistent manifest.json generation/merging, and extract_stations(..., dataset='raw').
    """
    import json
    from masharikiweather.extract.pipelines import extract_stations

    base_dir = tmp_path / "obs" / "tahmo"

    ext_ctrl = TAHMOExtractor(output_dir=base_dir, api_key="k", api_secret="s", request_delay=0.0)
    ext_raw = TAHMOExtractor(
        output_dir=base_dir, api_key="k", api_secret="s", dataset="raw", request_delay=0.0
    )
    assert ext_ctrl.output_dir == base_dir / "controlled"
    assert ext_raw.output_dir == base_dir / "raw"

    # Idempotent when caller passes a path already ending in the tier name
    ext_raw_idem = TAHMOExtractor(
        output_dir=base_dir / "raw", api_key="k", api_secret="s", dataset="raw", request_delay=0.0
    )
    assert ext_raw_idem.output_dir == base_dir / "raw"

    # Conflicting tier tail raises ValueError
    with pytest.raises(ValueError, match="conflicts with dataset='raw'"):
        TAHMOExtractor(
            output_dir=base_dir / "controlled", api_key="k", api_secret="s", dataset="raw"
        )

    # Multi-year extract writes and merges manifest.json with relative filenames
    raw_endpoints: List[str] = []
    payload = {
        "results": [
            {
                "series": [
                    {
                        "columns": ["time", "quality", "variable", "sensor", "value"],
                        "values": [
                            ["2023-06-01T00:00:00Z", 1, "te", "S1", 21.0],
                            ["2023-06-01T01:00:00Z", 0, "te", "S1", 99.0],
                        ],
                    }
                ]
            }
        ]
    }
    payload_2024 = {
        "results": [
            {
                "series": [
                    {
                        "columns": ["time", "quality", "variable", "sensor", "value"],
                        "values": [
                            ["2024-06-01T00:00:00Z", 1, "te", "S1", 22.0],
                            ["2024-06-01T01:00:00Z", 0, "te", "S1", 88.0],
                        ],
                    }
                ]
            }
        ]
    }

    def _mock_raw_req(endpoint: str, params: Any = None, **kwargs: Any) -> Dict[str, Any]:
        raw_endpoints.append(endpoint)
        start_val = (params or {}).get("start", "")
        return payload_2024 if str(start_val).startswith("2024") else payload

    with patch.object(ext_raw, "_request", side_effect=_mock_raw_req):
        res1 = ext_raw.extract(
            start_date="2023-06-01",
            end_date="2023-06-01",
            stations=["TA00001"],
            generate_metadata=False,
            show_progress=False,
        )
        res2 = ext_raw.extract(
            start_date="2024-06-01",
            end_date="2024-06-01",
            stations=["TA00001"],
            generate_metadata=False,
            show_progress=False,
        )

    assert all(ep.endswith("/measurements/raw") for ep in raw_endpoints)
    assert Path(res1["2023"]) == base_dir / "raw" / "2023.parquet"
    assert Path(res2["2024"]) == base_dir / "raw" / "2024.parquet"
    df_2023 = pd.read_parquet(res1["2023"])
    assert df_2023["te"].tolist() == pytest.approx([21.0, 99.0])

    manifest_path = base_dir / "raw" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "raw"
    assert manifest["quality_control_applied"] is False
    assert manifest["include_quality_flags"] is False
    assert manifest["artifacts"]["2023"]["filename"] == "2023.parquet"
    assert manifest["artifacts"]["2024"]["filename"] == "2024.parquet"
    assert "/" not in manifest["artifacts"]["2023"]["filename"]

    # High-level extract_stations forwards dataset='raw' and writes to .../raw/
    pipe_dir = tmp_path / "pipe_obs" / "tahmo"
    with patch.object(TAHMOExtractor, "_request", return_value=payload), \
         patch.object(
             TAHMOExtractor,
             "get_stations",
             return_value=pd.DataFrame(
                 [{"station_code": "TA00001", "name": "St1", "lat": -1.2, "lon": 36.8, "country": "KE"}]
             ),
         ):
        pipe_res = extract_stations(
            source="tahmo",
            dataset="raw",
            start_date="2023-06-01",
            end_date="2023-06-01",
            stations=["TA00001"],
            output_dir=pipe_dir,
            api_key="k",
            api_secret="s",
            request_delay=0.0,
            show_progress=False,
        )
    assert Path(pipe_res["2023"]) == pipe_dir / "raw" / "2023.parquet"
    assert (pipe_dir / "raw" / "manifest.json").is_file()


def test_tahmo_include_quality_flags_and_dataset_isolation(tmp_path: Path) -> None:
    """
    Verify include_quality_flags=True retains companion <var>_quality_flag columns in
    both controlled and raw tiers, stamps Parquet/Zarr provenance, and is excluded
    from MasharikiWeatherDataset.observations physical parameter matrices.
    """
    import json
    import pyarrow.parquet as pq

    payload = {
        "results": [
            {
                "series": [
                    {
                        "columns": ["time", "quality", "variable", "sensor", "value"],
                        "values": [
                            ["2024-03-01T00:00:00Z", 1, "te", "S1", 20.0],
                            ["2024-03-01T01:00:00Z", 0, "te", "S1", 99.0],
                            ["2024-03-01T00:00:00Z", 1, "pr", None, 0.4],
                        ],
                    }
                ]
            }
        ]
    }
    mock_st = pd.DataFrame(
        [{"station_code": "TA00001", "name": "Nairobi", "lat": -1.28, "lon": 36.82, "elevation": 1680.0, "country": "KE"}]
    )

    ext_ctrl = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        dataset="controlled",
        include_quality_flags=True,
        request_delay=0.0,
    )
    ext_raw = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        dataset="raw",
        include_quality_flags=True,
        request_delay=0.0,
    )

    with patch.object(ext_ctrl, "_request", return_value=payload), \
         patch.object(ext_ctrl, "get_stations", return_value=mock_st):
        res_ctrl = ext_ctrl.extract(
            start_date="2024-03-01",
            end_date="2024-03-01",
            stations=["TA00001"],
            save_zarr=True,
            show_progress=False,
        )

    with patch.object(ext_raw, "_request", return_value=payload), \
         patch.object(ext_raw, "get_stations", return_value=mock_st):
        res_raw = ext_raw.extract(
            start_date="2024-03-01",
            end_date="2024-03-01",
            stations=["TA00001"],
            save_zarr=True,
            show_progress=False,
        )

    ctrl_pq = Path(res_ctrl["2024"])
    raw_pq = Path(res_raw["2024"])
    assert ctrl_pq.parent.name == "controlled"
    assert raw_pq.parent.name == "raw"

    assert pq.read_schema(ctrl_pq).metadata[b"mw_dataset"] == b"controlled"
    assert pq.read_schema(ctrl_pq).metadata[b"mw_include_quality_flags"] == b"True"
    assert pq.read_schema(raw_pq).metadata[b"mw_dataset"] == b"raw"
    assert pq.read_schema(raw_pq).metadata[b"mw_include_quality_flags"] == b"True"

    df_ctrl = pd.read_parquet(ctrl_pq).sort_values(["time", "sensor_id"])
    df_ctrl_s1 = df_ctrl[df_ctrl["sensor_id"] == "S1"].reset_index(drop=True)
    assert np.isnan(df_ctrl_s1.loc[1, "te"])
    assert df_ctrl_s1["te_quality_flag"].tolist() == pytest.approx([1.0, 0.0])

    df_raw = pd.read_parquet(raw_pq).sort_values(["time", "sensor_id"])
    df_raw_s1 = df_raw[df_raw["sensor_id"] == "S1"].reset_index(drop=True)
    assert df_raw_s1["te"].tolist() == pytest.approx([20.0, 99.0])
    assert df_raw_s1["te_quality_flag"].tolist() == pytest.approx([1.0, 0.0])

    z_ctrl = ext_ctrl.open_zarr(res_ctrl["_zarr"])
    assert z_ctrl.attrs["include_quality_flags"] is True
    assert z_ctrl.attrs["quality_control_applied"] is True
    assert "te_quality_flag" in z_ctrl.data_vars

    ctrl_manifest = json.loads((ctrl_pq.parent / "manifest.json").read_text(encoding="utf-8"))
    assert ctrl_manifest["include_quality_flags"] is True
    assert ctrl_manifest["quality_control_applied"] is True

    # MasharikiWeatherDataset loads each tier cleanly and drops *_quality_flag columns
    ds_ctrl = MasharikiWeatherDataset(
        root_dir=tmp_path, source_obs=["tahmo"], years=[2024], tahmo_dataset="controlled", use_hf=False
    )
    ds_raw = MasharikiWeatherDataset(
        root_dir=tmp_path, source_obs=["tahmo"], years=[2024], tahmo_dataset="raw", use_hf=False
    )
    assert all("quality_flag" not in p for _, p in ds_ctrl.observations.columns)
    assert all("quality_flag" not in p for _, p in ds_raw.observations.columns)
    assert np.isnan(
        ds_ctrl.observations.loc[pd.Timestamp("2024-03-01 01:00:00"), ("TA00001", "2m_temperature_S1")]
    )
    assert ds_raw.observations.loc[
        pd.Timestamp("2024-03-01 01:00:00"), ("TA00001", "2m_temperature_S1")
    ] == pytest.approx(99.0)
    ds_ctrl.close()
    ds_raw.close()


def test_tahmo_manifest_yearly_coverage_skips_empty_stations_and_prunes_cache(
    tmp_path: Path,
) -> None:
    """
    Verify manifest.json records per-year coverage immediately after each year compiles,
    prunes that year's intermediate cache immediately, and skips empty stations and
    partial-year edge timestamps on subsequent runs even when end_date extends.
    """
    import json

    ext = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
        max_workers=1,
    )

    calls_run1: List[Tuple[str, int]] = []

    def _mock_run1(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        yr = pd.Timestamp(start_date).year
        calls_run1.append((station_code, yr))
        if yr == 2015:
            if station_code == "TA00001":
                # Only June 2015 timestamps (not full-year edges)
                idx = pd.date_range("2015-06-01", "2015-06-05", freq="D")
                return pd.DataFrame({"te_S1": np.full(len(idx), 22.0, dtype=np.float32)}, index=idx)
            return pd.DataFrame()
        if yr == 2016:
            if station_code == "TA00002":
                raise RuntimeError("Simulated 2016 outage")
            idx = pd.date_range("2016-01-01", "2016-01-03", freq="D")
            return pd.DataFrame({"te_S1": np.full(len(idx), 23.0, dtype=np.float32)}, index=idx)
        return pd.DataFrame()

    with patch.object(ext, "_extract_station", side_effect=_mock_run1):
        res1 = ext.extract(
            start_date="2015-01-01",
            end_date="2016-12-31",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            keep_cache=False,
        )

    assert "2015" in res1 and "2016" in res1
    manifest = json.loads((ext.output_dir / "manifest.json").read_text(encoding="utf-8"))
    yc = manifest["yearly_coverage"]
    assert "2015.parquet" in yc
    assert yc["2015.parquet"]["completed_stations"] == ["TA00001"]
    assert yc["2015.parquet"]["empty_stations"] == ["TA00002"]
    assert yc["2015.parquet"]["failed_stations"] == []
    assert yc["2016.parquet"]["failed_stations"] == ["TA00002"]

    # 2015 intermediate cache was pruned immediately; 2016 cache remains due to failure
    cache_dirs = list((ext.output_dir / ".extract_cache" / "tahmo").glob("*/manifest.json"))
    assert len(cache_dirs) == 1
    rem_manifest = json.loads(cache_dirs[0].read_text(encoding="utf-8"))
    assert rem_manifest["request_params"]["year"] == 2016

    # Re-run with extended end_date into 2017: 2015 must be skipped completely (0 calls)
    calls_run2: List[Tuple[str, int]] = []

    def _mock_run2(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        yr = pd.Timestamp(start_date).year
        calls_run2.append((station_code, yr))
        idx = pd.date_range(start_date, periods=2, freq="D")
        return pd.DataFrame({"te_S1": np.full(len(idx), 24.0, dtype=np.float32)}, index=idx)

    with patch.object(ext, "_extract_station", side_effect=_mock_run2):
        res2 = ext.extract(
            start_date="2015-01-01",
            end_date="2017-01-02",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
        )

    assert "2015" in res2 and "2016" in res2 and "2017" in res2
    assert all(yr != 2015 for _, yr in calls_run2)
    # 2016 retries TA00002 (failed previously) and reuses TA00001 from cache
    assert ("TA00001", 2016) not in calls_run2
    assert ("TA00002", 2016) in calls_run2
    assert ("TA00001", 2017) in calls_run2
    assert ("TA00002", 2017) in calls_run2


def test_tahmo_per_year_cache_survives_end_date_change_and_isolates_partial_year(
    tmp_path: Path,
) -> None:
    """
    Verify per-year data-scope cache survives outer end_date changes for in-flight
    failures, while partial-year cache entries never poison subsequent full-year pulls.
    """
    ext = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
        max_workers=1,
    )

    calls_1: List[str] = []

    def _mock_2018_fail(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        yr = pd.Timestamp(start_date).year
        calls_1.append(station_code)
        if yr >= 2019:
            raise CredentialsError("TAHMO DataHub", "simulated mid-run abort")
        if station_code == "TA00003":
            raise RuntimeError("mid-year failure")
        if station_code == "TA00002":
            return pd.DataFrame()
        idx = pd.date_range("2018-01-01", periods=2, freq="D")
        return pd.DataFrame({"te_S1": np.array([20.0, 21.0], dtype=np.float32)}, index=idx)

    with patch.object(ext, "_extract_station", side_effect=_mock_2018_fail):
        with pytest.raises(CredentialsError):
            ext.extract(
                start_date="2018-01-01",
                end_date="2026-12-02",
                stations=["TA00001", "TA00002", "TA00003"],
                generate_metadata=False,
                show_progress=False,
            )

    assert sorted(calls_1[:3]) == ["TA00001", "TA00002", "TA00003"]

    # Restart with extended end_date='2026-12-04': 2018 completed & empty stations must be cache hits
    calls_2: List[Tuple[str, int]] = []

    def _mock_retry(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        yr = pd.Timestamp(start_date).year
        calls_2.append((station_code, yr))
        idx = pd.date_range(start_date, periods=2, freq="D")
        return pd.DataFrame({"te_S1": np.array([22.0, 23.0], dtype=np.float32)}, index=idx)

    with patch.object(ext, "_extract_station", side_effect=_mock_retry):
        ext.extract(
            start_date="2018-01-01",
            end_date="2026-12-04",
            stations=["TA00001", "TA00002", "TA00003"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
        )

    calls_2018 = [st for st, yr in calls_2 if yr == 2018]
    assert calls_2018 == ["TA00003"]

    # Partial-year cache (Jan 1-2, 2024) must NOT satisfy full-year 2024 request
    ext_iso = TAHMOExtractor(
        output_dir=tmp_path / "iso" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
    )
    iso_calls: List[Tuple[str, str]] = []

    def _mock_iso(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        s_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        e_str = pd.Timestamp(end_date).strftime("%Y-%m-%d")
        iso_calls.append((s_str, e_str))
        idx = pd.date_range(start_date, periods=2, freq="D")
        return pd.DataFrame({"te_S1": np.array([19.0, 20.0], dtype=np.float32)}, index=idx)

    with patch.object(ext_iso, "_extract_station", side_effect=_mock_iso):
        res_part = ext_iso.extract(
            start_date="2024-01-01",
            end_date="2024-01-02",
            stations=["TA00001"],
            keep_cache=True,
            generate_metadata=False,
            show_progress=False,
        )
        # Fail-fast when finalized 2024.parquet exists with different date window
        with pytest.raises(FileExistsError):
            ext_iso.extract(
                start_date="2024-01-01",
                end_date="2024-12-31",
                stations=["TA00001"],
                resume=True,
                generate_metadata=False,
                show_progress=False,
            )
        # Remove finalized Parquet while leaving .extract_cache intact; partial cache must NOT satisfy full year
        Path(res_part["2024"]).unlink()
        ext_iso.extract(
            start_date="2024-01-01",
            end_date="2024-12-31",
            stations=["TA00001"],
            resume=True,
            generate_metadata=False,
            show_progress=False,
        )

    assert iso_calls == [
        ("2024-01-01", "2024-01-02"),
        ("2024-01-01", "2024-12-31"),
    ]


def test_tahmo_default_non_incremental_vs_explicit_incremental_with_checkpointing(
    tmp_path: Path,
) -> None:
    """
    Verify incremental=False (default) never returns or mutates an unrelated superset
    yearly Parquet, while incremental=True uses manifest yearly_coverage to skip known
    empty stations and checkpoint delta fetches across failures.
    """
    ext = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
        max_workers=1,
    )

    def _mock_base(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if station_code == "TA00002":
            return pd.DataFrame()
        idx = pd.date_range("2023-01-01", "2023-01-05", freq="D")
        return pd.DataFrame({"te_S1": np.full(len(idx), 20.0, dtype=np.float32)}, index=idx)

    # Initial pull: TA00001 (data), TA00002 (empty) for Jan 1-5
    with patch.object(ext, "_extract_station", side_effect=_mock_base):
        ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-05",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
        )

    # Non-incremental subset request for TA00003 ONLY must NOT return/merge TA00001
    def _mock_subset(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        idx = pd.date_range("2023-01-01", "2023-01-03", freq="D")
        return pd.DataFrame({"te_S1": np.full(len(idx), 25.0, dtype=np.float32)}, index=idx)

    with patch.object(ext, "_extract_station", side_effect=_mock_subset):
        # Non-incremental subset request over existing incompatible 2023.parquet must fail fast
        with pytest.raises(FileExistsError):
            ext.extract(
                start_date="2023-01-01",
                end_date="2023-01-03",
                stations=["TA00003"],
                generate_metadata=False,
                show_progress=False,
                resume=True,
                incremental=False,
            )
        # Explicit overwrite=True cleanly replaces 2023.parquet with only TA00003
        res_sub = ext.extract(
            start_date="2023-01-01",
            end_date="2023-01-03",
            stations=["TA00003"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
            overwrite=True,
            incremental=False,
        )
    df_sub = pd.read_parquet(res_sub["2023"])
    assert set(df_sub["station_id"].unique()) == {"TA00003"}

    # Reset cleanly to TA00001 (data) + TA00002 (empty) for Jan 1-5, then run incremental top-up
    ext_inc = TAHMOExtractor(
        output_dir=tmp_path / "inc" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
        max_workers=1,
    )
    with patch.object(ext_inc, "_extract_station", side_effect=_mock_base):
        ext_inc.extract(
            start_date="2023-01-01",
            end_date="2023-01-05",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
        )

    # Incremental run 1 (Jan 1-10): TA00001 succeeds for Jan 6-10, TA00002 fails for Jan 6-10
    # Neither should re-fetch Jan 1-5 (not even empty TA00002!)
    inc_calls_1: List[Tuple[str, str, str]] = []

    def _mock_inc_fail(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        s_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        e_str = pd.Timestamp(end_date).strftime("%Y-%m-%d")
        inc_calls_1.append((station_code, s_str, e_str))
        if station_code == "TA00002":
            raise RuntimeError("Delta failure")
        idx = pd.date_range(start_date, end_date, freq="D")
        return pd.DataFrame({"te_S1": np.full(len(idx), 21.0, dtype=np.float32)}, index=idx)

    with patch.object(ext_inc, "_extract_station", side_effect=_mock_inc_fail):
        ext_inc.extract(
            start_date="2023-01-01",
            end_date="2023-01-10",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            incremental=True,
        )

    assert sorted(inc_calls_1) == [
        ("TA00001", "2023-01-06", "2023-01-10"),
        ("TA00002", "2023-01-06", "2023-01-10"),
    ]

    # Incremental run 2 (resume): TA00001 already covered; ONLY TA00002 Jan 6-10 is retried
    inc_calls_2: List[Tuple[str, str, str]] = []

    def _mock_inc_recover(
        station_code: str,
        start_date: Any,
        end_date: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        s_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        e_str = pd.Timestamp(end_date).strftime("%Y-%m-%d")
        inc_calls_2.append((station_code, s_str, e_str))
        idx = pd.date_range(start_date, end_date, freq="D")
        return pd.DataFrame({"te_S1": np.full(len(idx), 22.0, dtype=np.float32)}, index=idx)

    with patch.object(ext_inc, "_extract_station", side_effect=_mock_inc_recover):
        res_inc2 = ext_inc.extract(
            start_date="2023-01-01",
            end_date="2023-01-10",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            incremental=True,
            resume=True,
        )

    assert inc_calls_2 == [("TA00002", "2023-01-06", "2023-01-10")]
    merged_inc = pd.read_parquet(res_inc2["2023"])
    assert set(merged_inc["station_id"].unique()) == {"TA00001", "TA00002"}


def test_tahmo_bbox_yearly_filename_and_manifest_coverage_isolation(
    tmp_path: Path,
) -> None:
    """
    Verify bbox remains part of the yearly Parquet filename hash and different bboxes
    maintain isolated yearly_coverage entries in manifest.json.
    """
    import json

    ext = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
    )
    ke_stations = pd.DataFrame(
        [{"station_code": "TA_KE", "name": "Kenya", "lat": -1.2, "lon": 36.8, "country": "KE"}]
    )
    ea_stations = pd.DataFrame(
        [
            {"station_code": "TA_KE", "name": "Kenya", "lat": -1.2, "lon": 36.8, "country": "KE"},
            {"station_code": "TA_UG", "name": "Uganda", "lat": 0.3, "lon": 32.6, "country": "UG"},
        ]
    )

    def _mock_get_stations(bbox: Any = None, **kwargs: Any) -> pd.DataFrame:
        if bbox is not None and bbox.lon_min > 33.0:
            return ke_stations
        return ea_stations

    def _mock_extract(station_code: str, start_date: Any, end_date: Any, **kwargs: Any) -> pd.DataFrame:
        idx = pd.date_range("2024-01-01", periods=2, freq="D")
        return pd.DataFrame({"te_S1": np.array([20.0, 21.0], dtype=np.float32)}, index=idx)

    with patch.object(ext, "get_stations", side_effect=_mock_get_stations), \
         patch.object(ext, "_extract_station", side_effect=_mock_extract):
        res_ke = ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-05",
            bbox=KENYA_BBOX,
            generate_metadata=False,
            show_progress=False,
        )
        res_ea = ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-05",
            bbox=EAST_AFRICA_BBOX,
            generate_metadata=False,
            show_progress=False,
        )

    ke_path = Path(res_ke["2024"])
    ea_path = Path(res_ea["2024"])
    assert ke_path != ea_path
    assert ke_path.name.startswith("2024_") and ea_path.name.startswith("2024_")
    assert ke_path.exists() and ea_path.exists()

    manifest = json.loads((ext.output_dir / "manifest.json").read_text(encoding="utf-8"))
    yc = manifest["yearly_coverage"]
    assert ke_path.name in yc and ea_path.name in yc
    assert yc[ke_path.name]["completed_stations"] == ["TA_KE"]
    assert yc[ea_path.name]["completed_stations"] == ["TA_KE", "TA_UG"]


def test_tahmo_fail_fast_on_untracked_or_mismatched_yearly_parquet(
    tmp_path: Path,
) -> None:
    """
    Verify incremental=False, overwrite=False fails fast with FileExistsError when a
    readable yearly Parquet already exists without matching manifest coverage or with
    mismatched stations/dates, while overwrite=True succeeds and corrupt Parquets rebuild.
    """
    # (a) Untracked pre-manifest Parquet raises FileExistsError unless overwrite=True
    untracked_dir = tmp_path / "untracked" / "obs" / "tahmo"
    ext = TAHMOExtractor(
        output_dir=untracked_dir,
        api_key="k",
        api_secret="s",
        request_delay=0.0,
    )
    seed_df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=2, freq="D"),
            "station_id": "TA00001",
            "sensor_id": "S1",
            "te": np.array([20.0, 21.0], dtype=np.float32),
        }
    )
    seed_df.to_parquet(ext.output_dir / "2024.parquet", index=False)

    def _mock_station(station_code: str, start_date: Any, end_date: Any, **kwargs: Any) -> pd.DataFrame:
        idx = pd.date_range("2024-01-01", periods=2, freq="D")
        return pd.DataFrame({"te_S1": np.array([22.0, 23.0], dtype=np.float32)}, index=idx)

    with patch.object(ext, "_extract_station", side_effect=_mock_station):
        with pytest.raises(FileExistsError):
            ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-05",
                stations=["TA00001"],
                generate_metadata=False,
                show_progress=False,
                resume=True,
                incremental=False,
            )

        # (b) overwrite=True succeeds and creates manifest tracking
        res_ow = ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-05",
            stations=["TA00001"],
            generate_metadata=False,
            show_progress=False,
            overwrite=True,
        )
        assert Path(res_ow["2024"]).exists()

        # (c) Mismatched station subset raises FileExistsError
        with pytest.raises(FileExistsError):
            ext.extract(
                start_date="2024-01-01",
                end_date="2024-01-05",
                stations=["TA00001", "TA00002"],
                generate_metadata=False,
                show_progress=False,
                resume=True,
                incremental=False,
            )

    # (d) Corrupt unreadable Parquet still rebuilds cleanly
    (ext.output_dir / "2024.parquet").write_bytes(b"CORRUPT_PARQUET")
    with patch.object(ext, "_extract_station", side_effect=_mock_station):
        res_rebuilt = ext.extract(
            start_date="2024-01-01",
            end_date="2024-01-05",
            stations=["TA00001"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
            incremental=False,
        )
    assert Path(res_rebuilt["2024"]).exists()
    assert pd.read_parquet(res_rebuilt["2024"])["te"].iloc[0] == pytest.approx(22.0)


def test_tahmo_all_empty_year_persisted_in_manifest_and_skipped(
    tmp_path: Path,
) -> None:
    """
    Verify an all-empty year records yearly_coverage in manifest.json, cleans up its
    year cache immediately, and makes 0 API calls on subsequent resume=True runs
    under both incremental=False and incremental=True.
    """
    import json

    ext = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
        max_workers=1,
    )
    calls: List[str] = []

    def _mock_empty(station_code: str, start_date: Any, end_date: Any, **kwargs: Any) -> pd.DataFrame:
        calls.append(station_code)
        return pd.DataFrame()

    with patch.object(ext, "_extract_station", side_effect=_mock_empty):
        res1 = ext.extract(
            start_date="2014-01-01",
            end_date="2014-12-31",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            keep_cache=False,
        )
    assert res1 == {}
    assert not (ext.output_dir / "2014.parquet").exists()
    assert sorted(calls) == ["TA00001", "TA00002"]

    # Cache was cleaned up immediately because 0 failures occurred
    assert not list((ext.output_dir / ".extract_cache" / "tahmo").glob("*/manifest.json"))

    manifest = json.loads((ext.output_dir / "manifest.json").read_text(encoding="utf-8"))
    yc = manifest["yearly_coverage"]["2014.parquet"]
    assert yc["completed_stations"] == []
    assert yc["empty_stations"] == ["TA00001", "TA00002"]
    assert yc["failed_stations"] == []

    # Re-runs with incremental=False and incremental=True both make 0 API calls
    calls.clear()
    with patch.object(ext, "_extract_station", side_effect=_mock_empty):
        ext.extract(
            start_date="2014-01-01",
            end_date="2014-12-31",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
            incremental=False,
        )
        ext.extract(
            start_date="2014-01-01",
            end_date="2014-12-31",
            stations=["TA00001", "TA00002"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
            incremental=True,
        )
    assert calls == []


def test_tahmo_promotes_legacy_request_scoped_cache_into_year_cache(
    tmp_path: Path,
) -> None:
    """
    Verify compatible completed and empty partitions from a legacy v2 request-scoped
    .extract_cache directory are promoted into the new per-year data-scope cache,
    while failed partitions are retried.
    """
    import json
    import time
    ext = TAHMOExtractor(
        output_dir=tmp_path / "obs" / "tahmo",
        api_key="k",
        api_secret="s",
        request_delay=0.0,
        max_workers=1,
        include_quality_flags=True,
    )
    legacy_dir = ext.output_dir / ".extract_cache" / "tahmo" / "legacyhash123456"
    legacy_dir.mkdir(parents=True, exist_ok=True)

    semi_df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2018-06-01 00:00:00", "2018-06-01 01:00:00"]),
            "station_id": ["TA00001", "TA00001"],
            "sensor_id": ["S1", "S1"],
            "te": np.array([21.0, 22.0], dtype=np.float32),
        }
    )
    semi_df.to_parquet(legacy_dir / "2018_TA00001.parquet", index=False)

    legacy_manifest = {
        "schema_version": 2,
        "source": "tahmo",
        "request_hash": "legacyhash123456",
        "request_params": {
            "start_date": "2015-01-01T00:00:00",
            "end_date": "2026-12-02T23:59:59.999999",
            "bbox": {"lat_min": -18.0, "lon_min": 17.0, "lat_max": 19.0, "lon_max": 52.0},
            "variables": None,
            "parquet_layout": "yearly",
            "stations": None,
            "dataset": "controlled",
            "save_zarr": False,
            "harmonize": True,
            "integrate_radiation": False,
            "include_quality_flags": True,
        },
        "updated_at": time.time(),
        "partitions": {
            "2018/TA00001": {"status": "completed", "path": "2018_TA00001.parquet", "error": None},
            "2018/TA00002": {"status": "empty", "path": None, "error": None},
            "2018/TA00003": {"status": "failed", "path": None, "error": "simulated crash"},
        },
    }
    (legacy_dir / "manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")

    fetched: List[str] = []

    def _mock_retry(station_code: str, start_date: Any, end_date: Any, **kwargs: Any) -> pd.DataFrame:
        fetched.append(station_code)
        idx = pd.date_range("2018-07-01", periods=2, freq="h")
        return pd.DataFrame({"te_S2": np.array([24.0, 25.0], dtype=np.float32)}, index=idx)

    with patch.object(ext, "_extract_station", side_effect=_mock_retry):
        res = ext.extract(
            start_date="2018-01-01",
            end_date="2018-12-31",
            stations=["TA00001", "TA00002", "TA00003"],
            generate_metadata=False,
            show_progress=False,
            resume=True,
        )

    assert fetched == ["TA00003"]
    out_df = pd.read_parquet(res["2018"])
    assert set(out_df["station_id"].unique()) == {"TA00001", "TA00003"}
    manifest = json.loads((ext.output_dir / "manifest.json").read_text(encoding="utf-8"))
    yc = manifest["yearly_coverage"][Path(res["2018"]).name]
    assert yc["completed_stations"] == ["TA00001", "TA00003"]
    assert yc["empty_stations"] == ["TA00002"]
    assert yc["failed_stations"] == []



