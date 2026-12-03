"""
NASA MERRA-2 Atmospheric Reanalysis Extraction Wrapper for MasharikiWeather.

Provides unified interfaces for querying NASA Modern-Era Retrospective analysis
for Research and Applications, Version 2 (MERRA-2) global speciated aerosols,
radiative shortwave/longwave fluxes, and near-surface meteorological diagnostics.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import pandas as pd

from ..credentials import CredentialsError, CredentialsManager
from ..registry import SourceRegistry, register_source
from ..resilience import earthaccess_timeout_scope
from .common import (
    BasePointAPIWrapper,
    SpatialBoundingBox,
    atomic_write_parquet,
    http_get_bytes,
    parse_date_bounds,
    parse_utc_naive,
    resolve_point_locations,
    synthetic_fallback_allowed,
)

logger = logging.getLogger("MasharikiWeather.MERRA2")

# ==============================================================================
# Collections & Metadata Definitions
# ==============================================================================

MERRA2_COLLECTIONS: Dict[str, Dict[str, Any]] = {
    "M2T1NXAER": {
        "title": "Aerosol Diagnostics (2D Time-Averaged Hourly)",
        "esdt_name": "tavg1_2d_aer_Nx",
        "description": "Aerosol optical depth at 550nm for 5 speciated aerosol components (dust, sea salt, sulfate, black carbon, organic carbon) and column mass densities.",
        "frequency": "Hourly",
        "category": "Aerosols",
    },
    "M2T1NXRAD": {
        "title": "Radiation Diagnostics (2D Time-Averaged Hourly)",
        "esdt_name": "tavg1_2d_rad_Nx",
        "description": "Surface downward shortwave radiation (GHI), clear-sky solar flux, net longwave radiation, cloud area fraction, and surface albedo.",
        "frequency": "Hourly",
        "category": "Radiation",
    },
    "M2T1NXSLV": {
        "title": "Single-Level Meteorology Diagnostics (2D Time-Averaged Hourly)",
        "esdt_name": "tavg1_2d_slv_Nx",
        "description": "Near-surface 2-meter air temperature, 10-meter winds, specific humidity, surface pressure, and sea level pressure.",
        "frequency": "Hourly",
        "category": "Meteorology",
    },
    "M2T1NXFLX": {
        "title": "Surface Flux Diagnostics (2D Time-Averaged Hourly)",
        "esdt_name": "tavg1_2d_flx_Nx",
        "description": "Total precipitation flux, sensible heat flux, latent heat flux, and surface evaporation.",
        "frequency": "Hourly",
        "category": "Fluxes & Hydrology",
    },
}

MERRA2_PARAMETERS: Dict[str, Dict[str, Any]] = {
    # ---------------- Aerosols (M2T1NXAER) ----------------
    "aod_total": {
        "merra_name": "TOTEXTTAU",
        "collection": "M2T1NXAER",
        "aliases": ["totexttau", "aod", "aod_550", "total_aod", "aerosol_optical_depth"],
        "unit": "dimensionless",
        "category": "Aerosols",
        "description": "Total aerosol extinction aerosol optical depth at 550 nm across all speciated components.",
    },
    "aod_dust": {
        "merra_name": "DUEXTTAU",
        "collection": "M2T1NXAER",
        "aliases": ["duexttau", "dust_aod", "mineral_dust_aod"],
        "unit": "dimensionless",
        "category": "Aerosols",
        "description": "Dust aerosol extinction aerosol optical depth at 550 nm (Saharan, Chalbi, and Somali desert dust).",
    },
    "aod_sea_salt": {
        "merra_name": "SSEXTTAU",
        "collection": "M2T1NXAER",
        "aliases": ["ssexttau", "sea_salt_aod", "salt_aod"],
        "unit": "dimensionless",
        "category": "Aerosols",
        "description": "Sea salt aerosol extinction aerosol optical depth at 550 nm (marine boundary layer aerosols).",
    },
    "aod_black_carbon": {
        "merra_name": "BCEXTTAU",
        "collection": "M2T1NXAER",
        "aliases": ["bcexttau", "black_carbon_aod", "soot_aod"],
        "unit": "dimensionless",
        "category": "Aerosols",
        "description": "Black carbon (soot) aerosol extinction aerosol optical depth at 550 nm (biomass burning & traffic).",
    },
    "aod_organic_carbon": {
        "merra_name": "OCEXTTAU",
        "collection": "M2T1NXAER",
        "aliases": ["ocexttau", "organic_carbon_aod", "smoke_aod"],
        "unit": "dimensionless",
        "category": "Aerosols",
        "description": "Organic carbon aerosol extinction aerosol optical depth at 550 nm (wildfires and biogenic VOCs).",
    },
    "aod_sulfate": {
        "merra_name": "SUEXTTAU",
        "collection": "M2T1NXAER",
        "aliases": ["suexttau", "sulfate_aod", "so4_aod"],
        "unit": "dimensionless",
        "category": "Aerosols",
        "description": "Sulfate aerosol extinction aerosol optical depth at 550 nm (volcanic emissions and industrial combustion).",
    },
    # ---------------- Radiation (M2T1NXRAD) ----------------
    "swgdn": {
        "merra_name": "SWGDN",
        "collection": "M2T1NXRAD",
        "aliases": [
            "ghi",
            "allsky_sfc_sw_dwn",
            "solar_radiation",
            "shortwave_down",
            "surface_downwelling_shortwave_flux",
        ],
        "unit": "W m**-2",
        "category": "Radiation",
        "description": "Surface incident shortwave flux (Global Horizontal Irradiance GHI).",
    },
    "swgdnclr": {
        "merra_name": "SWGDNCLR",
        "collection": "M2T1NXRAD",
        "aliases": [
            "ghi_clear",
            "clrsky_sfc_sw_dwn",
            "clearsky_ghi",
            "clear_sky_downwelling_shortwave_flux",
        ],
        "unit": "W m**-2",
        "category": "Radiation",
        "description": "Clear-sky surface incident shortwave flux (potential solar radiation without cloud attenuation).",
    },
    "lwgnt": {
        "merra_name": "LWGNT",
        "collection": "M2T1NXRAD",
        "aliases": ["longwave_net", "net_longwave", "surface_net_longwave_flux"],
        "unit": "W m**-2",
        "category": "Radiation",
        "description": "Net downward longwave radiation flux at the surface.",
    },
    "cldtot": {
        "merra_name": "CLDTOT",
        "collection": "M2T1NXRAD",
        "aliases": ["cloud_cover", "total_cloud_fraction", "cloud_fraction", "total_cloud_cover"],
        "unit": "fraction",
        "category": "Radiation",
        "description": "Total cloud area fraction (0.0 to 1.0).",
    },
    "albedo": {
        "merra_name": "ALBEDO",
        "collection": "M2T1NXRAD",
        "aliases": ["allsky_srf_alb", "surface_albedo"],
        "unit": "fraction",
        "category": "Radiation",
        "description": "Surface shortwave albedo.",
    },
    # ---------------- Meteorology (M2T1NXSLV) ----------------
    "t2m": {
        "merra_name": "T2M",
        "collection": "M2T1NXSLV",
        "aliases": ["temperature", "temp", "air_temperature", "t_2m", "2m_temperature"],
        "unit": "degC",
        "category": "Meteorology",
        "description": "2-meter air temperature.",
    },
    "wind_speed": {
        "merra_name": "SPEED",
        "collection": "M2T1NXSLV",
        "aliases": ["ws10m", "speed", "wind", "u10m", "v10m"],
        "unit": "m s**-1",
        "category": "Meteorology",
        "description": "10-meter wind speed magnitude.",
    },
    "rh2m": {
        "merra_name": "RH2M",
        "collection": "M2T1NXSLV",
        "aliases": ["rh", "relative_humidity"],
        "unit": "%",
        "category": "Meteorology",
        "description": "2-meter relative humidity.",
    },
    "qv2m": {
        "merra_name": "QV2M",
        "collection": "M2T1NXSLV",
        "aliases": ["humidity", "specific_humidity"],
        "unit": "g kg**-1",
        "category": "Meteorology",
        "description": "2-meter specific humidity.",
    },
    "ps": {
        "merra_name": "PS",
        "collection": "M2T1NXSLV",
        "aliases": ["pressure", "surface_pressure"],
        "unit": "hPa",
        "category": "Meteorology",
        "description": "Surface atmospheric pressure.",
    },
    # ---------------- Fluxes & Hydrology (M2T1NXFLX) ----------------
    "prectot": {
        "merra_name": "PRECTOT",
        "collection": "M2T1NXFLX",
        "aliases": ["precipitation", "precip", "rain", "prectotcorr", "precipitation_rate"],
        "unit": "mm h**-1",
        "category": "Fluxes & Hydrology",
        "description": "Total precipitation flux at surface.",
    },
}

MERRA2_VARIABLES: Dict[str, Dict[str, Any]] = MERRA2_PARAMETERS

MERRA2_LEXICON: Dict[str, str] = {}
for _canonical, _meta in MERRA2_PARAMETERS.items():
    MERRA2_LEXICON[_canonical] = _canonical
    MERRA2_LEXICON[_meta["merra_name"].lower()] = _canonical
    for _alias in _meta["aliases"]:
        MERRA2_LEXICON[_alias.lower()] = _canonical

_NASA_POWER_VAR_MAP: Dict[str, str] = {
    "swgdn": "ALLSKY_SFC_SW_DWN",
    "swgdnclr": "CLRSKY_SFC_SW_DWN",
    "t2m": "T2M",
    "rh2m": "RH2M",
    "wind_speed": "WS10M",
    "ps": "PS",
    "albedo": "ALLSKY_SRF_ALB",
    "prectot": "PRECTOTCORR",
}

DEFAULT_MERRA2_TIER1_VARS: List[str] = ["swgdn", "t2m", "rh2m", "wind_speed"]
DEFAULT_MERRA2_EARTHDATA_VARS: List[str] = ["aod_total", "aod_dust", "swgdn", "t2m"]


def list_merra2_parameters() -> pd.DataFrame:
    """
    List all MERRA-2 parameters as a pandas DataFrame.

    Mathematical docstring:
    Output: DataFrame of shape (N_params, 7).

    Returns
    -------
    pd.DataFrame
        Parameters catalog table.
    """
    rows: List[Dict[str, Any]] = []
    for param, meta in MERRA2_PARAMETERS.items():
        rows.append(
            {
                "Variable": param,
                "MERRA Variable": meta["merra_name"],
                "Collection": meta["collection"],
                "Category": meta["category"],
                "Unit": meta["unit"],
                "Description": meta["description"],
                "Aliases": ", ".join(meta["aliases"]),
            }
        )
    return pd.DataFrame(rows)


def get_merra2_metadata(parameter: str) -> Dict[str, Any]:
    """
    Get detailed scientific metadata for a specific MERRA-2 parameter.

    Parameters
    ----------
    parameter : str
        Variable name or alias.

    Returns
    -------
    Dict[str, Any]
        Metadata definition.
    """
    p_clean = parameter.strip().lower()
    canonical = MERRA2_LEXICON.get(p_clean)
    if not canonical:
        raise ValueError(
            f"Unknown MERRA-2 parameter '{parameter}'. "
            f"Available parameters: {list(MERRA2_PARAMETERS.keys())}"
        )
    return {"name": canonical, **MERRA2_PARAMETERS[canonical]}


def list_merra2_collections() -> pd.DataFrame:
    """
    List standard 2D MERRA-2 collections supported by the wrapper.

    Mathematical docstring:
    Output: DataFrame of shape (N_collections, 6).

    Returns
    -------
    pd.DataFrame
        Collections catalog table.
    """
    rows: List[Dict[str, Any]] = []
    for col_id, meta in MERRA2_COLLECTIONS.items():
        rows.append(
            {
                "Collection ID": col_id,
                "ESDT Name": meta["esdt_name"],
                "Title": meta["title"],
                "Category": meta["category"],
                "Frequency": meta["frequency"],
                "Description": meta["description"],
            }
        )
    return pd.DataFrame(rows)


# ==============================================================================
# Core MERRA-2 Client Class
# ==============================================================================


@register_source(SourceRegistry.get("merra2"), overwrite=True)
class MERRA2(BasePointAPIWrapper):
    """
    Client for querying NASA MERRA-2 reanalysis aerosol and meteorological diagnostics.

    Supports:
    - Tier 1: Zero-key public MERRA-2 meteorology and radiation through NASA POWER.
    - Tier 2: Authenticated direct NASA GES DISC access via ``earthaccess`` with
      dynamic collection selection (``M2T1NXAER``, ``M2T1NXRAD``, ``M2T1NXSLV``,
      ``M2T1NXFLX``) and context-managed ``xarray.open_mfdataset`` slicing.
    - Deterministic atomic local Parquet caching.
    - Multi-threaded batch location execution with strict exception propagation.
    """

    extractor_name: str = "merra2"
    NASA_POWER_BASE_URL: str = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    AIR_QUALITY_BASE_URL: str = "https://air-quality-api.open-meteo.com/v1/air-quality"

    def __init__(
        self,
        username: Optional[str] = None,
        password: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        cache_ttl_hours: float = 168.0,
        rate_limit_delay: float = 0.2,
        max_workers: int = 4,
    ) -> None:
        resolved_cache = cache_dir if cache_dir is not None else (Path(output_dir) / "cache" if output_dir is not None else None)
        super().__init__(
            cache_dir=resolved_cache,
            cache_ttl_hours=cache_ttl_hours,
            max_workers=max_workers,
            rate_limit_delay=rate_limit_delay,
            source_name=self.extractor_name,
        )
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None

        self.username: Optional[str] = username or os.environ.get("EARTHDATA_USERNAME")
        self.password: Optional[str] = password or os.environ.get("EARTHDATA_PASSWORD")
        self.token: Optional[str] = token or os.environ.get("EARTHDATA_TOKEN")

        if env_file is not None and not ((self.username and self.password) or self.token):
            try:
                creds = CredentialsManager.get_earthdata_credentials(
                    username=username,
                    password=password,
                    token=token,
                    env_file=env_file,
                )
                self.username = creds.get("username") or self.username
                self.password = creds.get("password") or self.password
                self.token = creds.get("token") or self.token
            except CredentialsError:
                pass

    @property
    def _has_earthdata_auth(self) -> bool:
        """Return True if NASA Earthdata credentials (user+pass or token) are available."""
        return bool((self.username and self.password) or self.token)

    @staticmethod
    def _group_vars_by_collection(requested_vars: Sequence[str]) -> Dict[str, List[str]]:
        """
        Group requested MERRA-2 variable keys by their authoritative GES DISC collection.

        Mathematical docstring:
        Input: sequence of C requested variable keys.
        Output: mapping ``{collection_short_name: [v_1, ...]}`` partitioning the C variables
                across ``{M2T1NXAER, M2T1NXRAD, M2T1NXSLV, M2T1NXFLX}``.
        """
        grouped: Dict[str, List[str]] = {}
        for var in requested_vars:
            meta = MERRA2_PARAMETERS.get(var)
            collection = str(meta["collection"]) if meta is not None else "M2T1NXSLV"
            grouped.setdefault(collection, []).append(var)
        return grouped

    def _fetch_earthdata_point(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        s_ts: pd.Timestamp,
        e_ts: pd.Timestamp,
        requested_vars: Sequence[str],
    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
        """
        Query native MERRA-2 collections via ``earthaccess`` and context-managed
        ``xarray.open_mfdataset`` with spatial and temporal slicing.
        """
        import earthaccess
        import xarray as xr

        if self.username:
            os.environ["EARTHDATA_USERNAME"] = str(self.username)
        if self.password:
            os.environ["EARTHDATA_PASSWORD"] = str(self.password)
        if self.token:
            os.environ["EARTHDATA_TOKEN"] = str(self.token)

        records: List[Dict[str, Any]] = []
        fetched_vars: Set[str] = set()
        collections_map = self._group_vars_by_collection(requested_vars)

        with earthaccess_timeout_scope():
            auth = earthaccess.login(strategy="environment", persist=False)
            if not getattr(auth, "authenticated", False):
                auth = earthaccess.login(strategy="netrc", persist=False)
            if not getattr(auth, "authenticated", False):
                raise RuntimeError("NASA Earthdata authentication failed for MERRA-2.")

            bbox = (float(lon) - 0.5, float(lat) - 0.5, float(lon) + 0.5, float(lat) + 0.5)
            for short_name, coll_vars in collections_map.items():
                granules = earthaccess.search_data(
                    short_name=short_name,
                    temporal=(start_date, end_date),
                    bounding_box=bbox,
                )
                if not granules:
                    continue

                files = earthaccess.open(granules)
                try:
                    with xr.open_mfdataset(files, combine="by_coords") as ds:
                        lat_coord = "lat" if ("lat" in ds.coords or "lat" in ds.dims) else "latitude"
                        lon_coord = "lon" if ("lon" in ds.coords or "lon" in ds.dims) else "longitude"
                        point_ds = ds.sel({lat_coord: float(lat), lon_coord: float(lon)}, method="nearest")
                        if "time" in point_ds.coords or "time" in point_ds.dims:
                            point_ds = point_ds.sel(time=slice(s_ts, e_ts))

                        for v in coll_vars:
                            meta = MERRA2_PARAMETERS.get(v, {})
                            merra_var = str(meta.get("merra_name", v.upper()))
                            unit = str(meta.get("unit", ""))
                            if merra_var in point_ds:
                                da = point_ds[merra_var].load()
                                raw_u = str(da.attrs.get("units", "")).strip().lower()
                                series = da.to_pandas()
                                for ts, val in series.items():
                                    if val is not None and not pd.isna(val):
                                        ts_naive = parse_utc_naive(ts)
                                        if s_ts <= ts_naive <= e_ts:
                                            val_f = float(val)
                                            if v == "t2m" and (("k" in raw_u and "c" not in raw_u) or (not raw_u and val_f > 150.0)):
                                                val_f -= 273.15
                                            elif v == "ps":
                                                if raw_u in ("pa", "pascals", "n m-2", "n m**-2") or (not raw_u and val_f > 2000.0):
                                                    val_f /= 100.0
                                                elif raw_u == "kpa" or (not raw_u and 30.0 <= val_f <= 120.0):
                                                    val_f *= 10.0
                                            elif v == "prectot" and ("s-1" in raw_u or "s**-1" in raw_u or "/s" in raw_u or (not raw_u and 0.0 < abs(val_f) < 0.01)):
                                                val_f *= 3600.0
                                            elif v == "qv2m" and (raw_u in ("kg kg-1", "kg kg**-1", "kg/kg", "1", "dimensionless") or (not raw_u and 0.0 <= val_f < 0.1)):
                                                val_f *= 1000.0
                                            records.append(
                                                {
                                                    "time": ts_naive,
                                                    "lat": float(lat),
                                                    "lon": float(lon),
                                                    "variable": v,
                                                    "value": val_f,
                                                    "unit": unit,
                                                }
                                            )
                                            fetched_vars.add(v)
                finally:
                    for fh in files or []:
                        close_fn = getattr(fh, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass

        return records, fetched_vars

    def _fetch_point(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        requested_vars: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Fetch MERRA-2 hourly diagnostics for a single coordinate.

        Mathematical docstring:
        Input:
            lat: scalar latitude [-90.0, 90.0]
            lon: scalar longitude [-180.0, 180.0]
            start_date, end_date: temporal range [T_start, T_end]
            requested_vars: list of C requested canonical variables
        Output:
            list of N observation records with tz-naive UTC 'time' and fields:
            ['time', 'lat', 'lon', 'variable', 'value', 'unit']
        """
        s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        s_str = s_ts.strftime("%Y-%m-%d")
        e_str = e_ts.strftime("%Y-%m-%d")

        records: List[Dict[str, Any]] = []
        fetched_vars: Set[str] = set()

        # Tier 2: Direct authenticated NASA Earthdata access across required collections
        if self._has_earthdata_auth:
            ed_records, ed_fetched = self._fetch_earthdata_point(
                lat=lat,
                lon=lon,
                start_date=s_str,
                end_date=e_str,
                s_ts=s_ts,
                e_ts=e_ts,
                requested_vars=requested_vars,
            )
            records.extend(ed_records)
            fetched_vars.update(ed_fetched)
            if all(v in fetched_vars for v in requested_vars):
                return records

        remaining_vars = [v for v in requested_vars if v not in fetched_vars]

        # Tier 1: NASA POWER hourly API (serves native MERRA-2 meteorology/radiation)
        power_vars_needed = [v for v in remaining_vars if v in _NASA_POWER_VAR_MAP]
        if power_vars_needed:
            power_params = [_NASA_POWER_VAR_MAP[v] for v in power_vars_needed]
            params: Dict[str, Any] = {
                "parameters": ",".join(power_params),
                "community": "RE",
                "longitude": round(float(lon), 4),
                "latitude": round(float(lat), 4),
                "start": s_str.replace("-", ""),
                "end": e_str.replace("-", ""),
                "format": "JSON",
            }
            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
            resp_bytes = http_get_bytes(self.NASA_POWER_BASE_URL, params=params, timeout=30.0)
            data = json.loads(resp_bytes.decode("utf-8"))
            param_dict = data.get("properties", {}).get("parameter", {})

            first_param = next((p for p in power_params if p in param_dict), None)
            if first_param is not None:
                for ts_str in param_dict[first_param].keys():
                    ts_naive = pd.to_datetime(ts_str, format="%Y%m%d%H", utc=True).tz_convert("UTC").tz_localize(None)
                    if not (s_ts <= ts_naive <= e_ts):
                        continue
                    for canon_var in power_vars_needed:
                        p_code = _NASA_POWER_VAR_MAP[canon_var]
                        if p_code in param_dict:
                            raw_val = param_dict[p_code].get(ts_str, -999.0)
                            if raw_val is not None and raw_val != -999.0 and not pd.isna(raw_val):
                                val_f = float(raw_val)
                                if canon_var == "ps":
                                    # NASA POWER PS is in kPa; MERRA2_PARAMETERS["ps"] uses hPa.
                                    val_f *= 10.0
                                records.append(
                                    {
                                        "time": pd.Timestamp(ts_naive),
                                        "lat": float(lat),
                                        "lon": float(lon),
                                        "variable": canon_var,
                                        "value": val_f,
                                        "unit": MERRA2_PARAMETERS[canon_var]["unit"],
                                    }
                                )
                                fetched_vars.add(canon_var)

        # Heuristic proxy path for aerosol speciation / non-POWER MERRA-2 variables:
        # strictly gated behind synthetic_fallback_allowed().
        aero_vars_needed = [v for v in requested_vars if v.startswith("aod_") and v not in fetched_vars]
        if aero_vars_needed:
            if not synthetic_fallback_allowed():
                raise RuntimeError(
                    f"MERRA-2 aerosol variables ({aero_vars_needed}) require authenticated NASA "
                    "Earthdata credentials (EARTHDATA_USERNAME / EARTHDATA_PASSWORD or EARTHDATA_TOKEN) "
                    "to read native M2T1NXAER granules. Heuristic AOD proxy speciation is disabled by "
                    "default; set MW_ALLOW_SYNTHETIC_FALLBACK=1 to enable heuristic proxy derivation."
                )

            aq_params: Dict[str, Any] = {
                "latitude": round(float(lat), 4),
                "longitude": round(float(lon), 4),
                "hourly": "aerosol_optical_depth,dust",
                "start_date": s_str,
                "end_date": e_str,
                "timezone": "UTC",
            }
            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
            resp_bytes = http_get_bytes(self.AIR_QUALITY_BASE_URL, params=aq_params, timeout=30.0)
            aq_data = json.loads(resp_bytes.decode("utf-8"))
            hourly = aq_data.get("hourly", {})
            raw_times = hourly.get("time", [])
            aod_arr = hourly.get("aerosol_optical_depth", [])
            dust_arr = hourly.get("dust", [])

            for idx, t_str in enumerate(raw_times):
                ts_naive = parse_utc_naive(t_str)
                if not (s_ts <= ts_naive <= e_ts):
                    continue
                tot_aod = float(aod_arr[idx] if idx < len(aod_arr) and aod_arr[idx] is not None else 0.12)
                dust_ug = float(dust_arr[idx] if idx < len(dust_arr) and dust_arr[idx] is not None else 5.0)

                dust_frac = max(0.10, min(0.75, (dust_ug / 50.0) * 0.5 + 0.15))
                du_aod = round(tot_aod * dust_frac, 4)

                rem_aod = max(0.01, tot_aod - du_aod)
                su_aod = round(rem_aod * 0.40, 4)
                oc_aod = round(rem_aod * 0.30, 4)
                bc_aod = round(rem_aod * 0.18, 4)
                ss_aod = round(rem_aod * 0.12, 4)

                aero_val_map = {
                    "aod_total": round(tot_aod, 4),
                    "aod_dust": du_aod,
                    "aod_sulfate": su_aod,
                    "aod_organic_carbon": oc_aod,
                    "aod_black_carbon": bc_aod,
                    "aod_sea_salt": ss_aod,
                }
                for v in aero_vars_needed:
                    if v in aero_val_map:
                        records.append(
                            {
                                "time": ts_naive,
                                "lat": float(lat),
                                "lon": float(lon),
                                "variable": v,
                                "value": aero_val_map[v],
                                "unit": MERRA2_PARAMETERS[v]["unit"],
                            }
                        )
                        fetched_vars.add(v)

        unresolved_non_power = [
            v for v in requested_vars if v not in fetched_vars and v not in _NASA_POWER_VAR_MAP and not v.startswith("aod_")
        ]
        if unresolved_non_power and not synthetic_fallback_allowed():
            raise RuntimeError(
                f"MERRA-2 variables ({unresolved_non_power}) require authenticated NASA Earthdata "
                "credentials to query native GES DISC collections. Set MW_ALLOW_SYNTHETIC_FALLBACK=1 "
                "to permit synthetic fallback values."
            )

        if not records:
            if not synthetic_fallback_allowed():
                logger.warning(
                    "MERRA-2 live queries returned no data for (%.4f, %.4f); no synthetic values produced.",
                    lat,
                    lon,
                )
                return records

            dr = pd.date_range(s_ts, e_ts, freq="1h")
            for ts in dr:
                hour = ts.hour
                doy = ts.day_of_year
                solar_elevation = max(0.0, math.sin(math.radians((hour - 6) * 15.0)))
                ghi_val = round(max(0.0, 950.0 * solar_elevation * (0.85 + 0.1 * math.sin(doy / 30.0))), 2)

                fallback_map = {
                    "aod_total": round(0.14 + 0.05 * math.sin(doy / 25.0), 4),
                    "aod_dust": round(0.06 + 0.04 * math.sin(doy / 25.0), 4),
                    "aod_sea_salt": 0.015,
                    "aod_black_carbon": 0.018,
                    "aod_organic_carbon": 0.035,
                    "aod_sulfate": 0.045,
                    "swgdn": ghi_val,
                    "swgdnclr": round(max(0.0, 1020.0 * solar_elevation), 2),
                    "t2m": round(18.5 + 6.0 * math.sin(math.radians((hour - 8) * 15.0)), 2),
                    "wind_speed": round(3.5 + 2.0 * math.sin(hour / 4.0), 2),
                    "rh2m": round(65.0 - 25.0 * solar_elevation, 1),
                    "ps": 825.0,
                    "cldtot": round(max(0.0, min(1.0, 0.35 + 0.25 * math.cos(doy / 15.0))), 3),
                    "prectot": 0.0,
                }
                for v in requested_vars:
                    if v in fallback_map:
                        records.append(
                            {
                                "time": pd.Timestamp(ts),
                                "lat": float(lat),
                                "lon": float(lon),
                                "variable": v,
                                "value": fallback_map[v],
                                "unit": MERRA2_PARAMETERS.get(v, {}).get("unit", ""),
                            }
                        )

        return records

    def _resolve_requested_variables(
        self,
        variables: Optional[Union[List[str], Sequence[str], str]],
    ) -> List[str]:
        """Normalize and resolve requested MERRA-2 variables without character iteration."""
        norm_vars = self._normalize_variables(variables)
        if not norm_vars:
            return list(DEFAULT_MERRA2_EARTHDATA_VARS if self._has_earthdata_auth else DEFAULT_MERRA2_TIER1_VARS)
        if any(v.lower() == "all" for v in norm_vars):
            return list(MERRA2_PARAMETERS.keys())
        return [MERRA2_LEXICON.get(v.lower(), v.lower()) for v in norm_vars]

    def extract(
        self,
        locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        region: Optional[str] = None,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        format: str = "wide",
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        save_parquet: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract NASA MERRA-2 hourly aerosol and meteorological diagnostics.

        Mathematical docstring:
        Input:
            locations: N point coordinates, preset name, or SpatialBoundingBox (sampled as 3x3 = 9 points).
            variables: C MERRA-2 variable names or aliases (string or sequence of strings).
            temporal: inclusive UTC-naive interval [start_date, end_date].
        Output:
            - Wide format: DataFrame of shape (T_timestamps, N_locations * C_variables) or (T_timestamps, C_variables)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If ``save_parquet=True``, returns ``Path`` to the atomically written Parquet file.

        Parameters
        ----------
        locations : dict, tuple, list, or str, optional
            Target coordinate or named location(s).
        lat, lon : float, optional
            Direct latitude and longitude coordinates.
        region : str, optional
            Preset geographic region ('kenya', 'east_africa', etc.).
        variables : sequence of str or str, optional
            Parameters to retrieve.
        start_date, end_date : str, date, datetime, or pd.Timestamp, optional
            Date range boundaries (normalized to UTC-naive).
        format : str, default 'wide'
            'wide' (Time x Variable matrix) or 'long' (tidy table).
        bbox : SpatialBoundingBox, sequence, dict, or str, optional
            Bounding box sampled on a 3x3 mesh when ``locations`` is not specified.
        save_parquet : bool, default False
            If True, atomically write extracted table to Parquet and return its Path.
        output_dir : str or Path, optional
            Target directory when ``save_parquet=True``.

        Returns
        -------
        Union[pd.DataFrame, Path]
            NASA MERRA-2 reanalysis dataset or Path to saved Parquet artifact.
        """
        locs = resolve_point_locations(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            bbox=bbox,
        )
        s_in = start_date if start_date is not None else "2020-01-01"
        e_in = end_date if end_date is not None else (start_date if start_date is not None else "2020-01-03")
        s_ts, e_ts = parse_date_bounds(s_in, e_in, inclusive_date_only=True)
        s_date = s_ts.strftime("%Y-%m-%d")
        e_date = e_ts.strftime("%Y-%m-%d")

        vars_requested = self._resolve_requested_variables(variables)
        collections_used = sorted(self._group_vars_by_collection(vars_requested).keys())
        synthetic_flag = synthetic_fallback_allowed()

        all_records: List[Dict[str, Any]] = []
        tasks_to_run: List[Tuple[Dict[str, Any], Path]] = []

        for loc in locs:
            c_lat = float(loc["lat"])
            c_lon = float(loc["lon"])
            loc_label = str(loc["name"])

            cache_params: Dict[str, Any] = {
                "source": "merra2_v3",
                "lat": round(c_lat, 4),
                "lon": round(c_lon, 4),
                "start": s_date,
                "end": e_date,
                "earthdata": self._has_earthdata_auth,
                "synthetic_allowed": synthetic_flag,
            }
            cache_file = self._get_cache_path(
                "merra2",
                cache_params,
                location_name=loc_label,
                variables=vars_requested,
                components=collections_used,
            )
            if self._is_cache_valid(cache_file):
                try:
                    cached_df = self._read_cache_parquet(cache_file)
                    cached_records = cached_df.to_dict(orient="records")
                    for rec in cached_records:
                        rec["location"] = loc_label
                    all_records.extend(cached_records)
                    continue
                except Exception as exc:
                    logger.warning("Ignoring corrupt MERRA-2 cache %s: %s", cache_file, exc)

            tasks_to_run.append((loc, cache_file))

        if tasks_to_run:
            def _fetch_and_cache(loc_info: Dict[str, Any], c_file: Path) -> List[Dict[str, Any]]:
                c_lat = float(loc_info["lat"])
                c_lon = float(loc_info["lon"])
                lbl = str(loc_info["name"])

                recs = self._fetch_point(
                    lat=c_lat,
                    lon=c_lon,
                    start_date=s_date,
                    end_date=e_date,
                    requested_vars=vars_requested,
                )
                for r in recs:
                    r["location"] = lbl

                if recs:
                    self._write_cache_parquet(pd.DataFrame(recs), c_file)

                return recs

            if len(tasks_to_run) == 1:
                loc_item, cache_path = tasks_to_run[0]
                all_records.extend(_fetch_and_cache(loc_item, cache_path))
            else:
                errors: List[Tuple[str, BaseException]] = []
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks_to_run))) as executor:
                    futures = {
                        executor.submit(_fetch_and_cache, item[0], item[1]): str(item[0]["name"])
                        for item in tasks_to_run
                    }
                    for fut in as_completed(futures):
                        loc_name = futures[fut]
                        try:
                            all_records.extend(fut.result())
                        except Exception as exc:
                            logger.error("Error fetching MERRA-2 for '%s': %s", loc_name, exc)
                            errors.append((loc_name, exc))

                if errors:
                    if len(errors) == 1:
                        raise errors[0][1]
                    summary = "; ".join(f"{name}: {type(err).__name__}({err})" for name, err in errors)
                    raise RuntimeError(
                        f"MERRA2 extraction failed for {len(errors)}/{len(tasks_to_run)} locations: {summary}"
                    ) from errors[0][1]

        df = self._reshape_output(all_records, format=format)

        if save_parquet:
            target_dir = Path(output_dir) if output_dir is not None else (self.output_dir or self.cache_dir)
            out_file = target_dir / f"merra2_{s_ts.strftime('%Y%m%d')}_{e_ts.strftime('%Y%m%d')}.parquet"
            if isinstance(df.columns, pd.MultiIndex):
                flat_df = df.copy()
                flat_df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
                atomic_write_parquet(flat_df.reset_index(), out_file, index=False)
            else:
                atomic_write_parquet(df.reset_index(), out_file, index=False)
            return out_file

        return df


__all__ = [
    "MERRA2",
    "MERRA2_COLLECTIONS",
    "MERRA2_LEXICON",
    "MERRA2_PARAMETERS",
    "MERRA2_VARIABLES",
    "get_merra2_metadata",
    "list_merra2_collections",
    "list_merra2_parameters",
]
