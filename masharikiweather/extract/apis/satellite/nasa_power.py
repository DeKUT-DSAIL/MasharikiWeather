"""
NASA POWER Solar and Meteorological Satellite Data API Wrapper for MasharikiWeather.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import pandas as pd

from ..registry import SourceRegistry, register_source
from .common import (
    BasePointAPIWrapper,
    SpatialBoundingBox,
    http_get_bytes,
    parse_date_bounds,
    parse_utc_naive,
    resolve_date_window,
    resolve_point_locations,
    write_output_parquet,
)

logger = logging.getLogger("MasharikiWeather.NASAPower")

# Parameter catalog with descriptions, units, canonical aliases, and typical data latency
NASA_POWER_CATALOG: Dict[str, Dict[str, Any]] = {
    # Solar Irradiance & Radiation
    "ALLSKY_SFC_SW_DWN": {
        "aliases": ["ghi", "allsky_ghi", "solar_radiation", "solar_rad", "rad", "surface_solar"],
        "description": "All Sky Surface Shortwave Downward Irradiance (GHI)",
        "units": "W/m^2 (hourly) or kW-hr/m^2/day (daily)",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "CLRSKY_SFC_SW_DWN": {
        "aliases": ["clrsky_ghi", "clearsky_ghi", "clearsky_solar"],
        "description": "Clear Sky Surface Shortwave Downward Irradiance",
        "units": "W/m^2 (hourly) or kW-hr/m^2/day (daily)",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "ALLSKY_SFC_SW_DNI": {
        "aliases": ["dni", "direct_normal_irradiance"],
        "description": "All Sky Surface Direct Normal Irradiance",
        "units": "W/m^2 (hourly) or kW-hr/m^2/day (daily)",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "ALLSKY_SFC_SW_DIFF": {
        "aliases": ["dhi", "diffuse", "diffuse_irradiance"],
        "description": "All Sky Surface Diffuse Horizontal Irradiance",
        "units": "W/m^2 (hourly) or kW-hr/m^2/day (daily)",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "ALLSKY_KT": {
        "aliases": ["kt", "clearness_index"],
        "description": "Insolation Clearness Index (0 to 1)",
        "units": "dimensionless",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "ALLSKY_SFC_UV_INDEX": {
        "aliases": ["uv_index", "uvi"],
        "description": "All Sky Surface Ultraviolet Index",
        "units": "dimensionless",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "ALLSKY_SFC_PAR_TOT": {
        "aliases": ["par", "photosynthetically_active_radiation"],
        "description": "All Sky Surface PAR Total",
        "units": "W/m^2",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    "TOA_SW_DWN": {
        "aliases": ["toa", "toa_dwn", "extraterrestrial_radiation"],
        "description": "Top-Of-Atmosphere Shortwave Downward Flux",
        "units": "W/m^2 (hourly) or kW-hr/m^2/day (daily)",
        "community": "RE",
        "typical_latency_days": "5 to 7 days",
    },
    # Temperature & Thermal
    "T2M": {
        "aliases": ["t2m", "temp", "temperature", "2m_temperature"],
        "description": "Temperature at 2 Meters",
        "units": "degC",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "T2M_MAX": {
        "aliases": ["tmax", "max_temp", "t2m_max", "2m_temperature_max"],
        "description": "Maximum Temperature at 2 Meters",
        "units": "degC",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "T2M_MIN": {
        "aliases": ["tmin", "min_temp", "t2m_min", "2m_temperature_min"],
        "description": "Minimum Temperature at 2 Meters",
        "units": "degC",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "T2MDEW": {
        "aliases": ["t2mdew", "dew_point", "dewpoint", "2m_dewpoint_temperature"],
        "description": "Dew/Frost Point at 2 Meters",
        "units": "degC",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "T2M_RANGE": {
        "aliases": ["temp_range", "t2m_range"],
        "description": "Temperature Range at 2 Meters (Tmax - Tmin)",
        "units": "degC",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "TS": {
        "aliases": ["ts", "skin_temp", "surface_temperature", "skin_temperature"],
        "description": "Earth Skin Temperature",
        "units": "degC",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    # Moisture, Humidity & Precipitation
    "RH2M": {
        "aliases": ["rh2m", "rh", "relative_humidity"],
        "description": "Relative Humidity at 2 Meters",
        "units": "%",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "QV2M": {
        "aliases": ["qv2m", "specific_humidity"],
        "description": "Specific Humidity at 2 Meters",
        "units": "g/kg",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "PRECTOTCORR": {
        "aliases": ["precip", "precipitation", "rain", "prectotcorr", "total_precipitation"],
        "description": "Corrected Total Precipitation",
        "units": "mm/hour (hourly) or mm/day (daily)",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    # Wind & Atmospheric Pressure
    "WS10M": {
        "aliases": ["ws10m", "wind_speed", "wind"],
        "description": "Wind Speed at 10 Meters",
        "units": "m/s",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "WD10M": {
        "aliases": ["wd10m", "wind_direction", "wind_dir"],
        "description": "Wind Direction at 10 Meters",
        "units": "Degrees",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "WS50M": {
        "aliases": ["ws50m", "wind_speed_50m"],
        "description": "Wind Speed at 50 Meters",
        "units": "m/s",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    "PS": {
        "aliases": ["ps", "surface_pressure", "pressure"],
        "description": "Surface Pressure",
        "units": "kPa",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    # Cloud Cover
    "CLOUD_AMT": {
        "aliases": ["cloud_amt", "cloud_cover", "cloud", "total_cloud_cover"],
        "description": "Cloud Amount",
        "units": "%",
        "community": "RE",
        "typical_latency_days": "3 to 4 days",
    },
    # Agroclimatology & Soil Moisture
    "GWETROOT": {
        "aliases": ["gwetroot", "soil_moisture_root", "root_zone_moisture"],
        "description": "Root Zone Soil Wetness (0 to 1)",
        "units": "dimensionless",
        "community": "AG",
        "typical_latency_days": "3 to 5 days",
    },
    "GWETTOP": {
        "aliases": ["gwettop", "soil_moisture_top", "surface_soil_moisture"],
        "description": "Surface Soil Wetness (0 to 1)",
        "units": "dimensionless",
        "community": "AG",
        "typical_latency_days": "3 to 5 days",
    },
    "EVLAND": {
        "aliases": ["evland", "evaporation"],
        "description": "Evaporation Land",
        "units": "mm/day",
        "community": "AG",
        "typical_latency_days": "3 to 5 days",
    },
}

NASA_POWER_PARAMETERS: Dict[str, Dict[str, Any]] = NASA_POWER_CATALOG

# Construct reverse lexicon: canonical alias -> NASA POWER parameter code
NASA_POWER_LEXICON: Dict[str, str] = {}
for _code, _meta in NASA_POWER_CATALOG.items():
    NASA_POWER_LEXICON[_code.lower()] = _code
    for _alias in _meta["aliases"]:
        NASA_POWER_LEXICON[_alias.lower()] = _code

DEFAULT_POWER_VARS: List[str] = ["ghi", "clrsky_ghi", "dni", "dhi", "kt", "cloud_amt", "t2m"]

# Parameters defined only for daily, monthly, and climatology aggregations.
# Requesting these codes against the NASA POWER hourly endpoint fails with HTTP 422.
DAILY_ONLY_PARAMETERS: FrozenSet[str] = frozenset({"T2M_MAX", "T2M_MIN", "T2M_RANGE"})

# Maximum parameters per single API query (NASA enforced limits)
MAX_PARAMS_PER_QUERY: Dict[str, int] = {
    "hourly": 15,
    "daily": 20,
    "monthly": 20,
    "climatology": 20,
}

_CLIMATOLOGY_MONTHS: Dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def _expand_all_parameters(res_key: str) -> List[str]:
    """
    Expand ``variables='all'`` into NASA POWER parameter codes valid for ``res_key``.

    Mathematical docstring:
    Input: temporal resolution key ``res_key`` in {'hourly', 'daily', 'monthly', 'climatology'}.
    Output: List of V_valid NASA POWER parameter codes (V_valid = |catalog| - |DAILY_ONLY_PARAMETERS|
            for 'hourly', and V_valid = |catalog| otherwise).
    """
    if res_key == "hourly":
        return [code for code in NASA_POWER_CATALOG.keys() if code not in DAILY_ONLY_PARAMETERS]
    return list(NASA_POWER_CATALOG.keys())


def list_parameters() -> List[str]:
    """Return all supported friendly parameter aliases."""
    return sorted(list(NASA_POWER_LEXICON.keys()))


def get_latest_available_dates(
    lat: float = -0.398,
    lon: float = 36.958,
    variables: Optional[Union[str, Sequence[str]]] = None,
    resolution: str = "daily",
    community: str = "RE",
    lookback_days: Optional[int] = None,
    frequency: Optional[str] = None,
) -> pd.DataFrame:
    """
    Probe the live NASA POWER API to discover the latest date populated with valid
    (non-fill) data for each requested variable at the given coordinate.

    Parameters
    ----------
    lat, lon : float
        Target latitude and longitude. Defaults to Nyeri (-0.398, 36.958).
    variables : str or sequence of str, optional
        Variables to probe (or ``'all'``). Defaults to core weather and solar variables.
    resolution : str, default 'daily'
        'daily' or 'hourly'.
    community : str, default 'RE'
        'RE', 'AG', or 'SB'.
    lookback_days : int, optional
        Days to probe backwards from today's UTC timestamp.
    frequency : str, optional
        Alias for ``resolution``. Takes precedence over ``resolution`` when provided.

    Returns
    -------
    pd.DataFrame
        Table with shape (V, 6) and columns ['variable', 'code', 'latest_available_date',
        'latency_days', 'latest_value', 'units'].
    """
    effective_res = frequency if (frequency is not None and str(frequency).strip()) else resolution
    res_clean = str(effective_res).lower().strip()
    if lookback_days is None:
        lookback_days = 90 if res_clean == "hourly" else 21

    norm_vars = BasePointAPIWrapper._normalize_variables(variables)
    if norm_vars and any(v.lower() == "all" for v in norm_vars):
        vars_requested = _expand_all_parameters(res_clean)
    else:
        vars_requested = norm_vars or (
            ["temp", "tmax", "tmin", "rain", "wind", "rh", "ghi"]
            if res_clean == "daily"
            else ["temp", "wind", "rain", "rh", "pressure", "ghi", "dni", "dhi"]
        )

    nasa_params: List[str] = []
    param_to_alias: Dict[str, str] = {}
    for v in vars_requested:
        canon = v.lower().strip()
        code = NASA_POWER_LEXICON.get(canon, v.upper())
        nasa_params.append(code)
        param_to_alias[code] = canon

    nasa_params = sorted(list(set(nasa_params)))

    now = datetime.now(timezone.utc)
    end_str = now.strftime("%Y%m%d")
    start_str = (now - timedelta(days=lookback_days)).strftime("%Y%m%d")

    base_endpoint = (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        if res_clean == "hourly"
        else "https://power.larc.nasa.gov/api/temporal/daily/point"
    )
    max_chunk = MAX_PARAMS_PER_QUERY.get(res_clean, 15)
    param_chunks = [
        nasa_params[i : i + max_chunk] for i in range(0, len(nasa_params), max_chunk)
    ]

    param_dict: Dict[str, Dict[str, Any]] = {}
    for chunk in param_chunks:
        query_params: Dict[str, Any] = {
            "parameters": ",".join(chunk),
            "community": community.upper(),
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": start_str,
            "end": end_str,
            "format": "JSON",
        }
        if res_clean == "hourly":
            query_params["time-standard"] = "UTC"

        url = f"{base_endpoint}?{urllib.parse.urlencode(query_params)}"
        raw_bytes = http_get_bytes(url)
        data = json.loads(raw_bytes.decode("utf-8"))
        param_dict.update(data.get("properties", {}).get("parameter", {}))

    rows: List[Dict[str, Any]] = []
    for code, ts_dict in param_dict.items():
        valid = {dt: val for dt, val in ts_dict.items() if val is not None and float(val) != -999.0}
        alias = param_to_alias.get(code, code.lower())
        meta = NASA_POWER_CATALOG.get(code, {})
        units = meta.get("units", "unknown")

        if valid:
            latest_str = sorted(valid.keys())[-1]
            if len(latest_str) == 10:
                latest_dt = datetime.strptime(latest_str, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                latest_fmt = f"{latest_str[:4]}-{latest_str[4:6]}-{latest_str[6:8]} {latest_str[8:]}:00 UTC"
            else:
                latest_dt = datetime.strptime(latest_str, "%Y%m%d").replace(tzinfo=timezone.utc)
                latest_fmt = f"{latest_str[:4]}-{latest_str[4:6]}-{latest_str[6:]}"

            latency = (now - latest_dt).days
            rows.append({
                "variable": alias,
                "code": code,
                "latest_available_date": latest_fmt,
                "latency_days": latency,
                "latest_value": valid[latest_str],
                "units": units,
            })
        else:
            rows.append({
                "variable": alias,
                "code": code,
                "latest_available_date": f"No valid data in {lookback_days}-day window",
                "latency_days": None,
                "latest_value": None,
                "units": units,
            })

    return pd.DataFrame(rows)


def _parse_power_timestamp(t_str: str) -> Optional[pd.Timestamp]:
    """Parse a NASA POWER time key into a tz-naive UTC Timestamp, or None to skip summary keys."""
    s = str(t_str).strip()
    if len(s) == 10 and s.isdigit():
        return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:00:00")
    if len(s) == 8 and s.isdigit():
        return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]} 00:00:00")
    if len(s) == 6 and s.isdigit():
        if s[4:6] == "13":
            return None
        return pd.Timestamp(f"{s[:4]}-{s[4:6]}-01 00:00:00")
    upper = s.upper()
    if upper == "ANN":
        return None
    if upper in _CLIMATOLOGY_MONTHS:
        return pd.Timestamp(year=2000, month=_CLIMATOLOGY_MONTHS[upper], day=1)
    try:
        return parse_utc_naive(s)
    except ValueError:
        return None


@register_source(SourceRegistry.get("nasa_power"), overwrite=True)
class NASAPower(BasePointAPIWrapper):
    """
    Client for querying NASA POWER solar and meteorological telemetry.
    No API key required (public domain data).

    Supported resolutions:
    - 'hourly': Hourly solar radiation and weather
    - 'daily': Daily aggregated metrics
    - 'monthly': Monthly averages
    - 'climatology': Multi-year climatological normals

    Supported communities:
    - 'RE': Renewable Energy (default, includes solar and wind)
    - 'AG': Agroclimatology (includes soil moisture, evapotranspiration)
    - 'SB': Sustainable Buildings
    """

    extractor_name: str = "nasa_power"

    BASE_URLS: Dict[str, str] = {
        "hourly": "https://power.larc.nasa.gov/api/temporal/hourly/point",
        "daily": "https://power.larc.nasa.gov/api/temporal/daily/point",
        "monthly": "https://power.larc.nasa.gov/api/temporal/monthly/point",
        "climatology": "https://power.larc.nasa.gov/api/temporal/climatology/point",
    }

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        cache_ttl_hours: float = 168.0,
        rate_limit_delay: float = 0.2,
        max_workers: int = 4,
    ) -> None:
        effective_cache = (
            cache_dir
            if cache_dir is not None
            else (Path(output_dir) / "cache" if output_dir is not None else None)
        )
        super().__init__(
            cache_dir=effective_cache,
            cache_ttl_hours=cache_ttl_hours,
            rate_limit_delay=rate_limit_delay,
            max_workers=max_workers,
            source_name="nasa_power",
        )
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None

    def fetch_point(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        variables: Optional[Union[str, Sequence[str]]] = None,
        resolution: str = "hourly",
        community: str = "RE",
        location_name: Optional[str] = None,
        frequency: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch time series for a single (lat, lon) point.
        Automatically chunks parameters into batches if the list exceeds NASA API limits.
        When ``variables='all'`` is requested at ``hourly`` resolution, daily-only
        parameters in ``DAILY_ONLY_PARAMETERS`` are excluded to prevent HTTP 422 errors.

        Mathematical docstring:
        Input: scalar (lat, lon), date range [start_date, end_date], V requested variables.
        Output: List of (T * V_valid) record dicts with tz-naive UTC 'time' timestamps.
        """
        effective_res = frequency if (frequency is not None and str(frequency).strip()) else resolution
        res_key = str(effective_res).lower().strip()
        if res_key not in self.BASE_URLS:
            raise ValueError(
                f"Unknown resolution '{effective_res}'. Supported: {list(self.BASE_URLS.keys())}"
            )

        loc_label = location_name or f"{lat:.3f}_{lon:.3f}"
        norm_vars = self._normalize_variables(variables)
        if norm_vars and any(v.lower() == "all" for v in norm_vars):
            vars_requested = _expand_all_parameters(res_key)
        else:
            vars_requested = norm_vars if norm_vars else list(DEFAULT_POWER_VARS)

        nasa_params: List[str] = []
        param_to_canonical: Dict[str, str] = {}
        for v in vars_requested:
            canon = v.lower().strip()
            nasa_p = NASA_POWER_LEXICON.get(canon, v.upper())
            nasa_params.append(nasa_p)
            param_to_canonical[nasa_p] = canon

        nasa_params = sorted(list(set(nasa_params)))

        cache_key: Dict[str, Any] = {
            "source": "nasa_power",
            "res": res_key,
            "community": community.upper(),
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "start": start_date,
            "end": end_date,
            "params": nasa_params,
        }
        cache_file = self._get_cache_path(
            "power",
            cache_key,
            location_name=loc_label,
            variables=vars_requested,
        )
        if self._is_cache_valid(cache_file):
            try:
                cached_df = self._read_cache_parquet(cache_file)
                return cached_df.to_dict(orient="records")
            except Exception:
                pass

        max_chunk = MAX_PARAMS_PER_QUERY.get(res_key, 15)
        param_chunks = [
            nasa_params[i : i + max_chunk] for i in range(0, len(nasa_params), max_chunk)
        ]

        records: List[Dict[str, Any]] = []
        base_url = self.BASE_URLS[res_key]

        s_clean = start_date.replace("-", "")
        e_clean = end_date.replace("-", "")
        s_ts_clip: Optional[pd.Timestamp] = None
        e_ts_clip: Optional[pd.Timestamp] = None
        if res_key in ("hourly", "daily"):
            s_ts_clip, e_ts_clip = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        if res_key in ("monthly", "climatology"):
            s_param = s_clean[:4]
            e_param = e_clean[:4]
        else:
            s_param = s_clean[:8]
            e_param = e_clean[:8]

        for chunk in param_chunks:
            query_dict: Dict[str, Any] = {
                "parameters": ",".join(chunk),
                "community": community.upper(),
                "longitude": f"{lon:.4f}",
                "latitude": f"{lat:.4f}",
                "format": "JSON",
            }
            if res_key == "hourly":
                query_dict["time-standard"] = "UTC"
            if res_key != "climatology":
                query_dict["start"] = s_param
                query_dict["end"] = e_param

            url = f"{base_url}?{urllib.parse.urlencode(query_dict)}"

            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
            raw_bytes = http_get_bytes(url)
            data = json.loads(raw_bytes.decode("utf-8"))

            param_dict = data.get("properties", {}).get("parameter", {})

            for p_name, ts_dict in param_dict.items():
                canon_var = param_to_canonical.get(p_name, p_name.lower())
                for t_str, val in ts_dict.items():
                    if val is None or float(val) == -999.0:
                        continue

                    dt = _parse_power_timestamp(t_str)
                    if dt is None:
                        continue
                    if s_ts_clip is not None and e_ts_clip is not None:
                        if not (s_ts_clip <= dt <= e_ts_clip):
                            continue

                    records.append({
                        "time": dt,
                        "location": loc_label,
                        "lat": float(lat),
                        "lon": float(lon),
                        "variable": canon_var,
                        "value": float(val),
                    })

        if records:
            self._write_cache_parquet(pd.DataFrame(records), cache_file)

        return records

    def extract(
        self,
        locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        region: Optional[str] = None,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        resolution: str = "hourly",
        community: str = "RE",
        format: str = "wide",
        output_dir: Optional[Union[str, Path]] = None,
        save_parquet: bool = False,
        frequency: Optional[str] = None,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract NASA POWER solar and meteorological time series across one or more locations.

        ``frequency`` is accepted as an alias for ``resolution`` and takes precedence when
        explicitly provided.

        Mathematical docstring:
        Input:
            locations / bbox: N target coordinates (defaults to bbox centroid or Kenya centroid).
            start_date, end_date: inclusive UTC-naive temporal interval [T_start, T_end].
            variables: C requested variable names or aliases (single string, sequence, or 'all').
        Output shape:
            - Wide format: DataFrame of shape (T_timestamps, N * C) or (T_timestamps, C)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If save_parquet=True: Path to atomically written Parquet file.
        """
        effective_resolution = (
            frequency if (frequency is not None and str(frequency).strip()) else resolution
        )
        locs = resolve_point_locations(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            bbox=bbox,
        )
        s_date, e_date, s_ts, e_ts = resolve_date_window(
            start_date=start_date,
            end_date=end_date,
            default_start="2024-01-01",
            default_end="2024-01-07",
        )

        all_records: List[Dict[str, Any]] = []

        if len(locs) == 1:
            loc = locs[0]
            all_records = self.fetch_point(
                lat=loc["lat"],
                lon=loc["lon"],
                start_date=s_date,
                end_date=e_date,
                variables=variables,
                resolution=effective_resolution,
                community=community,
                location_name=loc["name"],
            )
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(locs))) as executor:
                futures = [
                    executor.submit(
                        self.fetch_point,
                        lat=loc["lat"],
                        lon=loc["lon"],
                        start_date=s_date,
                        end_date=e_date,
                        variables=variables,
                        resolution=effective_resolution,
                        community=community,
                        location_name=loc["name"],
                    )
                    for loc in locs
                ]
                for fut in as_completed(futures):
                    all_records.extend(fut.result())

        df = self._reshape_output(all_records, format=format)
        if save_parquet:
            target_dir = output_dir if output_dir is not None else (self.output_dir or self.cache_dir)
            return write_output_parquet(df, target_dir, self.extractor_name, s_ts, e_ts)
        return df


__all__ = [
    "DAILY_ONLY_PARAMETERS",
    "DEFAULT_POWER_VARS",
    "MAX_PARAMS_PER_QUERY",
    "NASA_POWER_CATALOG",
    "NASA_POWER_LEXICON",
    "NASA_POWER_PARAMETERS",
    "NASAPower",
    "get_latest_available_dates",
    "list_parameters",
]
