"""
EU JRC PVGIS Photovoltaic and Solar Radiation Simulations API Wrapper for MasharikiWeather.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from ..registry import SourceRegistry, register_source
from .common import (
    BasePointAPIWrapper,
    SpatialBoundingBox,
    atomic_write_file,
    http_get_bytes,
    parse_utc_naive,
    resolve_date_window,
    resolve_point_locations,
    write_output_parquet,
)

logger = logging.getLogger("MasharikiWeather.PVGIS")

# Radiation databases available in PVGIS v5.3
PVGIS_DATABASES: Dict[str, Dict[str, Any]] = {
    "PVGIS-SARAH3": {
        "description": "EUMETSAT CM SAF SARAH-3 Satellite Irradiance (Default for Europe & Africa)",
        "coverage": "Europe, Africa, parts of South America & Middle East",
        "spatial_res": "0.05 deg (~5 km)",
        "years": (2005, 2023),
        "source": "EUMETSAT CM SAF / Meteosat",
    },
    "PVGIS-SARAH2": {
        "description": "EUMETSAT CM SAF SARAH-2 Satellite Irradiance",
        "coverage": "Europe, Africa, parts of South America",
        "spatial_res": "0.05 deg (~5 km)",
        "years": (2005, 2020),
        "source": "EUMETSAT CM SAF",
    },
    "PVGIS-ERA5": {
        "description": "ECMWF ERA5 Atmospheric Reanalysis (Global Coverage)",
        "coverage": "Global (Worldwide)",
        "spatial_res": "0.28 deg (~31 km)",
        "years": (2005, 2023),
        "source": "ECMWF",
    },
    "PVGIS-NSRDB": {
        "description": "NREL National Solar Radiation Database (Americas)",
        "coverage": "North and Central America",
        "spatial_res": "4 km",
        "years": (2005, 2020),
        "source": "NREL",
    },
}

# Parameter definitions, units, and friendly aliases
PVGIS_CATALOG: Dict[str, Dict[str, Any]] = {
    "G(i)": {
        "aliases": ["ghi", "global_horizontal", "solar_radiation", "surface_solar", "irradiance"],
        "description": "Global Irradiance on Inclined (or Horizontal) Plane",
        "units": "W/m^2",
    },
    "Gb(i)": {
        "aliases": ["dni_horizontal", "beam", "direct", "beam_irradiance"],
        "description": "Direct Beam Irradiance on Inclined (or Horizontal) Plane",
        "units": "W/m^2",
    },
    "Gd(i)": {
        "aliases": ["dhi", "diffuse", "diffuse_irradiance"],
        "description": "Diffuse Solar Irradiance on Inclined (or Horizontal) Plane",
        "units": "W/m^2",
    },
    "Gr(i)": {
        "aliases": ["refl", "reflected", "ground_reflected"],
        "description": "Ground Reflected Solar Irradiance on Plane",
        "units": "W/m^2",
    },
    "H_sun": {
        "aliases": ["sun_elevation", "solar_elevation", "sun_height", "elevation"],
        "description": "Sun Height / Solar Elevation Angle above Horizon",
        "units": "degrees",
    },
    "P": {
        "aliases": ["p", "power", "pv_power", "pv_output", "electric_power"],
        "description": "Simulated PV System Electric Power Generation",
        "units": "W",
    },
    "T2m": {
        "aliases": ["t2m", "temp", "temperature", "2m_temperature"],
        "description": "Air Temperature at 2 Meters",
        "units": "degC",
    },
    "WS10m": {
        "aliases": ["ws10m", "wind", "wind_speed"],
        "description": "Wind Speed at 10 Meters",
        "units": "m/s",
    },
    "Int": {
        "aliases": ["int", "reconstruction_index"],
        "description": "Data Processing & Reconstruction Index (0: normal, 1: missing, 2: reconstructed)",
        "units": "integer code",
    },
}

PVGIS_RADIATION_VARS: Dict[str, Dict[str, Any]] = PVGIS_CATALOG

# Reverse mapping: alias -> official PVGIS parameter code
PVGIS_LEXICON: Dict[str, str] = {}
for _code, _meta in PVGIS_CATALOG.items():
    PVGIS_LEXICON[_code.lower()] = _code
    for _alias in _meta["aliases"]:
        PVGIS_LEXICON[_alias.lower()] = _code


def list_databases() -> List[str]:
    """Return all supported radiation databases in PVGIS."""
    return list(PVGIS_DATABASES.keys())


@register_source(SourceRegistry.get("pvgis"), overwrite=True)
class PVGIS(BasePointAPIWrapper):
    """
    Client for the European Commission Joint Research Centre (JRC)
    Photovoltaic Geographical Information System (PVGIS) API.

    Supports:
    - Hourly solar radiation and surface weather time series ('seriescalc')
    - Grid-connected PV electricity simulation with optimal angle discovery ('PVcalc')
    - Typical Meteorological Year generation ('tmy')
    - Horizon topographical shading analysis ('printhorizon')
    """

    extractor_name: str = "pvgis"
    API_BASE: str = "https://re.jrc.ec.europa.eu/api/v5_3"
    FALLBACK_API_BASE: str = "https://re.jrc.ec.europa.eu/api/v5_2"

    def __init__(
        self,
        database: str = "PVGIS-SARAH3",
        cache_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        cache_ttl_hours: float = 168.0,
        rate_limit_delay: float = 0.3,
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
            source_name="pvgis",
        )
        self.database: str = database
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None

    def _call_pvgis_endpoint(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Send request to PVGIS API with v5.3 / v5.2 version routing."""
        query_str = urllib.parse.urlencode(params)
        raddb = str(params.get("raddatabase", "")).upper()

        if "SARAH2" in raddb:
            endpoints = [
                f"{self.FALLBACK_API_BASE}/{tool_name}?{query_str}",
                f"{self.API_BASE}/{tool_name}?{query_str}",
            ]
        else:
            endpoints = [
                f"{self.API_BASE}/{tool_name}?{query_str}",
                f"{self.FALLBACK_API_BASE}/{tool_name}?{query_str}",
            ]

        last_error: Optional[BaseException] = None
        for url in endpoints:
            try:
                if self.rate_limit_delay > 0:
                    time.sleep(self.rate_limit_delay)
                raw_bytes = http_get_bytes(url, timeout=35.0, max_retries=2)
                data = json.loads(raw_bytes.decode("utf-8"))
                if "outputs" in data or "inputs" in data:
                    return data
            except Exception as exc:
                last_error = exc
                continue

        raise RuntimeError(f"PVGIS endpoint '{tool_name}' failed for params {params}: {last_error}")

    def fetch_point(
        self,
        lat: float,
        lon: float,
        start_year: int,
        end_year: int,
        variables: Optional[Union[str, Sequence[str]]] = None,
        database: Optional[str] = None,
        pvcalculation: bool = False,
        peakpower: float = 1.0,
        loss: float = 14.0,
        mountingplace: str = "free",
        angle: Optional[float] = None,
        aspect: Optional[float] = None,
        optimalinclination: bool = False,
        optimalangles: bool = False,
        components: bool = True,
        clearsky: bool = False,
        location_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch hourly PVGIS observations for a single coordinate pair.
        Stitches multi-year series and caches results per year in atomic Parquet files.

        Mathematical docstring:
        Input: scalar (lat, lon), year range [start_year, end_year], V requested variables.
        Output: List of (T * V_valid) record dicts with tz-naive UTC 'time' timestamps.
        """
        loc_label = location_name or f"{lat:.3f}_{lon:.3f}"
        db = database or self.database

        norm_vars = self._normalize_variables(variables)
        if norm_vars and any(v.lower() == "all" for v in norm_vars):
            vars_requested = ["ghi", "direct", "diffuse", "refl", "sun_elevation", "t2m", "ws10m", "int"]
            if pvcalculation:
                vars_requested.append("power")
        elif norm_vars:
            vars_requested = norm_vars
        else:
            vars_requested = (
                ["ghi", "direct", "diffuse", "t2m", "ws10m", "power"]
                if pvcalculation
                else ["ghi", "direct", "diffuse", "t2m", "ws10m"]
            )

        records: List[Dict[str, Any]] = []

        for yr in range(int(start_year), int(end_year) + 1):
            cache_key: Dict[str, Any] = {
                "source": "pvgis",
                "tool": "seriescalc",
                "db": db,
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
                "year": yr,
                "pvcalc": int(pvcalculation),
                "peakpower": peakpower if pvcalculation else None,
                "loss": loss if pvcalculation else None,
                "mountingplace": mountingplace if pvcalculation else None,
                "angle": angle,
                "aspect": aspect,
                "opt_inc": int(optimalinclination),
                "opt_ang": int(optimalangles),
                "clearsky": int(clearsky),
                "components": int(components),
            }
            cache_file = self._get_cache_path(
                "pvgis_series",
                cache_key,
                location_name=loc_label,
                variables=vars_requested,
                components=str(bool(components)),
            )
            if self._is_cache_valid(cache_file):
                try:
                    cached_df = self._read_cache_parquet(cache_file)
                    records.extend(cached_df.to_dict(orient="records"))
                    continue
                except Exception:
                    pass

            params: Dict[str, Any] = {
                "lat": f"{lat:.4f}",
                "lon": f"{lon:.4f}",
                "startyear": yr,
                "endyear": yr,
                "pvcalculation": 1 if pvcalculation else 0,
                "components": 1 if components else 0,
                "clearsky": 1 if clearsky else 0,
                "outputformat": "json",
            }
            if db:
                params["raddatabase"] = db

            if pvcalculation:
                params["peakpower"] = peakpower
                params["loss"] = loss
                params["mountingplace"] = mountingplace
                if optimalangles:
                    params["optimalangles"] = 1
                elif optimalinclination:
                    params["optimalinclination"] = 1
                else:
                    if angle is not None:
                        params["angle"] = angle
                    if aspect is not None:
                        params["aspect"] = aspect

            yr_records: List[Dict[str, Any]] = []
            data = self._call_pvgis_endpoint("seriescalc", params)

            hourly_list = data.get("outputs", {}).get("hourly", [])
            for entry in hourly_list:
                t_str = entry.get("time", "")
                if len(t_str) < 12:
                    continue

                try:
                    iso = f"{t_str[:4]}-{t_str[4:6]}-{t_str[6:8]} {t_str[9:11]}:{t_str[11:13]}:00"
                    ts = pd.Timestamp(iso)
                except Exception:
                    continue

                def _opt_float(raw_v: Any) -> Optional[float]:
                    if raw_v is None or pd.isna(raw_v):
                        return None
                    return float(raw_v)

                beam = _opt_float(entry.get("Gb(i)"))
                diff = _opt_float(entry.get("Gd(i)"))
                refl = _opt_float(entry.get("Gr(i)"))
                ghi_raw = entry.get("G(i)")
                if ghi_raw is None:
                    ghi_raw = entry.get("G(h)")
                ghi = _opt_float(ghi_raw)
                if ghi is None and beam is not None and diff is not None and refl is not None:
                    ghi = beam + diff + refl
                h_sun = _opt_float(entry.get("H_sun"))
                t2m = _opt_float(entry.get("T2m"))
                ws10m = _opt_float(entry.get("WS10m"))
                recon_int = _opt_float(entry.get("Int"))

                raw_field_map: Dict[str, float] = {}
                if ghi is not None:
                    ghi_pos = max(ghi, 0.0)
                    raw_field_map.update({
                        "g(i)": ghi_pos,
                        "g(h)": ghi_pos,
                        "ghi": ghi_pos,
                        "global_horizontal": ghi_pos,
                        "solar_radiation": ghi_pos,
                        "surface_solar": ghi_pos,
                        "irradiance": ghi_pos,
                        "surface_downwelling_shortwave_flux": ghi_pos,
                    })
                if beam is not None:
                    beam_pos = max(beam, 0.0)
                    raw_field_map.update({
                        "gb(i)": beam_pos,
                        "dni_horizontal": beam_pos,
                        "direct": beam_pos,
                        "beam": beam_pos,
                        "beam_irradiance": beam_pos,
                    })
                if diff is not None:
                    diff_pos = max(diff, 0.0)
                    raw_field_map.update({
                        "gd(i)": diff_pos,
                        "dhi": diff_pos,
                        "diffuse": diff_pos,
                        "diffuse_irradiance": diff_pos,
                    })
                if refl is not None:
                    refl_pos = max(refl, 0.0)
                    raw_field_map.update({
                        "gr(i)": refl_pos,
                        "refl": refl_pos,
                        "reflected": refl_pos,
                        "ground_reflected": refl_pos,
                    })
                if h_sun is not None:
                    raw_field_map.update({
                        "h_sun": h_sun,
                        "sun_elevation": h_sun,
                        "solar_elevation": h_sun,
                        "sun_height": h_sun,
                        "elevation": h_sun,
                    })
                if t2m is not None:
                    raw_field_map.update({
                        "t2m": t2m,
                        "temp": t2m,
                        "temperature": t2m,
                        "2m_temperature": t2m,
                    })
                if ws10m is not None:
                    raw_field_map.update({
                        "ws10m": ws10m,
                        "wind": ws10m,
                        "wind_speed": ws10m,
                    })
                if recon_int is not None:
                    raw_field_map.update({
                        "int": recon_int,
                        "reconstruction_index": recon_int,
                    })

                pv_power = _opt_float(entry.get("P"))
                if pv_power is not None:
                    raw_field_map["p"] = pv_power
                    raw_field_map["power"] = pv_power
                    raw_field_map["pv_power"] = pv_power
                    raw_field_map["pv_output"] = pv_power
                    raw_field_map["electric_power"] = pv_power

                for v in vars_requested:
                    canon = v.lower().strip()
                    if canon in raw_field_map:
                        yr_records.append({
                            "time": ts,
                            "location": loc_label,
                            "lat": float(lat),
                            "lon": float(lon),
                            "variable": canon,
                            "value": raw_field_map[canon],
                        })

            if yr_records:
                self._write_cache_parquet(pd.DataFrame(yr_records), cache_file)
            records.extend(yr_records)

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
        database: Optional[str] = None,
        pvcalculation: bool = False,
        peakpower: float = 1.0,
        loss: float = 14.0,
        mountingplace: str = "free",
        angle: Optional[float] = None,
        aspect: Optional[float] = None,
        optimalinclination: bool = False,
        optimalangles: bool = False,
        components: bool = True,
        clearsky: bool = False,
        format: str = "wide",
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        output_dir: Optional[Union[str, Path]] = None,
        save_parquet: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract PVGIS solar radiation and weather time series across one or more locations.

        Mathematical docstring:
        Input:
            locations / bbox: N target coordinates (defaults to bbox centroid or Kenya centroid).
            start_date, end_date (or start_year, end_year): inclusive UTC-naive window [T_start, T_end].
            variables: C requested variables (single string or sequence); strictly filtered.
        Output shape:
            - Wide format: DataFrame of shape (T_timestamps, N * C) or (T_timestamps, C)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If save_parquet=True: Path to atomically written Parquet file.
        """
        locs = resolve_point_locations(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            bbox=bbox,
        )
        if start_date is None and start_year is not None:
            start_date = f"{int(start_year)}-01-01"
        if end_date is None and end_year is not None:
            end_date = f"{int(end_year)}-12-31"

        s_date, e_date, s_ts, e_ts = resolve_date_window(
            start_date=start_date,
            end_date=end_date,
            default_start="2020-01-01",
            default_end="2020-01-07",
        )
        start_yr = s_ts.year
        end_yr = e_ts.year

        all_records: List[Dict[str, Any]] = []

        if len(locs) == 1:
            loc = locs[0]
            all_records = self.fetch_point(
                lat=loc["lat"],
                lon=loc["lon"],
                start_year=start_yr,
                end_year=end_yr,
                variables=variables,
                database=database,
                pvcalculation=pvcalculation,
                peakpower=peakpower,
                loss=loss,
                mountingplace=mountingplace,
                angle=angle,
                aspect=aspect,
                optimalinclination=optimalinclination,
                optimalangles=optimalangles,
                components=components,
                clearsky=clearsky,
                location_name=loc["name"],
            )
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(locs))) as executor:
                futures = [
                    executor.submit(
                        self.fetch_point,
                        lat=loc["lat"],
                        lon=loc["lon"],
                        start_year=start_yr,
                        end_year=end_yr,
                        variables=variables,
                        database=database,
                        pvcalculation=pvcalculation,
                        peakpower=peakpower,
                        loss=loss,
                        mountingplace=mountingplace,
                        angle=angle,
                        aspect=aspect,
                        optimalinclination=optimalinclination,
                        optimalangles=optimalangles,
                        components=components,
                        clearsky=clearsky,
                        location_name=loc["name"],
                    )
                    for loc in locs
                ]
                for fut in as_completed(futures):
                    all_records.extend(fut.result())

        if all_records:
            all_records = [
                r for r in all_records
                if s_ts <= parse_utc_naive(r["time"]) <= e_ts
            ]

        df = self._reshape_output(all_records, format=format)
        if save_parquet:
            target_dir = output_dir if output_dir is not None else (self.output_dir or self.cache_dir)
            return write_output_parquet(df, target_dir, self.extractor_name, s_ts, e_ts)
        return df

    def pvcalc(
        self,
        lat: float,
        lon: float,
        peakpower: float = 1.0,
        loss: float = 14.0,
        mountingplace: str = "free",
        pvtechchoice: str = "crystSi",
        angle: Optional[float] = None,
        aspect: Optional[float] = None,
        optimalinclination: bool = True,
        optimalangles: bool = True,
        database: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Simulate the performance of a grid-connected PV system using the PVGIS 'PVcalc' tool.

        Returns
        -------
        dict
            Dictionary with keys 'totals', 'monthly' (DataFrame), 'optimal_angles',
            'inputs', and 'elevation'.
        """
        db = database or self.database
        params: Dict[str, Any] = {
            "lat": f"{lat:.4f}",
            "lon": f"{lon:.4f}",
            "peakpower": peakpower,
            "loss": loss,
            "mountingplace": mountingplace,
            "pvtechchoice": pvtechchoice,
            "outputformat": "json",
        }
        if db:
            params["raddatabase"] = db

        if optimalangles:
            params["optimalangles"] = 1
        elif optimalinclination:
            params["optimalinclination"] = 1
        else:
            if angle is not None:
                params["angle"] = angle
            if aspect is not None:
                params["aspect"] = aspect

        cache_key: Dict[str, Any] = {
            "source": "pvgis",
            "tool": "PVcalc",
            "db": db,
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "params": params,
        }
        cache_file = self._get_cache_path("pvgis_pvcalc", cache_key).with_suffix(".json")
        data: Optional[Dict[str, Any]] = None
        if self._is_cache_valid(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                data = None

        if data is None:
            data = self._call_pvgis_endpoint("PVcalc", params)
            atomic_write_file(json.dumps(data), cache_file)

        outputs = data.get("outputs", {})
        monthly_list = outputs.get("monthly", {}).get("fixed", [])
        monthly_df = pd.DataFrame(monthly_list) if monthly_list else pd.DataFrame()
        totals = outputs.get("totals", {}).get("fixed", {})
        optimal_info = data.get("inputs", {}).get("mounting_system", {}).get("fixed", {})

        return {
            "totals": totals,
            "monthly": monthly_df,
            "optimal_angles": optimal_info,
            "inputs": data.get("inputs", {}),
            "elevation": data.get("inputs", {}).get("location", {}).get("elevation"),
        }

    def tmy(
        self,
        lat: float,
        lon: float,
        database: Optional[str] = None,
        usehorizon: bool = True,
    ) -> pd.DataFrame:
        """
        Download a Typical Meteorological Year (TMY) dataset for a location.

        Mathematical docstring:
        Input: scalar (lat, lon).
        Output: DataFrame of shape (8760, 9) with tz-naive UTC DatetimeIndex named 'time'.
        """
        db = database or self.database
        params: Dict[str, Any] = {
            "lat": f"{lat:.4f}",
            "lon": f"{lon:.4f}",
            "usehorizon": 1 if usehorizon else 0,
            "outputformat": "json",
        }
        if db:
            params["raddatabase"] = db

        cache_key: Dict[str, Any] = {
            "source": "pvgis",
            "tool": "tmy",
            "db": db,
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "usehorizon": int(usehorizon),
        }
        cache_file = self._get_cache_path("pvgis_tmy", cache_key)
        if self._is_cache_valid(cache_file):
            try:
                return self._read_cache_parquet(cache_file)
            except Exception:
                pass

        data = self._call_pvgis_endpoint("tmy", params)
        tmy_hourly = data.get("outputs", {}).get("tmy_hourly", [])
        if not tmy_hourly:
            return pd.DataFrame()

        records: List[Dict[str, Any]] = []
        for row in tmy_hourly:
            t_str = row.get("time(UTC)", "")
            try:
                iso = f"{t_str[:4]}-{t_str[4:6]}-{t_str[6:8]} {t_str[9:11]}:{t_str[11:13]}:00"
                dt = pd.Timestamp(iso)
            except Exception:
                continue

            records.append({
                "time": dt,
                "t2m": float(row.get("T2m", 0.0) or 0.0),
                "rh": float(row.get("RH", 0.0) or 0.0),
                "ghi": float(row.get("G(h)", 0.0) or 0.0),
                "dni": float(row.get("Gb(n)", 0.0) or 0.0),
                "dhi": float(row.get("Gd(h)", 0.0) or 0.0),
                "infra_red": float(row.get("IR(h)", 0.0) or 0.0),
                "wind_speed": float(row.get("WS10m", 0.0) or 0.0),
                "wind_dir": float(row.get("WD10m", 0.0) or 0.0),
                "surface_pressure": float(row.get("SP", 0.0) or 0.0),
            })

        df = pd.DataFrame(records).set_index("time")
        df.index.name = "time"
        if not df.empty:
            self._write_cache_parquet(df, cache_file)

        return df

    def horizon(self, lat: float, lon: float) -> pd.DataFrame:
        """
        Query the 360-degree topographical shading horizon height profile ('printhorizon').

        Returns
        -------
        pd.DataFrame
            Azimuth (0 to 360 degrees) and corresponding horizon height angle (degrees).
        """
        params: Dict[str, Any] = {
            "lat": f"{lat:.4f}",
            "lon": f"{lon:.4f}",
            "outputformat": "json",
        }
        data = self._call_pvgis_endpoint("printhorizon", params)
        horizon_list = data.get("outputs", {}).get("horizon_profile", [])
        return pd.DataFrame(horizon_list)


__all__ = [
    "PVGIS",
    "PVGIS_CATALOG",
    "PVGIS_DATABASES",
    "PVGIS_LEXICON",
    "PVGIS_RADIATION_VARS",
    "list_databases",
]
