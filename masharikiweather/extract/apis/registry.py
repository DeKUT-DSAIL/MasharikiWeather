"""
Declarative Source Plugin Registry and Canonical Source Name Normalization.

Implements the extensible plugin architecture (`MW-32`, `MW-59`, `MW-60`) for
MasharikiWeather:

1. ``normalize_source_name``: Single canonical source-identifier normalizer
   covering all built-in aliases (case, hyphens, spaces, legacy Dagster asset
   keys) and dynamically registered third-party plugin aliases.
2. ``SourceSpec``: Frozen declarative metadata contract capturing modality,
   lazy or concrete extractor class reference, source-scoped ``VariableSpec``
   catalog, partitioning defaults, credential service, concurrency limits,
   and storage layout.
3. ``SourceRegistry``: Thread-safe singleton registry supporting lazy built-in
   loading (preserving `MW-24` bare-import isolation), on-demand dynamic class
   resolution, variable availability validation, ``@register_source`` class
   decoration, and safe ``importlib.metadata`` entry-point discovery.

Mathematical Contract
---------------------
Let :math:`\\mathcal{S}` denote the set of canonical source keys registered in
``SourceRegistry`` and :math:`\\mathcal{A} \\to \\mathcal{S}` the normalized
alias map. For each source :math:`s \\in \\mathcal{S}` with variable catalog
:math:`V_s = \\{v_1, \\dots, v_{m_s}\\}`:

- Source resolution is idempotent:
  :math:`\\phi(\\phi(x)) = \\phi(x)` where :math:`\\phi = \\text{normalize\\_source\\_name}`.
- Extractor class loading is strictly lazy:
  ``list_sources()`` and ``get(s)`` evaluate in :math:`O(|\\mathcal{S}|)` and
  :math:`O(1)` time respectively with zero optional-dependency module imports.
- Variable resolution maps any canonical name, provider code, or sensor-tagged
  column in :math:`\\text{dom}(V_s)` to a unique ``VariableSpec`` in
  :math:`O(|V_s|)` worst-case time.
"""

from __future__ import annotations

import difflib
import importlib
import importlib.metadata
import logging
import re
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Type, TypeVar, Union

from .units import CANONICAL_UNITS, VariableSpec

logger = logging.getLogger("MasharikiWeather.Extract.Registry")

SourceModality = Literal["station", "gridded", "point", "static"]
PartitionCadence = Literal["hourly", "daily", "monthly", "yearly", "unpartitioned"]
StorageFormat = Literal["parquet", "zarr"]

_VALID_MODALITIES: Tuple[str, ...] = ("station", "gridded", "point", "static")
_VALID_CADENCES: Tuple[str, ...] = ("hourly", "daily", "monthly", "yearly", "unpartitioned")
_VALID_STORAGE_FORMATS: Tuple[str, ...] = ("parquet", "zarr")

_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_SEPARATOR_RE = re.compile(r"[\s\-]+")
_TRAILING_SENSOR_SUFFIX_RE = re.compile(
    r"^(?P<base>.+?)_(?P<suffix>s\d+|\d+|sensor_?\d+)$",
    re.IGNORECASE,
)

_T = TypeVar("_T")


# =====================================================================
# 1. Canonical Source Name Normalization
# =====================================================================

_BUILTIN_SOURCE_ALIASES: Dict[str, str] = {
    # Station sources (3)
    "tahmo": "tahmo",
    "tahmo_station": "tahmo",
    "tahmo_stations": "tahmo",
    "tahmo_station_observations": "tahmo",
    "ghcn": "ghcn",
    "ghcnd": "ghcn",
    "ghcn_d": "ghcn",
    "ghcn_h": "ghcn",
    "ghcn_daily": "ghcn",
    "ghcn_hourly": "ghcn",
    "ghcn_observations": "ghcn",
    "ghcn_station_observations": "ghcn",
    "cds_insitu": "cds_insitu",
    "cds_in_situ": "cds_insitu",
    "cds": "cds_insitu",
    "insitu": "cds_insitu",
    "in_situ": "cds_insitu",
    "cds_insitu_observations": "cds_insitu",
    "cds_insitu_station_observations": "cds_insitu",
    # Gridded sources (2)
    "era5": "era5",
    "era5_land": "era5",
    "era5_arco": "era5",
    "arco_era5": "era5",
    "cds_era5": "era5",
    "era5_gridded": "era5",
    "era5_reanalysis": "era5",
    "era5_gridded_reanalysis": "era5",
    "imerg": "imerg",
    "gpm": "imerg",
    "gpm_imerg": "imerg",
    "imerg_gridded": "imerg",
    "imerg_precipitation": "imerg",
    "imerg_satellite_precipitation": "imerg",
    # Point reanalysis & satellite sources (8)
    "cams": "cams",
    "cams_aq": "cams",
    "cams_air_quality": "cams",
    "cams_solar": "cams",
    "merra2": "merra2",
    "merra_2": "merra2",
    "merra": "merra2",
    "open_meteo": "open_meteo",
    "openmeteo": "open_meteo",
    "nasa_power": "nasa_power",
    "nasapower": "nasa_power",
    "power": "nasa_power",
    "pvgis": "pvgis",
    "pv_gis": "pvgis",
    "sarah3": "sarah3",
    "sarah_3": "sarah3",
    "cmsaf_sarah3": "sarah3",
    "cm_saf_sarah3": "sarah3",
    "landsaf": "landsaf",
    "land_saf": "landsaf",
    "lsa_saf": "landsaf",
    "tropomi": "tropomi",
    "sentinel5p": "tropomi",
    "sentinel_5p": "tropomi",
    "s5p": "tropomi",
}


def _clean_token(raw: str) -> str:
    """Normalize arbitrary user text into a lowercase underscore-delimited token."""
    if not isinstance(raw, str):
        raw = str(raw)
    cleaned = raw.strip().lower()
    if not cleaned:
        raise ValueError("Source name must be a non-empty string.")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Source name contains invalid path characters: {raw!r}")
    cleaned = _SEPARATOR_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    if not cleaned:
        raise ValueError(f"Source name must contain at least one alphanumeric token: {raw!r}")
    return cleaned


def normalize_source_name(name: str) -> str:
    """
    Normalize any source identifier or alias into its canonical MasharikiWeather key.

    Handles case folding, hyphens, spaces, built-in provider aliases (e.g.,
    ``"ghcnd"`` / ``"ghcn-d"`` / ``"ghcn-hourly"`` -> ``"ghcn"``,
    ``"cds-insitu"`` / ``"insitu"`` -> ``"cds_insitu"``,
    ``"era5-land"`` / ``"era5_arco"`` -> ``"era5"``,
    ``"gpm"`` / ``"gpm_imerg"`` -> ``"imerg"``,
    ``"merra-2"`` -> ``"merra2"``, ``"open-meteo"`` -> ``"open_meteo"``,
    ``"nasa-power"`` -> ``"nasa_power"``, ``"sarah-3"`` -> ``"sarah3"``,
    ``"land-saf"`` -> ``"landsaf"``), and aliases registered by third-party
    plugins in ``SourceRegistry``.

    Parameters
    ----------
    name : str
        Raw source name or alias.

    Returns
    -------
    str
        Canonical lowercase underscore-separated source key.

    Raises
    ------
    ValueError
        If ``name`` is empty or contains invalid path-traversal characters.
    """
    token = _clean_token(name)
    # Check dynamically registered aliases first (includes overrides & plugins)
    if token in SourceRegistry._alias_map:
        return SourceRegistry._alias_map[token]
    return _BUILTIN_SOURCE_ALIASES.get(token, token)


# =====================================================================
# 2. Declarative SourceSpec Dataclass
# =====================================================================


@dataclass(frozen=True)
class SourceSpec:
    """
    Declarative metadata specification for a MasharikiWeather data source.

    Attributes
    ----------
    name : str
        Canonical source identifier (e.g., ``"tahmo"``, ``"era5"``, ``"chirps"``).
    modality : {"station", "gridded", "point", "static"}
        Data spatial modality governing storage layout and dispatch routing.
    extractor_cls : Union[str, Type[Any]]
        Lazy import target string ``"module.path:ClassName"`` (preferred for
        built-ins to maintain `MW-24` import isolation) or concrete extractor
        class bound at runtime via ``@register_source``.
    variables : Dict[str, VariableSpec]
        Mapping of canonical variable keys supported by this source to their
        ``VariableSpec`` definitions.
    aliases : Tuple[str, ...]
        Additional source name aliases recognized by ``normalize_source_name``
        and ``SourceRegistry.get``.
    native_resolution : str
        Native temporal sampling interval (e.g., ``"5min"``, ``"30min"``, ``"1h"``, ``"1D"``).
    default_partition_cadence : {"hourly", "daily", "monthly", "yearly", "unpartitioned"}
        Default partition cadence for operational Dagster orchestration.
    partition_start_date : str
        ISO calendar start date (``YYYY-MM-DD``) of operational coverage.
    credential_service : Optional[str]
        Credential provider key understood by ``CredentialsManager`` (e.g.,
        ``"tahmo"``, ``"cds"``, ``"earthdata"``), or ``None`` if public.
    concurrency_key : str
        Dagster op-tag concurrency pool identifier preventing upstream rate-limit
        exhaustion.
    max_concurrency : int
        Maximum concurrent runs/workers permitted against this upstream pool.
    storage_format : {"parquet", "zarr"}
        Canonical on-disk serialization format.
    description : str
        Human-readable summary of the data source.
    max_workers_cap : Optional[int]
        Optional upper bound on intra-run worker threads.
    storage_subpath : Optional[str]
        Optional relative path under data root; defaults to
        ``gridded/{name}`` for gridded sources and ``obs/{name}`` otherwise.
    dagster_asset_key : Optional[Tuple[str, ...]]
        Optional explicit Dagster asset key tuple.
    supports_late_telemetry : bool
        Whether the source receives delayed/revised telemetry requiring trailing
        refresh sensors.
    telemetry_lag_days : int
        Trailing lookback window in days when ``supports_late_telemetry=True``.
    """

    name: str
    modality: SourceModality
    extractor_cls: Union[str, Type[Any]]
    variables: Dict[str, VariableSpec] = field(default_factory=dict)
    aliases: Tuple[str, ...] = ()
    native_resolution: str = "1h"
    default_partition_cadence: PartitionCadence = "monthly"
    partition_start_date: str = "2000-01-01"
    credential_service: Optional[str] = None
    concurrency_key: str = "default_http"
    max_concurrency: int = 4
    storage_format: StorageFormat = "parquet"
    description: str = ""
    max_workers_cap: Optional[int] = None
    storage_subpath: Optional[str] = None
    dagster_asset_key: Optional[Tuple[str, ...]] = None
    supports_late_telemetry: bool = False
    telemetry_lag_days: int = 0

    def __post_init__(self) -> None:
        normalized_name = _clean_token(self.name)
        object.__setattr__(self, "name", normalized_name)

        if self.modality not in _VALID_MODALITIES:
            raise ValueError(
                f"Invalid modality {self.modality!r} for source {normalized_name!r}. "
                f"Expected one of {_VALID_MODALITIES}."
            )
        if self.default_partition_cadence not in _VALID_CADENCES:
            raise ValueError(
                f"Invalid default_partition_cadence {self.default_partition_cadence!r} "
                f"for source {normalized_name!r}. Expected one of {_VALID_CADENCES}."
            )
        if self.storage_format not in _VALID_STORAGE_FORMATS:
            raise ValueError(
                f"Invalid storage_format {self.storage_format!r} for source {normalized_name!r}. "
                f"Expected one of {_VALID_STORAGE_FORMATS}."
            )
        if self.max_concurrency < 1:
            raise ValueError(
                f"max_concurrency must be >= 1 for source {normalized_name!r}, got {self.max_concurrency}."
            )
        if isinstance(self.extractor_cls, str):
            stripped = self.extractor_cls.strip()
            if stripped and ":" not in stripped:
                raise ValueError(
                    f"Lazy extractor_cls string for source {normalized_name!r} must use "
                    f"'module.path:ClassName' format, got {self.extractor_cls!r}."
                )
            object.__setattr__(self, "extractor_cls", stripped)
        elif not isinstance(self.extractor_cls, type) and not callable(self.extractor_cls):
            raise TypeError(
                f"extractor_cls for source {normalized_name!r} must be a 'module:ClassName' string "
                f"or a class/callable, got {type(self.extractor_cls).__name__}."
            )

        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(self.aliases))

    @property
    def resolved_storage_subpath(self) -> str:
        """Return explicit storage_subpath or modality-derived canonical default."""
        if self.storage_subpath:
            return self.storage_subpath
        if self.modality == "gridded":
            return f"gridded/{self.name}"
        if self.modality == "static":
            return f"static/{self.name}"
        return f"obs/{self.name}"

    @property
    def resolved_asset_key(self) -> Tuple[str, ...]:
        """Return explicit dagster_asset_key or default ``(modality, name)`` tuple."""
        if self.dagster_asset_key is not None:
            return self.dagster_asset_key
        return (self.modality, self.name)


# =====================================================================
# 3. Variable Catalog Construction Helpers (Zero Heavy Imports)
# =====================================================================


def _merge_aliases(base: Tuple[str, ...], extra: Iterable[str]) -> Tuple[str, ...]:
    """Deduplicate alias tuples while preserving deterministic insertion order."""
    seen: Set[str] = set()
    ordered: List[str] = []
    for item in (*base, *extra):
        cleaned = str(item).strip()
        low = cleaned.lower()
        if cleaned and low not in seen:
            seen.add(low)
            ordered.append(cleaned)
    return tuple(ordered)


def _from_canonical(
    canonical_key: str,
    *,
    extra_aliases: Sequence[str] = (),
    replace_aliases: Optional[Sequence[str]] = None,
    canonical_name: Optional[str] = None,
    canonical_unit: Optional[str] = None,
    aggregation: Optional[Literal["mean", "sum", "min", "max", "last", "static"]] = None,
    description: Optional[str] = None,
    cf_standard_name: Optional[str] = None,
    physical_type: Optional[str] = None,
) -> VariableSpec:
    """Derive a source-scoped VariableSpec from ``units.CANONICAL_UNITS``."""
    base = CANONICAL_UNITS[canonical_key]
    aliases = (
        _merge_aliases((), replace_aliases)
        if replace_aliases is not None
        else _merge_aliases(base.aliases, extra_aliases)
    )
    return replace(
        base,
        canonical_name=canonical_name if canonical_name is not None else base.canonical_name,
        canonical_unit=canonical_unit if canonical_unit is not None else base.canonical_unit,
        aggregation=aggregation if aggregation is not None else base.aggregation,
        aliases=aliases,
        description=description if description is not None else base.description,
        cf_standard_name=cf_standard_name if cf_standard_name is not None else base.cf_standard_name,
        physical_type=physical_type if physical_type is not None else base.physical_type,
    )


def _custom_var(
    canonical_name: str,
    canonical_unit: str,
    aggregation: Literal["mean", "sum", "min", "max", "last", "static"],
    *,
    physical_min: Optional[float] = None,
    physical_max: Optional[float] = None,
    aliases: Sequence[str] = (),
    description: str = "",
    cf_standard_name: Optional[str] = None,
    physical_type: str = "PHYSICAL",
) -> VariableSpec:
    """Create a provider-specific VariableSpec not present in core CANONICAL_UNITS."""
    return VariableSpec(
        canonical_name=canonical_name,
        canonical_unit=canonical_unit,
        aggregation=aggregation,
        physical_min=physical_min,
        physical_max=physical_max,
        aliases=_merge_aliases((), aliases),
        description=description,
        cf_standard_name=cf_standard_name,
        physical_type=physical_type,
    )


# =====================================================================
# 4. Built-In Lazy SourceSpec Builders (All 13 Sources)
# =====================================================================


def _build_tahmo_variables() -> Dict[str, VariableSpec]:
    """Build complete 33+ variable catalog for TAHMO ground stations (`MW-32`)."""
    specs: List[VariableSpec] = [
        # 1. ap -> surface_pressure
        _from_canonical("surface_pressure", extra_aliases=("ap", "pres", "pressure")),
        # 2. cp -> convective_precipitation
        _from_canonical(
            "convective_precipitation",
            extra_aliases=("cp", "cumulative_precip", "cumulative_precipitation"),
        ),
        # 3. dw -> water_depth
        _from_canonical("water_depth", extra_aliases=("dw",)),
        # 4. ec -> soil_electrical_conductivity
        _from_canonical(
            "soil_electrical_conductivity",
            extra_aliases=("ec", "electrical_conductivity"),
        ),
        # 5. ew -> water_electrical_conductivity / pore_water_electrical_conductivity
        _from_canonical(
            "water_electrical_conductivity",
            extra_aliases=("ew", "pore_water_electrical_conductivity"),
        ),
        # 6. ht -> relative_humidity_sensor_temperature
        _from_canonical(
            "relative_humidity_sensor_temperature",
            extra_aliases=("ht", "humidity_sensor_temperature"),
        ),
        # 7. lb -> logger_battery_voltage
        _from_canonical(
            "logger_battery_voltage",
            extra_aliases=("lb", "logger_battery", "battery_voltage"),
        ),
        # 8. ld -> lightning_average_distance
        _from_canonical(
            "lightning_average_distance",
            extra_aliases=("ld", "lightning_distance"),
        ),
        # 9. le -> lightning_strike_count
        _from_canonical(
            "lightning_strike_count",
            extra_aliases=("le", "lightning_events", "lightning_strikes"),
        ),
        # 10. lp -> logger_internal_pressure
        _from_canonical(
            "logger_internal_pressure",
            extra_aliases=("lp", "logger_pressure"),
        ),
        # 11. lt -> logger_internal_temperature
        _from_canonical(
            "logger_internal_temperature",
            extra_aliases=("lt", "logger_temperature"),
        ),
        # 12. mp -> soil_matric_potential
        _from_canonical(
            "soil_matric_potential",
            extra_aliases=("mp", "matric_potential"),
        ),
        # 13. pd -> precipitation_drop_count
        _from_canonical("precipitation_drop_count", extra_aliases=("pd", "drop_count")),
        # 14. pr -> total_precipitation (NOTE: exclude 'tp' here because TAHMO 'tp' is temperature_probe!)
        _from_canonical(
            "total_precipitation",
            replace_aliases=(
                "pr",
                "precip",
                "precipitation",
                "prcp",
                "precipitation_amount",
                "accumulated_precipitation",
                "rain",
                "rainfall",
            ),
        ),
        # 15. pt -> tipping_bucket_tip_count
        _from_canonical(
            "tipping_bucket_tip_count",
            extra_aliases=("pt", "precipitation_tip_count", "tip_count"),
        ),
        # 16. pw -> permittivity_pore_water
        _from_canonical(
            "pore_water_electrical_conductivity",
            canonical_name="permittivity_pore_water",
            canonical_unit="1",
            replace_aliases=("pw", "permittivity_pore_water"),
            description="Relative dielectric permittivity of soil pore water.",
            cf_standard_name="relative_permittivity",
        ),
        # 17. rh -> relative_humidity
        _from_canonical("relative_humidity", extra_aliases=("rh",)),
        # 18. rn -> precipitation_rate (intensive rate -> mean)
        _from_canonical(
            "precipitation_rate",
            extra_aliases=("rn", "rain_rate", "rainfall_rate", "precip_rate"),
        ),
        # 19. sd -> sunshine_duration
        _from_canonical("sunshine_duration", extra_aliases=("sd",)),
        # 20. sm -> soil_moisture (MW-32 consistency)
        _from_canonical(
            "soil_moisture",
            extra_aliases=("sm", "vwc", "volumetric_soil_moisture"),
        ),
        # 21. sr -> surface_downwelling_shortwave_flux (W m**-2, mean per MW-02)
        _from_canonical(
            "surface_downwelling_shortwave_flux",
            extra_aliases=("sr", "rad", "solar_radiation", "ghi", "shortwave_radiation"),
        ),
        # 21b. Integrated solar radiation energy (J m**-2, sum)
        _from_canonical("surface_solar_radiation_downwards", extra_aliases=("ssrd",)),
        # 22. tc -> canopy_temperature
        _from_canonical("canopy_temperature", extra_aliases=("tc",)),
        # 23. td -> 2m_dewpoint_temperature
        _from_canonical("2m_dewpoint_temperature", extra_aliases=("td", "dewpoint")),
        # 24. te -> 2m_temperature
        _from_canonical("2m_temperature", extra_aliases=("te", "temp", "temperature")),
        # 25. tp -> precipitation_temperature / temperature_probe (TAHMO short code 'tp')
        _from_canonical(
            "temperature_probe",
            extra_aliases=("tp", "precipitation_temperature"),
        ),
        # 26. uv -> uv_index (MW-32: must not be split by sensor-suffix regex)
        _from_canonical(
            "uv_index",
            extra_aliases=("uv", "ultraviolet_radiation", "ultraviolet_index"),
        ),
        # 27. vp -> vapor_pressure
        _from_canonical("vapor_pressure", extra_aliases=("vp", "vapour_pressure")),
        # 28. wd -> wind_direction
        _from_canonical("wind_direction", extra_aliases=("wd", "wind_from_direction")),
        # 29. wg -> wind_speed_of_gust
        _from_canonical("wind_speed_of_gust", extra_aliases=("wg", "wind_gust", "gust")),
        # 30. wl -> water_level
        _from_canonical("water_level", extra_aliases=("wl",)),
        # 31. wq -> water_volume_transport_in_river
        _from_canonical(
            "water_volume_transport_in_river",
            extra_aliases=("wq", "water_discharge", "discharge"),
        ),
        # 32. ws -> wind_speed
        _from_canonical("wind_speed", extra_aliases=("ws",)),
        # 33. wv -> water_velocity
        _from_canonical("water_velocity", extra_aliases=("wv",)),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_cds_insitu_variables() -> Dict[str, VariableSpec]:
    """Build variable catalog for Copernicus CDS In-Situ observations (`MW-50`)."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "2m_temperature",
            extra_aliases=("air_temperature", "temperature", "temp", "t2m"),
        ),
        _from_canonical(
            "2m_dewpoint_temperature",
            extra_aliases=("dew_point_temperature", "dewpoint", "d2m", "td"),
        ),
        _from_canonical(
            "total_precipitation",
            extra_aliases=(
                "accumulated_precipitation",
                "precipitation_amount",
                "precipitation",
                "precip",
                "prcp",
                "tp",
            ),
        ),
        _from_canonical(
            "surface_pressure",
            extra_aliases=("air_pressure", "surface_air_pressure", "pressure", "sp"),
        ),
        _from_canonical(
            "mean_sea_level_pressure",
            extra_aliases=(
                "air_pressure_at_sea_level",
                "air_pressure_at_mean_sea_level",
                "sea_level_pressure",
                "msl",
                "mslp",
            ),
        ),
        _from_canonical("relative_humidity", extra_aliases=("rh", "rel_humidity")),
        _from_canonical("wind_speed", extra_aliases=("ws", "ws10m")),
        _from_canonical("wind_direction", extra_aliases=("wind_from_direction", "wd")),
        _from_canonical("snowfall", extra_aliases=("fresh_snow", "snow", "sf")),
        _from_canonical("snow_depth", extra_aliases=("surface_snow_thickness", "snwd", "sde")),
        _from_canonical("snow_water_equivalent", extra_aliases=("swe",)),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_ghcn_variables() -> Dict[str, VariableSpec]:
    """Build unified GHCN-Daily + GHCN-Hourly lexicon variable catalog (`MW-32`)."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "2m_temperature",
            extra_aliases=(
                "t2m",
                "t2m_avg",
                "t2m_mean",
                "tavg",
                "temperature",
                "temp",
                "t",
                "tobs",
                "obs_temp",
                "observation_temp",
            ),
        ),
        _from_canonical(
            "2m_temperature_max",
            extra_aliases=(
                "2m_temperature_maximum",
                "t2m_max",
                "tmax",
                "max_temp",
                "maximum_temperature",
            ),
        ),
        _from_canonical(
            "2m_temperature_min",
            extra_aliases=(
                "2m_temperature_minimum",
                "t2m_min",
                "tmin",
                "min_temp",
                "minimum_temperature",
            ),
        ),
        _from_canonical(
            "2m_dewpoint_temperature",
            extra_aliases=("d2m", "dew_point_temperature", "dew_point", "dewpoint", "td"),
        ),
        _from_canonical(
            "diurnal_temperature_range",
            extra_aliases=("dtr", "diurnal_range"),
        ),
        _from_canonical(
            "total_precipitation",
            extra_aliases=("tp", "prcp", "precipitation", "precip", "pr", "rain", "rainfall"),
        ),
        _from_canonical(
            "multiday_precipitation",
            extra_aliases=("mdpr", "multi_day_prcp", "multi_day_rain", "multiday_rain"),
        ),
        _custom_var(
            "multiday_precipitation_days",
            "count",
            "sum",
            physical_min=0.0,
            physical_max=366.0,
            aliases=("dapr", "multi_day_days", "multiday_days"),
            description="Number of days included in a multi-day precipitation total (GHCN-Daily DAPR).",
            physical_type="PRECIPITATION",
        ),
        _from_canonical("evaporation", extra_aliases=("evap", "pan_evap", "pan_evaporation")),
        _from_canonical("snowfall", extra_aliases=("snow", "sf")),
        _from_canonical("snow_depth", extra_aliases=("snwd",)),
        _from_canonical("wind_speed", extra_aliases=("ws10m", "awnd", "wind", "ws")),
        _from_canonical(
            "wind_speed_of_gust",
            extra_aliases=("wsfg", "wind_gust", "gust", "peak_gust"),
        ),
        _from_canonical(
            "wind_direction",
            extra_aliases=("wind_from_direction", "awdr", "direction", "wd"),
        ),
        _from_canonical("10m_u_component_of_wind", extra_aliases=("u10m", "u10")),
        _from_canonical("10m_v_component_of_wind", extra_aliases=("v10m", "v10")),
        _from_canonical("relative_humidity", extra_aliases=("rh", "rhav")),
        _from_canonical("surface_pressure", extra_aliases=("stp", "sp", "pressure", "station_pressure")),
        _from_canonical(
            "mean_sea_level_pressure",
            extra_aliases=("slp", "msl", "mslp", "sea_level_pressure"),
        ),
        _custom_var(
            "thunderstorm_indicator",
            "1",
            "max",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("wt03", "thunder", "thunderstorm"),
            description="Binary indicator of observed thunderstorm activity (GHCN-Daily WT03).",
            physical_type="DIAGNOSTIC",
        ),
        _custom_var(
            "dust_haze_indicator",
            "1",
            "max",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("wt08", "dust_haze", "harmattan_haze", "haze", "smoke"),
            description="Binary indicator of atmospheric dust, smoke, or Harmattan haze (GHCN-Daily WT08).",
            physical_type="DIAGNOSTIC",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_era5_variables() -> Dict[str, VariableSpec]:
    """Build ERA5 single-level, pressure-level, and wave variable catalog (`MW-32`)."""
    specs: List[VariableSpec] = [
        # Single-level surface state
        _from_canonical("2m_temperature", extra_aliases=("2t", "t2m", "temp")),
        _from_canonical("2m_dewpoint_temperature", extra_aliases=("2d", "d2m", "dewpoint")),
        _from_canonical("10m_u_component_of_wind", extra_aliases=("10u", "u10")),
        _from_canonical("10m_v_component_of_wind", extra_aliases=("10v", "v10")),
        _from_canonical("100m_u_component_of_wind", extra_aliases=("100u", "u100")),
        _from_canonical("100m_v_component_of_wind", extra_aliases=("100v", "v100")),
        _from_canonical(
            "wind_speed_of_gust",
            extra_aliases=("10m_wind_gust_since_previous_post_processing", "fg10", "10fg"),
        ),
        _from_canonical(
            "total_precipitation",
            extra_aliases=("tp", "precip", "precipitation", "prcp"),
        ),
        _from_canonical("convective_precipitation", extra_aliases=("cp",)),
        _from_canonical("large_scale_precipitation", extra_aliases=("lsp",)),
        _from_canonical("surface_pressure", extra_aliases=("sp",)),
        _from_canonical("mean_sea_level_pressure", extra_aliases=("msl", "mslp")),
        _from_canonical("boundary_layer_height", extra_aliases=("blh",)),
        _from_canonical("cloud_base_height", extra_aliases=("cbh",)),
        _from_canonical("skin_temperature", extra_aliases=("skt",)),
        _from_canonical("sea_surface_temperature", extra_aliases=("sst",)),
        _custom_var(
            "sea_ice_cover",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("siconc", "ci", "sea_ice_area_fraction"),
            description="Fractional sea-ice area coverage in [0, 1].",
            cf_standard_name="sea_ice_area_fraction",
            physical_type="PHYSICAL",
        ),
        _from_canonical("total_cloud_cover", extra_aliases=("tcc",)),
        _from_canonical("high_cloud_cover", extra_aliases=("hcc",)),
        _from_canonical("medium_cloud_cover", extra_aliases=("mcc",)),
        _from_canonical("low_cloud_cover", extra_aliases=("lcc",)),
        _from_canonical("surface_solar_radiation_downwards", extra_aliases=("ssrd",)),
        _from_canonical("total_sky_direct_solar_radiation_at_surface", extra_aliases=("fdir",)),
        _from_canonical("surface_thermal_radiation_downwards", extra_aliases=("strd",)),
        _from_canonical("surface_net_solar_radiation", extra_aliases=("ssr",)),
        _from_canonical("surface_net_thermal_radiation", extra_aliases=("str",)),
        _from_canonical("top_net_solar_radiation", extra_aliases=("tsr",)),
        _from_canonical("top_net_thermal_radiation", extra_aliases=("ttr",)),
        _from_canonical("toa_incident_solar_radiation", extra_aliases=("tisr",)),
        _from_canonical("surface_sensible_heat_flux", extra_aliases=("sshf",)),
        _from_canonical("surface_latent_heat_flux", extra_aliases=("slhf",)),
        _from_canonical("evaporation", extra_aliases=("e", "pev", "potential_evaporation")),
        _from_canonical("snowfall", extra_aliases=("sf",)),
        _from_canonical("snow_depth", extra_aliases=("sde",)),
        _from_canonical("convective_available_potential_energy", extra_aliases=("cape",)),
        _from_canonical("convective_inhibition", extra_aliases=("cin",)),
        _from_canonical("total_column_water_vapour", extra_aliases=("tcwv",)),
        _from_canonical(
            "soil_moisture",
            extra_aliases=(
                "volumetric_soil_water_layer_1",
                "volumetric_soil_water_layer_2",
                "swvl1",
                "swvl2",
            ),
        ),
        _from_canonical(
            "soil_temperature",
            extra_aliases=(
                "soil_temperature_level_1",
                "soil_temperature_level_2",
                "stl1",
                "stl2",
            ),
        ),
        _from_canonical("land_sea_mask", extra_aliases=("lsm",)),
        _from_canonical("soil_type", extra_aliases=("slt",)),
        _from_canonical("leaf_area_index_high_vegetation", extra_aliases=("lai_hv",)),
        _from_canonical("leaf_area_index_low_vegetation", extra_aliases=("lai_lv",)),
        # Pressure-level variables
        _from_canonical(
            "pressure_level_temperature",
            extra_aliases=("t", "temperature"),
        ),
        _from_canonical("specific_humidity", extra_aliases=("q",)),
        _from_canonical("relative_humidity", extra_aliases=("r", "rh")),
        _from_canonical("u_component_of_wind", extra_aliases=("u",)),
        _from_canonical("v_component_of_wind", extra_aliases=("v",)),
        _from_canonical("vertical_velocity", extra_aliases=("w",)),
        _from_canonical("geopotential", extra_aliases=("z",)),
        _from_canonical("specific_cloud_liquid_water_content", extra_aliases=("clwc",)),
        _from_canonical("specific_cloud_ice_water_content", extra_aliases=("ciwc",)),
        # Wave variables
        _from_canonical(
            "significant_height_of_combined_wind_waves_and_swell",
            extra_aliases=("swh",),
        ),
        _from_canonical("mean_wave_direction", extra_aliases=("mwd",)),
        _from_canonical("mean_wave_period", extra_aliases=("mwp",)),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_imerg_variables() -> Dict[str, VariableSpec]:
    """Build IMERG V06 and V07 precipitation variable catalog (`MW-32`)."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "total_precipitation",
            extra_aliases=(
                "precipitation",
                "precipitationCal",
                "precipitationcal",
                "tp",
                "precip",
                "prcp",
                "pr",
                "rain",
                "rainfall",
            ),
        ),
        _from_canonical(
            "precipitation_rate",
            extra_aliases=("rain_rate", "rainfall_rate", "precip_rate", "imerg_rate"),
        ),
        _from_canonical(
            "uncalibrated_precipitation",
            extra_aliases=("precipitationUncal", "precipitationuncal"),
        ),
        _from_canonical(
            "high_quality_precipitation",
            extra_aliases=("HQprecipitation", "hqprecipitation"),
        ),
        _from_canonical(
            "precipitation_error",
            extra_aliases=(
                "randomError",
                "randomerror",
                "precipitationQualityIndex",
                "precipitationqualityindex",
            ),
        ),
        _from_canonical(
            "probability_liquid_precipitation",
            extra_aliases=(
                "probabilityLiquidPrecipitation",
                "probabilityliquidprecipitation",
            ),
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_cams_variables() -> Dict[str, VariableSpec]:
    """Build CAMS atmospheric composition and air quality variable catalog."""
    specs: List[VariableSpec] = [
        _custom_var(
            "aerosol_optical_depth",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("aod", "aod_550", "aod550", "total_aod"),
            description="Total atmospheric aerosol optical depth at 550 nm.",
            cf_standard_name="atmosphere_optical_thickness_due_to_ambient_aerosol_particles",
        ),
        _custom_var(
            "dust",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=50000.0,
            aliases=("saharan_dust", "desert_dust", "mineral_dust"),
            description="Surface mass concentration of mineral dust particles.",
        ),
        _custom_var(
            "pm2_5",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=10000.0,
            aliases=("pm25", "pm_2_5", "particulate_matter_2_5"),
            description="Fine particulate matter mass concentration (<= 2.5 um).",
        ),
        _custom_var(
            "pm10",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=20000.0,
            aliases=("pm_10", "particulate_matter_10", "coarse_pm"),
            description="Inhalable particulate matter mass concentration (<= 10 um).",
        ),
        _custom_var(
            "nitrogen_dioxide",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=5000.0,
            aliases=("no2", "no_2"),
            description="Surface nitrogen dioxide mass concentration.",
        ),
        _custom_var(
            "sulphur_dioxide",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=5000.0,
            aliases=("so2", "so_2", "sulfur_dioxide"),
            description="Surface sulphur dioxide mass concentration.",
        ),
        _custom_var(
            "carbon_monoxide",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=100000.0,
            aliases=("co",),
            description="Surface carbon monoxide mass concentration.",
        ),
        _custom_var(
            "ozone",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=2000.0,
            aliases=("o3", "surface_ozone", "tropospheric_ozone"),
            description="Surface ozone mass concentration.",
        ),
        _custom_var(
            "ammonia",
            "ug m**-3",
            "mean",
            physical_min=0.0,
            physical_max=5000.0,
            aliases=("nh3",),
            description="Surface ammonia mass concentration.",
        ),
        _from_canonical("uv_index", extra_aliases=("uv", "uvi", "all_sky_uv")),
        _custom_var(
            "uv_index_clear_sky",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=25.0,
            aliases=("uv_clear", "clear_sky_uv", "uv_cs"),
            description="Clear-sky surface ultraviolet radiation index.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "us_aqi",
            "1",
            "max",
            physical_min=0.0,
            physical_max=500.0,
            aliases=("aqi", "us_air_quality_index"),
            description="United States EPA Air Quality Index.",
            physical_type="DIAGNOSTIC",
        ),
        _custom_var(
            "european_aqi",
            "1",
            "max",
            physical_min=0.0,
            physical_max=500.0,
            aliases=("eaqi", "eu_aqi", "european_air_quality_index"),
            description="European Air Quality Index.",
            physical_type="DIAGNOSTIC",
        ),
        _custom_var(
            "alder_pollen",
            "grains m**-3",
            "mean",
            physical_min=0.0,
            aliases=("pollen_alder",),
            description="Alder tree pollen concentration.",
        ),
        _custom_var(
            "birch_pollen",
            "grains m**-3",
            "mean",
            physical_min=0.0,
            aliases=("pollen_birch",),
            description="Birch tree pollen concentration.",
        ),
        _custom_var(
            "grass_pollen",
            "grains m**-3",
            "mean",
            physical_min=0.0,
            aliases=("pollen_grass",),
            description="Grass pollen concentration.",
        ),
        _custom_var(
            "olive_pollen",
            "grains m**-3",
            "mean",
            physical_min=0.0,
            aliases=("pollen_olive",),
            description="Olive tree pollen concentration.",
        ),
        _custom_var(
            "ragweed_pollen",
            "grains m**-3",
            "mean",
            physical_min=0.0,
            aliases=("pollen_ragweed",),
            description="Ragweed pollen concentration.",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_merra2_variables() -> Dict[str, VariableSpec]:
    """Build NASA MERRA-2 reanalysis point variable catalog."""
    specs: List[VariableSpec] = [
        _custom_var(
            "aod_total",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("totexttau", "aod", "aod_550", "total_aod", "aerosol_optical_depth"),
            description="Total aerosol extinction optical depth at 550 nm.",
        ),
        _custom_var(
            "aod_dust",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("duexttau", "dust_aod", "mineral_dust_aod"),
            description="Mineral dust aerosol optical depth at 550 nm.",
        ),
        _custom_var(
            "aod_sea_salt",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("ssexttau", "sea_salt_aod", "salt_aod"),
            description="Sea salt aerosol optical depth at 550 nm.",
        ),
        _custom_var(
            "aod_black_carbon",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("bcexttau", "black_carbon_aod", "soot_aod"),
            description="Black carbon aerosol optical depth at 550 nm.",
        ),
        _custom_var(
            "aod_organic_carbon",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("ocexttau", "organic_carbon_aod", "smoke_aod"),
            description="Organic carbon aerosol optical depth at 550 nm.",
        ),
        _custom_var(
            "aod_sulfate",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("suexttau", "sulfate_aod", "so4_aod"),
            description="Sulfate aerosol optical depth at 550 nm.",
        ),
        _from_canonical(
            "surface_downwelling_shortwave_flux",
            extra_aliases=("swgdn", "ghi", "allsky_sfc_sw_dwn", "solar_radiation", "shortwave_down"),
        ),
        _custom_var(
            "clear_sky_downwelling_shortwave_flux",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("swgdnclr", "ghi_clear", "clrsky_sfc_sw_dwn", "clearsky_ghi"),
            description="Clear-sky surface incident shortwave radiative flux.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "surface_net_longwave_flux",
            "W m**-2",
            "mean",
            physical_min=-500.0,
            physical_max=500.0,
            aliases=("lwgnt", "longwave_net", "net_longwave"),
            description="Net downward longwave radiative flux at the surface.",
            physical_type="RADIATION",
        ),
        _from_canonical(
            "total_cloud_cover",
            extra_aliases=("cldtot", "cloud_cover", "total_cloud_fraction", "cloud_fraction"),
        ),
        _custom_var(
            "surface_albedo",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("albedo", "allsky_srf_alb"),
            description="Broadband surface shortwave albedo.",
            cf_standard_name="surface_albedo",
        ),
        _from_canonical("2m_temperature", extra_aliases=("t2m", "t_2m", "temperature", "temp")),
        _from_canonical("wind_speed", extra_aliases=("speed", "ws10m", "wind", "u10m", "v10m")),
        _from_canonical("relative_humidity", extra_aliases=("rh2m", "rh")),
        _from_canonical("specific_humidity", extra_aliases=("qv2m", "humidity")),
        _from_canonical("surface_pressure", extra_aliases=("ps", "pressure")),
        _from_canonical(
            "precipitation_rate",
            extra_aliases=("prectot", "prectotcorr", "precipitation", "precip", "rain"),
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_open_meteo_variables() -> Dict[str, VariableSpec]:
    """Build Open-Meteo archive and forecast point variable catalog."""
    specs: List[VariableSpec] = [
        _from_canonical("2m_temperature", extra_aliases=("temperature_2m", "t2m", "temp", "air_temp")),
        _from_canonical("relative_humidity", extra_aliases=("relative_humidity_2m", "rh", "rh2m", "humidity")),
        _from_canonical("2m_dewpoint_temperature", extra_aliases=("dew_point_2m", "dew_point", "td2m")),
        _custom_var(
            "apparent_temperature",
            "degC",
            "mean",
            physical_min=-80.0,
            physical_max=80.0,
            aliases=("feels_like", "heat_index", "wind_chill"),
            description="Perceived apparent temperature combining wind chill and humidity.",
        ),
        _from_canonical("total_precipitation", extra_aliases=("precipitation", "precip", "rain_total", "rainfall")),
        _from_canonical("rainfall_amount", extra_aliases=("rain", "large_scale_rain")),
        _from_canonical("convective_precipitation", extra_aliases=("showers", "convective_rain", "convective_showers")),
        _custom_var(
            "precipitation_probability",
            "%",
            "mean",
            physical_min=0.0,
            physical_max=100.0,
            aliases=("pop", "precip_prob", "rain_chance"),
            description="Probability of precipitation exceeding 0.1 mm during the interval.",
            physical_type="PRECIPITATION",
        ),
        _custom_var(
            "et0_fao_evapotranspiration",
            "mm",
            "sum",
            physical_min=0.0,
            physical_max=100.0,
            aliases=("et0", "evapotranspiration", "reference_et", "fao_et0"),
            description="FAO-56 Penman-Monteith reference evapotranspiration.",
            physical_type="HYDROLOGICAL",
        ),
        _from_canonical("surface_pressure", extra_aliases=("sp", "station_pressure")),
        _from_canonical("mean_sea_level_pressure", extra_aliases=("pressure_msl", "msl", "mslp", "barometer")),
        _from_canonical("wind_speed", extra_aliases=("wind_speed_10m", "ws10m", "ws", "wind")),
        _from_canonical("wind_direction", extra_aliases=("wind_direction_10m", "wd10m", "wd")),
        _from_canonical("wind_speed_of_gust", extra_aliases=("wind_gusts_10m", "gusts", "wind_gusts", "max_wind")),
        _custom_var(
            "wind_speed_100m",
            "m s**-1",
            "mean",
            physical_min=0.0,
            physical_max=180.0,
            aliases=("wind_100m", "ws100m", "turbine_wind"),
            description="Horizontal scalar wind speed at 100 m height.",
            cf_standard_name="wind_speed",
        ),
        _from_canonical("total_cloud_cover", extra_aliases=("cloud_cover", "clouds", "cloudcover", "tcc", "total_clouds")),
        _from_canonical("low_cloud_cover", extra_aliases=("cloud_cover_low", "lcc", "low_clouds")),
        _from_canonical("medium_cloud_cover", extra_aliases=("cloud_cover_mid", "mcc", "mid_clouds")),
        _from_canonical("high_cloud_cover", extra_aliases=("cloud_cover_high", "hcc", "high_clouds", "cirrus")),
        _from_canonical("surface_downwelling_shortwave_flux", extra_aliases=("shortwave_radiation", "ghi", "solar", "solar_rad")),
        _from_canonical("direct_normal_irradiance", extra_aliases=("dni", "beam_normal")),
        _from_canonical(
            "soil_temperature",
            extra_aliases=(
                "soil_temperature_0_to_7cm",
                "soil_temperature_7_to_28cm",
                "soil_temp_0_7",
                "topsoil_temp",
                "soil_temp_7_28",
                "subsoil_temp",
            ),
        ),
        _from_canonical(
            "soil_moisture",
            extra_aliases=(
                "soil_moisture_0_to_7cm",
                "soil_moisture_7_to_28cm",
                "soil_moist_0_7",
                "topsoil_moisture",
                "soil_moist_7_28",
                "rootzone_moisture",
            ),
        ),
        _custom_var(
            "weather_code",
            "1",
            "last",
            physical_min=0.0,
            physical_max=99.0,
            aliases=("weather", "wmo_code", "condition_code"),
            description="WMO numeric weather interpretation code.",
            physical_type="DIAGNOSTIC",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_nasa_power_variables() -> Dict[str, VariableSpec]:
    """Build NASA POWER satellite-derived point meteorology and solar catalog."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "surface_downwelling_shortwave_flux",
            extra_aliases=(
                "ALLSKY_SFC_SW_DWN",
                "allsky_sfc_sw_dwn",
                "ghi",
                "allsky_ghi",
                "solar_radiation",
                "solar_rad",
                "rad",
                "surface_solar",
            ),
        ),
        _custom_var(
            "clear_sky_downwelling_shortwave_flux",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("CLRSKY_SFC_SW_DWN", "clrsky_sfc_sw_dwn", "clrsky_ghi", "clearsky_ghi", "clearsky_solar"),
            description="Clear-sky surface shortwave downward irradiance.",
            physical_type="RADIATION",
        ),
        _from_canonical("direct_normal_irradiance", extra_aliases=("ALLSKY_SFC_SW_DNI", "allsky_sfc_sw_dni", "dni")),
        _from_canonical(
            "diffuse_horizontal_irradiance",
            extra_aliases=("ALLSKY_SFC_SW_DIFF", "allsky_sfc_sw_diff", "dhi", "diffuse", "diffuse_irradiance"),
        ),
        _custom_var(
            "clearness_index",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.5,
            aliases=("ALLSKY_KT", "allsky_kt", "kt"),
            description="Insolation clearness index.",
            physical_type="RADIATION",
        ),
        _from_canonical("uv_index", extra_aliases=("ALLSKY_SFC_UV_INDEX", "allsky_sfc_uv_index", "uvi")),
        _custom_var(
            "photosynthetically_active_radiation",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=800.0,
            aliases=("ALLSKY_SFC_PAR_TOT", "allsky_sfc_par_tot", "par"),
            description="All-sky surface photosynthetically active radiation total.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "toa_downwelling_shortwave_flux",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("TOA_SW_DWN", "toa_sw_dwn", "toa", "toa_dwn", "extraterrestrial_radiation"),
            description="Top-of-atmosphere downward shortwave irradiance.",
            physical_type="RADIATION",
        ),
        _from_canonical("2m_temperature", extra_aliases=("T2M", "t2m", "temp", "temperature")),
        _from_canonical("2m_temperature_max", extra_aliases=("T2M_MAX", "t2m_max", "tmax", "max_temp")),
        _from_canonical("2m_temperature_min", extra_aliases=("T2M_MIN", "t2m_min", "tmin", "min_temp")),
        _from_canonical("2m_dewpoint_temperature", extra_aliases=("T2MDEW", "t2mdew", "dew_point", "dewpoint")),
        _from_canonical("diurnal_temperature_range", extra_aliases=("T2M_RANGE", "t2m_range", "temp_range")),
        _from_canonical("skin_temperature", extra_aliases=("TS", "ts", "skin_temp", "surface_temperature")),
        _from_canonical("relative_humidity", extra_aliases=("RH2M", "rh2m", "rh")),
        _from_canonical("specific_humidity", extra_aliases=("QV2M", "qv2m")),
        _from_canonical("precipitation_rate", extra_aliases=("PRECTOTCORR", "prectotcorr", "precip", "precipitation", "rain")),
        _from_canonical("wind_speed", extra_aliases=("WS10M", "ws10m", "wind")),
        _from_canonical("wind_direction", extra_aliases=("WD10M", "wd10m", "wind_dir")),
        _custom_var(
            "wind_speed_50m",
            "m s**-1",
            "mean",
            physical_min=0.0,
            physical_max=160.0,
            aliases=("WS50M", "ws50m"),
            description="Horizontal scalar wind speed at 50 m height.",
            cf_standard_name="wind_speed",
        ),
        _from_canonical("surface_pressure", extra_aliases=("PS", "ps", "pressure")),
        _from_canonical("total_cloud_cover", extra_aliases=("CLOUD_AMT", "cloud_amt", "cloud_cover", "cloud")),
        _from_canonical(
            "soil_moisture",
            extra_aliases=(
                "GWETROOT",
                "gwetroot",
                "GWETTOP",
                "gwettop",
                "soil_moisture_root",
                "root_zone_moisture",
                "soil_moisture_top",
                "surface_soil_moisture",
            ),
        ),
        _from_canonical("evaporation", extra_aliases=("EVLAND", "evland")),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_pvgis_variables() -> Dict[str, VariableSpec]:
    """Build EU JRC PVGIS solar irradiance and photovoltaic output catalog."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "surface_downwelling_shortwave_flux",
            extra_aliases=("G(i)", "g(i)", "ghi", "global_horizontal", "solar_radiation", "surface_solar", "irradiance"),
        ),
        _custom_var(
            "direct_horizontal_irradiance",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("Gb(i)", "gb(i)", "dni_horizontal", "beam", "direct", "beam_irradiance"),
            description="Direct beam solar irradiance on plane.",
            physical_type="RADIATION",
        ),
        _from_canonical(
            "diffuse_horizontal_irradiance",
            extra_aliases=("Gd(i)", "gd(i)", "dhi", "diffuse", "diffuse_irradiance"),
        ),
        _custom_var(
            "ground_reflected_irradiance",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=800.0,
            aliases=("Gr(i)", "gr(i)", "refl", "reflected"),
            description="Ground-reflected solar irradiance on tilted plane.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "solar_elevation",
            "degrees",
            "mean",
            physical_min=-90.0,
            physical_max=90.0,
            aliases=("H_sun", "h_sun", "sun_elevation", "sun_height", "elevation"),
            description="Solar elevation angle above horizon.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "pv_power",
            "W",
            "mean",
            physical_min=0.0,
            aliases=("P", "p", "power", "pv_output", "electric_power"),
            description="Simulated photovoltaic system electrical power output.",
            physical_type="ELECTRICAL",
        ),
        _from_canonical("2m_temperature", extra_aliases=("T2m", "t2m", "temp", "temperature")),
        _from_canonical("wind_speed", extra_aliases=("WS10m", "ws10m", "wind")),
        _custom_var(
            "reconstruction_index",
            "1",
            "last",
            physical_min=0.0,
            physical_max=10.0,
            aliases=("Int", "int"),
            description="PVGIS data processing and reconstruction quality index.",
            physical_type="DIAGNOSTIC",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_sarah3_variables() -> Dict[str, VariableSpec]:
    """Build EUMETSAT CM SAF SARAH-3 solar radiation variable catalog."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "surface_downwelling_shortwave_flux",
            extra_aliases=("shortwave_radiation", "ghi", "sis", "solar_rad", "global_horizontal", "shortwave"),
        ),
        _custom_var(
            "direct_horizontal_irradiance",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("direct_radiation", "direct", "sid", "beam_horizontal"),
            description="Surface incoming direct horizontal solar irradiance.",
            physical_type="RADIATION",
        ),
        _from_canonical(
            "diffuse_horizontal_irradiance",
            extra_aliases=("diffuse_radiation", "diffuse", "dhi", "diffuse_horizontal"),
        ),
        _from_canonical(
            "direct_normal_irradiance",
            extra_aliases=("dni", "direct_normal", "beam_normal"),
        ),
        _custom_var(
            "terrestrial_radiation",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("toa", "extraterrestrial", "g0", "top_of_atmosphere"),
            description="Extraterrestrial horizontal solar irradiance at top of atmosphere.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "clearness_index",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.5,
            aliases=("kt", "cloud_clearness"),
            description="Atmospheric clearness index (GHI / TOA).",
            physical_type="RADIATION",
        ),
        _custom_var(
            "diffuse_fraction",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("kd", "diffuse_ratio"),
            description="Ratio of diffuse horizontal to global horizontal irradiance.",
            physical_type="RADIATION",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_landsaf_variables() -> Dict[str, VariableSpec]:
    """Build EUMETSAT LSA SAF (MSG SEVIRI) surface flux and vegetation catalog."""
    specs: List[VariableSpec] = [
        _from_canonical(
            "surface_downwelling_shortwave_flux",
            extra_aliases=("dssf_tot", "dssf", "mdssftd", "total_dssf", "ghi", "shortwave_down"),
        ),
        _custom_var(
            "direct_horizontal_irradiance",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=1500.0,
            aliases=("dssf_dir", "direct_dssf", "beam_radiation", "direct_horizontal"),
            description="Direct downward surface shortwave flux component.",
            physical_type="RADIATION",
        ),
        _from_canonical(
            "diffuse_horizontal_irradiance",
            extra_aliases=("dssf_diff", "diffuse_dssf", "diffuse_radiation", "dhi"),
        ),
        _custom_var(
            "fraction_diffuse",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("diffuse_fraction", "k_d", "fd"),
            description="Diffuse fraction of downward shortwave radiation.",
            physical_type="RADIATION",
        ),
        _custom_var(
            "surface_downwelling_longwave_flux",
            "W m**-2",
            "mean",
            physical_min=0.0,
            physical_max=800.0,
            aliases=("dslf", "mdslf", "longwave_down", "thermal_down"),
            description="Downward surface longwave thermal flux.",
            cf_standard_name="surface_downwelling_longwave_flux_in_air",
            physical_type="RADIATION",
        ),
        _from_canonical(
            "skin_temperature",
            extra_aliases=("lst", "mlst", "surface_temperature", "land_surface_temperature"),
        ),
        _custom_var(
            "surface_albedo",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("albedo", "al", "shortwave_albedo"),
            description="Broadband surface shortwave albedo.",
            cf_standard_name="surface_albedo",
        ),
        _custom_var(
            "fraction_vegetation_cover",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("fvc", "veg_cover"),
            description="Fractional green vegetation cover per pixel footprint.",
        ),
        _custom_var(
            "leaf_area_index",
            "m**2 m**-2",
            "mean",
            physical_min=0.0,
            physical_max=15.0,
            aliases=("lai",),
            description="One-sided green leaf area index.",
            cf_standard_name="leaf_area_index",
        ),
        _custom_var(
            "fapar",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("absorbed_par",),
            description="Fraction of absorbed photosynthetically active radiation.",
        ),
        _custom_var(
            "actual_evapotranspiration",
            "mm h-1",
            "mean",
            physical_min=0.0,
            physical_max=50.0,
            aliases=("et", "met", "evapotranspiration", "actual_et"),
            description="Actual evapotranspiration rate from soil and canopy.",
            physical_type="HYDROLOGICAL",
        ),
        _custom_var(
            "reference_evapotranspiration",
            "mm h-1",
            "mean",
            physical_min=0.0,
            physical_max=50.0,
            aliases=("et_ref", "metref", "reference_et"),
            description="FAO-56 reference evapotranspiration rate.",
            physical_type="HYDROLOGICAL",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_tropomi_variables() -> Dict[str, VariableSpec]:
    """Build Copernicus Sentinel-5P TROPOMI trace-gas and aerosol catalog."""
    specs: List[VariableSpec] = [
        _custom_var(
            "nitrogen_dioxide",
            "umol m**-2",
            "mean",
            physical_min=0.0,
            aliases=("no2", "no_2", "tropospheric_no2", "trop_no2"),
            description="Tropospheric nitrogen dioxide vertical column density.",
        ),
        _custom_var(
            "carbon_monoxide",
            "mol m**-2",
            "mean",
            physical_min=0.0,
            aliases=("co", "total_co"),
            description="Total column carbon monoxide density.",
        ),
        _custom_var(
            "methane",
            "ppb",
            "mean",
            physical_min=0.0,
            aliases=("ch4", "xch4", "column_ch4"),
            description="Column-averaged dry-air mixing ratio of methane (XCH4).",
        ),
        _custom_var(
            "sulphur_dioxide",
            "DU",
            "mean",
            physical_min=0.0,
            aliases=("so2", "so_2", "sulfur_dioxide"),
            description="Total column sulphur dioxide vertical column density.",
        ),
        _custom_var(
            "formaldehyde",
            "umol m**-2",
            "mean",
            physical_min=0.0,
            aliases=("hcho", "form", "tropospheric_hcho"),
            description="Tropospheric formaldehyde vertical column density.",
        ),
        _custom_var(
            "ozone",
            "DU",
            "mean",
            physical_min=0.0,
            physical_max=700.0,
            aliases=("o3", "total_ozone"),
            description="Total atmospheric column ozone.",
        ),
        _custom_var(
            "absorbing_aerosol_index",
            "1",
            "mean",
            physical_min=-10.0,
            physical_max=20.0,
            aliases=("aer_ai", "aerosol_index", "aai", "uvai"),
            description="UV absorbing aerosol index derived from 354/388 nm reflectance.",
        ),
        _custom_var(
            "aerosol_layer_height",
            "m",
            "mean",
            physical_min=0.0,
            physical_max=25000.0,
            aliases=("aer_lh", "alh", "aerosol_height"),
            description="Mid-layer altitude of elevated absorbing aerosol plumes.",
        ),
        _custom_var(
            "cloud_fraction",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("cloud_cover", "cloud", "cf"),
            description="Effective radiometric cloud fraction.",
        ),
        _custom_var(
            "cloud_optical_depth",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=250.0,
            aliases=("cloud_optical_thickness", "cot", "cod"),
            description="Cloud optical thickness from TROPOMI NIR measurements.",
        ),
        _custom_var(
            "cloud_top_height",
            "m",
            "mean",
            physical_min=0.0,
            physical_max=25000.0,
            aliases=("cth", "cloud_height"),
            description="Cloud top altitude above sea level.",
        ),
        _custom_var(
            "qa_value",
            "1",
            "mean",
            physical_min=0.0,
            physical_max=1.0,
            aliases=("qa", "quality_flag", "quality_assurance"),
            description="TROPOMI retrieval quality assurance indicator in [0, 1].",
            physical_type="DIAGNOSTIC",
        ),
    ]
    return {spec.canonical_name: spec for spec in specs}


def _build_builtin_specs() -> Tuple[SourceSpec, ...]:
    """Construct lazy SourceSpec definitions for all 13 built-in MasharikiWeather sources."""
    return (
        # --- Station (3) ---
        SourceSpec(
            name="tahmo",
            modality="station",
            extractor_cls="masharikiweather.extract.apis.tahmo:TAHMOExtractor",
            variables=_build_tahmo_variables(),
            aliases=("tahmo_station", "tahmo_stations", "tahmo_station_observations"),
            native_resolution="5min",
            default_partition_cadence="monthly",
            partition_start_date="2014-01-01",
            credential_service="tahmo",
            concurrency_key="tahmo_api",
            max_concurrency=2,
            max_workers_cap=16,
            storage_format="parquet",
            storage_subpath="obs/tahmo",
            dagster_asset_key=("obs", "tahmo"),
            supports_late_telemetry=True,
            telemetry_lag_days=14,
            description="Trans-African Hydro-Meteorological Observatory (TAHMO) ground stations.",
        ),
        SourceSpec(
            name="cds_insitu",
            modality="station",
            extractor_cls="masharikiweather.extract.apis.cds_insitu:CDSInSituExtractor",
            variables=_build_cds_insitu_variables(),
            aliases=(
                "cds",
                "cds-insitu",
                "cds_in_situ",
                "insitu",
                "in_situ",
                "cds_insitu_observations",
                "cds_insitu_station_observations",
            ),
            native_resolution="1h",
            default_partition_cadence="yearly",
            partition_start_date="1900-01-01",
            credential_service="cds",
            concurrency_key="cds_api",
            max_concurrency=2,
            max_workers_cap=2,
            storage_format="parquet",
            storage_subpath="obs/cds_insitu",
            dagster_asset_key=("obs", "cds_insitu"),
            description="Copernicus Climate Data Store In-Situ land surface station observations.",
        ),
        SourceSpec(
            name="ghcn",
            modality="station",
            extractor_cls="masharikiweather.extract.apis.ghcnd:GHCNExtractor",
            variables=_build_ghcn_variables(),
            aliases=(
                "ghcnd",
                "ghcn-d",
                "ghcn_d",
                "ghcn-h",
                "ghcn_h",
                "ghcn_daily",
                "ghcn-daily",
                "ghcn_hourly",
                "ghcn-hourly",
                "ghcn_observations",
                "ghcn_station_observations",
            ),
            native_resolution="1D",
            default_partition_cadence="yearly",
            partition_start_date="1880-01-01",
            credential_service=None,
            concurrency_key="noaa_ghcn_http",
            max_concurrency=4,
            max_workers_cap=8,
            storage_format="parquet",
            storage_subpath="obs/ghcn",
            dagster_asset_key=("obs", "ghcn"),
            description="NOAA Global Historical Climatology Network (GHCN-Daily and GHCN-Hourly).",
        ),
        # --- Gridded (2) ---
        SourceSpec(
            name="era5",
            modality="gridded",
            extractor_cls="masharikiweather.extract.apis.era5:ERA5Extractor",
            variables=_build_era5_variables(),
            aliases=(
                "era5-land",
                "era5_land",
                "era5_arco",
                "arco_era5",
                "cds_era5",
                "era5_gridded",
                "era5_reanalysis",
                "era5_gridded_reanalysis",
            ),
            native_resolution="1h",
            default_partition_cadence="monthly",
            partition_start_date="1940-01-01",
            credential_service="cds",
            concurrency_key="cds_api",
            max_concurrency=2,
            max_workers_cap=4,
            storage_format="zarr",
            storage_subpath="gridded/era5",
            dagster_asset_key=("gridded", "era5"),
            description="ECMWF ERA5 reanalysis (ARCO Zarr and CDS single-level, pressure-level, and wave streams).",
        ),
        SourceSpec(
            name="imerg",
            modality="gridded",
            extractor_cls="masharikiweather.extract.apis.imerg:IMERGExtractor",
            variables=_build_imerg_variables(),
            aliases=(
                "gpm",
                "gpm_imerg",
                "gpm-imerg",
                "imerg_gridded",
                "imerg_precipitation",
                "imerg_satellite_precipitation",
            ),
            native_resolution="30min",
            default_partition_cadence="monthly",
            partition_start_date="2000-06-01",
            credential_service="earthdata",
            concurrency_key="nasa_earthdata",
            max_concurrency=4,
            max_workers_cap=4,
            storage_format="zarr",
            storage_subpath="gridded/imerg",
            dagster_asset_key=("gridded", "imerg"),
            description="NASA GPM IMERG V06/V07 half-hourly satellite precipitation estimates.",
        ),
        # --- Point Reanalysis & Satellite (8) ---
        SourceSpec(
            name="cams",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.reanalysis.cams:CAMS",
            variables=_build_cams_variables(),
            aliases=("cams_aq", "cams_air_quality", "cams_solar"),
            native_resolution="1h",
            default_partition_cadence="monthly",
            partition_start_date="2013-01-01",
            credential_service=None,
            concurrency_key="open_meteo_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/cams",
            dagster_asset_key=("point", "cams"),
            description="Copernicus Atmosphere Monitoring Service (CAMS) aerosols, air quality, and UV point stream.",
        ),
        SourceSpec(
            name="merra2",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.reanalysis.merra2:MERRA2",
            variables=_build_merra2_variables(),
            aliases=("merra-2", "merra_2", "merra"),
            native_resolution="1h",
            default_partition_cadence="monthly",
            partition_start_date="1980-01-01",
            credential_service="earthdata",
            concurrency_key="nasa_earthdata",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/merra2",
            dagster_asset_key=("point", "merra2"),
            description="NASA MERRA-2 atmospheric aerosol, radiation, and surface reanalysis point stream.",
        ),
        SourceSpec(
            name="open_meteo",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.reanalysis.open_meteo:OpenMeteo",
            variables=_build_open_meteo_variables(),
            aliases=("open-meteo", "openmeteo"),
            native_resolution="1h",
            default_partition_cadence="monthly",
            partition_start_date="1940-01-01",
            credential_service=None,
            concurrency_key="open_meteo_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/open_meteo",
            dagster_asset_key=("point", "open_meteo"),
            description="Open-Meteo historical archive and forecast point meteorology API.",
        ),
        SourceSpec(
            name="nasa_power",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.satellite.nasa_power:NASAPower",
            variables=_build_nasa_power_variables(),
            aliases=("nasa-power", "nasapower", "power"),
            native_resolution="1h",
            default_partition_cadence="monthly",
            partition_start_date="1981-01-01",
            credential_service=None,
            concurrency_key="nasa_power_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/nasa_power",
            dagster_asset_key=("point", "nasa_power"),
            description="NASA Prediction Of Worldwide Energy Resources (POWER) solar and meteorology API.",
        ),
        SourceSpec(
            name="pvgis",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.satellite.pvgis:PVGIS",
            variables=_build_pvgis_variables(),
            aliases=("pv-gis", "pv_gis"),
            native_resolution="1h",
            default_partition_cadence="yearly",
            partition_start_date="2005-01-01",
            credential_service=None,
            concurrency_key="pvgis_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/pvgis",
            dagster_asset_key=("point", "pvgis"),
            description="EU JRC Photovoltaic Geographical Information System (PVGIS) solar irradiance API.",
        ),
        SourceSpec(
            name="sarah3",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.satellite.sarah3:SARAH3",
            variables=_build_sarah3_variables(),
            aliases=("sarah-3", "sarah_3", "cmsaf_sarah3", "cm_saf_sarah3"),
            native_resolution="1h",
            default_partition_cadence="monthly",
            partition_start_date="1983-01-01",
            credential_service=None,
            concurrency_key="cmsaf_sarah3_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/sarah3",
            dagster_asset_key=("point", "sarah3"),
            description="EUMETSAT CM SAF SARAH-3 geostationary satellite surface solar irradiance record.",
        ),
        SourceSpec(
            name="landsaf",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.satellite.landsaf:LANDSAF",
            variables=_build_landsaf_variables(),
            aliases=("land-saf", "land_saf", "lsa_saf", "lsa-saf"),
            native_resolution="30min",
            default_partition_cadence="monthly",
            partition_start_date="2004-01-01",
            credential_service="landsaf",
            concurrency_key="landsaf_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/landsaf",
            dagster_asset_key=("point", "landsaf"),
            description="EUMETSAT LSA SAF MSG SEVIRI radiation, land surface temperature, and evapotranspiration products.",
        ),
        SourceSpec(
            name="tropomi",
            modality="point",
            extractor_cls="masharikiweather.extract.apis.satellite.tropomi:TROPOMI",
            variables=_build_tropomi_variables(),
            aliases=("sentinel5p", "sentinel-5p", "sentinel_5p", "s5p"),
            native_resolution="1D",
            default_partition_cadence="monthly",
            partition_start_date="2018-04-30",
            credential_service="cdse",
            concurrency_key="tropomi_http",
            max_concurrency=4,
            storage_format="parquet",
            storage_subpath="obs/tropomi",
            dagster_asset_key=("point", "tropomi"),
            description="Copernicus Sentinel-5P TROPOMI trace-gas, aerosol, and cloud column retrievals.",
        ),
    )


# =====================================================================
# 5. SourceRegistry Singleton & @register_source Decorator
# =====================================================================


def _iter_entry_points(group: str) -> Iterable[Any]:
    """Safely extract entry points for ``group`` across Python 3.11+ and test mocks."""
    try:
        eps = importlib.metadata.entry_points(group=group)
    except TypeError:
        eps = importlib.metadata.entry_points()
        if hasattr(eps, "select"):
            eps = eps.select(group=group)
        elif isinstance(eps, dict):
            eps = eps.get(group, ())
    if isinstance(eps, dict):
        return eps.get(group, ())
    return eps


class SourceRegistry:
    """
    Thread-safe singleton registry for built-in and third-party weather data sources.

    Built-in sources are registered lazily via ``"module.path:ClassName"`` strings so
    inspecting sources or metadata never imports optional dependencies such as
    ``dagster``, ``cdsapi``, ``earthaccess``, ``h5py``, ``scipy``, or ``requests``.
    """

    _lock: threading.RLock = threading.RLock()
    _specs: Dict[str, SourceSpec] = {}
    _alias_map: Dict[str, str] = {}
    _builtins_loaded: bool = False
    _loaded_entry_point_groups: Set[str] = set()

    @classmethod
    def _ensure_builtins(cls) -> None:
        with cls._lock:
            if cls._builtins_loaded:
                return
            cls._builtins_loaded = True
            for spec in _build_builtin_specs():
                cls._store_spec_unlocked(spec, overwrite=False)

    @classmethod
    def _ensure_initialized(cls, *, include_entry_points: bool = True) -> None:
        cls._ensure_builtins()
        if include_entry_points and "masharikiweather.sources" not in cls._loaded_entry_point_groups:
            cls.discover_entry_point_plugins("masharikiweather.sources")

    @classmethod
    def _store_spec_unlocked(cls, spec: SourceSpec, *, overwrite: bool) -> SourceSpec:
        canonical = spec.name
        if canonical in cls._specs and not overwrite:
            raise ValueError(
                f"Source '{canonical}' is already registered in SourceRegistry. "
                "Pass overwrite=True to replace the existing SourceSpec."
            )
        if isinstance(spec.extractor_cls, str) and not spec.extractor_cls:
            raise ValueError(
                f"Source '{canonical}' must specify a non-empty extractor_cls "
                "('module.path:ClassName' or concrete class)."
            )

        # Remove stale aliases pointing to this canonical source when overwriting
        if canonical in cls._specs:
            stale = [alias for alias, target in cls._alias_map.items() if target == canonical]
            for alias in stale:
                cls._alias_map.pop(alias, None)

        cls._specs[canonical] = spec
        cls._alias_map[canonical] = canonical
        for alias in spec.aliases:
            try:
                norm_alias = _clean_token(alias)
            except ValueError:
                continue
            cls._alias_map[norm_alias] = canonical
        return spec

    @classmethod
    def register(cls, spec: SourceSpec, *, overwrite: bool = False) -> SourceSpec:
        """
        Register a ``SourceSpec`` in the global ``SourceRegistry``.

        Parameters
        ----------
        spec : SourceSpec
            Declarative source specification.
        overwrite : bool, default=False
            Whether to overwrite an existing specification with the same canonical name.

        Returns
        -------
        SourceSpec
            Registered ``SourceSpec`` instance.
        """
        if not isinstance(spec, SourceSpec):
            raise TypeError(f"Expected SourceSpec instance, got {type(spec).__name__}.")
        with cls._lock:
            cls._ensure_builtins()
            return cls._store_spec_unlocked(spec, overwrite=overwrite)

    @classmethod
    def unregister(cls, name: str) -> None:
        """
        Remove a source and its registered aliases from ``SourceRegistry``.

        Idempotent if ``name`` is not currently registered (safe for test teardown).

        Parameters
        ----------
        name : str
            Canonical source name or alias to remove.
        """
        with cls._lock:
            cls._ensure_builtins()
            try:
                canonical = normalize_source_name(name)
            except ValueError:
                return
            cls._specs.pop(canonical, None)
            stale = [alias for alias, target in cls._alias_map.items() if target == canonical]
            for alias in stale:
                cls._alias_map.pop(alias, None)

    @classmethod
    def get(cls, name: str) -> SourceSpec:
        """
        Retrieve the ``SourceSpec`` for ``name`` (normalizing aliases lazily).

        Parameters
        ----------
        name : str
            Canonical source name or registered alias.

        Returns
        -------
        SourceSpec
            Matching source specification.

        Raises
        ------
        KeyError
            If no source matching ``name`` is registered.
        """
        cls._ensure_initialized()
        try:
            canonical = normalize_source_name(name)
        except ValueError as err:
            raise KeyError(f"Invalid source identifier {name!r}: {err}") from err

        with cls._lock:
            spec = cls._specs.get(canonical)
            if spec is not None:
                return spec
            available = sorted(cls._specs.keys())

        close = difflib.get_close_matches(canonical, available, n=3, cutoff=0.5)
        hint = f" Did you mean: {close}?" if close else ""
        raise KeyError(
            f"Unknown MasharikiWeather source {name!r} (normalized: {canonical!r}).{hint} "
            f"Registered sources: {available}."
        )

    @classmethod
    def has(cls, name: str) -> bool:
        """Return ``True`` if ``name`` (or any of its aliases) is registered."""
        cls._ensure_initialized()
        try:
            canonical = normalize_source_name(name)
        except ValueError:
            return False
        with cls._lock:
            return canonical in cls._specs

    @classmethod
    def list_sources(cls, modality: Optional[str] = None) -> List[str]:
        """
        Return sorted canonical names of registered sources, optionally filtered by modality.

        Parameters
        ----------
        modality : Optional[str], default=None
            Filter by ``"station"``, ``"gridded"``, ``"point"``, or ``"static"``.

        Returns
        -------
        List[str]
            Sorted list of canonical source keys.
        """
        cls._ensure_initialized()
        mod_filter: Optional[str] = None
        if modality is not None:
            mod_filter = str(modality).strip().lower()
            if mod_filter not in _VALID_MODALITIES:
                raise ValueError(
                    f"Invalid modality filter {modality!r}. Expected one of {_VALID_MODALITIES}."
                )
        with cls._lock:
            if mod_filter is None:
                return sorted(cls._specs.keys())
            return sorted(name for name, spec in cls._specs.items() if spec.modality == mod_filter)

    @classmethod
    def resolve_extractor_class(cls, name: str) -> Type[Any]:
        """
        Resolve and dynamically import the extractor class for ``name`` on demand.

        Parameters
        ----------
        name : str
            Canonical source name or alias.

        Returns
        -------
        Type[Any]
            Extractor class associated with the source.
        """
        spec = cls.get(name)
        target = spec.extractor_cls
        if not isinstance(target, str):
            return target

        if ":" not in target:
            raise ValueError(
                f"Invalid lazy import target {target!r} for source {spec.name!r}. "
                "Expected 'module.path:ClassName'."
            )
        module_path, attr_name = target.split(":", 1)
        module = importlib.import_module(module_path)
        extractor_cls = getattr(module, attr_name)
        return extractor_cls

    @classmethod
    def create_extractor(cls, name: str, **kwargs: Any) -> Any:
        """
        Instantiate the extractor registered for ``name`` with ``kwargs``.

        Parameters
        ----------
        name : str
            Canonical source name or alias.
        **kwargs : Any
            Keyword arguments forwarded to the extractor constructor.

        Returns
        -------
        Any
            Instantiated extractor object.
        """
        extractor_cls = cls.resolve_extractor_class(name)
        return extractor_cls(**kwargs)

    @classmethod
    def _match_variable_in_spec(cls, spec: SourceSpec, variable: str) -> Optional[VariableSpec]:
        """Match a variable name, alias, or sensor-tagged column against ``spec.variables``."""
        raw = str(variable).strip()
        if not raw:
            return None

        # 1. Direct exact key match
        if raw in spec.variables:
            return spec.variables[raw]

        raw_low = raw.lower()
        norm_key = _MULTI_UNDERSCORE_RE.sub("_", _SEPARATOR_RE.sub("_", raw_low)).strip("_")

        # 2. Case-insensitive / normalized key or canonical_name match
        for key, var_spec in spec.variables.items():
            if key.lower() == raw_low or var_spec.canonical_name.lower() == raw_low:
                return var_spec
            key_norm = _MULTI_UNDERSCORE_RE.sub("_", _SEPARATOR_RE.sub("_", key.lower())).strip("_")
            canon_norm = _MULTI_UNDERSCORE_RE.sub(
                "_", _SEPARATOR_RE.sub("_", var_spec.canonical_name.lower())
            ).strip("_")
            if norm_key and (key_norm == norm_key or canon_norm == norm_key):
                return var_spec

        # 3. Alias match (exact lowercase or normalized)
        for var_spec in spec.variables.values():
            for alias in var_spec.aliases:
                alias_low = alias.lower()
                if alias_low == raw_low:
                    return var_spec
                alias_norm = _MULTI_UNDERSCORE_RE.sub(
                    "_", _SEPARATOR_RE.sub("_", alias_low)
                ).strip("_")
                if norm_key and alias_norm == norm_key:
                    return var_spec

        # 4. Safe sensor-suffix stripping (e.g., 'te_s1', 'te_sensor_1', '2m_temperature_s2'; never corrupts 'uv_index')
        match = _TRAILING_SENSOR_SUFFIX_RE.match(raw)
        if match:
            base_part = match.group("base")
            if base_part:
                return cls._match_variable_in_spec(spec, base_part)

        return None

    @classmethod
    def resolve_variable(cls, source: str, variable: str) -> VariableSpec:
        """
        Validate and resolve ``variable`` against the catalog of ``source``.

        Parameters
        ----------
        source : str
            Canonical source name or alias.
        variable : str
            Canonical variable name, provider short code, alias, or sensor-qualified
            column name.

        Returns
        -------
        VariableSpec
            Matching physical variable specification for ``source``.

        Raises
        ------
        KeyError
            If ``source`` is not registered.
        VariableNotAvailableError
            If ``variable`` is not provided by ``source`` (subclass of ``ValueError``).
        """
        spec = cls.get(source)
        matched = cls._match_variable_in_spec(spec, variable)
        if matched is not None:
            return matched

        # Collect fuzzy matches within the target source and cross-source alternatives
        candidates: List[str] = []
        for key, var_spec in spec.variables.items():
            candidates.append(key)
            candidates.extend(var_spec.aliases)
        close = difflib.get_close_matches(str(variable).strip().lower(), [c.lower() for c in candidates], n=3, cutoff=0.55)

        alternatives: List[str] = []
        with cls._lock:
            other_specs = [s for k, s in cls._specs.items() if k != spec.name]
        for other in other_specs:
            if cls._match_variable_in_spec(other, variable) is not None:
                alternatives.append(other.name)

        hint_parts: List[str] = []
        if close:
            hint_parts.append(f"Did you mean: {close}?")
        if alternatives:
            hint_parts.append(f"Available in alternative source(s): {sorted(alternatives)}.")
        hint = (" " + " ".join(hint_parts)) if hint_parts else ""

        from .base import VariableNotAvailableError

        raise VariableNotAvailableError(
            f"Variable {variable!r} is not available for source {spec.name!r}.{hint} "
            f"Supported canonical variables ({len(spec.variables)}): {sorted(spec.variables.keys())}."
        )

    @classmethod
    def discover_entry_point_plugins(cls, group: str = "masharikiweather.sources") -> int:
        """
        Discover and load external plugins exposed via ``importlib.metadata`` entry points.

        Each entry point in ``group`` may resolve to:
        - A ``SourceSpec`` instance (registered directly with ``overwrite=True``).
        - A callable ``register()`` hook returning a ``SourceSpec``, a sequence of
          ``SourceSpec`` instances, or ``None`` after calling ``SourceRegistry.register``.
        - A class decorated with ``@register_source`` (which registers itself on import
          or exposes ``source_spec``).

        Malformed or failing third-party entry points are logged via ``logger.error``
        and skipped without crashing the registry.

        Parameters
        ----------
        group : str, default="masharikiweather.sources"
            Entry-point group name.

        Returns
        -------
        int
            Number of entry-point plugins successfully loaded.
        """
        cls._ensure_builtins()
        loaded_count = 0

        try:
            eps = list(_iter_entry_points(group))
        except Exception as err:
            logger.error("Failed to enumerate entry points for group '%s': %s", group, err)
            with cls._lock:
                cls._loaded_entry_point_groups.add(group)
            return 0

        for ep in eps:
            ep_name = getattr(ep, "name", repr(ep))
            try:
                before_keys = set(cls._specs.keys())
                target = ep.load()

                if isinstance(target, SourceSpec):
                    cls.register(target, overwrite=True)
                    loaded_count += 1
                elif isinstance(target, type) and isinstance(getattr(target, "source_spec", None), SourceSpec):
                    cls.register(getattr(target, "source_spec"), overwrite=True)
                    loaded_count += 1
                elif callable(target) and not isinstance(target, type):
                    result = target()
                    if isinstance(result, SourceSpec):
                        cls.register(result, overwrite=True)
                        loaded_count += 1
                    elif isinstance(result, (list, tuple, set)):
                        valid_specs = [item for item in result if isinstance(item, SourceSpec)]
                        if not valid_specs:
                            raise TypeError(
                                f"Entry point '{ep_name}' returned sequence with no SourceSpec items."
                            )
                        for spec_item in valid_specs:
                            cls.register(spec_item, overwrite=True)
                        loaded_count += len(valid_specs)
                    elif result is None:
                        after_keys = set(cls._specs.keys())
                        delta = len(after_keys - before_keys)
                        loaded_count += max(1, delta)
                    else:
                        raise TypeError(
                            f"Entry point '{ep_name}' callable returned unsupported type "
                            f"{type(result).__name__}; expected SourceSpec, sequence, or None."
                        )
                elif isinstance(target, type):
                    # Class decorated at import time may already have registered itself
                    after_keys = set(cls._specs.keys())
                    if after_keys - before_keys:
                        loaded_count += len(after_keys - before_keys)
                    else:
                        raise TypeError(
                            f"Entry point '{ep_name}' resolved to class {target.__name__} "
                            "without a SourceSpec or @register_source decorator."
                        )
                else:
                    raise TypeError(
                        f"Entry point '{ep_name}' resolved to unsupported object of type "
                        f"{type(target).__name__}."
                    )
            except Exception as err:
                logger.error(
                    "Failed to load MasharikiWeather source plugin entry point '%s' (group='%s'): %s",
                    ep_name,
                    group,
                    err,
                )

        with cls._lock:
            cls._loaded_entry_point_groups.add(group)
        return loaded_count

    discover_plugins = discover_entry_point_plugins


def register_source(
    spec: SourceSpec,
    *,
    overwrite: bool = True,
) -> Callable[[Type[_T]], Type[_T]]:
    """
    Class decorator binding ``spec`` to the decorated extractor class and registering
    it in ``SourceRegistry``.

    Parameters
    ----------
    spec : SourceSpec
        Declarative source metadata specification.
    overwrite : bool, default=True
        Whether to overwrite an existing registration for ``spec.name``.

    Returns
    -------
    Callable[[Type[_T]], Type[_T]]
        Class decorator returning the decorated class unchanged with
        ``cls.source_spec`` attached.
    """
    if not isinstance(spec, SourceSpec):
        raise TypeError(f"@register_source requires a SourceSpec instance, got {type(spec).__name__}.")

    def _decorator(cls: Type[_T]) -> Type[_T]:
        bound_spec = replace(spec, extractor_cls=cls)
        SourceRegistry.register(bound_spec, overwrite=overwrite)
        setattr(cls, "source_spec", bound_spec)
        return cls

    return _decorator


__all__: List[str] = [
    "PartitionCadence",
    "SourceModality",
    "SourceRegistry",
    "SourceSpec",
    "StorageFormat",
    "VariableSpec",
    "normalize_source_name",
    "register_source",
]
