"""
Canonical Storage Layout, Path Resolution, and Atomic Metadata Catalog Writer.

Implements the unified on-disk storage contract for MasharikiWeather:

1. ``resolve_data_root``: Deterministic data-root resolution honoring explicit
   caller arguments, ``MASHARIKI_DATA_DIR``, and ``Path.cwd() / "mashariki-data"``.
2. ``PathResolver``: Canonical write paths for observational Parquet partitions,
   gridded Zarr partitions, and source-scoped metadata catalogs, paired with
   deprecated legacy-path discovery and station-column canonicalization on read.
3. ``MetadataCatalogWriter``: Unified, thread-safe, atomic writer for
   ``installation.parquet`` and ``parameters.parquet`` with non-destructive
   upsert semantics and strict preservation of unknown metadata (never
   defaulting unknown ``country`` to ``"KE"`` or missing ``elevation`` to ``0.0``).
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger("MasharikiWeather.Extract.Storage")


# =====================================================================
# 1. Canonical Schema Constants & Legacy Alias Tables
# =====================================================================

CANONICAL_INSTALLATION_COLUMNS: Tuple[str, ...] = (
    "station_id",
    "station_name",
    "latitude",
    "longitude",
    "elevation",
    "country",
    "network",
    "source",
)

CANONICAL_PARAMETER_COLUMNS: Tuple[str, ...] = (
    "parameter_id",
    "parameter",
    "standard_name",
    "units",
    "physical_type",
    "resampling_method",
    "description",
    "source",
)

LEGACY_STATION_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "station_id": ("station_code", "primary_station_id", "station", "ID", "id"),
    "latitude": ("lat", "LAT"),
    "longitude": ("lon", "LON"),
    "elevation": (
        "elev",
        "ELEV",
        "altitude",
        "elevationmsl",
        "height_of_station_above_sea_level",
    ),
}

_SOURCE_KEY_ALIASES: Dict[str, str] = {
    # Observational sources & legacy Dagster asset names
    "tahmo": "tahmo",
    "tahmo_station": "tahmo",
    "tahmo_stations": "tahmo",
    "tahmo_station_observations": "tahmo",
    "ghcn": "ghcn",
    "ghcnd": "ghcn",
    "ghcn_d": "ghcn",
    "ghcn_h": "ghcn",
    "ghcn_daily": "ghcn",
    "ghcn-daily": "ghcn",
    "ghcn_hourly": "ghcn",
    "ghcn-hourly": "ghcn",
    "ghcn_observations": "ghcn",
    "ghcn_station_observations": "ghcn",
    "cds_insitu": "cds_insitu",
    "cds-insitu": "cds_insitu",
    "cds_in_situ": "cds_insitu",
    "cds": "cds_insitu",
    "insitu": "cds_insitu",
    "cds_insitu_observations": "cds_insitu",
    "cds_insitu_station_observations": "cds_insitu",
    # Gridded sources & legacy Dagster asset names
    "era5": "era5",
    "era5_gridded": "era5",
    "era5_reanalysis": "era5",
    "era5_gridded_reanalysis": "era5",
    "imerg": "imerg",
    "imerg_gridded": "imerg",
    "imerg_precipitation": "imerg",
    "imerg_satellite_precipitation": "imerg",
    # Auxiliary reanalysis / satellite point sources
    "cams": "cams",
    "merra2": "merra2",
    "merra-2": "merra2",
    "merra_2": "merra2",
    "open_meteo": "open_meteo",
    "open-meteo": "open_meteo",
    "openmeteo": "open_meteo",
    "nasa_power": "nasa_power",
    "nasa-power": "nasa_power",
    "nasapower": "nasa_power",
    "pvgis": "pvgis",
    "sarah3": "sarah3",
    "sarah-3": "sarah3",
    "sarah_3": "sarah3",
    "landsaf": "landsaf",
    "land-saf": "landsaf",
    "land_saf": "landsaf",
    "tropomi": "tropomi",
}

_LEGACY_OBS_DIR_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "tahmo": ("tahmo_station_observations", "tahmo_station", "tahmo_stations"),
    "ghcn": (
        "ghcn_station_observations",
        "ghcn_observations",
        "ghcnd",
        "ghcn_daily",
        "ghcn_hourly",
    ),
    "cds_insitu": (
        "cds_insitu_observations",
        "cds_insitu_station_observations",
        "cds-insitu",
        "cds",
        "insitu",
    ),
}

_LEGACY_GRIDDED_DIR_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "era5": ("era5_gridded", "era5_gridded_reanalysis", "era5_reanalysis"),
    "imerg": ("imerg_gridded", "imerg_satellite_precipitation", "imerg_precipitation"),
}

_NULL_TEXT_MARKERS = frozenset({"", "nan", "none", "null", "<na>", "nat"})

_CATALOG_WRITE_LOCK = threading.RLock()


# =====================================================================
# 2. Data Root & Source Key Resolution
# =====================================================================


def resolve_data_root(root_dir: Optional[Union[str, Path]] = None) -> Path:
    """
    Resolve the MasharikiWeather data root directory with strict precedence.

    Resolution precedence:
    1. Explicit ``root_dir`` argument when provided (non-``None`` and, if a
       string, non-empty after stripping whitespace).
    2. Environment variable ``MASHARIKI_DATA_DIR`` when non-empty.
    3. ``Path.cwd() / "mashariki-data"``.

    Parameters
    ----------
    root_dir : Optional[Union[str, Path]]
        Explicit root directory override.

    Returns
    -------
    Path
        Resolved filesystem path for the data root directory.
    """
    if root_dir is not None:
        if not isinstance(root_dir, str) or root_dir.strip():
            return Path(root_dir).expanduser()

    env_dir = os.environ.get("MASHARIKI_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    return Path.cwd() / "mashariki-data"


def canonicalize_source_key(source_key: str) -> str:
    """
    Normalize a raw source identifier or legacy asset name to its canonical key.

    Parameters
    ----------
    source_key : str
        Source name or alias (e.g. ``"ghcnd"``, ``"cds-insitu"``,
        ``"tahmo_station_observations"``, ``"chirps"``).

    Returns
    -------
    str
        Canonical lowercase source key suitable for directory layout paths.

    Raises
    ------
    ValueError
        If ``source_key`` is empty or contains path-traversal separators.
    """
    raw = str(source_key).strip().lower()
    if not raw:
        raise ValueError("source_key must be a non-empty string.")
    if ".." in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"source_key contains invalid path characters: {source_key!r}")
    if raw in _SOURCE_KEY_ALIASES:
        return _SOURCE_KEY_ALIASES[raw]
    try:
        from .registry import normalize_source_name

        return normalize_source_name(raw)
    except ImportError:
        return raw


def _normalize_dataset_tier(dataset_tier: Optional[str]) -> Optional[str]:
    """Normalize an optional dataset tier name (e.g. ``'controlled'`` or ``'raw'``)."""
    if dataset_tier is None:
        return None
    cleaned = str(dataset_tier).strip().lower()
    if not cleaned:
        raise ValueError("dataset_tier must be a non-empty string when provided.")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"dataset_tier contains invalid path characters: {dataset_tier!r}")
    return cleaned


def _strip_extension(name: str, ext: str) -> str:
    """Strip a trailing file extension case-insensitively if already present."""
    cleaned = str(name).strip()
    if not cleaned:
        raise ValueError("Partition name must be a non-empty string.")
    if cleaned.lower().endswith(ext.lower()):
        cleaned = cleaned[: -len(ext)]
    if not cleaned:
        raise ValueError(f"Partition name cannot be empty after stripping {ext!r}.")
    return cleaned


def _decode_scalar_text(val: Any) -> Optional[str]:
    """Decode bytes/scalars to a clean stripped string, returning None for nulls."""
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray)):
        text = val.decode("utf-8", errors="ignore").strip()
    else:
        try:
            if pd.isna(val):
                return None
        except (TypeError, ValueError):
            pass
        text = str(val).strip()
    if text.lower() in _NULL_TEXT_MARKERS:
        return None
    return text


def _dedupe_paths(paths: Iterable[Path]) -> List[Path]:
    """Deduplicate paths while preserving order."""
    seen: set[Path] = set()
    ordered: List[Path] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered


def _atomic_write_parquet(
    df: pd.DataFrame,
    target_path: Path,
    *,
    compression: str = "snappy",
    index: bool = False,
) -> Path:
    """
    Atomically write a DataFrame to Parquet via a sibling UUID temp file.

    Stages the temporary file in ``target_path.parent`` (never ``/tmp``) so
    ``os.replace`` executes atomically on the same filesystem without exposing
    partial writes or clobbering existing catalogs on failure.

    Parameters
    ----------
    df : pd.DataFrame
        Tabular payload of shape ``(N_rows, C_cols)`` to serialize.
    target_path : Path
        Destination ``.parquet`` file path.
    compression : str, default="snappy"
        Parquet compression codec passed to PyArrow.
    index : bool, default=False
        Whether to serialize the DataFrame index.

    Returns
    -------
    Path
        Final written ``target_path``.
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        df.to_parquet(tmp_path, engine="pyarrow", compression=compression, index=index)
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


# =====================================================================
# 3. Station Column Canonicalization
# =====================================================================


def canonicalize_station_columns(
    df: pd.DataFrame,
    *,
    warn_legacy: bool = True,
) -> pd.DataFrame:
    """
    Map legacy station identity and coordinate aliases to canonical column names.

    Canonical mappings:
    - ``station_code``, ``primary_station_id``, ``station``, ``ID``, ``id`` -> ``station_id``
    - ``lat``, ``LAT`` -> ``latitude``
    - ``lon``, ``LON`` -> ``longitude``
    - ``elev``, ``ELEV``, ``altitude``, ``elevationmsl``,
      ``height_of_station_above_sea_level`` -> ``elevation``

    DataFrame schema:
    - Input: ``(N_rows, C_in)`` with canonical and/or legacy alias columns.
    - Output: ``(N_rows, C_out)`` with ``C_out <= C_in``; no row values or
      non-alias columns are dropped. When both a canonical column and one or
      more legacy aliases exist, non-null values from aliases fill missing
      entries in the canonical column before removing the redundant alias.

    Parameters
    ----------
    df : pd.DataFrame
        Station metadata or observation DataFrame.
    warn_legacy : bool, default=True
        If ``True``, emit a ``DeprecationWarning`` whenever one or more legacy
        column names are mapped to canonical names.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with canonicalized station column names.
    """
    out = df.copy()
    renamed_pairs: List[Tuple[str, str]] = []

    for canonical_col, aliases in LEGACY_STATION_COLUMN_ALIASES.items():
        present_aliases = [alias for alias in aliases if alias in out.columns]
        if not present_aliases:
            continue

        if canonical_col not in out.columns:
            primary_alias = present_aliases[0]
            out = out.rename(columns={primary_alias: canonical_col})
            renamed_pairs.append((primary_alias, canonical_col))
            extra_aliases = present_aliases[1:]
        else:
            extra_aliases = present_aliases

        for alias in extra_aliases:
            missing_mask = out[canonical_col].isna()
            if missing_mask.any():
                out[canonical_col] = out[canonical_col].where(~missing_mask, out[alias])
            out = out.drop(columns=[alias])
            renamed_pairs.append((alias, canonical_col))

    if renamed_pairs and warn_legacy:
        mapping_desc = ", ".join(f"'{old}' -> '{new}'" for old, new in renamed_pairs)
        msg = (
            f"Legacy station column name(s) detected and canonicalized ({mapping_desc}). "
            "Migrate writers to canonical columns ('station_id', 'latitude', 'longitude', 'elevation')."
        )
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        logger.warning(msg)

    return out


# =====================================================================
# 4. PathResolver
# =====================================================================


class PathResolver:
    """
    Unified on-disk path resolver for MasharikiWeather storage layout.

    Canonical write layout:
    - Observations directory: ``{root}/obs/{canonical_source}``
    - Observation partition: ``{root}/obs/{canonical_source}/{partition}.parquet``
    - Observation metadata dir: ``{root}/obs/{canonical_source}/metadata``
    - Installation catalog: ``{root}/obs/{canonical_source}/metadata/installation.parquet``
    - Parameters catalog: ``{root}/obs/{canonical_source}/metadata/parameters.parquet``
    - Gridded directory: ``{root}/gridded/{canonical_source}``
    - Gridded partition: ``{root}/gridded/{canonical_source}/{partition}.zarr``

    Read discovery helpers check canonical paths first and fall back to legacy
    directory layouts (such as ``{root}/obs/{source}_station_observations`` or
    ``{root}/{source}``) while emitting ``DeprecationWarning`` when only legacy
    paths exist.
    """

    def __init__(self, root_dir: Optional[Union[str, Path]] = None) -> None:
        self.root_dir: Path = resolve_data_root(root_dir)

    @property
    def root(self) -> Path:
        """Return the resolved root directory path."""
        return self.root_dir

    # --- Canonical Write Paths ---

    def obs_dir(
        self,
        source_key: str,
        dataset_tier: Optional[str] = None,
    ) -> Path:
        """
        Return canonical observation directory ``{root}/obs/{canonical_source}``
        or ``{root}/obs/{canonical_source}/{dataset_tier}`` when ``dataset_tier`` is set.
        """
        canonical = canonicalize_source_key(source_key)
        base_dir = self.root_dir / "obs" / canonical
        tier = _normalize_dataset_tier(dataset_tier)
        return base_dir / tier if tier is not None else base_dir

    def obs_partition_path(
        self,
        source_key: str,
        partition: str,
        dataset_tier: Optional[str] = None,
    ) -> Path:
        """Return canonical observation Parquet path for ``partition`` and optional ``dataset_tier``."""
        stem = _strip_extension(partition, ".parquet")
        return self.obs_dir(source_key, dataset_tier=dataset_tier) / f"{stem}.parquet"

    def obs_metadata_dir(
        self,
        source_key: str,
        dataset_tier: Optional[str] = None,
    ) -> Path:
        """Return canonical metadata directory for ``source_key`` and optional ``dataset_tier``."""
        return self.obs_dir(source_key, dataset_tier=dataset_tier) / "metadata"

    def obs_installation_path(
        self,
        source_key: str,
        dataset_tier: Optional[str] = None,
    ) -> Path:
        """Return canonical installation catalog path for ``source_key`` and optional ``dataset_tier``."""
        return self.obs_metadata_dir(source_key, dataset_tier=dataset_tier) / "installation.parquet"

    def obs_parameters_path(
        self,
        source_key: str,
        dataset_tier: Optional[str] = None,
    ) -> Path:
        """Return canonical parameters catalog path for ``source_key`` and optional ``dataset_tier``."""
        return self.obs_metadata_dir(source_key, dataset_tier=dataset_tier) / "parameters.parquet"

    def gridded_dir(self, source_key: str) -> Path:
        """Return canonical gridded directory ``{root}/gridded/{canonical_source}``."""
        canonical = canonicalize_source_key(source_key)
        return self.root_dir / "gridded" / canonical

    def gridded_partition_path(self, source_key: str, partition: str) -> Path:
        """Return canonical gridded Zarr path ``{root}/gridded/{canonical_source}/{partition}.zarr``."""
        stem = _strip_extension(partition, ".zarr")
        return self.gridded_dir(source_key) / f"{stem}.zarr"

    # --- Legacy Read Compatibility ---

    def _legacy_obs_candidates(self, source_key: str) -> List[Path]:
        canonical = canonicalize_source_key(source_key)
        raw = str(source_key).strip()
        raw_lower = raw.lower()
        canonical_path = self.obs_dir(canonical)

        candidates: List[Path] = [
            self.root_dir / "obs" / f"{canonical}_station_observations",
            self.root_dir / "obs" / f"{canonical}_observations",
        ]
        for legacy_name in _LEGACY_OBS_DIR_SUFFIXES.get(canonical, ()):
            candidates.append(self.root_dir / "obs" / legacy_name)
        if raw and raw_lower != canonical:
            candidates.append(self.root_dir / "obs" / raw)
            if raw_lower != raw:
                candidates.append(self.root_dir / "obs" / raw_lower)
        candidates.extend([
            self.root_dir / canonical,
            self.root_dir / f"{canonical}_station_observations",
        ])
        if raw and raw_lower != canonical:
            candidates.append(self.root_dir / raw)

        return [p for p in _dedupe_paths(candidates) if p != canonical_path]

    def _legacy_gridded_candidates(self, source_key: str) -> List[Path]:
        canonical = canonicalize_source_key(source_key)
        raw = str(source_key).strip()
        raw_lower = raw.lower()
        canonical_path = self.gridded_dir(canonical)

        candidates: List[Path] = [
            self.root_dir / "gridded" / f"{canonical}_gridded",
        ]
        for legacy_name in _LEGACY_GRIDDED_DIR_SUFFIXES.get(canonical, ()):
            candidates.append(self.root_dir / "gridded" / legacy_name)
        if raw and raw_lower != canonical:
            candidates.append(self.root_dir / "gridded" / raw)
            if raw_lower != raw:
                candidates.append(self.root_dir / "gridded" / raw_lower)
        candidates.extend([
            self.root_dir / canonical,
            self.root_dir / f"{canonical}_gridded",
        ])
        if raw and raw_lower != canonical:
            candidates.append(self.root_dir / raw)

        return [p for p in _dedupe_paths(candidates) if p != canonical_path]

    def find_obs_dirs(
        self,
        source_key: str,
        *,
        dataset_tier: Optional[str] = None,
        warn_legacy: bool = True,
    ) -> List[Path]:
        """
        Discover existing observation directories for ``source_key``.

        When ``dataset_tier`` is provided, checks ``{root}/obs/{canonical}/{tier}``
        first, followed by the flat canonical ``{root}/obs/{canonical}`` directory
        (without emitting a deprecation warning), and finally any existing legacy
        directories such as ``{root}/obs/{source}_station_observations`` or
        ``{root}/{source}``. Emits a ``DeprecationWarning`` and logs a warning if
        only legacy directories exist on disk.

        Parameters
        ----------
        source_key : str
            Source key or legacy alias.
        dataset_tier : Optional[str], default=None
            Optional dataset tier (e.g. ``'controlled'`` or ``'raw'``).
        warn_legacy : bool, default=True
            Emit ``DeprecationWarning`` when only legacy directories exist.

        Returns
        -------
        List[Path]
            Ordered list of existing observation directories.
        """
        canonical = canonicalize_source_key(source_key)
        tier = _normalize_dataset_tier(dataset_tier)
        canonical_dir = self.obs_dir(canonical)
        tiered_dir = self.obs_dir(canonical, dataset_tier=tier) if tier is not None else canonical_dir

        found: List[Path] = []
        if tier is not None and tiered_dir.exists() and tiered_dir.is_dir():
            found.append(tiered_dir)
        if canonical_dir.exists() and canonical_dir.is_dir():
            found.append(canonical_dir)

        has_canonical = bool(found)
        legacy_found = [
            p for p in self._legacy_obs_candidates(source_key) if p.exists() and p.is_dir()
        ]
        found.extend(legacy_found)
        found = _dedupe_paths(found)

        if not has_canonical and legacy_found and warn_legacy:
            msg = (
                f"Observation data for source '{canonical}' was found only in legacy "
                f"directory path(s) {[str(p) for p in legacy_found]}. "
                f"Canonical path is '{tiered_dir}'."
            )
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            logger.warning(msg)

        return found

    def find_gridded_dirs(
        self,
        source_key: str,
        *,
        warn_legacy: bool = True,
    ) -> List[Path]:
        """
        Discover existing gridded dataset directories for ``source_key``.

        Returns the canonical ``{root}/gridded/{canonical_source}`` directory
        first (when present), followed by any existing legacy directories such
        as ``{root}/gridded/{source}_gridded`` or ``{root}/{source}``. Emits a
        ``DeprecationWarning`` and logs a warning if only legacy directories
        exist on disk.

        Parameters
        ----------
        source_key : str
            Source key or legacy alias.
        warn_legacy : bool, default=True
            Emit ``DeprecationWarning`` when only legacy directories exist.

        Returns
        -------
        List[Path]
            Ordered list of existing gridded directories.
        """
        canonical = canonicalize_source_key(source_key)
        canonical_dir = self.gridded_dir(canonical)
        existing_canonical = canonical_dir.exists() and canonical_dir.is_dir()

        found: List[Path] = [canonical_dir] if existing_canonical else []
        legacy_found = [
            p for p in self._legacy_gridded_candidates(source_key) if p.exists() and p.is_dir()
        ]
        found.extend(legacy_found)

        if not existing_canonical and legacy_found and warn_legacy:
            msg = (
                f"Gridded data for source '{canonical}' was found only in legacy "
                f"directory path(s) {[str(p) for p in legacy_found]}. "
                f"Canonical path is '{canonical_dir}'."
            )
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            logger.warning(msg)

        return found

    def find_metadata_files(
        self,
        source_key: str,
        *,
        dataset_tier: Optional[str] = None,
        warn_legacy: bool = True,
    ) -> Tuple[Optional[Path], Optional[Path]]:
        """
        Locate ``installation.parquet`` and ``parameters.parquet`` for ``source_key``.

        When ``dataset_tier`` is provided, checks
        ``{root}/obs/{canonical_source}/{tier}/metadata/`` first, then shared
        canonical ``{root}/obs/{canonical_source}/metadata/`` (without emitting a
        deprecation warning), followed by legacy locations and global root-level
        metadata paths. Emits a ``DeprecationWarning`` when either resolved file
        resides at a legacy path.

        Parameters
        ----------
        source_key : str
            Source key or legacy alias.
        dataset_tier : Optional[str], default=None
            Optional dataset tier (e.g. ``'controlled'`` or ``'raw'``).
        warn_legacy : bool, default=True
            Emit ``DeprecationWarning`` if a legacy metadata location is used.

        Returns
        -------
        Tuple[Optional[Path], Optional[Path]]
            Tuple ``(installation_path, parameters_path)``, with ``None`` for
            any file not found on disk.
        """
        canonical = canonicalize_source_key(source_key)
        tier = _normalize_dataset_tier(dataset_tier)
        canonical_inst = self.obs_installation_path(canonical)
        canonical_params = self.obs_parameters_path(canonical)
        canonical_obs_dir = self.obs_dir(canonical)

        legacy_obs_dirs = [
            p for p in self._legacy_obs_candidates(source_key) if p.exists() and p.is_dir()
        ]

        inst_candidates: List[Path] = []
        params_candidates: List[Path] = []
        valid_canonical_inst: set[Path] = {canonical_inst}
        valid_canonical_params: set[Path] = {canonical_params}

        if tier is not None:
            tiered_inst = self.obs_installation_path(canonical, dataset_tier=tier)
            tiered_params = self.obs_parameters_path(canonical, dataset_tier=tier)
            tiered_obs_dir = self.obs_dir(canonical, dataset_tier=tier)
            valid_canonical_inst.add(tiered_inst)
            valid_canonical_params.add(tiered_params)
            inst_candidates.extend([
                tiered_inst,
                tiered_obs_dir / "metadata" / "stations.parquet",
                tiered_obs_dir / "installation.parquet",
                tiered_obs_dir / "stations.parquet",
            ])
            params_candidates.extend([
                tiered_params,
                tiered_obs_dir / "parameters.parquet",
                tiered_obs_dir / "parameters_registry.parquet",
            ])

        inst_candidates.extend([
            canonical_inst,
            canonical_obs_dir / "metadata" / "stations.parquet",
            canonical_obs_dir / "installation.parquet",
            canonical_obs_dir / "stations.parquet",
        ])
        params_candidates.extend([
            canonical_params,
            canonical_obs_dir / "parameters.parquet",
            canonical_obs_dir / "parameters_registry.parquet",
        ])

        for ldir in legacy_obs_dirs:
            inst_candidates.extend([
                ldir / "metadata" / "installation.parquet",
                ldir / "metadata" / "stations.parquet",
                ldir / "installation.parquet",
                ldir / "stations.parquet",
            ])
            params_candidates.extend([
                ldir / "metadata" / "parameters.parquet",
                ldir / "parameters.parquet",
                ldir / "parameters_registry.parquet",
            ])

        inst_candidates.extend([
            self.root_dir / "metadata" / "installation.parquet",
            self.root_dir / "metadata" / "stations.parquet",
            self.root_dir / "installation.parquet",
            self.root_dir / "stations.parquet",
            self.root_dir / "stations_registry.parquet",
        ])
        params_candidates.extend([
            self.root_dir / "metadata" / "parameters.parquet",
            self.root_dir / "parameters.parquet",
            self.root_dir / "parameters_registry.parquet",
        ])

        inst_found = next((p for p in _dedupe_paths(inst_candidates) if p.is_file()), None)
        params_found = next((p for p in _dedupe_paths(params_candidates) if p.is_file()), None)

        legacy_hits: List[str] = []
        if inst_found is not None and inst_found not in valid_canonical_inst:
            legacy_hits.append(f"installation='{inst_found}' (canonical: '{canonical_inst}')")
        if params_found is not None and params_found not in valid_canonical_params:
            legacy_hits.append(f"parameters='{params_found}' (canonical: '{canonical_params}')")

        if legacy_hits and warn_legacy:
            msg = (
                f"Metadata catalog(s) for source '{canonical}' resolved from legacy path(s): "
                + "; ".join(legacy_hits)
            )
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            logger.warning(msg)

        return inst_found, params_found

    @staticmethod
    def canonicalize_station_columns(
        df: pd.DataFrame,
        *,
        warn_legacy: bool = True,
    ) -> pd.DataFrame:
        """
        Delegate to module-level :func:`canonicalize_station_columns`.

        Parameters
        ----------
        df : pd.DataFrame
            Station metadata or observation DataFrame.
        warn_legacy : bool, default=True
            Emit ``DeprecationWarning`` when legacy aliases are renamed.

        Returns
        -------
        pd.DataFrame
            Copy of ``df`` with canonical station column names.
        """
        return canonicalize_station_columns(df, warn_legacy=warn_legacy)


# =====================================================================
# 5. MetadataCatalogWriter
# =====================================================================


def _coerce_to_dataframe(
    data: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
) -> pd.DataFrame:
    """Convert a DataFrame, sequence of record mappings, or None into a DataFrame copy."""
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    records = list(data)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def _upsert_by_key(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
    *,
    key_col: str,
    canonical_cols: Tuple[str, ...],
) -> pd.DataFrame:
    """
    Merge ``incoming`` into ``existing`` by ``key_col`` without losing prior rows.

    Schema:
    - Input: ``existing (N_old, C_old)``, ``incoming (N_new, C_new)``
    - Output: ``(N_union, C_union)`` with ``canonical_cols`` ordered first and
      any extra columns preserved after them. For overlapping keys, non-null
      values from ``incoming`` overwrite ``existing``, while null incoming
      entries preserve existing non-null values.
    """
    if existing.empty and incoming.empty:
        all_cols = list(canonical_cols) + [
            c for c in list(existing.columns) + list(incoming.columns) if c not in canonical_cols
        ]
        return pd.DataFrame(columns=_dedupe_strs(all_cols))

    all_cols = _dedupe_strs(
        list(canonical_cols) + list(existing.columns) + list(incoming.columns)
    )

    merged_records: Dict[str, Dict[str, Any]] = {}

    if not existing.empty:
        for row in existing.to_dict(orient="records"):
            key_val = _decode_scalar_text(row.get(key_col))
            if key_val is None:
                continue
            merged_records[key_val] = dict(row)
            merged_records[key_val][key_col] = key_val

    if not incoming.empty:
        for row in incoming.to_dict(orient="records"):
            key_val = _decode_scalar_text(row.get(key_col))
            if key_val is None:
                continue
            if key_val not in merged_records:
                merged_records[key_val] = dict(row)
                merged_records[key_val][key_col] = key_val
            else:
                target = merged_records[key_val]
                for col, val in row.items():
                    if _is_non_null(val):
                        target[col] = val
                    elif col not in target:
                        target[col] = val
                target[key_col] = key_val

    if not merged_records:
        return pd.DataFrame(columns=all_cols)

    ordered_rows: List[Dict[str, Any]] = []
    for rec in merged_records.values():
        ordered_rows.append({col: rec.get(col, None) for col in all_cols})

    out = pd.DataFrame(ordered_rows, columns=all_cols)
    return out


def _dedupe_strs(items: Iterable[str]) -> List[str]:
    """Deduplicate string sequences while preserving insertion order."""
    seen: set[str] = set()
    result: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _is_non_null(val: Any) -> bool:
    """Return True iff scalar value is neither None nor NaN/NaT/pd.NA."""
    if val is None:
        return False
    if isinstance(val, (list, tuple, dict, np.ndarray)):
        return True
    try:
        return bool(pd.notna(val))
    except (TypeError, ValueError):
        return True


class MetadataCatalogWriter:
    """
    Unified atomic writer for station ``installation.parquet`` and
    ``parameters.parquet`` catalogs.

    Canonical schemas:
    - ``installation.parquet``: ``(N_stations, 8 + C_extra)`` with leading columns
      ``['station_id', 'station_name', 'latitude', 'longitude', 'elevation',
      'country', 'network', 'source']`` plus any extra columns preserved cleanly.
      Unknown ``country`` values remain ``None`` (never defaulted to ``"KE"``),
      and unknown coordinates/elevations remain ``NaN`` (never defaulted to ``0.0``).
    - ``parameters.parquet``: ``(N_parameters, 8 + C_extra)`` with leading columns
      ``['parameter_id', 'parameter', 'standard_name', 'units', 'physical_type',
      'resampling_method', 'description', 'source']`` plus any extra columns.

    All disk writes use a sibling UUID temporary file in the destination parent
    directory followed by ``os.replace`` so concurrent readers never observe
    truncated files and existing catalogs remain intact on write failure.
    """

    def __init__(
        self,
        root_dir: Optional[Union[str, Path]] = None,
        *,
        path_resolver: Optional[PathResolver] = None,
    ) -> None:
        self.resolver: PathResolver = (
            path_resolver if path_resolver is not None else PathResolver(root_dir)
        )

    @property
    def root_dir(self) -> Path:
        """Return the resolved root directory managed by this writer."""
        return self.resolver.root_dir

    @staticmethod
    def normalize_installation_frame(
        stations_df: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
        *,
        source_key: Optional[str] = None,
        network: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Normalize a station metadata table into the canonical installation schema.

        Schema:
        - Input: ``(N_raw, C_raw)`` DataFrame or sequence of record dicts.
        - Output: ``(N_unique_stations, 8 + C_extra)`` DataFrame with canonical
          leading columns and deduplicated ``station_id``.

        Parameters
        ----------
        stations_df : Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]
            Raw station metadata records.
        source_key : Optional[str]
            Source key used to populate missing ``source`` and fallback ``network``.
        network : Optional[str]
            Explicit network label (e.g. ``"ghcn_daily"``) overriding ``source_key``
            for missing ``network`` entries.

        Returns
        -------
        pd.DataFrame
            Canonicalized installation DataFrame.
        """
        canonical_source = canonicalize_source_key(source_key) if source_key else None
        default_network = str(network).strip() if network else canonical_source

        df = _coerce_to_dataframe(stations_df)
        if df.empty and len(df.columns) == 0:
            return pd.DataFrame(columns=list(CANONICAL_INSTALLATION_COLUMNS))

        # Promote station identifier index when present as DataFrame index
        idx_name = str(df.index.name) if df.index.name is not None else ""
        station_id_candidates = ("station_id",) + LEGACY_STATION_COLUMN_ALIASES["station_id"]
        if idx_name in station_id_candidates and not any(c in df.columns for c in station_id_candidates):
            df = df.reset_index()

        df = canonicalize_station_columns(df, warn_legacy=False)

        # Map legacy station name aliases ('name', 'NAME') -> 'station_name' without losing data
        for name_alias in ("name", "NAME"):
            if name_alias in df.columns:
                if "station_name" not in df.columns:
                    df = df.rename(columns={name_alias: "station_name"})
                else:
                    missing_mask = df["station_name"].isna()
                    if missing_mask.any():
                        df["station_name"] = df["station_name"].where(~missing_mask, df[name_alias])
                    df = df.drop(columns=[name_alias])

        if "station_id" not in df.columns:
            df["station_id"] = pd.Series([None] * len(df), index=df.index, dtype="object")
        else:
            df["station_id"] = df["station_id"].map(_decode_scalar_text)

        # Drop rows lacking a valid station_id
        df = df[df["station_id"].notna()].copy()
        if df.empty:
            extra_cols = [c for c in df.columns if c not in CANONICAL_INSTALLATION_COLUMNS]
            return pd.DataFrame(columns=list(CANONICAL_INSTALLATION_COLUMNS) + extra_cols)

        # Normalize station_name (preserve None if unknown)
        if "station_name" not in df.columns:
            df["station_name"] = None
        else:
            df["station_name"] = df["station_name"].map(_decode_scalar_text)

        # Numeric spatial fields: preserve missing values as NaN (never 0.0)
        for num_col in ("latitude", "longitude", "elevation"):
            if num_col not in df.columns:
                df[num_col] = np.nan
            else:
                df[num_col] = pd.to_numeric(df[num_col], errors="coerce").astype("float64")

        # Country: NEVER default unknown country to "KE"
        if "country" not in df.columns:
            df["country"] = None
        else:
            df["country"] = df["country"].map(_decode_scalar_text)

        # Network & source metadata
        if "network" not in df.columns:
            df["network"] = default_network
        else:
            df["network"] = df["network"].map(_decode_scalar_text)
            if default_network is not None:
                df["network"] = df["network"].where(df["network"].notna(), default_network)

        if "source" not in df.columns:
            df["source"] = canonical_source
        else:
            df["source"] = df["source"].map(_decode_scalar_text)
            if canonical_source is not None:
                df["source"] = df["source"].where(df["source"].notna(), canonical_source)

        extra_cols = [c for c in df.columns if c not in CANONICAL_INSTALLATION_COLUMNS]
        ordered_cols = list(CANONICAL_INSTALLATION_COLUMNS) + extra_cols
        df = df[ordered_cols].drop_duplicates(subset=["station_id"], keep="last").reset_index(drop=True)
        return df

    @staticmethod
    def normalize_parameters_frame(
        parameters_df: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
        *,
        source_key: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Normalize a meteorological parameter table into the canonical parameters schema.

        Schema:
        - Input: ``(N_raw, C_raw)`` DataFrame or sequence of record dicts.
        - Output: ``(N_unique_params, 8 + C_extra)`` DataFrame with canonical
          leading columns including both ``parameter_id`` (primary key) and
          ``parameter`` (for backward compatibility with legacy readers).

        Parameters
        ----------
        parameters_df : Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]
            Raw parameter metadata records.
        source_key : Optional[str]
            Source key used to populate missing ``source`` entries.

        Returns
        -------
        pd.DataFrame
            Canonicalized parameters DataFrame.
        """
        canonical_source = canonicalize_source_key(source_key) if source_key else None

        df = _coerce_to_dataframe(parameters_df)
        if df.empty and len(df.columns) == 0:
            return pd.DataFrame(columns=list(CANONICAL_PARAMETER_COLUMNS))

        idx_name = str(df.index.name) if df.index.name is not None else ""
        if idx_name in ("parameter_id", "parameter", "name") and not any(
            c in df.columns for c in ("parameter_id", "parameter")
        ):
            df = df.reset_index()

        # Resolve primary key parameter_id from parameter_id / parameter / name
        if "parameter_id" not in df.columns:
            if "parameter" in df.columns:
                df["parameter_id"] = df["parameter"]
            elif "name" in df.columns:
                df["parameter_id"] = df["name"]
            else:
                df["parameter_id"] = None
        elif "parameter" in df.columns:
            missing_id = df["parameter_id"].isna()
            if missing_id.any():
                df["parameter_id"] = df["parameter_id"].where(~missing_id, df["parameter"])

        df["parameter_id"] = df["parameter_id"].map(_decode_scalar_text)
        df = df[df["parameter_id"].notna()].copy()
        if df.empty:
            extra_cols = [c for c in df.columns if c not in CANONICAL_PARAMETER_COLUMNS]
            return pd.DataFrame(columns=list(CANONICAL_PARAMETER_COLUMNS) + extra_cols)

        # Keep 'parameter' synchronized with 'parameter_id' for seamless read compatibility
        if "parameter" not in df.columns:
            df["parameter"] = df["parameter_id"]
        else:
            df["parameter"] = df["parameter"].map(_decode_scalar_text)
            df["parameter"] = df["parameter"].where(df["parameter"].notna(), df["parameter_id"])

        for text_col in ("standard_name", "units", "physical_type", "resampling_method", "description"):
            if text_col not in df.columns:
                df[text_col] = None
            else:
                df[text_col] = df[text_col].map(_decode_scalar_text)

        if "source" not in df.columns:
            df["source"] = canonical_source
        else:
            df["source"] = df["source"].map(_decode_scalar_text)
            if canonical_source is not None:
                df["source"] = df["source"].where(df["source"].notna(), canonical_source)

        extra_cols = [c for c in df.columns if c not in CANONICAL_PARAMETER_COLUMNS]
        ordered_cols = list(CANONICAL_PARAMETER_COLUMNS) + extra_cols
        df = df[ordered_cols].drop_duplicates(subset=["parameter_id"], keep="last").reset_index(drop=True)
        return df

    def write_installation(
        self,
        source_key: str,
        stations_df: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
        *,
        network: Optional[str] = None,
        merge: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Atomically write or upsert ``installation.parquet`` for ``source_key``.

        Parameters
        ----------
        source_key : str
            Source identifier (canonicalized automatically).
        stations_df : Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]
            Station metadata table or record sequence.
        network : Optional[str]
            Optional network name override for missing ``network`` entries.
        merge : bool, default=True
            When ``True`` and the target file exists, merge/upsert incoming
            stations on ``station_id`` without losing prior stations.
        output_dir : Optional[Union[str, Path]]
            Optional custom directory in which to write ``installation.parquet``.
        output_path : Optional[Union[str, Path]]
            Optional explicit full target file path.

        Returns
        -------
        Path
            Path to the written ``installation.parquet`` file.
        """
        canonical = canonicalize_source_key(source_key)
        if output_path is not None:
            target = Path(output_path).expanduser()
        elif output_dir is not None:
            target = Path(output_dir).expanduser() / "installation.parquet"
        else:
            target = self.resolver.obs_installation_path(canonical)

        incoming = self.normalize_installation_frame(
            stations_df,
            source_key=canonical,
            network=network,
        )

        with _CATALOG_WRITE_LOCK:
            final_df = incoming
            if merge and target.is_file() and target.stat().st_size > 0:
                try:
                    existing_raw = pd.read_parquet(target)
                    existing = self.normalize_installation_frame(
                        existing_raw,
                        source_key=canonical,
                        network=network,
                    )
                    final_df = _upsert_by_key(
                        existing,
                        incoming,
                        key_col="station_id",
                        canonical_cols=CANONICAL_INSTALLATION_COLUMNS,
                    )
                    # Enforce clean numeric dtypes after record upsert
                    for num_col in ("latitude", "longitude", "elevation"):
                        final_df[num_col] = pd.to_numeric(
                            final_df[num_col], errors="coerce"
                        ).astype("float64")
                except Exception as exc:
                    logger.warning(
                        "Could not read existing installation catalog at %s (%s); rewriting cleanly.",
                        target,
                        exc,
                    )

            written = _atomic_write_parquet(final_df, target, index=False)

        logger.info(
            "Wrote installation catalog for '%s' to %s (%d stations).",
            canonical,
            written,
            len(final_df),
        )
        return written

    def write_parameters(
        self,
        source_key: str,
        parameters_df: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
        *,
        merge: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Atomically write or upsert ``parameters.parquet`` for ``source_key``.

        Parameters
        ----------
        source_key : str
            Source identifier (canonicalized automatically).
        parameters_df : Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]
            Parameter metadata table or record sequence.
        merge : bool, default=True
            When ``True`` and the target file exists, merge/upsert incoming
            parameters on ``parameter_id`` without losing prior parameters.
        output_dir : Optional[Union[str, Path]]
            Optional custom directory in which to write ``parameters.parquet``.
        output_path : Optional[Union[str, Path]]
            Optional explicit full target file path.

        Returns
        -------
        Path
            Path to the written ``parameters.parquet`` file.
        """
        canonical = canonicalize_source_key(source_key)
        if output_path is not None:
            target = Path(output_path).expanduser()
        elif output_dir is not None:
            target = Path(output_dir).expanduser() / "parameters.parquet"
        else:
            target = self.resolver.obs_parameters_path(canonical)

        incoming = self.normalize_parameters_frame(
            parameters_df,
            source_key=canonical,
        )

        with _CATALOG_WRITE_LOCK:
            final_df = incoming
            if merge and target.is_file() and target.stat().st_size > 0:
                try:
                    existing_raw = pd.read_parquet(target)
                    existing = self.normalize_parameters_frame(
                        existing_raw,
                        source_key=canonical,
                    )
                    final_df = _upsert_by_key(
                        existing,
                        incoming,
                        key_col="parameter_id",
                        canonical_cols=CANONICAL_PARAMETER_COLUMNS,
                    )
                except Exception as exc:
                    logger.warning(
                        "Could not read existing parameters catalog at %s (%s); rewriting cleanly.",
                        target,
                        exc,
                    )

            written = _atomic_write_parquet(final_df, target, index=False)

        logger.info(
            "Wrote parameters catalog for '%s' to %s (%d parameters).",
            canonical,
            written,
            len(final_df),
        )
        return written

    def write_catalogs(
        self,
        source_key: str,
        stations_df: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
        parameters_df: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
        *,
        network: Optional[str] = None,
        merge: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Path]:
        """
        Atomically write both ``installation.parquet`` and ``parameters.parquet``.

        Parameters
        ----------
        source_key : str
            Source identifier (canonicalized automatically).
        stations_df : Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]
            Station metadata table or record sequence.
        parameters_df : Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]
            Parameter metadata table or record sequence.
        network : Optional[str]
            Optional network name override for missing ``network`` entries.
        merge : bool, default=True
            Merge/upsert with any existing catalogs on disk.
        output_dir : Optional[Union[str, Path]]
            Optional custom directory for both catalog files.

        Returns
        -------
        Tuple[Path, Path]
            Tuple of ``(installation_path, parameters_path)``.
        """
        install_path = self.write_installation(
            source_key,
            stations_df,
            network=network,
            merge=merge,
            output_dir=output_dir,
        )
        params_path = self.write_parameters(
            source_key,
            parameters_df,
            merge=merge,
            output_dir=output_dir,
        )
        return install_path, params_path


__all__ = [
    "CANONICAL_INSTALLATION_COLUMNS",
    "CANONICAL_PARAMETER_COLUMNS",
    "LEGACY_STATION_COLUMN_ALIASES",
    "MetadataCatalogWriter",
    "PathResolver",
    "canonicalize_source_key",
    "canonicalize_station_columns",
    "resolve_data_root",
]
