"""
High-level multi-source meteorological extraction pipelines.

Provides unified orchestration entrypoints (``extract_stations``, ``extract_gridded``,
``pull_weather_data``, and deprecated 1-release aliases) backed by ``SourceRegistry``.
"""

from __future__ import annotations

import concurrent.futures
import gc
import inspect
import logging
import sys
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Type, Union

import pandas as pd
import xarray as xr

from .apis.base import (
    AFRICA_BBOX,
    ExtractionEstimate,
    SpatialBoundingBox,
    allocate_worker_budget,
    clamp_max_workers,
    estimate_extraction,
    parse_date_bounds,
    parse_spatial_bbox,
)
from .apis.registry import SourceRegistry, normalize_source_name
from .apis.resilience import (
    append_to_zarr,
    atomic_write_zarr,
    compute_missing_zarr_windows,
    inspect_zarr_coverage,
)
from .apis.storage import resolve_data_root

logger = logging.getLogger(__name__)

__all__ = [
    "extract_stations",
    "extract_gridded",
    "pull_station_data",
    "pull_gridded_data",
    "pull_weather_data",
    "SOURCE_SUPPORTED_VARIABLES",
    "ERA5_SUPPORTED_VARIABLES",
]


def _normalize_source_name(source: str) -> str:
    """
    Map observation or gridded source aliases to standard canonical keys via ``SourceRegistry``.

    Args:
        source: User-supplied or catalog source identifier.

    Returns:
        Canonical source identifier string (e.g. 'tahmo', 'ghcn', 'cds_insitu', 'era5').
    """
    if not source or not str(source).strip():
        return ""
    try:
        return normalize_source_name(str(source))
    except ValueError:
        return str(source).lower().strip()


def _build_source_supported_variables() -> Dict[str, Set[str]]:
    """Build unified per-source variable capability lookup backed by ``SourceRegistry``."""
    table: Dict[str, Set[str]] = {
        "chirps": {"precip", "precipitation", "precipitation_amount", "total_precipitation"},
        "tamsat": {"rfe", "precipitation", "precipitation_amount", "soil_moisture"},
    }
    for src_name in SourceRegistry.list_sources():
        spec = SourceRegistry.get(src_name)
        var_set: Set[str] = set()
        for key, var_spec in spec.variables.items():
            var_set.add(key.lower())
            var_set.add(var_spec.canonical_name.lower())
            for alias in var_spec.aliases:
                var_set.add(alias.lower())
        table[src_name] = var_set
        for alias in spec.aliases:
            table[alias.lower()] = var_set
    if "cams" in table:
        table["copernicus_cams"] = table["cams"]
    if "merra2" in table:
        table["nasa_merra2"] = table["merra2"]
    if "open_meteo" in table:
        table["openmeteo"] = table["open_meteo"]
    if "nasa_power" in table:
        table["power"] = table["nasa_power"]
    return table


SOURCE_SUPPORTED_VARIABLES: Dict[str, Set[str]] = _build_source_supported_variables()
ERA5_SUPPORTED_VARIABLES: Set[str] = SOURCE_SUPPORTED_VARIABLES.get("era5", set())


def _resolve_live_extractor_class(source: str) -> Type[Any]:
    """
    Resolve an extractor class via ``SourceRegistry`` while honoring live module-level
    mock patches in test suites.
    """
    cls = SourceRegistry.resolve_extractor_class(source)
    if isinstance(cls, type):
        mod = sys.modules.get(cls.__module__)
        if mod is not None:
            live = getattr(mod, cls.__name__, None)
            if live is not None and live is not cls:
                return live
    return cls


def _validate_source_parameters(
    source: str,
    variables: Optional[Union[str, Sequence[str]]],
    stacklevel: int = 2,
) -> None:
    """
    Validate that requested variables are physically provided by the specified source
    using ``SourceRegistry`` (falling back to ``SOURCE_SUPPORTED_VARIABLES`` for
    unregistered static names such as ``chirps`` / ``tamsat``).

    Mathematical docstring:
        Checks requested parameter subset V against source capabilities set S_source.
        For every v in V not in S_source, emits a UserWarning.

    Args:
        source: Name of the gridded or satellite data product.
        variables: Sequence of variable names or single variable string.
        stacklevel: Stack level for warning attribution.
    """
    if variables is None:
        return
    var_list = [variables] if isinstance(variables, str) else list(variables)
    src_key = str(source).lower().strip()
    norm_key = _normalize_source_name(src_key)

    supported: Optional[Set[str]] = None
    if SourceRegistry.has(norm_key):
        spec = SourceRegistry.get(norm_key)
        if spec.variables:
            supported = set()
            for key, var_spec in spec.variables.items():
                supported.add(key.lower())
                supported.add(var_spec.canonical_name.lower())
                for alias in var_spec.aliases:
                    supported.add(alias.lower())
    if supported is None:
        supported = SOURCE_SUPPORTED_VARIABLES.get(src_key) or SOURCE_SUPPORTED_VARIABLES.get(norm_key)

    if supported is not None:
        for v in var_list:
            v_str = v[1] if isinstance(v, tuple) and len(v) == 2 else str(v).strip()
            if v_str.lower() not in supported and v_str not in supported:
                warnings.warn(
                    f"Variable '{v}' is not provided by source '{source}'. Available variables: {sorted(list(supported))}.",
                    UserWarning,
                    stacklevel=stacklevel,
                )


def _filter_supported_kwargs(
    callable_obj: Callable[..., Any],
    candidate_kwargs: Dict[str, Any],
    *,
    exclude: Optional[Set[str]] = None,
    include_var_keyword: bool = False,
) -> Dict[str, Any]:
    """Filter keyword arguments to those accepted by callable_obj's signature."""
    excluded = exclude or set()
    filtered = {k: v for k, v in candidate_kwargs.items() if k not in excluded}
    if hasattr(callable_obj, "assert_called"):
        return filtered
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return {}
    if include_var_keyword:
        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return filtered
    return {k: v for k, v in filtered.items() if k in sig.parameters}


def _clip_dataframe_to_date_bounds(
    df: pd.DataFrame,
    start_date: Union[str, datetime, date, pd.Timestamp],
    end_date: Union[str, datetime, date, pd.Timestamp],
) -> pd.DataFrame:
    """
    Clip a returned station observation DataFrame strictly to inclusive
    ``[s_dt, e_dt_inclusive]`` tz-naive UTC bounds.
    """
    if df is None or df.empty:
        return df
    s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
    if "time" in df.columns:
        t_vals = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_convert("UTC").dt.tz_localize(None)
        mask = (t_vals >= s_dt) & (t_vals <= e_dt)
        return df.loc[mask].copy()
    if isinstance(df.index, pd.DatetimeIndex):
        idx_naive = df.index.tz_convert("UTC").tz_localize(None) if df.index.tz is not None else df.index
        mask = (idx_naive >= s_dt) & (idx_naive <= e_dt)
        return df.loc[mask].copy()
    return df


def extract_stations(
    source: str = "tahmo",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_parquet: bool = True,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    show_progress: bool = True,
    resume: bool = True,
    overwrite: bool = False,
    keep_cache: bool = False,
    dry_run: bool = False,
    **kwargs: Any,
) -> Union[pd.DataFrame, Dict[str, Path], ExtractionEstimate]:
    """
    Extract in-situ ground station observations across Africa via ``SourceRegistry``.

    Key guarantees:
    - Does not expand explicit ``stations`` requests to ``AFRICA_BBOX`` when ``bbox is None``.
    - Clips returned DataFrames strictly to ``[start_date, end_date]``.
    - Supports built-in (``tahmo``, ``ghcn``, ``cds_insitu``) and third-party registered
      station extractors without modifying core dispatchers.
    """
    explicit_stations = kwargs.get("stations") or kwargs.get("station_ids")
    s_box: Optional[SpatialBoundingBox]
    if bbox is not None:
        s_box = parse_spatial_bbox(bbox)
    elif explicit_stations:
        # Preserve None when explicit station IDs are supplied
        s_box = None
    else:
        s_box = AFRICA_BBOX

    raw_src = str(source).lower().strip()
    norm_src = _normalize_source_name(raw_src)
    if not SourceRegistry.has(norm_src) or SourceRegistry.get(norm_src).modality != "station":
        station_sources = SourceRegistry.list_sources(modality="station")
        raise ValueError(
            f"Unsupported station data source: '{source}'. "
            f"Supported station sources are: {station_sources}."
        )

    spec = SourceRegistry.get(norm_src)

    if dry_run:
        return estimate_extraction(
            source=raw_src,
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            stations=explicit_stations,
        )

    out_dir = Path(output_dir) if output_dir is not None else (resolve_data_root() / "obs" / norm_src)
    out_dir.mkdir(parents=True, exist_ok=True)
    resilience_kwargs: Dict[str, Any] = {
        "show_progress": show_progress,
        "resume": resume,
        "overwrite": overwrite,
        "keep_cache": keep_cache,
    }

    extractor_cls = _resolve_live_extractor_class(norm_src)

    if norm_src == "tahmo":
        max_workers = clamp_max_workers(kwargs.pop("max_workers", None), default=4, source="tahmo")
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir", "api_key", "api_secret", "max_workers"},
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            api_key=api_key,
            api_secret=api_secret,
            max_workers=max_workers,
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables", "save_parquet", "max_workers"},
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            save_parquet=save_parquet,
            max_workers=max_workers,
            **extract_resilience,
            **extract_kwargs,
        )
        if save_parquet:
            return {str(k): Path(v) for k, v in res.items()}
        if isinstance(res, pd.DataFrame):
            return _clip_dataframe_to_date_bounds(res, start_date, end_date)
        if not res:
            return pd.DataFrame()
        dfs = []
        for code, df_st in res.items():
            if isinstance(df_st, pd.DataFrame) and not df_st.empty:
                df_copy = df_st.copy()
                if "station_id" not in df_copy.columns:
                    df_copy["station_id"] = code
                dfs.append(df_copy)
        combined = pd.concat(dfs, axis=0) if dfs else pd.DataFrame()
        return _clip_dataframe_to_date_bounds(combined, start_date, end_date)

    if norm_src == "ghcn":
        res_type = "hourly" if "hour" in raw_src else kwargs.pop("resolution", "daily")
        max_workers = clamp_max_workers(kwargs.pop("max_workers", None), default=4, source="ghcnd")
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_workers = _filter_supported_kwargs(extractor_cls.__init__, {"max_workers": max_workers})
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir", "resolution", "max_workers"},
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            resolution=res_type,
            **init_workers,
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables", "save_parquet"},
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            save_parquet=save_parquet,
            **extract_resilience,
            **extract_kwargs,
        )
        if save_parquet:
            if isinstance(res, (str, Path)):
                return {f"ghcn_{res_type}": Path(res)}
            if isinstance(res, dict):
                return {str(k): Path(v) for k, v in res.items()}
            return {"ghcn": Path(res)}
        out_df = res if isinstance(res, pd.DataFrame) else pd.read_parquet(res)
        return _clip_dataframe_to_date_bounds(out_df, start_date, end_date)

    if norm_src == "cds_insitu":
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir"},
        )
        extractor = extractor_cls(output_dir=out_dir, **init_resilience, **init_kwargs)
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables", "save_parquet"},
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box if s_box is not None else AFRICA_BBOX,
            variables=variables,
            save_parquet=save_parquet,
            **extract_resilience,
            **extract_kwargs,
        )
        if save_parquet:
            if isinstance(res, dict):
                return {str(k): Path(v) for k, v in res.items()}
            if isinstance(res, (str, Path)):
                return {f"cds_insitu_{Path(res).stem}": Path(res)}
            return {f"cds_insitu_{Path(p).stem}": Path(p) for p in res}
        if isinstance(res, pd.DataFrame):
            return _clip_dataframe_to_date_bounds(res, start_date, end_date)
        dfs = []
        for p in res:
            pp = Path(p)
            if pp.exists() and pp.suffix.lower() == ".parquet":
                dfs.append(pd.read_parquet(pp))
        combined = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        return _clip_dataframe_to_date_bounds(combined, start_date, end_date)

    # Generic plugin station extractor dispatch
    init_candidates = dict(kwargs)
    init_candidates["output_dir"] = out_dir
    if api_key is not None:
        init_candidates["api_key"] = api_key
    if api_secret is not None:
        init_candidates["api_secret"] = api_secret
    init_candidates.update(resilience_kwargs)
    init_kwargs = _filter_supported_kwargs(extractor_cls.__init__, init_candidates, include_var_keyword=True)
    extractor = extractor_cls(**init_kwargs)

    extract_candidates = dict(kwargs)
    extract_candidates.update({
        "start_date": start_date,
        "end_date": end_date,
        "bbox": s_box,
        "variables": variables,
        "save_parquet": save_parquet,
    })
    extract_candidates.update(resilience_kwargs)
    extract_kwargs = _filter_supported_kwargs(extractor.extract, extract_candidates, include_var_keyword=True)
    res = extractor.extract(**extract_kwargs)
    if save_parquet:
        if isinstance(res, dict):
            return {str(k): Path(v) for k, v in res.items()}
        if isinstance(res, (list, tuple)):
            return {f"{spec.name}_{Path(p).stem}": Path(p) for p in res}
        if isinstance(res, (str, Path)):
            return {spec.name: Path(res)}
        return res
    if isinstance(res, pd.DataFrame):
        return _clip_dataframe_to_date_bounds(res, start_date, end_date)
    if isinstance(res, (str, Path)) and Path(res).exists():
        return _clip_dataframe_to_date_bounds(pd.read_parquet(res), start_date, end_date)
    return res


def pull_station_data(
    source: str = "tahmo",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_parquet: bool = True,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    **kwargs: Any,
) -> Union[pd.DataFrame, Dict[str, Path], ExtractionEstimate]:
    """
    Deprecated 1-release shim. Use ``extract_stations(...)`` instead.
    Slated for removal in release ``0.4.0``.
    """
    warnings.warn(
        "pull_station_data() is deprecated and will be removed in 0.4.0; "
        "use extract_stations() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return extract_stations(
        source=source,
        start_date=start_date,
        end_date=end_date,
        bbox=bbox,
        variables=variables,
        output_dir=output_dir,
        save_parquet=save_parquet,
        api_key=api_key,
        api_secret=api_secret,
        **kwargs,
    )


def extract_gridded(
    source: str = "era5",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_zarr: bool = True,
    use_legacy: Optional[bool] = None,
    use_cds_arco: Optional[bool] = None,
    use_google_arco: Optional[bool] = None,
    data_format: str = "netcdf4",
    use_arco: Optional[bool] = None,
    force_cds: Optional[bool] = None,
    chunk_days: int = 5,
    chunking: Optional[str] = None,
    stream: Optional[str] = None,
    cds_key: Optional[str] = None,
    cds_url: Optional[str] = None,
    cds_arco_url: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    show_progress: bool = True,
    resume: bool = True,
    overwrite: bool = False,
    keep_cache: bool = False,
    dry_run: bool = False,
    concurrent_years: int = 1,
    stage: Literal["all", "download", "compile"] = "all",
    checkpoint_days: Optional[int] = 30,
    **kwargs: Any,
) -> Union[xr.Dataset, Path, List[Path], ExtractionEstimate]:
    """
    Extract gridded atmospheric reanalysis, satellite, and numerical model fields via
    ``SourceRegistry``.

    Args:
        concurrent_years: Number of calendar years to extract concurrently for
            multi-year IMERG requests (default ``1``; capped internally by
            ``DEFAULT_MAX_CONCURRENT_YEARS``).
        stage: Execution stage for IMERG extraction: ``'all'`` (download and compile),
            ``'download'`` (download HDF5 granules only), or ``'compile'`` (compile
            existing HDF5 granules to Zarr). Ignored for non-IMERG sources.
        checkpoint_days: Chunk-aligned checkpoint window size in whole days for
            ERA5 Google ARCO and CDS ARCO Zarr writes (default ``30``; ``None``
            disables checkpointing). Ignored for non-ERA5 sources.

    Returns:
        ``xr.Dataset`` if ``save_zarr=False``, ``Path`` (or ``List[Path]`` for multi-year
        stores) if ``save_zarr=True``, or ``ExtractionEstimate`` if ``dry_run=True``.
    """
    if stage not in ("all", "download", "compile"):
        raise ValueError(f"stage must be one of 'all', 'download', or 'compile', received: {stage!r}")

    s_box: SpatialBoundingBox = AFRICA_BBOX
    if bbox is not None:
        parsed = parse_spatial_bbox(bbox)
        if parsed is not None:
            s_box = parsed

    raw_src = str(source).lower().strip()
    norm_src = _normalize_source_name(raw_src)
    _validate_source_parameters(source=source, variables=variables, stacklevel=2)

    if not SourceRegistry.has(norm_src) or SourceRegistry.get(norm_src).modality not in ("gridded", "point"):
        gridded_sources = SourceRegistry.list_sources(modality="gridded") + SourceRegistry.list_sources(modality="point")
        raise ValueError(
            f"Unsupported gridded source: '{source}'. "
            f"Supported gridded/point sources include: {gridded_sources}."
        )

    spec = SourceRegistry.get(norm_src)

    # Resolve prefer_arco without silently discarding kwargs['prefer_arco']
    prefer_arco = use_arco if use_arco is not None else kwargs.pop("prefer_arco", None)

    if dry_run:
        effective_dry_arco = (
            prefer_arco
            if prefer_arco is not None
            else (use_cds_arco if use_cds_arco is not None else use_google_arco)
        )
        return estimate_extraction(
            source=raw_src,
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            levels=levels,
            chunk_days=chunk_days,
            use_arco=effective_dry_arco,
        )

    out_dir = Path(output_dir) if output_dir is not None else (resolve_data_root() / "gridded" / norm_src)
    out_dir.mkdir(parents=True, exist_ok=True)
    resilience_kwargs: Dict[str, Any] = {
        "show_progress": show_progress,
        "resume": resume,
        "overwrite": overwrite,
        "keep_cache": keep_cache,
    }

    extractor_cls = _resolve_live_extractor_class(norm_src)

    if norm_src == "era5":
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={
                "output_dir",
                "use_legacy",
                "use_cds_arco",
                "use_google_arco",
                "data_format",
                "prefer_arco",
                "force_cds",
                "cds_key",
                "cds_url",
                "cds_arco_url",
                "chunking",
                "stream",
            },
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            use_legacy=use_legacy,
            use_cds_arco=use_cds_arco,
            use_google_arco=use_google_arco,
            data_format=data_format,
            prefer_arco=prefer_arco,
            force_cds=force_cds,
            cds_key=cds_key,
            cds_url=cds_url,
            cds_arco_url=cds_arco_url,
            chunking=kwargs.get("chunking", chunking),
            stream=kwargs.get("stream", stream),
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_checkpoint = _filter_supported_kwargs(
            extractor.extract,
            {"checkpoint_days": checkpoint_days},
            include_var_keyword=True,
        )
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={
                "start_date",
                "end_date",
                "bbox",
                "variables",
                "levels",
                "save_zarr",
                "use_legacy",
                "use_cds_arco",
                "use_google_arco",
                "data_format",
                "force_cds",
                "prefer_arco",
                "chunk_days",
                "chunking",
                "stream",
                "cds_key",
                "cds_url",
                "cds_arco_url",
                "checkpoint_days",
                "stage",
            },
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            levels=levels,
            save_zarr=save_zarr,
            use_legacy=use_legacy,
            use_cds_arco=use_cds_arco,
            use_google_arco=use_google_arco,
            data_format=data_format,
            force_cds=force_cds,
            prefer_arco=prefer_arco,
            chunk_days=chunk_days,
            chunking=kwargs.get("chunking", chunking),
            stream=kwargs.get("stream", stream),
            cds_key=cds_key,
            cds_url=cds_url,
            cds_arco_url=cds_arco_url,
            **extract_checkpoint,
            **extract_resilience,
            **extract_kwargs,
        )
        if isinstance(res, list):
            return [Path(p) for p in res]
        return Path(res) if isinstance(res, (str, Path)) else res

    if norm_src == "imerg":
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir", "username", "password"},
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            username=username,
            password=password,
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_stage = _filter_supported_kwargs(
            extractor.extract,
            {"stage": stage},
            include_var_keyword=True,
        )
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={
                "start_date",
                "end_date",
                "bbox",
                "variables",
                "convert_to_zarr",
                "username",
                "password",
                "concurrent_years",
                "stage",
                "checkpoint_days",
            },
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            convert_to_zarr=save_zarr,
            username=username,
            password=password,
            concurrent_years=concurrent_years,
            **extract_stage,
            **extract_resilience,
            **extract_kwargs,
        )
        if hasattr(res, "ok") and res.ok is False:
            failed_detail = (
                getattr(res, "failed_months", None)
                or getattr(res, "failed_granules", None)
                or getattr(res, "zarr_errors", None)
                or getattr(res, "failed_downloads", None)
                or "unknown error"
            )
            raise RuntimeError(f"IMERG extraction failed (res.ok=False): {failed_detail}")
        if save_zarr:
            stores = list(getattr(res, "zarr_stores", None) or [])
            if len(stores) > 1:
                return [Path(p) for p in stores]
            if len(stores) == 1:
                return Path(stores[0])
            if stage == "download":
                return Path(getattr(res, "raw_dir", None) or getattr(res, "zarr_dir", None) or out_dir)
            return Path(res.zarr_dir or out_dir)
        return res.open(variables=variables)

    # Generic registered gridded or point extractor dispatch via SourceRegistry
    init_candidates: Dict[str, Any] = dict(kwargs)
    init_candidates["output_dir"] = out_dir
    if "cache_dir" not in init_candidates:
        init_candidates["cache_dir"] = out_dir / "cache"
    init_candidates.update(resilience_kwargs)
    init_kwargs = _filter_supported_kwargs(extractor_cls.__init__, init_candidates, include_var_keyword=True)
    extractor = extractor_cls(**init_kwargs)

    # Third-party gridded extractor returning xr.Dataset or Path directly
    if spec.modality == "gridded":
        extract_candidates: Dict[str, Any] = dict(kwargs)
        extract_candidates.update({
            "start_date": start_date,
            "end_date": end_date,
            "bbox": s_box,
            "variables": variables,
            "levels": levels,
            "save_zarr": save_zarr,
        })
        extract_candidates.update(resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(extractor.extract, extract_candidates, include_var_keyword=True)
        res = extractor.extract(**extract_kwargs)
        if isinstance(res, list):
            return [Path(p) for p in res]
        return Path(res) if isinstance(res, (str, Path)) else res

    # Point-query auxiliary reanalysis/satellite extractor -> xr.Dataset or yearly Zarr stores
    extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
    extract_kwargs = _filter_supported_kwargs(
        extractor.extract,
        kwargs,
        exclude={"start_date", "end_date", "bbox", "variables", "save_parquet"},
        include_var_keyword=True,
    )

    def _fetch_ds(s_arg: Any, e_arg: Any) -> xr.Dataset:
        call_kw: Dict[str, Any] = {
            "start_date": s_arg,
            "end_date": e_arg,
            "bbox": s_box,
            "variables": variables,
            "save_parquet": False,
        }
        call_kw.update(extract_resilience)
        call_kw.update(extract_kwargs)
        filtered_call = _filter_supported_kwargs(extractor.extract, call_kw, include_var_keyword=True)
        df_or_path = extractor.extract(**filtered_call)
        if isinstance(df_or_path, xr.Dataset):
            return df_or_path
        df_out = df_or_path if isinstance(df_or_path, pd.DataFrame) else pd.read_parquet(df_or_path)
        if isinstance(df_out.columns, pd.MultiIndex):
            df_out = df_out.copy()
            df_out.columns = ["_".join(str(x) for x in c) for c in df_out.columns]
        return df_out.to_xarray()

    if not save_zarr:
        return _fetch_ds(start_date, end_date)

    # Normalize caller timestamps to tz-naive UTC before comparing against Zarr coverage
    s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
    created_zarrs: List[Path] = []
    for yr in range(s_ts.year, e_ts.year + 1):
        y_start = max(s_ts, pd.Timestamp(f"{yr}-01-01 00:00:00"))
        y_end = min(e_ts, pd.Timestamp(f"{yr}-12-31 23:59:59.999999"))
        zarr_path = out_dir / f"{yr}.zarr"
        windows_to_fetch: List[Tuple[pd.Timestamp, pd.Timestamp]] = [(y_start, y_end)]
        append_existing = False

        if resume and not overwrite:
            cov = inspect_zarr_coverage(zarr_path)
            if cov is not None:
                ex_vars = set(cov.variables)
                vars_ok = variables is None or all(
                    str(v) in ex_vars or any(ev.endswith(f"_{v}") for ev in ex_vars)
                    for v in variables
                )
                if vars_ok:
                    deltas, needs_rebuild = compute_missing_zarr_windows(y_start, y_end, cov)
                    if not needs_rebuild and not deltas:
                        created_zarrs.append(zarr_path)
                        continue
                    if not needs_rebuild and deltas:
                        windows_to_fetch = list(deltas)
                        append_existing = True

        for w_start, w_end in windows_to_fetch:
            ds_yr = _fetch_ds(w_start, w_end)
            if append_existing and zarr_path.exists():
                append_to_zarr(ds_yr, zarr_path, append_dim="time")
            else:
                atomic_write_zarr(ds_yr, zarr_path, zarr_format=3, consolidated=False)
                append_existing = True
        created_zarrs.append(zarr_path)

    if len(created_zarrs) > 1:
        return created_zarrs
    return created_zarrs[0] if created_zarrs else out_dir / f"{s_ts.year}.zarr"


def pull_gridded_data(
    source: str = "era5",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_zarr: bool = True,
    use_legacy: Optional[bool] = None,
    use_cds_arco: Optional[bool] = None,
    use_google_arco: Optional[bool] = None,
    data_format: str = "netcdf4",
    use_arco: Optional[bool] = None,
    force_cds: Optional[bool] = None,
    chunk_days: int = 5,
    chunking: Optional[str] = None,
    stream: Optional[str] = None,
    cds_key: Optional[str] = None,
    cds_url: Optional[str] = None,
    cds_arco_url: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    **kwargs: Any,
) -> Union[xr.Dataset, Path, List[Path], ExtractionEstimate]:
    """
    Deprecated 1-release shim. Use ``extract_gridded(...)`` instead.
    Slated for removal in release ``0.4.0``.
    """
    warnings.warn(
        "pull_gridded_data() is deprecated and will be removed in 0.4.0; "
        "use extract_gridded() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return extract_gridded(
        source=source,
        start_date=start_date,
        end_date=end_date,
        bbox=bbox,
        variables=variables,
        levels=levels,
        output_dir=output_dir,
        save_zarr=save_zarr,
        use_legacy=use_legacy,
        use_cds_arco=use_cds_arco,
        use_google_arco=use_google_arco,
        data_format=data_format,
        use_arco=use_arco,
        force_cds=force_cds,
        chunk_days=chunk_days,
        chunking=chunking,
        stream=stream,
        cds_key=cds_key,
        cds_url=cds_url,
        cds_arco_url=cds_arco_url,
        username=username,
        password=password,
        **kwargs,
    )


def pull_weather_data(
    start_date: Union[str, datetime, pd.Timestamp],
    end_date: Union[str, datetime, pd.Timestamp],
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    station_source: Optional[Union[str, Sequence[str]]] = None,
    gridded_source: Optional[Union[str, Sequence[str]]] = None,
    station_variables: Optional[Sequence[str]] = None,
    gridded_variables: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    concurrent_sources: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Unified master entrypoint to pull multi-source meteorological observations and
    gridded atmospheric fields across Africa in a single function call.

    Delegates directly to canonical ``extract_stations`` and ``extract_gridded``.
    """
    from masharikiweather.dataset import MasharikiWeatherDataset

    root_p = resolve_data_root(output_dir)
    obs_root = root_p / "obs"
    gridded_root = root_p / "gridded"
    target_bbox = parse_spatial_bbox(bbox) if bbox is not None else AFRICA_BBOX

    save_parquet_val = kwargs.pop("save_parquet", True)
    save_zarr_val = kwargs.pop("save_zarr", True)

    st_sources: List[str] = (
        ([station_source] if isinstance(station_source, str) else list(station_source))
        if station_source is not None
        else []
    )
    gr_sources: List[str] = (
        ([gridded_source] if isinstance(gridded_source, str) else list(gridded_source))
        if gridded_source is not None
        else []
    )
    total_sources = len(st_sources) + len(gr_sources)
    if total_sources == 0:
        raise ValueError("At least one of 'station_source' or 'gridded_source' must be specified.")

    station_results: Dict[str, Any] = {}
    gridded_results: Dict[str, Any] = {}

    if concurrent_sources and total_sources > 1:
        outer_workers, per_source_workers = allocate_worker_budget(
            total_sources,
            kwargs.get("max_workers"),
        )
        task_kwargs = dict(kwargs)
        req_mw = task_kwargs.get("max_workers")
        if req_mw is not None:
            task_kwargs["max_workers"] = min(max(1, int(req_mw)), per_source_workers)
        else:
            task_kwargs["max_workers"] = per_source_workers

        def _run_station(st_src: str) -> Any:
            st_out = obs_root / _normalize_source_name(st_src)
            return extract_stations(
                source=st_src,
                start_date=start_date,
                end_date=end_date,
                bbox=target_bbox,
                variables=station_variables,
                output_dir=st_out,
                save_parquet=save_parquet_val,
                **task_kwargs,
            )

        def _run_gridded(gr_src: str) -> Any:
            gr_out = gridded_root / _normalize_source_name(gr_src)
            return extract_gridded(
                source=gr_src,
                start_date=start_date,
                end_date=end_date,
                bbox=target_bbox,
                variables=gridded_variables,
                output_dir=gr_out,
                save_zarr=save_zarr_val,
                **task_kwargs,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as executor:
            future_map: Dict[concurrent.futures.Future[Any], Tuple[str, str]] = {}
            for st_src in st_sources:
                fut = executor.submit(_run_station, st_src)
                future_map[fut] = ("station", st_src)
            for gr_src in gr_sources:
                fut = executor.submit(_run_gridded, gr_src)
                future_map[fut] = ("gridded", gr_src)

            for fut in concurrent.futures.as_completed(future_map):
                kind, src_name = future_map[fut]
                try:
                    res_val = fut.result()
                except Exception as e:
                    logger.error("Failed pulling %s data from %s: %s", kind, src_name, e)
                    res_val = None
                if kind == "station":
                    station_results[src_name] = res_val
                else:
                    gridded_results[src_name] = res_val
    else:
        for st_src in st_sources:
            st_out = obs_root / _normalize_source_name(st_src)
            try:
                st_data = extract_stations(
                    source=st_src,
                    start_date=start_date,
                    end_date=end_date,
                    bbox=target_bbox,
                    variables=station_variables,
                    output_dir=st_out,
                    save_parquet=save_parquet_val,
                    **kwargs,
                )
                station_results[st_src] = st_data
            except Exception as e:
                logger.error("Failed pulling station data from %s: %s", st_src, e)
                station_results[st_src] = None
            finally:
                gc.collect()

        for gr_src in gr_sources:
            gr_out = gridded_root / _normalize_source_name(gr_src)
            try:
                gr_data = extract_gridded(
                    source=gr_src,
                    start_date=start_date,
                    end_date=end_date,
                    bbox=target_bbox,
                    variables=gridded_variables,
                    output_dir=gr_out,
                    save_zarr=save_zarr_val,
                    **kwargs,
                )
                gridded_results[gr_src] = gr_data
            except Exception as e:
                logger.error("Failed pulling gridded data from %s: %s", gr_src, e)
                gridded_results[gr_src] = None
            finally:
                gc.collect()

    # Instantiate MasharikiWeatherDataset locally
    ds_inst: Optional[MasharikiWeatherDataset] = None
    try:
        active_sources = [s for s, res in station_results.items() if res is not None]
        if not active_sources and station_source:
            active_sources = [station_source] if isinstance(station_source, str) else list(station_source)
        tahmo_ds_arg = kwargs.get("tahmo_dataset")
        if tahmo_ds_arg is None and str(kwargs.get("dataset", "")).strip().lower() in ("controlled", "raw"):
            tahmo_ds_arg = str(kwargs["dataset"]).strip().lower()
        ds_kwargs: Dict[str, Any] = {}
        if tahmo_ds_arg is not None:
            ds_kwargs["tahmo_dataset"] = tahmo_ds_arg
        ds_inst = MasharikiWeatherDataset(
            root_dir=str(root_p),
            source_obs=active_sources or ["tahmo"],
            use_hf=False,
            **ds_kwargs,
        )
    except Exception as e:
        logger.debug("Automatic MasharikiWeatherDataset initialization skipped: %s", e)

    stations_out = (
        station_results
        if (isinstance(station_source, (list, tuple)) or not station_source)
        else station_results.get(station_source, station_results)
    )
    gridded_out = (
        gridded_results
        if (isinstance(gridded_source, (list, tuple)) or not gridded_source)
        else gridded_results.get(gridded_source, gridded_results)
    )

    return {
        "stations": stations_out,
        "gridded": gridded_out,
        "dataset": ds_inst,
    }
