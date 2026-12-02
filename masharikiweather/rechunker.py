"""
Zarr Rechunking Utilities for MasharikiWeather.

Provides chunk-aligned Zarr v3 serialization and atomic rechunking from
local Zarr stores into time-chunked stores with bounded spatial chunk sizes.
"""

from __future__ import annotations

from contextlib import nullcontext
import logging
from pathlib import Path
import shutil
from typing import Dict, Hashable, Tuple, Union

import xarray as xr

from .extract.apis.resilience import atomic_write_zarr

try:
    from dask.diagnostics import ProgressBar

    HAS_DASK_PROGRESS_BAR = True
except ImportError:
    ProgressBar = None  # type: ignore[assignment]
    HAS_DASK_PROGRESS_BAR = False

logger = logging.getLogger("MasharikiWeather.Rechunker")

DEFAULT_TIME_CHUNKS: int = 24
DEFAULT_SPATIAL_CHUNKS: int = 256


def _normalize_zarr_path(path_value: Union[str, Path], label: str) -> Path:
    """Normalize a Zarr store path, stripping trailing slashes and rejecting empty paths."""
    if isinstance(path_value, str):
        stripped = path_value.strip()
        if not stripped:
            raise ValueError(f"{label} must be a non-empty path.")
        normalized = Path(stripped)
    elif isinstance(path_value, Path):
        normalized = path_value
    else:
        raise TypeError(f"{label} must be str or Path, got {type(path_value).__name__}")

    if not normalized.name:
        raise ValueError(f"{label} must point to a Zarr store directory, got {path_value!r}")
    return normalized


def get_zarr_encoding(
    ds: xr.Dataset,
    time_chunks: int = DEFAULT_TIME_CHUNKS,
    spatial_chunks: int = DEFAULT_SPATIAL_CHUNKS,
) -> Dict[Hashable, Dict[str, Tuple[int, ...]]]:
    """
    Build per-variable Zarr chunk encoding aligned to temporal and spatial bounds.

    Each data variable of shape ``(D_0, ..., D_{k-1})`` is mapped to a Zarr
    chunk tuple ``(c_0, ..., c_{k-1})`` where ``c_i = time_chunks`` along
    ``"time"`` and ``c_i = min(D_i, spatial_chunks)`` along every non-time
    dimension (bounded by ``spatial_chunks <= 256`` by default).

    Parameters
    ----------
    ds : xr.Dataset
        Dataset whose ``data_vars`` dimensions and shapes define chunk tuples.
    time_chunks : int, default=24
        Target chunk size along the ``"time"`` dimension.
    spatial_chunks : int, default=256
        Maximum chunk size along each non-time (spatial or vertical) axis.

    Returns
    -------
    Dict[Hashable, Dict[str, Tuple[int, ...]]]
        Per-variable Zarr encoding dictionary ``{var: {"chunks": tuple}}``.
    """
    if time_chunks <= 0:
        raise ValueError(f"time_chunks must be positive, got {time_chunks}")
    if spatial_chunks <= 0:
        raise ValueError(f"spatial_chunks must be positive, got {spatial_chunks}")

    encoding: Dict[Hashable, Dict[str, Tuple[int, ...]]] = {}
    for var in ds.data_vars:
        var_dims = ds[var].dims
        var_shape = ds[var].shape
        var_chunks = tuple(
            time_chunks
            if dim == "time"
            else (min(int(size), spatial_chunks) if size > 0 else 1)
            for dim, size in zip(var_dims, var_shape)
        )
        encoding[var] = {"chunks": var_chunks}
    return encoding


def rechunk_dataset(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    time_chunks: int = DEFAULT_TIME_CHUNKS,
    swap: bool = False,
    spatial_chunks: int = DEFAULT_SPATIAL_CHUNKS,
) -> bool:
    """
    Physically rechunk a local Zarr store into time-aligned Zarr v3 chunks.

    Transforms an input dataset of arbitrary dimension sizes ``(D_0, ..., D_{k-1})``
    into chunked blocks with ``time`` chunked at ``time_chunks`` and every
    non-time axis capped at ``min(D_i, spatial_chunks)`` (default ``<= 256``).
    The source Zarr store is opened lazily with ``chunks={}`` inside a context
    manager so all file handles close before any ``swap`` deletion, and output
    is staged into a sibling UUID ``.tmp.zarr`` directory inside
    ``Path(output_path).parent`` before atomic ``os.replace``.

    Parameters
    ----------
    input_path : Union[str, Path]
        Path to the existing input Zarr store.
    output_path : Union[str, Path]
        Destination path for the rechunked Zarr v3 store.
    time_chunks : int, default=24
        Number of time steps per chunk along ``"time"``.
    swap : bool, default=False
        If ``True``, delete ``input_path`` after the atomic write succeeds and
        the source Zarr context manager has exited (skipped when ``input_path``
        and ``output_path`` resolve to the same store).
    spatial_chunks : int, default=256
        Maximum chunk size per non-time axis.

    Returns
    -------
    bool
        ``True`` when rechunking and atomic persistence complete.

    Raises
    ------
    FileNotFoundError
        If ``input_path`` does not exist.
    ValueError
        If ``time_chunks <= 0``, ``spatial_chunks <= 0``, or paths are invalid.
    """
    if time_chunks <= 0:
        raise ValueError(f"time_chunks must be positive, got {time_chunks}")
    if spatial_chunks <= 0:
        raise ValueError(f"spatial_chunks must be positive, got {spatial_chunks}")

    src = _normalize_zarr_path(input_path, "input_path")
    dst = _normalize_zarr_path(output_path, "output_path")

    if not src.exists():
        raise FileNotFoundError(f"Input Zarr not found: {src}")

    consolidated_in = (src / ".zmetadata").exists() and not (src / "zarr.json").exists()
    logger.info("Rechunking Zarr store: %s -> %s", src, dst)

    with xr.open_zarr(
        src,
        chunks={},
        consolidated=consolidated_in,
        decode_timedelta=False,
    ) as ds:
        chunks: Dict[Hashable, int] = {}
        for dim, size in ds.sizes.items():
            if dim == "time":
                chunks[dim] = time_chunks
            else:
                chunks[dim] = min(int(size), spatial_chunks) if size > 0 else 1

        ds_rechunked = ds.chunk(chunks)
        for var in ds_rechunked.variables:
            ds_rechunked[var].encoding.clear()

        encoding = get_zarr_encoding(
            ds,
            time_chunks=time_chunks,
            spatial_chunks=spatial_chunks,
        )

        progress_ctx = ProgressBar() if ProgressBar is not None else nullcontext()
        with progress_ctx:
            atomic_write_zarr(
                ds_rechunked,
                dst,
                mode="w",
                encoding=encoding,
                zarr_format=3,
                consolidated=False,
            )

    if swap and src.resolve() != dst.resolve():
        logger.info("Swapping storage: deleting original %s", src)
        shutil.rmtree(src)

    logger.info("Rechunking complete: %s", dst)
    return True
