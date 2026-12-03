"""
Unit Tests for Zarr Rechunker Atomicity, Path Normalization, Handle Closure, and Spatial Caps.

Verifies chunking, memory safety, atomic writes, and Zarr v3 compatibility on masharikiweather.rechunker.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, List
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import masharikiweather.rechunker as rechunker_mod
from masharikiweather.rechunker import (
    DEFAULT_SPATIAL_CHUNKS,
    DEFAULT_TIME_CHUNKS,
    get_zarr_encoding,
    rechunk_dataset,
)


def _create_sample_zarr(
    path: Path,
    *,
    nt: int = 6,
    nlat: int = 4,
    nlon: int = 4,
    zarr_format: int = 2,
    consolidated: bool = True,
) -> Path:
    """Create a synthetic (time, lat, lon) Zarr store for rechunker tests."""
    data = np.arange(nt * nlat * nlon, dtype=np.float32).reshape(nt, nlat, nlon)
    ds = xr.Dataset(
        {"t2m": (("time", "lat", "lon"), data)},
        coords={
            "time": pd.date_range("2023-01-01", periods=nt, freq="h"),
            "lat": np.linspace(-5.0, 5.0, nlat),
            "lon": np.linspace(30.0, 40.0, nlon),
        },
    )
    ds.to_zarr(str(path), mode="w", zarr_format=zarr_format, consolidated=consolidated)
    return path


def test_rechunk_failure_no_recursion_and_trailing_slash(tmp_path: Path) -> None:
    """
    Verify trailing slashes normalize cleanly, failures raise instead of returning False,
    and existing output/input stores plus sibling temp dirs stay clean on failure.
    """
    in_zarr = _create_sample_zarr(tmp_path / "in.zarr", nt=6, nlat=4, nlon=4)
    out_dir = tmp_path / "out.zarr"
    out_with_slash = f"{out_dir}/"

    # 1. Trailing slashes succeed and produce Zarr v3 without consolidated metadata
    ok = rechunk_dataset(f"{in_zarr}/", out_with_slash, time_chunks=2)
    assert ok is True
    assert out_dir.exists()
    assert (out_dir / "zarr.json").exists()
    assert not (out_dir / ".zmetadata").exists()

    with xr.open_zarr(out_dir, chunks={}, consolidated=False, decode_timedelta=False) as ds_out:
        assert ds_out["t2m"].shape == (6, 4, 4)
        np.testing.assert_allclose(ds_out["t2m"].values, np.arange(96, dtype=np.float32).reshape(6, 4, 4))

    # 2. Failure raises instead of swallowing into False, cleans sibling .tmp, and preserves target
    sentinel_file = out_dir / "sentinel_marker.txt"
    sentinel_file.write_text("preserve-me", encoding="utf-8")

    with patch.object(xr.Dataset, "to_zarr", side_effect=RuntimeError("simulated write failure")):
        with pytest.raises(RuntimeError, match="simulated write failure"):
            rechunk_dataset(in_zarr, out_with_slash, time_chunks=2, swap=True)

    assert sentinel_file.read_text(encoding="utf-8") == "preserve-me"
    assert in_zarr.exists(), "Input Zarr must not be deleted when rechunking fails with swap=True"
    leftover_tmps = [p for p in tmp_path.iterdir() if ".tmp" in p.name or ".bak" in p.name]
    assert leftover_tmps == []


def test_rechunk_stages_sibling_tmp_in_output_parent_never_system_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UUID .tmp staging occurs strictly inside Path(output_path).parent via os.replace."""
    in_zarr = _create_sample_zarr(tmp_path / "source.zarr", nt=4, nlat=3, nlon=3)
    target_dir = tmp_path / "nested" / "target.zarr"
    target_with_slash = f"{target_dir}/"

    seen_to_zarr_paths: List[Path] = []
    seen_replaces: List[tuple[Path, Path]] = []
    orig_to_zarr = xr.Dataset.to_zarr
    orig_replace = os.replace

    def _spy_to_zarr(self: xr.Dataset, store: Any, *args: Any, **kwargs: Any) -> Any:
        seen_to_zarr_paths.append(Path(store))
        assert kwargs.get("zarr_format") == 3
        assert kwargs.get("consolidated") is False
        return orig_to_zarr(self, store, *args, **kwargs)

    def _spy_replace(src: Any, dst: Any) -> None:
        seen_replaces.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(xr.Dataset, "to_zarr", _spy_to_zarr)
    monkeypatch.setattr(os, "replace", _spy_replace)

    assert rechunk_dataset(in_zarr, target_with_slash, time_chunks=2) is True

    assert len(seen_to_zarr_paths) == 1
    staged_path = seen_to_zarr_paths[0]
    system_tmp = Path(tempfile.gettempdir()).resolve()
    assert staged_path.parent.resolve() == target_dir.parent.resolve()
    assert staged_path.parent.resolve() != system_tmp
    assert ".tmp" in staged_path.name
    assert staged_path != target_dir

    assert any(src == staged_path and dst == target_dir for src, dst in seen_replaces)
    assert not staged_path.exists()
    assert target_dir.exists()


def test_rechunk_caps_spatial_chunks_at_256() -> None:
    """Verify get_zarr_encoding and rechunk_dataset cap every non-time axis at <= 256."""
    assert DEFAULT_TIME_CHUNKS == 24
    assert DEFAULT_SPATIAL_CHUNKS == 256

    ds_large = xr.Dataset(
        {
            "t2m": (("time", "lat", "lon"), np.zeros((10, 300, 280), dtype=np.float32)),
            "orog": (("lat", "lon"), np.zeros((300, 280), dtype=np.float32)),
        },
        coords={
            "time": pd.date_range("2023-01-01", periods=10, freq="h"),
            "lat": np.linspace(-15.0, 15.0, 300),
            "lon": np.linspace(20.0, 50.0, 280),
        },
    )

    encoding = get_zarr_encoding(ds_large, time_chunks=4)
    assert encoding["t2m"]["chunks"] == (4, 256, 256)
    assert encoding["orog"]["chunks"] == (256, 256)


def test_rechunk_dataset_writes_bounded_spatial_chunks_to_disk(tmp_path: Path) -> None:
    """Verify rechunk_dataset materializes spatial chunk sizes <= 256 on disk."""
    in_zarr = _create_sample_zarr(tmp_path / "wide.zarr", nt=6, nlat=300, nlon=270)
    out_zarr = tmp_path / "wide_rechunked.zarr"

    assert rechunk_dataset(in_zarr, out_zarr, time_chunks=3) is True

    with xr.open_zarr(out_zarr, chunks={}, consolidated=False, decode_timedelta=False) as ds_out:
        assert ds_out["t2m"].encoding["chunks"] == (3, 256, 256)
        time_chunks, lat_chunks, lon_chunks = ds_out["t2m"].chunks
        assert max(time_chunks) <= 3
        assert max(lat_chunks) <= 256
        assert max(lon_chunks) <= 256


def test_rechunk_closes_source_handles_before_swap_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify xr.open_zarr context manager exits before shutil.rmtree deletes input_path."""
    in_zarr = _create_sample_zarr(tmp_path / "raw.zarr", nt=4, nlat=4, nlon=4)
    out_zarr = tmp_path / "opt.zarr"

    events: List[str] = []
    orig_open_zarr = xr.open_zarr
    orig_atomic_write_zarr = rechunker_mod.atomic_write_zarr
    orig_rmtree = rechunker_mod.shutil.rmtree

    class _TrackingDatasetContext:
        def __init__(self, ds: xr.Dataset) -> None:
            self._ds = ds

        def __enter__(self) -> xr.Dataset:
            events.append("open_enter")
            return self._ds.__enter__()

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            try:
                return self._ds.__exit__(exc_type, exc, tb)
            finally:
                events.append("open_exit")

    def _tracked_open_zarr(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("chunks") == {}
        return _TrackingDatasetContext(orig_open_zarr(*args, **kwargs))

    def _tracked_atomic_write(*args: Any, **kwargs: Any) -> Path:
        events.append("atomic_write")
        return orig_atomic_write_zarr(*args, **kwargs)

    def _tracked_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path).resolve() == in_zarr.resolve():
            events.append("rmtree_src")
        orig_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(xr, "open_zarr", _tracked_open_zarr)
    monkeypatch.setattr(rechunker_mod, "atomic_write_zarr", _tracked_atomic_write)
    monkeypatch.setattr(rechunker_mod.shutil, "rmtree", _tracked_rmtree)

    assert rechunk_dataset(in_zarr, out_zarr, time_chunks=2, swap=True) is True

    assert events == ["open_enter", "atomic_write", "open_exit", "rmtree_src"]
    assert not in_zarr.exists()
    assert out_zarr.exists()


def test_rechunk_same_input_and_output_with_swap_preserves_store(tmp_path: Path) -> None:
    """Verify in-place rechunking with trailing slash and swap=True does not delete the store."""
    store = _create_sample_zarr(tmp_path / "inplace.zarr", nt=4, nlat=3, nlon=3)

    assert rechunk_dataset(store, f"{store}/", time_chunks=2, swap=True) is True
    assert store.exists()
    with xr.open_zarr(store, chunks={}, consolidated=False, decode_timedelta=False) as ds_out:
        assert ds_out["t2m"].shape == (4, 3, 3)
        assert ds_out["t2m"].encoding["chunks"] == (2, 3, 3)


def test_rechunk_relative_output_and_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bare relative paths work and invalid arguments raise expected exceptions."""
    in_zarr = _create_sample_zarr(tmp_path / "rel_in.zarr", nt=4, nlat=2, nlon=2)
    monkeypatch.chdir(tmp_path)

    with patch.object(rechunker_mod, "ProgressBar", None):
        assert rechunk_dataset(in_zarr, "rel_out.zarr/", time_chunks=2) is True
    assert (tmp_path / "rel_out.zarr").exists()

    with pytest.raises(FileNotFoundError):
        rechunk_dataset(tmp_path / "missing.zarr", tmp_path / "out.zarr")

    with pytest.raises(ValueError):
        rechunk_dataset(in_zarr, "", time_chunks=2)

    with pytest.raises(ValueError):
        rechunk_dataset(in_zarr, "/", time_chunks=2)

    with pytest.raises(ValueError):
        rechunk_dataset(in_zarr, tmp_path / "bad.zarr", time_chunks=0)

    with pytest.raises(ValueError):
        rechunk_dataset(in_zarr, tmp_path / "bad.zarr", time_chunks=2, spatial_chunks=-1)
