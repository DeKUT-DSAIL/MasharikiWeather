"""
Packaging, Lazy Import Isolation, Optional Dependency Guards, and Repo Hygiene Tests.

Verifies Phase 0 remediation requirements (MW-23, MW-24, MW-44, MW-45, MW-54, MW-55, MW-58):
- Bare top-level imports never eagerly load dagster, scipy, requests, dask, xarray, or pandas.
- Public symbols on masharikiweather, masharikiweather.extract, and masharikiweather.extract.apis
  resolve lazily via PEP 562 __getattr__ and advertise exports via __dir__.
- Default ERA5 data_format is "netcdf4" across extractors and dataset dispatchers.
- Optional imports (dask.diagnostics.ProgressBar, zarr.storage.ObjectStore, pvlib, psutil)
  degrade cleanly and imerg imports typing.Set.
- docs/conf.py version/release tracks package metadata and masharikiweather.__version__.
- Zero hardcoded user/local paths or non-empty notebook outputs exist in git-tracked files.
- Premature MasharikiWeather paper citations are removed while PeakWeather attribution stays.
- _open_zipped_zarr uses Path.as_uri() for Windows-safe zipped Zarr URIs and opens real stores.
"""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import inspect
import json
import os
import re
import runpy
import subprocess
import sys
import tomllib
import types
import zipfile
from pathlib import Path, PureWindowsPath
from typing import Any, List
from unittest.mock import patch

import fsspec
import numpy as np
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_fresh_python(code: str) -> subprocess.CompletedProcess[str]:
    """Execute Python code in an isolated child interpreter rooted at REPO_ROOT."""
    env = os.environ.copy()
    existing_py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_py_path}" if existing_py_path else str(REPO_ROOT)
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_bare_import_excludes_dagster_and_heavy_deps() -> None:
    """Verify bare package and extraction imports do not eagerly load heavy dependencies."""
    heavy_deps = ("dagster", "scipy", "requests", "dask", "xarray", "pandas")

    for module_name in (
        "masharikiweather",
        "masharikiweather.extract",
        "masharikiweather.extract.apis",
    ):
        probe = (
            "import json, sys\n"
            f"import {module_name}\n"
            f"heavy = {list(heavy_deps)!r}\n"
            "loaded = [m for m in heavy if m in sys.modules]\n"
            "print(json.dumps(loaded))\n"
        )
        proc = _run_fresh_python(probe)
        assert proc.returncode == 0, f"Importing {module_name} failed:\n{proc.stderr}"
        loaded = json.loads(proc.stdout.strip().splitlines()[-1])
        assert loaded == [], f"Importing {module_name} eagerly loaded: {loaded}"

    # Verify public symbols remain accessible via PEP 562 lazy resolution
    import masharikiweather as mw
    import masharikiweather.extract as mw_extract
    import masharikiweather.extract.apis as mw_apis

    for pkg, expected_symbols in (
        (
            mw,
            (
                "MasharikiWeatherDataset",
                "rechunk_dataset",
                "extract_stations",
                "extract_gridded",
                "pull_station_data",
                "pull_gridded_data",
                "pull_weather_data",
                "extract",
                "AFRICA_BBOX",
                "SpatialBoundingBox",
                "parse_spatial_bbox",
            ),
        ),
        (
            mw_extract,
            (
                "apis",
                "CredentialsManager",
                "SpatialBoundingBox",
                "ERA5Extractor",
                "TAHMOExtractor",
                "IMERGExtractor",
                "GHCNExtractor",
                "CDSInSituExtractor",
            ),
        ),
        (
            mw_apis,
            (
                "BaseExtractor",
                "SpatialBoundingBox",
                "CredentialsManager",
                "ERA5Extractor",
                "IMERGExtractor",
                "TAHMOExtractor",
            ),
        ),
    ):
        exported_dir = set(dir(pkg))
        for symbol in expected_symbols:
            assert symbol in exported_dir, f"{symbol} missing from dir({pkg.__name__})"
            assert getattr(pkg, symbol) is not None
        with pytest.raises(AttributeError):
            getattr(pkg, "_nonexistent_mashariki_symbol_")


def test_default_data_format_netcdf4_and_optional_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify netcdf4 defaults, docs/Dockerfile reference, typing.Set, and optional guards."""
    from masharikiweather.dataset import extract_gridded, pull_gridded_data
    from masharikiweather.extract.apis import imerg, resilience
    from masharikiweather.extract.apis.era5 import ERA5Extractor
    from masharikiweather.extract.apis.reanalysis.cams import CAMS

    # 1. Default data_format == "netcdf4" across ERA5 and dataset dispatchers
    assert inspect.signature(ERA5Extractor.__init__).parameters["data_format"].default == "netcdf4"
    assert inspect.signature(ERA5Extractor._extract_cds_legacy_slice).parameters["data_format"].default == "netcdf4"
    assert inspect.signature(ERA5Extractor.extract).parameters["data_format"].default is None
    assert inspect.signature(extract_gridded).parameters["data_format"].default == "netcdf4"
    assert inspect.signature(pull_gridded_data).parameters["data_format"].default == "netcdf4"

    extractor = ERA5Extractor(output_dir=tmp_path / "era5")
    assert extractor.data_format == "netcdf4"

    # 2. era5.py references docs/Dockerfile instead of missing root Dockerfile
    era5_src = (REPO_ROOT / "masharikiweather" / "extract" / "apis" / "era5.py").read_text(encoding="utf-8")
    assert "docs/Dockerfile" in era5_src
    assert "(docker build -t masharikiweather .)" not in era5_src

    # 3. imerg imports typing.Set
    from typing import Set as TypingSet

    assert hasattr(imerg, "Set")
    assert imerg.Set is TypingSet

    # 4. rechunker imports cleanly even when dask is unavailable
    rechunker_probe = (
        "import sys\n"
        "sys.modules['dask'] = None\n"
        "sys.modules['dask.diagnostics'] = None\n"
        "import masharikiweather.rechunker as rc\n"
        "assert rc.ProgressBar is None\n"
        "assert rc.HAS_DASK_PROGRESS_BAR is False\n"
    )
    proc = _run_fresh_python(rechunker_probe)
    assert proc.returncode == 0, f"rechunker failed without dask:\n{proc.stderr}"

    # 5. zarr.storage.ObjectStore guard raises clear ImportError when missing
    fake_obstore = types.ModuleType("obstore")
    fake_obstore_store = types.ModuleType("obstore.store")
    fake_obstore_store.HTTPStore = object  # type: ignore[attr-defined]
    fake_zarr_storage = types.ModuleType("zarr.storage")
    monkeypatch.setitem(sys.modules, "obstore", fake_obstore)
    monkeypatch.setitem(sys.modules, "obstore.store", fake_obstore_store)
    monkeypatch.setitem(sys.modules, "zarr.storage", fake_zarr_storage)

    from masharikiweather.extract.apis.base import AFRICA_BBOX

    with pytest.raises(ImportError, match="ObjectStore"):
        extractor._extract_single_cds_arco_store(
            target_url="https://example.invalid/arco.zarr",
            bbox=AFRICA_BBOX,
            start_date="2023-01-01",
            end_date="2023-01-02",
            variables=["2m_temperature"],
        )

    # 6. CAMS.fetch_solar_point pruned per MW-59; verify optional cdsapi guard in CDSInSituExtractor
    assert not hasattr(CAMS, "fetch_solar_point")
    monkeypatch.setitem(sys.modules, "cdsapi", None)
    from masharikiweather.extract.apis.cds_insitu import CDSInSituExtractor

    cds_ext = CDSInSituExtractor(output_dir=tmp_path / "cds", cds_key="dummy-key")
    with pytest.raises(ImportError, match="cdsapi"):
        cds_ext._get_client()

    # 7. psutil optional guard in resilience.get_available_memory_mb
    monkeypatch.setitem(sys.modules, "psutil", None)
    orig_is_file = Path.is_file

    def _fake_is_file(self: Path) -> bool:
        if str(self) == "/proc/meminfo":
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _fake_is_file)
    assert resilience.get_available_memory_mb() is None


def test_docs_version_matches_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify docs/conf.py resolves version/release dynamically from package metadata."""
    import masharikiweather

    with open(REPO_ROOT / "pyproject.toml", "rb") as fh:
        pyproject_data = tomllib.load(fh)
    pyproject_version = pyproject_data["project"]["version"]
    assert pyproject_version == masharikiweather.__version__

    conf_path = REPO_ROOT / "docs" / "conf.py"
    try:
        installed_version = importlib_metadata.version("masharikiweather")
    except importlib_metadata.PackageNotFoundError:
        installed_version = masharikiweather.__version__

    conf_ns = runpy.run_path(str(conf_path))
    assert installed_version == masharikiweather.__version__
    assert conf_ns["version"] == installed_version
    assert conf_ns["release"] == installed_version

    # Also verify fallback to masharikiweather.__version__ when distribution metadata is absent
    def _raise_not_found(dist_name: str) -> str:
        raise importlib_metadata.PackageNotFoundError(dist_name)

    monkeypatch.setattr(importlib_metadata, "version", _raise_not_found)
    fallback_ns = runpy.run_path(str(conf_path))
    assert fallback_ns["version"] == masharikiweather.__version__
    assert fallback_ns["release"] == masharikiweather.__version__


def test_no_hardcoded_user_paths() -> None:
    """Scan all git-tracked source, script, doc, and notebook files for user paths or saved outputs."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_files = [
        REPO_ROOT / rel
        for rel in proc.stdout.splitlines()
        if rel.endswith((".py", ".sh", ".md", ".ipynb"))
    ]
    assert tracked_files, "Expected git-tracked files to scan"

    # Build patterns dynamically so this test file contains zero literal forbidden strings
    forbidden_tokens = (
        "/" + "users/",
        "/" + "home/",
        "/" + "ritom/",
        "/" + "scratch/",
        "/" + "content/drive",
        "tli" + "gawa",
    )
    pattern = re.compile("|".join(re.escape(tok) for tok in forbidden_tokens), re.IGNORECASE)

    path_violations: List[str] = []
    notebook_output_violations: List[str] = []

    for path in tracked_files:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = pattern.search(line)
            if match:
                path_violations.append(f"{rel}:{lineno}: matched {match.group(0)!r}")

        if path.suffix == ".ipynb":
            nb = json.loads(text)
            for cell_idx, cell in enumerate(nb.get("cells", [])):
                outputs = cell.get("outputs")
                if outputs:
                    notebook_output_violations.append(
                        f"{rel}:cell[{cell_idx}] has {len(outputs)} saved output(s)"
                    )

    assert not path_violations, "Hardcoded user/local paths detected:\n" + "\n".join(path_violations)
    assert not notebook_output_violations, (
        "Non-empty saved outputs in tracked notebooks:\n" + "\n".join(notebook_output_violations)
    )


def test_no_premature_masharikiweather_citations() -> None:
    """Verify premature MasharikiWeather citations are removed while PeakWeather credit remains."""
    for rel in ("docs/README.md", "docs/index.md"):
        content = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "masharikiweather2026" not in content.lower(), f"Found premature citation in {rel}"
        assert "## Citation" not in content, f"Found premature Citation section in {rel}"

    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "PeakWeather" in root_readme
    assert "2506.13652" in root_readme


@pytest.mark.parametrize("zarr_format", [3, 2])
def test_open_zipped_zarr_uses_windows_safe_uri(tmp_path: Path, zarr_format: int) -> None:
    """Verify _open_zipped_zarr constructs Windows-safe Path.as_uri() URIs and reads zipped Zarr."""
    from masharikiweather.dataset import MasharikiWeatherDataset

    # Confirm PureWindowsPath.as_uri() produces RFC 8089 file:///C:/... URIs
    win_uri = PureWindowsPath("C:/data/gridded/era5/2023.zarr.zip").as_uri()
    assert win_uri == "file:///C:/data/gridded/era5/2023.zarr.zip"

    # Build a real tiny zipped Zarr store
    src_ds = xr.Dataset(
        {
            "2m_temperature": (
                ("time", "lat", "lon"),
                np.array([[[295.0, 296.0], [297.0, 298.0]]], dtype=np.float32),
            )
        },
        coords={
            "time": np.array(["2023-01-01T00:00:00"], dtype="datetime64[ns]"),
            "lat": np.array([-1.0, 0.0], dtype=np.float64),
            "lon": np.array([36.0, 37.0], dtype=np.float64),
        },
    )
    zarr_dir = tmp_path / f"sample_v{zarr_format}.zarr"
    write_kwargs: dict[str, Any] = {"mode": "w", "zarr_format": zarr_format}
    if zarr_format == 3:
        write_kwargs["consolidated"] = False
    src_ds.to_zarr(zarr_dir, **write_kwargs)

    rel_zip = f"era5/2023_v{zarr_format}.zarr.zip"
    zip_path = tmp_path / rel_zip
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in zarr_dir.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(zarr_dir))

    # Instantiate lightweight MasharikiWeatherDataset stub without triggering full load
    ds_obj = MasharikiWeatherDataset.__new__(MasharikiWeatherDataset)
    ds_obj.root_dir = str(tmp_path)
    ds_obj.use_hf = False
    ds_obj.fs = None

    captured_uris: List[str] = []
    real_get_mapper = fsspec.get_mapper

    def _recording_get_mapper(url: str = "", *args: Any, **kwargs: Any) -> Any:
        captured_uris.append(url)
        return real_get_mapper(url, *args, **kwargs)

    with patch("masharikiweather.dataset.fsspec.get_mapper", side_effect=_recording_get_mapper):
        opened = ds_obj._open_zipped_zarr(f"data/{rel_zip}", lazy=True)

    assert opened is not None
    try:
        expected_uri = f"zip://::{zip_path.resolve().as_uri()}"
        assert captured_uris == [expected_uri]
        assert captured_uris[0].startswith("zip://::file:///")
        assert "2m_temperature" in opened.data_vars
        assert tuple(opened["2m_temperature"].shape) == (1, 2, 2)
        np.testing.assert_allclose(opened["2m_temperature"].values, src_ds["2m_temperature"].values)
    finally:
        opened.close()
