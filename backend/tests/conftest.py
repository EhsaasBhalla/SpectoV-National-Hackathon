"""Pytest path configuration and shared fixtures for INFERA backend tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Dict

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.make_dev_bundle import build_dev_bundle


@pytest.fixture
def dev_bundle_dirs(tmp_path: Path) -> Dict[str, Path]:
    """Build a fresh single-model dev bundle under an isolated temporary directory."""
    return build_dev_bundle(tmp_path / "single", version_tag="v1", ensemble=False, seed=42)


@pytest.fixture
def ensemble_bundle_dirs(tmp_path: Path) -> Dict[str, Path]:
    """Build a fresh multi-member ensemble dev bundle under an isolated temporary directory."""
    return build_dev_bundle(tmp_path / "ensemble", version_tag="v2", ensemble=True, seed=99)


@pytest.fixture
def versioned_catalog(tmp_path: Path) -> Path:
    """Build a versioned local artifact catalog containing v1 (single) and v2 (ensemble)."""
    catalog = tmp_path / "catalog"
    v1_tmp = build_dev_bundle(tmp_path / "src_v1", version_tag="v1", ensemble=False, seed=11)
    v2_tmp = build_dev_bundle(tmp_path / "src_v2", version_tag="v2", ensemble=True, seed=22)

    shutil.copytree(v1_tmp["export_dir"], catalog / "versions" / "v1")
    shutil.copytree(v2_tmp["export_dir"], catalog / "versions" / "v2")
    (catalog / "aliases.json").write_text('{"candidate": "v1", "production": "v2"}', encoding="utf-8")
    return catalog
