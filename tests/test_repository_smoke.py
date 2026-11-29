"""Lightweight unit and smoke tests for ADAS-for-Indian-Road-Vehicle."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _iter_python_files() -> list[Path]:
    return sorted(
        p
        for p in REPO_ROOT.rglob("*.py")
        if ".git" not in p.parts and ".venv" not in p.parts
    )


def test_all_python_files_parse_cleanly() -> None:
    """Every Python file in the repository must be syntactically valid."""
    py_files = _iter_python_files()
    assert py_files, "Expected Python files in repository"
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))


def test_yaml_configs_are_valid() -> None:
    """Dataset and model YAML configurations must load with expected structure."""
    dataset_cfg = yaml.safe_load(
        (REPO_ROOT / "configs" / "road_dataset.example.yaml").read_text(encoding="utf-8")
    )
    assert dataset_cfg["nc"] == 1
    assert dataset_cfg["names"][0] == "road"

    model_args = yaml.safe_load(
        (REPO_ROOT / "Model" / "RoadSeg" / "args.yaml").read_text(encoding="utf-8")
    )
    assert model_args["task"] == "segment"


def test_mask_to_yolo_polygons_extracts_normalized_polygon() -> None:
    """Binary road mask should produce normalized [0, 1] YOLO segmentation polygons."""
    from data_processing.video_pair_to_yolo import mask_to_yolo_polygons

    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[30:90, 40:160] = 255

    polygons, binary = mask_to_yolo_polygons(mask, morph_kernel=0)
    assert len(polygons) == 1
    poly = polygons[0]
    assert poly.ndim == 2 and poly.shape[1] == 2
    assert len(poly) >= 3
    assert np.all((poly >= 0.0) & (poly <= 1.0))
    assert binary.shape == (100, 200)


def test_assign_splits_modes_and_validation() -> None:
    """Split assignment must respect fractions, modes, and invalid-sum checks."""
    from data_processing.video_pair_to_yolo import _assign_splits

    for mode in ("block", "sequential", "random"):
        splits = _assign_splits(100, 0.8, 0.1, 0.1, split_mode=mode, seed=42)
        assert len(splits) == 100
        assert set(splits).issubset({"train", "valid", "test"})
        assert splits.count("train") >= 75

    with pytest.raises(ValueError, match="must equal 1.0"):
        _assign_splits(10, 0.5, 0.2, 0.1)


@pytest.mark.parametrize(
    "script_rel_path",
    [
        "hub/hf_loader.py",
        "data_processing/video_pair_to_yolo.py",
        "data_processing/idd_converter/idd_dataset_segmentation.py",
    ],
)
def test_cli_help_exits_zero(script_rel_path: str) -> None:
    """Core CLI scripts without heavy GPU imports should respond cleanly to --help."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel_path), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "script_rel_path",
    [
        "training/train.py",
        "inference/predict_video.py",
    ],
)
def test_ultralytics_cli_help_exits_zero(script_rel_path: str) -> None:
    """Training and inference CLI scripts should respond to --help when ultralytics is installed."""
    pytest.importorskip("ultralytics")
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel_path), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
