"""Tests for the shared evaluation metrics helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import csv
import json
import pathlib

import pytest
import torch

from aid_in.libs import evaluation


def test_save_evaluation_metrics_writes_report_files(tmp_path: pathlib.Path) -> None:
    """Tests that the evaluation metrics helper writes JSON, CSV, and histogram files."""
    generator = torch.Generator().manual_seed(7)
    training_images = torch.randn((4, 3, 8, 8), generator=generator) * 0.5
    generated_images = training_images + 0.25

    result = evaluation.save_evaluation_metrics(
        tmp_path / "Evaluation",
        "test_model",
        training_images,
        generated_images,
        metadata={"sample": "test"},
    )

    json_path = pathlib.Path(result["json"])
    csv_path = pathlib.Path(result["csv"])
    histogram_path = pathlib.Path(result["histograms"])
    assert json_path.is_file()
    assert csv_path.is_file()
    assert histogram_path.is_file()
    assert json_path.name == "evaluation_metrics.json"
    assert csv_path.name == "evaluation_metrics.csv"
    assert histogram_path.name == "training_vs_generated_histograms.png"

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["model_name"] == "test_model"
    assert report["metadata"] == {"sample": "test"}
    metrics = report["metrics"]
    assert metrics["sample_count"] == {"training": 4, "generated": 4}
    assert metrics["image_channel_count"] == 3
    assert metrics["image_resolution"] == [8, 8]
    assert metrics["mean_absolute_channel_mean_difference"] == pytest.approx(0.25, abs=1e-5)
    assert metrics["mean_absolute_channel_standard_deviation_difference"] == pytest.approx(0.0, abs=1e-5)
    assert len(metrics["per_channel"]) == 3

    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["metric", "value"]
    assert len(rows) > 1

    assert histogram_path.stat().st_size > 0


def test_save_evaluation_metrics_rejects_resolution_mismatch(tmp_path: pathlib.Path) -> None:
    """Tests that the evaluation metrics helper rejects different image resolutions."""
    training_images = torch.zeros((2, 3, 8, 8))
    generated_images = torch.zeros((2, 3, 4, 4))

    with pytest.raises(ValueError):
        evaluation.save_evaluation_metrics(
            tmp_path / "Evaluation",
            "test_model",
            training_images,
            generated_images,
        )
