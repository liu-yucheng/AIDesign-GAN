"""Shared evaluation metrics helpers for model workspace results."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import csv
import datetime
import json
import pathlib
import typing

import matplotlib
import numpy
import torch

_HISTOGRAM_BIN_COUNT = 64
"""Histogram bin count for distribution comparison."""
_HISTOGRAM_FIGURE_NAME = "training_vs_generated_histograms.png"
"""Histogram comparison figure name."""
_METRICS_CSV_NAME = "evaluation_metrics.csv"
"""Evaluation metrics CSV file name."""
_METRICS_JSON_NAME = "evaluation_metrics.json"
"""Evaluation metrics JSON file name."""


def _validate_images(images: torch.Tensor, name: str) -> numpy.ndarray:
    """Validate an image tensor and convert it to a NumPy array.

    Args:
        images (torch.Tensor): Image tensor with shape
            `(sample, channel, height, width)`.
        name (str): Tensor name for error messages.

    Returns:
        numpy.ndarray: Float array with shape `(sample, channel, height, width)`.

    Raises:
        ValueError: If the tensor is not a four-dimensional non-empty image batch.
    """
    if not isinstance(images, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    arrays = images.detach().cpu().to(torch.float32).numpy()
    if arrays.ndim != 4:
        raise ValueError(f"{name} must have shape (sample, channel, height, width)")
    if arrays.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one image")
    return arrays


def _summarize_values(values: numpy.ndarray) -> dict:
    """Summarize numeric values with basic statistics.

    Args:
        values (numpy.ndarray): Numeric values.

    Returns:
        dict: Mean, standard deviation, minimum, and maximum values.
    """
    return {
        "mean": float(numpy.mean(values)),
        "standard_deviation": float(numpy.std(values)),
        "minimum": float(numpy.min(values)),
        "maximum": float(numpy.max(values)),
    }


def _compare_sets(training: numpy.ndarray, generated: numpy.ndarray) -> dict:
    """Compare training and generated image arrays.

    Args:
        training (numpy.ndarray): Training image array.
        generated (numpy.ndarray): Generated image array.

    Returns:
        dict: Comparison metrics.
    """
    training_channel_count = int(training.shape[1])
    generated_channel_count = int(generated.shape[1])
    if training_channel_count != generated_channel_count:
        raise ValueError("Training and generated image channel counts must match")

    training_height = int(training.shape[2])
    training_width = int(training.shape[3])
    generated_height = int(generated.shape[2])
    generated_width = int(generated.shape[3])
    if training_height != generated_height or training_width != generated_width:
        raise ValueError("Training and generated image resolutions must match")

    training_pixel = _summarize_values(training)
    generated_pixel = _summarize_values(generated)

    training_image_means = numpy.mean(training, axis=(1, 2, 3))
    generated_image_means = numpy.mean(generated, axis=(1, 2, 3))
    training_image_standard_deviations = numpy.std(training, axis=(1, 2, 3))
    generated_image_standard_deviations = numpy.std(generated, axis=(1, 2, 3))

    overall_minimum = float(min(training_pixel["minimum"], generated_pixel["minimum"]))
    overall_maximum = float(max(training_pixel["maximum"], generated_pixel["maximum"]))
    histogram_range = (overall_minimum, overall_maximum)
    if histogram_range[0] == histogram_range[1]:
        histogram_range = (overall_minimum - 0.5, overall_maximum + 0.5)

    per_channel: list[dict] = []
    channel_mean_differences: list[float] = []
    channel_standard_deviation_differences: list[float] = []
    channel_gaussian_distances: list[float] = []
    channel_histogram_errors: list[float] = []

    for channel in range(training_channel_count):
        training_channel = training[:, channel]
        generated_channel = generated[:, channel]
        training_channel_summary = _summarize_values(training_channel)
        generated_channel_summary = _summarize_values(generated_channel)

        mean_difference = abs(
            training_channel_summary["mean"] - generated_channel_summary["mean"]
        )
        standard_deviation_difference = abs(
            training_channel_summary["standard_deviation"]
            - generated_channel_summary["standard_deviation"]
        )
        gaussian_distance = (
            (training_channel_summary["mean"] - generated_channel_summary["mean"]) ** 2
            + (
                training_channel_summary["standard_deviation"]
                - generated_channel_summary["standard_deviation"]
            )
            ** 2
        )

        training_histogram, _ = numpy.histogram(
            training_channel,
            bins=_HISTOGRAM_BIN_COUNT,
            range=histogram_range,
        )
        generated_histogram, _ = numpy.histogram(
            generated_channel,
            bins=_HISTOGRAM_BIN_COUNT,
            range=histogram_range,
        )
        training_distribution = training_histogram / max(1, int(training_histogram.sum()))
        generated_distribution = generated_histogram / max(1, int(generated_histogram.sum()))
        histogram_error = float(
            numpy.mean((training_distribution - generated_distribution) ** 2)
        )

        channel_mean_differences.append(float(mean_difference))
        channel_standard_deviation_differences.append(float(standard_deviation_difference))
        channel_gaussian_distances.append(float(gaussian_distance))
        channel_histogram_errors.append(histogram_error)

        per_channel.append(
            {
                "channel": channel,
                "training": training_channel_summary,
                "generated": generated_channel_summary,
                "absolute_mean_difference": float(mean_difference),
                "absolute_standard_deviation_difference": float(standard_deviation_difference),
                "gaussian_distance": float(gaussian_distance),
                "histogram_mean_squared_error": histogram_error,
            }
        )

    return {
        "sample_count": {
            "training": int(training.shape[0]),
            "generated": int(generated.shape[0]),
        },
        "image_channel_count": training_channel_count,
        "image_resolution": [training_height, training_width],
        "pixel": {
            "training": training_pixel,
            "generated": generated_pixel,
        },
        "image_mean": {
            "training": float(numpy.mean(training_image_means)),
            "generated": float(numpy.mean(generated_image_means)),
            "training_standard_deviation": float(numpy.std(training_image_means)),
            "generated_standard_deviation": float(numpy.std(generated_image_means)),
            "absolute_difference": float(
                abs(float(numpy.mean(training_image_means)) - float(numpy.mean(generated_image_means)))
            ),
        },
        "image_standard_deviation": {
            "training": float(numpy.mean(training_image_standard_deviations)),
            "generated": float(numpy.mean(generated_image_standard_deviations)),
            "absolute_difference": float(
                abs(
                    float(numpy.mean(training_image_standard_deviations))
                    - float(numpy.mean(generated_image_standard_deviations))
                )
            ),
        },
        "per_channel": per_channel,
        "mean_absolute_channel_mean_difference": float(numpy.mean(channel_mean_differences)),
        "mean_absolute_channel_standard_deviation_difference": float(
            numpy.mean(channel_standard_deviation_differences)
        ),
        "histogram_mean_squared_error": float(numpy.mean(channel_histogram_errors)),
        "channel_gaussian_distance": float(numpy.mean(channel_gaussian_distances)),
    }


def _save_histogram_figure(
    location: pathlib.Path,
    model_name: str,
    training: numpy.ndarray,
    generated: numpy.ndarray,
) -> None:
    """Save a per-channel pixel histogram comparison figure.

    Args:
        location (pathlib.Path): Output figure path.
        model_name (str): Model name.
        training (numpy.ndarray): Training image array.
        generated (numpy.ndarray): Generated image array.
    """
    matplotlib.use("agg")
    from matplotlib import pyplot

    channel_count = int(training.shape[1])
    figure, axes = pyplot.subplots(1, channel_count, figsize=(4.0 * channel_count, 3.0))
    if channel_count == 1:
        axes = [axes]

    overall_minimum = float(min(numpy.min(training), numpy.min(generated)))
    overall_maximum = float(max(numpy.max(training), numpy.max(generated)))
    histogram_range = (overall_minimum, overall_maximum)
    if histogram_range[0] == histogram_range[1]:
        histogram_range = (overall_minimum - 0.5, overall_maximum + 0.5)
    bins = numpy.linspace(histogram_range[0], histogram_range[1], _HISTOGRAM_BIN_COUNT + 1)

    for channel in range(channel_count):
        axis = axes[channel]
        axis.hist(
            training[:, channel].ravel(),
            bins=bins,
            density=True,
            alpha=0.5,
            label="Training",
        )
        axis.hist(
            generated[:, channel].ravel(),
            bins=bins,
            density=True,
            alpha=0.5,
            label="Generated",
        )
        axis.set_title(f"Channel {channel}")
        axis.set_xlabel("Pixel value")
        axis.set_ylabel("Density")
        axis.legend(fontsize="small")

    figure.suptitle(f"{model_name} training vs. generated pixel histograms")
    figure.tight_layout()
    figure.savefig(str(location), format="png", dpi=100)
    pyplot.close(figure)


def save_evaluation_metrics(
    evaluation_path: typing.Union[str, pathlib.Path],
    model_name: str,
    training_images: torch.Tensor,
    generated_images: torch.Tensor,
    metadata: typing.Union[dict, None] = None,
) -> dict:
    """Save evaluation metrics and comparison figures beside the evaluation PNG.

    The function writes `evaluation_metrics.json`, `evaluation_metrics.csv`, and
    `training_vs_generated_histograms.png` into the evaluation folder.

    Args:
        evaluation_path (typing.Union[str, pathlib.Path]): Evaluation folder path.
        model_name (str): Model name for report titles.
        training_images (torch.Tensor): Training images with shape
            `(sample, channel, height, width)`.
        generated_images (torch.Tensor): Generated images with shape
            `(sample, channel, height, width)`.
        metadata (typing.Union[dict, None]): Optional extra metadata.

    Returns:
        dict: Mapping from metric artifact names to saved file paths.
    """
    training = _validate_images(training_images, "training_images")
    generated = _validate_images(generated_images, "generated_images")
    metrics = _compare_sets(training, generated)

    evaluation_folder = pathlib.Path(evaluation_path)
    evaluation_folder.mkdir(parents=True, exist_ok=True)
    json_location = evaluation_folder / _METRICS_JSON_NAME
    csv_location = evaluation_folder / _METRICS_CSV_NAME
    histogram_location = evaluation_folder / _HISTOGRAM_FIGURE_NAME

    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {
        "model_name": str(model_name),
        "created_at": created_at,
        "metadata": dict(metadata) if metadata is not None else {},
        "metrics": metrics,
    }
    with open(json_location, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=4)
        handle.write("\n")

    training_pixel = metrics["pixel"]["training"]
    generated_pixel = metrics["pixel"]["generated"]
    rows = [
        ("training_pixel_mean", training_pixel["mean"]),
        ("generated_pixel_mean", generated_pixel["mean"]),
        ("training_pixel_standard_deviation", training_pixel["standard_deviation"]),
        ("generated_pixel_standard_deviation", generated_pixel["standard_deviation"]),
        ("training_pixel_minimum", training_pixel["minimum"]),
        ("generated_pixel_minimum", generated_pixel["minimum"]),
        ("training_pixel_maximum", training_pixel["maximum"]),
        ("generated_pixel_maximum", generated_pixel["maximum"]),
        (
            "mean_absolute_channel_mean_difference",
            metrics["mean_absolute_channel_mean_difference"],
        ),
        (
            "mean_absolute_channel_standard_deviation_difference",
            metrics["mean_absolute_channel_standard_deviation_difference"],
        ),
        ("histogram_mean_squared_error", metrics["histogram_mean_squared_error"]),
        ("channel_gaussian_distance", metrics["channel_gaussian_distance"]),
    ]
    with open(csv_location, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["metric", "value"])
        for metric_name, value in rows:
            writer.writerow([metric_name, f"{float(value):.10g}"])

    _save_histogram_figure(histogram_location, str(model_name), training, generated)

    return {
        "json": str(json_location),
        "csv": str(csv_location),
        "histograms": str(histogram_location),
    }
