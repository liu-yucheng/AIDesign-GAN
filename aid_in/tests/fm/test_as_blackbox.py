"""Tests for the command executables as a black box."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import os
import pathlib
import shutil
import subprocess
import sys
import unittest

from aid_in.libs.fm import defaults
from aid_in.libs.fm.modelers import _helpers

_REPOSITORY_PATH = pathlib.Path(__file__).parent.parent.parent.parent
"""Repository root path."""
_TEST_DATA_PATH = _REPOSITORY_PATH / ".aid_in_test_data" / "fm"
"""Test data path."""
_DEFAULT_TEST_DATA_PATH = pathlib.Path(defaults.default_test_data_path)
"""Default test data path."""
_APP_DATA_PATH = pathlib.Path(defaults.app_data_path)
"""Application data path."""
_DEFAULT_APP_DATA_PATH = pathlib.Path(defaults.default_app_data_path)
"""Default application data path."""

_MODEL_PATH = _TEST_DATA_PATH / "test_model"
"""Test model path."""
_DATASET_PATH = _TEST_DATA_PATH / "test_dataset"
"""Test dataset path."""
_EXPORT_PATH = _TEST_DATA_PATH / "test_export"
"""Test export path."""

_DEFAULT_MODEL_PATH = _DEFAULT_TEST_DATA_PATH / "test_model"
"""Default test model path."""
_DEFAULT_DATASET_PATH = _DEFAULT_TEST_DATA_PATH / "test_dataset"
"""Default test dataset path."""

_TRAIN_STATUS_NAME = "fm_train_status.json"
"""Training status file name."""
_GENERATE_STATUS_NAME = "fm_generate_status.json"
"""Generation status file name."""
_EXPORT_STATUS_NAME = "fm_export_status.json"
"""Exportation status file name."""


def _ensure_app_data() -> None:
    """Create the app data folder and restore missing default status files."""
    if not _APP_DATA_PATH.exists():
        shutil.copytree(_DEFAULT_APP_DATA_PATH, _APP_DATA_PATH, dirs_exist_ok=True)
        return
    for default_file in _DEFAULT_APP_DATA_PATH.iterdir():
        if default_file.is_file():
            target_file = _APP_DATA_PATH / default_file.name
            if not target_file.exists():
                shutil.copy2(default_file, target_file)


def _load_json(location: pathlib.Path) -> dict:
    """Load a JSON file."""
    with open(location, "r", encoding="utf-8") as file:
        result = json.load(file)
    return result


def _save_json(data: dict, location: pathlib.Path) -> None:
    """Save a JSON file."""
    with open(location, "w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, indent=4)


def _run_command(command: str, input_text: str = "", timeout: float = 120.0) -> tuple[int, str, str]:
    """Run a command in a shell and return the exit code and output texts."""
    environment = dict(os.environ)
    script_directory = str(pathlib.Path(sys.executable).parent)
    environment["PATH"] = script_directory + os.pathsep + environment.get("PATH", "")
    completed = subprocess.run(
        command,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    return completed.returncode, completed.stdout, completed.stderr


class _CommandTestCase(unittest.TestCase):
    """Base test case with app data backup and restore helpers."""

    def setUp(self) -> None:
        """Set up the test case."""
        super().setUp()
        _TEST_DATA_PATH.mkdir(parents=True, exist_ok=True)
        _ensure_app_data()
        self._backup_directory = _TEST_DATA_PATH / "app_data_backup"
        if self._backup_directory.exists():
            shutil.rmtree(self._backup_directory)
        shutil.copytree(_APP_DATA_PATH, self._backup_directory)

    def tearDown(self) -> None:
        """Tear down the test case."""
        super().tearDown()
        if self._backup_directory.exists():
            shutil.rmtree(_APP_DATA_PATH, ignore_errors=True)
            shutil.copytree(self._backup_directory, _APP_DATA_PATH, dirs_exist_ok=True)
            shutil.rmtree(self._backup_directory, ignore_errors=True)

    def run_and_assert_success(self, command: str, input_text: str = "") -> None:
        """Run a command and assert a zero exit code."""
        exit_code, stdout, stderr = _run_command(command, input_text)
        message = f"Command: {command}\nExit code: {exit_code}\nStdout:\n{stdout}\nStderr:\n{stderr}"
        self.assertEqual(exit_code, 0, message)


class TestMain(_CommandTestCase):
    """Tests for the main command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm")


class TestHelp(_CommandTestCase):
    """Tests for the help command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm help")


class TestInfo(_CommandTestCase):
    """Tests for the info command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm info")


class TestWelcome(_CommandTestCase):
    """Tests for the welcome command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm welcome")


class TestStatus(_CommandTestCase):
    """Tests for the status command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm status")


class TestReset(_CommandTestCase):
    """Tests for the reset command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm reset")


class TestCreate(_CommandTestCase):
    """Tests for the create command."""

    def setUp(self) -> None:
        """Set up the test case."""
        super().setUp()
        shutil.rmtree(_MODEL_PATH, ignore_errors=True)

    def tearDown(self) -> None:
        """Tear down the test case."""
        shutil.rmtree(_MODEL_PATH, ignore_errors=True)
        super().tearDown()

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success(f"aid-in fm create {_MODEL_PATH}")
        expected_names = [
            "coords_config.json",
            "denoiser_struct.py",
            "format_config.json",
            "modelers_config.json",
        ]
        for name in expected_names:
            self.assertTrue((_MODEL_PATH / name).is_file(), f"Missing file: {name}")


class TestModel(_CommandTestCase):
    """Tests for the model command."""

    def setUp(self) -> None:
        """Set up the test case."""
        super().setUp()
        shutil.rmtree(_MODEL_PATH, ignore_errors=True)
        shutil.copytree(_DEFAULT_MODEL_PATH, _MODEL_PATH)

    def tearDown(self) -> None:
        """Tear down the test case."""
        shutil.rmtree(_MODEL_PATH, ignore_errors=True)
        super().tearDown()

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success(f"aid-in fm model {_MODEL_PATH}")
        for status_name in [_TRAIN_STATUS_NAME, _GENERATE_STATUS_NAME, _EXPORT_STATUS_NAME]:
            status = _load_json(_APP_DATA_PATH / status_name)
            self.assertEqual(status["model_path"], str(_MODEL_PATH.resolve()))


class TestDataset(_CommandTestCase):
    """Tests for the dataset command."""

    def setUp(self) -> None:
        """Set up the test case."""
        super().setUp()
        shutil.rmtree(_DATASET_PATH, ignore_errors=True)
        shutil.copytree(_DEFAULT_DATASET_PATH, _DATASET_PATH)

    def tearDown(self) -> None:
        """Tear down the test case."""
        shutil.rmtree(_DATASET_PATH, ignore_errors=True)
        super().tearDown()

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success(f"aid-in fm dataset {_DATASET_PATH}")
        status = _load_json(_APP_DATA_PATH / _TRAIN_STATUS_NAME)
        self.assertEqual(status["dataset_path"], str(_DATASET_PATH.resolve()))


class _TrainingTestCase(_CommandTestCase):
    """Base test case that prepares a model and dataset for a training run."""

    def setUp(self) -> None:
        """Set up the test case."""
        super().setUp()
        shutil.rmtree(_DATASET_PATH, ignore_errors=True)
        shutil.rmtree(_MODEL_PATH, ignore_errors=True)
        shutil.copytree(_DEFAULT_DATASET_PATH, _DATASET_PATH)
        shutil.copytree(_DEFAULT_MODEL_PATH, _MODEL_PATH)

        train_status = _load_json(_APP_DATA_PATH / _TRAIN_STATUS_NAME)
        train_status["dataset_path"] = str(_DATASET_PATH.resolve())
        train_status["model_path"] = str(_MODEL_PATH.resolve())
        _save_json(train_status, _APP_DATA_PATH / _TRAIN_STATUS_NAME)

        generate_status = _load_json(_APP_DATA_PATH / _GENERATE_STATUS_NAME)
        generate_status["model_path"] = str(_MODEL_PATH.resolve())
        _save_json(generate_status, _APP_DATA_PATH / _GENERATE_STATUS_NAME)

        export_status = _load_json(_APP_DATA_PATH / _EXPORT_STATUS_NAME)
        export_status["model_path"] = str(_MODEL_PATH.resolve())
        _save_json(export_status, _APP_DATA_PATH / _EXPORT_STATUS_NAME)

    def tearDown(self) -> None:
        """Tear down the test case."""
        shutil.rmtree(_DATASET_PATH, ignore_errors=True)
        shutil.rmtree(_MODEL_PATH, ignore_errors=True)
        shutil.rmtree(_EXPORT_PATH, ignore_errors=True)
        super().tearDown()


class TestTrain(_TrainingTestCase):
    """Tests for the train command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm train", "\n")
        self.assertTrue((_MODEL_PATH / "Training-Results").is_dir())
        self.assertTrue((_MODEL_PATH / "model_saves").is_dir())

        for name in [
            "coords_config.json",
            "denoiser_struct.py",
            "format_config.json",
            "log.txt",
            "modelers_config.json",
        ]:
            self.assertTrue((_MODEL_PATH / name).is_file(), f"Missing file: {name}")

        model_saves_path = _MODEL_PATH / "model_saves"
        state_path = model_saves_path / "denoiser_state_curr.pt.zip"
        optim_path = model_saves_path / "denoiser_optim_curr.pt.zip"
        coords_path = model_saves_path / "denoiser_coords_curr.pt.zip"
        self.assertTrue(state_path.is_file(), "Missing denoiser_state_curr.pt.zip")
        self.assertTrue(optim_path.is_file(), "Missing denoiser_optim_curr.pt.zip")
        self.assertTrue(coords_path.is_file(), "Missing denoiser_coords_curr.pt.zip")

        state = _helpers.load_torch_file(state_path, map_location="cpu", weights_only=True)
        self.assertIsInstance(state, dict)
        self.assertIn("model_state_dict", state)
        self.assertIn("ema_state_dict", state)
        self.assertGreater(len(state["model_state_dict"]), 0)
        self.assertGreater(len(state["ema_state_dict"]), 0)

        optimizer_state = _helpers.load_torch_file(optim_path, map_location="cpu", weights_only=True)
        self.assertIn("state", optimizer_state)
        self.assertIn("param_groups", optimizer_state)

        training_state, epoch_number = _helpers.load_coords_state(coords_path)
        self.assertEqual(epoch_number, 1)
        self.assertIn("losses", training_state)
        self.assertIn("loops", training_state)
        self.assertGreater(training_state["completed_epoch_count"], 0)

        evaluation_path = _MODEL_PATH / "Evaluation" / "training_vs_generated_25_5x5.png"
        self.assertTrue(evaluation_path.is_file(), "Missing lossless evaluation figure")

        evaluation_metrics_path = _MODEL_PATH / "Evaluation" / "evaluation_metrics.json"
        evaluation_csv_path = _MODEL_PATH / "Evaluation" / "evaluation_metrics.csv"
        evaluation_histograms_path = _MODEL_PATH / "Evaluation" / "training_vs_generated_histograms.png"
        self.assertTrue(evaluation_metrics_path.is_file(), "Missing evaluation metrics report")
        self.assertTrue(evaluation_csv_path.is_file(), "Missing evaluation metrics CSV")
        self.assertTrue(evaluation_histograms_path.is_file(), "Missing evaluation histogram figure")
        evaluation_metrics = _load_json(evaluation_metrics_path)
        self.assertIn("metrics", evaluation_metrics)
        self.assertIn("histogram_mean_squared_error", evaluation_metrics["metrics"])

        generated_folder = _MODEL_PATH / "Training-Results" / "Generated-Images"
        generated_files = list(generated_folder.glob("*.jpg"))
        self.assertGreater(len(generated_files), 0)


class TestGenerate(_TrainingTestCase):
    """Tests for the generate command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm train", "\n")
        self.run_and_assert_success("aid-in fm generate", "\n")
        self.assertTrue((_MODEL_PATH / "Generation-Results").is_dir())
        image_files = list((_MODEL_PATH / "Generation-Results").glob("*.png"))
        self.assertGreater(len(image_files), 0)


class TestExport(_TrainingTestCase):
    """Tests for the export command."""

    def test_normal(self) -> None:
        """Test the normal use case."""
        self.run_and_assert_success("aid-in fm train", "\n")
        shutil.rmtree(_EXPORT_PATH, ignore_errors=True)
        self.run_and_assert_success(f"aid-in fm export {_EXPORT_PATH}", "\n")
        self.assertTrue((_EXPORT_PATH / "model_saves").is_dir())

        for name in [
            "denoiser_config.json",
            "denoiser_struct.py",
            "format_config.json",
            "denoiser_preview.png",
        ]:
            self.assertTrue((_EXPORT_PATH / name).is_file(), f"Missing export file: {name}")

        for name in ["denoiser_state.onnx", "denoiser_state_script.pt"]:
            self.assertTrue((_EXPORT_PATH / "model_saves" / name).is_file(), f"Missing model file: {name}")


def main() -> None:
    """Run this module as an executable."""
    unittest.main(verbosity=1)


if __name__ == "__main__":
    main()
