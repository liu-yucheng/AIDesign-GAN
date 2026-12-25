"""Results helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.ddpm.results import (
    export_results,
    gen_results,
    results,
    train_results,
)

Results = results.Results
"""Base results class."""
TrainResults = train_results.TrainResults
"""Training results class."""
GenResults = gen_results.GenResults
"""Generation results class."""
ExportResults = export_results.ExportResults
"""Exportation results class."""
