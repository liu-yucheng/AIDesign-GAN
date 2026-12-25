"""Training algorithms."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.fm.algos import algo, flow_matching_algo

Algo = algo.Algo
"""Default algorithm base class."""
FlowMatchingAlgo = flow_matching_algo.FlowMatchingAlgo
"""Flow matching training algorithm."""
