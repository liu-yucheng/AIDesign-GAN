"""Algorithms.

Training algorithms.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aidesign_gan.libs.algos import (
    algo,
    alt_sgd_algo,
    fair_pred_alt_sgd_algo,
    pred_alt_sgd_algo,
)

# Shortcuts

Algo = algo.Algo
AltSGDAlgo = alt_sgd_algo.AltSGDAlgo
FairPredAltSGDAlgo = fair_pred_alt_sgd_algo.FairPredAltSGDAlgo
PredAltSGDAlgo = pred_alt_sgd_algo.PredAltSGDAlgo

# End of shortcuts
