"""Modelers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aidesign_gan.libs.modelers import (
    _helpers,
    disc_modeler,
    gen_modeler,
    modeler,
    residual,
)

# Shortcuts

DiscModeler = disc_modeler.DiscModeler
GenModeler = gen_modeler.GenModeler
Modeler = modeler.Modeler
ResidualConvolution = residual.ResidualConvolution
ResidualLinear = residual.ResidualLinear
ResidualSequential = residual.ResidualSequential
WeightedLayerShortcut = residual.WeightedLayerShortcut

load_state_dict = _helpers.load_state_dict
save_state_dict = _helpers.save_state_dict
load_torch_script = _helpers.load_torch_script
save_torch_script = _helpers.save_torch_script
save_onnx = _helpers.save_onnx
find_model_sizes = _helpers.find_model_sizes

# End of shortcuts
