"""AIDesign-In-Modeling main package."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import sys

from aid_in.libs import ddpm as _ddpm_subpackage
from aid_in.libs import dit as _dit_subpackage
from aid_in.libs import gan as _gan_subpackage

sys.modules.setdefault("aidesign_ddpm", _ddpm_subpackage)
sys.modules.setdefault("aidesign_dit", _dit_subpackage)
sys.modules.setdefault("aidesign_gan", _gan_subpackage)
