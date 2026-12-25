"""Package information.

Information items are initially set to unknown and will update at runtime.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from importlib import metadata

pack_name = "aid-in"
"""Package name."""
ver = "<unknown version>"
"""Version."""
author = "<unknown author>"
"""Author."""
cr = "<unknown copyright>"
"""Copyright."""
desc = "<unknown description>"
"""Description."""

try:
    _package_metadata = metadata.metadata(pack_name)
    _package_data = dict(_package_metadata)
    ver = _package_data["Version"]
    author = _package_data["Author"]
    cr = _package_data["License"]
    desc = _package_data["Summary"]
except Exception:
    pass
