"""Coordinators."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aid_in.libs.ddpm.coords import coord, export_coord, gen_coord, train_coord

Coord = coord.Coord
"""Base coordinator class."""
TrainCoord = train_coord.TrainCoord
"""Training coordinator class."""
GenCoord = gen_coord.GenCoord
"""Generation coordinator class."""
ExportCoord = export_coord.ExportCoord
"""Exportation coordinator class."""
