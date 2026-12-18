"""Contexts."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from aidesign_gan.libs.contexts import (
    context,
    export_context,
    gen_context,
    train_context,
)

# Shortcuts
Context = context.Context
TrainContext = train_context.TrainContext
GenContext = gen_context.GenContext
ExportContext = export_context.ExportContext
