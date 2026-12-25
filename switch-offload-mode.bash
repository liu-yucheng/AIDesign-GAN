#!/usr/bin/env bash
# Switch the default training offload mode in the model configurations.
# Usage: ./switch-offload-mode.bash [auto|gpu|cpu|ssd]
# Modes:
#   auto: keep training on the GPU when it fits, then use CPU, then SSD only when needed.
#   gpu:  allow GPU-resident plans only and fail when the workload does not fit.
#   cpu:  allow GPU and CPU plans only.
#   ssd:  allow GPU, CPU, and SSD plans.
# The built-in offloading paths use PyTorch and the standard library only.
# The optional "offload" extra adds psutil for system memory probing and is never required.
set -euo pipefail

script_directory=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
requested_mode=${1:-auto}
case "$requested_mode" in
  auto | gpu | cpu | ssd) ;;
  *)
    printf 'Unknown offload mode: %s\n' "$requested_mode" >&2
    printf 'Usage: %s [auto|gpu|cpu|ssd]\n' "$0" >&2
    exit 2
    ;;
esac

python - "$script_directory" "$requested_mode" <<'PYTHON'
"""Rewrite training.offload_mode in the default and test model configurations."""
import pathlib
import re
import sys

directory = pathlib.Path(sys.argv[1])
mode = sys.argv[2]
configuration_directories = (
    directory / "aid_in_default_configs" / "gan_model",
    directory / "aid_in_default_configs" / "ddpm_model",
    directory / "aid_in_default_configs" / "dit_model",
    directory / "aid_in_default_configs" / "fm_model",
    directory / "aid_in_default_configs" / "test_data" / "gan" / "test_model",
    directory / "aid_in_default_configs" / "test_data" / "ddpm" / "test_model",
    directory / "aid_in_default_configs" / "test_data" / "dit" / "test_model",
    directory / "aid_in_default_configs" / "test_data" / "fm" / "test_model",
)
pattern = re.compile(r'("offload_mode"\s*:\s*)"[^"]*"')
updated = 0

for model_directory in configuration_directories:
    path = model_directory / "coords_config.json"
    if not path.is_file():
        continue
    text = path.read_text(encoding="utf-8")
    replacement = rf'\1"{mode}"'
    if pattern.search(text):
        text = pattern.sub(replacement, text, count=1)
    else:
        lines = text.splitlines()
        output = []
        for line in lines:
            output.append(line)
            if '"aggressive_acceleration"' in line:
                indent = line[: len(line) - len(line.lstrip())]
                output.append(f'{indent}"offload_mode": "{mode}",')
        text = "\n".join(output) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    updated += 1
    print(f"Updated {path}")

if updated == 0:
    raise SystemExit("No coords_config.json files were found to update.")

print(f"Offload mode: {mode}")
print(f"Updated {updated} configuration files.")
PYTHON

printf 'The built-in offloading paths use PyTorch and the standard library only.\n'
printf 'Optional psutil memory probing: uv sync --extra offload (not required; a built-in fallback exists).\n'
