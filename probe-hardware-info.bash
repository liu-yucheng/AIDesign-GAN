#!/usr/bin/env bash
# Detect the hardware and select the matching PyTorch wheel index.
# The checked-in files target the CPU-only configuration.
# Usage: ./probe-hardware-info.bash [auto|cpu|cu130|cu128]
set -euo pipefail

script_directory=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
requested_configuration=${1:-auto}

detect_configuration() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf 'cpu\n'
    return
  fi
  local gpu_name
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
  if [[ -z "$gpu_name" ]]; then
    printf 'cpu\n'
    return
  fi
  case "$gpu_name" in
    *A800*) printf 'cu128\n'; return ;;
    *3050*) printf 'cu130\n'; return ;;
  esac
  local cuda_version
  cuda_version=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA UMD Version: \([0-9.]*\).*/\1/p' | head -n 1)
  local major=${cuda_version%%.*}
  if [[ "$major" =~ ^[0-9]+$ ]] && (( major >= 13 )); then
    printf 'cu130\n'
  elif [[ "$major" =~ ^[0-9]+$ ]] && (( major >= 12 )); then
    printf 'cu128\n'
  else
    printf 'cpu\n'
  fi
}

if [[ "$requested_configuration" == "auto" ]]; then
  configuration=$(detect_configuration)
else
  configuration=$requested_configuration
fi

case "$configuration" in
  cpu)
    index_name=pytorch-cpu
    index_url=https://download.pytorch.org/whl/cpu
    ;;
  cu130)
    index_name=pytorch-cu130
    index_url=https://download.pytorch.org/whl/cu130
    ;;
  cu128)
    index_name=pytorch-cu128
    index_url=https://download.pytorch.org/whl/cu128
    ;;
  *)
    printf 'Unknown configuration: %s\n' "$configuration" >&2
    exit 2
    ;;
esac

python - "$script_directory" "$index_name" "$index_url" <<'PYTHON'
"""Rewrite the PyTorch index in pyproject.toml for the detected hardware."""
import sys
from pathlib import Path

directory = Path(sys.argv[1])
index_name = sys.argv[2]
index_url = sys.argv[3]


def update_pyproject(path: Path) -> None:
    """Rewrite the uv source and index sections in a pyproject.toml file."""
    text = path.read_text(encoding="utf-8")
    marker = "[tool.uv.sources]"
    start = text.index(marker)
    include_torchvision = "torchvision" in text[:start]
    include_torchaudio = "torchaudio" in text[:start]
    lines = ["[tool.uv.sources]", f'torch = {{ index = "{index_name}" }}']
    if include_torchvision:
        lines.append(f'torchvision = {{ index = "{index_name}" }}')
    if include_torchaudio:
        lines.append(f'torchaudio = {{ index = "{index_name}" }}')
    lines.extend(
        (
            "",
            "[[tool.uv.index]]",
            f'name = "{index_name}"',
            f'url = "{index_url}"',
            "explicit = true",
        )
    )
    path.write_text(
        text[:start] + "\n".join(lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def update_script(path: Path) -> None:
    """Rewrite the uv source and index comments in a Python script block."""
    text = path.read_text(encoding="utf-8")
    marker = "# [tool.uv.sources]"
    start = text.index(marker)
    end = text.index("# ///", start)
    include_torchvision = "torchvision" in text[:start]
    include_torchaudio = "torchaudio" in text[:start]
    lines = ["# [tool.uv.sources]", f'# torch = {{ index = "{index_name}" }}']
    if include_torchvision:
        lines.append(f'# torchvision = {{ index = "{index_name}" }}')
    if include_torchaudio:
        lines.append(f'# torchaudio = {{ index = "{index_name}" }}')
    lines.extend(
        (
            "#",
            "# [[tool.uv.index]]",
            f'# name = "{index_name}"',
            f'# url = "{index_url}"',
            "# explicit = true",
            "# ///",
        )
    )
    path.write_text(
        text[:start] + "\n".join(lines) + text[end + len("# ///"):],
        encoding="utf-8",
        newline="\n",
    )


pyproject = directory / "pyproject.toml"
if pyproject.is_file():
    update_pyproject(pyproject)
for script in sorted(directory.glob("*.py")):
    if "# [tool.uv.sources]" in script.read_text(encoding="utf-8"):
        update_script(script)
PYTHON

printf 'Configuration: %s\n' "$configuration"
printf 'PyTorch index: %s\n' "$index_url"
printf 'Run "uv lock" and "uv sync" to refresh the lock and the environment.\n'
