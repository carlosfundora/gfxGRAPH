#!/usr/bin/env bash
# Publisher: Carlos Fundora · GitHub: @carlosfundora · MIT
# CI step: Verify version synchronization between __init__.py and pyproject.toml
set -euo pipefail
cd "$(dirname "$0")/.."

# Detect python binary
PYTHON_BIN="${VIRTUAL_ENV:-.venv}/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

echo "[ci] Checking version synchronization..."
"$PYTHON_BIN" - <<'PY'
import pathlib, re, tomllib

root = pathlib.Path(".")
root_version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
root_init = (root / "python/gfxgraph/__init__.py").read_text()
root_init_version = re.search(r'__version__\s*=\s*"([^"]+)"', root_init).group(1)
assert root_init_version == root_version, (
    f"root version drift: __version__={root_init_version!r} != pyproject={root_version!r}"
)

cmake = (root / "CMakeLists.txt").read_text()
native_api_version = re.search(r'project\(gfxGRAPH\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)', cmake, re.S).group(1)
header = (root / "include/hipgraph_bridge.h").read_text()
header_version = ".".join(
    re.search(rf'#define\s+HGB_VERSION_{part}\s+(\d+)', header).group(1)
    for part in ("MAJOR", "MINOR", "PATCH")
)
native_project_version = tomllib.loads((root / "native/pyproject.toml").read_text())["project"]["version"]
native_init = (root / "native/gfxgraph_native/__init__.py").read_text()
native_init_version = re.search(r'__version__\s*=\s*"([^"]+)"', native_init).group(1)
bridge_project_version = tomllib.loads((root / "python/pyproject.toml").read_text())["project"]["version"]
bridge_init = (root / "python/hipgraph_bridge/__init__.py").read_text()
bridge_init_version = re.search(r'__version__\s*=\s*"([^"]+)"', bridge_init).group(1)

native_versions = {
    "CMake native API": native_api_version,
    "C header ABI": header_version,
    "native wheel": native_project_version,
    "native wheel __version__": native_init_version,
    "bridge project": bridge_project_version,
    "bridge __version__": bridge_init_version,
}
assert len(set(native_versions.values())) == 1, f"native/bridge version drift: {native_versions}"
print(f"[ci] Root package version-sync passed: {root_version}")
print(f"[ci] Native/bridge version-sync passed: {native_api_version}")
PY
