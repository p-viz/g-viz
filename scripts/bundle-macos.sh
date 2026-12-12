#!/usr/bin/env bash
set -euo pipefail

# Assemble a self-contained, distributable macOS g-viz.app bundle suitable for
# Finder launching (no Terminal window) and installation in /Applications.
#
# Usage:
#   ./scripts/bundle-macos.sh                 # builds --release -> dist/g-viz.app
#   ./scripts/bundle-macos.sh --profile debug # builds debug     -> dist/g-viz.app
#   ./scripts/bundle-macos.sh --out /path/to/g-viz.app

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="release"
OUT_APP="${REPO_ROOT}/dist/g-viz.app"
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE="${2:?missing profile argument}"
            shift 2
            ;;
        --out)
            OUT_APP="${2:?missing output path}"
            shift 2
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "scripts/bundle-macos.sh must be run on macOS" >&2
    exit 1
fi

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    if [[ "${PROFILE}" == "release" ]]; then
        cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release --bin g-viz
    else
        cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --bin g-viz
    fi
fi

TARGET_DIR="${REPO_ROOT}/target/${PROFILE}"
BIN_PATH="${TARGET_DIR}/g-viz"
SDL_DYLIB="${TARGET_DIR}/libSDL3.0.dylib"
ICNS_PATH="${TARGET_DIR}/g-viz.icns"
DEV_PLIST="${TARGET_DIR}/g-viz.app/Contents/Info.plist"

for req in "${BIN_PATH}" "${SDL_DYLIB}" "${ICNS_PATH}" "${DEV_PLIST}"; do
    if [[ ! -f "${req}" ]]; then
        echo "Missing build artifact: ${req}" >&2
        exit 1
    fi
done

rm -rf "${OUT_APP}"
mkdir -p \
    "${OUT_APP}/Contents/MacOS" \
    "${OUT_APP}/Contents/Frameworks" \
    "${OUT_APP}/Contents/Resources"

cp "${BIN_PATH}" "${OUT_APP}/Contents/MacOS/g-viz"
cp "${SDL_DYLIB}" "${OUT_APP}/Contents/Frameworks/libSDL3.0.dylib"
cp "${ICNS_PATH}" "${OUT_APP}/Contents/Resources/g-viz.icns"
cp "${DEV_PLIST}" "${OUT_APP}/Contents/Info.plist"
chmod +x "${OUT_APP}/Contents/MacOS/g-viz"

# Ad-hoc sign so Gatekeeper/TCC recognize the bundle cleanly on Apple Silicon.
if command -v codesign >/dev/null 2>&1; then
    codesign --force --deep --sign - "${OUT_APP}"
fi

echo "Bundled standalone app: ${OUT_APP}"
