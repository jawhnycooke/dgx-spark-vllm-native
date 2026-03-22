#!/usr/bin/env bash
# Download prebuilt vLLM + FlashInfer wheels for DGX Spark (aarch64/cu132)
#
# Primary source:  https://github.com/eugr/spark-vllm-docker/releases (nightly)
# Fallback mirror: https://github.com/jawhnycooke/dgx-spark-vllm-native/releases (pinned)
#
# These wheels are rebuilt nightly by eugr and tested on DGX Spark hardware.
# If eugr's repo is unavailable, the script falls back to our mirrored copy.
#
# Run this script ON the DGX Spark (or any aarch64 machine).
#
# Usage:
#   bash download-wheels.sh                    # default: ~/vllm-native/wheels
#   bash download-wheels.sh /path/to/wheels    # custom directory
#   MIRROR_REPO=myorg/myrepo bash download-wheels.sh  # custom fallback

set -euo pipefail

WHEELS_DIR="${1:-$HOME/vllm-native/wheels}"

# Primary: eugr's nightly builds (latest)
PRIMARY_REPO="eugr/spark-vllm-docker"
PRIMARY_FLASHINFER_TAG="prebuilt-flashinfer-current"
PRIMARY_VLLM_TAG="prebuilt-vllm-current"

# Fallback: our mirrored release (pinned, known-good)
FALLBACK_REPO="${MIRROR_REPO:-jawhnycooke/dgx-spark-vllm-native}"
FALLBACK_TAG="prebuilt-wheels"

mkdir -p "$WHEELS_DIR"
cd "$WHEELS_DIR"

# Fetch .whl download URLs from a GitHub release
get_wheel_urls() {
  local repo="$1"
  local tag="$2"
  curl -sL --max-time 10 \
    "https://api.github.com/repos/$repo/releases/tags/$tag" 2>/dev/null \
    | grep -o '"browser_download_url": *"[^"]*\.whl"' \
    | sed 's/"browser_download_url": *"//;s/"$//'
}

# Download wheels from a list of URLs, return success/failure
download_wheels() {
  local label="$1"
  shift
  local urls=("$@")
  local count=0

  if [ ${#urls[@]} -eq 0 ]; then
    return 1
  fi

  for url in "${urls[@]}"; do
    local filename
    filename=$(basename "$url")
    echo "  Downloading: $filename"
    if curl -fLO --max-time 300 "$url"; then
      count=$((count + 1))
    else
      echo "  FAILED: $filename"
      return 1
    fi
  done

  if [ $count -eq 0 ]; then
    return 1
  fi

  echo "  ($count wheels from $label)"
  return 0
}

echo "Downloading wheels to: $WHEELS_DIR"
echo ""

# ── FlashInfer ──────────────────────────────────────────────────────────

echo "=== FlashInfer wheels ==="

# Try primary
mapfile -t fi_urls < <(get_wheel_urls "$PRIMARY_REPO" "$PRIMARY_FLASHINFER_TAG")

if [ ${#fi_urls[@]} -gt 0 ] && download_wheels "$PRIMARY_REPO" "${fi_urls[@]}"; then
  echo ""
else
  echo "  Primary source unavailable, trying fallback mirror..."
  mapfile -t fi_urls < <(get_wheel_urls "$FALLBACK_REPO" "$FALLBACK_TAG" | grep -i flashinfer)
  if [ ${#fi_urls[@]} -gt 0 ] && download_wheels "$FALLBACK_REPO" "${fi_urls[@]}"; then
    echo ""
  else
    echo ""
    echo "ERROR: Could not download FlashInfer wheels from any source."
    echo "  Primary: https://github.com/$PRIMARY_REPO/releases/tag/$PRIMARY_FLASHINFER_TAG"
    echo "  Fallback: https://github.com/$FALLBACK_REPO/releases/tag/$FALLBACK_TAG"
    exit 1
  fi
fi

# ── vLLM ────────────────────────────────────────────────────────────────

echo "=== vLLM wheel ==="

# Try primary
mapfile -t vllm_urls < <(get_wheel_urls "$PRIMARY_REPO" "$PRIMARY_VLLM_TAG")

if [ ${#vllm_urls[@]} -gt 0 ] && download_wheels "$PRIMARY_REPO" "${vllm_urls[@]}"; then
  echo ""
else
  echo "  Primary source unavailable, trying fallback mirror..."
  mapfile -t vllm_urls < <(get_wheel_urls "$FALLBACK_REPO" "$FALLBACK_TAG" | grep -i vllm)
  if [ ${#vllm_urls[@]} -gt 0 ] && download_wheels "$FALLBACK_REPO" "${vllm_urls[@]}"; then
    echo ""
  else
    echo ""
    echo "ERROR: Could not download vLLM wheel from any source."
    echo "  Primary: https://github.com/$PRIMARY_REPO/releases/tag/$PRIMARY_VLLM_TAG"
    echo "  Fallback: https://github.com/$FALLBACK_REPO/releases/tag/$FALLBACK_TAG"
    exit 1
  fi
fi

# ── Summary ─────────────────────────────────────────────────────────────

echo "=== Downloaded wheels ==="
ls -lh "$WHEELS_DIR"/*.whl

echo ""
echo "Install with:"
echo "  source ~/vllm-native/bin/activate"
echo "  uv pip install $WHEELS_DIR/*.whl"
