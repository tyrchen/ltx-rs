#!/bin/sh
# One-line installer for ltfx (tyrchen/ltx-rs — Apple Silicon macOS 14.0+, M1–M5)
# Usage:
#   curl -fsSL https://tyrchen.github.io/ltx-rs/install.sh | sh
# Optional env vars:
#   LTFX_VERSION=v0.1.0            Install a specific release tag (default: latest)
#   LTFX_INSTALL_DIR=~/.local/bin  Destination directory (default: ~/.local/bin)

set -eu

REPO="tyrchen/ltx-rs"
INSTALL_DIR="${LTFX_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
  echo "error: ltfx requires Apple Silicon macOS (Darwin arm64), detected ${OS} ${ARCH}." >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion 2>/dev/null || echo "14.0")"
MACOS_MAJOR="$(echo "$MACOS_VER" | cut -d. -f1)"
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")"

if [ "${MACOS_MAJOR:-0}" -lt 14 ]; then
  echo "error: ltfx requires macOS 14.0 (Sonoma) or later for Metal 3.1 hardware bfloat, detected macOS ${MACOS_VER}." >&2
  exit 1
fi

EXPECTED_TIER="Metal 3.1 (portable SIMD + native BF16)"
case "$CHIP" in
  *"Apple M5"*|*"Apple M6"*|*"Apple M7"*)
    if [ "${MACOS_MAJOR:-0}" -ge 26 ]; then
      EXPECTED_TIER="Metal 4.0 NAX (mpp::tensor_ops::matmul2d)"
    fi
    ;;
esac

if [ -n "${LTFX_VERSION:-}" ]; then
  TAG="$LTFX_VERSION"
else
  TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "error: failed to resolve latest release tag from GitHub." >&2
    exit 1
  fi
fi

PKG="ltfx-${TAG}-aarch64-apple-darwin"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TAR_URL="${BASE_URL}/${PKG}.tar.gz"
SHA_URL="${BASE_URL}/${PKG}.tar.gz.sha256"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Detected : ${CHIP}, macOS ${MACOS_VER}"
echo "Metal    : ${EXPECTED_TIER} (embedded in single universal binary)"
echo "Fetching : ltfx ${TAG} (${PKG}.tar.gz)..."
curl -fL --progress-bar "$TAR_URL" -o "${TMP_DIR}/${PKG}.tar.gz"
curl -fsSL "$SHA_URL" -o "${TMP_DIR}/${PKG}.tar.gz.sha256"

echo "Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && shasum -a 256 -c "${PKG}.tar.gz.sha256")

echo "Installing to ${INSTALL_DIR}..."
mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${PKG}.tar.gz" -C "$TMP_DIR"

cp "${TMP_DIR}/${PKG}/ltfx" "${INSTALL_DIR}/ltfx"
chmod +x "${INSTALL_DIR}/ltfx"
xattr -dr com.apple.quarantine "${INSTALL_DIR}/ltfx" 2>/dev/null || true

if command -v codesign >/dev/null 2>&1; then
  codesign --verify --deep --strict "${INSTALL_DIR}/ltfx" >/dev/null 2>&1 \
    && echo "Verified Apple Developer ID code signature." \
    || echo "note: signature verification skipped or unsigned build."
fi

echo ""
echo "Installed: $("${INSTALL_DIR}/ltfx" --version)"
echo "Location : ${INSTALL_DIR}/ltfx"
echo ""
"${INSTALL_DIR}/ltfx" info || true

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo ""
  echo "Note: 'ffmpeg' was not found in PATH (required for VideoToolbox MP4 muxing)."
  echo "  Install via Homebrew: brew install ffmpeg"
fi

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH if not already present:"
    echo "  # zsh / bash:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    echo "  # nushell:"
    echo "  \$env.PATH = (\$env.PATH | prepend \"${INSTALL_DIR}\")"
    ;;
esac

echo ""
echo "Quick start (accept Lightricks/LTX-2.5 license on Hugging Face and set HF_TOKEN):"
echo "  ltfx download"
echo "  ltfx serve                                  # Web Studio at http://127.0.0.1:8787"
echo "  ltfx generate --preset balanced --frames 49 -p \"A misty bamboo forest at sunrise\" -o bamboo.mp4"
