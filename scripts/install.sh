#!/bin/sh
# Install collaborator from GitHub releases.
#
#   curl -fsSL https://raw.githubusercontent.com/satellitedown/collaborator/main/scripts/install.sh | sh
#
# Environment:
#   COLLABORATOR_VERSION   release tag to install (default: latest)
#   COLLABORATOR_BIN_DIR   install directory (default: ~/.local/bin)
set -eu

REPO="satellitedown/collaborator"
BIN_DIR="${COLLABORATOR_BIN_DIR:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }
die() { printf 'install: %s\n' "$*" >&2; exit 1; }

need() { command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"; }
need uname
need tar
if command -v curl >/dev/null 2>&1; then
  fetch() { curl -fsSL "$1" -o "$2"; }
  fetch_stdout() { curl -fsSL "$1"; }
elif command -v wget >/dev/null 2>&1; then
  fetch() { wget -qO "$2" "$1"; }
  fetch_stdout() { wget -qO- "$1"; }
else
  die "need curl or wget"
fi

os=$(uname -s)
arch=$(uname -m)
case "$os" in
  Linux) os=linux ;;
  Darwin) os=darwin ;;
  *) die "unsupported OS: $os (Linux and macOS are supported)" ;;
esac
case "$arch" in
  x86_64 | amd64) arch=amd64 ;;
  arm64 | aarch64) arch=arm64 ;;
  *) die "unsupported CPU: $arch" ;;
esac

version="${COLLABORATOR_VERSION:-}"
if [ -z "$version" ]; then
  version=$(fetch_stdout "https://api.github.com/repos/$REPO/releases/latest" |
    sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
  [ -n "$version" ] || die "could not determine the latest release of $REPO"
fi

asset="collaborator_${version#v}_${os}_${arch}.tar.gz"
base="https://github.com/$REPO/releases/download/$version"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

say "Downloading collaborator $version ($os/$arch)…"
fetch "$base/$asset" "$tmp/$asset" || die "download failed: $base/$asset"
fetch "$base/checksums.txt" "$tmp/checksums.txt" || die "download failed: checksums.txt"

expected=$(grep " $asset\$" "$tmp/checksums.txt" | cut -d' ' -f1)
[ -n "$expected" ] || die "no checksum for $asset"
if command -v sha256sum >/dev/null 2>&1; then
  actual=$(sha256sum "$tmp/$asset" | cut -d' ' -f1)
else
  actual=$(shasum -a 256 "$tmp/$asset" | cut -d' ' -f1)
fi
[ "$expected" = "$actual" ] || die "checksum mismatch for $asset"

tar -xzf "$tmp/$asset" -C "$tmp"
mkdir -p "$BIN_DIR"
install -m 0755 "$tmp/collaborator" "$BIN_DIR/collaborator" 2>/dev/null ||
  { cp "$tmp/collaborator" "$BIN_DIR/collaborator" && chmod 0755 "$BIN_DIR/collaborator"; }
if [ "$os" = darwin ]; then
  xattr -d com.apple.quarantine "$BIN_DIR/collaborator" 2>/dev/null || true
fi

say "Installed $BIN_DIR/collaborator"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) say "Note: $BIN_DIR is not on your PATH. Add it, e.g.: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
say ""
say "Next: run  collaborator  — it installs the Google Colab tools and walks you through Google sign-in."
say "Optional: collaborator autostart enable   (background service + tray icon at login)"
