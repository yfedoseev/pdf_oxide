#!/bin/sh
# Universal installer for pdf-oxide CLI
# Usage: curl -fsSL https://oxide.fyi/install.sh | sh
set -eu

REPO="yfedoseev/pdf_oxide"
BINARY_NAME="pdf-oxide"
INSTALL_DIR="${PDF_OXIDE_INSTALL_DIR:-$HOME/.local/bin}"
# Where release archives are downloaded from, and which version; both for
# mirrors and tests. The version defaults to the latest release.
RELEASE_BASE="${PDF_OXIDE_RELEASE_BASE:-https://github.com/${REPO}/releases/download}"
VERSION="${PDF_OXIDE_VERSION:-}"

info() { printf '  \033[1;34m>\033[0m %s\n' "$*"; }
error() { printf '  \033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

detect_platform() {
    OS="$(uname -s)"
    ARCH="$(uname -m)"

    case "$OS" in
        Linux)  PLATFORM="linux" ;;
        Darwin) PLATFORM="macos" ;;
        *)      error "Unsupported OS: $OS" ;;
    esac

    case "$ARCH" in
        x86_64|amd64)  ARCH_NAME="x86_64" ;;
        aarch64|arm64) ARCH_NAME="aarch64" ;;
        *)             error "Unsupported architecture: $ARCH" ;;
    esac

    # Detect musl vs glibc on Linux
    MUSL_SUFFIX=""
    if [ "$PLATFORM" = "linux" ] && [ "$ARCH_NAME" = "x86_64" ]; then
        if command -v ldd >/dev/null 2>&1; then
            if ldd --version 2>&1 | grep -qi musl; then
                MUSL_SUFFIX="-musl"
            fi
        elif ls /lib/ld-musl-* >/dev/null 2>&1; then
            MUSL_SUFFIX="-musl"
        fi
    fi

    ARTIFACT="pdf_oxide-${PLATFORM}-${ARCH_NAME}${MUSL_SUFFIX}"
}

get_latest_version() {
    [ -n "$VERSION" ] && return 0
    if command -v curl >/dev/null 2>&1; then
        VERSION=$(curl --proto '=https' -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
            | grep '"tag_name"' | head -1 | sed 's/.*"v\(.*\)".*/\1/')
    elif command -v wget >/dev/null 2>&1; then
        VERSION=$(wget -qO- "https://api.github.com/repos/${REPO}/releases/latest" \
            | grep '"tag_name"' | head -1 | sed 's/.*"v\(.*\)".*/\1/')
    else
        error "Neither curl nor wget found. Please install one of them."
    fi

    if [ -z "$VERSION" ]; then
        error "Could not determine latest version. Check https://github.com/${REPO}/releases"
    fi
}

fetch() {
    if command -v curl >/dev/null 2>&1; then
        # An https download is not redirected to anything else. A mirror named
        # by PDF_OXIDE_RELEASE_BASE may use another protocol.
        case "$1" in
            https://*) curl --proto '=https' -fsSL "$1" -o "$2" ;;
            *)         curl -fsSL "$1" -o "$2" ;;
        esac
    else
        wget -qO "$2" "$1"
    fi
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d' ' -f1
    else
        error "Neither sha256sum nor shasum found; cannot verify the download."
    fi
}

download_and_install() {
    URL="${RELEASE_BASE}/v${VERSION}/${ARTIFACT}-${VERSION}.tar.gz"
    TMPDIR=$(mktemp -d)
    trap 'rm -rf "$TMPDIR"' EXIT

    info "Downloading pdf-oxide v${VERSION} for ${PLATFORM} ${ARCH_NAME}${MUSL_SUFFIX}..."

    fetch "$URL" "$TMPDIR/archive.tar.gz" || error "Download failed: $URL"
    fetch "$URL.sha256" "$TMPDIR/archive.tar.gz.sha256" \
        || error "No published SHA-256 for this archive: $URL.sha256"

    # The release publishes "<sha256>  <file>" next to each archive.
    EXPECTED=$(cut -d' ' -f1 < "$TMPDIR/archive.tar.gz.sha256")
    ACTUAL=$(sha256_of "$TMPDIR/archive.tar.gz")
    if [ "$EXPECTED" != "$ACTUAL" ]; then
        error "SHA-256 mismatch for $URL (expected $EXPECTED, got $ACTUAL)"
    fi
    info "Verified SHA-256 ${ACTUAL}"

    info "Extracting..."
    tar xzf "$TMPDIR/archive.tar.gz" -C "$TMPDIR"

    if [ ! -f "$TMPDIR/${BINARY_NAME}" ]; then
        error "Binary '${BINARY_NAME}' not found in archive"
    fi

    info "Installing to ${INSTALL_DIR}..."
    mkdir -p "$INSTALL_DIR"
    mv "$TMPDIR/${BINARY_NAME}" "$INSTALL_DIR/${BINARY_NAME}"
    chmod +x "$INSTALL_DIR/${BINARY_NAME}"

}

check_path() {
    case ":$PATH:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            info ""
            info "Add ${INSTALL_DIR} to your PATH:"
            info "  export PATH=\"${INSTALL_DIR}:\$PATH\""
            info ""
            info "To make it permanent, add the above line to your shell profile (~/.bashrc, ~/.zshrc, etc.)"
            ;;
    esac
}

main() {
    info "pdf-oxide installer"
    info ""

    detect_platform
    get_latest_version

    download_and_install

    info ""
    info "Successfully installed ${BINARY_NAME} v${VERSION} to ${INSTALL_DIR}/${BINARY_NAME}"

    check_path

    info ""
    info "Run '${BINARY_NAME} --help' to get started."
}

main
