#!/bin/sh
# install.sh installs a release archive only when it matches its published
# SHA-256: a tampered archive, or one with no digest, is refused and nothing
# is installed.
#
# Serves a fake release from a local directory and points install.sh at it
# through PDF_OXIDE_RELEASE_BASE / PDF_OXIDE_VERSION.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
SERVER_PID=""
cleanup() {
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
    rm -rf "$WORK"
}
trap cleanup EXIT

VERSION="9.9.9"
case "$(uname -s)" in
    Linux)  PLATFORM="linux" ;;
    Darwin) PLATFORM="macos" ;;
    *) echo "skip: unsupported OS"; exit 0 ;;
esac
case "$(uname -m)" in
    x86_64|amd64)  ARCH="x86_64" ;;
    aarch64|arm64) ARCH="aarch64" ;;
    *) echo "skip: unsupported architecture"; exit 0 ;;
esac
SUFFIX=""
if [ "$PLATFORM" = "linux" ] && [ "$ARCH" = "x86_64" ] \
    && ldd --version 2>&1 | grep -qi musl; then
    SUFFIX="-musl"
fi
NAME="pdf_oxide-${PLATFORM}-${ARCH}${SUFFIX}-${VERSION}.tar.gz"

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# A release directory laid out like GitHub's download URLs.
RELEASE="$WORK/release/v${VERSION}"
mkdir -p "$RELEASE" "$WORK/pkg"
printf '#!/bin/sh\necho fake\n' > "$WORK/pkg/pdf-oxide"
chmod +x "$WORK/pkg/pdf-oxide"
tar czf "$RELEASE/$NAME" -C "$WORK/pkg" pdf-oxide

PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$WORK/release" \
    >/dev/null 2>&1 &
SERVER_PID=$!
i=0
until curl -fs "http://127.0.0.1:$PORT/" >/dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -gt 50 ] && { echo "FAIL: server did not start"; exit 1; }
    sleep 0.1
done

run_install() {
    PDF_OXIDE_RELEASE_BASE="http://127.0.0.1:$PORT" PDF_OXIDE_VERSION="$VERSION" \
        PDF_OXIDE_INSTALL_DIR="$1" sh "$ROOT/install.sh" >/dev/null 2>&1
}

fail=0

# No published digest: refused.
if run_install "$WORK/bin-none"; then
    echo "FAIL: installed an archive with no published SHA-256"; fail=1
fi
[ -e "$WORK/bin-none/pdf-oxide" ] && { echo "FAIL: binary installed without a digest"; fail=1; }

# A digest that does not match: refused.
echo "0000000000000000000000000000000000000000000000000000000000000000  $NAME" \
    > "$RELEASE/$NAME.sha256"
if run_install "$WORK/bin-bad"; then
    echo "FAIL: installed an archive that does not match its SHA-256"; fail=1
fi
[ -e "$WORK/bin-bad/pdf-oxide" ] && { echo "FAIL: mismatched binary installed"; fail=1; }

# The matching digest: installed.
echo "$(sha256 "$RELEASE/$NAME")  $NAME" > "$RELEASE/$NAME.sha256"
if ! run_install "$WORK/bin-good"; then
    echo "FAIL: refused an archive that matches its SHA-256"; fail=1
fi
[ -x "$WORK/bin-good/pdf-oxide" ] || { echo "FAIL: verified binary not installed"; fail=1; }

[ "$fail" -eq 0 ] && echo "ok: install.sh verifies the archive's SHA-256"
exit "$fail"
