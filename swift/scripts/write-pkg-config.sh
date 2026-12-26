#!/usr/bin/env bash
# Writes pdf_oxide.pc, the pkg-config file the Swift package finds the native
# library and the C header through.
#
#   swift/scripts/write-pkg-config.sh LIB_DIR INCLUDE_DIR OUT_DIR [VERSION]
#
# LIB_DIR holds libpdf_oxide (.dylib / .so), INCLUDE_DIR holds
# pdf_oxide_c/pdf_oxide.h. Then build with PKG_CONFIG_PATH=OUT_DIR.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $0 LIB_DIR INCLUDE_DIR OUT_DIR [VERSION]" >&2
  exit 2
fi

abs() { (cd "$1" && pwd); }
lib_dir="$(abs "$1")"
include_dir="$(abs "$2")"
mkdir -p "$3"
out_dir="$(abs "$3")"
version="${4:-0.3.83}"

if [ ! -f "$include_dir/pdf_oxide_c/pdf_oxide.h" ]; then
  echo "error: $include_dir/pdf_oxide_c/pdf_oxide.h not found" >&2
  exit 1
fi
if ! ls "$lib_dir"/libpdf_oxide.* >/dev/null 2>&1; then
  echo "error: no libpdf_oxide in $lib_dir" >&2
  exit 1
fi

cat > "$out_dir/pdf_oxide.pc" <<PC
libdir=$lib_dir
includedir=$include_dir

Name: pdf_oxide
Description: pdf_oxide C ABI
Version: $version
Cflags: -I\${includedir}
Libs: -L\${libdir} -lpdf_oxide
PC
echo "$out_dir/pdf_oxide.pc"
