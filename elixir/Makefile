# Compile the pdf_oxide NIF (c_src/pdf_oxide_nif.c) into priv/pdf_oxide_nif.so.
# Driven by elixir_make (mix compile). Links the default-feature cdylib.
#
# Inputs (override as needed):
#   PDF_OXIDE_INCLUDE_DIR  dir with pdf_oxide_c/pdf_oxide.h   (default c_src)
#   PDF_OXIDE_LIB_DIR      dir with libpdf_oxide.{so,dylib}   (default ../target/release)
#
# The include default is `c_src`, INSIDE the package, not `../include`.
# `mix hex.build` publishes only the paths in mix.exs's `files:` list, all of
# them relative to this directory, so `../include` resolves to nothing on a
# consumer's machine and `mix compile` died on the reporter's very first step:
#
#   c_src/pdf_oxide_nif.c:11:10: fatal error: 'pdf_oxide_c/pdf_oxide.h' file not found
#
# `c_src/pdf_oxide_c/pdf_oxide.h` is a verbatim copy of the canonical
# `include/pdf_oxide_c/pdf_oxide.h`, written by `make c-header`
# (scripts/sync_c_headers.py) and kept identical by `make c-header-check` in
# CI and by `tests/test_elixir_package_is_self_contained.rs`. It resolves the same way in
# a monorepo checkout and in an extracted Hex package, so both paths now
# compile the same source against the same header.
PDF_OXIDE_INCLUDE_DIR ?= c_src
PDF_OXIDE_LIB_DIR ?= ../target/release

# ERTS headers (erl_nif.h). erl prints the root; include/ lives under it.
ERTS_INCLUDE_DIR ?= $(shell erl -noshell -eval 'io:format("~ts/erts-~ts/include", [code:root_dir(), erlang:system_info(version)])' -s init stop)

PRIV = priv
NIF = $(PRIV)/pdf_oxide_nif.so

CFLAGS ?= -O2 -fPIC -Wall -Wextra
CFLAGS += -I$(ERTS_INCLUDE_DIR) -I$(PDF_OXIDE_INCLUDE_DIR)
LDFLAGS += -L$(PDF_OXIDE_LIB_DIR) -lpdf_oxide

UNAME := $(shell uname)
ifeq ($(UNAME), Darwin)
  SO_FLAGS = -dynamiclib -undefined dynamic_lookup
  LDFLAGS += -Wl,-rpath,$(PDF_OXIDE_LIB_DIR)
else
  SO_FLAGS = -shared
  LDFLAGS += -Wl,-rpath,$(PDF_OXIDE_LIB_DIR)
endif

# The header travels with the package; the cdylib does not, and cannot — a Hex
# package is source, and `libpdf_oxide` is a 100 MB+ per-platform binary. So the
# link step is a real prerequisite, and an earlier report is only half fixed if it fails as a
# raw linker error. Say what is missing and how to get it, before invoking cc.
#
# This is the Dart binding's model (`dart/README.md`: "the native lib is
# provisioned separately by the consumer"), stated out loud rather than left to
# the reader. It is deliberately NOT a download: `php/scripts/download-native-lib.php`
# is the only downloader in the tree, and an earlier report proposes one shared
# release-asset mechanism for the JVM bindings. When that lands this should
# consume it rather than become a third implementation.
LIB_CANDIDATES = $(wildcard $(PDF_OXIDE_LIB_DIR)/libpdf_oxide.so $(PDF_OXIDE_LIB_DIR)/libpdf_oxide.dylib)

all: check-native-lib $(NIF)

check-native-lib:
	@if [ -z "$(LIB_CANDIDATES)" ]; then \
	  echo "pdf_oxide: no libpdf_oxide.so/.dylib in '$(PDF_OXIDE_LIB_DIR)'." >&2; \
	  echo "" >&2; \
	  echo "The Hex package ships the NIF source and the C header; the native" >&2; \
	  echo "library is a per-platform binary and is provisioned separately." >&2; \
	  echo "Either:" >&2; \
	  echo "  * download libpdf_oxide for your platform from" >&2; \
	  echo "    https://github.com/yfedoseev/pdf_oxide/releases and set" >&2; \
	  echo "    PDF_OXIDE_LIB_DIR to the directory holding it, or" >&2; \
	  echo "  * build it from a checkout: cargo build --release, then set" >&2; \
	  echo "    PDF_OXIDE_LIB_DIR=/path/to/pdf_oxide/target/release" >&2; \
	  echo "" >&2; \
	  echo "See README.md, 'Native library prerequisite'." >&2; \
	  exit 1; \
	fi

$(NIF): c_src/pdf_oxide_nif.c
	mkdir -p $(PRIV)
	$(CC) $(CFLAGS) $(SO_FLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -f $(NIF)

.PHONY: all clean check-native-lib
