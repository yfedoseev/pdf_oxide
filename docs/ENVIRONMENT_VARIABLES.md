# Environment variables

<!-- Rendered from docs/environment-variables.json by
     scripts/check_env_registry.py --write; edit the JSON, not this file. -->

Every environment variable the pdf_oxide code reads: the library, the bindings and their installers and builds, the tests, and the repository's scripts. `supported` variables are the project's own; `external` ones are defined by another tool or the operating system and listed so that every read is accounted for; a `deprecated` name still works when its replacement is unset, warns once, and names its replacement; when both are set to different values the new name wins and the warning names both. scripts/check_env_registry.py fails when code reads a variable missing here.

## How a binding finds the native library

A binding that loads the pdf_oxide native library at run time looks for it in one order: (1) `PDF_OXIDE_LIB_PATH`, the library file itself — set to a file that does not exist, or to a directory, loading fails naming it instead of falling back; (2) `PDF_OXIDE_LIB_DIR`, a directory holding the library under its platform name (a directory without it is passed over); (3) the copy the package installed or bundles; (4) the build of a source checkout: PHP, Ruby, Dart and Julia look in `target/release` at the repository root the package sits in, never relative to the current directory; (5) the system loader's search path. Whichever it finds, the loader then compares the library's `pdf_oxide_version()` with its own version and fails naming both when they differ. Because the C++, Elixir, Objective-C, R and Zig builds read the same two variables, a shell that exports them for a development build makes these loaders use that build too. Each loader below reads the two variables in that order, which scripts/check_env_registry.py checks.

| Binding | Loader |
|---|---|
| C# | `csharp/PdfOxide/Internal/NativeLibraryLoader.cs` |
| Dart | `dart/lib/pdf_oxide.dart` |
| Go (purego, `CGO_ENABLED=0`) | `go/pdf_oxide_purego.go` |
| Julia | `julia/src/PdfOxide.jl` |
| PHP | `php/src/FFI/NativeLibrary.php` |
| Ruby | `ruby/lib/pdf_oxide/ffi/library.rb` |

The other bindings do not load the library at run time by name. Python and Node.js ship it inside their extension module, and WASM is the library compiled to WebAssembly. Java, Kotlin, Scala and Clojure load the JNI library `pdf_oxide_jni` (Java: system property `fyi.oxide.pdf.lib.path`; the Kotlin, Scala and Clojure builds: `PDF_OXIDE_JNI_LIB`). Go with cgo, C++, Elixir, Objective-C, R, Swift and Zig link against the library when they are built: the Elixir and Objective-C Makefiles and R's `configure` read `PDF_OXIDE_LIB_DIR` and `PDF_OXIDE_INCLUDE_DIR`, CMake and `zig build` take options of the same names (`-DPDF_OXIDE_LIB_DIR=...`), Swift reads `pdf_oxide.pc` (written by `swift/scripts/write-pkg-config.sh`), and Go's installer writes the cgo flags; at run time the system loader finds the library.

## Read by the library or a binding at run time

### `CI`

CLI: set, output is not coloured.

- Default: unset
- Read by: `pdf_oxide_cli/src/cli/colors.rs`

### `COLORTERM`

CLI: `truecolor` or `24bit` enables 24-bit colour.

- Default: unset
- Read by: `pdf_oxide_cli/src/cli/colors.rs`

### `NAPI_DEV`

Node: set, the loader falls back to a locally built addon (`build/Release`).

- Default: unset
- Read by: `js/src/native-loader.ts`

### `NODE_ENV`

Node: `development` lets the loader fall back to a locally built addon (`build/Release`).

- Default: unset
- Read by: `js/src/native-loader.ts`

### `NO_COLOR`

CLI: set, output is not coloured (https://no-color.org).

- Default: unset
- Read by: `pdf_oxide_cli/src/cli/colors.rs`

### `ORT_DYLIB_PATH`

Path of the ONNX Runtime shared library loaded by the native-ONNX OCR backend (`ocr` feature). The Python package sets it to the copy it bundles when it is unset.

- Default: unset: the backend reports that ONNX Runtime is unavailable
- Read by: `go/ocr_unclip_verify_test.go`, `python/pdf_oxide/__init__.py`, `src/ocr/backend.rs`

### `PDF_OXIDE_CDYLIB_PATH` (deprecated: use `PDF_OXIDE_LIB_PATH`)

Former name of `PDF_OXIDE_LIB_PATH` in the PHP and Ruby loaders and the Ruby gem packaging task. Read only when `PDF_OXIDE_LIB_PATH` is unset, with a deprecation warning; when both are set and differ, `PDF_OXIDE_LIB_PATH` wins and the warning names both.

- Default: unset
- Read by: `php/src/FFI/NativeLibrary.php`, `ruby/lib/pdf_oxide/ffi/library.rb`, `ruby/spec/native_library_lookup_spec.rb`

### `PDF_OXIDE_LIB_DIR`

Directory holding the pdf_oxide native library. A runtime loader looks there second, after `PDF_OXIDE_LIB_PATH`; a binding built against the C header (C++, Elixir, Objective-C, R, Swift, Zig) links against the library in it.

- Default: unset (each build names its default, normally `../target/release`)
- Read by: `.github/actions/test-cpp/action.yml`, `.github/actions/test-elixir/action.yml`, `.github/actions/test-julia/action.yml`, `.github/actions/test-objc/action.yml`, `.github/actions/test-r/action.yml`, `.github/actions/test-swift/action.yml`, `.github/actions/test-zig/action.yml`, `.github/workflows/bindings.yml`, `csharp/PdfOxide/Internal/NativeLibraryLoader.cs`, `dart/lib/pdf_oxide.dart`, `dart/test/native_install_test.dart`, `elixir/Makefile`, `go/native_library_lookup_purego_test.go`, `go/pdf_oxide_purego.go`, `julia/src/PdfOxide.jl`, `julia/test/native_install.jl`, `objc/Makefile`, `php/src/FFI/NativeLibrary.php`, `php/tests/bootstrap.php`, `r/configure`, `r/configure.win`, `ruby/lib/pdf_oxide/ffi/library.rb`, `ruby/spec/native_library_lookup_spec.rb`

### `PDF_OXIDE_LIB_PATH`

Full path of the pdf_oxide native library (`libpdf_oxide.so`, `.dylib`, `pdf_oxide.dll`) a binding loads at run time. Checked first; set to a file that does not exist it is an error, not a fallback.

- Default: unset
- Read by: `csharp/PdfOxide/Internal/NativeLibraryLoader.cs`, `dart/lib/pdf_oxide.dart`, `dart/test/list_reads_match_the_per_field_getters_test.dart`, `dart/test/native_install_test.dart`, `go/a_wrong_password_is_refused_test.go`, `go/pdf_oxide_purego.go`, `go/pdf_oxide_purego_test.go`, `go/signing_into_an_existing_signature_field_test.go`, `julia/src/PdfOxide.jl`, `julia/test/native_install.jl`, `php/src/FFI/NativeLibrary.php`, `php/tests/bootstrap.php`, `ruby/lib/pdf_oxide/ffi/library.rb`, `ruby/spec/native_library_lookup_spec.rb`

### `PDF_OXIDE_MAX_DECOMPRESS_MB`

Upper bound, in MiB, on the bytes one compressed stream may decode to; a stream that would decode past it fails instead of exhausting memory.

- Default: 256 MiB (`DEFAULT_MAX_DECOMPRESSED_BYTES`); `0` or a value that is not a whole number logs a warning and keeps the default
- Read by: `src/decoders/flate.rs`

### `PDF_OXIDE_MODEL_DIR`

Directory holding the OCR and layout model files.

- Default: `<cache>/pdf_oxide/models`, where `<cache>` is `XDG_CACHE_HOME`, else `~/.cache` (`%LOCALAPPDATA%` on Windows)
- Read by: `elixir/test/pdf_oxide_test.exs`, `src/extractors/auto.rs`, `src/ocr/backend.rs`, `tests/test_ocr.rs`

## Read by an installer or a package's download step

### `PDF_OXIDE_AUTO_DOWNLOAD` (deprecated: use `PDF_OXIDE_SKIP_DOWNLOAD`)

Former PHP switch: `0` stopped only the first-use download. `PDF_OXIDE_SKIP_DOWNLOAD=1` now stops both the install-time and the first-use download; `PDF_OXIDE_AUTO_DOWNLOAD=0` is still read when `PDF_OXIDE_SKIP_DOWNLOAD` is unset, with a deprecation notice.

- Default: unset
- Read by: `php/src/FFI/NativeLibrary.php`

### `PDF_OXIDE_CACHE_DIR`

Root of the per-user cache the Dart and Julia installers put the native library in.

- Default: Dart: the platform cache directory; Julia: `<depot>/pdf_oxide`
- Read by: `dart/lib/src/native_install.dart`, `julia/src/install.jl`

### `PDF_OXIDE_INSTALL_DIR`

Directory `install.sh` / `install.ps1` put the CLI binary in.

- Default: `~/.local/bin` (Windows: `%LOCALAPPDATA%\pdf_oxide\bin`)
- Read by: `install.ps1`, `install.sh`

### `PDF_OXIDE_NATIVE_BASE_URL`

Base URL of the release assets a package installer downloads the native library from (a mirror).

- Default: the project's GitHub release download URL
- Read by: `dart/lib/src/native_install.dart`, `julia/src/install.jl`, `php/scripts/download-native-lib.php`

### `PDF_OXIDE_NATIVE_VERSION`

PHP installer: the release version of the native library to download.

- Default: the package version
- Read by: `php/scripts/download-native-lib.php`

### `PDF_OXIDE_RELEASE_BASE`

Base URL `install.sh` / `install.ps1` download release assets from.

- Default: the project's GitHub release download URL
- Read by: `install.ps1`, `install.sh`

### `PDF_OXIDE_SKIP_DOWNLOAD`

`1` stops a package from downloading the native library: the install step (PHP Composer plugin and script, Julia `Pkg.build`) and PHP's first-use download. You provide the library (`PDF_OXIDE_LIB_PATH` or `PDF_OXIDE_LIB_DIR`).

- Default: downloads
- Read by: `julia/deps/build.jl`, `php/scripts/download-native-lib.php`, `php/src/FFI/NativeLibrary.php`

### `PDF_OXIDE_VERSION`

Release `install.sh` / `install.ps1` install.

- Default: the latest release
- Read by: `install.ps1`, `install.sh`

## Read when a binding is built

### `PDF_OXIDE_CARGO_TARGET`

R `configure`: a Cargo target triple to build the bundled library for.

- Default: the host
- Read by: `r/configure`, `r/configure.win`

### `PDF_OXIDE_FEATURES`

R `configure`: the Cargo features the bundled library is built with.

- Default: `rendering,signatures,barcodes,tsa-client,system-fonts`
- Read by: `r/configure`

### `PDF_OXIDE_GEM_PLATFORM`

Ruby: build a platform gem for this platform, carrying the native library.

- Default: unset: the pure-Ruby gem
- Read by: `ruby/pdf_oxide.gemspec`

### `PDF_OXIDE_INCLUDE_DIR`

Directory holding `pdf_oxide_c/pdf_oxide.h`, for bindings compiled against the C header.

- Default: unset (each build names its default, normally `../include`)
- Read by: `.github/actions/test-cpp/action.yml`, `.github/actions/test-objc/action.yml`, `.github/actions/test-swift/action.yml`, `.github/actions/test-zig/action.yml`, `.github/workflows/bindings.yml`, `elixir/Makefile`, `objc/Makefile`, `r/configure`

### `PDF_OXIDE_JNI_LIB`

Full path of the JNI library (`libpdf_oxide_jni`) the Kotlin, Scala and Clojure builds load in their tests. The Java package itself reads the system property `fyi.oxide.pdf.lib.path` instead.

- Default: `../target/release/libpdf_oxide_jni.so`
- Read by: `.github/actions/test-clojure/action.yml`, `.github/actions/test-kotlin/action.yml`, `.github/actions/test-scala/action.yml`, `kotlin/build.gradle.kts`, `scala/build.sbt`

### `PDF_OXIDE_RSRC`

R `configure`: a local copy of the Rust source bundle, used instead of downloading it.

- Default: downloads the bundle
- Read by: `r/configure`

## Read by tests

### `CGO_ENABLED`

Go tests: `0` selects the purego backend, which needs `PDF_OXIDE_LIB_PATH`.

- Default: Go's default
- Read by: `go/a_wrong_password_is_refused_test.go`, `go/signing_into_an_existing_signature_field_test.go`

### `COVERAGE_LCOV`

Ruby specs: `1` writes an LCOV coverage report.

- Default: unset
- Read by: `ruby/spec/spec_helper.rb`

### `PDF_OXIDE_CORPUS`

Root(s) of the private PDF corpus, separated like `PATH` (`:`; `;` on Windows). Rust and Python corpus tests look documents up by file name under every root; a script that needs one root uses the first; a script that reports per corpus names each root by its last path component.

- Default: unset: corpus tests fail with a message naming the variable (they are ignored unless the `corpus-tests` feature is on)
- Read by: `scripts/corpus_env.py`, `scripts/corpus_env.sh`, `tests/common/corpus.rs`, `tests/test_corpus_extraction_quality.rs`, `tests/test_editor_api_regression.rs`, `tests/test_icc_cmyk_conversion.rs`, `tests/test_no_absolute_fixture_paths.rs`, `tests/test_spatial_filter_and_font_stats.rs`, `tools/probes/analyze_office_conversion.rs`

### `PDF_OXIDE_CORPUS_FILE` (deprecated: use `PDF_OXIDE_CORPUS`)

Former full path of the one mixed body-and-figure PDF a span-exclusion test reads; the test now looks the document up under `PDF_OXIDE_CORPUS`. Read first when set, with a warning.

- Default: unset
- Read by: `tests/test_spatial_filter_and_font_stats.rs`

### `PDF_OXIDE_ORACLES_REQUIRED`

`1` makes a test whose external checking tool (an oracle) is missing fail instead of skip.

- Default: unset: a missing oracle skips with a printed reason
- Read by: `tests/common/oracles.rs`

### `PDF_OXIDE_REGENERATE_FIXTURES`

Set to rewrite the binding fixtures from their generators instead of checking them.

- Default: unset: check
- Read by: `tests/test_binding_fixtures_match_their_generators.rs`

### `PDF_OXIDE_TSA_URL`

Java integration test: a time-stamp authority URL to sign against.

- Default: unset: the test is skipped
- Read by: `java/src/test/java/fyi/oxide/pdf/PdfSignerSignIntegrationTest.java`

## Read by the repository's scripts, examples and probes

### `DEBUG_DATES`

Office-conversion probe: print the date fields it parses.

- Default: unset
- Read by: `tools/probes/analyze_office_conversion.rs`

### `DUMP_OPEN`

`dump_corpus` example: `path` opens each document from its path instead of from bytes.

- Default: from bytes
- Read by: `examples/dump_corpus.rs`

### `DUMP_SPANS`

`dump_text` example: also print the spans.

- Default: unset
- Read by: `examples/dump_text.rs`

### `DUMP_SURFACES`

`dump_corpus` example: comma-separated outputs to write.

- Default: `text,md,html`
- Read by: `examples/dump_corpus.rs`

### `GITHUB_OUTPUT`

Set by GitHub Actions: the file a step writes its outputs to. The question whether a macOS job passed earlier in the run is answered there.

- Default: none; the script stops without it
- Read by: `scripts/already_published.py`, `scripts/passed_earlier.py`

### `GITHUB_RUN_ATTEMPT`

Set by GitHub Actions: which attempt of the workflow run this is. Attempts before it are looked at for a macOS job that passed.

- Default: none; the job counts as not passed
- Read by: `scripts/passed_earlier.py`

### `GITHUB_RUN_ID`

Set by GitHub Actions: the workflow run whose earlier attempts are looked at.

- Default: none; the job counts as not passed
- Read by: `scripts/passed_earlier.py`

### `GITHUB_STEP_SUMMARY`

Set by GitHub Actions: the file a step appends Markdown to for the run summary. The public-corpus compare writes its report there as well as to stdout.

- Default: unset outside GitHub Actions (no summary is written)
- Read by: `scripts/public_corpus.py`, `scripts/run_mutants.py`

### `N`

`dump_text` example: how many spans to print.

- Default: all
- Read by: `examples/dump_text.rs`

### `NO_IMAGES`

HTML and Markdown examples: leave images out.

- Default: unset: images included
- Read by: `examples/extract_html_simple.rs`, `examples/extract_markdown_simple.rs`

### `OCR_DET_MODEL`

Python OCR example: the detection model file.

- Default: `det.onnx`
- Read by: `examples/python/09-new-features/ocr_scanned_pdf/main.py`

### `OCR_DICT`

Python OCR example: the recognition dictionary file.

- Default: `en_dict.txt`
- Read by: `examples/python/09-new-features/ocr_scanned_pdf/main.py`

### `OCR_REC_MODEL`

Python OCR example: the recognition model file.

- Default: `rec.onnx`
- Read by: `examples/python/09-new-features/ocr_scanned_pdf/main.py`

### `OFFICE_OXIDE_TESTS_DIR`

Office-conversion probe: root of the Office document corpus.

- Default: unset: the probe exits naming the variable
- Read by: `tools/probes/analyze_office_conversion.rs`

### `PDF_OXIDE_BASELINE_EXAMPLES`

Regression harness: the `target/release/examples` directory of the baseline build.

- Default: `/tmp/base-rel/target/release/examples`
- Read by: `scripts/regression_harness.py`

### `PDF_OXIDE_CORPORA` (deprecated: use `PDF_OXIDE_CORPUS`)

Former `name=path` list of corpora used by the benchmark scripts. Read only when `PDF_OXIDE_CORPUS` is unset, with a warning.

- Default: unset
- Read by: `scripts/corpus_env.py`

### `PDF_OXIDE_TESTS_DIR` (deprecated: use `PDF_OXIDE_CORPUS`)

Former name of the corpus root used by the regression scripts and probes. Read only when `PDF_OXIDE_CORPUS` is unset, with a warning.

- Default: unset
- Read by: `scripts/corpus_env.py`, `scripts/corpus_env.sh`, `tools/probes/analyze_office_conversion.rs`

### `PDF_OXIDE_TEST_ENCRYPTED_FILE`

Set by a test for the process it starts: the encrypted file that the test reads there under a crypto policy of its own.

- Default: unset
- Read by: `tests/test_crypto_policy_denies_what_a_file_asks_for_later.rs`

### `RUST_LOG`

Log filter for the developer binaries under `src/bin/` and the examples that start `env_logger` (for example `RUST_LOG=pdf_oxide=debug`). The library itself only emits through the `log` facade; the application decides how to show it.

- Default: unset: errors only
- Read by: `examples/extract_structured.rs`, `examples/ocr_scanned_pdf.rs`, `src/bin/analyze_gaps.rs`, `src/bin/debug_extraction.rs`, `src/bin/export_to_markdown.rs`, `src/bin/validate_dataset.rs`, `src/bin/validate_structured.rs`, `tools/debug/debug_text.rs`, `tools/diagnose_font_encoding.rs`

### `SINCE`

The attempt of the workflow run that started all jobs, from the `changes` job. Earlier attempts do not count.

- Default: none; the job counts as not passed
- Read by: `scripts/passed_earlier.py`

## Set by Cargo while it builds the crate

### `CARGO`

Path of the running Cargo, used by a test that builds a dependent crate.

- Default: set by Cargo
- Read by: `tests/test_dependent_crate_builds_only_an_rlib.rs`

### `CARGO_MANIFEST_DIR`

Directory of the crate being built; tests and fixtures resolve paths against it.

- Default: set by Cargo
- Read by: `pdf_oxide_cli/tests/split_bookmarks.rs`, `pdf_oxide_cli/tests/structured_format.rs`, `pdf_oxide_mcp/src/extract.rs`, `src/_tests/batch__tests.rs`, `src/_tests/parallel__tests.rs`, `src/fonts/_tests/font_subsetter__tests.rs`, `src/fonts/_tests/truetype_parser__tests.rs`, `tests/test_a_slow_network_service_cannot_fail_a_build.rs`, `tests/test_artifact_switch_is_documented_where_it_is_used.rs`, `tests/test_barcode_bars_are_drawn_in_tree.rs`, `tests/test_c_header_declares_every_export.rs`, `tests/test_ccitt_streams_are_decoded_in_tree.rs`, `tests/test_cjk_predefined_cidfont_render.rs`, `tests/test_comments_do_not_contradict_the_code.rs`, `tests/test_compliance.rs`, `tests/test_debian_eleven_smoke_test_reads_the_archive_mirror.rs`, `tests/test_declared_diagnostics_are_raised.rs`, `tests/test_dependent_crate_builds_only_an_rlib.rs`, `tests/test_document_pipeline_integration.rs`, `tests/test_documented_bool_defaults_match_the_default_impl.rs`, `tests/test_elixir_package_is_self_contained.rs`, `tests/test_every_action_pin_names_its_release.rs`, `tests/test_every_artifact_upload_declares_a_retention_window.rs`, `tests/test_every_binding_declares_the_release_version.rs`, `tests/test_every_spec_citation_names_a_real_clause.rs`, `tests/test_extract_chars_integration.rs`, `tests/test_first_publish_provisioning_fails_with_the_remedy.rs`, `tests/test_font_parser_advisory_suppression_is_rechecked.rs`, `tests/test_fuzz_seeds_reach_their_decoders.rs`, `tests/test_go_lint_hook_matches_its_config_schema.rs`, `tests/test_jvm_bindings_publish_to_central_the_same_way.rs`, `tests/test_jvm_native_libraries_come_from_the_release.rs`, `tests/test_lzw_streams_are_decoded_in_tree.rs`, `tests/test_manifest_declares_the_features_the_code_uses.rs`, `tests/test_native_library_checksums_ship_with_the_release.rs`, `tests/test_no_absolute_fixture_paths.rs`, `tests/test_no_exempted_dependency_is_unused.rs`, `tests/test_no_name_in_the_code_is_another_products.rs`, `tests/test_no_shebang_in_crate_sources.rs`, `tests/test_no_test_passes_because_its_fixture_is_absent.rs`, `tests/test_object_resolution.rs`, `tests/test_ocr_defaults_to_the_pure_rust_backend.rs`, `tests/test_one_question_has_one_answer.rs`, `tests/test_path_extraction.rs`, `tests/test_pdf_header_parsing.rs`, `tests/test_php_package_publishes_from_a_split_tree.rs`, `tests/test_public_corpus_job_compares_against_a_pinned_baseline.rs`, `tests/test_render_resolution_pipeline_qa_wave1.rs`, `tests/test_saslprep_is_done_in_tree.rs`, `tests/test_spec_deviations_point_at_real_code.rs`, `tests/test_the_fallback_font_metrics_are_named_once.rs`, `tests/test_the_release_chain_cannot_fail_silently.rs`, `tests/test_the_shared_helpers_sit_below_the_layers_that_use_them.rs`, `tests/test_the_shipped_wasm_binary_is_the_gated_binary.rs`, `tests/test_the_text_model_depends_on_no_layer_above_it.rs`, `tests/test_untrusted_codec_decoders_are_pinned.rs`, `tests/test_writer_exports_are_reachable.rs`, `tests/test_written_dates_keep_their_formats.rs`, `tests/test_xobject_path_extraction.rs`

### `CARGO_PKG_NAME`

Crate name, exposed as `pdf_oxide::NAME`.

- Default: set by Cargo
- Read by: `src/lib.rs`

### `CARGO_PKG_VERSION`

Crate version, exposed as `pdf_oxide::VERSION` and written as the producer of created PDFs.

- Default: set by Cargo
- Read by: `pdf_oxide_mcp/src/protocol.rs`, `src/_tests/ffi__tests.rs`, `src/crypto/cbom.rs`, `src/ffi.rs`, `src/lib.rs`, `src/python.rs`, `src/writer/pdf_writer.rs`, `src/writer/xmp_metadata.rs`, `tests/core_parity.rs`

## Set by the operating system or the shell

### `APPDATA`

Windows roaming application-data root, a fallback for the Dart install cache.

- Default: set by Windows
- Read by: `dart/lib/src/native_install.dart`

### `DYLD_LIBRARY_PATH`

macOS shared-library search path: the PHP loader also searches it.

- Default: set by the OS
- Read by: `php/src/FFI/NativeLibrary.php`

### `HOME`

Home directory; the default model and install caches are under it.

- Default: set by the OS
- Read by: `dart/lib/src/native_install.dart`, `src/extractors/auto.rs`, `src/ocr/backend.rs`, `tests/test_ocr.rs`

### `LD_LIBRARY_PATH`

Linux shared-library search path: the PHP loader also searches it; the C++ tests run with the library directory prepended.

- Default: set by the OS
- Read by: `cpp/CMakeLists.txt`, `php/src/FFI/NativeLibrary.php`

### `LOCALAPPDATA`

Windows per-user application-data root; the default caches are under it.

- Default: set by Windows
- Read by: `dart/lib/src/native_install.dart`, `java/src/main/java/fyi/oxide/pdf/internal/NativeLoader.java`, `src/extractors/auto.rs`

### `PATH`

Executable search path: the PHP loader searches it for `pdf_oxide.dll` on Windows; tests look oracle tools up on it.

- Default: set by the OS
- Read by: `php/src/FFI/NativeLibrary.php`, `scripts/test_check_r_windows_linker.py`, `scripts/test_revert_check.py`, `tests/common/oracles.rs`

### `SCRIPT_FILENAME`

PHP: the script PHP is running (`$_SERVER`), which the installer compares with itself to run only when invoked directly.

- Default: set by PHP
- Read by: `php/scripts/download-native-lib.php`

### `USERPROFILE`

Windows home directory, used when `LOCALAPPDATA` is unset.

- Default: set by Windows
- Read by: `src/extractors/auto.rs`

### `XDG_CACHE_HOME`

Cache root on Linux and other XDG systems; the default model and install caches are under it.

- Default: `~/.cache`
- Read by: `dart/lib/src/native_install.dart`, `java/src/main/java/fyi/oxide/pdf/internal/NativeLoader.java`, `src/extractors/auto.rs`
