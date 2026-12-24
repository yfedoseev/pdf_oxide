# SPDX-License-Identifier: MIT OR Apache-2.0
"""
PDF Oxide - The Complete PDF Toolkit

Extract, create, and edit PDFs with one library.
Rust core with Python bindings. Fast, safe, dependency-free.

# Extract. Create. Edit.

## Extract
- Text with reading order and layout analysis
- Images (JPEG, PNG, TIFF)
- Forms and annotations
- Convert to Markdown, HTML, PlainText

## Create
- Fluent API: `Pdf.create()`
- Tables, images, graphics
- Colors, gradients, patterns

## Edit
- Annotations (highlights, notes, stamps)
- Form fields (text, checkbox, radio)
- Round-trip: modify existing PDFs

# Quick Start

```python
from pdf_oxide import PdfDocument, Pdf

# Extract
doc = PdfDocument("input.pdf")
text = doc.to_plain_text(0)

# Create
pdf = Pdf.create()
pdf.add_page().text("Hello!", x=72, y=720, size=24)
pdf.save("output.pdf")
```

# License

Dual-licensed under MIT OR Apache-2.0.
"""

import os as _os
from typing import NamedTuple


def _is_ort_lib(name: str) -> bool:
    """True if ``name`` is an onnxruntime shared-library filename.

    Mirrors onnxruntime's own packaging globs across platforms:

    * Linux   ``libonnxruntime.so`` / ``libonnxruntime.so.1.20.1`` (version
      *after* the extension)
    * macOS   ``libonnxruntime.dylib`` / ``libonnxruntime.1.16.0.dylib``
      (version *before* the extension — the case missed by an earlier report)
    * Windows ``onnxruntime.dll``

    Auxiliary provider libraries (``libonnxruntime_providers_*``) are excluded:
    the version separator is required to be ``.`` immediately after
    ``libonnxruntime``, which ``_providers`` does not satisfy.
    """
    if name == "onnxruntime.dll":
        return True
    if name.startswith("libonnxruntime.so"):
        return True
    # macOS versions the library before the extension: libonnxruntime[.<ver>].dylib
    return name.startswith("libonnxruntime.") and name.endswith(".dylib")


def _setup_ort_dylib_path() -> None:
    """Point ort's dynamic loader at the onnxruntime library shipped by the
    Python ``onnxruntime`` package, if installed and not already overridden.

    The ``ort`` Rust crate (used for OCR) searches for ``libonnxruntime.so``
    (Linux), ``libonnxruntime.dylib`` (macOS), or ``onnxruntime.dll``
    (Windows) via ``ORT_DYLIB_PATH``.  The Python ``onnxruntime`` package
    ships this library inside its own ``capi/`` directory, so we locate it
    here and set the env-var before the native module is loaded.
    """
    if _os.environ.get("ORT_DYLIB_PATH"):
        return  # already set by user — respect it
    try:
        import importlib.util as _ilu

        spec = _ilu.find_spec("onnxruntime")
        if spec is None or spec.origin is None:
            return
        import pathlib as _pl

        capi_dir = _pl.Path(spec.origin).parent / "capi"
        candidates = [
            capi_dir / "libonnxruntime.so",
            capi_dir / "libonnxruntime.dylib",
            capi_dir / "onnxruntime.dll",
        ]
        # Also match versioned names: libonnxruntime.so.1.20.1 (Linux) and
        # libonnxruntime.1.16.0.dylib (macOS — version before the extension).
        if capi_dir.is_dir():
            for f in capi_dir.iterdir():
                if _is_ort_lib(f.name):
                    candidates.insert(0, f)
        for candidate in candidates:
            if candidate.exists():
                _os.environ["ORT_DYLIB_PATH"] = str(candidate)
                break
    except Exception:
        pass  # non-fatal — OCR will raise a clear error if ort can't load


_setup_ort_dylib_path()


def _setup_default_log_levels() -> None:
    """Quiet stderr-spam from internal pdf_oxide warnings under default
    Python logging config.

    pdf_oxide routes every internal ``log::warn!`` through the ``pyo3_log``
    bridge, which forwards records to Python's ``logging`` module. Python's
    default root-logger config emits ``WARNING``-level records to stderr,
    so every quirky-but-recoverable PDF produces noise like
    ``SPEC VIOLATION: No newline after stream keyword``,
    ``Type0 font 'X' has no ToUnicode entry!``, etc. — observed at ~150
    lines per PDF in `pdfa_001.pdf`.

    This function attaches a ``NullHandler`` to each of the four
    highest-frequency internal targets. With a handler in place Python's
    "last resort" stderr handler is not used, so by default the records are
    silent. It does not change ``propagate`` or any level: a library must not
    override the logging configuration its user made before importing it
    (PEP 282 and the ``logging`` HOWTO), so a user who configures the root
    logger, or one of these loggers, gets the records they asked for.

    Callers who want the records gone even then can call
    :func:`quiet_logs`, or use ``doc.structured_warnings()`` to receive the
    warnings as structured ``Warning`` dicts (category, page, message,
    spec_section) instead of log text. (``doc.flatten_warnings()`` is the
    pre-existing form-flattening surface returning ``list[str]``, a
    different feature.)

    The setup is idempotent: repeated calls add the handler at most once.
    Genuine ERROR-level events bubble through the ``Result`` chain into Python
    exceptions, not through ``log::warn!``, so nothing real is hidden.
    """
    import logging as _logging

    for _target in _QUIET_LOG_TARGETS:
        _logger = _logging.getLogger(_target)
        if not any(isinstance(h, _logging.NullHandler) for h in _logger.handlers):
            _logger.addHandler(_logging.NullHandler())


_QUIET_LOG_TARGETS = (
    "pdf_oxide.parser",
    "pdf_oxide.content",
    "pdf_oxide.fonts",
    "pdf_oxide.document",
)


def quiet_logs() -> None:
    """Stop pdf_oxide's internal log records from reaching the root logger.

    Opt-in: sets ``propagate = False`` on the four internal logger targets
    (``pdf_oxide.parser``, ``.content``, ``.fonts``, ``.document``). Importing
    the package never does this; call it once if a root handler (for example
    ``logging.basicConfig``) makes recoverable-PDF warnings too noisy.
    """
    import logging as _logging

    _setup_default_log_levels()
    for _target in _QUIET_LOG_TARGETS:
        _logging.getLogger(_target).propagate = False


_setup_default_log_levels()


class RenderedPixmap(NamedTuple):
    """Raw premultiplied RGBA8888 pixel buffer from :meth:`PdfDocument.render_pixmap`.

    Attributes:
        data (bytes): Row-major, top-left origin, 4 bytes (R,G,B,A) per pixel.
            ``len(data) == width * height * 4``. Alpha is premultiplied (PDF
            spec §11 transparency model).
        width (int): Image width in pixels.
        height (int): Image height in pixels.
    """

    data: bytes
    width: int
    height: int


class RenderPageInfo(NamedTuple):
    """The size a page's image comes out at, from :meth:`PdfDocument.render_page_info`.

    Attributes:
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        scale (float): Pixels per unit of the page's user space, ``/UserUnit``
            included. Less than was asked for where ``max_output_pixels`` made
            the image smaller.
    """

    width: int
    height: int
    scale: float


class SeparationPlate(NamedTuple):
    """A single ink separation plate rendered as grayscale.

    Pixel intensity (0-255) represents the tint percentage of one ink at
    each point. Used in prepress workflows, ink coverage analysis, and ML
    pipelines that process packaging/label PDFs.

    The pixel convention is ML/QC-friendly: ``value == ink coverage``.
    0 means no ink, 255 means full tint coverage. To display the plate as
    black ink on white paper (prepress viewer convention), invert before
    showing: ``display = 255 - value``.

    Attributes:
        ink_name (str): Ink name (e.g., "Cyan", "PANTONE 185 C", "Dieline").
        data (bytes): Grayscale pixels, row-major, top-left origin.
            ``len(data) == width * height``. 0 = no ink, 255 = full tint.
        width (int): Image width in pixels.
        height (int): Image height in pixels.
    """

    ink_name: str
    data: bytes
    width: int
    height: int


from ._async import (  # noqa: E402
    AsyncOfficeConverter,
    AsyncPdf,
    AsyncPdfDocument,
)
from ._compat import PdfVersion  # noqa: E402
from ._errors import (  # noqa: E402
    PdfAuthenticationError,
    PdfFeatureNotEnabledError,
    PdfFileNotFoundError,
    PdfIoError,
    PdfOxideError,
    PdfParseError,
    PdfPermissionError,
)
from .pdf_oxide import (  # noqa: E402
    VERSION,
    # v0.3.39 tables + primitives
    Align,
    # Page Templates
    Artifact,
    ArtifactStyle,
    BlendMode,
    # Digital signatures / PAdES
    Certificate,
    # Advanced Graphics
    Color,
    Column,
    # Write-side fluent API
    DocumentBuilder,
    Dss,
    EmbeddedFont,
    ExtGState,
    # Extraction
    ExtractionProfile,
    FluentPageBuilder,
    Footer,
    FormField,
    Header,
    LayoutParams,
    LinearGradient,
    LineCap,
    LineJoin,
    # OCR (always available as stub if feature is off)
    OcrConfig,
    OcrEngine,
    # Office (always available as stub if feature is off)
    OfficeConverter,
    PadesLevel,
    Page,
    PageTemplate,
    PatternPresets,
    # PDF Creation
    Pdf,
    PdfAnnotation,
    PdfDocument,
    PdfDocumentIter,
    PdfElement,
    PdfImage,
    PdfPage,
    PdfPageRegion,
    PdfText,
    PdfTextId,
    RadialGradient,
    RevocationMaterial,
    Signature,
    StreamingTable,
    Table,
    TextChar,
    TextLine,
    TextSpan,
    TextWord,
    Timestamp,
    TsaClient,
    crypto_active_provider,
    crypto_available_providers,
    crypto_cbom,
    crypto_inventory,
    crypto_policy,
    crypto_set_policy,
    crypto_use_fips,
    disable_logging,
    extract_all_markdown_parallel,
    extract_all_text_parallel,
    generate_barcode_svg,
    generate_qr_svg,
    get_log_level,
    has_document_timestamp,
    model_manifest,
    plan_split_by_bookmarks,
    prefetch_available,
    prefetch_models,
    set_log_level,
    set_max_ops_per_stream,
    set_preserve_unmapped_glyphs,
    setup_logging,
    sign_pdf_bytes,
    sign_pdf_bytes_into_field,
    sign_pdf_bytes_pades,
    split_by_bookmarks,
)
from .warnings import PdfWarning, WarningCategory  # noqa: E402


__all__ = [
    "PdfAuthenticationError",
    "PdfFeatureNotEnabledError",
    "PdfFileNotFoundError",
    "PdfIoError",
    "PdfOxideError",
    "PdfParseError",
    "PdfPermissionError",
    "quiet_logs",
    # Structured diagnostics — the shape of
    # `PdfDocument.structured_warnings()` entries.
    "PdfWarning",
    "WarningCategory",
    "RenderPageInfo",
    "RenderedPixmap",
    "SeparationPlate",
    "PdfDocument",
    "PdfVersion",
    "AsyncPdfDocument",
    "AsyncPdf",
    "AsyncOfficeConverter",
    "VERSION",
    # Write-side fluent API
    "DocumentBuilder",
    "FluentPageBuilder",
    "EmbeddedFont",
    # v0.3.39 tables + primitives
    "Align",
    "Column",
    "Table",
    "StreamingTable",
    # PDF Creation
    "Pdf",
    # Advanced Graphics
    "Color",
    "BlendMode",
    "ExtGState",
    "LinearGradient",
    "RadialGradient",
    "LineCap",
    "LineJoin",
    "PatternPresets",
    # Page Templates
    "ArtifactStyle",
    "Artifact",
    "Header",
    "Footer",
    "PageTemplate",
    # Extraction
    "ExtractionProfile",
    "LayoutParams",
    "TextSpan",
    "TextChar",
    "TextWord",
    "TextLine",
    "Page",
    "PdfDocumentIter",
    "PdfPageRegion",
    # Editing DOM
    "PdfPage",
    "PdfElement",
    "PdfText",
    "PdfTextId",
    "PdfImage",
    "PdfAnnotation",
    "FormField",
    # Extraction limits
    "set_max_ops_per_stream",
    "set_preserve_unmapped_glyphs",
    # OCR model files
    "model_manifest",
    "prefetch_available",
    "prefetch_models",
    # OCR
    "OcrEngine",
    "OcrConfig",
    # Office
    "OfficeConverter",
    # Barcodes
    "generate_barcode_svg",
    "generate_qr_svg",
    # Logging
    "setup_logging",
    "set_log_level",
    "get_log_level",
    "disable_logging",
    # FIPS crypto-provider surface
    "crypto_active_provider",
    "crypto_available_providers",
    "crypto_use_fips",
    # Runtime crypto-governance policy surface
    "crypto_cbom",
    "crypto_inventory",
    "crypto_policy",
    "crypto_set_policy",
    # Digital signatures / PAdES surface
    "Certificate",
    "Signature",
    "PadesLevel",
    "RevocationMaterial",
    "Dss",
    "sign_pdf_bytes",
    "sign_pdf_bytes_into_field",
    "sign_pdf_bytes_pades",
    "has_document_timestamp",
    # RFC 3161 timestamps
    "Timestamp",
    "TsaClient",
    # Split-by-bookmarks surface
    "extract_all_markdown_parallel",
    "extract_all_text_parallel",
    "plan_split_by_bookmarks",
    "split_by_bookmarks",
]
__version__ = VERSION
