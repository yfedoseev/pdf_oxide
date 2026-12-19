"""Structured diagnostics as typed records.

``PdfDocument.structured_warnings()`` returns a ``list[dict]``. A plain
``dict`` is already a native Python type — there is no JSON string to parse
here, unlike the compiled bindings — but it carries no shape, so type checkers
and editors cannot help the caller. :class:`PdfWarning` supplies that shape
without changing a single runtime value: a ``TypedDict`` **is** the dict.

``category`` is annotated ``str`` and deliberately NOT a ``Literal`` union or an
``enum``. The Rust ``WarningCategory`` it mirrors is ``#[non_exhaustive]`` and
gains variants in minor releases. A ``Literal`` union would make a routine
minor release a type error for every consumer, and would invite runtime code
that rejects tokens it has not seen. Compare against :class:`WarningCategory`
when you recognise a token, and pass anything else through.
"""

from __future__ import annotations

from typing import TypedDict


__all__ = ["PdfWarning", "WarningCategory"]


class PdfWarning(TypedDict):
    """One structured diagnostic raised while a document was parsed.

    This is the exact shape of each entry in
    ``PdfDocument.structured_warnings()``.
    """

    category: str
    """The snake_case category token, e.g. ``"spec_violation"``.

    An open set: never match on it exhaustively, and never reject a token
    this version does not know.
    """

    page: int | None
    """The 0-based page index, or ``None`` for a document-scoped warning
    (xref recovery, trailer parse, and so on).

    ``None`` and ``0`` are different answers.
    """

    message: str
    """Free-form message, matching the library's log output."""

    spec_section: str | None
    """The ISO 32000-1 clause the warning references, e.g. ``"7.3.8.1"``,
    or ``None`` when it references none."""


class WarningCategory:
    """The category tokens known when this binding was generated.

    Provided for comparison and autocompletion only. The set is **open**:
    treat an unlisted token as valid and pass it through. This is a plain
    class of ``str`` constants rather than an ``enum.Enum`` precisely so that
    an unknown token cannot raise on construction.
    """

    SPEC_VIOLATION = "spec_violation"
    TO_UNICODE_MISSING = "to_unicode_missing"
    XREF_RECOVERY = "xref_recovery"
    OPERATOR_CAP_EXCEEDED = "operator_cap_exceeded"
    TYPE3_FONT = "type3_font"
    EOF_PREMATURE = "eof_premature"
    ENCRYPTION = "encryption"
    FONT = "font"
