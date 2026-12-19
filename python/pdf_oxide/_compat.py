"""Backward-compatibility shapes that are plain Python, not native code."""

from __future__ import annotations

import warnings
from typing import NamedTuple


__all__ = ["PageCount", "PdfVersion"]


class PdfVersion(NamedTuple):
    """The value of ``PdfDocument.version()``: the PDF version as named fields.

    It is still a tuple, so ``major, minor = doc.version()``, indexing and
    comparison with ``(1, 7)`` keep working; ``doc.version().major`` names the
    field.
    """

    major: int
    minor: int


class PageCount(int):
    """The value of ``PdfDocument.page_count``: a real ``int``.

    Everything an ``int`` supports works (``isinstance``, ``range``,
    ``math.ceil``, arithmetic, comparison, hashing). It is also callable so the
    old call form ``doc.page_count()`` keeps working for now; calling it emits
    a :class:`DeprecationWarning` and the call form will be removed in 0.4.0.
    Use the attribute, ``doc.page_count``.
    """

    __slots__ = ()

    def __call__(self) -> int:
        warnings.warn(
            "doc.page_count() is deprecated and will be removed in 0.4.0; "
            "use the attribute doc.page_count",
            DeprecationWarning,
            stacklevel=2,
        )
        return int(self)
