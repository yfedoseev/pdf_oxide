"""The exception hierarchy raised by pdf_oxide.

Every error the library raises about a document or an operation is a
:class:`PdfOxideError`, which is a :class:`RuntimeError`: code that caught
``RuntimeError`` before keeps working, and code that wants to tell failures apart
can now catch the specific class.
"""

from __future__ import annotations


__all__ = [
    "PdfAuthenticationError",
    "PdfFeatureNotEnabledError",
    "PdfFileNotFoundError",
    "PdfIoError",
    "PdfOxideError",
    "PdfParseError",
    "PdfPermissionError",
]


class PdfOxideError(RuntimeError):
    """Base class of every error pdf_oxide raises about a document or operation.

    Attributes:
        code (int | None): The C ABI error code the same failure has in every
            other binding: 1 invalid argument, 2 I/O, 3 parse, 4 extraction,
            5 internal, 6 invalid page, 7 search, 8 unsupported. ``None`` when
            the error was raised by Python code rather than by the library.
        op (str | None): The name of the operation that failed, such as
            ``"extract_text"``, or ``None`` when the error was raised by Python
            code rather than by the library.
    """

    def __init__(self, *args: object, code: int | None = None, op: str | None = None) -> None:
        super().__init__(*args)
        self.code = code
        self.op = op


class PdfParseError(PdfOxideError):
    """The file is not a valid PDF, or a part of it is corrupt or cannot be decoded.

    Opening a damaged file raises this (it used to raise a plain ``OSError``);
    catch :class:`PdfOxideError` or :class:`RuntimeError` to catch it with the
    rest.
    """


class PdfAuthenticationError(PdfOxideError):
    """The document is encrypted and the password is missing or wrong."""


class PdfFeatureNotEnabledError(PdfOxideError, NotImplementedError):  # pyright: ignore[reportUnsafeMultipleInheritance]  # also the built-in error, by design
    """The operation needs a capability this build does not have (a Cargo
    feature such as rendering or OCR), or the PDF uses something unsupported.

    It is also a :class:`NotImplementedError`, so code that caught that for the
    network clients keeps working.
    """


class PdfIoError(PdfOxideError, OSError):  # pyright: ignore[reportUnsafeMultipleInheritance]  # also the built-in error, by design
    """Reading or writing a file failed (a missing file, a permission error).

    It is also an :class:`OSError`, as the file errors of earlier releases
    were, so code that caught ``OSError`` around an open or a save keeps
    working; a missing file is a :class:`PdfFileNotFoundError` and a refused
    one a :class:`PdfPermissionError`.
    """


class PdfFileNotFoundError(PdfIoError, FileNotFoundError):  # pyright: ignore[reportUnsafeMultipleInheritance]  # also the built-in error, by design
    """The file does not exist. Also a :class:`FileNotFoundError`."""


class PdfPermissionError(PdfIoError, PermissionError):  # pyright: ignore[reportUnsafeMultipleInheritance]  # also the built-in error, by design
    """The file may not be read or written. Also a :class:`PermissionError`."""
