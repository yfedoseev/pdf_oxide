"""Async wrappers for pdf_oxide.

Provides:

- ``AsyncPdfDocument`` -- async interface for reading/editing existing PDFs
- ``AsyncPdf`` -- async interface for creating new PDFs (mirrors ``Pdf``)
- ``AsyncOfficeConverter`` -- async interface for Office conversion

Each wrapper runs all PDF operations in a background thread via
``run_in_executor`` so the event loop is never blocked.

All public methods from the sync classes are auto-generated as async
wrappers, so they stay in sync automatically when the Rust bindings
add new methods.

Example::

    import asyncio
    from pdf_oxide import AsyncPdfDocument, AsyncPdf

    async def main():
        # Read
        doc = await AsyncPdfDocument.open("report.pdf")
        text = await doc.extract_text(0)

        # Create
        pdf = await AsyncPdf.from_markdown("# Hello")
        await pdf.save("hello.pdf")

    asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import functools
import inspect
from concurrent.futures import ThreadPoolExecutor

from ._errors import PdfOxideError
from .pdf_oxide import OfficeConverter, Pdf, PdfDocument


# ---------------------------------------------------------------------------
#  Auto-generation helpers
# ---------------------------------------------------------------------------


def _make_async_method(method_name: str):
    """Create an async method that delegates to ``self._doc.<method_name>``
    via ``run_in_executor`` on ``self._executor``."""

    @functools.wraps(getattr(PdfDocument, method_name, None) or (lambda: None))
    async def method(self, *args, **kwargs):
        if self._doc.closed:
            raise ValueError("operation on a closed AsyncPdfDocument")
        loop = asyncio.get_running_loop()
        fn = getattr(self._doc, method_name)
        if kwargs:
            return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))
        return await loop.run_in_executor(self._executor, fn, *args)

    method.__name__ = method_name
    method.__qualname__ = f"AsyncPdfDocument.{method_name}"
    return method


def _is_static(sync_cls, name: str) -> bool:
    """Whether ``sync_cls.<name>`` is a static method (a native class keeps
    its static methods as ``staticmethod`` objects)."""
    return isinstance(inspect.getattr_static(sync_cls, name, None), (staticmethod, classmethod))


def _make_async_static(sync_cls, method_name: str, wrap_result=None):
    """Create a static async method that delegates to
    ``sync_cls.<method_name>`` via the default executor.

    If *wrap_result* is given, the sync return value is wrapped with it.
    """

    @staticmethod
    async def method(*args, **kwargs):
        loop = asyncio.get_running_loop()
        fn = getattr(sync_cls, method_name)
        if kwargs:
            result = await loop.run_in_executor(None, lambda: fn(*args, **kwargs))
        else:
            result = await loop.run_in_executor(None, fn, *args)
        return wrap_result(result) if wrap_result else result

    method.__name__ = method_name
    return method


# ---------------------------------------------------------------------------
#  AsyncPdfDocument
# ---------------------------------------------------------------------------

# Methods that need custom handling (constructors, properties, special logic)
_ASYNC_DOC_SKIP = frozenset(
    {
        "from_bytes",  # static constructor -- handled manually
    }
)


class AsyncPdfDocument:
    """Async wrapper around :class:`PdfDocument`.

    Each instance owns a private thread pool that offloads PDF operations so
    the event loop is never blocked. The pool has one worker by default, so
    awaited calls run one after another. Read calls (extraction, search,
    rendering) may run side by side: pass ``max_workers`` greater than one to
    ``open`` or ``from_bytes`` to let concurrent reads overlap. Calls that edit
    or save the document must be awaited on their own, because they need
    exclusive use of it (a read that starts while one runs raises, with a
    message that says so).

    All public methods from the sync ``PdfDocument`` are available as
    ``async`` methods with identical names and signatures; its properties
    (``page_count``, ``metadata``, ``pages``) and ``len()`` are read
    directly.

    Supports async context manager for deterministic cleanup::

        async with await AsyncPdfDocument.open("doc.pdf") as doc:
            text = await doc.extract_text(0)
    """

    __slots__ = ("_executor", "_doc")

    def __init__(self, doc: PdfDocument, max_workers: int = 1) -> None:
        self._doc = doc
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    # -- Construction (hand-written) ----------------------------------------

    @staticmethod
    async def open(
        path: str, password: str | None = None, *, max_workers: int = 1, strict: bool = False
    ) -> AsyncPdfDocument:
        """Open a PDF file.  The document is created on the background thread.

        ``max_workers`` is the size of the document's thread pool (see the class
        docstring); ``strict`` is as for :class:`PdfDocument`."""
        loop = asyncio.get_running_loop()
        inst = AsyncPdfDocument.__new__(AsyncPdfDocument)
        inst._executor = ThreadPoolExecutor(max_workers=max_workers)

        def _open():
            return PdfDocument(path, password, strict=strict)

        inst._doc = await loop.run_in_executor(inst._executor, _open)
        return inst

    @staticmethod
    async def from_bytes(
        data: bytes, password: str | None = None, *, max_workers: int = 1, strict: bool = False
    ) -> AsyncPdfDocument:
        """Open a PDF from bytes (``max_workers`` as for :meth:`open`)."""
        loop = asyncio.get_running_loop()
        inst = AsyncPdfDocument.__new__(AsyncPdfDocument)
        inst._executor = ThreadPoolExecutor(max_workers=max_workers)

        def _open():
            return PdfDocument.from_bytes(data, password, strict=strict)

        inst._doc = await loop.run_in_executor(inst._executor, _open)
        return inst

    @staticmethod
    async def open_from_bytes(
        data: bytes, *, max_workers: int = 1, strict: bool = False
    ) -> AsyncPdfDocument:
        """Open a PDF from bytes, as :meth:`PdfDocument.open_from_bytes`."""
        return await AsyncPdfDocument.from_bytes(data, max_workers=max_workers, strict=strict)

    @staticmethod
    async def open_with_password(
        path: str, password: str, *, max_workers: int = 1, strict: bool = False
    ) -> AsyncPdfDocument:
        """Open an encrypted PDF file with its password, as
        :meth:`PdfDocument.open_with_password`."""
        return await AsyncPdfDocument.open(path, password, max_workers=max_workers, strict=strict)

    @staticmethod
    async def open_with_password_from_bytes(
        data: bytes, password: str, *, max_workers: int = 1, strict: bool = False
    ) -> AsyncPdfDocument:
        """Open an encrypted PDF from bytes with its password, as
        :meth:`PdfDocument.open_with_password_from_bytes`."""
        return await AsyncPdfDocument.from_bytes(
            data, password, max_workers=max_workers, strict=strict
        )

    # -- Sync access --------------------------------------------------------

    @property
    def doc(self) -> PdfDocument:
        """Access the underlying sync ``PdfDocument``."""
        return self._doc

    async def close(self) -> None:
        """Release the document, then shut down the background thread pool.

        The document is closed on a worker thread. With the default single
        worker that happens after every call already in flight; with
        ``max_workers`` greater than one, a read still running on another worker
        makes the close raise :class:`PdfOxideError` (the wrapper stays usable
        and you can close again once that call is done). Closing twice is
        harmless.
        """
        if self._doc.closed:
            return
        loop = asyncio.get_running_loop()
        # The pool is shut down only once the document is closed: if the close
        # could not run (a read on another worker is still inside the document)
        # the wrapper stays usable and the error says why.
        try:
            await loop.run_in_executor(self._executor, self._doc.close)
        except RuntimeError as exc:
            message = str(exc).lower()
            if "already borrowed" in message or "already mutably borrowed" in message:
                raise PdfOxideError(
                    "cannot close while another call is still running; await it first"
                ) from exc
            raise
        self._executor.shutdown(wait=False)

    def __len__(self) -> int:
        return len(self._doc)

    async def __aenter__(self) -> AsyncPdfDocument:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    def __del__(self):
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)


def _make_property(name: str) -> property:
    """A property that reads ``self._doc.<name>`` (a native getter).

    A property is read on the calling thread, not on the worker, so while a call
    that edits the document is still running the read finds the document busy;
    that raises :class:`PdfOxideError` with a message that says so, not a bare
    ``Already borrowed``.
    """

    def read(self):
        try:
            return getattr(self._doc, name)
        except RuntimeError as exc:
            message = str(exc).lower()
            if "already borrowed" in message or "already mutably borrowed" in message:
                raise PdfOxideError(
                    f"{name} was read while a call that edits the document is still "
                    "running; await that call first"
                ) from exc
            raise

    return property(read, doc=getattr(PdfDocument, name).__doc__)


# Auto-populate every public method from PdfDocument, and its getters as
# properties (a native getter is a descriptor, not a callable).
def _populate_async_pdf_document() -> None:
    for name in dir(PdfDocument):
        if name.startswith("_") or name in _ASYNC_DOC_SKIP or hasattr(AsyncPdfDocument, name):
            continue
        attr = getattr(PdfDocument, name, None)
        if _is_static(PdfDocument, name):
            # A static constructor stays static; a document it returns is
            # wrapped like the hand-written constructors' results.
            setattr(
                AsyncPdfDocument,
                name,
                _make_async_static(PdfDocument, name, wrap_result=_wrap_document),
            )
        elif callable(attr):
            setattr(AsyncPdfDocument, name, _make_async_method(name))
        else:
            setattr(AsyncPdfDocument, name, _make_property(name))


def _wrap_document(result):
    if isinstance(result, PdfDocument):
        inst = AsyncPdfDocument.__new__(AsyncPdfDocument)
        inst._executor = ThreadPoolExecutor(max_workers=1)  # pyright: ignore[reportPrivateUsage]  # built here, in its own module
        inst._doc = result  # pyright: ignore[reportPrivateUsage]  # built here, in its own module
        return inst
    return result


_populate_async_pdf_document()


# ---------------------------------------------------------------------------
#  AsyncPdf  --  mirrors the sync ``Pdf`` creation API
# ---------------------------------------------------------------------------


class AsyncPdf:
    """Async wrapper around :class:`Pdf` for PDF creation.

    All ``from_*`` static methods return an ``AsyncPdf`` instance.
    Call :meth:`save` or :meth:`to_bytes` to get the result.

    Example::

        pdf = await AsyncPdf.from_markdown("# Title")
        await pdf.save("out.pdf")
        raw = await pdf.to_bytes()
    """

    __slots__ = ("_pdf",)

    def __init__(self, pdf: Pdf) -> None:
        self._pdf = pdf

    # -- Instance methods (hand-written) ------------------------------------

    async def save(self, path: str) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._pdf.save, path)

    async def to_bytes(self) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._pdf.to_bytes)

    @property
    def pdf(self) -> Pdf:
        """Access the underlying sync ``Pdf``."""
        return self._pdf

    def __repr__(self) -> str:
        return f"AsyncPdf({self._pdf!r})"


# Auto-populate static factory methods from Pdf (wrapped in a function so the
# iteration variables don't leak into module scope and so basedpyright can see
# that any `del` is unnecessary).
def _populate_async_pdf() -> None:
    for name in dir(Pdf):
        if name.startswith("_") or name in ("save", "to_bytes"):
            continue
        attr = getattr(Pdf, name, None)
        if not callable(attr) or hasattr(AsyncPdf, name):
            continue
        if _is_static(Pdf, name):
            # A factory: the Pdf it returns is wrapped; anything else is not.
            setattr(AsyncPdf, name, _make_async_static(Pdf, name, wrap_result=_wrap_pdf))
        else:
            # An instance method runs on this AsyncPdf's Pdf.
            setattr(AsyncPdf, name, _make_async_pdf_method(name))


def _wrap_pdf(result):
    return AsyncPdf(result) if isinstance(result, Pdf) else result


def _make_async_pdf_method(method_name: str):
    """An async method that runs ``self._pdf.<method_name>`` on the default
    executor and returns its result as is."""

    @functools.wraps(getattr(Pdf, method_name))
    async def method(self, *args, **kwargs):
        loop = asyncio.get_running_loop()
        fn = getattr(self._pdf, method_name)
        return await loop.run_in_executor(None, lambda: fn(*args, **kwargs))

    method.__name__ = method_name
    method.__qualname__ = f"AsyncPdf.{method_name}"
    return method


_populate_async_pdf()


# ---------------------------------------------------------------------------
#  AsyncOfficeConverter  --  mirrors the sync ``OfficeConverter`` API
# ---------------------------------------------------------------------------


class AsyncOfficeConverter:
    """Async wrapper around :class:`OfficeConverter`.

    All methods are static and return an :class:`AsyncPdf`.

    Example::

        pdf = await AsyncOfficeConverter.from_docx("report.docx")
        await pdf.save("report.pdf")
    """


def _populate_async_office_converter() -> None:
    for name in dir(OfficeConverter):
        if name.startswith("_"):
            continue
        attr = getattr(OfficeConverter, name, None)
        if callable(attr):
            setattr(
                AsyncOfficeConverter,
                name,
                _make_async_static(OfficeConverter, name, wrap_result=_wrap_pdf),
            )


_populate_async_office_converter()
