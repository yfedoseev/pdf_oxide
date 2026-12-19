"""The async classes mirror the sync ones: an instance method is awaited on an
instance and returns what the sync one returns, and a static constructor is
awaited on the class. One was wrapped as the other, so `save_to_bytes` ran
with no document and the `open_*` constructors needed an instance."""

import asyncio
import inspect

from pdf_oxide import AsyncPdf, AsyncPdfDocument, Pdf, PdfDocument


def encrypted():
    plain = Pdf.from_text("Behind a password").to_bytes()
    return bytes(PdfDocument.from_bytes(plain).to_bytes_encrypted("user-secret", "owner-secret"))


def test_an_instance_method_of_a_created_pdf_runs_on_it_and_returns_bytes():
    async def run():
        pdf = await AsyncPdf.from_text("Async")
        data = await pdf.save_to_bytes()
        assert isinstance(data, (bytes, bytearray)) and bytes(data).startswith(b"%PDF")

    asyncio.run(run())


def test_the_open_constructors_are_awaited_on_the_class():
    async def run():
        doc = await AsyncPdfDocument.open_with_password_from_bytes(encrypted(), "user-secret")
        assert isinstance(doc, AsyncPdfDocument)
        assert "Behind a password" in await doc.extract_text(0)

    asyncio.run(run())


def test_each_async_name_has_the_kind_of_its_sync_method():
    for sync, wrapper in ((Pdf, AsyncPdf), (PdfDocument, AsyncPdfDocument)):
        for name in dir(sync):
            if name.startswith("_") or not hasattr(wrapper, name):
                continue
            sync_static = isinstance(inspect.getattr_static(sync, name), staticmethod)
            wrapped = inspect.getattr_static(wrapper, name)
            if not callable(getattr(sync, name)) or isinstance(wrapped, property):
                continue
            wrapper_static = isinstance(wrapped, (staticmethod, classmethod))
            assert sync_static == wrapper_static, (
                f"{wrapper.__name__}.{name}: static {wrapper_static}, sync static {sync_static}"
            )
