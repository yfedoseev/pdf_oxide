"""The async document exposes the sync document's properties and len().

Only callables were mirrored onto ``AsyncPdfDocument``; the native
getters (``page_count``, ``metadata``, ``pages``) are property descriptors,
not callables, so they were missing and ``len(doc)`` was undefined.
"""

import asyncio
import os

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


def test_async_document_reads_the_sync_documents_properties():
    async def run():
        async with await pdf_oxide.AsyncPdfDocument.open(FIXTURE) as doc:
            sync = doc.doc
            assert doc.page_count == sync.page_count
            assert len(doc) == len(sync)
            assert doc.metadata == sync.metadata
            assert len(list(doc.pages)) == len(sync)

    asyncio.run(run())
