"""Reading a long document starts worker threads, and a worker that logs a
warning takes Python's lock: a method that held the lock while it waited for the
workers never returned."""

import subprocess
import sys

import pytest


# Two workers of 128 pages each are the fewest the library starts.
PAGES = 256


def _long_document_with_a_damaged_form() -> bytes:
    """Every page draws one line of text and a form that cannot be decoded."""
    kids = " ".join(f"{5 + 2 * i} 0 R" for i in range(PAGES))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {PAGES} /Kids [{kids}] >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Filter /FlateDecode /Length 7 >>\n"
        "stream\ndamaged\nendstream",
    ]
    for i in range(PAGES):
        content = f"BT /F1 12 Tf 72 700 Td (page {i}) Tj ET /Fm Do"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {6 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> /XObject << /Fm 4 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    pdf = "%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n"
    entries = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    pdf += (
        f"xref\n0 {size}\n0000000000 65535 f \n{entries}"
        f"trailer << /Size {size} /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF"
    )
    return pdf.encode("ascii")


@pytest.fixture(scope="module")
def long_document(tmp_path_factory):
    path = tmp_path_factory.mktemp("long") / "long.pdf"
    path.write_bytes(_long_document_with_a_damaged_form())
    return path


@pytest.mark.parametrize(
    "call",
    [
        "classify_document()",
        "classify_page(0)",
        "erase_artifacts(0)",
        "erase_footer(0)",
        "erase_header(0)",
        "extract_page_auto(0)",
        "extract_structured(0)",
        "extract_text(0)",
        "extract_text_auto(0)",
        "has_text_layer(0)",
        "page(0)",
        "page_layout_params(0)",
        "remove_artifacts(0.5)",
        "remove_footers(0.5)",
        "remove_headers(0.5)",
        "to_docx_bytes()",
        "to_pptx_bytes()",
        "to_xlsx_bytes()",
    ],
)
def test_a_method_returns(long_document, call):
    # In a process of its own, which can be stopped when the call never returns.
    program = f"import sys, pdf_oxide; pdf_oxide.PdfDocument(sys.argv[1]).{call}"
    done = subprocess.run(
        [sys.executable, "-c", program, str(long_document)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_threads_that_read_one_document_do_not_wait_for_each_other(long_document):
    """A thread that logs while it holds a lock of the document waits for
    Python's lock; one that waits for the document must not hold it."""
    program = """
import sys, threading, pdf_oxide
doc = pdf_oxide.PdfDocument(sys.argv[1])
def read(start):
    for page in range(start, 256, 2):
        doc.extract_text(page)
        doc.get_annotations(page)
        doc.get_page_inks(page)
        len(doc)
threads = [threading.Thread(target=read, args=(k,)) for k in (0, 1, 0, 1)]
for thread in threads: thread.start()
for thread in threads: thread.join()
"""
    done = subprocess.run(
        [sys.executable, "-c", program, str(long_document)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_a_page_read_while_its_document_is_in_use_raises(long_document):
    """A log handler runs in the middle of an edit, which has the document for
    itself: a page of it cannot be read there."""
    program = """
import logging, sys, pdf_oxide
doc = pdf_oxide.PdfDocument(sys.argv[1])
page, region = doc[0], doc.within(0, (0, 0, 612, 792))
outcomes = {}
class Reader(logging.Handler):
    def emit(self, record):
        reads = {
            "text": lambda: page.text,
            "bbox": lambda: page.bbox,
            "region": region.extract_text,
            "item": lambda: doc[1],
        }
        for name, read in reads.items():
            try:
                outcomes[name] = type(read()).__name__
            except RuntimeError as error:
                outcomes[name] = str(error)
logging.getLogger().addHandler(Reader())
doc.remove_headers(0.5)
print(*sorted(set(outcomes.values())), len(outcomes))
"""
    done = subprocess.run(
        [sys.executable, "-c", program, str(long_document)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, "Already mutably borrowed 4\n"), done.stderr
