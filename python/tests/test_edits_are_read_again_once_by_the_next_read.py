"""An edit does not read the document again; the first read after it does.

Reading it again after every edit wrote and parsed the whole document each
time, so merging files one by one took time that grew with the square of their
number.
"""

import logging
import threading
import time

import pytest

import pdf_oxide
from pdf_oxide import DocumentBuilder, PdfDocument


def pages(*texts):
    b = DocumentBuilder()
    for text in texts:
        b.letter_page().at(72, 700).text(text).done()
    return bytes(b.build())


def one_page(text):
    return pages(text)


def large_page():
    """A one-page file of 20 kB, most of it a comment in its content."""
    content = b"BT ET %" + b"x" * 20_000
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def cost_of_editing(count, source):
    """CPU time of this thread for ``count`` rounds of edits."""
    doc = PdfDocument.from_bytes(source)
    start = time.thread_time()
    for done in range(count):
        doc.merge_from(source)
        assert len(doc) == done + 2
        doc.set_page_rotation(0, 90)
    return time.thread_time() - start


def test_editing_many_times_costs_in_proportion_to_the_edits():
    source = large_page()
    times, few = 16, 12
    small = min(cost_of_editing(few, source) for _ in range(3))
    large = min(cost_of_editing(few * times, source) for _ in range(3))
    # Halfway, as factors, between linear growth (16) and quadratic (256).
    assert large / small < times**1.5


def test_a_read_after_several_edits_sees_them_all():
    doc = PdfDocument.from_bytes(one_page("first"))
    for text in ("second", "third", "fourth"):
        doc.merge_from(one_page(text))
    doc.delete_page(1)
    doc.set_page_rotation(0, 90)
    assert len(doc) == 3
    assert [doc.extract_text(i).strip() for i in range(3)] == ["first", "third", "fourth"]
    assert doc.page_rotation(0) == 90
    doc.merge_from(one_page("fifth"))
    assert [doc.extract_text(i).strip() for i in range(4)] == ["first", "third", "fourth", "fifth"]


def test_a_region_erased_between_edits_stays_erased_on_its_page():
    doc = PdfDocument.from_bytes(pages("first", "second"))
    doc.set_page_rotation(0, 90)
    doc.erase_region(1, 0.0, 0.0, 612.0, 792.0)
    doc.merge_from(one_page("third"))
    doc.delete_page(0)
    assert [doc.extract_text(i).strip() for i in range(2)] == ["", "third"]


def test_threads_that_read_after_an_edit_all_see_it():
    doc = PdfDocument.from_bytes(one_page("first"))
    doc.merge_from(one_page("second"))
    texts, start = [], threading.Barrier(4)

    def read():
        start.wait()
        texts.append(doc.extract_text(1).strip())

    threads = [threading.Thread(target=read) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert texts == ["second"] * 4


def test_a_document_closed_after_an_edit_refuses_reads():
    doc = PdfDocument.from_bytes(one_page("first"))
    doc.merge_from(one_page("second"))
    doc.close()
    with pytest.raises(ValueError) as closed:
        doc.extract_text(0)
    never_edited = PdfDocument.from_bytes(one_page("first"))
    never_edited.close()
    with pytest.raises(ValueError) as expected:
        never_edited.extract_text(0)
    assert str(closed.value) == str(expected.value)


@pytest.fixture
def library_log():
    """Attach a handler to the library's log, at its most talkative."""
    logger = logging.getLogger("pdf_oxide")
    level, attached = logger.level, []

    def attach(handler):
        attached.append(handler)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        pdf_oxide.set_log_level("debug")

    yield attach
    for handler in attached:
        logger.removeHandler(handler)
    logger.setLevel(level)
    pdf_oxide.set_log_level("warn")


def finishes(work):
    """Whether ``work`` ends in good time, in a thread that can be left behind."""
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(60)
    return not thread.is_alive()


def test_a_log_handler_that_asks_the_document_is_refused_not_left_waiting(library_log):
    doc = PdfDocument.from_bytes(one_page("first"))
    doc.merge_from(one_page("second"))
    answers, texts = set(), []

    class Asking(logging.Handler):
        asking = False

        def emit(self, record):
            # What it asks for logs as well.
            if self.asking:
                return
            self.asking = True
            self.ask()
            self.asking = False

        def ask(self):
            for ask in (lambda: len(doc), lambda: doc.extract_text(0)):
                try:
                    answers.add(str(ask()))
                except RuntimeError as refused:
                    answers.add(str(refused))
            answers.add(repr(doc))

    library_log(Asking())
    assert finishes(lambda: texts.append(doc.extract_text(1).strip()))
    assert texts == ["second"]
    assert (
        "the document is being read again after an edit; a log handler called meanwhile "
        "cannot read it" in answers
    )


def test_a_document_is_named_in_a_log_while_another_thread_reads_it_again(library_log):
    doc = PdfDocument.from_bytes(one_page("first"))
    doc.merge_from(one_page("second"))
    reading, named = threading.Event(), []

    class Slow(logging.Handler):
        """Its lock is held by the naming thread when the reader logs."""

        def emit(self, record):
            pass

    handler = Slow()

    def name():
        with handler.lock:
            reading.set()
            time.sleep(0.2)
            named.append(repr(doc))

    library_log(handler)
    namer = threading.Thread(target=name, daemon=True)
    namer.start()
    reading.wait(60)
    texts = []
    assert finishes(lambda: texts.append(doc.extract_text(1).strip()))
    namer.join(60)
    assert texts == ["second"]
    assert named == [repr(PdfDocument.from_bytes(one_page("first")))]
