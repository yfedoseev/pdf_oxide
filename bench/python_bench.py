"""Cross-language benchmark — Python binding.

Emits NDJSON matching the Rust baseline (bench/rust_bench.rs) so results can
be aggregated and compared.

Run with (after ``maturin develop --release`` or installing the wheel):

    python bench/python_bench.py bench_fixtures/tiny.pdf ...
"""

from __future__ import annotations

import json
import os
import sys
import time

import pdf_oxide


ITERATIONS = 5


def time_every_page(page_count: int, read) -> tuple[int, int]:
    """Run ``read`` on every page; the time it took and the items it read."""
    start = time.perf_counter_ns()
    total = 0
    for i in range(page_count):
        total += len(read(i))
    return time.perf_counter_ns() - start, total


def render_page0(doc) -> dict:
    """Page 0 rendered to PNG at 150 dpi, the other runners' default
    (average), and the PNG's size; nothing when the module was built
    without rendering."""
    try:
        doc.render_page(0, dpi=150)
    except Exception:  # noqa: BLE001 - a build without rendering refuses it
        return {}
    total = 0
    png = b""
    for _ in range(ITERATIONS):
        start = time.perf_counter_ns()
        png = doc.render_page(0, dpi=150)
        total += time.perf_counter_ns() - start
    return {"renderPage0Ns": total // ITERATIONS, "renderBytes": len(png)}


def bench_fixture(path: str) -> dict:
    size = os.path.getsize(path)

    # Warm-up pass (not measured): lazy initialisation is amortised away.
    warm = pdf_oxide.PdfDocument(path)
    warm.extract_text(0)
    warm.search("the", False, True, False, 0)
    del warm

    open_total = 0
    for _ in range(ITERATIONS):
        start = time.perf_counter_ns()
        doc = pdf_oxide.PdfDocument(path)
        open_total += time.perf_counter_ns() - start
        del doc
    open_ns = open_total // ITERATIONS

    doc = pdf_oxide.PdfDocument(path)
    page_count = int(doc.page_count)

    p0_total = 0
    text_len = 0
    for _ in range(ITERATIONS):
        start = time.perf_counter_ns()
        text = doc.extract_text(0)
        p0_total += time.perf_counter_ns() - start
        # UTF-8 byte count, comparable with the other runners.
        text_len = len(text.encode("utf-8"))
    extract_page0_ns = p0_total // ITERATIONS

    start = time.perf_counter_ns()
    for i in range(page_count):
        doc.extract_text(i)
    extract_all_ns = time.perf_counter_ns() - start

    start = time.perf_counter_ns()
    doc.search("the", False, True, False, 0)
    search_ns = time.perf_counter_ns() - start

    # The list reads, every page: one object per word, character, line or
    # table crosses the binding, where the reads above return one string.
    words_ns, word_count = time_every_page(page_count, doc.extract_words)
    chars_ns, char_count = time_every_page(page_count, doc.extract_chars)
    lines_ns, line_count = time_every_page(page_count, doc.extract_text_lines)
    tables_ns, table_count = time_every_page(page_count, doc.extract_tables)

    # Walking every line's words reads the nested list on each access.
    lines = [doc.extract_text_lines(i) for i in range(page_count)]
    start = time.perf_counter_ns()
    for page in lines:
        for line in page:
            for _ in range(3):
                for word in line.words:
                    _ = word.text
    line_words_ns = time.perf_counter_ns() - start

    render = render_page0(doc)

    return {
        "language": "python",
        "fixture": os.path.basename(path),
        "sizeBytes": size,
        "openNs": open_ns,
        "extractPage0Ns": extract_page0_ns,
        "extractAllNs": extract_all_ns,
        "searchNs": search_ns,
        "extractWordsNs": words_ns,
        "extractCharsNs": chars_ns,
        "extractLinesNs": lines_ns,
        "extractTablesNs": tables_ns,
        "lineWordsNs": line_words_ns,
        **render,
        "pageCount": page_count,
        "textLen": text_len,
        "wordCount": word_count,
        "charCount": char_count,
        "lineCount": line_count,
        "tableCount": table_count,
    }


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python_bench.py <fixture.pdf>...", file=sys.stderr)
        return 1
    for path in argv:
        try:
            print(json.dumps(bench_fixture(path)))
        except Exception as err:  # noqa: BLE001 - report which fixture failed
            print(f"python_bench failed for {path}: {err}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
