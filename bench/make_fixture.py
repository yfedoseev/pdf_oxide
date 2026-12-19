"""Write a synthetic, dense benchmark fixture: no network, no third-party PDF.

    python3 bench/make_fixture.py bench_fixtures/dense.pdf [--pages 10]

Each page carries 56 lines of ten Helvetica words (560 words, some 3,500
characters) and a ruled table of eight rows by four columns, so the word,
character, line and table reads each marshal hundreds of items per page —
the per-item cost the cross-language benchmark measures. The words are drawn
from a fixed list in a fixed order, so the file is the same on every run.
"""

from __future__ import annotations

import argparse
import itertools
import os


WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
    "river",
    "stone",
    "cloud",
    "field",
    "window",
    "garden",
    "market",
    "letter",
    "number",
    "signal",
    "vector",
    "matrix",
    "branch",
    "harbor",
]

LINES_PER_PAGE = 56
WORDS_PER_LINE = 10
TABLE_ROWS = 8
TABLE_COLS = 4


def page_content(page: int, words: itertools.cycle) -> str:
    ops = ["BT /F1 9 Tf 11 TL 40 800 Td"]
    for _ in range(LINES_PER_PAGE):
        line = " ".join(next(words) for _ in range(WORDS_PER_LINE))
        ops.append(f"({line}) Tj T*")
    ops.append("ET")
    # A ruled table below the text: every cell boxed, a label in each.
    left, top, col_w, row_h = 40.0, 160.0, 120.0, 16.0
    ops.append("0.5 w")
    for r in range(TABLE_ROWS):
        for c in range(TABLE_COLS):
            x = left + c * col_w
            y = top - (r + 1) * row_h
            ops.append(f"{x:.1f} {y:.1f} {col_w:.1f} {row_h:.1f} re S")
            ops.append(f"BT /F1 8 Tf {x + 4:.1f} {y + 5:.1f} Td (r{r}c{c} p{page}) Tj ET")
    return "\n".join(ops)


def build(pages: int) -> bytes:
    words = itertools.cycle(WORDS)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(pages))
    font_id = 3 + 2 * pages
    objects = [
        "<</Type/Catalog/Pages 2 0 R>>",
        f"<</Type/Pages/Kids[{kids}]/Count {pages}>>",
    ]
    for i in range(pages):
        content = page_content(i, words)
        objects.append(
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]"
            f"/Resources<</Font<</F1 {font_id} 0 R>>>>/Contents {4 + 2 * i} 0 R>>"
        )
        objects.append(f"<</Length {len(content)}>>\nstream\n{content}\nendstream")
    objects.append("<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    out = "%PDF-1.7\n"
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--pages", type=int, default=10)
    args = parser.parse_args()
    # The output folder is ignored by git, so a fresh checkout has none.
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(build(args.pages))


if __name__ == "__main__":
    main()
