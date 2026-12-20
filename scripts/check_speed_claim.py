#!/usr/bin/env python3
"""Re-measure the speed ratios README.md states against PyMuPDF; fail when one is not met.

    check_speed_claim.py --corpus DIR [--claims benchmarks/speed_claims.json]
                         [--sample N] [--seed S] [--only ID ...]

The claims file names each stated ratio, the method it was measured with and
the corpus (a public repository at a pinned commit). For each claim this
measures both libraries on that corpus by that method and fails when the
median ratio, PyMuPDF time over PDFOxide time, falls below the stated ratio by
more than the file's tolerance. It also fails when README.md no longer quotes
a claim's sentence, or when the installed PyMuPDF is not the version the
claims were stated against: a ratio means nothing without its method.

`--sample N` measures a seeded sample of N documents instead of all of them
(the order of documents is fixed by path, so a sample is reproducible).
"""

import argparse
import json
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

# Run in a fresh interpreter: open one document with one library and print the
# seconds from just before open to just after the whole document's text.
COLD = r"""
import sys, time
lib, path = sys.argv[1], sys.argv[2]
if lib == "pdf_oxide":
    import pdf_oxide
    t = time.perf_counter()
    doc = pdf_oxide.PdfDocument(path)
    text = "".join(doc.extract_text(i) for i in range(doc.page_count))
else:
    import pymupdf
    t = time.perf_counter()
    doc = pymupdf.open(path)
    text = "".join(page.get_text() for page in doc)
elapsed = time.perf_counter() - t
print(elapsed if text.strip() else "empty")
"""


def oxide_text(path):
    import pdf_oxide

    doc = pdf_oxide.PdfDocument(str(path))
    return "".join(doc.extract_text(i) for i in range(doc.page_count))


def pymupdf_text(path):
    import pymupdf

    with pymupdf.open(str(path)) as doc:
        return "".join(page.get_text() for page in doc)


def timed(fn, path):
    t = time.perf_counter()
    try:
        text = fn(path)
    except Exception:
        return None
    elapsed = time.perf_counter() - t
    return elapsed if text.strip() else None


def warm_ratios(docs):
    ratios = []
    for k, path in enumerate(docs):
        pair = [("oxide", oxide_text), ("pymupdf", pymupdf_text)]
        if k % 2:
            pair.reverse()
        best = {}
        for _ in range(3):
            for name, fn in pair:
                t = timed(fn, path)
                if t is None:
                    best[name] = None
                    break
                best[name] = min(best.get(name) or t, t)
            if None in best.values():
                break
        if best.get("oxide") and best.get("pymupdf"):
            ratios.append(best["pymupdf"] / best["oxide"])
    return ratios


def cold_time(lib, path):
    try:
        out = subprocess.run(
            [sys.executable, "-I", "-c", COLD, lib, str(path)],
            capture_output=True,
            text=True,
            # A document's text may hold bytes that are not UTF-8; the
            # timing is the last line of stdout, so decode leniently.
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return None
    try:
        return float(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def cold_ratios(docs):
    ratios = []
    for k, path in enumerate(docs):
        libs = ["pdf_oxide", "pymupdf"] if k % 2 == 0 else ["pymupdf", "pdf_oxide"]
        times = {lib: cold_time(lib, path) for lib in libs}
        if times["pdf_oxide"] and times["pymupdf"]:
            ratios.append(times["pymupdf"] / times["pdf_oxide"])
    return ratios


def floor_of(min_ratio, tolerance):
    """The lowest measured ratio that still meets a claim of `min_ratio`."""
    return min_ratio * (1 - tolerance)


def verdict(ratios, min_ratio, tolerance, statistic="median"):
    """(measured, floor, met) for per-document `ratios` against a claim."""
    if not ratios:
        return None, floor_of(min_ratio, tolerance), False
    measure = {"median": statistics.median, "mean": statistics.mean}[statistic]
    measured = measure(ratios)
    floor = floor_of(min_ratio, tolerance)
    return measured, floor, measured >= floor


def readme_failures(spec, readme):
    """A failure for each claim whose sentence README.md no longer quotes."""
    return [
        f"{c['id']}: README.md no longer says {c['readme']!r}; update the claims file with it"
        for c in spec["claims"]
        if c["readme"] not in readme
    ]


RATIO = re.compile(r"\d+(?:\.\d+)?× faster than PyMuPDF")


def unlisted_ratios(spec, readme):
    """Each ratio against PyMuPDF README.md states that no claim's sentence holds."""
    stated = " ".join(c["readme"] for c in spec["claims"])
    out = []
    for m in RATIO.finditer(readme):
        if m.group(0) not in stated:
            out.append(m.group(0))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--claims", type=Path, default=ROOT / "benchmarks" / "speed_claims.json")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    spec = json.loads(args.claims.read_text())
    failures = []

    readme = (ROOT / "README.md").read_text()
    failures.extend(readme_failures(spec, readme))
    for ratio in unlisted_ratios(spec, readme):
        failures.append(f"README.md states {ratio!r}, which no claim in the claims file measures")

    import pymupdf

    want = spec["competitor"]["version"]
    if pymupdf.VersionBind != want:
        failures.append(
            f"PyMuPDF {pymupdf.VersionBind} installed; the claims were stated against {want}"
        )

    docs = sorted(p for p in args.corpus.rglob("*.pdf") if p.is_file())
    if not docs:
        sys.exit(f"no PDF under {args.corpus}")
    if args.sample and args.sample < len(docs):
        docs = sorted(random.Random(args.seed).sample(docs, args.sample))
    print(f"{len(docs)} documents from {args.corpus}")

    for claim in spec["claims"]:
        if args.only and claim["id"] not in args.only:
            continue
        ratios = warm_ratios(docs) if claim["mode"] == "warm" else cold_ratios(docs)
        if not ratios:
            failures.append(f"{claim['id']}: no document returned text from both libraries")
            continue
        print(
            f"{claim['id']}: {len(docs) - len(ratios)} of {len(docs)} documents left out (no text from one library, or an error)"
        )
        measured, floor, met = verdict(
            ratios, claim["min_ratio"], spec["tolerance"], claim["statistic"]
        )
        print(
            f"{claim['id']}: {claim['mode']} {claim['statistic']} {measured:.2f}x over {len(ratios)} documents "
            f"(mean {statistics.mean(ratios):.2f}x); stated {claim['min_ratio']}x, floor {floor:.2f}x: "
            f"{'ok' if met else 'NOT MET'}"
        )
        if not met:
            failures.append(
                f"{claim['id']}: measured {measured:.2f}x, below the stated {claim['min_ratio']}x "
                f"less {spec['tolerance']:.0%} tolerance; correct README.md and the claims file, or fix the regression"
            )

    for f in failures:
        print(f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
