#!/usr/bin/env python3
"""Fetch the public corpus, and compare its signatures against the baseline.

    scripts/public_corpus.py fetch --dest DIR [--cache DIR]
    corpus_sig --sketch DIR > head.tsv
    scripts/public_corpus.py compare --head head.tsv [--min-jaccard 0.9]
    scripts/public_corpus.py compare --head head.tsv --write-baseline

`tests/public_corpus/manifest.json` lists openly licensed PDFs. Each entry has
a URL pinned to a commit, its SHA-256, its license and its source. The
repository holds that list and `tests/public_corpus/baseline.tsv`; it never
holds the documents or their text.

`fetch` downloads each document (or takes it from `--cache` when the cached
copy has the right digest), refuses any whose SHA-256 differs from the
manifest, and writes it to `DIR/<name>`. It then derives the damaged variants
with the fixed recipes below into `DIR/damaged/<kind>/<name>`, so the
cross-reference recovery path is read too:

* `wrong-startxref`: the offset after the last `startxref` becomes 1.
* `no-xref-table`: the file is cut at its last `xref` keyword and ends with
  `%%EOF`, leaving no table, no trailer and no `startxref`.

`compare` reads `corpus_sig --sketch` output: path, text hash, characters,
longest word, page rotations, word sketch. Each document's word-Jaccard
against the baseline is estimated from the two sketches, and is exact for
documents with few distinct words. The comparison fails when:

* a document is missing from, or extra to, the baseline;
* a document that opened in the baseline no longer opens;
* the estimated word-Jaccard is below `--min-jaccard`;
* the longest word grew by more than `--max-word-growth` characters (a
  spacing outlier: words glued together);
* the page count or rotations changed.

A changed text hash on its own is reported, not failed: every extraction
change moves it. `--write-baseline` replaces the baseline with the head after
printing the same report. Use it when a change to extraction is intended, and
commit the result with the change.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "public_corpus" / "manifest.json"
BASELINE = ROOT / "tests" / "public_corpus" / "baseline.tsv"
BASELINE_HEADER = (
    "# corpus_sig --sketch over the public corpus (tests/public_corpus/manifest.json).\n"
    "# path, text hash, characters, longest word, page rotations, word sketch.\n"
    "# Refresh with: scripts/public_corpus.py compare --head <tsv> --write-baseline\n"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError as e:  # URLError and timeouts are OSErrors
            last = e
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"error: cannot download {url}: {last}")


def derive_damaged(data: bytes, kind: str, name: str) -> bytes:
    """The damaged variant `kind` of `data`; fails loudly if the recipe does not apply."""
    if kind == "wrong-startxref":
        at = data.rfind(b"startxref")
        if at < 0:
            raise SystemExit(f"error: {name} has no startxref for {kind}")
        i = at + len(b"startxref")
        while i < len(data) and data[i : i + 1] in b" \r\n\t":
            i += 1
        j = i
        while j < len(data) and data[j : j + 1].isdigit():
            j += 1
        if j == i:
            raise SystemExit(f"error: {name}: no offset after startxref")
        return data[:i] + b"1" + data[j:]
    if kind == "no-xref-table":
        end = data.rfind(b"startxref")
        at = max(data.rfind(b"\nxref", 0, end), data.rfind(b"\rxref", 0, end))
        if at < 0:
            raise SystemExit(f"error: {name} has no cross-reference table for {kind}")
        return data[: at + 1] + b"%%EOF\n"
    raise SystemExit(f"error: unknown damage kind {kind!r}")


def load_manifest(path: Path) -> dict:
    m = json.loads(path.read_text())
    names = [d["name"] for d in m["documents"]]
    if len(set(names)) != len(names):
        raise SystemExit("error: the manifest lists a document twice")
    return m


def fetch(args) -> int:
    m = load_manifest(args.manifest)
    dest = args.dest
    cache = args.cache
    for d in m["documents"]:
        name, url, want = d["name"], d["url"], d["sha256"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise SystemExit(f"error: {name}: not a relative path")
        data = None
        if cache and (cache / name).is_file():
            cached = (cache / name).read_bytes()
            if sha256_bytes(cached) == want:
                data = cached
        if data is None:
            data = download(url)
            got = sha256_bytes(data)
            if got != want:
                raise SystemExit(
                    f"error: checksum mismatch for {name}: the manifest says {want}, {url} served {got}. "
                    "The document is not used. If the source moved on purpose, pin the new commit and digest."
                )
            if cache:
                (cache / name).parent.mkdir(parents=True, exist_ok=True)
                (cache / name).write_bytes(data)
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(data)
    by_name = {d["name"]: d for d in m["documents"]}
    for v in m.get("damaged_variants", []):
        of, kind = v["of"], v["kind"]
        if of not in by_name:
            raise SystemExit(f"error: damaged variant of unknown document {of}")
        out = dest / "damaged" / kind / of
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(derive_damaged((dest / of).read_bytes(), kind, of))
    print(
        f"fetched {len(m['documents'])} documents and {len(m.get('damaged_variants', []))} damaged variants into {dest}"
    )
    return 0


def parse_sig(path: Path) -> dict:
    rows = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 6:
            raise SystemExit(
                f"error: {path}:{n}: expected 6 columns (corpus_sig --sketch), got {len(cols)}"
            )
        name, text_hash, chars, longest, rotations, sketch = cols
        if name in rows:
            raise SystemExit(f"error: {path}:{n}: {name} listed twice")
        rows[name] = {
            "hash": text_hash,
            "chars": int(chars),
            "longest": int(longest),
            "rotations": rotations,
            "sketch": [] if sketch == "-" else [int(h, 16) for h in sketch.split(",")],
        }
    return rows


# The sketch size corpus_sig --sketch uses (SKETCH_K in src/bin/corpus_sig.rs).
SKETCH_K = 128


def jaccard(a: list, b: list) -> float:
    """Bottom-k estimate of the word-Jaccard of two sketches.

    A sketch shorter than SKETCH_K holds its document's whole word set. When
    both are whole, the result is the exact Jaccard of the two sets. Otherwise
    it is the share, among the SKETCH_K smallest hashes of the union, of
    hashes both sketches hold: each sketch holds every one of its hashes below
    that cutoff, so the estimate is unbiased.
    """
    if not a and not b:
        return 1.0
    sa, sb = set(a), set(b)
    union = sorted(sa | sb)
    if len(a) >= SKETCH_K or len(b) >= SKETCH_K:
        union = union[:SKETCH_K]
    both = sum(1 for h in union if h in sa and h in sb)
    return both / len(union)


def expected_names(m: dict) -> set:
    names = {d["name"] for d in m["documents"]}
    names |= {f"damaged/{v['kind']}/{v['of']}" for v in m.get("damaged_variants", [])}
    return names


def compare(args) -> int:
    m = load_manifest(args.manifest)
    head = parse_sig(args.head)
    want = expected_names(m)
    problems = []
    notes = []
    missing = want - set(head)
    extra = set(head) - want
    for name in sorted(missing):
        problems.append(f"{name}: not in the head signatures (the fetch or corpus_sig skipped it)")
    for name in sorted(extra):
        problems.append(f"{name}: in the head signatures but not in the manifest")

    base = parse_sig(args.baseline) if args.baseline.is_file() else {}
    if not base and not args.write_baseline:
        problems.append(f"{args.baseline}: no baseline; create it with --write-baseline")
    for name in sorted(want & set(head)):
        h = head[name]
        b = base.get(name)
        if b is None:
            if base:
                problems.append(f"{name}: not in the baseline; refresh it with --write-baseline")
            continue
        if b["hash"] != "OPEN_ERR" and h["hash"] == "OPEN_ERR":
            problems.append(f"{name}: opened in the baseline, fails to open now")
            continue
        if b["hash"] == "OPEN_ERR" and h["hash"] != "OPEN_ERR":
            notes.append(f"{name}: failed to open in the baseline, opens now ({h['chars']} chars)")
            continue
        if b["rotations"] != h["rotations"]:
            problems.append(f"{name}: pages/rotations {b['rotations']} -> {h['rotations']}")
        j = jaccard(b["sketch"], h["sketch"])
        if j < args.min_jaccard:
            problems.append(
                f"{name}: word-Jaccard {j:.3f} < {args.min_jaccard} (chars {b['chars']} -> {h['chars']})"
            )
        if h["longest"] - b["longest"] > args.max_word_growth:
            problems.append(
                f"{name}: longest word {b['longest']} -> {h['longest']} characters (words glued together?)"
            )
        if b["hash"] != h["hash"]:
            notes.append(
                f"{name}: text changed (word-Jaccard {j:.3f}, chars {b['chars']} -> {h['chars']})"
            )

    report = [f"## Public corpus: {len(head)} documents against {args.baseline.name}", ""]
    report += [f"- FAIL {p}" for p in problems] or ["- no regressions"]
    if notes:
        report += ["", "Changed text (reported, not failed):", ""] + [f"- {n}" for n in notes]
    text = "\n".join(report) + "\n"
    sys.stdout.write(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(text)

    if args.write_baseline:
        if missing or extra:
            print("error: not writing a baseline that disagrees with the manifest", file=sys.stderr)
            return 1
        body = "".join(
            line + "\n"
            for line in sorted(args.head.read_text().splitlines())
            if line and not line.startswith("#")
        )
        args.baseline.write_text(BASELINE_HEADER + body)
        print(f"wrote {args.baseline}")
        return 0
    return 1 if problems else 0


def selftest(_args) -> int:
    """Checks the estimator and the damage recipes on synthetic input."""
    assert jaccard([], []) == 1.0
    assert jaccard([1, 2, 3], [1, 2, 3]) == 1.0
    assert jaccard([1, 2], [3, 4]) == 0.0
    assert abs(jaccard([1, 2, 3], [2, 3, 4]) - 0.5) < 1e-9  # exact below k
    k = 128
    a = list(range(0, 2 * k, 2))[:k]  # evens
    assert jaccard(a, a) == 1.0
    doc = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\nxref\n0 1\ntrailer\n<<>>\nstartxref\n123\n%%EOF\n"
    moved = derive_damaged(doc, "wrong-startxref", "t")
    assert moved.endswith(b"startxref\n1\n%%EOF\n"), moved
    cut = derive_damaged(doc, "no-xref-table", "t")
    assert cut == b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n", cut
    print("public_corpus.py selftest: ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download, verify and derive the corpus")
    f.add_argument("--dest", type=Path, required=True)
    f.add_argument("--cache", type=Path, help="reuse verified copies from here, and store new ones")
    c = sub.add_parser("compare", help="compare corpus_sig --sketch output against the baseline")
    c.add_argument("--head", type=Path, required=True)
    c.add_argument("--baseline", type=Path, default=BASELINE)
    c.add_argument("--min-jaccard", type=float, default=0.9)
    c.add_argument("--max-word-growth", type=int, default=8)
    c.add_argument("--write-baseline", action="store_true")
    sub.add_parser("selftest", help="check the Jaccard estimator and the damage recipes")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest(args)
    if args.cmd == "fetch":
        if args.dest.resolve().is_relative_to(ROOT / "tests"):
            raise SystemExit(
                "error: fetch the corpus outside tests/; no PDF of it may be committed"
            )
        return fetch(args)
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
