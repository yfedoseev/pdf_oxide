"""Check the runners' NDJSON against each other and against a baseline.

    cat rust.ndjson go.ndjson js.ndjson ... | python3 bench/check_runs.py \\
        --expect rust,go,js --max-ratio 4 --baseline bench/baseline.json --tolerance 0.5

Fails when

* there is no input, a language named by ``--expect`` has no run, or the
  Rust run (the reference every ratio is taken against) is missing;
* a run lacks a timing key (a runner whose library cannot render may leave
  the render out only when ``--no-render`` names its language);
* two languages read a different number of words, characters, lines or
  tables (or text bytes, or PNG bytes of page 0) from the same fixture — an
  extraction or marshalling divergence;
* a binding's list read or page render takes more than ``--max-ratio``
  times Rust's on the same fixture;
* with ``--baseline``: a binding's ratio to Rust exceeds the committed
  baseline's ratio by more than ``--tolerance`` (0.5: 50 % slower relative
  to Rust than when the baseline was recorded), or the baseline has no
  ratio for a language and key it is asked to check — a per-item
  marshalling regression shows here long before it reaches the
  ``--max-ratio`` ceiling.

``--write-baseline FILE`` writes the observed ratios (the maximum over the
fixtures) as a new baseline instead of checking one, and refuses (writing
nothing) when the runs fail any of the other checks.
"""

from __future__ import annotations

import argparse
import json
import sys


COUNTS = ("textLen", "wordCount", "charCount", "lineCount", "tableCount", "renderBytes")
LIST_READS = (
    "extractWordsNs",
    "extractCharsNs",
    "extractLinesNs",
    "extractTablesNs",
    "renderPage0Ns",
)
RENDER_KEYS = ("renderPage0Ns", "renderBytes")


def main(argv: list[str] | None = None, stdin=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-ratio", type=float, default=3.0)
    parser.add_argument("--expect", default="", help="comma-separated languages that must run")
    parser.add_argument(
        "--no-render", default="", help="comma-separated languages allowed to omit the render"
    )
    parser.add_argument("--baseline", help="JSON of each language's ratio to Rust per key")
    parser.add_argument("--tolerance", type=float, default=0.5)
    parser.add_argument("--write-baseline", help="write the observed ratios here and exit")
    args = parser.parse_args(argv)
    stream = stdin if stdin is not None else sys.stdin
    runs = [json.loads(line) for line in stream if line.strip()]
    expect = [x for x in args.expect.split(",") if x]
    no_render = {x for x in args.no_render.split(",") if x}
    failures = []
    if not runs:
        failures.append("no runs on the input")
    by_fixture: dict[str, dict[str, dict]] = {}
    for run in runs:
        by_fixture.setdefault(run["fixture"], {})[run["language"]] = run
    observed: dict[str, dict[str, float]] = {}
    for fixture, langs in sorted(by_fixture.items()):
        for lang in expect:
            if lang not in langs:
                failures.append(f"{fixture}: no {lang} run")
        if "rust" not in langs:
            failures.append(f"{fixture}: no rust run, the reference of every ratio")
        for lang, run in sorted(langs.items()):
            for key in LIST_READS + ("renderBytes",):
                if key not in run and not (key in RENDER_KEYS and lang in no_render):
                    failures.append(f"{fixture}: {lang} run has no {key}")
        for key in COUNTS:
            seen = {lang: r[key] for lang, r in langs.items() if key in r}
            if len(set(seen.values())) > 1:
                failures.append(f"{fixture}: {key} differs: {seen}")
        rust = langs.get("rust")
        if rust is None:
            continue
        for lang, run in sorted(langs.items()):
            if lang == "rust":
                continue
            for key in LIST_READS:
                if key not in run or not rust.get(key):
                    continue
                ratio = run[key] / rust[key]
                print(f"{fixture} {lang} {key}: {ratio:.2f}x rust")
                ratios = observed.setdefault(lang, {})
                ratios[key] = max(ratios.get(key, 0.0), ratio)
                if ratio > args.max_ratio:
                    failures.append(f"{fixture}: {lang} {key} is {ratio:.2f}x rust")
    if args.write_baseline:
        # A baseline is a record of agreeing, complete runs: refuse to write
        # one from runs that fail the check.
        if failures:
            for f in failures:
                print("FAIL", f, file=sys.stderr)
            print("no baseline written", file=sys.stderr)
            return 1
        rounded = {
            lang: {k: round(v, 3) for k, v in sorted(keys.items())}
            for lang, keys in sorted(observed.items())
        }
        with open(args.write_baseline, "w", encoding="utf-8") as f:
            json.dump(rounded, f, indent=2)
            f.write("\n")
        return 0
    if args.baseline:
        with open(args.baseline, encoding="utf-8") as f:
            baseline = json.load(f)
        for lang, keys in sorted(observed.items()):
            for key, ratio in sorted(keys.items()):
                base = baseline.get(lang, {}).get(key)
                if base is None:
                    failures.append(f"{lang} {key}: no baseline ratio to check against")
                elif ratio > base * (1 + args.tolerance):
                    failures.append(
                        f"{lang} {key}: {ratio:.2f}x rust, past the baseline's {base:.2f}x "
                        f"by more than {args.tolerance:.0%}"
                    )
    for f in failures:
        print("FAIL", f, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
